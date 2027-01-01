"""Run a neural controller for each car assigned by the local RLBot v5 server."""
import os
# Each RLBot connection performs small matrix-vector products on CPU.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from ipaddress import ip_address
from math import isfinite
from time import monotonic_ns

from rlbot import flat
from rlbot.interface import RLBOT_SERVER_IP, RLBOT_SERVER_PORT
from rlbot.managers import Bot

from arena import Car, Controls, Frame, Vec
from driver import LiveLearning
from fleet import Fleet, driving_lock
from neural_live import NeuralSeat, team_shape
from telemetry import dashboard

AGENT_ID = "norm/practice"
Phase = flat.MatchPhase


def vector(value: flat.Vector3) -> Vec:
    return value.x, value.y, value.z


def car(index: int, player: flat.PlayerInfo) -> Car:
    body = player.physics
    rot = body.rotation
    box, offset = getattr(player, "hitbox", None), getattr(player, "hitbox_offset", None)
    shape = None
    if box is not None and offset is not None:
        values = (box.length, box.width, box.height, *vector(offset))
        if min(values[:3]) > 0. and all(map(isfinite, values)):
            shape = values
    return Car(index, player.team, vector(body.location), vector(body.velocity),
               rot.yaw, player.boost, player.air_state == flat.AirState.OnGround,
               rot.pitch, rot.roll, player.demolished_timeout > 0, vector(body.angular_velocity), shape)


def flip(player: flat.PlayerInfo) -> bool:
    if player.air_state == flat.AirState.OnGround:
        return True
    # Falling off a surface or getting a flip reset leaves an untimed dodge.
    return (not player.has_dodged and not player.has_double_jumped and
            (player.dodge_timeout > 0 or (player.air_state == flat.AirState.InAir and not player.has_jumped)))


def pads(field, packet):
    if len(field.boost_pads) != len(packet.boost_pads):
        return ()
    # RLBot reports elapsed seconds. RocketSim observations use cooldown remaining.
    return tuple((p.location.x, p.location.y, p.is_full_boost,
                  0. if s.is_active else max(0., (10. if p.is_full_boost else 4.) - s.timer))
                 for p, s in zip(field.boost_pads, packet.boost_pads))


def prediction(path: flat.BallPrediction, now: float) -> tuple[tuple[float, Vec], ...]:
    # Ignore trajectories from before a pause or a match restart. Sample
    # the first three seconds of the 120 Hz path at 50 ms intervals.
    slices = path.slices
    if not slices or abs(slices[0].game_seconds - now) > 0.1:
        return ()
    return tuple((s.game_seconds - now, vector(s.physics.location))
                 for s in slices[:373:6] if now < s.game_seconds <= now + 3)


def output(controls: Controls) -> flat.ControllerState:
    axes = (controls.throttle, controls.steer, controls.pitch, controls.yaw, controls.roll)
    if not all(map(isfinite, axes)):
        return flat.ControllerState()
    return flat.ControllerState(*(max(-1, min(1, value)) for value in axes),
                                jump=controls.jump, boost=controls.boost, handbrake=controls.handbrake)


def exhibition_roster(configuration, players):
    """Only verified Norm seats can request a snapshot. A rival team can use its own agent."""
    count = len(players)
    shape = team_shape(players)
    if not shape or shape[0] != shape[1] or len(configuration.player_configurations) != count:
        return None, {}
    expected, selected, norm = set(), {}, []
    other = set()
    for p in configuration.player_configurations:
        bot = p.variety
        if not isinstance(bot, (flat.CustomBot, flat.PsyonixBot)):
            return None, {}
        expected.add((p.player_id, p.team))
        if getattr(bot, "agent_id", None) != AGENT_ID:
            other.add(p.team)
            continue
        match = re.fullmatch(r"Norm(?: ([2-6]))?(?: G([1-9][0-9]{0,14}))?", bot.name)
        if not match:
            return None, {}
        gen = int(match[2]) if match[2] else None
        if selected.setdefault(p.team, gen) != gen:
            return None, {}
        norm.append((p.player_id, p.team, int(match[1] or 1)))
    if (not norm or other.intersection(selected) or len({p.player_id for p in players}) != count
            or sorted(n for _, _, n in norm) != list(range(1, len(norm) + 1))
            or any(not p.is_bot or (p.player_id, p.team) not in expected for p in players)):
        return None, {}
    return tuple(sorted(norm)), {team: gen for team, gen in selected.items() if gen}


def observation(bot, packet, scores, touched):
    info = packet.match_info
    now = info.seconds_elapsed
    player = packet.players[bot.index]
    ball = packet.balls[0].physics
    # The clock can turn negative while the ball stays aloft at zero.
    remaining = None if info.is_unlimited_time else 0. if info.is_overtime else max(0., info.game_time_remaining)
    return Frame(now, car(bot.index, player),
                 tuple(car(i, p) for i, p in enumerate(packet.players) if i != bot.index),
                 vector(ball.location), vector(ball.velocity), scores, touched,
                 info.match_phase == Phase.Kickoff, prediction(bot.ball_prediction, now),
                 spin=vector(ball.angular_velocity), flip_available=flip(player),
                 pads=pads(bot.field_info, packet), remaining=remaining)


class MatchBot(Bot):
    """Phase 2 in a dedicated RLBot slot. No legacy trainer, fallback or game commands."""
    def __init__(self, agent_id, session, *, seat_phase=0):
        super().__init__(agent_id)
        self.session = session
        self.seat_phase = seat_phase
        self.driver = None

    def initialize(self):
        from match_live import Driver
        with self.session.lock:
            self.driver = Driver(self.session, seat_phase=self.seat_phase)
            self.previous = self.roster = self.stamp = None
            self.timed_until = None
            self.carrying_match = False

    def _idle(self, same_game=False):
        if self.previous is not None or (not same_game and getattr(self, "carrying_match", False)):
            self.driver.reset(same_game)
            self.carrying_match = same_game
        self.previous = self.roster = self.stamp = None
        return flat.ControllerState()

    def get_output(self, packet):
        if self.driver is None:
            return flat.ControllerState()
        received = monotonic_ns()
        with self.session.lock:
            return self._drive(packet, received)

    def _drive(self, packet, received):
        session = self.session
        info, players = packet.match_info, packet.players
        phase, now = info.match_phase, info.seconds_elapsed
        if not isfinite(now) or now < 0 or self.match_config.game_mode != flat.GameMode.Soccar:
            return self._idle()
        if phase == Phase.Ended:
            session.observe(now, ended=True)
            self.timed_until = None
            return self._idle()
        if phase not in (Phase.Active, Phase.Kickoff) or len(packet.balls) != 1:
            return self._idle(same_game=True)
        if not 0 <= self.index < len(players) or not 2 <= len(players) <= 6:
            return self._idle()
        player = players[self.index]
        roster = tuple((p.player_id, p.team) for p in players)
        teams = {team.team_index: team.score for team in packet.teams}
        if (not player.is_bot or player.player_id != self.player_id or player.team != self.team
                or len(teams) != len(packet.teams) or set(teams) != {0, 1}
                or len({pid for pid, _ in roster}) != len(players)
                or any(p.team not in (0, 1) for p in players)
                or any(not 1 <= sum(p.team == t for p in players) <= 3 for t in (0, 1))):
            return self._idle()
        if player.demolished_timeout > 0:
            return self._idle(same_game=True)
        session.observe(now)
        if self.driver.changed:
            self.driver.reset()
            self.previous = self.roster = self.stamp = None
        scores = teams[0], teams[1]
        prev = self.previous
        if prev and (roster != self.roster or now < prev.time or now-prev.time > .5
                     or scores != prev.scores or phase == Phase.Kickoff and not prev.kickoff):
            self._idle(same_game=roster == self.roster and now >= prev.time)
        touched = False
        touch = player.latest_touch
        if touch is not None and touch.ball_index == 0:
            stamp = touch.game_seconds
            touched = (self.previous is not None and self.previous.time-.01 <= stamp <= now+.01
                       and (self.stamp is None or stamp > self.stamp))
            self.stamp = stamp
        f = observation(self, packet, scores, touched)
        lan = not self.match_config.freeplay
        result = output(self.driver.step(f, roster, lan=lan, bots_only=lan and all(p.is_bot for p in players)))
        if lan and not session.unavailable and session.diagnostics is not None:
            session.diagnostics.record(self.driver, f, player, result, info.frame_num, monotonic_ns()-received)
        # One clock per Norm car. An idle or discontinuous packet clears
        # previous, and late packets cannot credit the same interval twice.
        if self.match_config.freeplay or getattr(session, "unavailable", False):
            self.timed_until = None
        elif self.timed_until is None or now < self.timed_until-2.:
            self.timed_until = now
        elif now > self.timed_until:
            if self.previous is not None:
                session.played += now-max(self.previous.time, self.timed_until)
            self.timed_until = now
        self.previous, self.roster = f, roster
        return result


class NormBot(Bot):
    def __init__(self, agent_id, fleet=None):
        super().__init__(agent_id)
        self.fleet = fleet

    def initialize(self):
        with self.fleet.lock if self.fleet else nullcontext():
            self.live = self.fleet.live if self.fleet else LiveLearning(observations_only=True)
            self.neural = NeuralSeat(self.live)
        self.drove_neural = False
        self.previous: Frame | None = None
        self.last_touch = None
        self.last_output = flat.ControllerState()

    def stop_play(self, boundary=False):
        if self.fleet:
            self.fleet.playing.discard(self)
        if self.drove_neural:
            self.neural.approved.report(self.neural, None, self.previous.time)
        self.neural.reset(boundary)
        self.drove_neural = False
        self.previous = None
        self.last_touch = None
        return flat.ControllerState()

    def finish_play(self, scores):
        if not self.drove_neural:
            return
        # Keep actual goal counts. Never update scripted decisions or their
        # rewards for actions selected by the separate neural controller.
        live = self.live
        live.check_pause()
        if live.paused:
            return
        if scores != self.previous.scores:
            if self.fleet:
                self.fleet.goal(scores)
            else:
                own = scores[self.team] > self.previous.scores[self.team]
                live.model.counts["scored" if own else "conceded"] += 1
            live.dirty = True
        if self.fleet:
            self.fleet.finished(self)
        else:
            live.save()

    def get_output(self, packet: flat.GamePacket) -> flat.ControllerState:
        if not hasattr(self, "neural"):
            return flat.ControllerState()
        # Socket reads, packet decoding and sending controls stay independent.
        with self.fleet.lock if self.fleet else nullcontext():
            return self._drive(packet)

    def _drive(self, packet: flat.GamePacket) -> flat.ControllerState:
        info = packet.match_info
        now, phase = info.seconds_elapsed, info.match_phase
        players = packet.players
        teams = {team.team_index: team.score for team in packet.teams}
        if (not isfinite(now) or self.match_config.game_mode != flat.GameMode.Soccar
                or not 0 <= self.index < len(players) or self.team not in (0, 1)
                or len(packet.teams) != 2 or teams.keys() != {0, 1}):
            if self.fleet:
                self.fleet.remove(self)
            return self.stop_play()
        player = players[self.index]
        self.neural.track_match(tuple((p.player_id, p.team) for p in players), now, phase == Phase.Ended)
        if not player.is_bot or player.player_id != self.player_id or player.team != self.team:
            if self.fleet:
                self.fleet.remove(self)
            return self.stop_play()

        scores = (teams[0], teams[1])
        if phase == Phase.Ended and self.fleet:
            # Rematches can keep the same identities and game clock.
            self.neural.approved.exhibition.ended = True
        previous = self.previous
        if previous is not None:
            # A score may arrive after the goal explosion, when there is no
            # ball. Finish once, without learning from the replay or reset.
            elapsed = now - previous.time
            delta = scores[0] - previous.scores[0], scores[1] - previous.scores[1]
            if 0 <= elapsed <= 1 and (delta in ((1, 0), (0, 1))
                                      or (phase == Phase.Ended and delta == (0, 0))):
                self.finish_play(scores)
                self.stop_play(boundary=True)
            elif phase == Phase.GoalScored and 0 <= elapsed <= 1:
                return flat.ControllerState()
            elif phase == Phase.Ended:
                self.live.save()
            elif (elapsed < 0 or elapsed > 0.5 or delta != (0, 0)
                  or (phase == Phase.Kickoff and not previous.kickoff)):
                self.stop_play(boundary=elapsed < 0 or delta != (0, 0) or phase == Phase.Kickoff)

        if (phase not in (Phase.Kickoff, Phase.Active) or len(packet.balls) != 1
                or player.demolished_timeout > 0):
            return self.stop_play(boundary=phase in (Phase.Countdown, Phase.Replay, Phase.Ended))
        if self.previous is not None and self.previous.time == now:
            if self.neural.shape != team_shape(players):
                return self.stop_play(boundary=True)
            return self.last_output
        if self.fleet and not self.fleet.confirm(self, players, self.index, now, scores):
            return self.stop_play()

        # latest_touch persists across packets and can predate kickoff.
        touch = player.latest_touch
        touched = False
        if touch is not None and touch.ball_index == 0:
            stamp = touch.game_seconds
            touched = (self.previous is not None and self.previous.time - 0.01 <= stamp <= now + 0.01
                       and (self.last_touch is None or stamp > self.last_touch))
            self.last_touch = stamp

        frame = observation(self, packet, scores, touched)
        if self.fleet or os.getenv("NORM_LAN_LATEST") == "1":
            trial = self.neural.approved.exhibition
            roster, pins = exhibition_roster(self.match_config, players)
            trial.configure(roster, now, scores, pins, len(players) // 2)
        choice = self.neural.step(frame, self.player_id)
        if choice is None:
            # Invalid or unavailable neural controls must never enable a
            # scripted controller or repeat the preceding play's command.
            self.last_output = flat.ControllerState()
            self.drove_neural = False
        else:
            self.last_output = output(choice)
            live = self.live
            live.check_pause(now)
            if not self.drove_neural and live.report_runtime:
                live.telemetry.runtime(None)
            live.publish(now, self.fleet.copies() if self.fleet else None)
            self.drove_neural = True
        generation = self.neural.model[0] if self.drove_neural else None
        self.neural.approved.report(self.neural, generation, now)
        self.previous = frame
        return self.last_output

    def retire(self):
        if hasattr(self, "neural"):
            with self.fleet.lock if self.fleet else nullcontext():
                if self.drove_neural:
                    self.neural.approved.report(self.neural, None, self.previous.time)
                if self.fleet:
                    self.fleet.remove(self)
                self.live.save()


def main():
    try:
        local = ip_address(os.getenv("RLBOT_SERVER_IP", RLBOT_SERVER_IP)).is_loopback
        port = int(os.getenv("RLBOT_SERVER_PORT", RLBOT_SERVER_PORT))
    except ValueError:
        raise SystemExit("Invalid local RLBot server address.") from None
    if not local or not 1 <= port <= 65535:
        raise SystemExit("Practice requires a local RLBot server.")
    if os.getenv("RLBOT_AGENT_ID", AGENT_ID) != AGENT_ID:
        raise SystemExit("Unexpected RLBot agent ID.")
    requested = os.getenv("NORM_CARS", "1")
    if len(requested) != 1 or requested not in "123456":
        raise SystemExit("NORM_CARS must be between 1 and 6.")
    count = int(requested)
    with driving_lock(), ThreadPoolExecutor(max_workers=1, thread_name_prefix="Status") as writer:
        from policy import HOME
        from match_live import Session, enabled
        phase_two = enabled(HOME)
        if phase_two:
            session = Session(HOME, writer)
            fleet = None
            # Each connection gets a distinct compute slot, independent of
            # team, player index, or the order RLBot assigns the cars.
            bots = [MatchBot(AGENT_ID, session, seat_phase=i) for i in range(count)]
        else:
            fleet = Fleet() if count > 1 else None
            bots = [NormBot(AGENT_ID, fleet) for _ in range(count)]
        try:
            # RLBot assigns each connection its own index, team and player ID.
            # Never infer those assignments from the thread order.
            # Phase 2 shares one cached field forecast, exactly as in the
            # simulator. Avoid decoding a 720-slice stream for every seat.
            if count == 1:
                bots[0].run(wants_match_communications=False, wants_ball_predictions=not phase_two)
            else:
                with ThreadPoolExecutor(max_workers=count, thread_name_prefix="Norm") as pool:
                    futures = [pool.submit(bot.run, wants_match_communications=False,
                                           wants_ball_predictions=not phase_two) for bot in bots]
                    for future in futures:
                        future.result()
        finally:
            # Retire normally saves on disconnect. Also flush after every
            # worker exits before a new process can acquire the model lock.
            if phase_two:
                session.flush_playtime()
            live = fleet.live if fleet else getattr(bots[0], "live", None)
            if live:
                live.save()
                if live.telemetry:
                    live.telemetry.close()
                    dashboard.cache_clear()


if __name__ == "__main__":
    main()
