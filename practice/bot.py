"""Run one independent driver per car assigned by the local RLBot v5 server."""
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from ipaddress import ip_address
from math import isfinite

from rlbot import flat
from rlbot.interface import RLBOT_SERVER_IP, RLBOT_SERVER_PORT
from rlbot.managers import Bot

from arena import Car, Controls, Frame, Vec
from driver import Driver, LiveLearning
from fleet import Fleet, driving_lock
from neural_live import NeuralSeat, balanced_size
from telemetry import dashboard

AGENT_ID = "norm/practice"
Phase = flat.MatchPhase


def vector(value: flat.Vector3) -> Vec:
    return value.x, value.y, value.z


def car(index: int, player: flat.PlayerInfo) -> Car:
    body = player.physics
    rot = body.rotation
    return Car(index, player.team, vector(body.location), vector(body.velocity),
               rot.yaw, player.boost, player.air_state == flat.AirState.OnGround,
               rot.pitch, rot.roll, player.demolished_timeout > 0, vector(body.angular_velocity))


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
    """Require exactly six of our local custom bots, with no guests or other bots."""
    if (len(players) != 6 or len(configuration.player_configurations) != 6
            or sum(p.team == 0 for p in players) != 3 or sum(p.team == 1 for p in players) != 3):
        return None
    names = {"Norm" if n == 1 else f"Norm {n}": n for n in range(1, 7)}
    expected = {}
    for p in configuration.player_configurations:
        bot = p.variety
        if not isinstance(bot, flat.CustomBot) or bot.agent_id != AGENT_ID or bot.name not in names:
            return None
        expected[p.player_id, p.team] = names[bot.name]
    if (len({p.player_id for p in players}) != 6 or set(expected.values()) != set(names.values())
            or any(not p.is_bot or (p.player_id, p.team) not in expected for p in players)):
        return None
    return tuple(sorted((pid, team, n) for (pid, team), n in expected.items()))


class NormBot(Bot):
    def __init__(self, agent_id, fleet=None):
        super().__init__(agent_id)
        self.fleet = fleet

    def initialize(self):
        with self.fleet.lock if self.fleet else nullcontext():
            self.driver = Driver(fleet=self.fleet) if self.fleet else Driver()
            live = self.driver.live
            self.neural = NeuralSeat(live) if isinstance(live, LiveLearning) else None
        self.drove_neural = False
        self.previous: Frame | None = None
        self.last_touch = None
        self.last_output = flat.ControllerState()

    def stop_play(self, boundary=False):
        if self.fleet:
            self.fleet.playing.discard(self.driver)
        if self.neural:
            if self.drove_neural:
                self.neural.approved.report(self.neural, None, self.previous.time)
            self.neural.reset(boundary)
        self.drove_neural = False
        if self.previous is not None:
            self.driver.reset()
            self.previous = None
        self.last_touch = None
        return flat.ControllerState()

    def finish_play(self, scores):
        if not self.drove_neural:
            self.driver.finish(scores)
            return
        # Keep actual goal counts. Never update scripted decisions or their
        # rewards for actions selected by the separate neural controller.
        live = self.driver.live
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
            self.fleet.finished(self.driver)
        else:
            self.driver.save()

    def get_output(self, packet: flat.GamePacket) -> flat.ControllerState:
        if not hasattr(self, "driver"):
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
                self.fleet.remove(self.driver)
            return self.stop_play()
        player = players[self.index]
        if not player.is_bot or player.player_id != self.player_id or player.team != self.team:
            if self.fleet:
                self.fleet.remove(self.driver)
            return self.stop_play()

        scores = (teams[0], teams[1])
        if phase == Phase.Ended and self.neural and self.fleet:
            # Rematches can keep the same six identities and game clock.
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
                self.driver.save()
            elif (elapsed < 0 or elapsed > 0.5 or delta != (0, 0)
                  or (phase == Phase.Kickoff and not previous.kickoff)):
                self.stop_play(boundary=elapsed < 0 or delta != (0, 0) or phase == Phase.Kickoff)

        if (phase not in (Phase.Kickoff, Phase.Active) or len(packet.balls) != 1
                or player.demolished_timeout > 0):
            return self.stop_play(boundary=phase in (Phase.Countdown, Phase.Replay, Phase.Ended))
        if self.previous is not None and self.previous.time == now:
            if self.drove_neural and self.neural.size != balanced_size(players):
                return self.stop_play()
            return self.last_output
        if self.fleet and not self.fleet.confirm(self.driver, players, self.index, now, scores):
            return self.stop_play()

        # latest_touch persists across packets and can predate kickoff.
        touch = player.latest_touch
        touched = False
        if touch is not None and touch.ball_index == 0:
            stamp = touch.game_seconds
            touched = (self.previous is not None and self.previous.time - 0.01 <= stamp <= now + 0.01
                       and (self.last_touch is None or stamp > self.last_touch))
            self.last_touch = stamp

        ball = packet.balls[0].physics
        remaining = None if info.is_unlimited_time else 0. if info.is_overtime else info.game_time_remaining
        frame = Frame(now, car(self.index, player),
                      tuple(car(i, p) for i, p in enumerate(players) if i != self.index),
                      vector(ball.location), vector(ball.velocity), scores, touched,
                      phase == Phase.Kickoff, prediction(self.ball_prediction, now),
                      spin=vector(ball.angular_velocity), flip_available=flip(player),
                      pads=pads(self.field_info, packet), remaining=remaining)
        if self.neural and self.fleet:
            trial = self.neural.approved.exhibition
            if len(players) == 6 or trial.roster is not None:
                trial.configure(exhibition_roster(self.match_config, players), now, scores)
        choice = self.neural.step(frame, self.player_id) if self.neural else None
        if choice is None:
            choice = self.driver.step(frame)
            self.drove_neural = False
        else:
            live = self.driver.live
            live.check_pause(now)
            if not self.drove_neural and live.report_runtime:
                live.telemetry.runtime(None)
            live.publish(now, self.fleet.copies() if self.fleet else None)
            self.drove_neural = True
        self.last_output = output(choice)
        if self.neural:
            generation = self.neural.model[0] if self.drove_neural else None
            self.neural.approved.report(self.neural, generation, now)
        self.previous = frame
        return self.last_output

    def retire(self):
        if hasattr(self, "driver"):
            with self.fleet.lock if self.fleet else nullcontext():
                if self.drove_neural:
                    self.neural.approved.report(self.neural, None, self.previous.time)
                if self.fleet:
                    self.fleet.remove(self.driver)
                self.driver.save()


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
    if len(requested) != 1 or requested not in "12345678":
        raise SystemExit("NORM_CARS must be between 1 and 8.")
    count = int(requested)
    with driving_lock():
        fleet = Fleet() if count > 1 else None
        bots = [NormBot(AGENT_ID, fleet) for _ in range(count)]
        try:
            # RLBot assigns each connection its own index, team and player ID.
            # Never infer those assignments from the thread order.
            if count == 1:
                bots[0].run(wants_match_communications=False, wants_ball_predictions=True)
            else:
                with ThreadPoolExecutor(max_workers=count, thread_name_prefix="Norm") as pool:
                    futures = [pool.submit(bot.run, wants_match_communications=False,
                                           wants_ball_predictions=True) for bot in bots]
                    for future in futures:
                        future.result()
        finally:
            # Retire normally saves on disconnect. Also flush after every
            # worker exits before a new process can acquire the model lock.
            live = fleet.live if fleet else getattr(getattr(bots[0], "driver", None), "live", None)
            if live:
                live.save()
                if live.telemetry:
                    live.telemetry.close()
                    dashboard.cache_clear()


if __name__ == "__main__":
    main()
