"""Run Norm in the car assigned by a local RLBot v5 exhibition."""
import os
from ipaddress import ip_address
from math import isfinite

from rlbot import flat
from rlbot.managers import Bot

from arena import Car, Controls, Frame, Vec
from driver import Driver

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


class NormBot(Bot):
    def initialize(self):
        self.driver = Driver()
        self.previous: Frame | None = None
        self.last_touch = None
        self.last_output = flat.ControllerState()

    def stop_play(self):
        if self.previous is not None:
            self.driver.reset()
            self.previous = None
        self.last_touch = None
        return flat.ControllerState()

    def get_output(self, packet: flat.GamePacket) -> flat.ControllerState:
        info = packet.match_info
        now, phase = info.seconds_elapsed, info.match_phase
        players = packet.players
        teams = {team.team_index: team.score for team in packet.teams}
        if (not isfinite(now) or self.match_config.game_mode != flat.GameMode.Soccar
                or not 0 <= self.index < len(players) or teams.keys() != {0, 1}):
            return self.stop_play()
        player = players[self.index]
        if not player.is_bot or player.player_id != self.player_id or player.team != self.team:
            return self.stop_play()

        scores = (teams[0], teams[1])
        previous = self.previous
        if previous is not None:
            # A score may arrive after the goal explosion, when there is no
            # ball. Finish once, without learning from the replay or reset.
            elapsed = now - previous.time
            delta = scores[0] - previous.scores[0], scores[1] - previous.scores[1]
            if 0 <= elapsed <= 1 and (delta in ((1, 0), (0, 1))
                                      or (phase == Phase.Ended and delta == (0, 0))):
                self.driver.finish(scores)
                self.stop_play()
            elif phase == Phase.GoalScored and 0 <= elapsed <= 1:
                return flat.ControllerState()
            elif phase == Phase.Ended:
                self.driver.save()
            elif (elapsed < 0 or elapsed > 0.5 or delta != (0, 0)
                  or (phase == Phase.Kickoff and not previous.kickoff)):
                self.stop_play()

        if (phase not in (Phase.Kickoff, Phase.Active) or len(packet.balls) != 1
                or player.demolished_timeout > 0):
            return self.stop_play()
        if self.previous is not None and self.previous.time == now:
            return self.last_output

        # latest_touch persists across packets and can predate kickoff.
        touch = player.latest_touch
        touched = False
        if touch is not None and touch.ball_index == 0:
            stamp = touch.game_seconds
            touched = (self.previous is not None and self.previous.time - 0.01 <= stamp <= now + 0.01
                       and (self.last_touch is None or stamp > self.last_touch))
            self.last_touch = stamp

        ball = packet.balls[0].physics
        frame = Frame(now, car(self.index, player),
                      tuple(car(i, p) for i, p in enumerate(players) if i != self.index),
                      vector(ball.location), vector(ball.velocity), scores, touched,
                      phase == Phase.Kickoff, prediction(self.ball_prediction, now))
        self.last_output = output(self.driver.step(frame))
        self.previous = frame
        return self.last_output

    def retire(self):
        if hasattr(self, "driver"):
            self.driver.save()


if __name__ == "__main__":
    if not ip_address(os.getenv("RLBOT_SERVER_IP", "127.0.0.1")).is_loopback:
        raise SystemExit("Practice requires a local RLBot server.")
    NormBot(AGENT_ID).run(wants_match_communications=False, wants_ball_predictions=True)
