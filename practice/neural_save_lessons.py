"""Practice aerial saves on shots that beat the unassisted learner."""
from collections import OrderedDict, deque
from dataclasses import dataclass, replace
from math import atan2, cos, dist, hypot, sin
from random import Random

import numpy as np
import RocketSim as rs
import torch

from arena import Controls
from neural_aerial_teacher import Flight, _CLIMBS
from neural_air_lessons import encode_flight
from neural_features import INPUTS
from neural_model import NeuralTeam
from neural_play import ScriptedTeam, threat
from neural_save_focus import direct_threat, reset as reset_shot
from neural_trials import _car, reset_skill
from simulation import Simulation


@dataclass(frozen=True)
class _Shot:
    size: int
    slot: int
    seed: int
    low: bool = False

    def reset(self, sim):
        """Vary the shooting lane, pace, defending angle and follow-up pressure."""
        rng = Random(self.seed)
        u = rng.uniform
        sim.fresh_cars()
        if self.low:
            kind = "cross_post" if rng.random() < .67 else "low"
            if not reset_shot(sim, self.size, self.slot, rng, kind=kind):
                return None
            return u(10., 300.), (rng.randrange(5), rng.randrange(5))
        reset_skill(sim, self.size, self.slot, "defense", rng, .65)
        d = 1 - 2 * (self.slot % 2)
        side = rng.choice((-1, 1))
        x, y, z = u(-1850, 1850), -d*u(1100, 2220), u(130, 425)
        speed = u(1740, 2320)
        duration = (5120 + d*y)/speed
        vx = (u(-630, 630) - x)/duration
        vz = (u(245, 475) - z + 325*duration**2)/duration
        sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(x, y, z),
                                                vel=rs.Vec(vx, -d*speed, vz)))
        cy = -d*u(4010, 4620)
        crossing = x + vx*(y-cy)*d/speed
        cx = crossing - side*u(665, 1290)
        yaw = atan2(d*u(150, 430), crossing-cx) + u(-.52, .52)
        sim._cars[self.slot].set_state(_car(cx, cy, 17, yaw, u(230, 675), u(35, 95)))
        # An attacker follows the shot. The other cars can turn and react.
        rival = rng.choice(range(1 - self.slot % 2, self.size * 2, 2))
        rx, ry = x + u(-720, 720), y + d*u(510, 1390)
        angle = atan2(-5120*d - ry, crossing-rx) + u(-.27, .27)
        sim._cars[rival].set_state(_car(rx, ry, 17, angle, u(970, 1680), u(8, 75)))
        sim._observe()
        return u(10., 300.), (rng.randrange(5), rng.randrange(5))


def _proposals(steps):
    """Try short double jumps from actual pre-miss states, including lateral dives."""
    options = {}
    for start in range(2, min(len(steps), 14)):
        frame, _ = steps[start]
        me = frame.me
        if not me.grounded or me.pos[2] > 35 or me.boost < 18 or steps[start-1][1].jump:
            continue
        x, y, z = frame.ball
        vx, vy, vz = frame.velocity
        for age in range(8, 23):
            t = age/15
            travel = t * (1 - .015*t)
            target = x + vx*travel, y + vy*travel, z + vz*travel - 325*t*t
            if abs(target[1]) > 5000 or t > me.boost*.03:
                break
            dx = target[0] - me.pos[0] - t*me.vel[0]
            dy = target[1] - me.pos[1] - t*me.vel[1]
            along = dx*cos(me.yaw) + dy*sin(me.yaw)
            across = abs(dy*cos(me.yaw) - dx*sin(me.yaw))
            for pitch, run, rise, _, _ in _CLIMBS[age]:
                error = hypot(along-run-80, max(0., across-85*t), target[2]-rise-40)
                key = start, pitch
                if error < 210 and (key not in options or error < options[key][0]):
                    options[key] = error, Flight(t, target, 0, pitch)
    return [(start, flight) for (start, _), (_, flight) in
            sorted(options.items(), key=lambda item: item[1][0])[:3]]


def _trial(sim, shot, check, *, driver=None, prefix=(), flight=None):
    """Recreate the same play. Only the keeper's controls can be substituted."""
    setup = shot.reset(sim)
    if setup is None:
        return "other", []
    clock, scores = setup
    slot, side = shot.slot, shot.slot % 2
    allies = ScriptedTeam("defensive" if shot.seed % 2 else "control")
    rivals = ScriptedTeam("aggressive" if shot.seed % 3 else "control")
    sequence = []
    contact = None
    launched = boosted = False
    for tick in range(60):
        if tick % 8 == 0:
            check()
        frames = [sim.neural_frame(i, clock-tick/15) for i in range(shot.size*2)]
        frame = replace(frames[slot], scores=scores)
        controls = [None] * len(frames)
        controls[side::2] = allies(frames[side::2], tick == 0)
        controls[1-side::2] = rivals(frames[1-side::2], tick == 0)
        if driver is not None:
            command, = driver([frame], tick == 0)
        elif tick < len(prefix):
            command = prefix[tick][1]
        elif flight is not None:
            command = flight.action(frame, tick-len(prefix)) if contact is None else controls[slot]
        else:
            command = Controls()
        controls[slot] = command
        goal = sim.step_neural(*controls)
        after = sim.neural_frame(slot)
        if (after.me.demolished or sim._cars[slot].get_state().car_contact_cooldown_timer > 0
                or any(f.touched for i, f in enumerate(sim._frames) if i != slot)):
            break
        if goal:
            if after.scores[1-side]:
                return "conceded", sequence
            break
        if contact is not None:
            # A second hit cannot rescue a weak first clearance. Keep other
            # cars live, including the attacker chasing the rebound.
            if after.touched or threat(after, -after.me.direction) > .08:
                break
            if tick-contact >= 15:
                if ((after.ball[1]-origin)*after.me.direction > 500 and not direct_threat(after)
                        and not any(c.team != side and dist(c.pos, after.ball) < 420 for c in after.others)):
                    return "safe", sequence
                break
            continue
        sequence.append((frame, command))
        launched |= frame.me.grounded and command.jump and not after.me.grounded
        boosted |= not frame.me.grounded and command.boost and frame.me.boost > 0
        if after.touched:
            if not direct_threat(frame) or after.velocity[1]*after.me.direction < 400:
                break
            if not shot.low and (not launched or not boosted or after.me.grounded or after.me.pos[2] < 200
                                 or min(frame.ball[2], after.ball[2]) < 270):
                break
            contact, origin = tick, after.ball[1]
    return "other", sequence


class SaveLessons:
    """Keep only verified recoveries from a miss. Never replace match inputs."""
    def __init__(self):
        self.fields = {}
        self.paths = OrderedDict()
        self.retained = deque(maxlen=64)

    @torch.inference_mode()
    def retain(self, actor, rng, counts, check):
        """Rehearse genuine lower saves so a high threat doesn't teach jumping at every shot."""
        size = rng.choices((1, 2, 3), (1, 2, 3))[0]
        shot = _Shot(size, rng.randrange(2*size), (1 << 85) | rng.getrandbits(63), low=True)
        if size not in self.fields:
            self.fields[size] = Simulation(shot.seed, size, reference=True)
        sim = self.fields[size]
        result, steps = _trial(sim, shot, check, driver=NeuralTeam(actor))
        if result != "safe" or _trial(sim, shot, check)[0] != "conceded":
            return
        path = encode_flight(steps, steps[0][0].scores, start=2)
        if path is not None:
            self.retained.append(path)
            counts["save_keep_verified"] += 1

    def lower(self, n, rng):
        if n <= 0 or len(self.retained) < 8:
            return None
        rows = [(x[i], y[i]) for x, y in self.retained for i in range(len(x))]
        x = np.zeros((n, INPUTS), np.float32)
        y = np.full((n, 8), -1, np.int64)
        rng.shuffle(rows)
        for slot, (state, command) in zip(rng.sample(range(n), n), rows):
            x[slot], y[slot] = state, command
        return x, y

    @torch.inference_mode()
    def practice(self, actor, rng, counts, check):
        check()
        size = rng.choices((1, 2, 3), (1, 2, 3))[0]
        shot = _Shot(size, rng.randrange(2*size), (1 << 84) | rng.getrandbits(63))
        if size not in self.fields:
            self.fields[size] = Simulation(shot.seed, size, reference=True)
        sim = self.fields[size]
        shot.reset(sim)
        if not direct_threat(sim.frame(shot.slot)) or shot in self.paths:
            return
        counts["save_lesson_attempts"] += 1
        outcome, steps = _trial(sim, shot, check, driver=NeuralTeam(actor))
        if outcome == "safe":
            counts["save_lesson_student"] += 1
        if outcome != "conceded":
            return
        for start, flight in _proposals(steps):
            result, save = _trial(sim, shot, check, prefix=steps[:start], flight=flight)
            if result != "safe":
                continue
            if _trial(sim, shot, check)[0] != "conceded":
                return
            path = encode_flight(save, save[0][0].scores, start=start)
            if path is not None:
                self.paths[shot] = path
                if len(self.paths) > 128:
                    self.paths.popitem(last=False)
                counts["save_lesson_verified"] += 1
                counts["save_lesson_frames"] += len(path[0])
                return

    def sample(self, n, rng):
        if n <= 0 or len(self.paths) < 8:
            return None
        x = np.zeros((n, INPUTS), np.float32)
        y = np.full((n, 8), -1, np.int64)
        slots = rng.sample(range(n), n)
        for states, actions in rng.sample(list(self.paths.values()), len(self.paths)):
            # Vary early pitch and teach the held jump, release, neutral
            # second press and steering through contact. Leave driving alone.
            for i in (0, rng.randrange(1, 3), 3, 4, rng.randrange(5, len(states))):
                slot = slots.pop()
                x[slot], y[slot, 2:7] = states[i], actions[i, 2:7]
                if not slots:
                    return x, y
        return x, y
