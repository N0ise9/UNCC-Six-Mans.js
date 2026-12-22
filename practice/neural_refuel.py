"""Learn a short boost pickup on the way back to a useful supporting position."""
from collections import OrderedDict
from dataclasses import dataclass, replace
from math import atan2, cos, dist, hypot, remainder, sin, tau
from random import Random

import numpy as np
import RocketSim as rs
import torch

from arena import Controls
from neural_coordination import nearest_pads, support_lane
from neural_features import History, INPUTS, labels
from neural_model import NeuralTeam
from neural_play import ScriptedTeam, rotation, threat
from neural_tactics import _pickup
from neural_trials import _car
from simulation import Simulation


@dataclass(frozen=True)
class _Run:
    size: int
    slot: int
    kind: str
    seed: int

    def reset(self, sim):
        """Vary both wings and the incoming heading, support depth and challenge."""
        rng = Random(self.seed)
        u, d = rng.uniform, 1-2*(self.slot % 2)
        wing = rng.choice((-1, 1))
        sim.fresh_cars()
        sim._begin(False)
        if self.kind == "corner":
            x, y = 3072, -4096
            cx, cy = u(3410, 3730), y + u(670, 1090)
        elif self.kind == "mid":
            x, y = 3584, 0
            cx, cy = u(3530, 3840), u(550, 940)
        else:
            x, y = rng.choice(((2048, -1036), (1788, -2300), (1024, 0), (940, -3308)))
            cx, cy = x + u(30, 520), y + u(440, 740)
        x, y, cx, cy = wing*x, d*y, wing*cx, d*cy
        # Build different plays around a recovering defender. The return
        # target follows the visible play, never a hidden random waypoint.
        bx, by = wing*u(-1850, 1280), cy+d*u(380, 1190)
        sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(bx, by, rs.RLConst.BALL_REST_Z),
                                               vel=rs.Vec(u(-815, 815), d*u(-440, 920), u(0, 480))))
        team = self.slot % 2
        mates = iter(((bx+u(-540, 540), by-d*u(300, 850)),
                      (-wing*u(670, 1740), by+d*u(250, 1160))))
        rivals = iter(((bx+u(-790, 790), by+d*u(530, 1380)),
                       (-wing*u(1450, 2300), d*u(2810, 3890)), (wing*u(540, 1430), d*u(3950, 4600))))
        for i, car in enumerate(sim._cars):
            if self.slot == i:
                yaw = atan2(y-cy, x-cx) + rng.choice((-1, 1))*u(.24, .66)
                state = _car(cx, cy, 17, yaw, u(540, 1180), rng.choice((0, u(1, 24))))
                state.ang_vel = rs.Vec(0, 0, u(-1.2, 1.2))
            else:
                px, py = next(mates if i%2 == team else rivals)
                yaw = atan2(by-py, bx-px) + u(-.44, .44)
                state = _car(px, py, 17, yaw, u(380, 1480), u(8, 87))
            car.set_state(state)
        sim._observe()
        return (x, y), _cover(sim, self.slot), u(15, 300), (rng.randrange(5), rng.randrange(5))


def _cover(sim, slot):
    role = rotation(sim._frames[slot % 2::2])[slot//2]
    if role in ("second", "last"):
        return support_lane(sim.frame(slot), role)[:2]
    return None


def _drive(me, target, exiting):
    dx, dy = target[0]-me.pos[0], target[1]-me.pos[1]
    angle = remainder(atan2(dy, dx)-me.yaw, tau)
    turn = angle-.10*me.angular[2]
    speed = cos(me.yaw)*me.vel[0]+sin(me.yaw)*me.vel[1]
    return Controls(throttle=float(speed < 1310 or exiting), steer=float((turn > .067)-(turn < -.067)),
                    boost=exiting and me.boost > 30 and abs(angle) < .25 and speed < 1780)


def _trial(sim, run, check, *, driver=None, idle=False):
    """Require this seat's pickup, momentum and prompt return. Reject failed cover."""
    pad, lane, clock, scores = run.reset(sim)
    slot, side = run.slot, run.slot % 2
    initial = sim.neural_frame(slot)
    start = initial.me
    big = run.kind != "small"
    # Only the nearest pad of each type is observable. Skip long detours
    # and hidden targets even if the scripted driver could reach them.
    nearest = nearest_pads(initial)[big]
    if lane is None or nearest is None:
        return "ineligible", []
    extra = dist(start.pos[:2], pad) + dist(pad, lane) - dist(start.pos[:2], lane)
    if nearest[:2] != pad or nearest[3] > 0 or extra > (500 if big else 160):
        return "ineligible", []
    expected = (start.id, big, *pad)
    pickups = set()
    mates = ScriptedTeam("control" if run.seed % 2 else "aggressive")
    rivals = ScriptedTeam("aggressive" if run.seed % 3 else "control")
    path, picked = [], None
    sim._arena.set_boost_pickup_callback(_pickup, pickups)
    try:
        for tick in range(34):
            if tick % 8 == 0:
                check()
            frames = [sim.neural_frame(i, clock-tick/15) for i in range(2*run.size)]
            frame = replace(frames[slot], scores=scores)
            me = frame.me
            controls = [None]*len(frames)
            controls[side::2] = mates(frames[side::2], tick == 0)
            controls[1-side::2] = rivals(frames[1-side::2], tick == 0)
            if idle:
                command = Controls()
            elif driver is not None:
                command, = driver([frame], tick == 0)
            else:
                exit_line = picked is not None or dist(me.pos[:2], pad) < (272 if big else 165)
                command = _drive(me, lane if exit_line else pad, picked is not None)
            path.append((frame, command))
            controls[slot] = command
            if sim.step_neural(*controls):
                break
            lane = _cover(sim, slot)
            after = sim.frame(slot)
            car = after.me
            if (lane is None or car.demolished or after.touched
                    or sim._cars[slot].get_state().car_contact_cooldown_timer > 0
                    or threat(after, -car.direction) > .08 or (after.ball[1]-car.pos[1])*car.direction <= 0
                    or any(p[0] == car.id and p != expected for p in pickups)):
                break
            if picked is None:
                if tick >= 22:
                    if idle and expected not in pickups:
                        return "clear", path
                    break
                if expected not in pickups:
                    continue
                if idle:
                    return "passive", path
                if (tick < 3 or car.boost-me.boost < (50 if big else 8)
                        or hypot(*car.vel[:2]) < 760 or not any(c.steer for _, c in path)):
                    break
                picked = tick
            if tick-picked < 10:
                continue
            # Drive through the pad and back toward support. Sitting on it
            # or overshooting into the wall cannot qualify as a lesson.
            dx, dy = lane[0]-car.pos[0], lane[1]-car.pos[1]
            gap = hypot(dx, dy)
            closing = (car.vel[0]*dx + car.vel[1]*dy)/max(1., gap)
            if (car.grounded and car.pos[2] < 45 and closing > 860
                    and car.boost-start.boost >= (42 if big else 7)
                    and gap+475 < dist(pad, lane) and gap+730 < dist(start.pos[:2], lane)
                    and (after.ball[1]-car.pos[1])*car.direction > 360):
                return "ready", path
            break
    finally:
        sim._arena.set_boost_pickup_callback(None)
    return "miss", path


def _encode(path, *, routes=False):
    history = History(routes=routes)
    rows, targets = [], []
    previous = None
    for frame, command in path:
        rows.append(history.observe(frame, previous))
        previous = command
        targets.append(labels(dict(throttle=command.throttle, steer=command.steer,
                                   boost=command.boost) if frame.me.boost > 0 else
                              dict(throttle=command.throttle, steer=command.steer)))
    x = np.stack([np.concatenate((row, rows[max(0, i-2)])) for i, row in enumerate(rows)])
    return x, np.asarray(targets, np.int64)


class RefuelLessons:
    """Only ordinary match observations, never the planned route."""
    def __init__(self):
        self.fields = {}
        self.paths = OrderedDict()

    @torch.inference_mode()
    def practice(self, actor, rng, counts, check):
        check()
        size = rng.choice((2, 3, 3))
        run = _Run(size, rng.randrange(2*size), rng.choice(("corner", "mid", "small")),
                   (1 << 86) | rng.getrandbits(63))
        if size not in self.fields:
            self.fields[size] = Simulation(run.seed, size, reference=True)
        sim = self.fields[size]
        if run in self.paths:
            return
        result, _ = _trial(sim, run, check, driver=NeuralTeam(actor))
        if result == "ineligible":
            return
        counts["refuel_attempts"] += 1
        if result == "ready":
            if _trial(sim, run, check, idle=True)[0] == "clear":
                counts["refuel_student"] += 1
            return
        result, path = _trial(sim, run, check)
        if result != "ready" or _trial(sim, run, check, idle=True)[0] != "clear":
            return
        self.paths[run] = _encode(path, routes=getattr(actor, "uses_routes", False))
        if len(self.paths) > 128:
            self.paths.popitem(last=False)
        counts["refuel_verified"] += 1
        counts["refuel_big"] += int(run.kind != "small")
        counts["refuel_frames"] += len(path)

    def sample(self, n, rng):
        if n <= 0 or len(self.paths) < 8:
            return None
        rows = [(x[i], y[i]) for x, y in self.paths.values() for i in range(len(x))]
        x = np.zeros((n, INPUTS), np.float32)
        y = np.full((n, 8), -1, np.int64)
        rng.shuffle(rows)
        for slot, (state, command) in zip(rng.sample(range(n), n), rows):
            x[slot], y[slot] = state, command
        return x, y
