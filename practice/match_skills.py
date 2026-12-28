"""Read-only Academy motor policies for the offline match selector.

The caller supplies its own tactical decision each tick. No drill start,
target labels, scripted teacher actions or simulation internals are used.
The export contains the certified neural motor weights, driving policy and
online calibrations. Scenario-specific offline searches are not run here.
"""
from collections import deque
from functools import lru_cache
import json
from math import atan2, cos, dist, hypot, pi, sin
import os
from pathlib import Path
import tempfile

import numpy as np

from academy_suite import ORDER
from arena import Controls
from match_context import Context
import match_contact
import match_flight
import match_guard
import match_kickoff
from match_support import settle_support
from match_flight import local as _local
from match_travel import travel
from match_attack import STRIKE, diagonal, dodge_time
from match_execution import _AIR, _FLIP, _HOLD, _PAD, _SAVE, _STOP, TIMING, BOOST, PACE, adjust, approach
from neural_features import INPUTS, OBJECTIVES, V3_WIDTH, commands
from neural_intercept import intercepts
from neural_kickoff import kickoff_role
from neural_position import position_role


def _linear(name, sizes, layers):
    return [(f"{name}.{index}.{suffix}", "<f4", shape)
            for index, n, m in zip(layers, sizes, sizes[1:])
            for suffix, shape in (("weight", (m, n)), ("bias", (m,)))]


# Fixed layout allows all rollout processes to map the same read-only pages.
# No optimizer tensors, gameplay samples or pickled objects cross this boundary.
_LAYOUT = np.dtype([
    ("key", "S32"), ("run", "<i8"), ("generation", "<i8"),
    ("driver.neutral", "<f4"), ("driver.release_distance", "<f4"), ("driver.turn_clearance", "<f4"),
    *_linear("driver.net", (8, 128, 128, 64, 2), (0, 2, 4, 6)),
    *_linear("driver.pedals", (8, 64, 64, 2), (0, 2, 4)),
    *_linear("net", (INPUTS+2, 256, 128, 24), (0, 3, 5)),
    ("net.1.weight", "<f4", 256), ("net.1.bias", "<f4", 256), ("prior", "<f4", (8, 3)),
    ("steering.weights", "<f8", 9), ("landing.gains", "<f8", (3, 2)),
    ("opening.counts", "<i8", (5, 42)), ("opening.poses", "<f4", (5, 42, 15)),
    ("opening.responses", "<f4", (5, 42, 8)),
])
_INDEX = {k: i for i, k in enumerate(ORDER)}


def _status(root):
    data = json.loads((root / "status.json").read_bytes())
    suite = data["suite"]
    if (data["phase"] != "mastered" or not suite["finished"] or
            tuple(suite["completed"]) != ORDER or suite["active"] != ORDER[-1]):
        raise ValueError("Match training requires the entire completed Academy")
    return data["generation"]


@lru_cache(maxsize=2)
def _certificate(root, key):
    # Only the trainer imports Torch. The existing validator checks the exact
    # course, run, model shapes, independent exams and retained qualifications.
    import torch
    from academy_model import Driver
    from academy_train import load, GROUND, EXAM
    from academy_recall import Certificate, _load
    packed = np.zeros(1, dtype=_LAYOUT)
    row = packed[0]
    row["key"] = key.encode()
    if key == "driving":
        data = load(root / "ground-7.pt")
        stage = data["curriculum"]
        if (stage["level"] != len(GROUND.levels) or len(stage["graduation"]) != len(GROUND.exams)
                or not all(GROUND.graduation_passes(e, EXAM) for e in stage["graduation"])):
            raise ValueError("No qualifying final driving certificate")
        with torch.random.fork_rng(devices=[]):
            driver = Driver(precision=True)
        driver.load_state_dict(data["model"])
        weights = driver.state_dict(prefix="driver.")
        run, generation = data["run"], data["generation"]
    else:
        run = int(_certificate(root, "driving")["run"])
        folder = root / "mechanics" / key
        if key == "air_bump" and (folder / "course-2").is_dir():
            folder = folder / "course-2"
        path = folder / "level-7.pt"
        generation = torch.load(path, map_location="cpu", weights_only=True)["report"]["generation"]
        actor = _load(key, Certificate(path, run, generation), path.stat().st_mtime_ns)
        weights = actor.state_dict()
    row["run"], row["generation"] = run, generation
    for name in _LAYOUT.names[3:]:
        if key == "driving" and not name.startswith("driver."):
            continue
        array = weights[name].detach().cpu().numpy()
        if array.shape != row[name].shape or not np.isfinite(array).all():
            raise ValueError(f"Invalid Academy weight {key} {name}")
        row[name] = array
    packed.flags.writeable = False
    return packed[0]


def _filename(export, generation):
    return export / f"certified-motors-v1-{generation}.npy"


@lru_cache(maxsize=1)
def _mapped(path):
    rows = np.load(path, mmap_mode="r", allow_pickle=False)
    if (rows.dtype != _LAYOUT or rows.shape != (len(ORDER),) or
            tuple(rows["key"].astype(str)) != ORDER or np.any(np.diff(rows["generation"]) <= 0)
            or np.any(rows["run"] != rows["run"][0])):
        raise ValueError("Incompatible Academy motors")
    return rows


@lru_cache(maxsize=1)
def _catalogue(root, export, generation):
    if export is None:
        return None
    rows = _mapped(_filename(export, generation))
    if rows["generation"][-1] != generation:
        raise ValueError("Motor catalogue does not match Academy graduation")
    return rows


def _validate(root, export):
    generation = _status(root)
    _certificate.cache_clear()
    _catalogue.cache_clear()
    _mapped.cache_clear()
    path = _filename(export, generation) if export else None
    rows = _mapped(path) if path and path.is_file() else None
    # A new file is staged only after all certificates have passed. Old
    # exports are immutable and are checked against the source on every run.
    fresh = np.empty(len(ORDER), dtype=_LAYOUT) if path and rows is None else None
    previous = 0
    for i, key in enumerate(ORDER):
        record = _certificate(root, key)
        if i == 0:
            run = int(record["run"])
        if int(record["run"]) != run or record["key"] != key.encode():
            raise ValueError(f"Mismatched Academy certificate {key}")
        if int(record["generation"]) <= previous:
            raise ValueError(f"Out-of-order Academy certificate {key}")
        previous = int(record["generation"])
        if rows is not None and record.tobytes() != rows[i].tobytes():
            raise ValueError(f"Academy motor export does not match {key}")
        if fresh is not None:
            fresh[i] = record
    if previous != generation:
        raise ValueError("Graduation generation and final certificate disagree")
    if fresh is not None:
        export.mkdir(parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(dir=export, delete=False)
        temp = Path(handle.name)
        try:
            with handle:
                np.save(handle, fresh, allow_pickle=False)
                handle.flush()
                os.fsync(handle.fileno())
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return {"run": int(record["run"]), "generation": generation, "count": len(ORDER)}


def _linear_eval(w, x, name):
    return w[name+".weight"] @ x + w[name+".bias"]


def _silu(x):
    return x / (1.+np.exp(-np.clip(x, -80., 80.)))


def _clip(value):
    return max(-1., min(1., float(value)))


def _drive(w, x, y, forward, lateral, spin):
    """Single-car, float32 port of academy_model.Driver in evaluation mode."""
    side = -1. if y < 0. else 1.
    distance = hypot(x, y)
    angle = atan2(abs(y), x)
    a = np.array((angle, min(angle, .5)*4., distance/2500., min(distance/400., 1.5),
                  forward/1200., lateral*side/450., spin*side/4., forward**2/1440000.), np.float32)
    for layer in ("driver.net.0", "driver.net.2", "driver.net.4"):
        a = _silu(_linear_eval(w, a, layer))
    pedal, steer = _linear_eval(w, a, "driver.net.6")
    a = np.array((distance/3., distance/20., distance/100., forward/30., forward/150.,
                  (distance-forward/15.)/20., x/5., lateral*side/80.), np.float32).clip(-2., 2.)
    for layer in ("driver.pedals.0", "driver.pedals.2"):
        a = _silu(_linear_eval(w, a, layer))
    adjust, coast = _linear_eval(w, a, "driver.pedals.4")
    pedal += adjust
    if coast > 0. or (distance < w["driver.release_distance"] and forward**2+lateral**2 < 625):
        pedal = 0.
    if 80. < distance < w["driver.turn_clearance"] and x < .2*distance:
        pedal, steer = 1., 0.
    return (0. if abs(pedal) <= w["driver.neutral"] else _clip(pedal), _clip(steer*side))


def _logits(w, x):
    """Match Player.forward, including the two original driving features."""
    advice = (0., 0.)
    if x[35]:
        dx, dy = x[9:11]*5200.
        vx, vy = x[22:24]*2300.
        c, s = x[25:27]/max(1e-12, hypot(*x[25:27]))
        advice = _drive(w, dx*c+dy*s, dy*c-dx*s, vx*c+vy*s, vy*c-vx*s, x[33]*6.)
    z = _linear_eval(w, np.concatenate((x, np.asarray(advice, np.float32))), "net.0")
    z -= z.mean()
    z /= np.sqrt((z*z).mean()+1e-5)
    z = _silu(z*w["net.1.weight"] + w["net.1.bias"])
    z = _silu(_linear_eval(w, z, "net.3"))
    return _linear_eval(w, z, "net.5").reshape(8, 3) + w["prior"]


def _decode(logits):
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite Academy motor output")
    # Same fractional label decoding as academy_steering.analog_axes.
    actions = logits.argmax(axis=1).astype(np.float32)
    actions[5:] = logits[5:, :2].argmax(axis=1)
    values = logits[:5]
    prob = np.exp(values-values.max(axis=1, keepdims=True))
    prob /= prob.sum(axis=1, keepdims=True)
    neg, neutral, pos = prob.T
    strong, other = np.maximum(neg, pos), np.minimum(neg, pos)
    weak = np.minimum(neutral, strong)
    blend = ((weak > .08) & (other < .08) & (other < .5*strong)) | ((weak > .01) & (other < .15*weak))
    actions[:5][blend] = 1. + (np.where(neg > pos, -strong, strong)/(neutral+strong))[blend]
    return commands(actions)


def _opening(w, x):
    pose = np.concatenate((x[19:22]*104., x[22:25]*10., x[25:31], x[[35, 6, V3_WIDTH+5]]))
    delta = np.square(w["opening.poses"] - pose).sum(axis=-1)
    delta[w["opening.counts"] < 4] = np.inf
    idx = np.unravel_index(delta.argmin(), delta.shape)
    if delta[idx] < .16:
        return match_kickoff.response(w, idx)


def _calibrate(w, x, steering):
    """Apply the learned final-approach correction from academy_steering."""
    c, s = x[25], x[26]
    def local(i, scale):
        return (c*x[i]+s*x[i+1])*scale, (c*x[i+1]-s*x[i])*scale
    ahead, side = local(9, 5200.)
    if not 140 < ahead < 650 or abs(side) >= .28*ahead:
        return steering
    speed, slip = local(22, 2300.)
    forward, drift = local(12, 6000.)
    closing = speed-forward
    weights = w["steering.weights"]
    if speed <= 1200 or closing <= 600 or not weights.any():
        return steering
    travel = max(0., ahead-145.)
    ticks = 30*travel / (closing+(closing**2+1960*travel)**.5)
    if ticks <= .94:
        return steering
    extra = .5+(ticks-2)/.18 if abs(ticks-2) < .09 else max(0., ticks//1-1.)
    remaining = max(120., ahead-closing/15.)
    turn = (side*15. + drift*(1.+extra) - slip) / remaining
    base = np.array((turn, x[33]*6, slip/100.))
    return _clip(np.concatenate((base, base*((speed-1750.)/500.), base*(300./remaining-1.))) @ weights)


def _recover(w, car, action):
    # Match the attitude and angular rates used to fit the landing gains.
    vx, vy, _ = car.vel
    wx, wy, wz = car.angular
    c, s = cos(car.yaw), sin(car.yaw)
    slip = vy*c-vx*s
    yaw = 0. if hypot(vx, vy) < 1. else atan2(0. if abs(slip) < 1e-4 else slip, vx*c+vy*s)
    angles = (car.pitch, yaw, car.roll)
    rates = (wx*s-wy*c, wz, -((wx*c+wy*s)*cos(car.pitch)+wz*sin(car.pitch)))
    pitch, yaw, roll = [
        _clip(angle*g[0] + rate*g[1]) if g[0] or g[1] else fallback
        for g, angle, rate, fallback in zip(w["landing.gains"], angles, rates,
                                            (action.pitch, action.yaw, action.roll))]
    if abs(angles[2]) < .03 and abs(rates[2]) < .45:
        roll = 0.
    return Controls(throttle=1., pitch=pitch, yaw=yaw, roll=roll)


def _flight(car, target, seconds, a):
    # Aim the thrust vector at the velocity change needed by intercept.
    t = max(.12, min(1.2, seconds))
    x, y, z = car.pos
    vx, vy, vz = car.vel
    f, r, u = _local(car, (target[0]-x)/t-vx, (target[1]-y)/t-vy, (target[2]-z)/t-vz+325*t)
    spin, pitch_rate, yaw_rate = _local(car, *car.angular)
    yaw, pitch = atan2(r, f), atan2(u, hypot(f, r))
    # Positive pitch and roll rotate about the negative right and forward axes.
    return Controls(1., pitch=_clip(3.*pitch+.13*pitch_rate+.3*a.pitch),
                    yaw=_clip(3.*yaw-.18*yaw_rate+.3*a.yaw),
                    roll=_clip(a.roll+.055*spin*(1.-abs(a.roll))),
                    boost=car.boost > 0 and hypot(yaw, pitch) < .56 and hypot(f, r, u) > 130)


def _aim(car, target):
    x, y, z = car.pos
    dx, dy = target[0]-x, target[1]-y
    if abs(car.pitch)+abs(car.roll) < .08:
        c, s = cos(car.yaw), sin(car.yaw)
        return dx*c+dy*s, dy*c-dx*s, car.angular[2]
    forward, right, _ = _local(car, dx, dy, target[2]-z)
    return forward, right, _local(car, *car.angular)[2]


def _heading(turn, spin):
    return _clip(4.*turn-.31*spin)


def _close_contact(frame, hit, precise=False):
    """At high closing speed avoid a one-sample skip past a reachable ball.

    The team race estimates the earliest turn from rest. During a final
    approach we can instead extrapolate the car's current closing speed
    and the ball's drift over the last fraction of a second.
    """
    me = frame.me
    dx, dy = frame.ball[0]-me.pos[0], frame.ball[1]-me.pos[1]
    gap = hypot(dx, dy)
    if not 110 < gap < 1750 or frame.ball[2] > 300 or not me.grounded:
        return hit.point
    vx, vy, vz = frame.velocity
    speed = ((me.vel[0]-vx)*dx+(me.vel[1]-vy)*dy)/gap
    if speed < 400:
        return hit.point
    accel = 900. if me.boost > 0 and hypot(*me.vel) < 2000 else 0.
    t = 2*(gap-110)/(speed + (speed*speed+2*accel*(gap-110))**.5)
    if precise:
        drift = abs((me.vel[0]-vx)*dy-(me.vel[1]-vy)*dx)*t/gap
        if drift > 125 or (t > .22 and abs(hit.time-t) > .23):
            return hit.point
    bx, by = frame.ball[0]+vx*t, frame.ball[1]+vy*t
    if t > .95 or abs(bx) > 3960 or abs(by) > 5020 or frame.ball[2]+vz*t-325*t*t > 235:
        return hit.point
    return bx, by, max(93., frame.ball[2]+vz*t-325*t*t)


def _target(frame, key, hit, role, destination=None, precise=False):
    """Translate match intent into an approach point in native coordinates."""
    from neural_coordination import support_lane
    from neural_pressure import protection

    me = frame.me
    d = me.direction
    x, y, z = hit.point if key in _SAVE else _close_contact(frame, hit, precise)
    if key == "positioning" or (key == "joint_pass" and role != "first"):
        return protection(frame, role) or support_lane(frame, role)
    if key in ("defense", "fake_challenge"):
        cover = protection(frame, role)
        if cover:
            return cover
        # Drop inside the path from ball to net. On a fake show pressure
        # nearer the ball but stay far enough back to turn out.
        depth = hypot(x, y + 5120*d)
        t = min(.87, (700. if key == "fake_challenge" else 1800.) / max(1., depth))
        return x*(1.-t), y*(1.-t)-d*5120*t, 0.
    if key in _PAD:
        if destination is not None:
            return destination
        pads = [p for p in frame.pads if p[3] <= 0 and
                (key != "small_pads" or not p[2]) and
                (key != "boost_steal" or p[2] and d*p[1] > 0)]
        if pads:
            def cost(p):
                gap = hypot(p[0]-me.pos[0], p[1]-me.pos[1])
                return gap + .68*hypot(p[0]-x, p[1]-y) - (750 if p[2] and me.boost < 40 else 0)
            pad = min(pads, key=cost)
            return pad[0], pad[1], 0.
    if key in ("demo", "avoid_demo"):
        rivals = [c for c in frame.others if c.team != me.team and not c.demolished]
        if rivals:
            car = min(rivals, key=lambda c: dist(c.pos, me.pos))
            t = min(.65, dist(car.pos, me.pos)/2200.)
            rx, ry = (car.pos[i] + t*car.vel[i] for i in range(2))
            if key == "demo":
                return rx, ry, car.pos[2]
            sign = -1 if (ry-me.pos[1])*cos(me.yaw) > (rx-me.pos[0])*sin(me.yaw) else 1
            return (me.pos[0]+750*cos(me.yaw)-sign*880*sin(me.yaw),
                    me.pos[1]+750*sin(me.yaw)+sign*880*cos(me.yaw), 0.)
    if destination is None and (key in _HOLD or key in (
            "challenge", "kickoff", "speed", "pathing", "car_control", "driving")):
        return x, y, z

    # Stage behind the ball while far away. Close to contact shrink the
    # offset so the car actually goes through it, even at a poor angle.
    gx, gy = 0., 5120.*d
    if key in _SAVE:
        gx, gy = (3850. if x > 0 else -3850.), y + 1700*d
    if key in ("pass_play", "joint_pass"):
        mates = [c for c in frame.others if c.team == me.team and not c.demolished]
        if mates:
            outlet = max(mates, key=lambda c: d*c.pos[1])
            gx, gy = (outlet.pos[i]+.5*outlet.vel[i] for i in range(2))
    gap = hypot(x-me.pos[0], y-me.pos[1])
    behind = min(70., gap*.24) if key in _SAVE else min(90., gap*.08)
    if destination is not None:
        gx, gy = destination[:2]
        # Keep a lateral contact offset right up to the hit. A long
        # approach allows more room to line up with a planned lane.
        behind = min(145., 46.+.10*gap) if key not in _HOLD else min(55., gap*.1)
    offset = behind / max(1., hypot(gx-x, gy-y))
    return x-(gx-x)*offset, y-(gy-y)*offset, z


@lru_cache(maxsize=2)
def _graduation(root, mtime):
    return _status(root)


def _accelerate(f, key, target, action, support, adjustment=None):
    """Close open ground quickly while leaving a full braking distance."""
    me = f.me
    if (f.kickoff or f.touched or action.jump or action.handbrake or not me.grounded
            or me.pos[2] > 35. or abs(me.pitch)+abs(me.roll) > .22
            or key in _HOLD or key in ("fake_challenge", "avoid_demo", "recovery", "demo")
            or key in _AIR and key not in _SAVE):
        return action
    x, y = me.pos[:2]
    dx, dy = target[0]-x, target[1]-y
    gap = hypot(dx, dy)
    vx, vy = me.vel[:2]
    speed = hypot(vx, vy)
    park = key not in _PAD
    # Leave challenges, shot timing and forward support to the policy.
    # The extra acceleration is for refills and getting back into cover.
    if park and (not support or dy*me.direction > -750.):
        return action
    if (gap < (max(725., 285.+.14*speed+speed*speed/7000.) if park else 715.)
            or dx*cos(me.yaw)+dy*sin(me.yaw) < .93*gap
            or abs(me.angular[2]) > 1.8 or abs(dx*vy-dy*vx) > gap*640.
            or hypot(f.ball[0]-x, f.ball[1]-y) < 690.):
        return action
    # Avoid accelerating through a teammate or a crossing challenge.
    for car in f.others:
        if car.demolished or car.pos[2] > 300.:
            continue
        rx, ry = car.pos[0]-x, car.pos[1]-y
        ux, uy = car.vel[0]-vx, car.vel[1]-vy
        t = min(.42, max(0., -(rx*ux+ry*uy)/max(1., ux*ux+uy*uy)))
        if hypot(rx+t*ux, ry+t*uy) < 290.:
            return action
    # Leave some fuel for receiving a pass. A long sprint back into
    # coverage, a race to the ball or a refill can spend the reserve.
    conserve = park and (gap < 1850. or dy*me.direction > -900.)
    boost = adjustment[BOOST] if adjustment is not None else 0.
    reserve = 18.-9.*boost if conserve else 0.
    burn = me.boost > reserve and speed < (1660.+180.*boost if conserve else 2200.)
    pedal = min(1., 1.+.28*adjustment[PACE]) if adjustment is not None else 1.
    return Controls(pedal, action.steer, action.pitch, action.yaw, action.roll, boost=burn)


class Skills:
    """One car per instance. Only frozen, read-only parameters are shared."""

    keys = ORDER

    @staticmethod
    def validate(root, export=None):
        return _validate(Path(root), None if export is None else Path(export))

    def __init__(self, root, export=None):
        self.root = Path(root)
        generation = _graduation(self.root, (self.root/"status.json").stat().st_mtime_ns)
        self.rows = _catalogue(self.root, None if export is None else Path(export), generation)
        self.reset()

    def reset(self, *, same_game=False):
        if same_game:
            self.history.new_play()
        else:
            self.history = Context()
        self.base = self.previous = Controls()
        self.tracking = self.second_jump = self.adjustment = None
        self.support = self.yielding = self.danger = False
        self.lag = deque(maxlen=3)
        self.kickoff = self.runup = None
        self.sequence = None
        self.preview = None
        self.possession = False
        self.precise = False
        self.leap = None
        self.diagonal = 0.
        self.key = None

    def observe(self, frame):
        # The selector reads the same unlabelled row as the motor, before
        # the motor applies its task flags. Advance exactly once per 15 Hz step.
        return self.history.observe(frame, self.previous)

    def act(self, frame, key, target=None, *, observed=None, adjustment=None, destination=None, opening=None, danger=False,
            support=False, yielding=False, attack=False, routing=False, precise=False, possession=False):
        self.preview = None
        self.possession = possession
        if key not in _INDEX:
            raise ValueError(f"Unknown Academy motor {key}")
        if frame.me.demolished:
            self.reset(same_game=True)
            return Controls()
        x = self.observe(frame) if observed is None else observed.copy()
        if self.history.fresh:
            self.kickoff = self.runup = self.leap = self.sequence = None
            self.lag.clear()
        self.precise = precise
        if self.sequence is not None:
            if self.sequence.active(frame):
                self.previous = self.sequence.command(frame)
                return self.previous
            self.sequence = None
        starting = self.kickoff is None
        if match_kickoff.ready(frame):
            if self.kickoff is None:
                self.kickoff = kickoff_role(frame) if opening is None else opening
            key = ("kickoff", "positioning", "defense")[min(2, self.kickoff)]
            target = (0., frame.me.direction * (0., -1450., -3500.)[min(2, self.kickoff)], 0.)
        else:
            self.kickoff = self.runup = None
        race = intercepts(frame)
        role = position_role(frame, race)
        self.support, self.yielding, self.danger = support, yielding, danger
        self.attack = attack
        self.routing = routing
        objective = key
        if key == "joint_pass":
            objective = "receive_pass" if support else {"last": "support_pass", "second": "receive_pass"}.get(role, key)
        for i in OBJECTIVES.get(objective, ()):
            x[i] = 1.
        if self.key != objective:
            self.lag.clear()
        self.key = objective
        self.lag.append(x)
        w = self.rows[_INDEX[key]] if self.rows is not None else _certificate(self.root, key)
        if starting and self.kickoff == 0 and possession:
            self.runup = match_kickoff.Runup.begin(frame, w)
        self.tracking = None
        self.adjustment = None if frame.kickoff else adjustment
        self.base = self._act(frame, key, target, x, w, race[frame.me.id], role, destination)
        self.previous = self._correct(frame, self.base)
        return self.previous

    def _correct(self, frame, action):
        if self.leap is not None or self.sequence is not None:
            return action
        action = adjust(frame, action, self.adjustment)
        if (self.possession and self.tracking and not self.danger and not self.yielding
                and self.kickoff is None and (self.support or self.tracking[1] in _PAD)):
            action = _accelerate(frame, self.tracking[1], self.tracking[2], action, self.support, self.adjustment)
        if not self.support or not frame.me.grounded or action.jump:
            return action
        # A newly displaced challenger may still be travelling directly
        # through the lane. Release boost and brake until the nose clears.
        if self.yielding:
            forward, _, _ = _local(frame.me, *frame.me.vel)
            ahead, side, _ = _aim(frame.me, frame.ball)
            pedal = action.throttle
            if forward > 250. and 0. < ahead < 350.+.55*forward and abs(side) < 430.:
                pedal = min(pedal, -min(1., forward/1200.))
            return Controls(pedal, action.steer, handbrake=action.handbrake)
        if self.possession and self.tracking and self.tracking[1] in ('positioning', 'defense', 'pathing', 'joint_pass'):
            return settle_support(frame, self.tracking[2], action, danger=self.danger)
        return action

    def refine(self, frame):
        """Close the control loop without consuming another Academy observation."""
        if frame.me.demolished:
            self.reset(same_game=True)
            return self.previous
        if self.possession and self.kickoff is not None:
            if not match_kickoff.ready(frame):
                # Release every seat's kickoff controls on the first physics
                # tick after *any* car moves the ball, even between decisions.
                self.kickoff = self.runup = self.tracking = None
                self.previous = Controls()
                return self.previous
            if self.runup is not None:
                action = self.runup.command(frame)
                if action is not None:
                    self.previous = action
                    return action
                self.runup = None
                self.previous = Controls()
                return self.previous
        if self.preview is not None:
            # The preview describes at most this motor interval. Release
            # thrust at the actual contact, even between observations.
            if frame.touched or not frame.me.grounded:
                self.preview = Controls()
            self.previous = self.preview
            return self.previous
        if self.sequence is not None:
            if self.sequence.active(frame):
                self.previous = self.sequence.command(frame)
            else:
                self.sequence = None
                self.previous = Controls(throttle=1.)
            return self.previous
        if self.tracking is None:
            # A calibrated kickoff response has its own fixed button timing.
            return self.previous
        source, key, target, eta, a, w = self.tracking
        base = self.base
        me = frame.me
        if self.leap is not None:
            action = self._jump(frame, base)
        elif me.grounded and not source.me.grounded:
            # Don't turn a held airborne button into a new jump on landing.
            action = Controls(base.throttle, base.steer)
        elif not me.grounded and source.me.grounded and base.jump:
            # A learned takeoff must not lose its jump hold after the first tick.
            action = base
        elif me.grounded:
            action = self._ground(frame, key, target, w, a)
        elif key == "recovery":
            action = _recover(w, me, a)
        elif key in _AIR and target[2]-me.pos[2] > -200:
            action = _flight(me, target, eta-(frame.time-source.time), a)
        else:
            # Preserve deliberate dodge direction. Free flight can damp new
            # rotations caused by a bump between motor observations.
            spin, pitch, yaw = _local(me, *(x-y for x, y in zip(me.angular, source.me.angular)))
            gain = 0. if base.jump else .08
            action = Controls(base.throttle, base.steer, _clip(base.pitch+gain*pitch),
                              _clip(base.yaw-gain*yaw), _clip(base.roll+gain*spin),
                              base.jump, base.boost and me.boost > 0, base.handbrake)
        if frame.touched and action.boost:
            action = Controls(action.throttle, action.steer, action.pitch, action.yaw, action.roll,
                              action.jump, False, action.handbrake)
        self.previous = self._correct(frame, action)
        return self.previous

    def _ground(self, frame, key, target, w, a):
        me, base = frame.me, self.base
        ahead, side, spin = _aim(me, target)
        turn = atan2(side, ahead)
        gap = hypot(ahead, side)
        forward, lateral, _ = _local(me, *me.vel)
        throttle = base.throttle
        # Recompute short stops directly with the frozen analog pedal model.
        # Otherwise correct the original request, never the last correction.
        stop = key in _STOP or (self.support and not (self.routing and key in _PAD))
        if stop and (gap < 550 or 0 < abs(throttle) < 1):
            throttle, steer = _drive(w, ahead, side, forward, lateral, spin)
            if key != "driving":
                steer = _clip(.54*steer + .18*a.steer + .55*_heading(turn, spin))
        else:
            steer = _clip(base.steer+.55*(_heading(turn, spin)-self.initial_heading))
        if key in _HOLD and gap < 500:
            desired = hypot(*frame.velocity[:2]) + min(400., gap)
            throttle = _clip(.5*a.throttle+(desired-forward)/450.)
        boost = (base.boost and me.boost > 0 and throttle > .55 and abs(turn) < .32
                 and hypot(*me.vel[:2]) < 2220)
        slide = base.handbrake and abs(turn) > 1.2
        return Controls(throttle, steer, base.pitch, base.yaw, base.roll, base.jump, boost, slide)

    def _jump(self, frame, base):
        # One press, one release and at most one dodge. Check availability
        # on the rising edge only, even if the car lands during the sequence.
        start, lift = self.leap
        tick = round((frame.time-start)*120)
        if tick < 14:
            return Controls(1., base.steer, pitch=1. if lift else 0., jump=True,
                            boost=base.boost and not lift and frame.me.boost > 0)
        if tick < 22:
            return Controls(1., pitch=.75 if lift else 0.)
        if tick < 29:
            if frame.me.grounded:
                self.second_jump = False
            if self.second_jump is None:
                self.second_jump = frame.flip_available is not False
            if self.second_jump:
                return Controls(1., pitch=0. if lift else -1., yaw=self.diagonal, jump=True)
        return Controls(1.)

    def _act(self, frame, key, target, x, w, hit, role, destination=None):
        me = frame.me
        if self.kickoff == 0:
            if self.runup is not None:
                action = self.runup.command(frame)
                if action is not None:
                    return action
                self.runup = None
            action = _opening(w, x)
            if action is not None:
                return action
        if self.precise and self.possession and not self.support and key in ("save", "low_boost_save"):
            shot = match_guard.incoming(frame)
            if shot:
                self.sequence = match_guard.block(frame, shot, self.adjustment)
                if self.sequence is not None:
                    return self.sequence.command(frame)
                # Already airborne or on the wall. Track a point before
                # the ball scores even if the ordinary race ETA is later.
                hit = match_guard.intercept(me, shot)[2]
                target = hit.point
        if self.precise and self.possession and key in _PAD and target is None:
            target = destination
        if (self.precise and self.possession and (self.support or key in _PAD) and target is not None
                and self.leap is None and not self.danger and not self.yielding and not frame.kickoff):
            self.sequence = travel(frame, key, hit, target=target, support=self.support)
            if self.sequence is not None:
                return self.sequence.command(frame)
        a = _decode(_logits(w, np.concatenate((x, self.lag[0])))) if key != "driving" else Controls()
        timing = self.adjustment[TIMING] if self.adjustment is not None else 0.
        rival = None
        if (self.precise and not self.support and not self.danger and not frame.kickoff and me.grounded
                and self.leap is None and key not in _PAD):
            rival = min((h for h in intercepts(frame).values() if h.car.team != me.team),
                        key=lambda h: h.time, default=None)
            self.sequence = match_contact.launch(frame, key, hit, rival, timing) or travel(frame, key, hit, target=target)
            if self.sequence is not None:
                return self.sequence.command(frame)
            cover = match_contact.contain(frame, hit, rival)
            if cover is not None:
                target = cover
        if target is None:
            target = _target(frame, key, hit, role, destination, self.precise)
            if self.adjustment is not None:
                target = approach(frame, target, self.adjustment)
        burn = self.adjustment[BOOST] if self.adjustment is not None else 0.
        self.tracking = frame, key, target, hit.time, a, w
        dz = target[2]-me.pos[2]
        ahead, side, spin = _aim(me, target)
        forward, lateral, _ = _local(me, *me.vel)
        speed = hypot(*me.vel[:2])
        turn = atan2(side, ahead)
        gap = hypot(ahead, side)
        nose = abs(turn) < .26
        self.initial_heading = _heading(turn, spin)

        # A new tactical choice cannot interrupt the jump/release/dodge
        # sequence. A score, respawn or discontinuous clock can.
        if self.leap is not None:
            if frame.time-self.leap[0] < .28:
                return self._jump(frame, Controls(1., boost=me.boost > 0 and nose))
            self.leap = None

        if not me.grounded:
            if key == "recovery":
                return _recover(w, me, a)
            if key in _AIR and dz > -200:
                return _flight(me, target, hit.time, a)
            return Controls(a.throttle, a.steer, a.pitch, a.yaw, a.roll,
                            a.jump and frame.flip_available is not False,
                            a.boost and me.boost > 0 and nose and speed < 2200, a.handbrake)

        pedal, steer = _drive(w, ahead, side, forward, lateral, spin)
        if key == "driving":
            return Controls(pedal, steer)
        # Academy driving was learned with a *stop* at the destination.
        # In play we generally want to drive THROUGH the contact instead.
        tight = gap < 500
        steer = _clip(.54*steer + .18*a.steer + .55*self.initial_heading)
        if abs(turn) > .75:
            steer = 1. if turn > 0 else -1.
        stopping = key in _STOP or self.support and key not in _PAD
        throttle = pedal if stopping else _clip(.78+.16*a.throttle+.18*pedal)
        if not stopping and nose and gap > 450:
            throttle = 1.
        if tight and key in _HOLD:
            desired = hypot(*frame.velocity[:2]) + min(400., gap)
            throttle = _clip(.5*a.throttle + (desired-forward)/450.)
        boost = (not self.kickoff and nose and throttle > .55 and me.boost > 0 and speed < 2220
                 and (not stopping or gap > 1800)
                 and (gap > (950 if key in _HOLD else 480)-290*burn or a.boost and gap > 230-95*burn))
        slide = abs(turn) > 1.36 and speed > 690 and (a.handbrake or abs(turn) > 1.84)
        if not self.kickoff and self.attack and key == "diagonal_flip":
            other = min((h.time for h in intercepts(frame).values() if h.car.team != me.team), default=3.)
            self.diagonal = diagonal(frame, hit, other-hit.time)
            if self.diagonal:
                self.leap, self.second_jump = (frame.time, False), None
                return Controls(1., jump=True)
        if not self.kickoff and nose:
            lift = key in _AIR and dz > 200 and (dz < 510 or me.boost > 5) and hit.time < 1.15+.22*timing
            if lift and self.possession and self.precise and hit.point[2] >= 385.:
                # The generic airborne race no longer sees the pending
                # jump impulses. Keep the selected contact until it changes.
                lift = False
                if not self.support and not frame.kickoff:
                    self.sequence = match_flight.launch(frame, hit, target, rival)
                    if self.sequence is not None:
                        return self.sequence.command(frame)
            flip = (key in _FLIP and 130 < gap < 225+max(0., forward)*.13+110*timing and dz < 175
                    and abs(side) < 57 and abs(spin) < 1.7)
            if (self.attack or self.possession) and key in STRIKE:
                # When there is room, stay on the wheels through the first
                # touch. Preserve the dodge for the rebound or next defender.
                # A deliberate flip shot can still commit to the strike.
                contested = any(h.time <= hit.time+.24 for h in intercepts(frame).values()
                                if h.car.team != me.team)
                flip = (key in _FLIP and (contested or key == "flip_shot")
                        and abs(side) < 65 and abs(spin) < 1.7 and dz < 175 and dodge_time(frame, timing))
            if lift or flip:
                self.diagonal = 0.
                self.leap = frame.time, lift
                self.second_jump = None
                return Controls(1., steer, pitch=1. if lift else 0., jump=True, boost=boost and not lift)
        if key in ("car_control", "powerslide") and not slide and not a.jump and not a.handbrake:
            steer = _calibrate(w, x, steer)
        jump = (a.jump and not self.support and not self.kickoff and key not in _STOP | _PAD | _HOLD
                and not (self.precise and key == "speed_flip")
                and not (self.attack and key == "diagonal_flip")
                and key not in _AIR | _FLIP and (tight or key in ("speed_flip", "wave_dash", "half_flip")))
        return Controls(throttle, steer, a.pitch, a.yaw, a.roll, jump, boost, slide)
