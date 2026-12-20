"""Outcome-matched practice from anonymous pro and Supersonic Legend replay windows."""
from dataclasses import dataclass
from math import dist, hypot

# Recorded data is 8 Hz; the simulator makes 15 decisions/s.
LOOK = 7
HORIZON = 24
KINDS = ("contest", "recovery")
SOURCES = ("pro", "ssl")
MIN_STARTS = 4


@dataclass(frozen=True)
class Case:
    scene: dict
    slot: int
    kind: str
    outlet: tuple | None = None


def _gaps(scene, team):
    gaps = [dist(c["p"], scene["ball"]) for c in scene["cars"]]
    return min(gaps[team::2]), min(gaps[1-team::2])


def _danger(scene, team):
    x, y, z = scene["ball"]
    vx, vy, vz = scene["ballVelocity"]
    d = 1 - 2 * team
    toward = -d * vy
    if toward < 450:
        return False
    t = (5120 + d * y) / toward
    return 0 <= t <= 1.2 and abs(x + vx*t) < 850 and z + t*(vz-325*t) < 650


def _recorded_contest(window, slot):
    start = window[0]
    team = slot % 2
    gap = dist(start["cars"][slot]["p"], start["ball"])
    _, enemy = _gaps(start, team)
    if not (220 <= gap <= 1150 and enemy <= 1250 and abs(gap-enemy) <= 400):
        return False
    for old, new in zip(window[:4], window[1:5]):
        x, y, z = new["ball"]
        if abs(x) > 3600 or abs(y) > 4600 or z < 87:
            continue  # Wall and floor impulses are ambiguous at replay sample rates.
        dv = hypot(*(b-a for a,b in zip(old["ballVelocity"][:2], new["ballVelocity"][:2])))
        distances = [min(dist(s["cars"][i]["p"], s["ball"]) for s in (old,new))
                     for i in range(len(start["cars"]))]
        if dv >= 340 and distances[slot] <= 240 and all(
                g >= 315 for i,g in enumerate(distances) if i != slot):
            return all(ours < 420 and rival > ours + 125 and not _danger(s,team)
                       for s in window[-2:] for ours,rival in [_gaps(s,team)])
    return False


def _cover_point(scene, team):
    x,y,_ = scene["ball"]
    d = 1 - 2 * team
    return (max(-2200,min(2200,x*.70)), max(-4450,min(4450,y - d*850)))


def _pressure(scene, team):
    ours, rival = _gaps(scene, team)
    d = 1 - 2 * team
    return (_danger(scene, team) or
            (scene["ball"][1]*d < -600 and scene["ballVelocity"][1]*d < -250 and rival < ours + 350))


def _recorded_recovery(window, slot):
    start = window[0]
    team = slot % 2
    me = start["cars"][slot]
    if not (100 <= me["p"][2] <= 550 and me["v"][2] < -90 and _pressure(start,team)):
        return None
    target = _cover_point(start,team)
    old = dist(me["p"][:2], target)
    if old < 500 or old > 1850:
        return None
    for s in window[-2:]:
        c = s["cars"][slot]
        if (c["p"][2] > 44 or abs(c["v"][2]) > 120 or dist(c["p"][:2], target) > min(1050,old-300)
                or _danger(s,team)):
            return None
    return target


def extract(clips, validate, *, limit=96, one_match=False):
    result = {size: [] for size in (1,2,3)}
    seen = set()
    kinds = set()
    for clip in clips:
        if not isinstance(clip,dict) or clip.get("source") not in SOURCES:
            continue
        scenes = validate(clip)
        if not scenes:
            continue
        size = clip["size"]
        if len(result[size]) >= limit:
            continue
        for i in range(0, len(scenes)-LOOK, 2):
            window = scenes[i:i+LOOK+1]
            key = str(window[0])
            if key in seen:
                continue
            case = None
            for slot in range(2*size):
                outlet = _recorded_recovery(window,slot)
                if outlet is not None and (not one_match or "recovery" not in kinds):
                    case = Case(window[0],slot,"recovery",outlet)
                    break
                if (not one_match or "contest" not in kinds) and _recorded_contest(window,slot):
                    case = Case(window[0],slot,"contest")
                    break
            if case:
                result[size].append(case)
                seen.add(key)
                kinds.add(case.kind)
                break  # At most one start per sampled window.
    return result


def remember(previous, fresh, limit=48):
    """Keep earlier good starts when the rotating clip cache drops them."""
    buckets = {}
    for case in (*previous, *fresh):
        pool = buckets.setdefault((case.kind, case.scene["source"]), [])
        if case not in pool:
            pool.append(case)
            del pool[:-limit]
    return tuple(case for pool in buckets.values() for case in pool)


def ready(cached, streamed):
    """Never train on a bucket with only one or two replay setups."""
    groups = {kind: [] for kind in KINDS}
    keys = set()
    for case in (*cached, *streamed):
        key = str({k: v for k, v in case.scene.items() if k != "source"})
        if key not in keys:
            groups[case.kind].append(case)
            keys.add(key)
    return {kind: tuple(cases) for kind, cases in groups.items() if len(cases) >= MIN_STARTS}


class Outcome:
    """Score independently of the pro's inputs and visible only to training."""
    def __init__(self, case):
        self.case = case
        self.active = self.streak = 0
        self.touch = self.lost = False
        self.stage = False
        self.follow = 0
        self.last_position = tuple(case.scene["cars"][case.slot]["p"])
        self.landing_position = None

    def observe(self, frames, action, score=0):
        slot = self.case.slot
        actor = frames[slot]
        team = actor.me.team
        active = (abs(action.throttle) >= .5 or abs(action.steer) >= .3 or action.boost
                  or max(abs(action.pitch), abs(action.roll), abs(action.yaw)) >= .3)
        self.active += int(active)
        rivals = [f for f in frames if f.me.team != team]
        ours = [f for f in frames if f.me.team == team]
        rival_touch = any(f.touched for f in rivals)
        if not self.touch and actor.touched and not any(f.touched for f in frames if f is not actor):
            self.touch = self.active >= 2 and active
        if self.touch and rival_touch:
            self.lost = True
        if score:
            return score > 0 and self.stage and self.follow >= 4 and not self.lost
        scene = dict(ball=actor.ball, ballVelocity=actor.velocity)
        if self.case.kind == "contest":
            own, away = (min((dist(f.me.pos, actor.ball) for f in side if not f.me.demolished),
                             default=1e9) for side in (ours, rivals))
            good = self.touch and not self.lost and own < 350 and away > own + 170
        else:
            good = (actor.me.grounded and not actor.me.demolished and
                    dist(actor.me.pos[:2], self.case.outlet) < 1000)
        good = good and not _danger(scene,team)
        self.streak = self.streak + 1 if good else 0
        if not good:
            self.follow = 0
        elif self.stage:
            moving = dist(self.last_position,actor.me.pos) >= 15
            if active and (moving or actor.touched):
                self.follow += 1
        elif self.active >= 3 and self.streak >= 4:
            self.stage = True
            self.landing_position = actor.me.pos
        self.last_position = actor.me.pos
        progressed = (self.landing_position is not None and
                      dist(self.landing_position,actor.me.pos) >= 165)
        return self.stage and good and self.follow >= 4 and (progressed or (actor.touched and not rival_touch))
