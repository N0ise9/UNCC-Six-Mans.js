"""Fade practice instructions, then learn from independent recoveries of failed starts."""
from math import dist, hypot

import neural_curriculum
import neural_drills
import neural_entries
import neural_freestyle
import neural_races
from neural_features import CHANNELS, labels
from neural_trials import reset_skill


def plan(counts):
    """Choose once per fresh attempt, using only previous training results."""
    rates = {}
    for n in (1, 2, 3):
        for name in neural_curriculum.NAMES:
            key = f"practice_{n}_{name}"
            rate = counts.get(key + "_recent", 0) / 10000
            # Keep coaching available on difficult skills. A freestyle
            # exercise rarely has a unique answer in an ordinary game.
            chance = .20 + .50 * rate
            if name in neural_freestyle.SKILLS:
                chance *= .5
            rates[n, name] = chance
        if n > 1:
            rates[n, "joint_pass"] = .40
    return rates


def choose(field, levels):
    """All seats share one choice for the entire play, including both history slices."""
    task = "joint_pass" if field.joint else field.exercise or field.skill
    rates = levels.get("transfer")
    if not task or not rates:
        return None
    if field.adaptive and (field.cycle.retry or field.cycle.review):
        return True
    return field.rng.random() < rates[field.size, task]


def finish(field):
    key = f"transfer_{field.size}_"
    solved = (field.joint.success if field.joint else field.succeeded) and not field.scores[1 - field.team]
    if field.adaptive and (field.cycle.retry or field.cycle.review):
        if field.cycle.retry and field.uncued and field.cycle.changed and solved:
            # Keep only changes the policy actually made on a matched,
            # successful second try. The previous attempt was unsuccessful.
            return field.cycle.actions
        return None
    group = "independent" if field.uncued else "guided"
    field.stats[key + group] += 1
    field.stats[key + group + "Won"] += int(solved)
    return None


def recover(history, seat, previous, ticks, current):
    """Reinforce a few changed decisions, leaving PPO's samples and probabilities intact."""
    taught = 0
    for age in range(min(ticks, 46, len(history) + 1)):
        index = ticks - age - 1
        if age:
            row = history[-age]
            if row[-2][seat] or row[0][seat, 3]:
                break
            state, action, target = row[0][seat], row[1][seat], row[-1][seat]
        else:
            state, action, target = current
        if state[36]:
            break
        if index >= len(previous):
            continue
        old = labels({k: getattr(previous[index], k) for k in CHANNELS})
        applied = False
        for channel, (a, b) in enumerate(zip(old, action, strict=True)):
            if state[35] and not action[5] and channel in (2, 3, 4):
                continue
            if a != b and a >= 0 and target[channel] < 0:
                target[channel] = int(b)
                applied = True
        taught += int(applied)
        if taught == 6:
            break
    return taught


FIELDS = ("guided", "guidedWon", "independent", "independentWon", "retryRows",
          "compared", "selected", "declined", "situations", "beneficial",
          "airStarts", "airTouches", "wallStarts", "wallTouches")


def report(counts):
    return [dict(size=n, **{k: counts.get(f"transfer_{n}_{k}", 0) for k in FIELDS})
            for n in (1, 2, 3)]


def reinforce_entry(history, seat, since_launch, since_contact):
    """Rehearse the successful approach through contact, excluding the follow-through."""
    if not 1 <= since_contact <= since_launch <= len(history):
        return
    rows = history[-since_launch:]
    if any(row[-2][seat] or row[0][seat, 3] or row[0][seat, 36] for row in rows):
        return
    for row in rows[:len(rows)-since_contact+1]:
        state, action, target = row[0][seat], row[1][seat], row[-1][seat]
        for channel in (0, 1, 5, 6) if state[35] and not action[5] else (2, 3, 4, 5, 6):
            if target[channel] < 0:
                target[channel] = int(action[channel])


def opening(field, levels):
    """Borrow only the physics. No task scorer, forced opponent or role instructions."""
    rng, size = field.rng, field.size
    slot = field.team + 2 * rng.randrange(size)
    kind = rng.choice(("wall", "wall", "aerial", "aerial", "low", "low", "powerslide",
                       "ground_dribble", "flick", "defense", "fast_aerial", "catch"))
    level = rng.random()
    if kind in ("aerial", "wall", "low"):
        neural_entries.reset(field.sim, size, slot, rng, level, kind=kind)
    elif kind == "defense":
        reset_skill(field.sim, size, slot, kind, rng, level)
    else:
        neural_drills.start(kind, levels, field.sim, size, slot, rng, difficulty=level)
    return kind


def high_play(frame, role):
    """Avoid imitating ground pursuit through a high interception window."""
    if role != "first" or frame.kickoff or frame.me.demolished:
        return False
    x, _, z = frame.ball
    vx, _, vz = frame.velocity
    return (dist(frame.me.pos, frame.ball) < 3000 and
            (z > 240 or z + .6 * vz > 400 or (abs(x) > 3000 and x * vx > 0)))


class Moves:
    """Watch entries from the ground in free play. A launch alone earns nothing."""
    def __init__(self, size, match):
        self.key = f"transfer_{size}_"
        self.match = match
        self.floor = [False] * size
        self.jumped = [False] * size
        self.kind = [None] * size
        self.start = [0] * size
        self.touched = [False] * size
        self.pending = None
        self.confirmed = None
        self.race = None
        self.useful = False

    def sprint(self, tick, before, after, roles, rival, goal, contacts):
        """Remember the first contested approach until *any* car makes contact."""
        if self.useful or self.pending:
            self.race = None
            return None
        if self.race is None and "first" in roles:
            i = roles.index("first")
            frame = before[i]
            race = neural_races.read(frame)
            if (race and not race.high and .65 <= race.time <= 2.35
                    and race.rival <= race.time + .48 and frame.ball[2] < 170):
                self.race = i, tick, frame.me.pos, min(race.time + .2, race.rival + .07)
        if self.race is None:
            return None
        i, start, pos, limit = self.race
        frame = after[i]
        elapsed = (tick - start + 1) / 15
        if (rival or goal < 0 or frame.kickoff or frame.me.demolished or roles[i] != "first"
                or elapsed > limit):
            self.race = None
        elif contacts or goal:
            self.race = None
            car = frame.me
            if (contacts == 1 and frame.touched and car.grounded and car.pos[2] < 50
                    and dist(pos, car.pos) > 700 and hypot(*car.vel) > 1450
                    and (car.pos[1] - pos[1]) * car.direction > 250):
                return i, start
        return None

    def step(self, tick, before, after, commands, roles, rival, goal, rewards, stats, threat):
        contacts = sum(f.touched for f in after)
        d = after[0].me.direction
        sprint = self.sprint(tick, before, after, roles, rival, goal, contacts)
        # Wait for the consequence and cancel on a turnover or newly exposed net.
        if self.pending:
            seat, launch, sent, origin = self.pending
            own, ball = after[seat], after[seat].ball
            if (goal < 0 or rival or own.me.demolished or threat(own, -d) > .08
                    or contacts > int(own.touched) or own.kickoff):
                # Credit a teammate's reception through the pass scorer. Their
                # shot or carry cannot turn our stalled entry into a success.
                self.pending = None
            elif goal or tick - sent >= 12:
                if goal > 0 or (ball[1]-origin[1])*d > 450 or threat(own, d) > .15:
                    rewards[seat] += .09
                    self.useful = True
                    self.confirmed = seat, tick - launch, tick - sent
                self.pending = None
        for i, (prior, frame, cmd) in enumerate(zip(before, after, commands, strict=True)):
            me = frame.me
            if prior.kickoff or frame.kickoff or me.demolished or prior.me.demolished:
                self.floor[i] = self.jumped[i] = self.touched[i] = False
                self.kind[i] = None
                continue
            if prior.me.grounded and prior.me.pos[2] < 60:
                self.floor[i] = True
                self.start[i] = tick
                self.jumped[i] = cmd.jump and not me.grounded
                self.kind[i] = None
                self.touched[i] = False
            if not self.floor[i]:
                continue
            on_wall = me.grounded and me.pos[2] > 225 and abs(me.pos[0]) > 3750
            in_air = self.jumped[i] and not me.grounded and me.pos[2] > 250
            if not self.kind[i] and (on_wall or in_air):
                self.kind[i] = "wall" if on_wall else "air"
                if self.match:
                    stats[self.key + self.kind[i] + "Starts"] += 1
            ground = sprint and sprint[0] == i
            high = (self.kind[i] and not self.touched[i] and frame.touched and
                    (on_wall if self.kind[i] == "wall" else in_air))
            if not ground and not high:
                continue
            if high:
                self.touched[i] = True
                if self.match:
                    stats[self.key + self.kind[i] + "Touches"] += 1
            # Pay at most once per play. A successful clear from the last
            # defender also counts, but avoid teaching a double commit.
            if (not self.useful and not self.pending and not rival and contacts == 1
                    and (roles[i] == "first" or threat(prior, -d) > .08)
                    and dist(prior.velocity, frame.velocity) > 180
                    and frame.velocity[1] * d > 300 and not threat(frame, -d)):
                if goal > 0:
                    rewards[i] += .09
                    self.useful = True
                elif not goal:
                    start = sprint[1] if ground else self.start[i] - 4
                    self.pending = i, max(1, start, tick - 35), tick, frame.ball
