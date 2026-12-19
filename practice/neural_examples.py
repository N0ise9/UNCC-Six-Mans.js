"""Successful, independently generated sequences for practising basic controls."""
from math import atan2, cos, hypot, sin, sqrt
from random import Random

import numpy as np

import neural_curriculum
import neural_demonstrations as archive
import neural_drills
import neural_joint
import neural_tactics
from arena import Controls
from neural_coordination import owns_ball
from neural_features import CHANNELS, History, INPUTS, LEGACY_WIDTH, V4_WIDTH, V5_WIDTH, WIDTH, commands, labels, pass_role
from neural_freestyle import STAGED, prerequisite
from neural_kickoff import kickoff_target
from neural_play import ScriptedTeam
from neural_trials import _play, reset_skill, CoreAttempt
from simulation import Simulation


def axis(error, dead_zone):
    return float((error > dead_zone) - (error < -dead_zone))


def wall(frame):
    """Estimate a contact along the wall under acceleration and gravity."""
    car = frame.me
    d = car.direction
    x, y, z = car.pos
    gap = d * (frame.ball[1] - y)
    vy, vz = d * frame.velocity[1], frame.velocity[2]
    speed = max(200, d * car.vel[1] - vy)
    t = (sqrt(speed ** 2 + 3000 * max(0, gap - 90)) - speed) / 1500
    angle = atan2(frame.ball[2] - z + (vz - 325*t)*t, max(100, gap + vy*t))
    steer = axis(angle - car.pitch, .10) * (-1 if x*d > 0 else 1)
    return Controls(throttle=1., boost=True, steer=steer, jump=t < .28 and abs(frame.ball[0]) < 3960)


def aerial(frame):
    """Propose a launch or steer an existing flight toward a moving ball."""
    car = frame.me
    dx, dy, dz = (b - a for a, b in zip(car.pos, frame.ball))
    vx, vy, vz = (b - a for a, b in zip(car.vel, frame.velocity))
    # The ball and airborne car experience the same gravity. Find the
    # first estimated time boost can close their relative separation.
    t = .07
    while t < 1.8 and hypot(dx + vx*t, dy + vy*t, dz + vz*t) > 80 + 500*t*t:
        t += .04
    tx, ty, tz = dx + vx*t, dy + vy*t, dz + vz*t
    fx, fy = cos(car.yaw), sin(car.yaw)
    wx, wy, wz = car.angular
    pitch = atan2(tz, hypot(tx, ty)) - car.pitch
    yaw = atan2(fx*ty - fy*tx, fx*tx + fy*ty)
    steer = axis(yaw - .21*wz, .08)
    if frame.time < .32 and (car.grounded or frame.flip_available):
        # Center rotation on the second jump to avoid a directional dodge.
        launch = frame.time < .19
        return Controls(throttle=1., boost=True, jump=launch or frame.time > .23,
                        pitch=1. if launch else 0., yaw=steer if launch else 0.)
    return Controls(throttle=1., boost=True, pitch=axis(pitch - .19*(wx*fy - wy*fx), .07),
                    yaw=steer)


PROPOSALS = {"aerial": aerial, "wall": wall}


def _timing_windows(bank):
    """Short verified sequences including the lead-in, press and release.

    Group directional second jumps separately. These come only from actual
    simulator controls with a known flip available, never inferred replay axes.
    """
    jump, dodge, boost, slide = [], [], [], []
    for paths in bank.values():
        for states, controls in paths:
            buttons = controls[:, 5:]
            changed = buttons.astype(bool)
            changed[1:] = buttons[1:] != buttons[:-1]
            for tick, index in zip(*np.nonzero(changed)):
                ground = states[tick, 35] == 1
                if index == 0:
                    directional = (tick > 0 and not ground and states[tick, 6] == 1 and
                                   controls[tick, 5] and np.any(controls[tick, 2:5] != 1))
                    group = dodge if directional else jump
                elif index == 1:
                    group = boost
                elif ground:
                    group = slide
                else:
                    continue
                start = max(0, min(tick - 2, len(states) - 5))
                group.append((states[start:start+5], controls[start:start+5]))
    return [windows for windows in (jump, dodge, boost, slide) if windows]


class Examples:
    """Keep a bounded ring of verified controls from independent practice starts."""
    def __init__(self, seed=None, capacity=8192, *, root=None):
        self.rng = Random(seed)
        self.arenas = {n: Simulation(self.rng.getrandbits(63), n) for n in (1, 2, 3)}
        self.x = np.empty((capacity, INPUTS), dtype=np.float32)
        self.y = np.empty((capacity, 8), dtype=np.int64)
        self.launch = np.zeros(capacity, dtype=np.bool_)
        self.kickoff = np.zeros(capacity, dtype=np.bool_)
        self.count = self.index = 0
        self.specialists, self.setups = {}, {}
        self.protected, self.form = {}, {}
        self.timing = None
        self.pending = []
        self.file = root / "specialist-demonstrations.bin" if root is not None else None
        self.dirty, self.age = False, 0
        if self.file:
            try:
                self.specialists, self.setups = archive.load(self.file)
            except FileNotFoundError:
                pass
            except (OSError, ValueError):
                print("Rebuilding the specialist demonstration archive from practice.", flush=True)

    def metrics(self):
        return dict(paths=sum(map(len, self.specialists.values())), skills=len(self.specialists),
                    prerequisites=sum(map(len, self.setups.values())))

    def set_form(self, counts):
        self.form = neural_curriculum.rehearsal_weights(counts)

    def save(self, force=False):
        if not self.file or not self.dirty:
            return
        self.age += 1
        if not force and self.age < 128:
            return
        self.age = 0
        try:
            archive.save(self.file, (self.specialists, self.setups))
        except OSError:
            print("Specialist archive save deferred. Continuing practice.", flush=True)
        else:
            self.dirty = False

    def attempt(self, weights):
        rng = self.rng
        size = rng.randrange(1, 4)
        seat = rng.randrange(2 * size)
        # Successful kickoffs contribute longer sequences than most other
        # drills. Limit their draw rate so flights and recoveries stay represented.
        skill = rng.choices(("ground", "defense", "recovery", "aerial", "wall", "kickoff"),
                            (10, 5, 2, 3, 3, 2))[0]
        sim = self.arenas[size]
        sim.fresh_cars()
        reset_skill(sim, size, seat, skill, rng, rng.random())
        start = sim.frame(seat)
        starts = [sim.frame(i) for i in range(seat % 2, 2 * size, 2)] if skill == "kickoff" else None
        instructor = ScriptedTeam("current", weights=weights)
        rival = ScriptedTeam(rng.choice(("aggressive", "defensive", "control")))
        path = []
        history = History(skill)

        def record(frames, reset):
            issued = instructor(frames, reset)
            frame = frames[seat // 2]
            if starts and frame.kickoff:
                for i, (mate, origin) in enumerate(zip(frames, starts, strict=True)):
                    issued[i] = kickoff_target(mate, origin, frame.time) or issued[i]
            command = PROPOSALS[skill](frame) if skill in PROPOSALS else issued[seat // 2]
            target = labels({key: getattr(command, key) for key in CHANNELS})
            # The student has discrete axes. Verify the actual discretized
            # sequence before keeping it, including releases between jumps.
            if -1 not in target:
                issued[seat // 2] = commands(target)
            current = history.observe(frame, commands(path[-1][2]) if path else None)
            previous = path[-2][0] if len(path) >= 2 else path[0][0] if path else current
            path.append((current, previous, target))
            return issued

        teams = (rival, record) if seat % 2 else (record, rival)
        clock = rng.choice((300, 300, rng.randint(300, 18000)))
        trial = CoreAttempt(skill, start)
        for _, goal, hits in _play(sim, size, teams, None, 180, regulation=clock, trial=trial, slot=seat):
            if -1 in path[-1][2]:
                break
            if trial.success:
                if starts:
                    del path[round(trial.contact * 15):]
                # A launch is a short sequence of presses, release and a
                # second jump. Keep its timing, including the neutral frames.
                takeoff = skill == "aerial" and start.me.grounded
                self._store(path, takeoff, bool(starts))
                if skill in neural_curriculum.PROTECTED:
                    self._retain(self.protected, (skill, size), path)
                return skill
            if goal or trial.closed:
                break
        return None

    def _store(self, path, takeoff=False, kickoff=False):
        for tick, (current, previous, target) in enumerate(path):
            self.launch[self.index] = takeoff and tick < 6
            self.kickoff[self.index] = kickoff and (tick <= 2 or 9 <= tick <= 15)
            self.x[self.index, :WIDTH] = current
            self.x[self.index, WIDTH:] = previous
            self.y[self.index] = target
            self.index = (self.index + 1) % len(self.x)
        self.count = min(len(self.x), self.count + len(path))

    def passing(self, size):
        """Verify both halves of an outlet pass against reactive opponents."""
        rng, sim = self.rng, self.arenas[size]
        sim.fresh_cars()
        slot = rng.randrange(2 * size)
        drill = neural_tactics.reset(sim, size, slot, "pass_play", rng, rng.choice((0., .02, .06)), joint=True)
        practice = neural_joint.Pass(drill)
        ally, rival = ScriptedTeam("defensive"), ScriptedTeam(rng.choice(("defensive", "aggressive", "control")))
        ours = range(slot % 2, size * 2, 2)
        theirs = range(1 - slot % 2, size * 2, 2)
        paths = {seat: [] for seat in (slot, drill.outlet)}
        memories = {seat: History(pass_role(drill, seat)) for seat in paths}
        launch = rng.randrange(13, 21)
        controlled = 0
        before = [sim.neural_frame(i, 5.) for i in ours]
        for tick in range(60):
            actions = ally(before, tick == 0)
            for seat, path in paths.items():
                # Slow the passer after release. Let the receiver wait for
                # the ball before accelerating into a controlled touch.
                control = neural_tactics.pass_controls(drill, seat == slot, tick, launch, before[seat // 2])
                actions[seat // 2] = control
                if seat == slot and practice.released and tick / 15 - drill.first >= .27:
                    continue
                now = memories[seat].observe(before[seat // 2], commands(path[-1][2]) if path else None)
                prior = path[-2][0] if len(path) > 1 else path[0][0] if path else now
                path.append((now, prior, labels({key: getattr(control, key) for key in CHANNELS})))
            moves = [None] * (size * 2)
            moves[slot % 2::2] = actions
            moves[1 - slot % 2::2] = rival([sim.neural_frame(i, 5 - tick / 15) for i in theirs], tick == 0)
            goal = sim.step_neural(*moves)
            after = [sim.neural_frame(i, 5 - (tick + 1) / 15) for i in ours]
            _, done = practice.step(sim, before, after, actions, goal or tick == 59)
            controlled = controlled + 1 if owns_ball(after[drill.outlet // 2]) else 0
            if done or practice.followed:
                if practice.receiver == drill.outlet // 2 and practice.retained and controlled >= 3:
                    for path in paths.values():
                        self._store(path)
                    return True
                return False
            before = after

    def specialist(self, name, *, team_only=False):
        """Rehearse a difficult sequence only if it works at the driver's actual action rate."""
        return self._propose(name, team_only, False)

    def prerequisite(self):
        """Generate a separate short lesson ending at the second milestone."""
        if not self.pending:
            self.pending = list(STAGED)
            self.rng.shuffle(self.pending)
        return self._propose(self.pending.pop(), False, True)

    def _propose(self, name, team_only, setup):
        rng = self.rng
        size = rng.randrange(2 if team_only else 1, 4)
        seat = rng.randrange(2 * size)
        sim = self.arenas[size]
        module = neural_drills.MODULES[name]
        sim.fresh_cars()
        # Teach the touch sequence or scoring trajectory in clear space
        # before the same technique is contested on a live practice field.
        solo_setup = name in ("chip_shoot", "bounce_dribble", "kuxir")
        level = 0. if solo_setup else rng.uniform(0, .04 if setup or name in ("flick", "pacing", "powerslide", "pogo") else .2)
        if name in ("control", "boost", "ground_dribble") and rng.random() < .5:
            level = rng.uniform(.2, 1.)
        drill = neural_drills.Attempt(module.reset(sim, size, seat, name, rng, level), name)
        before = sim.neural_frame(seat, 6.)
        proposal = (prerequisite if setup else module.demonstration)(name, before, rng)
        path = []
        history = History(name)
        opponents = ScriptedTeam("aggressive")
        allies = ScriptedTeam("control")
        for i, command in enumerate(proposal):
            # Ground control demonstrations can react to the preceding
            # touch. Verify the exact quantized commands in either case.
            if callable(command):
                command = command(before)
            target = labels({key: getattr(command, key) for key in CHANNELS})
            if -1 in target:
                return None
            controls = [Controls()] * (size * 2)
            for team, policy in ((seat % 2, allies), (1 - seat % 2, opponents)):
                slots = [k for k in range(team, 2 * size, 2) if k != seat]
                if slots and not solo_setup:
                    controls_for_team = policy([sim.neural_frame(k, 6 - i / 15) for k in slots], i == 0)
                    for k, action in zip(slots, controls_for_team, strict=True):
                        controls[k] = action
            controls[seat] = commands(target)
            if drill.override:
                drill.override(sim, controls, i)
            goal = sim.step_neural(*controls)
            after = sim.neural_frame(seat, 6 - (i + 1) / 15)
            _, success = drill.step(sim, before, after, controls[seat], goal or i + 1 == len(proposal))
            current = history.observe(before, commands(path[-1][2]) if path else None)
            # The deployed policy sees the current frame and the one two decisions ago.
            previous = path[-2][0] if len(path) >= 2 else path[0][0] if path else current
            path.append((current, previous, target))
            # Prerequisite examples have a separate bank and sampler. A
            # milestone never enters the full-success ring or its counters.
            if setup and drill.reached >= 2 and not goal and not after.me.demolished:
                self._retain(self.setups, name, path)
                return name
            if success and not setup:
                # Do not imitate the waiting time used to verify that the ball went in.
                strike = getattr(drill.task, "strike_at", None)
                if strike is not None:
                    del path[round(strike * 15):]
                if not path:
                    return None
                self._store(path)
                self._retain(self.specialists, name, path)
                return name
            if goal or after.me.demolished or drill.finished:
                break
            before = after
        return None

    def _retain(self, bank, name, path):
        x = np.stack([np.concatenate((now, prior)) for now, prior, _ in path])
        y = np.asarray([y for _, _, y in path], dtype=np.int64)
        if archive.retain(bank, name, x, y) and bank is not self.protected:
            self.dirty = True
            if bank is self.specialists:
                self.timing = None

    def _rehearse(self, bank, x, y, weights=None):
        # Sample short runs, including jump presses and releases, while
        # preserving the actual input history preceding each decision.
        choices = list(bank)
        i = 0
        while i < len(x):
            paths = self.rng.choice(choices) if weights is None else self.rng.choices(choices, weights)[0]
            states, controls = self.rng.choice(paths)
            length = min(len(x) - i, 5, len(states))
            j = self.rng.randrange(len(states) - length + 1)
            x[i:i+length] = states[j:j+length]
            y[i:i+length] = controls[j:j+length]
            i += length

    def sample(self, n):
        if not self.count:
            return None
        ids = self.rng.choices(range(self.count), k=n)
        # Reserve about one in eleven rows for takeoff once several
        # independent launches have succeeded. Sample the rest normally.
        launches = np.flatnonzero(self.launch[:self.count])
        if len(launches) >= 24:
            ids[::11] = self.rng.choices(launches, k=(n + 10) // 11)
        # Steering pulses and the short jump-release-flip sequence are
        # easily overwhelmed by straight driving on the rest of the path.
        kickoffs = np.flatnonzero(self.kickoff[:self.count])
        if len(kickoffs) >= 40:
            ids[3::11] = self.rng.choices(kickoffs, k=len(ids[3::11]))
        x, y = self.x[ids], self.y[ids]
        # Split one row in eleven equally between saves and kickoff starts.
        # Each mode needs two distinct verified paths. Keep the short-lived
        # bank in memory and leave specialist, takeoff and flip slots intact.
        for name, offset in zip(neural_curriculum.PROTECTED, (4, 15), strict=True):
            keys = [key for key, paths in self.protected.items() if key[0] == name and len(paths) >= 2]
            if keys:
                self._rehearse([self.protected[key] for key in keys], x[offset::22], y[offset::22],
                               [self.form.get(key, 1.) for key in keys])
        if self.specialists:
            # Preserve launch and kickoff slots. Give each available skill
            # the same chance regardless of how long its demonstration is.
            self._rehearse(self.specialists.values(), x[6::11], y[6::11])
            # Reserve one additional row in eleven for timing. A held
            # button on a long path cannot dominate short transitions.
            if self.timing is None:
                self.timing = _timing_windows(self.specialists)
            if self.timing:
                self._rehearse(self.timing, x[8::11], y[8::11])
        if self.setups:
            self._rehearse(self.setups.values(), x[9::22], y[9::22])
        # Recorded clips omit clock, flip status and pad state. Present
        # successful behaviour with both input conventions so these missing
        # values cannot identify the source of all competent play.
        for start in (0, WIDTH):
            # Also teach verified movement without a drill prompt, as in
            # ordinary match play. Mask both observation slices together.
            x[1::4, start + V4_WIDTH:start + V5_WIDTH] = 0
            x[::4, start + 1:start + 3] = 0
            x[::4, start + 6:start + 8] = 0
            x[::4, start + LEGACY_WIDTH - 8:start + LEGACY_WIDTH] = 0
        return x, y
