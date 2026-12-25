"""One isolated RocketSim drill with a pinned neural export. No training or telemetry."""
import json
import sys
from random import Random
from secrets import randbits
from types import SimpleNamespace

import neural_drills
import neural_joint
import neural_tactics
import neural_trials
from neural_live import NeuralSeat, controller_files, load_approved
from neural_play import ScriptedTeam
from neural_features import CHANNELS, pass_role
from neural_variation import vary
from policy import HOME
from simulation import Simulation


SKILLS = (*neural_trials.SKILLS, *neural_drills.MODULES, "joint_pass")
FOLDER = HOME / "neural"


def controller(size, folder=FOLDER):
    """Prefer the newest exhibition candidate, then compatible approved exports."""
    for path, preview in controller_files(folder, (size, size), self_play=True):
        try:
            generation, weights = load_approved(path)
            return generation, weights, preview
        except Exception:
            continue
    raise RuntimeError("No compatible neural controller is available.")


class Driver:
    """Run the regular 15 Hz seat logic with one in-memory model for the whole play."""
    def __init__(self, weights, objective=None):
        pinned = SimpleNamespace(exhibition=SimpleNamespace(model=None),
                                 select=lambda *args: ((None, weights), False))
        self.seat = NeuralSeat(SimpleNamespace(approved=pinned), objective)

    def step(self, frame):
        action = self.seat.step(frame)
        if action is None:
            raise RuntimeError("The neural controller could not produce a valid action.")
        return action


def _snapshot(sim, previous=()):
    # World axes and units match the game. Slots alternate Blue and Orange.
    state = sim._arena.ball.get_state()
    angle = state.rot_mat.as_angle()
    ball = dict(p=list(state.pos.as_tuple()), v=list(state.vel.as_tuple()),
                w=list(state.ang_vel.as_tuple()), r=[angle.pitch, angle.yaw, angle.roll])
    cars = []
    for i, frame in enumerate(sim._frames):
        c = frame.me
        cars.append(dict(p=list(c.pos), v=list(c.vel), w=list(c.angular), r=[c.pitch, c.yaw, c.roll],
                         boost=c.boost, grounded=c.grounded, demolished=c.demolished,
                         touched=frame.touched and not (previous and previous[i])))
    return dict(t=sim.frame(0).time, ball=ball, cars=cars)


def _advance(sim, controls, frames):
    # Same decision interval as Simulation.step_neural. Observe every second
    # physics tick for playback, pooling contacts for the 15 Hz scoring code.
    sim._apply(controls)
    touches = [False] * len(controls)
    for _ in range(4):
        previous = touches.copy()
        sim._arena.step(2)
        sim._observe(touches)
        frames.append(_snapshot(sim, previous))
        if any(sim.frame(0).scores):
            return True
    return False


def _row(rows, key, value):
    if isinstance(rows, list):
        for row in rows:
            if isinstance(row, dict) and type(row.get(key)) is type(value) and row[key] == value:
                return row
    return {}


def _unit(x):
    return type(x) in (float, int) and 0 <= x <= 1


def _training_level(skill, size, folder, rng):
    """Reproduce fresh-start sampling from the published, read-only trainer status."""
    try:
        with (folder / "status.json").open("rb") as stream:
            data = stream.read(1_000_001)
        status = json.loads(data) if len(data) <= 1_000_000 else {}
    except (OSError, ValueError, RecursionError, OverflowError):
        status = {}
    if not isinstance(status, dict):
        status = {}
    quality = status.get("quality")
    if not isinstance(quality, dict):
        quality = {}
    if skill in neural_drills.MODULES:
        row = _row(status.get("drills"), "name", skill)
        mode = _row(row.get("byMode"), "size", size)
        level = mode.get("level")
        if not _unit(level):
            level = row.get("level")
        if _unit(level):
            levels = {f"{skill}_{size}": level}
            stage = mode.get("stage")
            if type(stage) is int and stage in (1, 2, 3):
                levels[f"stage_{skill}_{size}"] = stage
            return round(neural_drills.draw_level(skill, levels, size, rng), 4), levels
    elif skill == "joint_pass":
        level = _row(quality.get("joint"), "size", size).get("level")
        if _unit(level):
            return neural_joint.difficulty(size, {f"joint_{size}": level}, rng), {}
    else:
        # Match neural_train and Cycle.start. Only a short list of the
        # trainer's recent per-mode estimates is published in the dashboard.
        row = _row(status.get("skills"), "name", skill)
        n, won = row.get("attempts"), row.get("successes")
        if type(n) is int and type(won) is int and 0 <= won <= n:
            level = (won + 1) / (n + 8)
            mode = _row(quality.get("curriculum"), "size", size)
            recent = _row(mode.get("focus"), "name", skill).get("recent")
            if _unit(recent):
                level = (level + recent) / 2
            sampled = rng.random() if rng.random() < .25 else min(1., level + rng.uniform(0., .25))
            return round(sampled, 4), {}
    return rng.uniform(0, .2), {}


def _start(skill, size, seed, level, folder=FOLDER, *, arena=None):
    if (skill not in SKILLS or type(size) is not int or size not in (1, 2, 3)
            or (skill == "joint_pass" and size == 1)):
        raise ValueError("Unsupported drill or team size.")
    if seed is None:
        seed = randbits(32)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Invalid seed.")
    levels = {}
    if level is None:
        level, levels = _training_level(skill, size, folder, Random(f"level:{seed}"))
        broad = Random(f"range:{seed}")
        if skill != "joint_pass" and broad.random() < .30:
            level = round(broad.random(), 4)
    if not _unit(level):
        raise ValueError("Invalid difficulty.")
    start = _prepare(skill, size, seed, level, levels, arena or Simulation(seed, size))
    # Apply the trainer's variation to playback, including explicit replays of
    # the same seed and level. The independent fixture bank calls _prepare.
    sim, drill, passing = start[:3]
    vary(sim, 0, skill, Random(seed ^ 392081), passing.drill if passing else drill)
    return start


def _prepare(skill, size, seed, level, levels, sim, *, academy=False):
    rng = Random(seed)
    drill = passing = None
    if skill == "joint_pass":
        passing = neural_joint.Pass(neural_tactics.reset(sim, size, 0, "pass_play", rng, level,
                                                        joint=True, academy=academy))
    elif skill in neural_drills.MODULES:
        # Academy assigns consecutive seeds across triples of difficulty
        # groups. Alternating entries balances each group and keeps playback
        # identical to the original start without exposing a cue to the model.
        drill = neural_drills.start(skill, levels, sim, size, 0, rng, difficulty=level,
                                    wave_ground=bool(seed & 1), academy=academy)
    else:
        neural_trials.reset_skill(sim, size, 0, skill, rng, level, approaches=True,
                                  outlet=academy and skill == "defense", flight_entry=academy and skill == "aerial")
    return sim, drill, passing, seed, level, rng


def setup(skill, size, *, folder=FOLDER, seed=None, level=None):
    """Return the physical start alone, without needing a model."""
    sim, *_ = _start(skill, size, seed, level, folder)
    return _snapshot(sim)


def attempt(skill, size, *, folder=FOLDER, seed=None, level=None):
    start = _start(skill, size, seed, level, folder)
    _, _, _, seed, level, _ = start
    generation, weights, preview = controller(size, folder)
    success, frames, inputs = _play(skill, size, start, weights, cued=True, record=True)
    return dict(skill=skill, size=size, generation=generation, preview=preview, level=level,
                seed=seed, success=success, duration=frames[-1]["t"], frames=frames, inputs=inputs)


def _play(skill, size, start, weights, *, cued, record):
    """Use the same seat logic and scoring for playback and paired diagnostics."""
    sim, drill, passing, _, _, rng = start
    blue = []
    for slot in range(0, size * 2, 2):
        objective = pass_role(passing.drill, slot) if passing else skill if slot == 0 else None
        blue.append(Driver(weights, objective if cued else None))
    rivals = ScriptedTeam(rng.choice(("control", "aggressive", "defensive")))
    frames = [_snapshot(sim)] if record else []
    inputs = []
    length = 90 if drill else 75
    success = False

    def observe(tick):
        return [sim.neural_frame(i, (length - tick) / 15) for i in range(2 * size)]

    before = observe(0)
    trial = neural_trials.CoreAttempt(skill, before[0]) if not drill and not passing else None
    for tick in range(length + (neural_joint.FOLLOW_TICKS if passing else 0)):
        controls = [None] * (2 * size)
        controls[::2] = [driver.step(frame) for driver, frame in zip(blue, before[::2])]
        controls[1::2] = rivals(before[1::2], tick == 0)
        if drill and drill.override:
            drill.override(sim, controls, tick)
        if record:
            inputs.append(dict(t=before[0].time, **{key: getattr(controls[0], key) for key in CHANNELS}))
            goal = _advance(sim, controls, frames)
        else:
            goal = sim.step_neural(*controls)
        done = goal or tick + 1 == length
        after = observe(tick + 1)
        if drill:
            _, reached = drill.step(sim, before[0], after[0], controls[0], done)
            success |= reached
            done |= drill.finished
        elif passing:
            _, done = passing.step(sim, before[::2], after[::2], controls[::2], done)
            if passing.receiver is not None and not passing.ticks and not goal:
                length = tick + 1 + neural_joint.FOLLOW_TICKS
                done = False
            success = passing.drill.success
        else:
            success = trial.observe(sim, 0, controls[0])
            done |= trial.closed
        if done:
            break
        before = after
    return bool(success), frames, inputs


if __name__ == "__main__":
    try:
        name, count = sys.argv[1:]
        result = attempt(name, int(count))
        print(json.dumps(result, separators=(",", ":"), allow_nan=False))
    except RuntimeError as error:
        sys.exit(str(error))
    except Exception:
        sys.exit("Could not run the requested drill.")
