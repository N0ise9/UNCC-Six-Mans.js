"""Isolated specialist-bot pilot. Never writes live checkpoints or changes LAN."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import dist, hypot
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import torch

from arena import Controls
from neural_data import _scenes, _snapshot
from neural_features import History, CHANNELS, labels
from neural_model import Agent, NeuralTeam, imitation_loss, load_tensors, save_tensors
from neural_outcomes import FollowUp
from neural_play import ScriptedTeam, threat
from neural_race_probe import _start
from neural_trials import play_match
from simulation import Simulation


# Published RLGym release, for local non-commercial practice. No third-party
# code or weights are shipped. The installed native LAN bot is left alone.
NEXTO_REVISION = "2e6ed7d6ed2b352e8ff529d4a12a0c9c70c28cca"
NEXTO_FILES = {
    "agent.py": "af5e20b5741d58da2c12d769cb72c74590653f25fda3243cef73fe7127fe61bd",
    "nexto_obs.py": "7247046d836059ab4428fb8f08968af1a977cf3228f1462a0235cd7a825362b0",
    "nexto-model.pt": "bf5343b5eeacac6bf7cdb75dac4a5c14ba0f94d820eae75f00a211b6119d69fa",
}

NECTO_FILES = {
    "agent.py": "622a74f2f2572c1be00dd478553cf6efb963a4477fd100e007081676fb8b37a9",
    "necto_obs.py": "24d06285732bdb1159c45c6a9e1cd20acd00894e59c2ce839762995ea32d4ac5",
    "necto-model.pt": "137f94924afb0402af7ae9f12b7f2d7e47adff962afad4dbed7bf864c34c542b",
}


def verified_source(folder, name, refs=NEXTO_FILES):
    import io
    with (folder / name).open("rb") as stream:
        data = stream.read(2_000_001)
    if sha256(data).hexdigest() != refs[name]:
        raise ValueError(f"Unexpected {name}; use the pinned upstream revision.")
    return io.BytesIO(data) if name.endswith(".pt") else data.decode("utf-8")


def vendor(folder, bot, hashes):
    obsname = bot.lower() + "_obs.py"
    obs = verified_source(folder, obsname, hashes).replace(
        "from rlgym_compat.common_values import BLUE_TEAM, ORANGE_TEAM\n"
        "from rlgym_compat.game_state import GameState, PlayerData",
        "BLUE_TEAM, ORANGE_TEAM = 0, 1\nGameState = PlayerData = object")
    agent = verified_source(folder, "agent.py", hashes)
    model = verified_source(folder, bot.lower() + "-model.pt", hashes)
    module = ModuleType("pinned_" + obsname)
    exec(compile(obs, "pinned_" + obsname, "exec"), module.__dict__)
    actions = ModuleType("pinned_" + bot + "_actions")
    exec(compile(agent, "pinned_" + bot + "_actions", "exec"), actions.__dict__)
    return module, actions.Agent, torch.jit.load(model, map_location="cpu").eval()


def pad_values(frame, positions):
    pads = {(round(x), round(y / 10), big): int(cool <= 0)
            for x, y, big, cool in frame.pads}
    return [pads[(round(x), round(y / 10), z > 72)] for x, y, z in positions]


def seat_order(sim, slot):
    return [slot, *(i for i in range(slot % 2, len(sim._cars), 2) if i != slot),
            *range(1 - slot % 2, len(sim._cars), 2)]


def translated(action):
    if np.shape(action) != (8,) or not np.isin(action[:5], (-1, 0, 1)).all() or not np.isin(action[5:], (0, 1)).all():
        raise ValueError("Invalid teacher action")
    return Controls(*(float(x) for x in action[:5]), *(bool(x) for x in action[5:]))


def nexto_views(sim, frame, order, obs, quat):
    """Build the pinned driver's observation for every car in the given order."""
    encoded = [0, *frame.scores, *pad_values(frame, obs._boost_locations)]
    encoded += [*frame.ball, *frame.velocity, *frame.spin] * 2
    for i in order:
        b = sim._cars[i].get_state()
        r = b.rot_mat
        rot = np.asarray([v.as_tuple() for v in (r.forward, r.right, r.up)]).T
        state = [*b.pos.as_tuple(), *quat(rot), *b.vel.as_tuple(), *b.ang_vel.as_tuple()]
        encoded += [i, i % 2, *state, *state, 0, 0, 0, 0, 0,
                    int(b.is_demoed), int(b.is_on_ground), int(sim.frame(i).touched),
                    int(b.has_flip_or_jump()), b.boost / 100.]
    return obs.batched_build_obs(np.asarray(encoded)[None, :])


class Nexto:
    def __init__(self, folder):
        module, actions, self.model = vendor(folder, "Nexto", NEXTO_FILES)
        self.obs = module.NextoObsBuilder()
        self.quat = module.rotation_to_quaternion
        self.lookup = actions.make_lookup_table()
        self.previous = np.zeros(8, dtype=np.float32)

    def reset(self):
        self.previous.fill(0)

    @torch.inference_mode()
    def step(self, sim, slot):
        observation = nexto_views(sim, sim.neural_frame(slot), seat_order(sim, slot), self.obs, self.quat)
        self.obs.add_actions(observation, self.previous, 0)
        inp = tuple(torch.as_tensor(a, dtype=torch.float32) for a in observation[0])
        output, _ = self.model(inp)
        if output.shape != (1, len(self.lookup)) or not torch.isfinite(output).all():
            raise ValueError("Unexpected Nexto output")
        # Reset clears this buffer. A view here would erase a lookup row.
        self.previous[:] = self.lookup[int(output[0].argmax())]
        return translated(self.previous)


class Necto:
    def __init__(self, folder):
        module, cls, model = vendor(folder, "Necto", NECTO_FILES)
        self.obs = module.NectoObsBuilder()
        self.agent = cls.__new__(cls)
        self.agent.actor = model
        self.previous = np.zeros(8, dtype=np.float32)

    def reset(self):
        self.previous.fill(0)
        self.obs.boost_timers = None

    @torch.inference_mode()
    def step(self, sim, slot):
        frame = sim.neural_frame(slot)
        players = []
        for i in seat_order(sim, slot):
            b = sim._cars[i].get_state()
            car = SimpleNamespace(position=b.pos.as_tuple(), linear_velocity=b.vel.as_tuple(),
                                  angular_velocity=b.ang_vel.as_tuple(),
                                  forward=b.rot_mat.forward.as_tuple, up=b.rot_mat.up.as_tuple)
            players.append(SimpleNamespace(car_id=i, team_num=i % 2, car_data=car,
                                           boost_amount=b.boost / 100., on_ground=b.is_on_ground,
                                           has_flip=b.has_flip_or_jump()))
        ball = SimpleNamespace(position=frame.ball, linear_velocity=frame.velocity, angular_velocity=frame.spin)
        state = SimpleNamespace(players=players, ball=ball,
                                boost_pads=np.array(pad_values(frame, self.obs._boost_locations)))
        self.previous, _ = self.agent.act(self.obs.build_obs(players[0], state, self.previous), 1)
        return translated(self.previous)


GOOD = {"scored", "retained", "received"}


def earned(first, result, challenged, idle_good, base_good):
    return first and result in GOOD and challenged and not idle_good and not base_good


def rollout(sim, size, kind, seed, style, norm, teacher=None, idle=False, case=None):
    if case is None:
        slot, _, _, clock = _start(sim, size, kind, "open", seed)
    else:
        scene, slot = case
        sim.fresh_cars()
        sim.reset_scene(scene)
        clock = 120.
    rivals = ScriptedTeam(style)
    team = NeuralTeam(norm)
    h, previous, row_a, row_b = History(), None, None, None
    trail = []
    first = False
    reached = None
    tracker = None
    result = None
    contested = False
    active = 0
    if teacher is not None:
        teacher.reset()
    for tick in range(60):
        now = clock - tick / 15
        frames = [sim.neural_frame(i, now) for i in range(2 * size)]
        frame = frames[slot]
        inputs = h.observe(frame, previous)
        if h.fresh:
            row_a = row_b = inputs
        row = np.concatenate((inputs, row_a))
        row_a, row_b = row_b, inputs
        own, opp = list(range(slot % 2, 2 * size, 2)), list(range(1 - slot % 2, 2 * size, 2))
        actions = [None] * (2 * size)
        for i, a in zip(own, team([frames[i] for i in own], tick == 0), strict=True):
            actions[i] = a
        for i, a in zip(opp, rivals([frames[i] for i in opp], tick == 0), strict=True):
            actions[i] = a
        if teacher is not None:
            actions[slot] = teacher.step(sim, slot)
        if idle:
            actions[slot] = Controls()
        previous = actions[slot]
        active += bool(abs(previous.throttle) >= .5 or abs(previous.steer) >= .3 or previous.boost or previous.jump)
        trail.append((row, labels({k: getattr(previous, k) for k in CHANNELS})))
        goal = sim.step_neural(*actions)
        after = sim.frame(slot)
        hits = [i for i in range(2 * size) if sim.frame(i).touched]
        score = after.scores[slot % 2] - after.scores[1 - slot % 2] if goal else 0
        if tracker is None and hits:
            if hits != [slot] or after.me.demolished or (not idle and active < 2):
                break
            first, reached = True, tick
            contested = any(not sim.frame(i).me.demolished and
                            dist(sim.frame(i).me.pos, after.ball) <= 1300 for i in opp)
            tracker = FollowUp(frame, after, tick, threat)
        if tracker is not None:
            rival = any(i in opp for i in hits)
            if rival:
                break
            result = tracker.advance(after, tick, any(i != slot and i in own for i in hits),
                                     rival, score, tick == 59, threat)
            if result is not None:
                result = result[0]
                break
        if goal:
            break
    return (first, result, contested, reached), trail


def agent(state):
    m = Agent().eval()
    m.load_state_dict(state)
    return m


def replay_starts(snapshot, limit):
    """Select from pre-decision geometry only; no recorded inputs or outcomes."""
    data = _snapshot(snapshot)
    if data is None:
        raise ValueError("Invalid split replay snapshot")
    splits = {name: {n: [] for n in (1, 2, 3)} for name in ("check", "train")}
    seen = set()
    # Check first to ensure no identical scene can also be used to fit.
    for name in splits:
        count = Counter()
        for clip in data[1][name]:
            frames = _scenes(clip)
            if not frames:
                continue
            size = clip["size"]
            for scene in frames[::2]:
                ball = scene["ball"]
                if not (abs(ball[0]) < 3550 and abs(ball[1]) < 4550 and 88 <= ball[2] <= 1100):
                    continue
                kind = "ground" if ball[2] < 175 else "air" if ball[2] >= 325 else None
                if kind is None or count[size, kind] >= limit:
                    continue
                d = [dist(c["p"], ball) for c in scene["cars"]]
                slot = min(range(len(d)), key=d.__getitem__)
                opp = min(d[1-slot % 2::2])
                car = scene["cars"][slot]
                if (not 400 <= d[slot] <= 1750 or opp > d[slot] + 700 or
                        not 3 <= car["boost"] <= 100 or (kind == "ground" and car["p"][2] > 65)):
                    continue
                key = json.dumps([scene["ball"], scene["ballVelocity"], scene["cars"]], sort_keys=True)
                if key not in seen:
                    seen.add(key)
                    count[size, kind] += 1
                    splits[name][size].append((kind, (scene, slot)))
                    break
    return splits


def lessons(base, teachers, cases, training):
    positive, anchors, counters = [], [], Counter()
    for size, starts in cases.items():
        sim = Simulation(0, size, reference=True)
        for seed, (kind, case) in enumerate(starts):
            style = ("aggressive", "defensive")[seed % 2]
            prev, reference = rollout(sim, size, kind, seed, style, base, case=case)
            bucket = f"{size}/{kind}"
            counters[bucket + "/attempts"] += 1
            counters[bucket + "/base_first"] += prev[0]
            counters[bucket + "/base_useful"] += prev[0] and prev[1] in GOOD and prev[2]
            options = []
            idle_good = None
            for name, teacher in teachers.items():
                new, trail = rollout(sim, size, kind, seed, style, base, teacher, case=case)
                counters[f"{bucket}/{name}_first"] += new[0]
                counters[f"{bucket}/{name}_useful"] += new[0] and new[1] in GOOD and new[2]
                if new[0] and new[1] in GOOD and new[2]:
                    if idle_good is None:
                        idle, _ = rollout(sim, size, kind, seed, style, base, idle=True, case=case)
                        # The idle check intentionally detects passive results
                        # too. It has no candidate first-touch activity gate.
                        idle_good = idle[0] and idle[1] in GOOD
                    if earned(*new[:3], idle_good, prev[0] and prev[1] in GOOD):
                        counters[f"{bucket}/{name}_examples"] += 1
                        options.append((new[1] != "scored", new[3], name, trail))
            if training:
                if options:
                    _, _, name, trail = min(options)
                    positive.append((bucket, name, trail))
                anchors.extend(reference[::2])
    return positive, anchors, dict(counters)


def eligible_teachers(report):
    return {key for key, n in report.items() if key.endswith('_examples') and n >= 4}


def fit(base_state, positive, anchors, steps):
    # Same step count, anchors, optimizer and init. The treatment gets a small
    # auxiliary example loss; the control uses matched self-distillation.
    control, candidate = agent(base_state), agent(base_state)
    opts = [torch.optim.Adam(m.actor.parameters(), lr=2e-5) for m in (control, candidate)]
    rng = np.random.default_rng(63)

    def rows(source, count):
        data = [source[i] for i in rng.integers(len(source), size=count)]
        return torch.as_tensor(np.stack([x for x, _ in data]), dtype=torch.float32), \
            torch.as_tensor(np.stack([y for _, y in data]), dtype=torch.long)

    for _ in range(steps):
        x, _ = rows(anchors, 128)
        xx, y = rows(positive, 32)
        with torch.no_grad():
            target = control.action_logits(x).softmax(-1).clone()
            target_aux = control.action_logits(xx).softmax(-1).clone()
        def keep(m, xx, p):
            return -(m.action_logits(xx).log_softmax(-1) * p).mean()
        for i, (m, opt) in enumerate(zip((control, candidate), opts, strict=True)):
            opt.zero_grad(set_to_none=True)
            m.zero_grad(set_to_none=True)
            loss = keep(m, x, target) + .16 * (imitation_loss(m.action_logits(xx), y)
                                             if i else keep(m, xx, target_aux))
            loss.backward()
            opt.step()
    return control, candidate


def transfer(control, candidate, size, starts):
    results = Counter()
    sim = Simulation(0, size, reference=True)
    for seed, (kind, case) in enumerate(starts):
        for tag, player in (("control", control), ("examples", candidate)):
            before, _ = rollout(sim, size, kind, seed, ("aggressive", "control")[seed % 2], player, case=case)
            results[kind + "/starts"] += tag == "control"
            results[f"{kind}/{tag}_first"] += before[0]
            results[f"{kind}/{tag}_useful"] += before[0] and before[1] in GOOD and before[2]
    return dict(results)


def full_matches(control, candidate, sizes, count):
    # Reporting only. Side-swapped, 5-minute regulation, unchanged rivals.
    for size in sizes:
        for i in range(count):
            style = ("aggressive", "defensive", "control")[i % 3]
            for side in (0, 1):
                row = dict(size=size, style=style, seed=771999 + i, side=side)
                for tag, player in (("control", control), ("examples", candidate)):
                    pair = [NeuralTeam(player), ScriptedTeam(style)]
                    if side:
                        pair.reverse()
                    score = play_match(size, row["seed"], *pair)
                    row[tag] = [score[side], score[1 - side]]
                print(json.dumps(row), flush=True)
                yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--replays", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="New directory outside all live training folders")
    p.add_argument("--cases", type=int, default=24)
    p.add_argument("--pairs", type=int, default=3)
    args = p.parse_args()
    output = args.output.resolve()
    import os
    from policy import HOME
    if (not 2 <= args.cases <= 128 or not 0 <= args.pairs <= 12 or
            output.is_relative_to(HOME.resolve()) or output.is_relative_to(Path(__file__).resolve().parents[1])):
        p.error("Use bounded tests and a new isolated output directory.")
    output.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    if os.name == "nt":
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    source = load_tensors(args.checkpoint)
    base = agent(source["agent"])
    teachers = {"nexto": Nexto(args.source), "necto": Necto(args.source / "necto")}
    sizes = (1, 2, 3)
    cases = replay_starts(args.replays, args.cases)
    examples, anchors, report = lessons(base, teachers, cases["train"], True)
    # Do not use held-out starts for teacher choice, weighting, or fitting.
    eligible = eligible_teachers(report)
    pos = [row for bucket, name, trail in examples if f"{bucket}/{name}_examples" in eligible for row in trail]
    _, _, held = lessons(base, teachers, cases["check"], False)
    receipt = {"generation": source["generation"], "teachers": list(teachers), "revision": NEXTO_REVISION,
               "lessons": report, "unseenTeacherChecks": held, "eligible": sorted(eligible),
               "imitationRows": len(pos)}
    print(json.dumps(receipt), flush=True)
    (output / "result.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    if len(pos) < 32:
        return
    ctrl, cand = fit(source["agent"], pos, anchors, 48)
    receipt["transfer"] = [transfer(ctrl, cand, s, cases["check"][s]) for s in sizes]
    print(json.dumps({"transfer": receipt["transfer"]}), flush=True)
    save_tensors(output / "candidate.pt", {"agent": cand.state_dict(), "generation": source["generation"]})
    (output / "result.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    receipt["fullMatches"] = []
    for row in full_matches(ctrl, cand, sizes, args.pairs):
        receipt["fullMatches"].append(row)
        (output / "result.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
