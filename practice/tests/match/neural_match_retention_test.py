"""CPU checks for open-play lessons and checkpoint-safe proposal sequences."""
from io import BytesIO
from unittest import TestCase

import numpy as np
import torch

from arena import Controls
from match_freedom import INPUTS, _lesson_batch
from match_policy import BASE_WIDTH, N
from match_retention import CHECKS, LENGTH, LIMIT, Retention


def example(start=0, *, seats=1, length=LENGTH, source="regulation", first=30, kind="save"):
    game = dict(paths=[], events=[(first+length-1, seats-1, kind)], commands=[],
                firstTick=first, source=source)
    for seat in range(seats):
        path, commands = [], []
        for tick in range(length):
            obs = np.zeros(INPUTS, np.float32)
            obs[0:3] = (start/128., tick/32., seat/4.)
            obs[10:12] = 1.
            obs[BASE_WIDTH-N] = obs[-9] = obs[-8] = obs[-1] = 1.
            obs[-17] = -.25
            command = Controls(-.1234567, tick/64., roll=.8, jump=tick in (1, 2), boost=bool(seat))
            commands.append(command)
            # Deliberately disagree with the actual command. A stored latent
            # or copied protected proposal would reverse, not reproduce, it.
            path.append(((obs, np.ones(8), np.ones(14)), 14., False))
        game["paths"].append(path)
        game["commands"].append(commands)
    return game


class RetentionTests(TestCase):
    def test_sparring_rows_need_an_observed_result_in_a_training_game(self):
        r = Retention()
        data = example(kind="shot")
        rows = [(record[0], cmd, 1.) for (record, _, _), cmd in
                zip(data["paths"][0], data["commands"][0], strict=True)]
        case = dict(firstTick=30, source="regulation", examples=[rows], events=data["events"])
        self.assertEqual(r.collect([case], direct=False), 0)
        case["sparring"] = True
        self.assertEqual(r.collect([dict(case, source="exam"), dict(case, events=[])], direct=False), 0)
        self.assertEqual(r.collect([case], direct=False), 1)
        self.assertEqual(r.report()["bySource"], {"teacher": 1})

    def test_contact_tick_selects_the_right_seat_and_the_actual_absolute_sequence(self):
        r = Retention()
        game = example(seats=2, length=3*LENGTH)
        self.assertEqual(r.collect([game], direct=False), 3)
        x, commands = r.export()
        self.assertEqual(x.shape, (3, INPUTS))
        self.assertEqual(commands.shape, (3, LENGTH, 8))
        self.assertEqual((x.dtype, commands.dtype), (np.float32, np.float32))
        self.assertFalse(x[:, BASE_WIDTH-N:BASE_WIDTH].any() or x[:, -8:].any())
        np.testing.assert_equal(x[:, -17], -.25)
        np.testing.assert_equal(x[:, -9], 1.)
        np.testing.assert_equal(x[:, 2], .25)
        np.testing.assert_equal(x[:, 1], np.array([16, 8, 0])/32.)
        np.testing.assert_equal(commands[-1, :, 5], [0, 1, 1, 0, 0, 0, 0, 0])
        np.testing.assert_equal(commands[0, :, 1], np.arange(16, 24)/64.)
        np.testing.assert_equal(commands[:, :, 6], 1.)
        np.testing.assert_equal(commands[:, :, 0], np.float32(-.1234567))
        self.assertTrue(game["paths"][1][0][0][0][-8])
        self.assertTrue(game["paths"][1][0][0][0][BASE_WIDTH-N])
        lessons = r.lessons(100, 8)
        self.assertEqual(len(lessons), 8)
        self.assertIsInstance(lessons[0][1], Controls)
        self.assertEqual(len(_lesson_batch(lessons, direct=True)[0]), 8)
        x.fill(0.)
        commands.fill(0.)
        lessons[0][0].fill(0.)
        self.assertEqual(r.export()[0][0, 2], .25)
        self.assertTrue(r.export()[1][0, 0, 6])

    def test_teacher_retake_and_autonomous_labels_share_no_optimizer_records(self):
        teacher = example(source="retry", kind="pass")
        commands = teacher.pop("commands")[0]
        teacher["examples"] = [[(p[0][0], c, 1.) for p, c in zip(teacher.pop("paths")[0], commands)]]
        r = Retention()
        self.assertEqual(r.collect([dict(teacher, source="exam")], direct=False), 0)
        self.assertEqual(r.collect([teacher], direct=False), 1)
        self.assertEqual(r.collect([example(1, source="lan", kind="control"),
                                    example(2, source="replay", kind="pressure")], direct=True), 2)
        self.assertEqual(r.report()["bySource"], {"autonomous": 2, "teacher": 1})
        self.assertEqual(r.report()["byKind"], {"pass": 1, "pressure": 1, "control": 1})
        self.assertEqual(r.collect([teacher], direct=False), 0)
        self.assertEqual(r.report()["accepted"], 3)
        self.assertEqual(r.lessons(0, limit=0), [])

    def test_no_held_out_or_unverified_samples_and_no_crossing_boundaries(self):
        r = Retention()
        self.assertEqual(r.export()[0].shape, (0, INPUTS))
        self.assertEqual(r.export()[1].shape, (0, LENGTH, 8))
        self.assertEqual(r.collect([{}, example(source="exam"), example(kind="touch"),
                                    example(length=3), example(kind="goal")], direct=False), 0)
        for reason in ("conceded", "ownGoal", "giveaway"):
            game = example(length=2*LENGTH)
            game["events"] = [(37, 0, "shot"), (42, 0, reason)]
            self.assertEqual(r.collect([game], direct=False), 0)
        retry = example(source="retry")
        retry["counts"] = {"goalsAgainst": 1}
        self.assertEqual(r.collect([retry], direct=True), 0)
        for reason in ("kickoff", "reset", "missing", "nonfinite", "invalid", "idle"):
            game = example()
            path = game["paths"][0]
            if reason == "kickoff":
                path[1][0][0][13] = 1.
            if reason == "reset":
                path[3] = (*path[3][:2], True)
            if reason == "missing":
                game["commands"][0].pop()
            if reason == "nonfinite":
                path[3][0][0][11] = np.nan
            if reason == "invalid":
                game["commands"][0][1] = Controls(steer=2.)
            if reason == "idle":
                game["commands"][0] = [Controls()]*LENGTH
            self.assertEqual(r.collect([game], direct=True), 0, reason)
        game = example(length=3*LENGTH)
        path = game["paths"][0]
        path[9] = (*path[9][:2], True)
        game["events"] = [(37, 0, "pressure"), (37, 0, "shot"), (42, 0, "conceded"),
                          (53, 0, "save")]
        self.assertEqual(r.collect([game], direct=True), 2)
        self.assertEqual(r.report()["byKind"], {"shot": 1, "save": 1})

    def test_competence_fades_help_only_after_repeated_fresh_matched_success(self):
        r = Retention()
        r.collect([example()], direct=False)
        idle = dict(games=8, wins=0, losses=0, goalsFor=0, goalsAgainst=0, touches=0)
        active = dict(idle, touches=10, saves=1)
        for g, outcome in enumerate((idle, dict(active, touches=1), dict(active, goalsAgainst=1)), 1):
            r.assess(g, outcome, active)
            self.assertEqual(r.strength, 1.)
        r.assess(5, dict(active, games=7), active)
        self.assertEqual(r.report()["assessedAt"], 3)
        for i in range(CHECKS):
            r.assess(6+i, active, active)
            r.assess(6+i, active, active)
            self.assertEqual(r.report()["streak"], i+1)
        self.assertEqual(r.strength, 0.)
        self.assertFalse(r.lessons(71))
        self.assertEqual(len(r.export()[0]), 1)
        r.assess(99, idle, active)
        self.assertEqual(r.strength, 1.)
        self.assertEqual(len(r.lessons(71)), LENGTH)

    def test_bounded_roundtrip_and_invalid_checkpoint(self):
        r = Retention()
        r.collect([example()], direct=False)
        r.collect([example(i, kind="control") for i in range(1, LIMIT+40)], direct=True)
        self.assertEqual(r.report()["sequences"], LIMIT)
        self.assertEqual(r.report()["byKind"]["save"], 1)
        state = r.state()
        data = BytesIO()
        torch.save(state, data)
        self.assertLess(data.tell(), 2_000_000)
        data.seek(0)
        other = Retention(torch.load(data, weights_only=True, map_location="cpu"))
        self.assertEqual(r.report(), other.report())
        for a, b in zip(r.export(), other.export()):
            np.testing.assert_array_equal(a, b)
        for key, value in (("version", 4), ("accepted", 0), ("tags", []), ("actions", torch.zeros(3))):
            with self.assertRaises(ValueError):
                Retention(dict(state, **{key: value}))
        state["states"][0, 0, -1] = 1.
        with self.assertRaises(ValueError):
            Retention(state)
        self.assertEqual(r.export()[0][0, -1], 0.)
        self.assertEqual(Retention(Retention().state()).report()["labels"], 0)

    def test_v1_champion_keeps_its_rows_when_the_bank_grows(self):
        from gpu_moves import restore
        from match_moves import SPAWNS, STEPS, Strategy
        from match_retention import nearby

        memory = Retention()
        memory.collect([example(i) for i in range(64)], direct=True)
        state = memory.state()
        self.assertEqual((state["version"], len(state["tags"])), (1, 64))
        restored = Retention(state)
        restored.collect([example(65)], direct=True)
        self.assertEqual(restored.report()["sequences"], 65)
        for old, new in zip(memory.export(), restored.export()):
            np.testing.assert_array_equal(old, new[:64])
        restored.collect([example(i) for i in range(66, LIMIT+1)], direct=True)
        planner = Strategy("cpu")
        for bank in (memory, restored):
            launch = np.zeros((len(SPAWNS), STEPS, 8), np.float32)
            launch[:, 0, 0] = 1.
            moves = planner.export(launch, bank)
            loaded = restore([torch.tensor(a) for a in moves.arrays()])
            self.assertEqual(nearby(loaded.starts, loaded.starts[-1]), len(bank.entries)-1)
            np.testing.assert_array_equal(loaded.actions, moves.actions)

    def test_duplicate_ground_approaches_do_not_evict_a_rare_aerial_in_the_same_group(self):
        memory = Retention()
        rising = example(kind="shot")
        for record, _, _ in rising["paths"][0]:
            record[0][11] = 0.
            record[0][17] = .32
        memory.collect([rising], direct=True)
        memory.collect([example(i, kind="shot") for i in range(1, LIMIT+25)], direct=True)
        self.assertEqual(memory.report()["sequences"], LIMIT)
        starts, _ = memory.export()
        self.assertEqual(np.sum(starts[:, 11] == 0), 1)
        self.assertEqual(memory.report(), Retention(memory.state()).report())
