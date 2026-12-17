import unittest
from collections import Counter
from dataclasses import replace
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import train
from arena import Car, Frame
from controller import _intercept
from driver import Driver
from policy import Model, options
from replay_prior import ReplayBook
from skills import fit, observe, read_key, touch_key


BLUE = Car(1, 0, (0, -1200, 17), (0, 1000, 0), pi / 2, 40)
ORANGE = Car(2, 1, (0, 1595, 17), (0, -400, 0), -pi / 2, 40)
SOLO = Frame(0, BLUE, (ORANGE,), (0, 0, 93), (0, 0, 0))
AFTER = replace(SOLO, time=0.36, me=replace(BLUE, pos=(0, -845, 17)),
                others=(replace(ORANGE, pos=(0, 1375, 17)),))


def samples():
    rows = {}
    for i in range(100):
        observe(rows, SOLO, AFTER, "control", i % 5 == 0)
    return rows


class SharedSkillsTests(unittest.TestCase):
    def test_measured_reach_changes_the_ground_intercept(self):
        bias = fit(samples())[touch_key(SOLO, "control")]
        self.assertLess(bias, 0)
        prediction = ((0.75, (0, -30, 93)), (0.9, (0, -20, 93)))
        frame = replace(SOLO, prediction=prediction)
        self.assertEqual(_intercept(frame, False)[0], 0.75)
        self.assertEqual(_intercept(frame, False, bias)[0], 0.9)
        self.assertIsNone(touch_key(frame, "cover"))
        self.assertIsNone(touch_key(replace(frame, kickoff=True), "strike"))

    def test_solo_observations_inform_team_pressure_and_keep_rotations(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp)
            path = home / "matches.json"
            Model(skills=samples()).save(path)
            driver = Driver(path=path)
            driver.policy.explore = 0
            for size in (1, 2, 3):
                other = tuple(replace(BLUE, id=i, team=i % 2, pos=(0, 4600 if i % 2 else -4600, 17))
                              for i in range(4, 4 + 2 * (size - 1)))
                frame = replace(SOLO, others=(ORANGE, *other))
                self.assertIn("/space/", options(frame)[0])
                driver.reset()
                comparisons = driver.policy.model.counts["read_uses"]
                driver.step(frame)
                self.assertTrue(driver.key.startswith(f"{size}/contest/"))
                self.assertEqual(driver.policy.model.counts["read_uses"], comparisons + 1)
                if size > 1:
                    mate = replace(other[0], pos=(0, -200, 17))
                    driver.reset()
                    driver.step(replace(frame, others=(ORANGE, mate, *other[1:])))
                    self.assertIn("/rotate/", driver.key)
                    self.assertIn(driver.action, ("support", "cover"))
            driver.reset()
            driver.step(replace(SOLO, others=(replace(ORANGE, pos=(0, 3500, 17)),)))
            self.assertLess(driver.touch, 0)
            driver.save()
            self.assertEqual(Model.load(path).counts["touch_uses"], 1)
            self.assertFalse((home / "driver.json").exists())

    def test_reject_unreliable_measurements_and_failed_checks(self):
        rows = {}
        for frame in [replace(AFTER, time=2), replace(AFTER, kickoff=True), replace(AFTER, ball=(600, 0, 93)),
                      replace(AFTER, scores=(1, 0)), replace(AFTER, me=replace(BLUE, id=0))]:
            observe(rows, SOLO, frame, "control", False)
        self.assertFalse(rows)
        rows = samples()
        self.assertGreater(fit(rows)[read_key(SOLO, ORANGE)], 0)
        for row in rows.values():
            row[4] *= -1
        self.assertEqual(fit(rows), {})
        self.assertFalse(fit({"touch/drive": [20, 2000, 200000, 0, 0, 0]}))

    def test_all_modes_test_same_pool_and_retain_previous_tactics_on_regression(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp)
            path = home / "training.json"
            promoted = home / "validated.json"
            book = ReplayBook(home / "replays.json")
            seen = {}

            def run(model, opponent, n, seed, *, train, size, book, progress, replay=None):
                if train:
                    if size == 1:
                        model.skills.update(samples())
                    model.counts.update(drills=n, updates=n)
                    model.values[f"{size}/space/0/strike"] = (0.5, n)
                elif model is not opponent:
                    seen[size] = model.tuning[str(size)]
                return Counter(drills=n, scored=int(size != 2 and model is not opponent))

            with patch.multiple(train, HOME=home, TRAINING=path, PROMOTED=promoted, BATCH=home / "batch.json",
                                run_drills=run, ReplayBook=lambda: book), patch("train.benchmark"), patch("builtins.print"):
                train.train(30, 17)
            self.assertEqual(seen, {s: fit(samples()) for s in train.SIZES})
            self.assertEqual(Model.load(path).skills, samples())
            self.assertEqual(Model.load(promoted).tuning, {"1": seen[1], "3": seen[3]})
            driver = Driver(path=home / "matches.json")
            driver.step(SOLO)
            self.assertIn("/contest/", driver.key)
            self.assertEqual(driver.policy.model.counts["read_uses"], 1)

    def test_skills_can_transfer_even_when_new_tactics_regress_and_vice_versa(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp)
            path = home / "training.json"
            approved = home / "validated.json"
            parts = {size: Model({f"{size}/space/0/control": (0.1, 2)}, Counter(drills=1, updates=2))
                     for size in train.SIZES}
            train.combine(parts, "a" * 32).save(approved)
            training = train.combine(parts)
            training.skills = samples()
            training.save(path)
            starts = {}

            def run(model, opponent, n, seed, *, train, size, book, progress, replay=None):
                if train:
                    model.counts["drills"] += n
                    return Counter(drills=n)
                self.assertEqual(seed, starts.setdefault(size, seed))
                self.assertFalse(opponent.tuning)
                tuned = bool(model.tuning)
                if model.counts["drills"] == 1:
                    goals = (6 if size == 2 else 3) if tuned else 4
                else:
                    # The challenger must use the timing that won the separate test.
                    self.assertEqual(tuned, size == 2)
                    goals = 5 if size != 3 else 4
                return Counter(drills=n, scored=goals)

            with patch.multiple(train, HOME=home, TRAINING=path, PROMOTED=approved, BATCH=home / "batch.json",
                                run_drills=run, ReplayBook=lambda: ReplayBook(home / "replays.json")), \
                    patch("train.benchmark"), patch("builtins.print"):
                train.train(30, 21)
            saved = Model.load(approved)
            self.assertEqual(saved.tuning, {"2": fit(samples())})
            self.assertEqual([saved.by_mode[str(s)]["drills"] for s in train.SIZES], [11, 1, 1])
            self.assertEqual(Model.load(path).skills, samples())
