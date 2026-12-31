import unittest
from dataclasses import replace
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory

from arena import Car, Frame
from controller import _intercept
from driver import Driver
from policy import Model, options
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
