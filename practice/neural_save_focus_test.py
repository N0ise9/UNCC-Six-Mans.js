import random
import unittest

from neural_save_focus import KINDS, direct_threat, panel, reset
from simulation import Simulation


class SaveFocusTest(unittest.TestCase):
    def test_on_net_both_sides_and_heights(self):
        for size in (1, 3):
            sim = Simulation(22841, size, reference=True)
            for slot in (0, 1):
                for kind in KINDS:
                    heights = set()
                    for seed in range(6):
                        rng = random.Random(556 + seed)
                        self.assertTrue(reset(sim, size, slot, rng, kind=kind))
                        frame = sim.frame(slot)
                        self.assertTrue(direct_threat(frame))
                        self.assertFalse(frame.touched)
                        self.assertFalse(frame.kickoff)
                        self.assertEqual(frame.me.team, slot % 2)
                        self.assertGreater(abs(frame.me.pos[1]), abs(frame.ball[1]))
                        self.assertNotEqual(frame.me.pos[0], frame.ball[0])
                        heights.add(round(frame.ball[2]))
                    if kind == "high":
                        self.assertGreater(len(heights), 1)
                        self.assertGreater(min(heights), 270)
                    else:
                        self.assertEqual(heights, {93})

    def test_seed_is_reproducible(self):
        def create():
            sim = Simulation(97, 2, reference=True)
            self.assertTrue(reset(sim, 2, 3, random.Random(37), kind="cross_post"))
            return sim.frame(3)
        self.assertEqual(create(), create())

    def test_idle_does_not_get_save_credit(self):
        rows = panel({"idle": None}, pairs=2, sizes=(1,))
        self.assertEqual([r["kind"] for r in rows], list(KINDS))
        self.assertTrue(all(r["starts"] == 2 for r in rows))
        self.assertTrue(all(r["safe"] == 0 and r["conceded"] == 2 for r in rows))
