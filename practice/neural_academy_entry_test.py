"""Validate launch and wall approaches in the full field, including the exit angle."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from academy_audit import starts
from academy_episode import episode
from academy_feedback import measures
from academy_mechanics import Instruction
from academy_suite import curriculum


class EntryTests(TestCase):
    def test_run_up_and_wall_entry_produce_precise_upfield_hits(self):
        for key, level, minimum in (("aerial", 5, 6), ("aerial", 7, 8), ("wall", 7, 6)):
            with self.subTest(skill=key, level=level):
                skill = curriculum(key)
                course = dict(level=level, practiceRadius=skill.levels[level-1].radius)
                guide = Instruction(level, course["practiceRadius"], candidates=3)
                cases = [args for _, args in starts(key, level, 2026122441, 9)]
                rows = [guide.demonstrate(args) for args in cases]
                result = measures(skill, course, rows)[0]
                self.assertGreaterEqual(result["passed"], minimum, result)
                # Replay only the actual inputs. A preview cannot grant contact
                # or supply a result for the attempt being evaluated.
                for args, row in zip(cases, rows):
                    if not measures(skill, course, [row])[0]["passed"]:
                        continue
                    commands = iter(row["actions"])
                    with patch("academy_entry.approach", side_effect=AssertionError("Used instructor")):
                        replay = episode(*args, lambda x: next(commands)[None])
                    self.assertTrue(replay["success"])
                    self.assertAlmostEqual(replay["error"], row["error"])
                    np.testing.assert_array_equal(replay["actions"], row["actions"])
                    break
