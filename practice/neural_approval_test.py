"""Synthetic paired results for the per-mode approval policy. No checkpoints or games."""
from unittest import TestCase

from neural_approval import decide, plan
from neural_trials import SKILLS


TIE = ((0, 0), (0, 0))
WIN = ((-1, -1), (1, 1))
LOSS = WIN[::-1]


def games(wins=16):
    # Both colors of the direct match favor the same policy in each seed group.
    return dict(aggressive=[TIE] * 16, defensive=[TIE] * 16, direct=[WIN] * wins + [LOSS] * (16 - wins))


def trials(misses=0):
    return [(True, False)] * misses + [(True, True)] * (32 - misses)


def extend(first, second):
    return {name: rows + second.get(name, []) for name, rows in first.items()}


class ApprovalTests(TestCase):
    def setUp(self):
        self.skills = {skill: trials() for skill in SKILLS}

    def test_incomplete_or_malformed_initial_results_cannot_be_promoted(self):
        for matches, skills in ((games() | {"direct": [WIN] * 15}, self.skills),
                                (games(), self.skills | {"aerial": trials()[:-1]}),
                                (games(), self.skills | {"ground": [(True, 1)] * 32}),
                                (games() | {"aggressive": [((False, 0), (1, 1))] * 16}, self.skills)):
            with self.assertRaises(ValueError):
                decide(matches, skills)

    def test_modest_slips_do_not_veto_a_clear_match_gain(self):
        matches = games()
        matches["aggressive"][0] = LOSS  # Two fewer points across 32 games.
        self.skills.update(ground=trials(1), recovery=trials(2))
        self.assertEqual(plan(matches, self.skills), (False, []))
        result = decide(matches, self.skills)
        self.assertTrue(result["accepted"], result["reasons"])
        self.assertCountEqual(result["tolerated"], ["ground", "recovery"])
        matches["aggressive"][1] = LOSS
        self.assertIn("Regression against aggressive", decide(matches, self.skills)["reasons"])

    def test_head_to_head_losses_and_major_goal_deficits_survive_a_strong_sign_test(self):
        matches = games(0)
        matches.update(aggressive=[WIN] * 16, defensive=[WIN] * 16)
        self.assertEqual(decide(matches, self.skills)["reasons"], ["Head-to-head loss"])
        matches = games()
        # Win every game against this rival but give up 96 goals of margin.
        matches["defensive"] = [((4, 4), (1, 1))] * 16
        self.assertEqual(decide(matches, self.skills)["reasons"], ["Overall goal difference fell sharply"])

    def test_borderline_batch_needs_exactly_one_complete_confirmation(self):
        self.assertTrue(decide(games(13), self.skills)["accepted"])
        self.assertTrue(plan(games(12), self.skills)[0])
        self.assertFalse(plan(games(10), self.skills)[0])
        self.assertFalse(decide(games(10), self.skills)["accepted"])
        first = games(11)
        self.assertEqual(plan(first, self.skills), (True, []))
        for invalid in (first, extend(first, {"direct": [WIN]}), extend(games(), games())):
            with self.assertRaises(ValueError):
                decide(invalid, self.skills)
        result = decide(extend(first, games(11)), self.skills)
        self.assertEqual((result["better"], result["worse"], result["tied"]), (22, 10, 0))
        self.assertEqual(result["extraMatches"], 160)
        self.assertAlmostEqual(result["p"], .02505123, places=7)
        self.assertTrue(result["accepted"], result["reasons"])
        self.assertFalse(decide(extend(first, games(10)), self.skills)["accepted"])

    def test_more_seeds_won_cannot_hide_negative_points_on_fresh_matches(self):
        # Eleven half-point improvements but five two-point losses. The pooled
        # record still has a direct lead, positive points and 22 favorable seeds.
        second = games(11)
        second["direct"][:11] = [TIE] * 11
        second["aggressive"][:11] = [((0, 0), (1, 0))] * 11
        result = decide(extend(games(11), second), self.skills)
        self.assertEqual(result["reasons"], ["No gain in confirmation"])

    def test_confirms_only_flagged_skills_and_uses_the_combined_deficit(self):
        self.skills.update(kickoff=trials(3), wall=trials(1))
        self.assertEqual(plan(games(), self.skills), (False, ["kickoff"]))
        for extra in ({}, {"kickoff": trials()[:-1]}, {"kickoff": trials(), "wall": trials()}):
            with self.assertRaises(ValueError):
                decide(games(), extend(self.skills, extra))
        for misses, accepted in ((1, True), (2, False)):
            result = decide(games(), extend(self.skills, {"kickoff": trials(misses)}))
            self.assertEqual(result["accepted"], accepted, result["reasons"])
            self.assertEqual(result["retested"], ["kickoff"])
            self.assertEqual(result["skills"]["kickoff"]["trials"], 64)

    def test_many_small_declines_require_retesting_and_cannot_stack_indefinitely(self):
        declines = {name: trials(2) for name in SKILLS[:4]}
        self.skills.update(declines)
        extra, tasks = plan(games(), self.skills)
        self.assertFalse(extra)
        self.assertCountEqual(tasks, declines)
        self.assertEqual(decide(games(), extend(self.skills, declines))["reasons"], ["Multiple skill declines"])
        recovered = {name: trials(1) for name in declines}
        self.assertTrue(decide(games(), extend(self.skills, recovered))["accepted"])
