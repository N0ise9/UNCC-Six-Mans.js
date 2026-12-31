"""Training retries, retention and adaptive sampling stay outside qualification."""
from collections import Counter
from dataclasses import replace
from random import Random
from unittest import TestCase
from unittest.mock import patch

import neural_curriculum as curriculum
import neural_drills as drills
import neural_league as league
from arena import Car, Controls, Frame
from neural_examples import Examples
from neural_play import Arena, ScriptedTeam
from neural_trials import SKILLS


TEACHER = dict(live={}, prior={}, timing={}, replays={})


def levels(counts):
    return dict(dict.fromkeys(SKILLS, .55), curriculum=curriculum.plan(counts))


def learn(counts, stats):
    curriculum.adapt(counts, stats)
    counts.update(stats)
    counts["generation"] += 1


class CurriculumTests(TestCase):
    def test_fresh_core_drills_cannot_be_starved_by_priority(self):
        for lane, names in curriculum.CORE.items():
            cycle = curriculum.Cycle()
            weights = dict.fromkeys(names, 1.)
            weights[names[0]] = 1e20
            rng = Random(45)
            draws = Counter(cycle._core(lane, rng, weights, levels(Counter())) for _ in range(4 * len(names)))
            self.assertEqual(set(draws), set(names))
            self.assertGreater(draws[names[0]], len(names))

    def test_defense_and_kickoff_rehearse_verified_paths_by_mode_within_budget(self):
        examples = Examples(42)
        with patch("neural_trials.skill_success", return_value=False):
            for _ in range(20):
                examples.attempt(TEACHER)
        self.assertFalse(examples.protected)
        for _ in range(320):
            examples.attempt(TEACHER)
        self.assertEqual(len(examples.protected), 6)
        self.assertTrue(all(2 <= len(paths) <= 3 for paths in examples.protected.values()))
        self.assertFalse(examples.dirty)
        counts = Counter(practice_3_kickoff=50, practice_3_kickoff_recent=4800,
                         practice_1_defense=50, practice_1_defense_recent=8500,
                         practice_1_defense_review=4, practice_1_defense_kept=4000,
                         practice_2_defense=19, practice_2_defense_recent=0)
        examples.set_form(counts)
        self.assertEqual(examples.form["defense", 2], 1.)
        self.assertEqual(examples.form["kickoff", 3], 3.)
        examples.y.fill(-1)  # Original rows evicted from the general ring.
        examples.rng.seed(32)
        x, y = examples.sample(22 * 500)
        self.assertEqual((y[:, 0] >= 0).sum(), 1000)
        for offset, mode in ((4, 0.), (15, 1.)):
            self.assertTrue((y[offset::22] >= 0).all())
            sizes = Counter(x[offset::22, 4])
            self.assertEqual(set(sizes), {0., .5, 1.})
            self.assertGreater(sizes[mode], 225)
        counts.update(practice_3_kickoff_recent=4000, practice_1_defense_kept=4500)
        examples.set_form(counts)
        self.assertEqual(set(examples.form.values()), {1.})

    def test_recent_decline_prioritizes_only_the_affected_mode(self):
        counts = Counter()
        for _ in range(90):
            learn(counts, Counter(practice_2_ground=1, practice_2_ground_won=1,
                                  practice_3_ground=1, practice_3_ground_won=1, practice_1_shuffle=1))
        for _ in range(20):
            learn(counts, Counter(practice_2_ground=1))
        plan = curriculum.plan(counts)
        self.assertGreater(plan[2][0]["ground"], 3 * plan[3][0]["ground"])
        self.assertLess(plan[2][1]["ground"], plan[3][1]["ground"])
        rows = curriculum.report(counts)
        self.assertEqual(rows[1]["focus"][0]["reason"], "review")
        self.assertFalse(rows[0]["focus"])  # 110 missed starts aren't a decline.
        self.assertEqual(plan, curriculum.plan(Counter(dict(counts))))
        for _ in range(80):
            learn(counts, Counter(practice_2_ground=1, practice_2_ground_won=1))
        self.assertFalse(curriculum.report(counts)[1]["focus"])

    def test_targeted_specialists_still_visit_every_exercise(self):
        for lane in ("mechanics", "fundamentals"):
            names = drills.LANES[lane]
            rng = Random(432)
            schedule = drills.Schedule()
            priorities = {key: float(key == names[0]) for key in names}
            attempts = Counter(schedule.next(lane, rng, priorities) for _ in range(len(names) * 6))
            self.assertEqual(set(attempts), {None, *names})
            self.assertEqual(attempts[None], 3 * len(names))
            self.assertGreaterEqual(attempts[names[0]], len(names))

    def test_all_starts_reproducible_with_same_reactive_policies(self):
        # Each field has its own copy of the learner's RNG. Restore both
        # RocketSim kickoff assignment and the random drill parameters.
        for size in (1, 2, 3):
            field = Arena(size, Random(451 + size))
            for name in curriculum.NAMES:
                with self.subTest(name=name, size=size):
                    config = levels(Counter())
                    field.lane = next(k for k in ("fundamentals", "mechanics")
                                      if name in curriculum.CORE[k] or name in drills.LANES[k])
                    field.cycle.fresh = 1
                    field.schedule = drills.Schedule()
                    field.schedule.basic = name not in SKILLS
                    field.schedule.pending = [name]
                    priorities = config["curriculum"][size][0]
                    priorities.update({k: float(k == name) for k in priorities})
                    field.reset(TEACHER, [], [], config)
                    self.assertEqual(name, field.cycle.name)
                    initial, opponent = field.frame, field.rivals
                    field.cycle.action(0, Controls())
                    field.cycle.finish(field)
                    field.reset(TEACHER, [], [], config)
                    self.assertTrue(field.cycle.retry)
                    self.assertIs(field.rivals, opponent)
                    self.assertNotEqual(initial.me.id, field.frame.me.id)
                    self.assertEqual(curriculum.physical_start(initial), curriculum.physical_start(field.frame))
                    field.cycle.action(0, Controls(throttle=1.))
                    field.cycle.finish(field)
                    self.assertIsNone(field.cycle.pending)

    def test_one_retry_earns_no_free_success_and_does_not_inflate_fresh_totals(self):
        field = Arena(1, Random(21), "fundamentals")
        config = levels(Counter())
        field.cycle.fresh = 1
        field.reset(TEACHER, [], [], config)
        name = field.skill
        for _ in range(2):
            field.length = 1
            _, terminal, _ = field.act(Controls())
            self.assertTrue(terminal)
            field.reset(TEACHER, [], [], config)
        self.assertEqual((field.stats[name], field.stats["cycle_1_retries"]), (1, 1))
        self.assertEqual((field.stats["cycle_1_changed"], field.stats["cycle_1_resolved"]), (0, 0))
        self.assertFalse(field.cycle.retry)

    def test_solved_start_returns_after_delay_not_as_a_fresh_score(self):
        counts = Counter()
        field = Arena(2, Random(14), "mechanics")
        field.reset(TEACHER, [], [], levels(counts))
        initial = field.frame
        field.succeeded = True
        field.cycle.finish(field)
        learn(counts, field.stats)
        self.assertFalse(curriculum.plan(counts)[2][2])
        counts["generation"] += 50
        field = Arena(2, Random(951), "mechanics")
        field.cycle.fresh = 7
        field.reset(TEACHER, [], [], levels(Counter(dict(counts))))
        self.assertTrue(field.cycle.review)
        self.assertEqual(initial, field.frame)
        field.succeeded = True
        field.scores = (1, 1)  # A later concession invalidates retention.
        field.cycle.finish(field)
        self.assertEqual(field.stats["cycle_2_reviews"], 1)
        self.assertEqual(field.stats["cycle_2_retained"], 0)
        self.assertEqual(field.stats[field.cycle.key], 0)

    def test_mixed_teams_pressure_and_disruption_require_an_off_ball_lane(self):
        v = (0., 0., 0.)
        me = Car(0, 0, (0, 0, 17), v, 0., 30)
        mate = replace(me, id=2, pos=(1600, 30, 17))
        rival = replace(me, team=1, id=1, pos=(850, 0, 17))
        frame = Frame(1., me, (mate, rival), (1800, 50, 93), v)
        self.assertTrue(league.disrupt(frame).boost)
        self.assertIsNone(league.disrupt(replace(frame, kickoff=True)))
        self.assertIsNone(league.disrupt(replace(frame, others=(rival,))))
        self.assertIsNone(league.disrupt(replace(frame, ball=(0, -1800, 93))))
        pad = replace(frame, others=(mate,), pads=((1100, 100, True, 0.),))
        self.assertTrue(league.disrupt(pad).boost)
        self.assertIsNone(league.disrupt(replace(pad, pads=((1100, 100, True, 5.),))))
        rng = Random(543)
        policies = league.MixedTeam(rng, 2, ScriptedTeam, [])
        teammate = replace(frame, me=mate, others=(me, rival))
        self.assertEqual(len(policies([frame, teammate], True)), 2)
        for size in (1, 3):
            selected = Counter(league.select(rng, size, ["recent"], {})[0] for _ in range(4000))
            self.assertEqual("mixed" in selected, size > 1)
            self.assertGreater(selected["aggressive"], selected["defensive"])
            self.assertIn("recent", selected)
