"""Actual ball outcomes gate practice, examples, replays and graduation together."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from academy_ball import (ADVANCE, COVERAGE, DIRECT_LIVE, FINISHES, LIVE_GOALS, SHOOTING,
                          SHOT_SKILLS, Outcome, travel)
from academy_decisions import Decisions
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import _upgrade
from academy_replay import Recording
from academy_suite import COURSES, ORDER, curriculum
from tests.academy.neural_academy_approach_test import FINAL, untrained
from tests.neural.neural_ground_flight_test import shot


class BallTests(TestCase):
    def test_every_lesson_declares_exactly_one_outcome_policy(self):
        self.assertEqual(set().union(*COVERAGE), set(ORDER))
        self.assertEqual(sum(map(len, COVERAGE)), len(ORDER))
        self.assertEqual(SHOOTING, set(COURSES["Shooting"]))

    def test_even_a_goal_needs_a_moving_driver_and_a_real_horizontal_strike(self):
        for key in SHOT_SKILLS:
            for team in (0, 1):
                hit = shot(team, x=-700., y=3000., vx=900., vy=1550.) if key == "direction" else shot(team)
                aim = SimpleNamespace(open_side=1)
                start = replace(hit, touched=False, velocity=(0., 0., 0.))
                finish = replace(hit, ball=(0., hit.me.direction*5250., 94.), touched=False, scores=(1-team, team))

                def grade(before, contact=hit, other=False):
                    check = Outcome(key)
                    if key in LIVE_GOALS:
                        check.observe(before, contact, 2, False, None, aim)
                        return check.observe(contact, finish, 2, True, None, aim, other_touch=other)
                    return check.observe(before, contact, 2, True, None, aim, other_touch=other)

                with self.subTest(lesson=key, team=team):
                    self.assertFalse(grade(start))
                    self.assertIn("contact", grade(start, replace(hit, touched=False)))
                    self.assertIn("Another car", grade(start, other=True))
                    self.assertIn("car was moving", grade(replace(start, me=replace(start.me, vel=(0.,)*3))))
                    self.assertIn("original driver", grade(replace(start, me=replace(start.me, id=999))))
                    # A floor bounce can change vertical speed while a
                    # glancing contact contributes virtually nothing.
                    self.assertIn("horizontal", grade(replace(start, velocity=(*hit.velocity[:2], -850.))))

    def test_scoreboard_cannot_rescue_a_post_deflection_or_an_extra_hit(self):
        for key in DIRECT_LIVE:
            for team in (0, 1):
                with self.subTest(lesson=key, team=team):
                    hit = shot(team, x=810., y=4900., vy=2500.)
                    before = replace(hit, touched=False, velocity=(0.,)*3)
                    goal = replace(hit, scores=(1-team, team), touched=False)
                    check = Outcome(key)
                    check.observe(before, hit, 1, False, None, None)
                    self.assertIn("post", check.observe(hit, goal, 1, True, None, None))
                    check = Outcome(key)
                    check.observe(before, hit, 1, False, None, None)
                    self.assertIn("extra touch", check.observe(hit, replace(goal, touched=True), 1, True, None, None))

    def test_perfect_lane_angle_without_an_open_side_goal_is_a_miss(self):
        for team in (0, 1):
            for x in (0., -1450.):
                with self.subTest(team=team, x=x):
                    end = shot(team, x=x, y=3000., vx=900., vy=1550.)
                    trial = Outcome("direction")
                    aim = SimpleNamespace(open_side=1)
                    self.assertTrue(trial.observe(replace(end, touched=False, velocity=(0.,)*3),
                                                  end, 1, True, None, aim))
                    self.assertTrue(trial.lane.direct)
                    self.assertLess(aim.value, 2.)
                    self.assertEqual(trial.flight.scored, x < 0.)

    def test_shots_cannot_finish_on_a_projection_or_someone_elses_goal(self):
        for team in (0, 1):
            after = shot(team, vx=490.)
            start = replace(after, touched=False, velocity=(0., 0., 0.))
            for key in FINISHES:
                with self.subTest(key=key, team=team):
                    check = Outcome(key, record=True)
                    self.assertTrue(check.observe(start, after, 1, True, None, None))
                    self.assertFalse(check.flight.scored)
                    self.assertGreater(len(check.flight.path), 2)
            for key in LIVE_GOALS:
                self.assertTrue(Outcome(key).observe(start, after, 1, True, None, None))
                scores = (1-team, team)
                hit = shot(team)
                finish = replace(hit, ball=(0., hit.me.direction*5250., 94.), touched=False, scores=scores)
                self.assertTrue(Outcome(key).observe(start, finish, 1, True, None, None))
                check = Outcome(key)
                self.assertFalse(check.observe(start, hit, 1, False, None, None))
                self.assertFalse(check.observe(hit, finish, 1, True, None, None))
                self.assertTrue(Outcome(key).observe(finish, finish, 1, True, None, None))

    def test_lanes_require_distance_over_time_in_the_correct_direction(self):
        for key in ADVANCE:
            with self.subTest(key=key):
                self.assertFalse(travel(shot(0, vy=50.), key).direct)
        for team in (0, 1):
            end = shot(team, x=-700., y=3000., vx=900., vy=1550.)
            for side in (-1, 1):
                trial = Outcome("direction", record=True)
                aim = SimpleNamespace(open_side=side)
                reason = trial.observe(replace(end, touched=False, velocity=(0., 0., 0.)), end, 2, True, None, aim)
                self.assertEqual(not reason, side == 1)
                self.assertEqual(trial.lane.direct, side == 1)
                self.assertAlmostEqual(trial.lane.crossing[1]*end.me.direction, 4200.)
                self.assertTrue(trial.flight.scored)
                self.assertGreater(len(trial.flight.path), 8)
                self.assertLess(abs(aim.value), 2 if side == 1 else 90)
            # Initial velocity alone is identical. In the corner the wall
            # intercepts the intended lane before the target plane.
            carom = replace(end, ball=(3800., 0., 100.))
            self.assertFalse(travel(carom, "direction", 1).direct)

    def test_a_released_ball_must_remain_reachable_after_an_air_carry(self):
        end = shot(0, z=550., vy=1250.)
        end = replace(end, me=replace(end.me, pos=(0., -120., 470.)))
        for key in ("air_dribble", "ground_air", "flip_reset", "chain_reset"):
            self.assertTrue(travel(end, key).direct)
            self.assertFalse(travel(replace(end, velocity=(3500., 1250., 500.)), key).direct)

    def test_failed_ball_flight_vetoes_the_demo_and_reward(self):
        def reject(frame, key, side, record):
            result = travel(frame, key, side, record=record)
            return replace(result, direct=False, reason="The ball left the open lane")
        with patch("academy_ball.travel", side_effect=reject):
            row = episode("direction", 1, 103, .5)
        self.assertFalse(row["success"])
        self.assertEqual(row["progress"], 0)
        report, reward = measures(curriculum("direction"), FINAL, [row])
        self.assertEqual(report["passed"], 0)
        self.assertFalse(any(values.any() for values in reward.components.values()))

    def test_calibration_is_separate_and_generalizes_to_unseen_lanes_and_marks(self):
        p = untrained()
        legacy = {k:v for k,v in p.state_dict().items() if not k.startswith(("direction_aim.", "placement_aim."))}
        p.load_state_dict(_upgrade(legacy))
        for key in ("direction", "placement"):
            self.assertEqual(int(getattr(p, key+"_aim").examples), 0)
            rows = [episode(key, 1+i%3, 700+i, (i%4)/3) for i in range(32)]
            getattr(p, key+"_aim").fit(rows, curriculum(key), FINAL)
            self.assertEqual(int(p.shooting.examples), 0)
            args = [(key, 1+i%3, 1220+i, (i%5)/4) for i in range(8)]
            clip = Recording(1)
            with patch("academy_episode._Proposal", side_effect=AssertionError("Exam called instructor")):
                results = episodes_batch(args, Decisions(p, args), recordings={0: clip}, diagnose=True)
            report = measures(curriculum(key), FINAL, results)[0]
            self.assertEqual(report["passed"], len(args), report)
            if key == "placement":
                self.assertIsNone(clip.shot)
                self.assertGreater(clip.finished()[-1, 1], 5120.)
            else:
                self.assertEqual(clip.shot["kind"], "goal")
                self.assertTrue(clip.shot["met"])
                self.assertTrue(clip.shot["scored"])
                self.assertGreater(clip.shot["points"][-1][1], 5120.)
                self.assertGreaterEqual(clip.shot["points"][-1][1]-clip.finished()[-1, 1], 1199.9)
