"""The competitive judge requires attributable outcomes on the same physical play."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from arena import Car, Controls, Frame
from contested_play import AREAS, Trial, play
from match_priorities import Verified
from match_retention import Retention
from tests.match.neural_match_moves_ppo_test import driver
from tests.match.neural_match_retention_test import example


def frames(y=0., speed=600., touch=False, *, z=93., rival=False, distant=False,
           scores=(0, 0), jumping=False, boost=5., pressing=True):
    ball, vel = (0., y, z), (0., speed, 0.)
    blue = Car(0, 0, (0., y-(600 if distant else 150), z-70 if jumping else 17.),
               (0., 600., 0.), 1.57, boost, not jumping)
    orange = Car(1, 1, (0., y+(520. if pressing else 2150.), 17.), (0., -600., 0.), -1.57, 20.)
    return (Frame(0., blue, (orange,), ball, vel, scores, touch),
            Frame(0., orange, (blue,), ball, vel, scores, rival))


def result(trial, *, opening=None, train=False):
    scores = trial.last[0].scores
    game = dict(counts=Counter(goalsFor=scores[0], goalsAgainst=scores[1]), kickoffs=opening or {},
                training=train, paths=[[(None, 0., False)]*90] if train else [])
    trial.grade(game)
    return game


class Consequences(TestCase):
    def test_first_touch_alone_and_early_advantage_before_a_concession_do_not_pass(self):
        trial = Trial("kickoff", 0, 7, 1)
        trial.last = frames()
        opening = dict(games=1, first=1, neutral=1)
        self.assertFalse(result(trial, opening=opening)["passed"])
        opening = dict(games=1, first=1, wins=1)
        self.assertTrue(result(trial, opening=opening)["passed"])
        trial.last = frames(scores=(0, 1))
        self.assertFalse(result(trial, opening=opening)["passed"])

    def test_passive_starts_even_with_an_opponent_own_goal_never_pass(self):
        for area in AREAS:
            trial = Trial(area, 0, 7, 5)
            trial.observe(0, frames(), frames(scores=(1, 0)), Verified(), 0, Controls())
            self.assertFalse(result(trial)["passed"], area)

    def test_goal_requires_an_uninterrupted_confirmed_shot(self):
        for blocked in (False, True):
            trial = Trial("shooting", 0, 7, 5)
            trial.observe(0, frames(), frames(speed=2000, touch=True), Verified(), 0, Controls())
            trial.observe(1, frames(), frames(rival=blocked), Verified(shot=(0, 0)), 0, Controls())
            self.assertFalse(result(trial)["passed"])
            trial.observe(2, frames(), frames(scores=(1, 0)), Verified(), 0, Controls())
            game = result(trial, train=True)
            self.assertEqual(game["passed"], not blocked)
            self.assertEqual(game["paths"][0][0][1], 0. if blocked else .4)
            self.assertFalse(any(row[1] for row in game["paths"][0][1:]))

    def test_pass_requires_receiver_and_a_favorable_exit(self):
        trial = Trial("passing", 0, 7, 1)
        trial.observe(0, frames(), frames(touch=True), Verified(), 0, Controls())
        trial.observe(7, frames(), frames(distant=True), Verified(passed=(0, 0, 0)), 0, Controls())
        self.assertFalse(result(trial)["passed"])
        trial.observe(9, frames(), frames(), Verified(passed=(0, 0, 1)), 0, Controls())
        self.assertTrue(result(trial)["passed"])
        trial.last = frames(scores=(0, 1))
        self.assertFalse(result(trial)["passed"])

    def test_boost_requires_a_play_by_the_collector_after_the_pad(self):
        trial = Trial("boost", 0, 7, 1)
        trial.observe(0, frames(), frames(boost=17), Verified(), 1, Controls())
        for tick, event in enumerate(((0, 0), (1, 1), (0, 2)), 1):
            trial.observe(tick, frames(), frames(), Verified(control=event), 0, Controls())
            self.assertEqual(result(trial)["passed"], tick == 3)

    def test_save_requires_actual_threat_and_confirmation_by_the_keeper(self):
        trial = Trial("defense", 0, 7, 1)
        trial.observe(0, frames(y=-3300, speed=-2100), frames(touch=True), Verified(), 0, Controls())
        self.assertTrue(trial.threat)
        for tick, event in enumerate(((1, 0), (0, 5), (0, 0)), 5):
            trial.observe(tick, frames(), frames(), Verified(save=event), 0, Controls())
            self.assertEqual(result(trial)["passed"], tick == 7)

    def test_challenge_requires_a_live_rival_and_an_immediate_conversion(self):
        for pressure, event, passed in ((False, 0, False), (True, 16, False), (True, 0, True)):
            trial = Trial("challenge", 0, 7, 1)
            trial.observe(0, frames(), frames(touch=True, pressing=pressure), Verified(), 0, Controls())
            trial.observe(21, frames(), frames(), Verified(control=(0, event)), 0, Controls())
            self.assertEqual(result(trial)["passed"], passed)

    def test_carry_requires_continuous_control_and_pressure(self):
        for pressing, loose, passed in ((True, False, True), (False, False, False), (True, True, False)):
            trial = Trial("dribble", 0, 7, 1)
            for tick in range(13):
                trial.observe(tick, frames(), frames(y=50*tick, touch=tick == 0,
                              distant=loose and tick == 7, pressing=pressing), Verified(), 0, Controls())
            self.assertEqual(result(trial)["passed"], passed)

    def test_aerial_requires_takeoff_first_hit_and_a_result_linked_to_that_hit(self):
        for jump, rival, anchor, passed in ((False, False, 3, False), (True, True, 3, False),
                                             (True, False, 4, False), (True, False, 3, True)):
            trial = Trial("aerial", 0, 7, 1)
            trial.observe(0, frames(), frames(rival=rival), Verified(), 0, Controls(jump=jump))
            trial.observe(3, frames(z=420, jumping=True), frames(z=410, jumping=True,
                          touch=True, speed=1800), Verified(), 0, Controls())
            trial.observe(8, frames(), frames(), Verified(shot=(0, anchor)), 0, Controls())
            self.assertEqual(result(trial)["passed"], passed)


class Isolation(TestCase):
    def test_retention_allows_only_verified_training_successes(self):
        game = example(source="contested")
        bank = Retention()
        for training, passed in ((False, False), (False, True), (True, False)):
            self.assertEqual(bank.collect([dict(game, training=training, passed=passed)], direct=True), 0)
        good = dict(game, training=True, passed=True)
        self.assertEqual(bank.collect([dict(good, counts=dict(giveaways=1))], direct=True), 0)
        self.assertEqual(bank.collect([good], direct=True), 1)

    def test_invalid_rosters_and_delayed_exams_cannot_start(self):
        args = (Path(), (), driver().export())
        for area, size, tier in (("passing", 1, 7), ("kickoff", 3, 1), ("defense", 1, 8)):
            with self.assertRaises(ValueError):
                play(*args, area, size, 0, tier, 1, False)
        with self.assertRaises(ValueError):
            play(*args, "defense", 1, 0, 1, 1, True, placement=True)

    def test_real_rocket_sim_trajectory_and_evaluation_isolation(self):
        learner = driver()
        actor = learner.export()
        seat = SimpleNamespace(motor=SimpleNamespace(sequence=None, leap=None, previous=None),
                               key="driving", drive=lambda *_: Controls(throttle=1.))
        opponent = lambda frames, fresh: [Controls(throttle=1.) for _ in frames]
        with patch("match_rollout.Seat", return_value=seat), patch(
                "match_opponents.opponent", return_value=opponent) as factory:
            args = (Path(), (), actor, "kickoff", 1, 1)
            training = play(*args, 1, 411, True)
            self.assertEqual(factory.call_args.args[0], "Nexto delay 6")
            self.assertTrue(training["paths"][0][-1][-1])
            self.assertEqual(len(training["paths"][0]), len(training["commands"][0]))
            self.assertEqual(training["counts"]["decisions"], learner.update(training["paths"])["decisions"])
            for tier, placement in ((3, True), (7, False)):
                probe = play(*args, tier, 411, False, placement=placement)
                self.assertEqual(factory.call_args.args[0], "Nexto delay 4" if placement else "Nexto")
                self.assertFalse(probe["commands"] or probe["paths"] or probe["events"])
                self.assertIs(probe["passed"], all(probe["checks"].values()))
