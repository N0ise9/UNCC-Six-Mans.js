"""The mixed-team judge must follow the same release as the pass ledger."""
from unittest import TestCase

from league_passing import DELIVERY, RECEPTION, Passing
from league_rewards import KEYS
from tests.league.neural_league_team_metrics_test import Scene


class TeamDelivery(TestCase):
    @staticmethod
    def play(metric, ticks=63):
        scene = Scene(3, (2, 3, 0, 5), ticks=ticks)
        sender, receiver = scene.actor, scene.partner
        if metric == "receiving":
            sender, receiver = receiver, sender
        scene.feed(sender, receiver)
        return scene, sender, receiver

    def test_last_tap_is_release_unless_another_car_intervenes(self):
        for metric in ("passing", "receiving"):
            with self.subTest(metric=metric):
                scene, sender, _ = self.play(metric)
                scene.touches[5, scene.roster, sender] = True
                scene.x[6:8, :, :, 19] = 1050./6000.
                scene.touches[6, 0, sender[0]] = True
                scene.touches[6, 2, 3] = True  # An opponent got there first.
                scene.touches[6, 3, 0] = True
                scene.touches[6, 3, sender[3]] = True  # Contested tap.
                counts, bonus = scene.score()
                self.assertEqual(counts[metric], (2, 4))
                self.assertTrue(bonus[:, :2].any(0).all())
                # The later reception is teachable. The later launch has
                # no independent approach after the preceding interruption.
                self.assertEqual(bonus[:, 2:].any().item(), metric == "receiving")

    def test_flight_includes_final_decision_but_never_renews_on_arrival(self):
        for metric in ("passing", "receiving"):
            with self.subTest(metric=metric):
                end = 7+Passing.WINDOW
                scene, sender, receiver = self.play(metric, ticks=end+2)
                scene.touches[19] = False
                scene.credits.zero_()
                scene.touches[end, scene.roster, receiver] = True
                scene.credits[end, 0, sender[0], KEYS.index("pass")] = DELIVERY
                scene.credits[end, 0, receiver[0], KEYS.index("pass")] = RECEPTION
                scene.credits[end, 1, sender[1], KEYS.index("assist")] = .40
                scene.scores[end, 1] = -1  # Orange scores on the receiving touch.
                scene.done[end, 6:12] = True
                scene.credits[end+1, 2, sender[2], KEYS.index("pass")] = DELIVERY
                scene.credits[end, 3, sender[3], KEYS.index("pass")] = DELIVERY/2
                counts, bonus = scene.score()
                self.assertEqual(counts[metric], (2, 4))
                self.assertFalse(bonus[:, 2:].any())

    def test_angled_contact_can_launch_but_passive_sender_cannot(self):
        for metric in ("passing", "receiving"):
            with self.subTest(metric=metric):
                scene, sender, _ = self.play(metric)
                scene.x[7, scene.roster, sender, 3] = 1100./2300.
                scene.x[7, scene.roster, sender, 4] = 350./2300.
                scene.x[7, 2, sender[2], 4] = 0.
                scene.x[7, 3, sender[3], 4] = -900./2300.
                scene.credits[21, 1] = 0.
                counts, bonus = scene.score()
                self.assertEqual(counts[metric], (1, 2))
                self.assertFalse(bonus[:, 1:].any())

    def test_moving_deflection_does_not_count_as_active_reception(self):
        scene, sender, receiver = self.play("receiving")
        scene.credits[21, scene.roster[1:], receiver[1:], KEYS.index("pass")] = 0.
        # A teammate's reception or later assist is not this car's event.
        scene.credits[21, 2, 2, KEYS.index("pass")] = RECEPTION
        scene.credits[21, 3, sender[3], KEYS.index("assist")] = .40
        scene.scores[21, 3] = -1
        counts, bonus = scene.score()
        # A goal before the end of a still-unconfirmed flight truncates it.
        self.assertEqual(counts["receiving"], (1, 3))
        self.assertFalse(bonus[:, 1:].any())

    def test_practice_only_recovers_one_later_confirmed_approach(self):
        for metric in ("passing", "receiving"):
            with self.subTest(metric=metric):
                scene, sender, receiver = self.play(metric)
                scene.touches[2, scene.roster, sender] = True
                scene.x[3, :, :, 19] = 1400./6000.
                scene.touches[3, scene.roster, (sender+3) % 6] = True
                # The second launch can only teach the real pair, and only
                # if that exact reception survives to confirmation.
                scene.touches[20, 1, 0] = True
                scene.credits[21, 2, sender[2], KEYS.index("pass")] = 0.
                scene.credits[21, 2, 2, KEYS.index("pass")] = DELIVERY
                scene.scores[31, 3] = 1  # Orange concedes.
                # Even if a third delivery is paid, retain a single example.
                scene.touches[32, 0, sender[0]] = True
                scene.x[32, 0, :, 19] = 0.
                scene.touches[44, 0, receiver[0]] = True
                scene.credits[46, 0] = scene.credits[21, 0]
                counts, bonus = scene.score()
                self.assertEqual(counts[metric], (0, 4))
                self.assertFalse(bonus[:, 1:].any())
                begin, end = (4, 7) if metric == "passing" else (13, 19)
                self.assertTrue((bonus[begin:end, 0] == .03).all())
                self.assertEqual(bonus[:, 0].count_nonzero().item(), end-begin)

    def test_first_success_prevents_repeat_teaching(self):
        for metric in ("passing", "receiving"):
            with self.subTest(metric=metric):
                scene, sender, receiver = self.play(metric)
                scene.touches[32, scene.roster, sender] = True
                scene.x[32, :, :, 19] = 0.
                scene.touches[44, scene.roster, receiver] = True
                scene.credits[46] = scene.credits[21]
                counts, bonus = scene.score()
                self.assertEqual(counts[metric], (4, 4))
                self.assertFalse(bonus[21:].any())
