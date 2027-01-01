"""Mixed-team outcomes use each driver's actions and the original play."""
from unittest import TestCase

from league_rewards import KEYS
from tests.league.neural_league_rotation_test import Play
from tests.league.neural_league_team_metrics_test import Scene


class TeamRotation(TestCase):
    def test_clearance_beyond_interception_needs_real_counter_cover_in_live_play(self):
        for mode in (2, 3):
            for case in ("cover", "wide", "running", "no_touch", "turnover", "reversed", "old"):
                with self.subTest(mode=mode, case=case):
                    p = Play(mode)
                    if mode == 3:
                        p.car(2, 2500., -1600., 2, eta=3.)
                    p.car(1, 0., 1280., eta=.4, vy=720.)
                    if case == "old":
                        p.ball(1700., 1200.)
                        p.run(1)
                    p.car(0, 920., 2150., 1, eta=3., vy=-930.)
                    p.ball(1700., 1200.)
                    p.run(*(() if case in ("no_touch", "old") else (1,)))
                    earned = 0.
                    for k in range(1, 22):
                        p.ball(1700.+80.*k, -140. if case == "reversed" and k == 5 else 1200.)
                        running = k < 12 or case == "running"
                        p.car(0, 1300. if case == "wide" else 920., 2150.-min(k,12)*65.,
                              1, eta=3., vy=-975. if running else -220.)
                        hits = (mode,) if case == "turnover" and k == 5 else ()
                        earned += float(p.run(*hits)[1, 0])
                    self.assertAlmostEqual(earned, .035 if case == "cover" else 0.)

    def test_team_check_accepts_only_settled_cover_on_the_same_clearance(self):
        scene = Scene(2, (0, 3, 1, 2), ticks=32)
        for tick in range(scene.ticks+1):
            scene.drive(scene.actor, 490.-min(tick,12)*65., -975. if tick < 12 else -220.,
                        3., lateral=920., when=tick)
            scene.drive(scene.partner, -420.+50.*min(tick, 6), 750., .4, lead=True, when=tick)
            scene.x[tick, ..., 16] += 80.*max(0, tick-4)/10400.
        scene.touches[4, scene.roster, scene.partner] = True
        scene.x[5:, ..., 19] = 1200./6000.
        scene.x[9, 1, :, 19] = -140./6000.
        scene.x[:, 2, 1, 4] = -975./2300.
        scene.touches[10, 3, 1] = True
        counts, _ = scene.score(static=True)
        self.assertEqual(counts["rotation"], (1, 4))

    def test_braking_out_of_the_approach_can_end_at_a_stop(self):
        for mode in (2, 3):
            scene = Scene(mode, (0, mode, 1), ticks=20)
            scene.a[..., 0] = -1.
            y = -1580.
            for tick in range(scene.ticks+1):
                speed = max(0., 930.-210.*tick)
                scene.drive(scene.actor, y, speed, 1.1, when=tick)
                scene.drive(scene.partner, -450.+50.*min(6, tick), 750., .45, lead=True, when=tick)
                y += speed/15.
            scene.credits[2, 1, mode, KEYS.index("rotation")] = -.024
            scene.a[:, 2*2*mode+1] = 0.
            counts, bonus = scene.score(static=True)
            self.assertEqual(counts["discipline"], (1, 3))
            self.assertTrue(bonus[:, 0].any())
            self.assertFalse(bonus[:, 1:].any())

    def test_partner_knocking_ball_sideways_is_not_a_decision_to_yield(self):
        scene = Scene(2, (0, 3), ticks=20)
        for tick in range(scene.ticks+1):
            scene.drive(scene.actor, -1710.+45.*tick, 675., 1.15, when=tick)
            scene.drive(scene.partner, -425.+50.*min(tick, 6), 750., .4, lead=True, when=tick)
            scene.x[tick, ..., 15] = max(0, tick-6)*300./8200.
        scene.touches[5, scene.roster, scene.partner] = True
        counts, bonus = scene.score(static=True)
        self.assertEqual(counts["discipline"], (0, 2))
        self.assertFalse(bonus.any())

    def test_a_supported_return_can_take_longer_than_the_one_second_contact_memory(self):
        for mode in (2, 3):
            scene = Scene(mode, (0, mode+1, 1, mode), ticks=32)
            for tick in range(scene.ticks+1):
                elapsed = max(0, tick-4)
                vy = max(-900., 300.-150.*max(0, tick-4))
                if tick == 0:
                    y = 600.
                scene.drive(scene.actor, y, vy, 1.95, lateral=975., when=tick)
                scene.drive(scene.partner, -400.+65.*min(4, tick)-16.*elapsed,
                            975. if tick <= 4 else -240., .4, lead=True, when=tick)
                scene.x[tick, ..., 16] += 40.*elapsed/10400.
                y += vy/15.
            scene.touches[4, scene.roster, scene.partner] = True
            scene.x[5:, ..., 19] = 600./6000.
            scene.touches[13, 1, 0] = True  # Rival turnover.
            scene.x[15:, 2, :, 27] = 1.    # Emergency.
            scene.x[21:, 3, :, 19] = -500./6000.  # Ball came back.
            counts, bonus = scene.score(static=True)
            self.assertEqual(counts["rotation"], (1, 4))
            self.assertTrue(bonus[:, 0].any())
            self.assertFalse(bonus[:, 1:].any())

    def test_leading_briefly_in_the_central_lane_is_not_a_beaten_challenge(self):
        scene = Scene(2, (0, 3), ticks=32)
        for tick in range(scene.ticks+1):
            scene.drive(scene.actor, -850.-50.*tick, -750., 1.6, lead=tick == 0, when=tick)
            scene.drive(scene.partner, -400., 750., .35, lead=tick > 0, when=tick)
        scene.touches[0, scene.roster, scene.actor] = True
        counts, _ = scene.score(static=True)
        self.assertEqual(counts["rotation"], (0, 0))
