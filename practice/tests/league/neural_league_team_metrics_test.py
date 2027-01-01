"""Synthetic mixed-team trajectories. Each row is the pre-action observation."""
from unittest import TestCase

import torch

from league_design_sim import Step
from league_passing import RECEPTION
from league_rewards import KEYS
from league_team_metrics import measure


class Scene:
    def __init__(self, mode=2, actors=(0,), ticks=63):
        self.mode, self.actors = mode, actors
        self.n, self.ticks = len(actors), ticks
        self.roster = torch.arange(self.n)
        self.actor = torch.tensor(actors)
        self.partner = self.actor//mode*mode+(self.actor+1) % mode
        count = self.n*2*mode
        self.x = torch.zeros(ticks+1, self.n, 2*mode, 28)
        self.x[..., 0] = 3000./4100.
        self.x[..., 21] = .90
        self.x[..., 26] = .5
        self.touches = torch.zeros(ticks, self.n, 2*mode, dtype=torch.bool)
        self.credits = torch.zeros(ticks, self.n, 2*mode, len(KEYS))
        self.scores = torch.zeros(ticks, self.n)
        self.active = torch.ones(ticks, count, dtype=torch.bool)
        self.done = torch.zeros_like(self.active)
        self.a = torch.zeros(ticks, count, 8)
        self.a[..., 0] = .8

    def drive(self, seat, y, vy, eta, *, lateral=0., lead=False, when=slice(None)):
        key = (when, self.roster, seat)
        self.x[(*key, 0)] = lateral/4100.
        self.x[(*key, 1)] = y/5200.
        self.x[(*key, 4)] = vy/2300.
        self.x[(*key, 15)] = -lateral/8200.
        self.x[(*key, 16)] = -y/10400.
        self.x[(*key, 21)] = eta/3.
        self.x[(*key, 26)] = 0. if lead else .5

    def support(self):
        self.drive(self.partner, -400., 800., .35, lead=True)
        self.drive(self.actor, -1700., 700., 1.1)

    def feed(self, sender, receiver):
        self.drive(sender, -180., 1100., .2, lead=True)
        self.drive(receiver, 1100., 300., 1.)
        self.touches[7, self.roster, sender] = True
        self.x[8:, :, :, 19] = 1400./6000.
        self.touches[19, self.roster, receiver] = True
        self.credits[21, self.roster, sender, KEYS.index("pass")] = .08
        self.credits[21, self.roster, receiver, KEYS.index("pass")] = RECEPTION

    def score(self, *, static=False):
        x = self.x.flatten(1, 2).clone()
        if not static:
            # Keep the synthetic lane geometry and move the play together.
            x[..., 1] += (14./5200.)*torch.arange(len(x))[:, None]
        z = torch.zeros(x.shape[1])
        rows = [Step(x[t], x[t], z, self.a[t], self.a[t], z, z, z, self.active[t],
                     self.active[t], self.done[t]) for t in range(self.ticks)]
        return measure(self.mode, self.actors, rows, list(self.scores), list(self.credits),
                       dict(touches=self.touches, end=x[-1]))


class TeamMetrics(TestCase):
    def test_idle_goal_and_no_opportunities_are_unscored(self):
        scene = Scene()
        scene.scores[30, 0] = 1
        counts, bonus = scene.score()
        self.assertEqual(len(counts), 7)
        self.assertEqual(set(counts.values()), {(0, 0)})
        self.assertFalse(bonus.any())

    def test_support_spacing_is_sustained_active_and_not_repaid(self):
        scene = Scene(3, (0, 4, 5))
        scene.support()
        scene.drive(scene.actor, -1700., 700., 1.4, lateral=1000.)
        scene.credits[:8, 1, 4, KEYS.index("spacing")] = .001
        scene.x[:, 2, 5, 4] = 0.
        counts, bonus = scene.score()
        self.assertEqual(counts["spacing"], (2, 3))
        self.assertTrue(bonus[1:7, 0].all())
        self.assertFalse(bonus[:, 1:].any())
        self.assertEqual(scene.score(static=True)[0]["spacing"], (0, 3))
        scene.a.zero_()
        counts, bonus = scene.score()
        self.assertFalse(bonus.any())
        self.assertEqual(counts["spacing"], (0, 3))

    def test_spacing_rejects_orbit_and_deep_chase_but_accepts_open_lane(self):
        for size in (2, 3):
            scene = Scene(size, (0, size, 1))
            scene.support()
            for i in range(scene.ticks+1):
                angle = torch.tensor(.35+.03*i)
                scene.drive(scene.actor, -2000.*angle.cos(), 900.*angle.sin(), 1.5,
                            lateral=2000.*angle.sin(), when=i)
                scene.x[i, :, :, 3][scene.roster, scene.actor] = 900.*angle.cos()/2300.
                for field, lateral in ((1, 100.), (2, 1000.)):
                    car = scene.x[i, field, scene.actor[field]]
                    car[0], car[1], car[3], car[4] = lateral/4100., (-3000.+100.*i)/5200., 0., 1500./2300.
                    car[15], car[16] = -lateral/8200., (3000.-100.*i)/10400.
            counts, bonus = scene.score(static=True)
            self.assertEqual(counts["spacing"], (1, 3))
            self.assertFalse(bonus[:, :2].any())
            self.assertTrue(bonus[:, 2].any())

    def test_held_outlet_requires_an_advancing_teammate_and_never_trains_idle(self):
        scene = Scene(2, (0, 2, 3))
        scene.support()
        scene.drive(scene.actor, -1500., 0., 1.4, lateral=1000.)
        scene.touches[5, scene.roster, scene.partner] = True
        scene.x[6:, 0, :, 19] = 1100./6000.
        scene.x[6:, 1, :, 19] = -850./6000.
        counts, bonus = scene.score(static=True)
        self.assertEqual(counts["spacing"], (1, 3))
        self.assertFalse(bonus.any())

    def test_double_commit_and_crowding_do_not_earn_support(self):
        scene = Scene(2, (0, 1, 2, 3))
        scene.support()
        scene.drive(scene.actor, -1550., -500., 1.2, when=slice(4, None))
        scene.credits[3, 1, 1, KEYS.index("rotation")] = -.024
        scene.touches[4, 2, 2:] = True
        scene.x[:, 3, 3, 27] = 1.
        counts, bonus = scene.score()
        self.assertEqual(counts["discipline"], (1, 3))
        self.assertEqual(counts["spacing"], (0, 3))
        self.assertFalse(bonus[:, 1:].any())
        self.assertLessEqual(bonus.max().item(), .01801)

    def test_rotation_requires_own_retreat(self):
        scene = Scene()
        scene.support()
        scene.drive(scene.actor, 600., -600., 1.4, when=slice(7))
        self.assertEqual(scene.score()[0]["rotation"], (1, 1))
        scene.drive(scene.actor, 600., -600., 1.4)
        self.assertEqual(scene.score()[0]["rotation"], (0, 1))

    def test_abandoned_challenge_cannot_train_a_successful_handoff(self):
        scene = Scene(3, (0, 4, 2))
        scene.support()
        scene.drive(scene.actor, 600., -600., 1.4, when=slice(7))
        scene.drive(scene.partner, -400., -500., .55, lead=True, when=slice(5, None))
        scene.touches[4, 1, scene.partner[1]] = True
        scene.x[5:, 1, :, 19] = 900./6000.
        scene.touches[4, 2, 3] = True
        self.assertEqual(scene.score()[0]["rotation"], (1, 3))

    def test_cover_rejects_coasting_ball_and_concession(self):
        scene = Scene(2, (0, 3, 2))
        scene.drive(scene.actor, 250., -1000., 1.)
        scene.drive(scene.partner, 800., 100., 2.)
        scene.x[..., 19] = -1000./6000.
        scene.drive(scene.actor, -700., -1000., 1., when=slice(13, None))
        scene.scores[22, 1] = 1.  # Orange concedes.
        scene.x[13:, 2, 2, 1] = 250./5200.
        counts, bonus = scene.score()
        self.assertEqual(counts["cover"], (1, 3))
        self.assertTrue(bonus[:, 0].any())
        self.assertFalse(bonus[:, 1:].any())

    def test_transition_requires_taking_over_before_any_other_car(self):
        scene = Scene(2, (0, 2, 3))
        scene.drive(scene.partner, -1400., -500., 2.)
        scene.drive(scene.actor, -900., 650., .8, lead=True)
        scene.touches[8, scene.roster, scene.actor] = True
        scene.touches[7, 1, 0] = True
        scene.credits[8, scene.roster, scene.actor, KEYS.index("touch")] = .02
        scene.credits[8, 2, 3] = 0.
        self.assertEqual(scene.score()[0]["transition"], (1, 3))

    def test_conversion_needs_confirmed_partner_and_clear_lane(self):
        scene = Scene(3, (2, 3, 5, 1, 0))
        scene.feed(scene.actor, scene.partner)
        scene.touches[12, 1, 0] = True
        scene.touches[20, 2, 0] = True
        scene.credits[21, 3] = 0.
        scene.x[:, 4, 3, 0:2] = 0.  # Defender blocks the outlet.
        counts, bonus = scene.score()
        self.assertEqual(counts["passing"], (1, 4))
        self.assertTrue(bonus[1:7, 0].all())
        self.assertFalse(bonus[7:].any())
        self.assertFalse(bonus[:, 1:].any())
        scene.x[8, :, :, 27] = 1.
        self.assertEqual(scene.score()[0]["passing"], (0, 0))

    def test_receiving_excludes_wrong_sender_wrong_receiver_and_unreachable_feed(self):
        scene = Scene(3, (0, 1, 2, 5))
        scene.feed(scene.partner, scene.actor)
        scene.credits[21, 1, 0] = scene.credits[21, 1, 2]
        scene.credits[21, 1, 2] = 0.
        scene.touches[19, 2, 1] = True
        scene.x[8, 3, :, 20] = 2500./6000.
        counts, bonus = scene.score()
        self.assertEqual(counts["receiving"], (1, 3))
        self.assertTrue(bonus[13:19, 0].all())
        self.assertFalse(bonus[19:].any())
        self.assertFalse(bonus[:, 1:].any())

    def test_goal_resets_demoed_partner_and_truncated_flights_cannot_teach(self):
        scene = Scene(2, (0, 1, 2, 3), ticks=28)
        scene.feed(scene.actor, scene.partner)
        scene.scores[14, 0] = 1
        scene.scores[14, 1] = -1
        scene.done[11, 2*4+3] = True
        scene.credits[21, 3] = 0.
        counts, bonus = scene.score()
        self.assertEqual(counts["passing"], (0, 1))
        self.assertFalse(bonus.any())
