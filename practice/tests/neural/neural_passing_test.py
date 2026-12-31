"""Check the training teacher independently of the observed team outcomes."""
from collections import Counter
from dataclasses import replace
from unittest import TestCase

from arena import Car, Controls, Frame
from neural_coordination import support_lane
from neural_passing import launch, options
from neural_play import threat
from neural_sequences import Attack, guidance, outlet_run, report


def car(i, x, y, vx=0., vy=0., team=0):
    return Car(i, team, (x, y, 17.), (vx, vy, 0.), 1.57, 50)


def group(cars, ball, velocity, hit=None):
    return [Frame(0., c, tuple(r for r in cars if c.id != r.id), (*ball, 93.), (*velocity, 0.),
                  touched=c.id == hit) for c in cars]


TURN = Controls(1., steer=.5)


class TeamPassingTests(TestCase):
    def test_lead_a_moving_receiver_but_decline_a_crossing_defender(self):
        f = group([car(0, 0, 360), car(1, 1700, 1450, 310, 0)], (0, 500), (0, 200))[0]
        route, = options(f)
        self.assertEqual(route.kind, "long")
        self.assertGreater(route.end[0], 1900)
        self.assertIsNotNone(guidance(f, "first"))
        rival = car(3, 1000, 1950, 0, -2000, team=1)
        self.assertFalse(options(replace(f, others=(*f.others, rival))))
        away = replace(rival, vel=(0, 2000, 0))
        self.assertTrue(options(replace(f, others=(*f.others, away))))
        self.assertFalse(options(replace(f, kickoff=True)))

    def test_back_pass_requires_a_safe_diagonal_and_a_reason_to_turn(self):
        f = group([car(0, 1600, 800), car(1, 0, 300)], (1500, 950), (0, 200))[0]
        self.assertEqual(options(f)[0].kind, "back")
        self.assertIsNone(guidance(f, "first"))
        reset = replace(f, me=car(0, 1750, 1100))
        self.assertIsNotNone(guidance(reset, "first"))
        self.assertFalse(options(replace(f, others=(car(1, 1490, 80),))))
        self.assertFalse(options(replace(f, ball=(0, -400, 93), others=(car(1, 1200, -1100),))))
        goalward = replace(f, ball=(3500, 1500, 93), others=(car(1, 2750, 80),))
        self.assertFalse(options(goalward))

    def test_wall_pass_checks_both_legs_and_requires_a_real_rebound(self):
        f, mate = group([car(0, 2900, 370), car(1, 2700, 2406)], (3000, 450), (2300, 1500))
        wall = next(r for r in options(f) if r.kind == "wall")
        self.assertEqual(wall.aim[0], 4000)
        for point in (wall.aim, (3390, 1720)):
            blocker = car(3, *point, team=1)
            self.assertFalse(any(r.kind == "wall" for r in options(replace(f, others=(*f.others, blocker)))))
        sent = launch(3, f, [f, mate])
        self.assertTrue(sent.bank)
        catch = replace(mate, me=car(1, 2700, 2280, 100, 500), ball=(2700, 2406, 93))
        self.assertIsNone(sent.reception(catch, catch, 23))
        returned = replace(f, ball=(3960, 1150, 93), velocity=(-1495, 1500, 0))
        sent.observe(replace(f, ball=(3920, 1020, 93)), returned)
        self.assertEqual(sent.reception(catch, catch, 23), "wall")

    def test_last_player_preserves_cover_and_responds_to_a_closing_opponent(self):
        f, receiver, third = group([car(0, 0, 770, 0, 600), car(1, 1300, 1950),
                                    car(2, 200, -1450)], (0, 900), (0, 600))
        self.assertIsNotNone(outlet_run(receiver, "second"))
        self.assertIsNone(outlet_run(third, "last"))
        self.assertTrue(options(f))
        ahead = car(2, 200, 1400)
        self.assertFalse(options(replace(f, others=(receiver.me, ahead))))
        self.assertIsNone(outlet_run(replace(receiver, others=(f.me, ahead)), "second"))
        free = support_lane(third, "last")
        closing = replace(third, others=(*third.others, car(3, 0, 2600, 0, -1900, 1)))
        self.assertLess(support_lane(closing, "last")[1], free[1] - 500)

    def test_a_created_outlet_and_sustained_cover_need_active_movement(self):
        for moving in (True, False):
            play, rewards = Attack(3), [0., 0., 0.]
            before = None
            for tick in range(16):
                t = max(0, tick-3)
                runner = car(1, 500 + 65*t, 500, 0 if not t else 890) if moving else car(1, 1600, 500)
                last = car(2, 0, -1750 + 42*t, 0, 0 if not t else 650) if moving else car(2, 0, -1750)
                y = 750 + 60*t
                frames = group([car(0, 0, y-130, 0, 900), runner, last],
                               (0, y), (0, 900 if tick >= 3 else 0), 0 if tick == 3 else None)
                play.step(tick, before or frames, frames, [TURN]*3, False, 0, rewards, threat)
                before = frames
            self.assertIn("advanced", play.stages)
            self.assertIn("available", play.team)
            self.assertEqual("covered" in play.team, moving)
            self.assertEqual("supported" in play.team, moving)
            self.assertEqual(rewards[1:], [.045, .055] if moving else [0., 0.])

    def test_pass_after_carry_keeps_its_own_credit_and_first_type(self):
        stats = Counter(build_2_starts=35, build_2_assisted=2)
        for interrupted in (False, True):
            play, rewards = Attack(2), [0., 0.]
            before = None
            for tick in range(30):
                y = 600 + min(10, max(0, tick-3))*60
                x = max(0, tick-14)*100
                caught = tick == 29
                speed = (0, 900 if tick >= 3 else 0) if tick < 14 or caught else (1500, 0)
                cars = [car(0, 0, y-130, 0, 900), car(1, 1500, 800+max(0, tick-20)*30,
                                                    0, 900 if tick > 20 else 0)]
                frames = group(cars, (x, y), speed, 0 if tick in (3, 14) else 1 if caught else None)
                play.step(tick, before or frames, frames, [TURN]*2,
                          interrupted and tick == 20, 0, rewards, threat)
                if tick == 13:
                    self.assertIn("advanced", play.stages)
                    self.assertNotIn("attempted", play.team)
                before = frames
            self.assertEqual("received" in play.team, not interrupted)
            if not interrupted:
                self.assertIn((0, 15), play.confirmed)
                self.assertGreater(rewards[0], .2)
                self.assertGreater(rewards[1], 0.)
            play.record(stats)
        one, two, three = report(stats)
        self.assertNotIn("teamStarts", one)
        self.assertEqual(three["teamStarts"], 0)
        self.assertEqual([two[k] for k in ("starts", "teamStarts", "assisted", "attempted",
                                           "received", "short", "long", "back", "wall")],
                         [37, 2, 3, 2, 1, 1, 0, 0, 0])
