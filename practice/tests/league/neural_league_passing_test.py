"""CPU fixtures for the league's per-field offensive reward state."""
from types import SimpleNamespace
from unittest import TestCase

import torch

from gpu_match import HZ
from league_attack import Attack
from league_passing import Passing


class Pitch:
    def __init__(self, size=2, team=0, n=1):
        self.team, self.sign = team, 1-2*team
        self.a, self.b, self.rival = team*size, team*size+1, (1-team)*size
        c = 2*size
        self.f = f = SimpleNamespace(n=n, c=c, ball=torch.zeros(n, 9), cars=torch.zeros(n, c, 19),
                                    touched=torch.zeros(n, c), scores=torch.zeros(n, 2))
        self.state = Passing(f)
        self.control = torch.zeros(n, c, dtype=torch.int32)
        self.unsafe = torch.zeros(n, c, dtype=torch.bool)
        self.incoming = torch.zeros_like(self.unsafe)
        self.restart = torch.zeros(n, dtype=torch.bool)
        self.kickoff = torch.zeros(n, dtype=torch.bool)
        self.direction = torch.tensor([1.]*size+[-1.]*size)
        f.ball[:, 2] = f.cars[..., 2] = 93.
        f.cars[..., 1] = -3000.*self.direction
        f.cars[..., 4] = 1200.*self.direction

    def play(self, *touches, speed=None, goal=None, useful=True):
        f, d = self.f, self.direction
        x = torch.zeros(f.n, f.c, 28)
        x[..., 0] = f.cars[..., 0]*d/4100.
        x[..., 1] = f.cars[..., 1]*d/5200.
        x[..., 3] = f.cars[..., 3]*d/2300.
        x[..., 4] = f.cars[..., 4]*d/2300.
        x[..., 5] = f.cars[..., 5]/2300.
        x[..., 13] = self.kickoff[:, None]
        x[..., 15] = (f.ball[:, 0:1]-f.cars[..., 0])*d/8200.
        x[..., 16] = (f.ball[:, 1:2]-f.cars[..., 1])*d/10400.
        x[..., 17] = (f.ball[:, 2:3]-f.cars[..., 2])/2050.
        x[..., 18] = f.ball[:, 3:4]*d/6000.
        x[..., 19] = f.ball[:, 4:5]*d/6000.
        x[..., 20] = f.ball[:, 5:6]/6000.
        x[..., 27] = self.incoming
        f.touched.zero_()
        f.touched[:, list(touches)] = 1.
        goals = torch.zeros_like(f.scores, dtype=torch.bool)
        if goal is not None:
            f.ball[:, 1] = (1-2*goal)*5220.
            goals[:, goal] = True
        if speed is not None:
            f.ball[:, 4] = self.sign*speed
        stop = self.restart | goals.any(-1)
        active = ~((stop | self.kickoff)[:, None] | f.cars[..., 18].bool())
        quality = f.touched * active * useful
        target = Attack.target(f.ball, d[::self.state.size])
        return torch.stack(self.state.step(x, f, active, stop, goals, self.control, quality, self.unsafe,
                                           on_target=target))

    def check(self, *touches, beat=None, passed=None, assisted=None, value=.32, **kwargs):
        paid = self.play(*touches, **kwargs)
        wanted = torch.zeros(3, self.f.n, self.f.c)
        for index, (seat, amount) in enumerate(((beat, .10), (passed, .08), (assisted, value))):
            if seat is not None:
                wanted[index, :, seat] = amount
        torch.testing.assert_close(paid, wanted)

    def wait(self, ticks):
        for _ in range(ticks):
            self.check()

    def send(self, delay=8, travel=700., **kwargs):
        self.f.cars[:, self.a, 1] = self.f.ball[:, 1]-self.sign*140.
        self.check(self.a, speed=1300., **kwargs)
        self.wait(delay-1)
        self.f.ball[:, 1] += self.sign*travel
        self.f.cars[:, self.b, 1] = self.f.ball[:, 1]-self.sign*140.

    def carry(self, distance, ticks, **kwargs):
        self.f.ball[:, 1] = distance*self.sign
        self.f.cars[:, self.a, 1] = (distance-140.)*self.sign
        self.control[:, self.a] = ticks
        self.check(**kwargs)


class AttackingPlay(TestCase):
    def test_beat_requires_a_projected_challenge_in_the_same_lane(self):
        for team in (0, 1):
            for reason, x, y, height, speed, vx, vy, beat in (
                    ('parallel', 1200., 450., 0., 1200., 0., 1200., False),
                    ('overhead', 0., 900., 600., 600., 0., 1200., False),
                    ('too_late', 0., 1200., 0., 300., 0., 0., False),
                    ('veering_away', 0., 900., 0., 600., 900., 1200., False),
                    ('converging', 450., 900., 0., 600., 900., 1200., True)):
                with self.subTest(team=team, reason=reason):
                    p = Pitch(team=team)
                    rival = p.f.cars[0, p.rival]
                    rival[0], rival[1], rival[4] = p.sign*x, p.sign*y, -p.sign*speed
                    rival[2] += height
                    p.f.ball[:, 3:5] = p.sign*torch.tensor([vx, vy])
                    p.f.cars[:, p.a, 3:5] = p.f.ball[:, 3:5]
                    p.carry(0., 3)
                    rival[1] = -p.sign*300.
                    p.carry(800., 4, beat=p.a if beat else None)

    def test_beat_requires_same_car_and_living_challenger_in_every_mode(self):
        for size in (1, 2, 3):
            for team in (0, 1):
                p = Pitch(size, team)
                p.f.cars[:, p.rival, 1] = p.sign*500.
                p.carry(0., 1)
                p.carry(200., 2)
                p.f.cars[:, p.rival, 1] = p.sign*140.
                p.carry(400., 3)  # Still within reach.
                p.carry(600., 4, beat=p.a)
                p.carry(700., 5)
                # Another cut against the same defense cannot farm points.
                p.f.cars[:, p.rival, 1] = p.sign*1200.
                p.carry(800., 6)
                p.carry(1600., 7)
                p.control.zero_()
                p.control[:, p.rival] = 3
                p.check()
                p.control.zero_()
                p.carry(800., 3)
                p.carry(1600., 4, beat=p.a)

    def test_pressure_and_continuous_control_have_to_be_real(self):
        for reason in ('behind', 'parked', 'distant', 'retreat', 'demo', 'dropped', 'unsafe',
                       'expired', 'reset', 'bumped', 'other_car', 'short', 'rival_touch'):
            with self.subTest(reason=reason):
                p = Pitch(3)
                cars = p.f.cars
                cars[0, p.rival, 1] = {'behind': -300., 'distant': 2000.}.get(reason, 450.)
                cars[0, p.rival, 4] = {'parked': 0., 'retreat': 600.}.get(reason, -1000.)
                p.unsafe[0, p.a] = reason == 'unsafe'
                p.carry(0., 3)
                p.unsafe.zero_()
                if reason == 'demo':
                    cars[0, p.rival, 18] = 1.
                elif reason == 'dropped':
                    p.carry(0., 0)
                elif reason == 'expired':
                    p.wait(HZ)
                elif reason == 'reset':
                    p.state.reset()
                elif reason == 'other_car':
                    p.control.zero_()
                    p.a = p.b
                elif reason == 'rival_touch':
                    p.check(p.rival)
                cars[0, p.rival, 1] = -300.
                if reason == 'bumped':
                    cars[0, p.rival, 1] = 0.
                    p.f.ball[:, 1] = 800.
                    p.check()  # Ball escaped but the carrier did not.
                else:
                    p.carry(250. if reason == 'short' else 800., 4)

    def test_solos_cannot_pass_or_assist(self):
        for team in (0, 1):
            p = Pitch(1, team)
            p.check(p.a, speed=1200.)
            p.wait(7)
            p.f.ball[:, 1] = 650.*p.sign
            p.check(p.a, speed=2400.)
            p.check(goal=team)

    def test_confirmed_catch_and_one_touch_finish_for_either_team(self):
        for size in (2, 3):
            for team in (0, 1):
                p = Pitch(size, team)
                p.send()
                for ticks in (1, 2, 3, 4):
                    p.control[:, p.b] = ticks
                    if ticks == 1:
                        p.check(p.b, useful=False, speed=1000.)
                    else:
                        p.check(passed=p.a if ticks == 3 else None)
                p.control.zero_()
                p.check(p.b, speed=2800.)
                p.check(goal=team, assisted=p.a)
                p.check(goal=team)  # No duplicate on the next restart.
                p = Pitch(size, team)
                p.f.ball[:, 1] = p.sign*4400.
                p.send()
                # Score clock has already marked every seat inactive.
                p.check(p.b, speed=2300., goal=team, assisted=p.a, value=.40)

    def test_receiver_must_approach_the_pass_and_never_gets_paid_twice(self):
        for team in (0, 1):
            p = Pitch(3, team, n=2)
            p.send()
            p.f.cars[1, p.b, 4] = 0.
            p.control[:, p.b] = 1
            p.check(p.b, useful=False, speed=1000.)
            self.assertFalse(p.state.reception.any())
            p.f.cars[:, p.b, 4] = p.sign*1100.
            p.control[:, p.b] = 3
            p.check(passed=p.a)
            self.assertEqual(p.state.reception.count_nonzero(), 1)
            self.assertAlmostEqual(float(p.state.reception[0, p.b]), .04)
            p.check()
            self.assertFalse(p.state.reception.any())

    def test_first_time_shot_and_relay_only_assist_the_last_passer(self):
        for team in (0, 1):
            p = Pitch(3, team)
            p.send()
            p.check(p.b, speed=2200., passed=p.a)
            p.wait(5)
            p.f.ball[:, 1] += 700.*p.sign
            c = p.b + 1
            p.f.cars[:, c, 1] = p.f.ball[:, 1]-p.sign*150.
            p.check(c, speed=3000.)  # The team's pass budget is spent.
            p.check(goal=team, assisted=p.b, value=.40)

    def test_one_touch_near_the_post_requires_a_scoring_path(self):
        for team in (0, 1):
            p = Pitch(team=team, n=2)
            # Both pass the direct lane check. Only the first clears the post.
            offset = p.sign*torch.tensor([795., 805.])
            p.f.ball[:, 0] = offset
            p.f.cars[:, :, 0] = offset[:, None]
            p.send()
            expected = torch.zeros(3, 2, 4)
            expected[1, 0, p.a] = .08
            torch.testing.assert_close(p.play(p.b, speed=2200.), expected)
            expected.zero_()
            expected[2, 0, p.a] = .32
            torch.testing.assert_close(p.play(goal=team), expected)

    def test_minimum_flight_and_deadline_measured_from_original_release(self):
        for elapsed in (2, 3, Passing.WINDOW, Passing.WINDOW+1):
            p = Pitch()
            p.send(delay=elapsed)
            good = 3 <= elapsed <= Passing.WINDOW
            p.check(p.b, speed=2900., passed=p.a if good else None)
            p.check(goal=0, assisted=p.a if good and elapsed < Passing.WINDOW else None)
        for late in (0, 1):
            p = Pitch()
            p.send()
            p.check(p.b, speed=2500., passed=p.a)
            p.wait(Passing.WINDOW-10+late)
            p.check(p.b, speed=3000.)  # A follow-through cannot extend the clock.
            p.check(goal=0, assisted=None if late else p.a)

    def test_no_empty_pass_or_incidental_contact(self):
        for reason in ('short', 'wrong_way', 'off_line', 'stationary', 'no_impact', 'bad_setup',
                       'self', 'uncontrolled', 'ambiguous', 'sender_demo', 'unsafe', 'intercept',
                       'kickoff', 'restart', 'reset', 'stationary_sender', 'unsafe_sender'):
            with self.subTest(reason=reason):
                p = Pitch()
                p.kickoff.fill_(reason == 'kickoff')
                p.unsafe[0, p.a] = reason == 'unsafe_sender'
                if reason == 'stationary_sender':
                    p.f.cars[0, p.a, 4] = 0.
                p.send(travel={'short': 450., 'wrong_way': -700.}.get(reason, 700.),
                       useful=reason != 'bad_setup')
                p.kickoff.zero_()
                p.unsafe.zero_()
                if reason == 'off_line':
                    p.f.ball[0, 0] = 1200.
                elif reason == 'sender_demo':
                    p.f.cars[0, p.a, 18] = 1.
                elif reason == 'stationary':
                    p.f.cars[0, p.b, 4] = 0.
                elif reason == 'unsafe':
                    p.unsafe[0, p.b] = True
                elif reason == 'intercept':
                    p.check(p.rival, useful=False)
                elif reason == 'restart':
                    p.restart.fill_(True)
                    p.check()
                    p.restart.zero_()
                elif reason == 'reset':
                    p.state.reset()
                touches = {'self': (p.a,), 'ambiguous': (p.a, p.b)}.get(reason, (p.b,))
                speed = {'no_impact': 1300., 'uncontrolled': 1500.}.get(reason, 2500.)
                p.check(*touches, speed=speed)
                p.unsafe.zero_()
                p.check(goal=0)

    def test_touch_on_goal_must_be_an_actual_finish_and_own_goals_never_assist(self):
        for touches in ((), (0,), (2,), (0, 1), (1, 2)):
            p = Pitch()
            p.send()
            p.check(*touches, goal=0, speed=2500.)
        for speed in (800., 1320., 1500.):
            p = Pitch()
            p.send()
            p.incoming[:, 2:] = True
            p.check(p.b, goal=0, speed=speed)
        p = Pitch()
        p.send()
        p.check(p.b, speed=2500., passed=p.a)
        p.check(p.b, goal=1, speed=-2500.)

    def test_intervention_or_endangerment_cancels_an_earned_link(self):
        for event in ('intercept', 'ambiguous', 'other_mate', 'unsafe', 'restart', 'reset', 'own_goal'):
            with self.subTest(event=event):
                p = Pitch(3)
                p.send()
                p.check(p.b, speed=2700., passed=p.a)
                if event == 'reset':
                    p.state.reset()
                p.restart.fill_(event == 'restart')
                p.unsafe[0, p.a] = event == 'unsafe'
                touches = {'intercept': (3,), 'ambiguous': (1, 2), 'other_mate': (2,)}.get(event, ())
                p.check(*touches, useful=False)
                p.restart.zero_()
                p.unsafe.zero_()
                p.check(*((3,) if event == 'own_goal' else ()), goal=0)

    def test_field_resets_and_danger_are_independent(self):
        p = Pitch(n=3)
        p.send()
        p.restart[0] = True
        p.unsafe[1, :2] = True
        p.check()
        p.restart.zero_()
        p.unsafe.zero_()
        wanted = torch.zeros(3, 3, 4)
        wanted[1, 2, 0] = .08
        torch.testing.assert_close(p.play(p.b, speed=2600.), wanted)
        wanted.zero_()
        wanted[2, 2, 0] = .32
        torch.testing.assert_close(p.play(goal=0), wanted)
