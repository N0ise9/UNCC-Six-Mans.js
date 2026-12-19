"""Team-only teacher targets and per-play credit boundaries."""
from dataclasses import replace
from math import pi
from random import Random
from unittest import TestCase
from unittest.mock import patch

from arena import Car, Controls, Frame
from neural_coordination import clear_lane, outlet, rotate_to, support_lane
from neural_play import Arena, _Seat, _lane, guidance, rotation, support_quality, threat, touch_quality
from neural_pressure import Plan
from neural_trials import SKILLS


def formation(team=0):
    d = 1 - 2 * team
    carrier = Car(1, team, (0, -200 * d, 17), (0, 600 * d, 0), pi / 2 * d, 40.)
    second = replace(carrier, id=2, pos=(1290 * d, -900 * d, 17))
    last = replace(carrier, id=3, pos=(0, -2700 * d, 17))
    cars = carrier, second, last
    return [Frame(0., me, tuple(c for c in cars if c != me), (0, 0, 93), (0, 600 * d, 0))
            for me in cars]


def field(size=2):
    arena = Arena(size, Random(43), "situations")
    arena.reset({"live": {}, "prior": {}, "replays": {}, "timing": {}}, [], [], dict.fromkeys(SKILLS, .2))
    arena.sim.reset("midfield")
    arena.new_play()
    return arena


def approach(team=0):
    d = 1 - 2 * team
    me = Car(1, team, (0, -150*d, 17), (0, 950*d, 0), d*pi/2, 35)
    rival = Car(6, 1-team, (-150*d, 1100*d, 17), (0, -1150*d, 0), -d*pi/2, 38)
    return Frame(0., me, (rival,), (0, 0, 93), (0, 950*d, 0), touched=True)


class PressureTests(TestCase):
    def test_teach_only_safe_escape_in_every_mode_and_mask_ambiguous_actions(self):
        for size in (1, 2, 3):
            arena = field(size)
            before = [seat.frame for seat in arena.learners]
            roles = [seat.role for seat in arena.learners]
            lead = roles.index("first")
            for safe, gain in ((True, .25), (True, .09), (False, .30)):
                plan = Plan(6, .6, -1, 1, False, gain, safe)
                with patch("neural_pressure.plan", return_value=plan):
                    teachers = arena._targets(before, roles)
                expected = [2, 0, -1, -1, -1, -1, 0, -1] if safe and gain >= .1 else [-1]*8
                self.assertEqual(teachers[lead], expected)
                self.assertEqual(sum(seat.challenge is not None for seat in arena.learners), 1)

    def test_real_mirrored_pressure_requires_sustained_control_and_separation(self):
        for team in (0, 1):
            before = approach(team)
            d = before.me.direction
            seat = _Seat(0, before, "first")
            self.assertEqual(seat.pressure(0).steer, -1)
            rival = replace(before.others[0], pos=(-150*d, -600*d, 17))
            escaped = replace(before, others=(rival,), touched=False,
                              me=replace(before.me, pos=(220*d, 220*d, 17)), ball=(220*d, 370*d, 93))
            seat.frame = escaped
            for tick in (4, 5):
                self.assertEqual(seat.escape_result(before, tick, (), False), 0.)
            self.assertAlmostEqual(seat.escape_result(before, 6, (), False), .08)
            seat.frame = before
            self.assertIsNotNone(seat.pressure(7))
            self.assertIsNone(seat.challenge)  # still teach, but no repeat payout

    def test_only_an_uncontested_turnover_to_the_identified_rival_costs_credit(self):
        before = approach()
        loose = replace(before, touched=False, velocity=(0, -1200, 0))
        shot = replace(before, velocity=(0, 2000, 0))
        for after, hits, teammate, expected in (
                (loose, (6,), False, -.08), (loose, (6,), True, 0.), (loose, (8,), False, 0.),
                (replace(loose, touched=True), (6,), False, 0.), (shot, (), False, 0.)):
            seat = _Seat(0, before, "first")
            seat.pressure(0)
            seat.frame = after
            self.assertAlmostEqual(seat.escape_result(before, 1, hits, teammate), expected)
            self.assertIsNone(seat.challenge)

    def test_contested_starts_run_five_seconds_outside_skill_drills(self):
        for size in (1, 2, 3):
            arena = field(size)
            with patch.object(arena.rng, "random", return_value=.12):
                arena.reset({"live": {}, "prior": {}, "replays": {}, "timing": {}},
                            [], [], dict.fromkeys(SKILLS, .2))
            self.assertEqual(arena.length, 75)
            self.assertTrue(arena.skill is None and arena.exercise is None)
            self.assertFalse(arena.frame.kickoff)
            self.assertEqual(arena.learners[0].role, "first")
            self.assertFalse(arena.act_team([Controls(throttle=1.)]*size)[1])


class FormationTests(TestCase):
    def test_preserve_carry_while_a_faster_teammate_rushes_in(self):
        for team in (0, 1):
            first, second, last = formation(team)
            d = first.me.direction
            second = replace(second, me=replace(second.me, pos=(150, -70*d, 17), vel=(0, 2070*d, 0)))
            self.assertEqual(rotation([first, second, last]), ["first", "second", "last"])
            demo = replace(first, me=replace(first.me, demolished=True))
            self.assertEqual(rotation([demo, second, last]), [None, "first", "last"])
            backing_off = Controls(throttle=-1.)
            self.assertGreater(guidance(first, "first", backing_off, "cover").throttle, 0.)
            rival = replace(second.me, team=1-team, id=9)
            pressed = replace(first, others=(*first.others, rival))
            self.assertIs(guidance(pressed, "first", backing_off, "cover"), backing_off)

    def test_open_diagonal_outlet_separate_from_cover_on_both_sides(self):
        for team in (0, 1):
            first, second, last = formation(team)
            d = first.me.direction
            lane = support_lane(second, "second")
            deep = support_lane(last, "last")
            self.assertGreater(lane[0] * d, 800)
            self.assertLess(deep[1] * d, lane[1] * d - 1100)
            self.assertGreater(support_quality(second, first.me, "second"), 0.)
            self.assertGreater(support_quality(last, first.me, "last"), 0.)
            blocker = Car(4, 1-team, (700*d, -500*d, 17), (0, 0, 0), 0., 35.)
            covered = replace(second, others=(*second.others, blocker))
            self.assertEqual(support_quality(covered, first.me, "second"), 0.)
            self.assertLess(support_lane(covered, "second")[0] * d, -800)
            doubles = replace(last, others=(first.me, replace(second.me, demolished=True)))
            self.assertGreater(support_lane(doubles, "last")[1] * d, deep[1] * d + 500)
            self.assertIsNone(_lane(replace(last, kickoff=True), "last"))
            self.assertIsNone(_lane(replace(last, velocity=(0, -1900*d, 0)), "last"))

    def test_limit_off_ball_boost_unless_retreating_at_speed(self):
        _, _, last = formation()
        low = replace(last, me=replace(last.me, vel=(0, 0, 0), boost=15))
        self.assertFalse(rotate_to(low, (0, 0, 0)).boost)
        self.assertTrue(rotate_to(replace(low, velocity=(0, -1200, 0)), (0, 0, 0)).boost)

    def test_opponent_moving_across_pass_blocks_apparent_open_receiver(self):
        first, second, _ = formation()
        receiver = replace(second.me, pos=(1200, -360, 17))
        sent = replace(first, touched=True, others=(receiver,), velocity=(2000, 0, 0))
        rival = Car(4, 1, (600, -540, 17), (0, 1800, 0), pi / 2, 13.)
        blocked = replace(sent, others=(receiver, rival))
        self.assertTrue(outlet(sent))
        self.assertFalse(outlet(blocked))
        self.assertGreater(touch_quality(first, sent), touch_quality(first, blocked))
        away = replace(blocked, others=(receiver, replace(rival, vel=(0, -1800, 0))))
        self.assertTrue(clear_lane(away, (1200, 0), .6))
        self.assertFalse(outlet(replace(sent, others=(replace(receiver, demolished=True),))))

    def test_simultaneous_commits_once_per_play_exempt_emergencies_and_kickoffs(self):
        arena = field()
        first, _, last = formation()
        for seat, frame in zip(arena.learners, (first, last)):
            seat.frame = replace(frame, touched=True)
        rewards = [0., 0.]
        for before in ([replace(first, kickoff=True), last], [replace(first, velocity=(0, -2000, 0)), last]):
            arena._cooperate(before, ["first", "last"], rewards, False)
        arena._cooperate([first, last], ["first", "last"], rewards, True)
        self.assertEqual(rewards, [0., 0.])
        for _ in range(10):
            arena._cooperate([first, last], ["first", "last"], rewards, False)
        self.assertEqual(rewards, [0., -.09])

    def test_clean_receiving_touch_can_retain_the_ball_without_booming_it(self):
        arena = field()
        first, _, last = formation()
        last = replace(last, me=replace(last.me, pos=(900, -130, 17), vel=(0, 0, 0)))
        rewards = [0., 0.]
        commands = [Controls(1., steer=1.)]*2
        for t in (1, 2):
            arena.attack.step(t, [first, last], [first, last], commands, False, 0, rewards, threat)
        sent = replace(first, touched=True, velocity=(1200, 0, 0))
        arena.attack.step(3, [first, last], [sent, last], commands, False, 0, rewards, threat)
        approach = replace(last, velocity=sent.velocity, me=replace(last.me, pos=(1170, -150, 17),
                                                                  vel=(200, 150, 0)))
        caught = replace(last, touched=True, ball=(1200, 0, 93), velocity=(70, 150, 0),
                         me=replace(last.me, pos=(1200, -130, 17), vel=(70, 150, 0)))
        arena.attack.step(18, [sent, approach], [replace(first, ball=caught.ball), caught],
                          commands, False, 0, rewards, threat)
        self.assertEqual(rewards, [.125, .25])
        self.assertIsNone(arena.attack.release)

    def test_carry_requires_personal_contact_and_resets_on_interruption(self):
        first = formation()[0]
        seat = _Seat(0, first, "first")
        with patch("neural_ground.resource_control", return_value=.008) as control:
            for tick, expected in [(0, False), (1, True), (10, True), (11, False), (12, True)]:
                seat.frame = replace(first, touched=tick in (1, 12))
                seat.control(first, Controls(), tick, False)
                self.assertEqual(control.call_args.kwargs["controlled"], expected)
            seat.frame = first
            self.assertEqual(seat.control(first, Controls(), 13, True), 0.)
            seat.control(first, Controls(), 14, False)
            self.assertFalse(control.call_args.kwargs["controlled"])
            seat = _Seat(0, first, "first")
            for sign in (1, -1):
                control.return_value = sign * .008
                total = sum(seat.control(first, Controls(), tick, False) for tick in range(150))
                self.assertAlmostEqual(total, sign * .18)

    def test_terminal_focus_attempt_finishes_with_zero_final_potential(self):
        arena = Arena(2, Random(321), "fundamentals")
        for name in ("boost", "pass_play", "ground_dribble", "control"):
            with patch.object(arena.schedule, "next", return_value=name):
                arena.reset({"live": {}, "prior": {}, "replays": {}, "timing": {}},
                            [], [], dict.fromkeys(SKILLS, .2))
            task = arena.drill.task
            if name == "pass_play":
                task.failed = True
            else:
                task.closed = True
            with patch.object(task, "step", return_value=(.17, False)):
                reward, done, _ = arena.act(Controls(throttle=1.))
            self.assertTrue(done)
            self.assertEqual(arena.value, 0.)
            # A failed drill's terminal shaping must not become a reward.
            self.assertLess(reward, 0.)
            self.assertEqual(arena.stats[f"drill_{name}_2"], 1)
            self.assertEqual(arena.stats[f"drill_{name}_2_won"], 0)
