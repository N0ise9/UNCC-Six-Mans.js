"""Touch outcome boundaries independent of the policy and RocketSim clock."""
from collections import Counter
from dataclasses import replace
from math import pi
from unittest import TestCase

from arena import Car, Controls, Frame
from match_outcomes import Outcomes


def field(y, vy, *, touched=(), close=(), kickoff=False, scores=(0, 0), x=0., vx=0.):
    ball, velocity = (x, y, 93.), (vx, vy, 0.)
    cars = [Car(n, n % 2, (x, y-140, 17.) if n in close else (2200., 0., 17.),
                velocity if n in close else (0., 0., 0.), 0., 20.) for n in range(6)]
    return [Frame(0., c, tuple(o for o in cars if o != c), ball, velocity, scores,
                  c.id in touched, kickoff) for c in cars]


class TouchOutcomes(TestCase):
    def test_self_created_danger_cannot_teach_a_save_and_new_opponent_touches_rearm_it(self):
        from match_priorities import Verified
        for side in (0, 1):
            d = 1-2*side
            judge, counts = Outcomes(side), Counter()
            for tick, creator in ((0, side), (10, 1-side)):
                threat = field(-3970*d, -2500*d, touched=(creator,))
                block = field(-4100*d, 1800*d, touched=(2+side,))
                judge.step(field(-3800*d, 0), threat, ("a", "b", "c"), tick, counts)
                judge.step(threat, block, ("a", "b", "c"), tick+2, counts)
                events = Verified()
                rewards = judge.step(block, field(-3600*d, 1750*d), ("a", "b", "c"),
                                     tick+6, counts, verified=events)
                self.assertEqual(events.save, None if creator == side else (1, tick+2))
                self.assertEqual(counts["saves"], int(creator != side))
                self.assertEqual(rewards[1], 0. if creator == side else .32)

    def setUp(self):
        self.out = Outcomes(0)
        self.counts = Counter()
        self.credit = []

    def play(self, before, after, tick=0, *, delay=False, keys=("pass", "drive", "shoot")):
        def record(*args):
            self.credit.append(args)
        return self.out.step(before, after, keys, tick, self.counts, original=record if delay else None)

    def race(self, side=0, approach=1200, rival=-1100, demolished=False, vy=0, **options):
        d = 1-2*side
        frames = field(800*d, vy*d, x=1400., **options)
        for i, y, speed in ((side+4, 570., approach), (1-side, 1610., rival)):
            car = replace(frames[i].me, pos=(1400., y*d, 17.), vel=(0., speed*d, 0.),
                          demolished=demolished and i == 1-side)
            frames[i] = replace(frames[i], me=car)
        return frames

    def test_pressure_win_requires_five_clean_ticks_and_credits_original_action(self):
        for side in (0, 1):
            with self.subTest(side=side):
                self.out = Outcomes(side)
                self.credit.clear()
                d = 1-2*side
                hit = field(850*d, 1000*d, x=1400., touched=(4+side,))
                self.assertEqual(self.play(self.race(side), hit, 10), [0., 0., 0.])
                for t in range(1, 9):
                    end = field((850+t*65)*d, 980*d, x=1400.)
                    self.assertEqual(self.play(hit, end, 10+t, delay=True), [0., 0., 0.])
                    self.assertEqual(self.credit, [] if t < 5 else [(2, 10, .04)])
                    hit = end
        self.assertEqual(self.counts["pressureWins"], 2)

    def test_passive_contact_or_uncontested_play_is_not_a_pressure_win(self):
        for opts in (dict(approach=0), dict(rival=800), dict(demolished=True),
                     dict(vy=950), dict(kickoff=True)):
            with self.subTest(opts=opts):
                self.out = Outcomes(0)
                hit = field(850, 1000, x=1400., touched=(4,))
                self.play(self.race(**opts), hit, 3)
                self.play(hit, field(1190, 1000, x=1400.), 8, delay=True)
        self.assertFalse(self.credit)
        self.assertEqual(self.counts["pressureWins"], 0)

    def test_pressure_credit_voided_by_retouch_goal_or_dead_ball(self):
        for opts in (dict(touched=(4,)), dict(touched=(2,)), dict(touched=(1,)),
                     dict(touched=(1, 4)), dict(scores=(0, 1)), dict(vy=100), dict(y=960)):
            with self.subTest(opts=opts):
                self.out = Outcomes(0)
                hit = field(850, 1000, x=1400., touched=(4,))
                self.play(self.race(), hit, 3)
                self.play(hit, field(**{"y":1190, "vy":1000, "x":1400., **opts}), 8, delay=True)
        self.assertEqual(self.counts["pressureWins"], 0)

    def test_pressure_and_later_possession_share_one_credit_budget(self):
        for receiver in (4, 2):
            with self.subTest(receiver=receiver):
                self.out = Outcomes(0)
                self.credit.clear()
                hit = field(850, 1000, x=1400., touched=(4,))
                self.play(self.race(), hit, 3)
                path = field(1190, 1000, x=1400.)
                self.play(hit, path, 8, delay=True)
                end = field(1500, 730, x=1400., close=(receiver,), touched=() if receiver == 4 else (2,))
                self.play(field(1450, 1000, x=1400.), end, 13, delay=True)
                self.assertEqual(self.credit[0], (2, 3, .04))
                self.assertAlmostEqual(sum(p for _, _, p in self.credit), .055+(.065 if receiver == 2 else 0.))

    def test_kickoff_goal_cannot_be_an_open_shot_or_drive(self):
        hit = field(80, 2700, touched=(0,))
        self.assertEqual(self.play(field(0, 0, kickoff=True), hit), [0., 0., 0.])
        self.assertEqual(self.play(hit, field(5220, 2500, scores=(1, 0)), 30), [0., 0., 0.])
        self.assertEqual(self.counts, Counter(touches=1, kickoffShots=1))

    def test_second_kickoff_collision_is_still_a_kickoff(self):
        first = field(-40, -900, touched=(1,))
        self.play(field(0, 0, kickoff=True), first)
        clash = field(40, 2800, touched=(0,))
        self.play(first, clash, 1)
        self.play(clash, field(1100, 2750), 7)
        self.assertEqual(self.counts, Counter(touches=1, kickoffShots=1))

    def test_kickoff_shot_requires_three_clear_intervals_and_confirmed_travel(self):
        for side in (0, 1):
            d = 1-2*side
            self.out, self.counts = Outcomes(side), Counter()
            start = field(0, 0, kickoff=True)
            hit = field(100*d, 2600*d, touched=(side,))
            self.play(start, hit)
            self.assertFalse(self.counts["kickoffShots"])
            for tick, y in enumerate((230, 395, 580, 740, 900, 1099, 1100, 1300), 1):
                end = field(y*d, 2530*d)
                self.assertEqual(self.play(hit, end, tick), [0., 0., 0.])
                self.assertEqual(self.counts["kickoffShots"], int(tick >= 7))
                hit = end
            self.play(hit, field(5220*d, 2300*d, scores=(1-side, side)), 32)
            self.assertEqual(self.counts, Counter(touches=1, kickoffShots=1))

    def test_blocked_kickoff_shot_never_counts_on_the_first_touch(self):
        for delay in (1, 2, 3, 4, 5, 6):
            self.out, self.counts = Outcomes(0), Counter()
            hit = field(100, 2900, touched=(0,))
            self.play(field(0, 0, kickoff=True), hit)
            for tick in range(1, delay):
                end = field(100+190*tick, 2850)
                self.play(hit, end, tick)
                hit = end
            block = field(90, -2200, touched=(1,))
            self.play(hit, block, delay)
            self.play(block, field(-660, -2100), 9)
            self.assertEqual(self.counts, Counter(touches=1))

    def test_short_wide_and_slow_kickoff_balls(self):
        for y, vx in ((365, 0), (1240, 1300)):
            self.out, self.counts = Outcomes(0), Counter()
            hit = field(100, 2500, touched=(0,))
            self.play(field(0, 0, kickoff=True), hit)
            self.play(hit, field(y, 2450, vx=vx), 3)
            self.assertFalse(self.counts["kickoffShots"])
        self.out, self.counts = Outcomes(0), Counter()
        slow = field(70, 1300, touched=(0,))
        self.play(field(0, 0, kickoff=True), slow)
        self.play(slow, field(450, 1280), 5)
        self.assertFalse(self.counts["kickoffShots"])
        self.play(field(5190, 1100), field(5225, 1100, scores=(1, 0)), 68)
        self.assertEqual(self.counts, Counter(touches=1, kickoffShots=1))

    def test_followup_after_kickoff_is_a_single_open_play_shot(self):
        hit = field(60, 1300, touched=(0,))
        self.play(field(0, 0, kickoff=True), hit)
        strike = field(1710, 2800, touched=(2,))
        self.play(field(1610, 1260), strike, 19)
        self.play(strike, field(2100, 2760), 22)
        self.play(field(5150, 2510), field(5220, 2500, scores=(1, 0)), 40)
        self.assertEqual(self.counts, Counter(touches=2, openTouches=1, shots=1, driveGoals=1))

    def test_rocketsim_scores_real_shots_once_and_separates_kickoff_goals(self):
        import RocketSim as rs
        from simulation import Simulation
        # The 5070 shot crosses the plane on contact, scoring next window.
        # 5100 scores immediately. The slow kickoff exceeds the forecast.
        for y in (0, 2600, 5070, 5100):
            with self.subTest(y=y):
                sim = Simulation(31, 1, reference=True)
                sim.reset("kickoff" if not y else "attack")
                sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(0, y, 93)))
                sim._cars[0].set_state(rs.CarState(
                    pos=rs.Vec(0, y-160, 17), vel=rs.Vec(0, 1550, 0),
                    rot_mat=rs.Angle(yaw=pi/2).as_rot_mat()))
                sim._cars[1].set_state(rs.CarState(pos=rs.Vec(3000, 0, 17)))
                sim._observe()
                counts, out = Counter(), Outcomes(0)
                commands = [Controls(), Controls()]
                reward = 0.
                for tick in range(55):
                    before = [sim.frame(0), sim.frame(1)]
                    goal = sim.step_neural(*commands, refine=lambda t, frames: commands)
                    after = [sim.frame(0), sim.frame(1)]
                    reward += out.step(before, after, ["shoot"], tick, counts)[0]
                    if goal:
                        break
                self.assertTrue(goal)
                self.assertEqual(counts["kickoffShots"], int(not y))
                self.assertEqual(counts["shots"], int(bool(y)))
                self.assertEqual(counts["driveGoals"], int(bool(y)))
                self.assertEqual(reward, .24 if y else 0.)

    def test_shot_needs_follow_through_and_credits_original_orange_car(self):
        self.out = Outcomes(1)
        hit = field(-2400, -1800, touched=(5,))
        path = field(-2800, -1780)
        self.play(field(-2350, 0, scores=(1, 2)), hit, 11)
        self.assertFalse(self.counts["shots"])
        self.assertEqual(self.play(hit, path, 15, delay=True), [0., 0., 0.])
        self.play(path, field(-3200, -1760), 18, delay=True)
        self.play(path, field(-5230, -1650, scores=(0, 1)), 35, delay=True)
        self.assertEqual(self.credit, [(2, 11, .24)])
        self.assertEqual(self.counts, Counter(touches=1, openTouches=1, shots=1, driveGoals=1))

    def test_wide_rebound_and_graze_on_seeded_path_never_earn_shots(self):
        hit = field(2600, 1800, touched=(2,))
        self.play(field(2550, 0), hit)
        wide = field(2700, 1750, vx=1300)
        self.play(hit, wide, 1)
        self.play(wide, field(3200, 1700), 6)
        self.play(field(3400, 1700), field(3500, 1710, touched=(0,)), 8)
        self.play(field(3500, 1710), field(4000, 1700), 13)
        self.assertEqual(self.counts["shots"], 0)

    def test_short_shot_confirmed_by_goal_and_state_cleared(self):
        hit = field(5040, 1200, touched=(0,))
        self.play(field(5010, 0), hit)
        across = field(5140, 1190)
        self.play(hit, across, 1)
        self.assertEqual(self.play(across, field(5220, 1180, scores=(1, 0)), 2), [.24, 0., 0.])
        self.play(field(5100, 1200), field(5220, 1190, scores=(1, 0)), 13)
        self.assertEqual(self.counts["driveGoals"], 1)
        self.assertEqual(self.counts["shots"], 1)

    def test_rebound_into_goal_cancels_save(self):
        incoming = field(-3760, -1600)
        blocked = field(-3800, 1100, touched=(2,))
        self.play(incoming, blocked)
        self.assertFalse(self.counts["saves"])
        self.play(blocked, field(-3700, -1500), 2)
        self.play(field(-3700, -1500), field(-3300, 1200), 5)
        self.assertFalse(self.counts["saves"])

    def test_clean_save_and_opponent_intercept_are_distinct(self):
        blocked = field(-3800, 1100, touched=(2,))
        self.play(field(-3760, -1600), blocked)
        safe = field(-3430, 1080)
        self.assertEqual(self.play(blocked, safe, 5), [0., .32, 0.])
        self.play(safe, field(-3440, -1200, touched=(1,)), 6)
        self.assertEqual(self.counts["saves"], 1)
        self.assertFalse(self.counts["giveaways"])

    def test_contested_contact_breaks_possession_without_blame(self):
        hit = field(900, 1500, touched=(0,))
        self.play(field(850, 0), hit)
        clash = field(2200, 2200, touched=(2, 3))
        self.assertEqual(self.play(field(2150, 1400), clash, 12), [0., 0., 0.])
        self.play(clash, field(3500, 2150), 20)
        self.assertEqual(self.counts, Counter(touches=2, openTouches=2, contestedTouches=1))

    def test_giveaway_penalizes_passer_once_and_never_credits_follow_up(self):
        self.play(field(-1000, 100), field(-950, 1400, touched=(4,)), 5)
        lost = field(-300, -400, touched=(1,), close=(1,))
        self.play(field(-290, 1380), lost, 12, delay=True)
        self.play(lost, field(-320, -400, touched=(1,), close=(1,)), 13, delay=True)
        self.play(field(-550, -390), field(-590, 1200, touched=(2,)), 20, delay=True)
        self.assertEqual(self.credit, [(2, 5, -.12)])
        self.assertEqual(self.counts, Counter(touches=2, openTouches=2, giveaways=1))

    def test_same_car_follow_up_rewards_sustained_control_not_switching_skill(self):
        for key in ("ground_dribble", "catch"):
            for side in (0, 1):
                self.out, self.counts, self.credit = Outcomes(side), Counter(), []
                d = 1-2*side
                self.play(field(-500*d, 0), field(-400*d, 1100*d, touched=(side,)),
                          keys=("ground_dribble", "drive", "shoot"))
                end = field(130*d, 850*d, touched=(side,), close=(side,))
                self.assertEqual(self.play(field(70*d, 1050*d), end, 7, delay=True,
                                           keys=(key, "drive", "shoot")), [0., 0., 0.])
                for t in range(8, 14):
                    prior = end
                    end = field((130+55*(t-7))*d, 850*d, close=(side,))
                    self.play(prior, end, t, delay=True)
                self.assertEqual(self.counts["followUps"], 1)
                self.assertEqual(self.credit[:2], [(0, 0, .055), (0, 7, .045)])
                self.assertAlmostEqual(sum(amount for _, _, amount in self.credit), .11)

    def test_loose_interrupted_or_backward_follow_up_cannot_earn_execution_credit(self):
        for change in (dict(close=()), dict(touched=(1,)), dict(touched=(2,)),
                       dict(scores=(1, 0)), dict(kickoff=True), dict(y=30)):
            self.out, self.counts, self.credit = Outcomes(0), Counter(), []
            self.play(field(-500, 0), field(-400, 1100, touched=(0,)))
            end = field(130, 850, touched=(0,), close=(0,))
            self.play(field(70, 1050), end, 7, delay=True)
            for t in range(8, 15):
                prior = end
                values = dict(y=130+(t-7)*55, vy=850, close=(0,))
                if t == 8 or "y" in change:
                    values.update(change)
                end = field(**values)
                self.play(prior, end, t, delay=True)
            self.assertEqual(self.counts["followUps"], 0)
            self.assertNotIn((0, 7, .045), self.credit)

    def test_loose_opponent_touch_needs_control_or_countershot_from_same_car(self):
        for side in (0, 1):
            for shot in (False, True):
                self.out, self.counts, self.credit = Outcomes(side), Counter(), []
                d = 1-2*side
                rival = 3-side
                self.play(field(-500*d, 0), field(-400*d, 1100*d, touched=(4+side,)))
                last = field(110*d, 50*d, touched=(rival,))
                self.play(field(70*d, 1000*d), last, 7, delay=True)
                self.assertFalse(self.credit)
                for tick in range(8, 14):
                    end = (field(-30*d, -2800*d, touched=(rival,)) if shot else
                           field((110-(tick-7)*30)*d, -450*d, close=(rival,)))
                    self.play(last, end, tick, delay=True)
                    last = end
                self.assertEqual(self.credit, [(2, 0, -.12 if shot else -.06)])
                self.assertEqual(self.counts["delayedGiveaways"], 1)
                self.assertEqual(self.counts["giveaways"], 1)

    def test_unsettled_or_interrupted_deflection_never_penalizes_old_touch(self):
        for update in (dict(touched=(0,)), dict(touched=(1, 3)), dict(touched=(3,)),
                       dict(kickoff=True), dict(scores=(1, 0)), None):
            self.out, self.counts, self.credit = Outcomes(0), Counter(), []
            self.play(field(-500, 0), field(-400, 1100, touched=(4,)), 0)
            loose = field(110, 50, touched=(1,))
            self.play(field(70, 1000), loose, 32, delay=True)
            self.play(field(110, 50, kickoff=bool(update and update.get("kickoff"))),
                      field(120, 50, close=(1,), **(update or {})), 33, delay=True)
            for tick in range(34, 44):
                settled = field(150, 50, close=(1,) if update or tick >= 40 else ())
                self.play(loose, settled, tick, delay=True)
            self.assertEqual(self.counts["delayedGiveaways"], 0)
            self.assertNotIn((2, 0, -.06), self.credit)

    def test_completed_pass_rewards_both_cars_at_the_correct_time(self):
        self.play(field(-1000, 0), field(-920, 1400, touched=(4,)), 8)
        received = field(-100, 850, touched=(2,), close=(2,))
        r = self.play(field(-140, 1380), received, 17, delay=True)
        self.assertEqual(r, [0., .045, 0.])
        self.assertEqual(self.credit, [(2, 8, .055), (2, 8, .065)])
        self.assertEqual(self.counts, Counter(touches=2, openTouches=2, chains=1,
                                             retained=1, teamPlays=1, completedPasses=1))

    def test_only_a_completed_pass_credits_the_receiver_at_release(self):
        setups = []
        def step(before, after, tick):
            self.out.step(before, after, ("drive", "drive", "drive"), tick, self.counts,
                          receive=lambda slot, release: setups.append((slot, release)))
        step(field(-1000, 0), field(-920, 1400, touched=(4,)), 8)
        self.assertEqual(setups, [])
        step(field(-140, 1380), field(-100, 850, touched=(2,), close=(2,)), 17)
        self.assertEqual(setups, [(1, 8)])
        step(field(0, 850), field(80, 1550, touched=(0,)), 19)
        step(field(750, 1400), field(770, 600, touched=(2, 1), close=(2,)), 27)
        self.assertEqual(setups, [(1, 8)])

    def test_redirect_scoring_on_contact_also_credits_passer(self):
        self.play(field(5100, 0, x=-1000), field(5100, 0, x=-920, vx=1400, touched=(0,)))
        goal = field(5220, 2250, touched=(4,), scores=(1, 0))
        r = self.play(field(5100, 0, x=-100, vx=1370), goal, 9, delay=True)
        self.assertEqual(self.credit, [(0, 0, .055), (0, 0, .065), (0, 0, .12)])
        self.assertAlmostEqual(r[2], .24+.045)
        self.assertEqual(self.counts["shots"], 1)
        self.assertEqual(self.counts["createdShots"], 1)
        self.assertEqual(self.counts["driveGoals"], 1)

    def test_established_carry_and_flick_credit_two_different_actions(self):
        first = field(1810, 850, touched=(0,), close=(0,))
        self.play(field(1800, 100), first, 3)
        for n in (5, 7):
            hold = field(1810+(n-3)*57, 850, touched=(0,), close=(0,))
            self.play(first, hold, n, delay=True)
            first = hold
        carry = field(2150, 850, touched=(0,), close=(0,))
        self.play(first, carry, 9, delay=True)
        hit = field(2300, 2300, touched=(0,))
        self.play(carry, hit, 10, delay=True)
        self.assertEqual(self.credit, [(0, 3, .055)])
        self.play(hit, field(2690, 2200), 13, delay=True)
        self.assertEqual(self.credit, [(0, 3, .055), (0, 10, .24), (0, 3, .12)])
        self.assertEqual(self.counts["createdShots"], 1)
        self.assertEqual(self.counts["completedPasses"], 0)

    def test_directed_self_setup_counts_only_after_a_confirmed_shot(self):
        self.out = Outcomes(1)
        self.play(field(-2250, 0, x=-980), field(-2250, 0, x=-900, vx=1200, touched=(3,)), 5)
        hit = field(-2350, -1900, touched=(3,))
        self.play(field(-2250, 0, x=-40, vx=1100), hit, 16, delay=True)
        self.assertFalse(self.credit)
        self.play(hit, field(-2800, -1870), 20, delay=True)
        self.play(hit, field(-5220, -1790, scores=(0, 1)), 40, delay=True)
        self.assertEqual(self.credit, [(1, 16, .24), (1, 5, .055), (1, 5, .12)])
        self.assertEqual(self.counts["createdShots"], 1)
        self.assertEqual(self.counts["shots"], 1)

    def test_settling_a_pass_then_shooting_pays_the_passer_only_once_per_outcome(self):
        self.play(field(2600, 0, x=-1000), field(2600, 0, x=-920, vx=1400, touched=(0,)), 2)
        settle = field(2600, 60, x=-50, vx=1230, touched=(4,), close=(4,))
        self.play(field(2600, 0, x=-100, vx=1320), settle, 11, delay=True)
        shot = field(2730, 2100, touched=(4,))
        self.play(settle, shot, 12, delay=True)
        self.play(shot, field(3150, 2090), 15, delay=True)
        self.assertEqual(self.credit, [(0, 2, .055), (0, 2, .065), (2, 12, .24), (0, 2, .12)])
        self.assertEqual(self.counts["createdShots"], 1)
        self.assertEqual(self.counts["completedPasses"], 1)

    def test_direction_and_release_credit_follow_the_final_cut(self):
        dribble = field(2000, 1100, x=900, touched=(2,), close=(2,))
        self.play(field(1900, 0, x=900), dribble)
        self.play(dribble, field(2100, 0, x=800, vx=-1700, touched=(2,)), 1)
        hit = field(2250, 2000, touched=(4,))
        self.play(field(2100, 0, x=80, vx=-1660), hit, 8, delay=True)
        self.play(hit, field(2640, 1960), 11, delay=True)
        self.assertEqual(self.counts["completedPasses"], 1)
        self.assertEqual(self.counts["createdShots"], 1)
        self.assertIn((1, 1, .12), self.credit)
        self.assertNotIn((1, 0, .12), self.credit)

    def test_wide_redirect_does_not_pay_for_an_uncontrolled_loose_ball(self):
        self.play(field(1700, 0), field(1780, 1000, touched=(4,)), 9)
        loose = field(2650, 2100, touched=(0,))
        self.play(field(2550, 970), loose, 21, delay=True)
        self.play(loose, field(2800, 2040, vx=1700), 22, delay=True)
        self.play(field(3300, 1800, vx=1700), field(3350, 1650, vx=1700), 25, delay=True)
        self.assertFalse(self.credit)
        self.assertEqual(self.counts, Counter(touches=2, openTouches=2))

    def test_expired_pass_cannot_pay_or_access_removed_contact(self):
        self.play(field(2500, 0, x=-1500), field(2500, 0, x=-1450, vx=570, touched=(4,)), 3)
        shot = field(2600, 1700, touched=(2,))
        self.play(field(2500, 0, x=-30, vx=510), shot, 43, delay=True)
        self.play(shot, field(3000, 1670), 47, delay=True)
        self.assertEqual(self.credit, [(1, 43, .24)])
        self.assertEqual(self.counts["createdShots"], 0)

    def test_long_giveaway_that_creates_countershot_costs_more_than_an_interception(self):
        self.play(field(-2200, 0), field(-2100, 1100, touched=(4,)), 5)
        lost = field(-460, -2700, touched=(1,))
        self.play(field(-360, 890), lost, 31, delay=True)
        self.play(lost, field(-830, -2660), 33, delay=True)
        self.assertEqual(self.credit, [(2, 5, -.18)])
        self.assertEqual(self.counts["giveaways"], 1)

    def test_grazing_an_inherited_ball_neither_creates_nor_loses_possession(self):
        self.play(field(1500, 850), field(1550, 860, touched=(0,), close=(0,)))
        self.play(field(1950, 845), field(2000, 840, close=(0,)), 8, delay=True)
        self.play(field(2100, 830), field(2150, 820, touched=(3,), close=(3,)), 11, delay=True)
        self.assertFalse(self.credit)
        self.assertEqual(self.counts, Counter(touches=1, openTouches=1))

    def test_long_direct_goal_does_not_reach_back_to_expired_credit(self):
        self.play(field(-1000, 0), field(-930, 1500, touched=(2,)), 1)
        self.play(field(5150, 1270), field(5220, 1270, scores=(1, 0)), 71, delay=True)
        self.assertEqual(self.counts["shots"], 1)
        self.assertEqual(self.counts["driveGoals"], 1)
        self.assertFalse(self.credit)

    def test_native_own_goal_rewards_only_the_touch_at_contact_or_after_flight(self):
        import RocketSim as rs
        from simulation import Simulation
        for side in (0, 1):
            d = 1-2*side
            for depth in (2600., 5100.):
                with self.subTest(side=side, depth=depth):
                    sim = Simulation(31, 1, reference=True)
                    sim.reset("midfield")
                    sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(0, -d*depth, 93)))
                    sim._cars[side].set_state(rs.CarState(
                        pos=rs.Vec(0, -d*(depth-160), 17), vel=rs.Vec(0, -1550*d, 0),
                        rot_mat=rs.Angle(yaw=-d*pi/2).as_rot_mat()))
                    sim._cars[1-side].set_state(rs.CarState(pos=rs.Vec(3000, 0, 17)))
                    sim._observe()
                    out, counts, credit = Outcomes(side), Counter(), []
                    commands = [Controls(), Controls()]
                    for tick in range(43):
                        before = [sim.neural_frame(i) for i in range(2)]
                        goal = sim.step_neural(*commands, refine=lambda t, f: commands)
                        after = [sim.frame(i) for i in range(2)]
                        r = out.step(before, after, ["defense"], tick, counts,
                                     original=lambda *args: credit.append(args))
                        if goal:
                            break
                        self.assertEqual(r, [0.])
                        self.assertFalse(credit)
                        self.assertFalse(counts["ownGoalTouches"])
                    self.assertTrue(goal)
                    self.assertEqual(tick == 0, depth == 5100.)
                    self.assertEqual(after[side].scores[1-side], 1)
                    self.assertEqual(counts, Counter(touches=1, openTouches=1, ownGoalTouches=1))
                    self.assertEqual(r, [0.] if tick else [-.32])
                    self.assertEqual(credit, [(0, 0, -.32)] if tick else [])

    def test_own_goal_charges_final_cut_not_first_touch_once_within_credit_window(self):
        for elapsed in (42, 43):
            self.out, self.counts, self.credit = Outcomes(1), Counter(), []
            first = field(520., -450., touched=(5,))
            cut = field(580., 1950., touched=(5,))
            self.play(field(530., 0.), first, 10)
            self.play(first, cut, 11, delay=True)
            goal = field(5220., 1600., scores=(1, 0))
            for tick in (11+elapsed, 12+elapsed):
                self.assertEqual(self.play(field(5170., 1610.), goal, tick, delay=True), [0., 0., 0.])
            self.assertEqual(self.credit, [(2, 11, -.32)] if elapsed == 42 else [])
            self.assertEqual(self.counts["ownGoalTouches"], int(elapsed == 42))

    def test_own_goal_excludes_existing_shots_saves_kickoffs_and_ambiguous_impacts(self):
        safe = field(-4740., 0.)
        hit = field(-4780., -1800., touched=(2,))
        goal = field(-5220., -1790., scores=(0, 1))
        for before, after in (
                (field(-4740., -1550.), hit),  # already on target
                (field(-4740., -300.), hit),  # rolling in below the shot speed cutoff
                (field(-4740., -1450.), field(-4780., 1300., touched=(2,))),
                (field(0., 0., kickoff=True), field(-100., -2850., touched=(2,))),
                (safe, field(-4780., -1800., touched=(0, 2))),
                (safe, field(-4780., -1800., touched=(2, 3))),
                (safe, field(-4780., -1800., touched=(2,), x=1800.))):
            self.out, self.counts, self.credit = Outcomes(0), Counter(), []
            self.play(before, after, 3)
            self.play(after, goal, 9, delay=True)
            self.assertFalse(self.counts["ownGoalTouches"])
            self.assertFalse(self.credit)

    def test_intervening_touch_rebound_or_reset_cancels_own_goal_attribution(self):
        hit = field(-2600, -1700, touched=(4,))
        for change in (dict(touched=(1,)), dict(touched=(0,)), dict(touched=(4,)),
                       dict(touched=(0, 3)), dict(vy=400), dict(kickoff=True)):
            self.out, self.counts, self.credit = Outcomes(0), Counter(), []
            self.play(field(-2520., 0.), hit, 1)
            update = field(**{"y": -2730., "vy": -1680., **change})
            self.play(hit, update, 2, delay=True)
            self.play(update, field(-5220., -1550., scores=(0, 1)), 24, delay=True)
            self.assertFalse(self.counts["ownGoalTouches"])
            self.assertFalse(self.credit)

    def test_carry_and_noisy_contacts_cannot_farm_rewards(self):
        prev = field(0, 0)
        for n in range(35):
            hit = field(60*max(n-10, 0), 900 if n > 10 else 0, touched=(0,), close=(0,))
            self.play(prev, hit, n, delay=True)
            if n <= 10:
                self.assertFalse(self.credit)
            prev = hit
        # The first real impulse is at tick 11, after repeated idle contacts.
        self.assertEqual(self.credit, [(0, 11, .055)])
        self.assertEqual(self.counts, Counter(touches=35, openTouches=35, retained=1))

    def test_no_rewards_for_harmless_contacts_or_ambiguous_teammate_pile(self):
        self.play(field(0, 0), field(0, 0, touched=(0,)))
        for n in range(1, 9):
            self.assertEqual(self.play(field(0, 0), field(0, 0, touched=(2*(n%3),)),
                                       n*5), [0., 0., 0.])
        self.play(field(2900, 0), field(2950, 1500, touched=(2, 4)), 55)
        self.play(field(2950, 1500), field(3350, 1490), 60)
        self.assertEqual(self.counts, Counter(touches=11, openTouches=11))
