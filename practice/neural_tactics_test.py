"""Reproducible starts and action sequences for the tactical drills."""
from dataclasses import replace
from random import Random
import unittest

from RocketSim import Vec

from arena import Controls
from drill_audit import EXTENDED, probe
from neural_joint import Pass
from neural_tactics import SKILLS, _steer, demonstration, joint_controls, reset
from simulation import Simulation


def example(skill, drill, tick, frame):
    me = frame.me
    aim = _steer(me, *frame.ball[:2])
    if skill == "boost_steal":
        return Controls(1., _steer(me, *drill.pad))
    if skill == "small_pads":
        return Controls(1., _steer(me, 0., me.pos[1] + me.direction * 700))
    if skill == "low_boost_save":
        return Controls(1., _steer(me, frame.ball[0], me.pos[1] + me.direction * 400))
    if skill == "challenge":
        return Controls(1., aim, jump=8 <= tick <= 10)
    if skill == "fake_challenge":
        braking = drill.cue is not None and drill.other is None
        return Controls(-1. if braking else 1., jump=11 <= tick <= 13)
    if skill == "squishy_save":
        turn = me.direction if frame.ball[0] > me.pos[0] else -me.direction
        return Controls(1., steer=turn if tick < 2 else 0, jump=2 <= tick <= 4)
    if skill == "backboard_clear":
        turn = -me.direction if frame.ball[0] > me.pos[0] else me.direction
        return Controls(1., steer=turn if tick < 2 else 0, jump=3 <= tick <= 5, boost=True)
    if skill == "air_bump":
        if not tick:
            drill.plan = demonstration(skill, frame, Random(5))
        return drill.plan[tick] if tick < len(drill.plan) else Controls()
    if skill == "pass_play":
        return Controls(1., aim if drill.first is None else 0., boost=drill.size == 1 and drill.first is not None)
    return Controls(1., aim)


class TacticalTests(unittest.TestCase):
    def play(self, sim, skill, slot, level=0., driver=None, remove_rival=False):
        size = len(sim._cars) // 2
        drill = reset(sim, size, slot, skill, Random(5), level)
        if remove_rival:
            rival = sim._cars[slot ^ 1]
            state = rival.get_state()
            state.pos = Vec(-2500, 2500, 17)
            rival.set_state(state)
            sim._observe()
        total = 0.
        for tick in range(90):
            before = sim.frame(slot)
            controls = [Controls()] * (size * 2)
            controls[slot] = driver(tick) if driver else example(skill, drill, tick, before)
            ours = controls[slot % 2::2]
            drill.override(sim, controls, tick)
            self.assertEqual(controls[slot % 2::2], ours)
            done = sim.step_neural(*controls) or tick == 89
            after = sim.frame(slot)
            reward, success = drill.step(sim, before, after, controls[slot], done)
            total += reward
            if done or success or drill.failed:
                self.assertEqual(drill.step(sim, before, after, controls[slot], True), (0., success))
                break
        self.assertLessEqual(total, 1.100001)
        self.assertEqual(total > 0., success)
        return drill

    def test_real_physics_successes(self):
        for skill in SKILLS:
            for slot in (0, 1):
                with self.subTest(skill=skill, slot=slot):
                    drill = self.play(Simulation(17), skill, slot)
                    self.assertTrue(drill.success)
                    if skill == "pass_play":
                        self.assertTrue(drill.rebound)

    def test_old_single_hit_bump_no_longer_counts(self):
        for slot in (0, 1):
            old = lambda i: Controls(1., jump=3 <= i <= 4, boost=i < 16)
            self.assertFalse(self.play(Simulation(17), "air_bump", slot, driver=old).success)

    def test_connected_team_passes(self):
        for size in (2, 3):
            sim = Simulation(17, size)
            for slot in range(2 * size):
                with self.subTest(size=size, slot=slot):
                    result = self.play(sim, "pass_play", slot)
                    self.assertTrue(result.success)
                    self.assertTrue(sim.frame((slot + 2) % (2 * size)).touched)

    def test_pass_stays_with_the_outlet_when_cover_moves_closer(self):
        sim = Simulation(17, 3)
        for joint in (False, True):
            for slot in (0, 1):
                drill = reset(sim, 3, slot, "pass_play", Random(5), .5, joint=joint)
                start = sim.frame(slot)
                d = start.me.direction
                # Both teammates enter the passing lane. Only the
                # designated receiver can complete the exercise.
                others = tuple(replace(c, pos=(0, (1250 if c.id == drill.receiver_id else 700)*d, 17))
                               if c.team == start.me.team else c for c in start.others)
                cover = next(c for c in others if c.team == start.me.team and c.id != drill.receiver_id)
                hit = replace(start, others=others, time=.5, ball=(0, 0, 93), velocity=(0, d*1400, 0), touched=True)
                drill.turned = True
                drill._pass(start, hit, set(), Controls(1.))
                self.assertEqual(drill.receivers, {drill.receiver_id})
                drill.responded.add(cover.id)
                wrong = replace(hit, time=1., ball=(0, d*700, 93), touched=False)
                self.assertLess(drill._pass(hit, wrong, {cover.id}, Controls()), 1.)
                self.assertTrue(drill.failed)
                # Guidance must not silently change the assignment either.
                blocked = replace(start, others=tuple(replace(c, demolished=c.id == drill.receiver_id)
                                                       for c in others))
                if joint:
                    command = joint_controls(Pass(drill), slot, 0, blocked)
                else:
                    command = demonstration("pass_play", start, Random(0))[0](blocked)
                self.assertEqual(command, Controls())

    def test_academy_needs_forward_possession_after_the_named_runner_touches(self):
        sim = Simulation(17, 3)
        for slot in (0, 1):
            for fault in ("back", "loose", "interception", "retouch", "slow", "late", None):
                with self.subTest(slot=slot, fault=fault):
                    drill = reset(sim, 3, slot, "pass_play", Random(5), .5, academy=True)
                    start = sim.frame(slot)
                    d, receiver = start.me.direction, drill.receiver_id
                    cars = tuple(replace(c, pos=(0, d*800, 17), vel=(0, d*500, 0))
                                 if c.id == receiver else c for c in start.others)
                    hit = replace(start, others=cars, time=.5, ball=(0, 0, 93), velocity=(0, d*1400, 0),
                                  touched=True)
                    drill.turned = True
                    drill._pass(start, hit, set(), Controls(1.))
                    self.assertEqual(drill.receivers, {receiver})
                    catch = replace(hit, time=3.6 if fault == "late" else 1., touched=False, ball=(0, d*750, 93),
                                    velocity=(0, d*(-1100 if fault == "back" else 500), 0))
                    self.assertLess(drill._pass(hit, catch, {receiver}, Controls()), 1.)
                    prev = catch
                    for tick in range(1, 5):
                        if drill.failed:
                            break
                        y = 750 + tick*(15 if fault == "slow" else 30)
                        after = replace(catch, time=1.+tick/15, touched=fault == "retouch",
                                        ball=(500 if fault == "loose" else 0, d*y, 93),
                                        velocity=(0, d*(225 if fault == "slow" else 450), 0))
                        hits = {sim.frame(drill.rival).me.id} if fault == "interception" else set()
                        value = drill._pass(prev, after, hits, Controls())
                        self.assertEqual(value == 1., tick == 4 and fault is None)
                        prev = after
                    self.assertEqual(drill.failed, fault is not None)
                    self.assertEqual(bool(drill.pass_failure), drill.failed)

    def test_lost_challenge_cannot_win_from_a_later_rebound(self):
        sim = Simulation(17)
        task = reset(sim, 1, 0, "challenge", Random(5), 0.)
        start = sim.frame(0)
        car = replace(start.me, pos=(0, -140, 17))
        rival = replace(start.others[0], pos=(0, 140, 17))
        contest = replace(start, time=.8, touched=True, me=car, ball=(0, 0, 93), velocity=(0, -450, 0))
        task.turned = True
        self.assertLess(task._defend(start, contest, rival, {rival.id}, Controls()), 1.)
        bounce = replace(contest, time=.8+1/15, touched=False, velocity=(0, 450, 0))
        self.assertLess(task._defend(contest, bounce, rival, set(), Controls()), 1.)
        self.assertEqual(task._defend(contest, replace(bounce, touched=True), rival, set(), Controls()), 1.)

    def test_academy_proposals_survive_live_partners_and_quantized_controls(self):
        from academy_episode import episode
        for skill, minimum in (("joint_pass", 5), ("pass_play", 2), ("air_bump", 2)):
            with self.subTest(skill=skill):
                rows = [episode(skill, 2 + seed % 2 if skill == "joint_pass" else 1 + seed % 3,
                                seed, .18) for seed in range(35, 44)]
                # A release, aerial shot or receiver touch alone earns no win.
                self.assertGreaterEqual(sum(r["success"] and r["error"] <= 15. for r in rows), minimum)

    def test_fake_challenge_returns_the_heavy_touch_after_retreating(self):
        from academy_episode import episode
        rows = [episode("fake_challenge", seed % 3 + 1, seed, .85) for seed in range(35, 41)]
        self.assertTrue(all(r["success"] and r["error"] < 4. for r in rows))

    def test_tactical_alternates_correct_the_pickup_or_clearance_line(self):
        from academy_episode import episode
        for skill in ("small_pads", "boost_steal", "low_boost_save", "corner_clear"):
            with self.subTest(skill=skill):
                rows = [episode(skill, 2, 3, .8, variant=i) for i in range(3)]
                self.assertTrue(rows[0]["success"])
                corrected = [row for row in rows[1:] if row["success"]]
                self.assertTrue(any(r["error"] < rows[0]["error"] for r in corrected))

    def test_small_pad_route_starts_at_the_first_pad_in_both_directions(self):
        for slot in (0, 1):
            sim = Simulation(7)
            for level, required in ((0., 2), (.6, 3)):
                drill = self.play(sim, "small_pads", slot, level)
                self.assertTrue(drill.success)
                self.assertEqual(drill.route, [-2816, -1024, 1024][:required])

    def test_small_pad_route_is_precise_on_varied_entries_and_both_teams(self):
        from academy_metrics import Precision
        from neural_variation import vary
        sim = Simulation(10, 3)
        for slot in (4, 5):
            starts = set()
            for seed in range(6):
                sim.fresh_cars()
                level = seed / 5
                drill = reset(sim, 3, slot, "small_pads", Random(seed), level)
                vary(sim, slot, "small_pads", Random(seed + 127), drill)
                before = sim.neural_frame(slot)
                starts.add(drill.route[0])
                self.assertLess(before.me.boost, 8)
                self.assertGreater(abs(before.me.pos[0]), 230)
                metric = Precision("small_pads", before)
                for action in demonstration("small_pads", before, Random(seed)):
                    commands = [Controls()] * 6
                    commands[slot] = action(before)
                    done = sim.step_neural(*commands)
                    after = sim.neural_frame(slot)
                    metric.observe(before, after, commands[slot])
                    _, success = drill.step(sim, before, after, commands[slot], done)
                    if success or drill.failed:
                        break
                    before = after
                self.assertTrue(success)
                self.assertEqual(drill.collected, 3 if level > .5 else 2)
                self.assertLessEqual(metric.error(), 2.)
                self.assertGreaterEqual(after.me.boost, 6 + 12 * len(drill.route) - .01)
            self.assertEqual(starts, {-2816, -1024})

    def test_small_pad_rejects_unearned_pickups(self):
        sim = Simulation(50)
        for fault in ("no turn", "airborne", "backwards", "shove", "large", "skipped"):
            with self.subTest(fault=fault):
                drill = reset(sim, 1, 0, "small_pads", Random(5), .75)
                frame, rival = sim.frame(0), sim.frame(1).me
                me = frame.me
                drill.turned = fault != "no turn"
                if fault == "airborne":
                    me = replace(me, grounded=False)
                if fault == "backwards":
                    me = replace(me, vel=(0, -700, 0))
                if fault == "shove":
                    drill.bumps.add((rival.id, me.id))
                drill.pickups.add((me.id, fault == "large", 0., drill.route[int(fault == "skipped")]))
                self.assertEqual(drill._pads(me, rival, frame), 0.)
                self.assertTrue(drill.failed)

    def test_unresponsive_and_uncontested_starts_do_not_count(self):
        sim = Simulation(7)
        for skill in SKILLS:
            for level in (0., .5, 1.):
                for fixed in (Controls(), Controls(1.), Controls(1., boost=True),
                              Controls(1., jump=True), Controls(1., jump=True, boost=True)):
                    with self.subTest(skill=skill, level=level, controls=fixed):
                        self.assertFalse(self.play(sim, skill, 1, level, lambda tick: fixed).success)
        for steer in (-1., 1.):
            for skill in ("boost_steal", "challenge", "small_pads"):
                with self.subTest(skill=skill, steer=steer):
                    def wiggle(tick):
                        return Controls(1., steer if tick % 2 else -steer)
                    self.assertFalse(self.play(sim, skill, 1, driver=wiggle).success)
        for skill in ("boost_steal", "challenge", "fake_challenge", "air_bump"):
            with self.subTest(skill=skill):
                self.assertFalse(self.play(sim, skill, 0, remove_rival=True).success)

    def test_blind_opening_inputs_miss_the_shot_line_pad_or_clear(self):
        tap = lambda i: Controls(1., steer=1. if i < 2 else 0., boost=True)
        jump = lambda i: Controls(jump=i == 0)
        flip = lambda i: Controls(1., boost=True, jump=4 <= i < 7 or i >= 8, pitch=-1. if i >= 8 else 0.)
        drift = lambda i: Controls(1., steer=-1, boost=True, handbrake=True)
        for name, command in (("squishy_save", jump), ("backboard_clear", flip),
                              ("boost_steal", tap), ("corner_clear", tap), ("corner_clear", drift)):
            for slot in (0, 1):
                for level in (0., .5, 1.):
                    with self.subTest(name=name, slot=slot, level=level):
                        self.assertFalse(self.play(Simulation(17), name, slot, level, command).success)

    def test_feedback_examples_remain_learnable_at_each_difficulty(self):
        for name in ("squishy_save", "backboard_clear", "boost_steal", "corner_clear", "low_boost_save"):
            for level in (0., .5, 1.):
                with self.subTest(name=name, level=level):
                    sim = Simulation(17)
                    for seed in range(24):
                        sim.fresh_cars()
                        rng = Random(seed)
                        drill = reset(sim, 1, 0, name, rng, level)
                        proposal = demonstration(name, sim.frame(0), rng)
                        for tick, action in enumerate(proposal):
                            before = sim.frame(0)
                            commands = [action(before), Controls()]
                            drill.override(sim, commands, tick)
                            done = sim.step_neural(*commands)
                            after = sim.frame(0)
                            drill.step(sim, before, after, commands[0], done or tick + 1 == len(proposal))
                            if drill.success or drill.failed:
                                break
                        if drill.success:
                            if name == "corner_clear":
                                self.assertGreaterEqual(after.time - drill.first, .33)
                            break
                    self.assertTrue(drill.success)

    def test_varied_starts_do_not_credit_a_shove_onto_a_pad_or_an_uncontrolled_spin(self):
        def drift(tick):
            return Controls(1., steer=-1, boost=True, handbrake=True)

        def tap(tick):
            return Controls(1., steer=1. if tick < 2 else 0., boost=True)

        self.assertFalse(probe("boost_steal", 1, 42, 1., tap))
        self.assertFalse(probe("boost_steal", 1, 23, 0., drift))
        self.assertFalse(probe("corner_clear", 1, 7, 1., drift))
        self.assertFalse(probe("low_boost_save", 1, 1, 0., tap))
        self.assertFalse(probe("low_boost_save", 1, 1, .5, EXTENDED["turn"]))


if __name__ == "__main__":
    unittest.main()
