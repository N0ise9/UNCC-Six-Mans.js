"""The same retry is reproducible, but fresh opponents and pressure vary."""
from dataclasses import replace
from math import dist, hypot
from random import Random
from unittest import TestCase
from unittest.mock import patch

from arena import Controls, Frame
from controller import Controller
from neural_drills import MODULES, start
from neural_tactics import reset as tactical
from neural_trials import CoreAttempt, SKILLS, reset_skill
from neural_variation import vary
from simulation import Simulation


def place(sim, name, slot, size, seed):
    if name in SKILLS:
        reset_skill(sim, size, slot, name, Random(seed), .35)
    else:
        return start(name, {}, sim, size, slot, Random(seed), difficulty=.35)


class PracticeVariationTests(TestCase):
    def test_speed_spacing_changes_only_approaching_rivals_depth_on_both_teams(self):
        self._check_spacing("speed")

    def test_boost_spacing_preserves_lanes_fuel_and_pad_clearance(self):
        self._check_spacing("boost")

    def test_ground_shooting_keeps_approach_and_changes_only_early_rivals(self):
        self._check_spacing("ground")

    def test_pathing_spacing_keeps_lanes_teams_and_pad_clearance_at_both_ends(self):
        self._check_spacing("pathing")

    def test_powerslide_spacing_keeps_lanes_teams_and_pad_clearance_at_both_ends(self):
        self._check_spacing("powerslide")

    def _check_spacing(self, name):
        sim = Simulation(89, 3)
        for team in (0, 1):
            slot = 4 + team

            def sample(seed):
                if name == "ground":
                    reset_skill(sim, 3, slot, name, Random(seed), 1.)
                    drill = None
                else:
                    drill = start(name, {}, sim, 3, slot, Random(seed), difficulty=1.)
                vary(sim, slot, name, Random(seed ^ 392081), drill)
                return [sim.frame(i).me for i in range(6)]

            changed = unchanged = 0
            for seed in range(12):
                with patch(f"neural_variation._{name}_race"):
                    original = sample(seed)
                revised = sample(seed)
                self.assertEqual(sample(seed), revised)
                for i, (a, b) in enumerate(zip(original, revised, strict=True)):
                    if a == b:
                        unchanged += i % 2 != team
                        continue
                    changed += 1
                    self.assertNotEqual(i % 2, team)
                    self.assertGreater(abs(b.pos[1]), abs(a.pos[1]))
                    # RocketSim converts game units to native metres on set_state.
                    self.assertAlmostEqual(a.pos[0], b.pos[0], delta=.001)
                    self.assertEqual(a.pos[2], b.pos[2])
                    self.assertLess(dist(a.vel, b.vel), .001)
                    self.assertEqual(a.boost, b.boost)
                    self.assertAlmostEqual(a.yaw, b.yaw, places=5)
                    self.assertLessEqual(abs(b.pos[1]), 4650)
                    self.assertLessEqual(abs(b.pos[0]) + abs(b.pos[1]), 7350)
                    for pad in sim._arena.get_boost_pads():
                        self.assertGreaterEqual(dist(pad.get_pos().as_tuple()[:2], b.pos[:2]), 229.99)
            self.assertTrue(changed and unchanged)

    def test_ground_shot_has_room_for_the_cut_but_a_late_attack_is_still_blocked(self):
        def race(boost):
            sim = Simulation(364, 1)
            reset_skill(sim, 1, 0, "ground", Random(5), 1.)
            vary(sim, 0, "ground", Random(5 ^ 392081))
            shooter, challenger = Controller(), Controller()
            attempt = CoreAttempt("ground", sim.neural_frame(0))
            for _ in range(46):
                frame = sim.frame(0)
                hit = shooter.drive(frame, "strike")
                hit = replace(hit, boost=boost and hit.boost and hypot(*frame.me.vel[:2]) < 1580.)
                sim.step_neural(hit, challenger.drive(sim.frame(1), "challenge"))
                attempt.observe(sim, 0, hit)
                if attempt.closed:
                    return attempt.success, sim.frame(0).touched, sim.frame(1).touched
            self.fail("No contact")

        with patch("neural_variation._ground_race"):
            self.assertEqual(race(True), (False, False, True))
        self.assertEqual(race(True), (True, True, False))
        self.assertEqual(race(False), (False, False, True))

    def test_pathing_race_is_winnable_but_still_punishes_a_slow_approach(self):
        # A fast crossing ball reaches a challenging wing player well before
        # the boosted learner can arrive in the original high-pressure setup.
        def race(boost):
            sim = Simulation(89, 2)
            drill = start("pathing", {}, sim, 2, 0, Random(5), difficulty=1.)
            vary(sim, 0, "pathing", Random(5 ^ 392081), drill)
            before = sim.frame(0)
            rivals = {i: Controller() for i in (1, 3)}
            for drive in MODULES["pathing"].demonstration("pathing", before, Random(5)):
                command = drive(before)
                if not boost:
                    command = Controls(throttle=1, steer=command.steer)
                controls = [command, Controls(), Controls(), Controls()]
                for i, driver in rivals.items():
                    controls[i] = driver.drive(sim.frame(i), "challenge")
                done = sim.step_neural(*controls)
                after = sim.frame(0)
                _, passed = drill.step(sim, before, after, command, done)
                if done or drill.finished:
                    return passed, any(sim.frame(i).touched for i in rivals)
                before = after
            self.fail("The race did not produce a first touch")

        with patch("neural_variation._pathing_race"):
            self.assertEqual(race(True), (False, True))
        self.assertEqual(race(True), (True, False))
        self.assertEqual(race(False), (False, True))

    def test_powerslide_needs_a_fast_clean_turn_even_with_room_to_pivot(self):
        sim = Simulation(9876, 1)

        def race(boost=True, brake=None):
            sim.fresh_cars()
            drill = start("powerslide", {}, sim, 1, 0, Random(0), difficulty=1.)
            vary(sim, 0, "powerslide", Random(392081), drill)
            before = sim.frame(0)
            opponent = Controller()
            plan = MODULES["powerslide"].demonstration("powerslide", before, Random(0))
            for i, action in enumerate(plan):
                command = action(before)
                if not boost:
                    command = replace(command, boost=False)
                if brake is not None:
                    command = replace(command, handbrake=i in brake)
                done = sim.step_neural(command, opponent.drive(sim.frame(1), "challenge"))
                after = sim.frame(0)
                _, passed = drill.step(sim, before, after, command, done)
                if done or drill.finished:
                    return passed, sim.frame(1).touched
                before = after
            self.fail("Missing first touch")

        with patch("neural_variation._powerslide_race"):
            self.assertEqual(race(), (False, True))
        self.assertEqual(race(), (True, False))
        self.assertEqual(race(boost=False), (False, True))
        self.assertFalse(race(brake=())[0])
        self.assertFalse(race(brake=(0, 6))[0])

    def test_every_mode_and_exercise_keeps_its_initial_contact_and_task(self):
        for size in (1, 2, 3):
            sim = Simulation(167, size)
            for name in (*SKILLS, *MODULES):
                for team in (0, 1):
                    with self.subTest(size=size, name=name, team=team):
                        slot = 2 * (size-1) + team
                        drill = place(sim, name, slot, size, 18+team)
                        before = sim.frame(slot)
                        vary(sim, slot, name, Random(923+team), drill)
                        after = sim.frame(slot)
                        if name == "kickoff":
                            self.assertEqual(before, after)
                            continue
                        self.assertNotEqual(before, after)
                        self.assertEqual(before.ball, after.ball)
                        self.assertEqual(before.velocity, after.velocity)
                        # RocketSim converts native metres back to game units.
                        self.assertLess(dist(before.me.pos, after.me.pos), .001)
                        self.assertAlmostEqual(hypot(*before.me.vel), hypot(*after.me.vel), delta=.01)
                        self.assertFalse(after.touched)
                        self.assertFalse(any(after.scores))
                        if drill and isinstance(getattr(drill.task, "start", None), Frame):
                            self.assertEqual(drill.task.start, after)
                        if before.me.boost <= 20 or name == "boost":
                            self.assertEqual(before.me.boost, after.me.boost)
                        if size > 1:
                            self.assertNotEqual(before.others, after.others)
                        for old, car in zip(before.others, after.others, strict=True):
                            if old == car:
                                continue
                            x, y, _ = car.pos
                            self.assertLessEqual(abs(x), 3520)
                            self.assertLessEqual(abs(y), 4650)
                            self.assertLessEqual(abs(x)+abs(y), 7350)
                            self.assertGreaterEqual(dist(car.pos[:2], after.ball[:2]), 1149.9)
                            for other in (after.me, *after.others):
                                if car.id != other.id:
                                    self.assertGreater(dist(car.pos, other.pos), 699.9)

    def test_different_pressure_preserves_the_key_players_and_retries_match(self):
        sim = Simulation(719, 3)
        for name in ("demo", "avoid_demo", "reaction", "boost_steal", "fake", "placement",
                     "direction", "challenge", "fake_challenge", "pass_play", "air_bump", "joint_pass"):
            with self.subTest(name=name):
                result = []
                for seed in (7, 16, 7):
                    if name == "joint_pass":
                        drill = tactical(sim, 3, 3, "pass_play", Random(287), .5, joint=True)
                        protected = (drill.outlet, drill.rival)
                    else:
                        drill = place(sim, name, 3, 3, 287)
                        protected = (5,) if name == "pass_play" else (
                            0 if name in ("placement", "direction") else 2,)
                    originals = [sim.frame(i).me for i in protected]
                    vary(sim, 3, name, Random(seed), drill)
                    self.assertEqual(originals, [sim.frame(i).me for i in protected])
                    result.append(sim.frame(3))
                self.assertEqual(result[0], result[2])
                self.assertNotEqual(result[0].others, result[1].others)

    def test_no_idle_or_straight_drive_completion(self):
        sim = Simulation(17, 1)
        for name in MODULES:
            drill = place(sim, name, 0, 1, 21)
            vary(sim, 0, name, Random(2500), drill)
            for tick in range(90):
                before = sim.frame(0)
                controls = [Controls(), Controls()]
                if drill.override:
                    drill.override(sim, controls, tick)
                done = sim.step_neural(*controls) or tick == 89
                self.assertEqual(drill.step(sim, before, sim.frame(0), controls[0], done), (0., False), name)
                if done or drill.finished:
                    break
        for name in ("ground", "boost", "speed", "pathing", "powerslide", "car_control",
                     "small_pads", "boost_steal", "direction", "placement"):
            for boost in (False, True):
                drill = place(sim, name, 0, 1, 45)
                vary(sim, 0, name, Random(16), drill)
                trial = CoreAttempt(name, sim.frame(0)) if drill is None else None
                for tick in range(90):
                    before = sim.frame(0)
                    controls = [Controls(1., boost=boost), Controls()]
                    if drill and drill.override:
                        drill.override(sim, controls, tick)
                    done = sim.step_neural(*controls) or tick == 89
                    if trial:
                        success = trial.step(sim.frame(0), controls[0], sim.frame(1).touched)
                    else:
                        _, success = drill.step(sim, before, sim.frame(0), controls[0], done)
                    self.assertFalse(success, name)
                    if done or (trial.closed if trial else drill.finished):
                        break
