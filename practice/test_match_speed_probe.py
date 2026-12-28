"""Native RocketSim measurements independent of trained weights or Nexto."""
from collections import Counter
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from arena import Controls
from match_attack_probe import Case
import match_speed_probe as probe
from match_travel import Travel
from simulation import Simulation, rs


class Idle:
    def __init__(self, *_):
        self.seats = [SimpleNamespace(motor=SimpleNamespace(sequence=None))]

    def __call__(self, frames, reset):
        return [Controls() for _ in frames]

    def correct(self, frames, side, commands):
        pass


class SpeedProbeTests(TestCase):
    def test_held_jump_is_not_a_second_impulse(self):
        for release in (False, True):
            sim = Simulation(44, 1)
            sim.reset("midfield")
            car = sim._cars[0]
            car.set_state(rs.CarState(pos=rs.Vec(-2000, 0, 17), vel=rs.Vec(1200, 0, 0)))
            stats, counts = probe.CarStats(car.get_state()), Counter()
            sequence = Travel(0., (2100., 0., 93.), (0., 0., 0.))
            for tick in range(30):
                car.set_controls(rs.CarControls(throttle=1., jump=not release or tick < 8 or tick >= 13,
                                               pitch=-1. if tick >= 13 else 0.))
                sim._arena.step(1)
                stats.observe(car.get_state(), sequence.ball, counts, sequence)
            self.assertEqual(counts["ticks"], 30)
            self.assertEqual(counts["travelLaunches"], 1)
            for key in ("travelImpulses", "dodges", "awayDodges"):
                self.assertEqual(counts[key], int(release), key)

    def test_time_uses_actual_boost_burn_and_excludes_demolitions(self):
        state = rs.CarState(pos=rs.Vec(0., 0., 17.), vel=rs.Vec(2200., 0., 0.),
                            is_supersonic=True, boost=0.)
        counts, tracker = Counter(), probe.CarStats(state)
        tracker.observe(state, (0., 0., 93.), counts)
        state.boost, state.boosting_time = 60., .1
        tracker.observe(state, (0., 0., 93.), counts)
        state.is_demoed = True
        tracker.observe(state, (0., 0., 93.), counts)
        row = probe.summary(counts, False)
        self.assertEqual((row["meanSpeed"], row["meanBoost"]), (2200., 30.))
        self.assertEqual((row["emptyPct"], row["boostingPct"], row["supersonicPct"]), (50., 50., 100.))
        self.assertNotIn("travelImpulses", row)

    def test_both_sides_get_all_120_samples_and_real_pickups(self):
        def place(sim, _):
            sim.reset("midfield")
            sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(0., 0., 93.)))
            for i in range(2):
                pad = next(p for p in sim._arena.get_boost_pads() if p.is_big == bool(i) and p.get_pos().y < -1000)
                x, y, _ = pad.get_pos().as_tuple()
                sim._cars[i].set_state(rs.CarState(pos=rs.Vec(x, y, 17), boost=0.))
            sim._observe()
        with patch.object(probe, "NextoTeam", Idle), patch.object(probe, "reset", place):
            for side in (0, 1):
                us, them = probe.play(Case(1, side, 238, "midfield", 1), Idle())
                self.assertEqual((us["ticks"], them["ticks"]), (120, 120))
                self.assertEqual((us["smallPickups"], them["largePickups"]), (1-side, 1-side))
                self.assertEqual((us["largePickups"], them["smallPickups"]), (side, side))
            with self.assertRaises(ValueError):
                probe.play(Case(1, 0, 238, "kickoff", 1), Idle())

    def test_goal_stops_sampling_inside_a_motor_window(self):
        def place(sim, _):
            sim.reset("midfield")
            sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(0., 5190., 93.),
                                                   vel=rs.Vec(0., 1700., 0.)))
            sim._observe()
        with patch.object(probe, "NextoTeam", Idle), patch.object(probe, "reset", place):
            us, them = probe.play(Case(1, 1, 238, "midfield", 1), Idle())
        self.assertEqual((us["goalsFor"], us["goalsAgainst"]), (0, 1))
        self.assertEqual((them["goalsFor"], them["goalsAgainst"]), (1, 0))
        self.assertEqual(us["ticks"], them["ticks"])
        self.assertTrue(0 < us["ticks"] < 8)
