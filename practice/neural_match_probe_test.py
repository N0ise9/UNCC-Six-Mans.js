from collections import Counter
from dataclasses import replace
from math import pi
from unittest import TestCase
from unittest.mock import patch

import torch

from arena import Car, Controls, Frame
from neural_intercept import Intercept
from neural_match_probe import _Side, _match, _summary, benchmark
from neural_model import Agent, NeuralTeam
from neural_trials import _car
from simulation import Simulation


class MatchProbeTests(TestCase):
    def test_open_play_excludes_kickoff_and_counts_only_ground_steering(self):
        team = _Side(lambda frames, reset: [Controls(steer=1, boost=True)]*len(frames), Counter())
        car = Car(0, 0, (0, -1000, 17), (0, 1100, 0), pi/2, 50)
        frame = Frame(0., car, (), (0, 0, 93), (0, 0, 0))
        kickoff = replace(frame, kickoff=True)
        team([kickoff], True)
        team.observe(kickoff, frame, 4, True)
        self.assertEqual(_summary(team.totals)["openPlay"]["decisions"], 0)
        team([frame, replace(frame, me=replace(car, boost=0, grounded=False)),
              replace(frame, me=replace(car, demolished=True))], False)
        team.observe(frame, frame, 4, True)
        totals = _summary(team.totals)
        self.assertEqual((totals["touches"], totals["kickoffTouches"]), (2, 1))
        self.assertEqual(totals["openPlay"], dict(decisions=2, meanSpeed=1100, meanBoost=25, emptyRate=.5,
                        boostRate=.5, floorDecisions=1, floorSteerRate=1., smallPickups=0, largePickups=0, touches=1,
                        highTouches=0, usefulHighTouches=0, highWindows=0, wonHighWindows=0, usefulHighWindows=0,
                        closestDecisions=1, closestShare=1., landings=0, movingLandings=0))

    def test_closest_counts_each_team_once_ignoring_demolitions_and_splitting_ties(self):
        sides = [_Side(lambda frames, reset: [Controls()]*len(frames), Counter()) for _ in range(2)]
        cars = [Car(i, i % 2, (0, y, 17), (0, 0, 0), 0, 0) for i, y in enumerate((-500, 500, -500, 800))]

        def measure(team_cars, kickoff=False):
            frames = [Frame(0., c, tuple(o for o in team_cars if o != c), (0, 0, 93), (0, 0, 0),
                            kickoff=kickoff) for c in team_cars]
            for team, side in enumerate(sides):
                side(frames[team::2], False)

        measure(cars, kickoff=True)
        measure(cars)  # Two blue and one orange cars tied. Half a point per team.
        measure([replace(c, demolished=True) for c in cars])
        measure([replace(c, demolished=c.team == 0) for c in cars])
        measure([replace(cars[0], pos=(0, 0, 1100)), *cars[1:2],
                 replace(cars[2], demolished=True), cars[3]])  # 3D distance
        measure([cars[0], replace(cars[1], demolished=True), *cars[2:]])
        blue, orange = [_summary(side.totals)["openPlay"] for side in sides]
        self.assertEqual((blue["closestDecisions"], orange["closestDecisions"]), (4, 4))
        self.assertEqual((blue["closestShare"], orange["closestShare"]), (.375, .625))

    def test_open_aerial_windows_close_on_any_contact_timeout_or_reset(self):
        car = Car(2, 1, (0, 950, 17), (0, -980, 0), -pi/2, 5)
        start = Frame(0., car, (), (0, -130, 200), (0, -220, 570))
        hit = Intercept(.82, (0, -310, 456), (0, -200, 50), car)
        air = replace(start, me=replace(car, grounded=False, pos=(0, -320, 390)))
        shot = replace(air, velocity=(0, -1400, 200))
        for case in ("won", "weak", "mate", "timeout", "reset", "rival", "contested", "kickoff"):
            with self.subTest(case=case), patch("neural_match_probe.intercepts", return_value={2: hit}):
                side = _Side(lambda *_: [Controls()], Counter())
                first = replace(start, kickoff=case == "kickoff")
                side([first], True)
                if first.kickoff:
                    side.observe(first, shot, 4, True)
                else:
                    for _ in range(30 if case == "timeout" else 2):
                        side.observe(start, air, 4, False, other_contact=case in ("rival", "contested"))
                        side([air], case == "reset")
                    after = replace(shot, me=replace(shot.me, id=6)) if case == "mate" else shot
                    side.observe(air, air if case == "weak" else after, 4, True)
                result = _summary(side.totals)
                play = result["openPlay"]
                self.assertEqual(result["highTouches"], 1)
                self.assertEqual(play["highTouches"], int(case != "kickoff"))
                self.assertEqual(play["highWindows"], int(case != "kickoff"))
                self.assertEqual(play["wonHighWindows"], int(case in ("won", "weak")))
                self.assertEqual(play["usefulHighWindows"], int(case == "won"))
                self.assertEqual(play["usefulHighTouches"], int(case not in ("weak", "kickoff")))

    def test_flight_landings_require_floor_and_forward_momentum(self):
        side = _Side(lambda *_: [Controls()], Counter())
        car = Car(1, 0, (0, 0, 17), (1200, 0, 0), 0, 50)
        ground = Frame(0., car, (), (0, 100, 93), (0, 0, 0))
        air = replace(ground, me=replace(car, grounded=False, pos=(0, 0, 350)))
        for change in (dict(), dict(yaw=pi), dict(vel=(950, 1200, 0)), dict(vel=(600, 0, 0)),
                       dict(demolished=True), dict(pos=(0, 4090, 130))):
            side([air], False)
            side([air], False)
            side([replace(ground, me=replace(car, **change))], False)
            side([ground], False)
        side([air], False)
        side([ground], True)
        play = _summary(side.totals)["openPlay"]
        self.assertEqual((play["landings"], play["movingLandings"]), (4, 1))

    def test_real_pickup_events_distinguish_partial_topoffs_and_ignore_kickoffs(self):
        sim = Simulation(8, 1, reference=True)
        for kickoff in (True, False):
            sim._begin(kickoff)
            for car, big in zip(sim._cars, (False, True)):
                pad = next(p for p in sim._arena.get_boost_pads() if p.is_big == big)
                car.set_state(_car(*pad.get_pos().as_tuple()[:2], 17, 0, 0, 98))
            sim._observe()
            teams = [_Side(lambda frames, reset: [Controls()], Counter()) for _ in range(2)]
            with patch.object(sim, "reset"):
                _match(sim, 1, "midfield", teams, 1, 300)
            for i, team in enumerate(teams):
                self.assertEqual(sim.frame(i).me.boost, 100)
                self.assertEqual(team.totals["smallPickups"], int(not kickoff and i == 0))
                self.assertEqual(team.totals["largePickups"], int(not kickoff and i == 1))

    def test_lan_option_applies_only_to_candidate_and_preserves_sent_inputs(self):
        def idle():
            return lambda frames, reset: [Controls()]*len(frames)
        test = dict(sizes=(3,), pairs=1, seconds=3)
        normal, = benchmark(idle, idle, **test)
        live, = benchmark(idle, idle, lan_kickoff=True, **test)
        self.assertEqual(normal["candidate"]["kickoffTouches"], 0)
        self.assertEqual(live["candidate"]["kickoffTouches"], 2)
        self.assertEqual(live["opponent"]["kickoffTouches"], 0)
        sim = Simulation(22, 2)
        sim.reset("kickoff")
        side = _Side(NeuralTeam(Agent()), Counter(), lan_kickoff=True)
        frames = [sim.neural_frame(i) for i in (0, 2)]
        sent = side(frames, True)
        self.assertEqual(sum(a.boost for a in sent), 1)
        self.assertEqual([side.policy.history[f.me.id][-1] for f in frames], sent)

    def test_paired_starts_and_fresh_histories(self):
        starts = [[], []]

        def team(player):
            def create():
                first = True

                def step(frames, reset):
                    nonlocal first
                    if first:
                        self.assertTrue(reset)
                        self.assertEqual(frames[0].time, 0.)
                        starts[player].append([(f.me.team, f.me.pos, f.me.vel, f.ball, f.velocity) for f in frames])
                        first = False
                    return [Controls()] * len(frames)
                return step
            return create

        row, = benchmark(team(0), team(1), sizes=(3,), pairs=4, seconds=1)
        self.assertEqual(row["games"], 8)
        self.assertEqual(row["pairDraws"], 4)
        self.assertEqual(row["candidate"], row["opponent"])
        self.assertEqual(len(starts[0]), 8)
        for index, start in enumerate(starts[0]):
            self.assertEqual(start[0][0], index % 2)
            self.assertEqual(start, starts[1][index ^ 1])

    def test_stable_pickups_require_verified_ties_only_when_requested(self):
        def idle():
            return lambda frames, reset: [Controls()] * len(frames)

        options = dict(sizes=(3,), pairs=2, seconds=1)
        row, = benchmark(idle, idle, **options, stable_pickups=True)
        self.assertEqual(row["candidate"], row["opponent"])
        self.assertEqual(row["candidate"]["openPlay"]["closestShare"], .5)
        with patch("simulation._pickup_order", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "pickup order"):
                benchmark(idle, idle, **options, stable_pickups=True)
            benchmark(idle, idle, **options)

    def test_score_always_belongs_to_the_candidate_even_after_swapping_teams(self):
        scores = [(3, 0), (1, 2), (0, 1), (0, 0), (0, 2), (0, 2)]
        with patch("neural_match_probe._match", side_effect=scores):
            row, = benchmark(object, object, sizes=(2,), pairs=3, seconds=5)
        self.assertEqual((row["goalsFor"], row["goalsAgainst"]), (7, 4))
        self.assertEqual((row["wins"], row["draws"], row["losses"]), (3, 1, 2))
        self.assertEqual((row["pairWins"], row["pairDraws"], row["pairLosses"]), (1, 1, 1))

    def test_short_trial_with_a_full_clock_preserves_duration_and_remaining_time(self):
        histories = []

        def create():
            times = []
            histories.append(times)

            def step(frames, reset):
                times.append(frames[0].remaining)
                return [Controls()]
            return step

        benchmark(create, create, sizes=(1,), pairs=1, seconds=2, clock=300)
        self.assertEqual(len(histories), 4)
        for values in histories:
            self.assertEqual(values, [(300*60 - 4*t)/60 for t in range(30)])
        with self.assertRaises(ValueError):
            benchmark(create, create, seconds=3, clock=2)

    def test_useful_touches_require_unambiguous_contact_and_impulse(self):
        counts = Counter()
        team = _Side(None, counts)
        car = Car(1, 1, (0, -2300, 345), (0, -970, 0), -pi/2, 40, grounded=False)
        frame = Frame(0., car, (), (0, -2500, 345), (0, 0, 0))
        shot = replace(frame, velocity=(0, -2300, 0))
        team.observe(frame, shot, 4, False)
        self.assertEqual(counts["touches"], 0)
        team.observe(shot, shot, 4, True)
        self.assertEqual(counts["useful"], 0)
        team.observe(frame, shot, 4, True)
        self.assertEqual((counts["touches"], counts["highTouches"], counts["useful"], counts["shots"]), (2, 2, 1, 1))

    def test_model_and_rng_unchanged_by_cpu_probe(self):
        model = Agent().train()
        weights = {k: v.clone() for k, v in model.state_dict().items()}
        rng = torch.get_rng_state()
        row, = benchmark(model, weights, sizes=(1,), pairs=1, seconds=1)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(model.training)
        self.assertTrue(all(torch.equal(weights[k], v) for k, v in model.state_dict().items()))
        self.assertEqual(row["candidate"], row["opponent"])
