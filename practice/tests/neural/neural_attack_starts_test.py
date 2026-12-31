"""Replay and generated attacking starts in the real training simulator."""
from itertools import product
from math import dist, sqrt
from random import Random
from unittest import TestCase
from unittest.mock import patch

from arena import Controls
import neural_attack_starts as starts
from neural_buildup import TEAM_STARTS
from neural_passing import options
from neural_play import Arena
from neural_pro_replay import Case


def scene(size, team, source="elite"):
    d = 1 - 2 * team

    def car(x, y, sign, speed=0):
        return dict(p=[x, d*y, 17], v=[0, d*sign*speed, 0],
                    q=[0., 0., d*sign*sqrt(.5), sqrt(.5)], omega=[0, 0, 0], boost=55.)

    cars = [None] * (size * 2)
    cars[team::2] = [car(-2200 + 1200*i, -2500, 1) for i in range(size-1)] + [car(520, 250, 1, 340)]
    cars[1-team::2] = [car(150 + 1200*i, 3150, -1) for i in range(size)]
    return dict(source=source, ball=[520, d*900, 95], ballVelocity=[0, d*200, 0],
                ballSpin=[-2*d, 0, 0], cars=cars)


def field_for(size, team, seed=3):
    field = Arena(size, Random(99), "situations")
    field.rng.seed(seed)
    field.slot = field.team = team
    return field


class AttackStartTests(TestCase):
    def test_learner_side_can_win_the_replay_ball_from_any_seat(self):
        for size, team in product((1, 2, 3), (0, 1)):
            with self.subTest(size=size, team=team):
                field = field_for(size, 1-team)
                row = scene(size, team)
                self.assertEqual(starts.start(field, [row], (), {}), "replay")
                self.assertEqual((field.slot, field.team), (team, team))
                lead = 2*(size-1) + team
                sim = field.sim
                frame = sim.neural_frame(lead)
                self.assertEqual(frame.ball, tuple(row["ball"]))
                self.assertEqual(frame.velocity, tuple(row["ballVelocity"]))
                self.assertEqual(frame.spin, tuple(row["ballSpin"]))
                self.assertFalse(frame.kickoff or frame.touched or any(frame.scores))
                for i, car in enumerate(row["cars"]):
                    self.assertEqual(sim.frame(i).me.pos, tuple(car["p"]))
                actions = [Controls()] * (2*size)
                actions[lead] = Controls(1., boost=True)
                for _ in range(18):
                    self.assertFalse(sim.step_neural(*actions))
                    if sim.frame(lead).touched:
                        break
                self.assertTrue(sim.frame(lead).touched)
                self.assertGreater(sim.frame(lead).velocity[1] * frame.me.direction, 1200)

    def test_sources_mix_and_recorded_case_slot_does_not_determine_attacker(self):
        field = field_for(3, 0, 124)
        ordinary = scene(3, 0)
        pro = Case(scene(3, 1, "pro"), 2, "recovery", (0, 4000))
        seen = set()
        for _ in range(32):
            source = starts.start(field, [ordinary], {"recovery": (pro,)}, {})
            if source == "replay":
                row = (ordinary, pro.scene)[field.team]
                self.assertEqual(field.sim.frame(field.slot).ball, tuple(row["ball"]))
                seen.add(row["source"])
            else:
                seen.add(source)
            self.assertEqual(field.slot, field.team)
            self.assertFalse(field.buildup or field.opening or field.stats)
        self.assertEqual(seen, {"pro", "elite", "generated"})

    def test_near_tie_allows_both_sides_but_lost_race_switches_team(self):
        row = scene(1, 0)
        rival = row["cars"][1]
        rival["p"][1], rival["v"][1] = 1730, -480
        for team in (0, 1):
            self.assertEqual(starts._attacker(row, 1, team), team)
        rival["p"] = [520, 1280, 17]
        self.assertEqual(starts._attacker(row, 1, 0), 1)

    def test_no_free_goals_including_slow_rollers_on_either_net(self):
        for team in (0, 1):
            field = field_for(1, team)
            row = scene(1, team)
            d = 1 - 2 * team
            row["ballVelocity"][1] = 1150*d
            row["cars"][team]["v"][1] = 1450*d
            field.sim.reset_scene(row)
            frame = field.sim.neural_frame(team)
            self.assertFalse(starts.would_score(frame, 3))
            self.assertTrue(starts.would_score(frame, 16, team))
            self.assertFalse(starts.would_score(frame, 16, 1-team))
            self.assertIsNone(starts._attacker(row, 1, team))
            self.assertEqual(field.sim.neural_frame(team), frame)

    def test_rejects_missing_defender_unreachable_ball_and_immediate_contact(self):
        for attacker, defender in ((250, -2800), (-2560, 3150), (780, 3150)):
            row = scene(1, 0)
            row["cars"][0]["p"][1] = attacker
            row["cars"][1]["p"][1] = defender
            self.assertIsNone(starts._attacker(row, 1, 0))

    def test_unsuitable_replay_search_is_bounded_and_falls_back(self):
        field = field_for(2, 1)
        bank = [scene(1, 0) for _ in range(512)]  # wrong team size
        with patch.object(starts, "_attacker", wraps=starts._attacker) as check:
            self.assertEqual(starts.start(field, bank, (), {}), "generated")
        self.assertGreater(check.call_count, 0)
        self.assertLessEqual(check.call_count, starts.MAX_DRAWS)
        self.assertEqual((field.team, field.slot), (1, 1))
        self.assertFalse(field.sim.frame(0).kickoff)

    def test_generated_attacks_vary_collector_and_passing_options(self):
        for size, team in product((1, 2, 3), (0, 1)):
            field = field_for(size, team, 473)
            seats, routes = set(), set()
            for _ in range(48):
                source = starts.start(field, [], (), {f"build_{size}": .5})
                self.assertEqual(source, "generated")
                self.assertEqual((field.slot, field.team), (team, team))
                lead = min(range(team, 2*size, 2),
                           key=lambda i: dist(field.sim.frame(i).me.pos, field.sim.frame(i).ball))
                frame = field.sim.frame(lead)
                self.assertFalse(frame.kickoff or frame.touched)
                seats.add(lead)
                routes.update(route.kind for route in options(frame, delay=.4))
            self.assertEqual(seats, set(range(team, 2*size, 2)))
            self.assertEqual(routes, set(TEAM_STARTS) if size > 1 else set())

    def test_higher_buildup_level_increases_the_collection_gap(self):
        for size in (1, 2, 3):
            gaps = []
            for level in (0., 1.):
                field = field_for(size, 0)
                starts.start(field, [], (), {f"build_{size}": level})
                ball = field.sim.frame(0).ball
                gaps.append(min(dist(field.sim.frame(i).me.pos, ball) for i in range(0, 2*size, 2)))
            self.assertGreater(gaps[1], gaps[0] + 60)
