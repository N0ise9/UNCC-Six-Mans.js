"""Match policy tests. No operational checkpoints or live services required."""
from dataclasses import replace
from math import pi
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from arena import Car, Frame, Controls
from match_learn import advantages, teaching_examples, export, frozen, network, update
from match_policy import INDEX, WIDTH, N, goal_lane, choose, predict, read
from match_rollout import FINISHES, play, summarize
from match_train import Training, beats, describe, evaluate, initial, practice_jobs, progression, stage_test, trial


def frame():
    me = Car(0, 0, (0., -800., 17.), (0., 300., 0.), pi/2, 50.)
    other = Car(1, 1, (0., 2100., 17.), (0., -600., 0.), -pi/2, 20.)
    return Frame(1., me, (other,), (0., 0., 93.), (0., 100., 0.), flip_available=True)


class Decisions(unittest.TestCase):
    def test_observations(self):
        f = frame()
        baseline = read(f)
        self.assertEqual(baseline.state.shape, (WIDTH,))
        self.assertEqual(len(baseline.bias), 84)
        self.assertGreater(baseline.bias[INDEX["ground"]], -100)
        self.assertLess(baseline.bias[INDEX["pass_play"]], -100)
        self.assertFalse(baseline.danger)
        airborne = replace(f, me=replace(f.me, grounded=False, pos=(0, -170, 320)), ball=(0, 0, 430))
        self.assertGreater(read(airborne).bias[INDEX["flip_shot"]], -100)
        self.assertLess(read(replace(airborne, flip_available=False)).bias[INDEX["flip_shot"]], -100)
        other = replace(f.others[0], yaw=0., vel=(400., 0., 0.))
        self.assertFalse(np.array_equal(baseline.state, read(replace(f, others=(other,))).state))

    def test_threat_requires_ball_to_travel_through_own_goal(self):
        f = replace(frame(), ball=(0., -2800., 93.), velocity=(0., -1800., 0.))
        self.assertTrue(goal_lane(f, 1))
        self.assertFalse(goal_lane(f, 0))
        self.assertFalse(goal_lane(replace(f, velocity=(1500, -1800, 0)), 1))
        self.assertTrue(read(f).danger)
        self.assertEqual(read(f).bias.argmax(), INDEX["save"])

    def test_left_kickoff_only_breaks_ties(self):
        base = frame()
        for side in (0, 1):
            d = 1-2*side
            left = replace(base.me, team=side, pos=(d*2048, -d*2560, 17))
            right = replace(left, id=2, pos=(-d*2048, -d*2560, 17))
            f = replace(base, kickoff=True, me=right, others=(left,))
            self.assertEqual(read(f).role, 1)
            self.assertEqual(read(replace(f, me=left, others=(right,))).role, 0)
            closer = replace(right, pos=(0, -d*1500, 17))
            self.assertEqual(read(replace(f, me=closer)).role, 0)
            self.assertEqual(read(replace(f, me=closer), opening=1).role, 1)

    def test_inference_and_gradient(self):
        m = network().to("cuda" if torch.cuda.is_available() else "cpu")
        locked = frozen(m)
        weights = export(locked)
        f = frame()
        obs = read(f)
        expected = m(torch.from_numpy(obs.state).to(next(m.parameters()).device)).detach().cpu().numpy()
        logits, value = predict(weights, obs)
        np.testing.assert_allclose(expected[:N]+obs.bias, logits, atol=1e-5)
        self.assertAlmostEqual(expected[N], value, places=5)
        samples = [(f, "ground", 1.), (f, "kickoff", .95), (f, "save", float("nan"))]
        self.assertEqual(teaching_examples(samples)[1], [INDEX["ground"]])
        rng = np.random.default_rng(123)
        decisions = [[obs.state, obs.bias, *choose(weights, obs, rng), reward, 5]
                     for reward in (.5, -.9, 1.)]
        result = update(m, torch.optim.Adam(m.parameters()), [decisions], samples)
        self.assertEqual(result["replayUsed"], 1)
        self.assertFalse(torch.equal(locked["4.weight"], frozen(m)["4.weight"]))
        np.testing.assert_array_equal(weights[4], export(locked)[4])

    def test_delayed_reward_stays_inside_one_seat_and_game(self):
        def row(r, t):
            return [np.zeros(1), np.zeros(1), 0, 0., 0., r, t]
        values = advantages([[row(0, 3), row(2, 1)], [row(-100, 1)]], .5, 1.)[-1]
        np.testing.assert_allclose(values, [2., .25, -100.])


class Benchmarks(unittest.TestCase):
    def test_pairs_and_training_streams(self):
        r = initial()
        w = export(frozen(network()))
        for stage in range(1, 8):
            r.update(stage=stage, generation=31)
            describe(r)
            jobs = practice_jobs(Path(), r, [w], 12, True)
            pairs = trial(Path(), w, "Nexto", r["mode"], 32, 12, 6, 0)
            self.assertEqual(len({job[6] for job in jobs}), 12)
            self.assertTrue(all(j[-1] for j in jobs))
            self.assertEqual(sum(j[7] == 300 for j in jobs), int(stage >= 4))
            if stage >= 4:
                self.assertEqual(jobs[-1][5], "kickoff")
            self.assertFalse(any(j[-1] for j in pairs))
            self.assertTrue(set(j[6] for j in jobs).isdisjoint(j[6] for j in pairs))
            for a, b in zip(pairs[::2], pairs[1::2]):
                self.assertEqual((a[4], b[4]), (0, 1))
                self.assertEqual(a[5:], b[5:])

    def test_cannot_promote_for_ties_or_nexto_regression(self):
        head = dict(wins=3, losses=1, goalsFor=4, goalsAgainst=2, games=24)
        other = dict(wins=0, losses=2, goalsFor=0, goalsAgainst=2, games=24)
        self.assertFalse(beats(dict(head, games=12), other, other))
        self.assertFalse(beats(head, dict(other, games=4), dict(other, games=4)))
        self.assertTrue(beats(head, other, other))
        self.assertFalse(beats(dict(head, wins=1), other, other))
        self.assertFalse(beats(head, dict(other, goalsAgainst=3), other))
        self.assertFalse(beats(head, None, None))

    def test_distinct_games_and_consecutive_passes(self):
        games = [dict(counts=dict(games=1, actions=150, openTouches=100 if i < 5 else 0), skills={})
                 for i in range(12)]
        self.assertFalse(stage_test(1, games)[0])
        games[5]["counts"]["openTouches"] = 1
        self.assertTrue(stage_test(1, games)[0])
        self.assertFalse(stage_test(2, games)[0])
        self.assertIn('0 of 12', stage_test(2, games)[1])
        r = initial()
        for ok in (True, False, True):
            progression(r, ok)
        self.assertEqual(r["stage"], 1)
        progression(r, True)
        self.assertEqual(r["stage"], 2)

    def test_finishing_starts_are_only_for_practice(self):
        r = initial()
        r.update(stage=4, generation=31)
        describe(r)
        jobs = practice_jobs(Path(), r, ["weights"], 12, True)
        self.assertEqual({j[5] for j in jobs if j[5] in FINISHES}, set(FINISHES))
        self.assertEqual(sum(j[5] in FINISHES for j in jobs), 2)
        self.assertNotIn(jobs[0][5], FINISHES)
        self.assertFalse(any(j[5] in FINISHES for j in trial(Path(), "candidate", "balanced", 1, 32, 16, 12, 0)))

    def test_promotion_uses_fresh_confirmation_and_paired_nexto_seeds(self):
        r = initial()
        r.update(generation=32, evaluations=1)
        trials = []
        def simulate(_, jobs):
            trials.extend(jobs)
            return [dict(counts=dict(games=1, wins=1, goalsFor=1, actions=160, openTouches=1),
                         skills={}) for job in jobs]
        with patch("match_train.batch", side_effect=simulate), patch("match_learn.retention",
                return_value=dict(passed=18, checked=18)):
            self.assertTrue(evaluate(Path(), None, r, "online", "champion", True))
        self.assertEqual(r["approvedGeneration"], 32)
        self.assertEqual(r["pairedReference"]["generation"], 0)
        self.assertEqual([b["games"] for b in r["benchmarks"]], [12, 12, 24, 24])
        primary = {job[6] for job in trials[:24]}
        confirm = {job[6] for job in trials[24:48]}
        self.assertEqual(len(primary | confirm), 24)
        def starts(model):
            return {(j[4], j[5], j[6], j[7]) for j in trials if j[2] == "Nexto" and j[1] == model}
        self.assertEqual(len(starts("online")), 24)
        self.assertEqual(starts("online"), starts("champion"))
        self.assertTrue((primary | confirm).isdisjoint(j[2] for j in starts("online")))

    def test_actual_sim_and_resume(self):
        with tempfile.TemporaryDirectory() as td, patch("academy_workers.require_capacity"), \
                patch("match_skills.Skills") as fake:
            home = Path(td)
            (home/"match").mkdir()
            fake.validate.return_value = dict(generation=99, count=84, run=50)
            fake.return_value.leap = fake.return_value.sequence = None
            from match_context import Context
            fake.return_value.observe.side_effect = lambda f: Context().observe(f)
            fake.return_value.act.return_value = Controls(throttle=1.)
            fake.return_value.refine.return_value = Controls(throttle=1.)
            one = Training(home, 1, True)
            self.assertTrue(one.stopped())
            one.open()
            w = export(frozen(one.model))
            game = play(home, w, "rush", 2, 1, "midfield", 7, 3, True)
            stats = summarize([game])
            self.assertEqual(stats["actions"], 90)
            self.assertEqual(stats["controlTicks"], 720)
            self.assertEqual((stats["controlHz"], stats["motorHz"]), (120, 15))
            self.assertEqual(fake.return_value.refine.call_count, 630)
            self.assertEqual(stats["decisions"], sum(map(len, game["trajectories"])))
            self.assertEqual(stats["games"], stats["wins"]+stats["draws"]+stats["losses"])
            self.assertGreater(stats["plansConsidered"], stats["plannedDecisions"])
            self.assertGreater(stats["executionDecisions"], 0)
            self.assertGreater(stats["supportDecisions"], 0)
            self.assertEqual(stats["rotationSamples"], 45)
            self.assertEqual(stats["observations"]["inputs"], WIDTH+16+32+12)
            self.assertTrue(any(row[0][WIDTH+1] for path in game["trajectories"] for row in path))
            learned = update(one.model, one.opt, game["trajectories"], [])
            self.assertEqual(learned["executionSamples"], stats["executionDecisions"])
            self.assertGreater(learned["executionRms"], 0.)
            self.assertGreater(one.model.rotation.weight.count_nonzero(), 0)
            self.assertGreater(one.model.lanes.weight.count_nonzero(), 0)
            one.report["generation"] = 3
            one.lessons.state["offset"] = 4
            one.save()
            two = Training(home, 1, True)
            two.open()
            self.assertEqual(two.report["generation"], 3)
            self.assertEqual(two.lessons.state["offset"], 4)
            self.assertTrue(torch.equal(frozen(one.model)["0.weight"], frozen(two.model)["0.weight"]))
            self.assertTrue(two.opt.state)
            self.assertTrue(torch.equal(one.model.execution.weight, two.model.execution.weight))
            self.assertTrue(torch.equal(one.opt.state[one.model.execution.weight]["exp_avg"],
                                        two.opt.state[two.model.execution.weight]["exp_avg"]))
            self.assertFalse(torch.equal(two.champion["0.weight"], frozen(two.model)["0.weight"]))
            self.assertFalse(play(home, w, "rush", 2, 0, "midfield", 7, 3, False)["trajectories"])


if __name__ == "__main__":
    unittest.main()
