"""Quality signals must not mistake a button release or a first touch for success."""
from collections import Counter
import json
from dataclasses import replace
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch

import neural_league as league
from arena import Car, Controls, Frame
from neural_features import INPUTS, V3_WIDTH
from neural_model import Agent, save_tensors
from neural_outcomes import FollowUp, HORIZON
from neural_play import Arena, threat
from neural_quality import button_counts, follow_trial, measure_panel, measure_transfer
from neural_trials import SKILLS


class QualityTests(TestCase):
    def test_transfer_panel_preserves_prior_and_skips_partial_or_repeated_comparisons(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root / "transfer-panel.json"
            model = dict(generation=10, agent={})
            result = dict(cued=5, uncued=4, both=3, cueOnly=2, uncuedOnly=1, neither=4)
            with patch("neural_quality.load_tensors", return_value=model), \
                    patch("neural_transfer_probe._score", return_value=(result, set())) as score:
                measure_transfer(root, lambda: False)
                initial = file.read_bytes()
                self.assertEqual(score.call_count, 12)
                model["generation"] = 1009
                measure_transfer(root, lambda: False)
                self.assertEqual(score.call_count, 12)
                model["generation"] = 1010
                score.side_effect = [(result, set()), InterruptedError()]
                with self.assertRaises(InterruptedError):
                    measure_transfer(root, lambda: False)
                self.assertEqual(file.read_bytes(), initial)
                score.side_effect = None
                measure_transfer(root, lambda: False)
            panel = json.loads(file.read_bytes())
            self.assertEqual(panel["generation"], 1010)
            self.assertEqual(panel["previous"], dict(generation=10, rows=json.loads(initial)["rows"]))
            self.assertEqual(list(root.iterdir()), [file])

    def test_partial_labels_active_buttons_and_transitions(self):
        x = np.zeros((6, INPUTS), np.float32)
        x[:, 4] = .5
        x[:4, 35] = 1
        x[:2, V3_WIDTH + 7] = -1
        y = np.full((6, 8), -1)
        y[:, 7] = [1, 0, 1, -1, 1, 0]
        logits = torch.zeros(6, 8, 3)
        logits[[0, 1, 3, 4], 7, 1] = 1
        model = Mock()
        model.action_logits.return_value = logits
        rows = button_counts(model, SimpleNamespace(_check=(x, y)), "cpu", 10)["rows"]
        self.assertEqual(rows[5], dict(size=2, button="powerslide", observed=3, active=2, predicted=2,
                                       matched=1, starts=1, predictedStarts=2, timed=1, near=1, falseStarts=1))
        self.assertEqual(sum(r["observed"] for r in rows), 3)
        self.assertIsNone(button_counts(model, SimpleNamespace(_check=None), "cpu", 10))

    def test_delayed_effects_respect_side_and_interrupted_windows(self):
        for team in (0, 1):
            d = 1 - 2 * team
            car = Car(0, team, (0, -100*d, 17), (0, 800*d, 0), 0., 60)
            frame = Frame(0., car, (), (0, 0, 93), (0, 800*d, 0), touched=True)
            advanced = replace(frame, ball=(0, 700*d, 93), touched=False)
            window = FollowUp(frame, frame, 0, threat)
            self.assertIsNone(window.advance(advanced, 10, True, False, 0, False, threat))
            self.assertEqual(window.advance(advanced, HORIZON, False, False, 0, False, threat)[0], "received")
            for goal, result in ((1, "scored"), (-1, "conceded"), (0, "interrupted")):
                w = FollowUp(frame, frame, 0, threat)
                self.assertEqual(w.advance(frame, 9, False, False, goal, True, threat)[0], result)
            w = FollowUp(frame, frame, 0, threat)
            self.assertIsNone(w.advance(advanced, 4, False, True, 0, False, threat))
            lost = replace(advanced, ball=(0, -900*d, 93), velocity=(0, -250*d, 0))
            name, credit = w.advance(lost, HORIZON, False, False, 0, False, threat)
            self.assertEqual(name, "turnover")
            self.assertLess(credit, 0.)
            shot = replace(frame, ball=(0, 3800*d, 93), velocity=(0, 2000*d, 0))
            w = FollowUp(frame, shot, 0, threat)
            self.assertEqual(w.advance(lost, HORIZON, False, True, 0, False, threat)[0], "neutral")

    def test_contested_second_touch_requires_clean_repeat_and_sustained_control(self):
        for seed in (0, 1):
            d = 1 - 2 * seed
            me = Car(0, seed, (0, -100*d, 17), (0, 800*d, 0), 0., 60)
            first = Frame(0., me, (), (0, 0, 93), (0, 800*d, 0), touched=True)
            controlled = replace(first, me=replace(me, pos=(0, 400*d, 17)), ball=(0, 500*d, 93))
            for reason in ("clean", "early", "idle", "opponent", "ambiguous", "lost_control",
                           "no_progress", "disabled"):
                with self.subTest(team=seed, reason=reason):
                    window = FollowUp(first, first, 0, threat, second_touch=reason != "disabled")
                    for tick in range(1, HORIZON + 1):
                        frame = replace(controlled, touched=(
                            tick == (2 if reason == "early" else 12) and reason != "idle"))
                        if reason == "lost_control" and tick == HORIZON:
                            frame = replace(frame, me=me)
                        if reason == "no_progress":
                            frame = replace(frame, me=me, ball=first.ball)
                        verdict = window.advance(frame, tick, tick == 12 and reason == "ambiguous",
                                                 tick == 15 and reason == "opponent", 0, False, threat)
                        if tick < HORIZON:
                            self.assertIsNone(verdict)
                    self.assertEqual(verdict[0] == "second_touch", reason == "clean")

    def test_joint_pass_requires_the_actual_receiver_and_no_opponent(self):
        from neural_tactics import pass_controls, reset
        from neural_trials import _car

        for size in (2, 3):
            arena = Arena(size, Random(11), "situations")
            for mode in ("complete", "interrupted", "sender_idle", "receiver_idle"):
                with patch.object(arena.rng, "random", return_value=.75):
                    arena.reset(dict(live={}, prior={}, replays={}, timing={}), [], [], dict.fromkeys(SKILLS, .2))
                sender = arena.sender
                slot = arena.learners[sender].slot
                joint = reset(arena.sim, size, slot, "pass_play", Random(0), 0., joint=True)
                receiver = joint.outlet // 2
                if mode == "interrupted":
                    # Put an airborne blocker in the actual passing lane.
                    frame = arena.sim.frame(slot)
                    x, y, _ = frame.ball
                    rival = _car(x, y + 490 * frame.me.direction, 17, -frame.me.yaw, 0, 60)
                    arena.sim._cars[slot ^ 1].set_state(rival)
                    arena.sim._observe()
                arena.new_play(joint)
                totals = Counter()
                for tick in range(120):
                    jump = mode == "interrupted" and 10 <= tick <= 12
                    arena.rivals = lambda frames, first: [Controls(jump=jump and i == sender) for i in range(size)]
                    actions = [Controls()] * size
                    for i in (sender, receiver):
                        if mode != ("sender_idle" if i == sender else "receiver_idle"):
                            actions[i] = pass_controls(joint, i == sender, tick, 19, arena.learners[i].frame)
                    rewards, done, teachers = arena.act_team(actions)
                    for i, row in enumerate(teachers):
                        if i != receiver or not arena.passing.released:
                            self.assertTrue(all(k == -1 for k in row))
                        else:
                            self.assertTrue(all(row[k] == -1 for k in (2, 3, 4, 5, 7)))
                    for i, credit in enumerate(rewards):
                        totals[i] += credit
                    if done:
                        break
                self.assertTrue(done)
                self.assertEqual(arena.joint.success, mode == "complete")
                self.assertEqual(arena.passing.intercepted, mode == "interrupted")
                self.assertEqual(totals[sender] > .2, mode == "complete")
                self.assertEqual(totals[receiver] > .2, mode == "complete")
            self.assertEqual(arena.stats[f"joint_{size}_won"], 1)
            self.assertEqual(arena.stats[f"joint_{size}"], 4)

    def test_weaknesses_are_per_mode_and_long_term_opponents_are_distinct(self):
        counts, stats = Counter(), Counter()
        for _ in range(80):
            league.record(stats, 3, "defensive", -1)
            league.record(stats, 3, "control", 1)
        league.adapt(counts, stats)
        levels = league.levels(counts)
        self.assertEqual(levels[league.key(2, "defensive")], .5)
        rng = Random(123)
        picks = Counter(league.select(rng, 3, ("recent", "archive"), levels)[0] for _ in range(2000))
        self.assertGreater(picks["defensive"], picks["control"] * 2)
        self.assertEqual(set(picks), {*league.STYLES, "mixed", "recent", "archive"})
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder, generation in (("league", 1), ("opponents", 2), ("champions", 2)):
                save_tensors(root / folder / f"{generation}.pt",
                             dict(generation=generation, agent=Agent().state_dict()))
            self.assertEqual([k for k, _ in league.snapshots(root, rng, {"2": 2})], ["champion", "archive"])

    def test_fixed_panel_is_separate_and_can_stop_without_replacing_results(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            agent = Agent().state_dict()
            save_tensors(root / "training.pt", dict(generation=1, agent=agent))
            with patch("neural_quality.follow_trial", return_value="retained") as trial:
                measure_panel(root, lambda: False)
                self.assertEqual(trial.call_count, 90)
            file = root / "quality-panel.json"
            before = file.read_bytes()
            save_tensors(root / "training.pt", dict(generation=3000, agent=agent))
            with self.assertRaises(InterruptedError):
                measure_panel(root, lambda: True)
            self.assertEqual(file.read_bytes(), before)
            self.assertFalse((root / "mode-champions.json").exists())
