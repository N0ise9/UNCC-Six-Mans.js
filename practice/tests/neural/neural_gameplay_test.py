"""Exercise gameplay-only learning and schedule changes in a private trainer home."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from neural_features import V4_WIDTH, V5_WIDTH, WIDTH
from neural_ppo import learn
from neural_pro_replay import Case, MIN_STARTS
from neural_train import Trainer, main


def scene(size, x, source):
    cars = [dict(p=[(i//2)*900, 1800 if i % 2 else -1800, 17], v=[0, 0, 0],
                 q=[0., 0., 0., 1.], omega=[0, 0, 0], boost=42.) for i in range(2*size)]
    return dict(source=source, ball=[x, 340, 125], ballVelocity=[120, 400, 0],
                ballSpin=[0, 0, 0], cars=cars)


class GameplayTests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.root = self.home / "neural"
        self.marker = self.root / "gameplay-only"
        self.enterContext(patch("neural_train.HOME", self.home))
        self.enterContext(patch("neural_train.frozen_teacher", return_value={
            "live": {}, "prior": {}, "timing": {}, "replays": {},
        }))

    def focus(self, value):
        with patch("sys.argv", ["neural_train", "--focus", value]), patch("builtins.print"):
            main()
        self.assertEqual(self.marker.is_file(), value in ("gameplay", "retention"))
        self.assertEqual((self.root / "retention").is_file(), value == "retention")

    def start(self, fields=6):
        trainer = Trainer(self.home, "cpu", lambda: False, fields=fields, horizon=4)
        self.addCleanup(trainer.rollouts.close)
        trainer.rng.seed(23)
        for i, arena in enumerate(trainer.rollouts.local.arenas):
            arena.rng.seed(107+i)
        return trainer

    def test_full_team_decisions_include_verified_refueling_without_specialist_archive(self):
        self.focus("gameplay")
        trainer = self.start()
        before = trainer.agent.actor.weight.detach().clone()
        for owner, method in ((trainer, "rehearse"), (trainer.examples, "sample"),
                              (trainer.choices, "observe"), (trainer.repairs, "compare"),
                              (trainer.repairs, "sample"), (trainer.lessons, "practice"),
                              (trainer.lessons, "rehearsal")):
            self.enterContext(patch.object(owner, method, side_effect=AssertionError(method)))
        # Generation zero would normally run both calibration and the periodic repair check.
        with patch("neural_train.learn", wraps=learn) as optimizer:
            trainer.generation()
        optimizer.assert_called_once()
        options = optimizer.call_args.kwargs
        self.assertTrue(options["gameplay"])
        self.assertIsNone(options["examples"])
        self.assertIsNone(options["repairs"])
        self.assertIsNone(options["choices"])
        self.assertIs(options["lessons"], trainer.lessons)
        sources = {name for name, _, _ in trainer.lessons.sample(1, trainer.rng, trainer.actor)}
        self.assertEqual(sources, {"pursuit", "branch", "position", "refuel"})
        self.assertEqual(options["trace_decay"], .986)
        rows = optimizer.call_args.args[2].states
        self.assertFalse(rows.reshape(-1, WIDTH)[:, V4_WIDTH:V5_WIDTH].any())
        self.assertFalse(torch.equal(before, trainer.agent.actor.weight))
        self.assertGreater(trainer.counts["updates"], 0)
        self.assertEqual(trainer.counts["calibration_updates"], 0)
        self.assertEqual(trainer.counts["steps"], 2*(1+2+3)*4)
        self.assertEqual(trainer.counts["team_steps"], 2*(2+3)*4)
        self.assertEqual(trainer.counts["memory_rows"], len(rows))
        status = json.loads((self.root / "status.json").read_bytes())
        self.assertEqual(status["focus"], dict(gameplay=True, matches=3, situations=3,
                                               drills=0, replayStarts=0, fallbackStarts=3))
        for arena in trainer.rollouts.local.arenas:
            self.assertEqual(len(arena.learners), arena.size)
            self.assertFalse(arena.exercise or arena.skill or arena.joint or arena.adaptive or arena.opening)
            self.assertEqual(arena.match, arena.lane == "matches")
            self.assertEqual(arena.learners[0].start.kickoff, arena.match)

    def test_defensive_lessons_reach_optimizer_only_after_enough_paths(self):
        self.focus("gameplay")
        trainer = self.start()
        paths = trainer.lessons.cover.paths
        for index in range(8):
            x = np.zeros((10, 2 * WIDTH), dtype=np.float32)
            x[:, index] = 1.
            y = np.tile([2, index % 3, -1, -1, -1, -1, 0, 0], (10, 1))
            paths.append((x, y))
            if index == 6:
                trainer.generation()
                self.assertEqual(trainer.counts["position_used"], 0)
        trainer.generation()
        self.assertGreater(trainer.counts["position_used"], 0)
        self.assertLessEqual(trainer.counts["position_used"], 6 * 4)

    def test_replay_and_pro_openings_use_match_rules_with_procedural_fallback(self):
        self.focus("gameplay")
        ordinary = scene(2, -720, "elite")
        (self.home / "replay-scenes.json").write_text(json.dumps({
            "version": 1, "modes": {"1": [], "2": [ordinary], "3": []},
        }), encoding="utf-8")
        trainer = self.start()
        cases = tuple(Case(scene(3, 800+i, "pro"), 5, "contest") for i in range(MIN_STARTS))
        trainer.pro_sample = {3: cases}
        trainer.generation()
        fields = {a.size: a for a in trainer.rollouts.local.arenas if a.lane == "situations"}
        self.assertEqual(trainer.counts["gameplay_replays"], 2)
        self.assertEqual(trainer.counts["gameplay_fallback"], 1)
        self.assertEqual(fields[2].learners[0].start.ball, tuple(ordinary["ball"]))
        self.assertIn(fields[3].learners[0].start.ball, [tuple(case.scene["ball"]) for case in cases])
        for field in fields.values():
            self.assertIsNone(field.pro)  # no imitation of a recorded follow-up
            self.assertIsNone(field.joint)
            self.assertFalse(field.buildup or field.opening)
            self.assertIn(field.length, range(9*15, 16*15+1))
            self.assertTrue(all(not s.history.objective for s in field.learners))
            self.assertEqual(len(field.learners), field.size)

    def test_next_start_uses_marker_and_keeps_learned_weights_steps_and_optimizer(self):
        self.focus("gameplay")
        active = self.start()
        active.generation()
        self.focus("balanced")
        self.assertTrue(active.gameplay)
        balanced = self.start(fields=12)
        self.assertEqual(balanced.layout, dict(gameplay=False, matches=3, situations=3, drills=6))
        self.assertFalse(balanced.lessons.gameplay)
        self.assertEqual(balanced.counts, active.counts)
        self.assertTrue(torch.equal(balanced.agent.actor.weight, active.agent.actor.weight))
        old = active.optimizer.state[active.agent.actor.weight]
        new = balanced.optimizer.state[balanced.agent.actor.weight]
        for key in ("step", "exp_avg", "exp_avg_sq"):
            self.assertTrue(torch.equal(old[key], new[key]))
        # The balanced schedule still requests specialists. Avoid its expensive calibration here.
        with patch.object(balanced, "rehearse") as rehearse, patch.object(balanced.lessons, "practice") as practice:
            balanced.generation()
        rehearse.assert_called_once()
        practice.assert_called_once()
        self.focus("gameplay")
        resumed = self.start()
        self.assertTrue(resumed.gameplay)
        self.assertEqual(resumed.counts["steps"], (12+18)*4)
        self.assertEqual(resumed.counts["generation"], 2)
        self.assertTrue(torch.equal(resumed.agent.actor.weight, balanced.agent.actor.weight))

    def test_retention_passes_only_new_corrections_to_gameplay_accounting(self):
        self.focus("retention")
        trainer = self.start()
        self.assertTrue(trainer.repairs.retention)
        trainer.counts.update(repair_compared=101, repair_verified=15, repair_used=2400)
        for field in trainer.rollouts.local.arenas:
            field.budget.mechanics = 45

        def compare(actor, rng, counts, check):
            counts.update(repair_compared=1, repair_verified=1)

        def sample(n, rng):
            x = np.zeros((n, 2 * WIDTH), dtype=np.float32)
            y = np.full((n, 8), -1, dtype=np.int64)
            y[::2, 4] = 0
            return x, y

        with patch.object(trainer.repairs, "compare", side_effect=compare) as check, \
             patch.object(trainer.repairs, "sample", side_effect=sample), \
             patch.object(trainer, "rehearse", side_effect=AssertionError("isolated drills")):
            trainer.generation()
        check.assert_called_once()
        status = json.loads((self.root / "status.json").read_bytes())
        row = status["retention"]
        self.assertEqual((row["gameplay"], row["mechanics"], row["retries"]), (24, 24, 0))
        self.assertEqual((row["compared"], row["verified"]), (1, 1))
        self.assertGreater(row["used"], 0)
        self.assertEqual(row["used"], 4 * trainer.counts["updates"])
        self.assertEqual(row["used"] + 2400, trainer.counts["repair_used"])
        self.focus("gameplay")
        resumed = self.start()
        self.assertEqual(resumed.counts, trainer.counts)
        self.assertFalse(resumed.retention)
        self.assertIsNone(json.loads((self.root / "status.json").read_bytes())["retention"])
