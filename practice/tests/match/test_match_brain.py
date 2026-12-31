"""A display can observe an actual rollout, without changing its policy or outcome."""
from contextlib import closing
from dataclasses import replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
from unittest import TestCase

import numpy as np

from arena import Controls
from match_brain import decision, publish
from match_exchange import Exercise, values
from match_free_play import Adapter, stream
from match_freedom import Direct, SHAPES, sample
from simulation import Simulation
from tests.match.test_match_analog import actor_for


class TrainingBrain(TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        folder = self.home/"match"
        folder.mkdir()
        self.marker = folder/"brain-training-watch"
        self.file = folder/"brain-training.json"
        rng = np.random.default_rng(51)
        self.actor = Direct(tuple(.04*rng.standard_normal(shape, dtype=np.float32) for shape in SHAPES))

    def game(self, watch=True):
        exercise = Exercise("kickoff", "regulation", "self", self.actor, monitor=watch)
        return self.enterContext(closing(stream(self.home, None, self.actor, 1, 1, exercise, 299, 80)))

    def test_same_actions_and_rewards_with_real_activations_and_current_weights(self):
        game = self.game()
        plain = next(self.game(False))
        tracked = next(game)
        self.assertNotIn("observations", plain)
        self.assertEqual(tracked["counts"], plain["counts"])
        for a, b in zip(tracked["paths"][0], plain["paths"][0], strict=True):
            np.testing.assert_array_equal(a[0].action, b[0].action)
            self.assertEqual(a[1:], b[1:])
        second = game.send(self.actor)
        self.marker.touch()
        for generation, batch in enumerate((tracked, second), 301):
            publish(self.home, self.actor, generation, batch)
            self.assertNotIn("observations", batch)
            report = json.loads(self.file.read_bytes())
            self.assertEqual(report["generation"], generation)
            self.assertEqual((report["mode"], report["side"], report["driver"]), (1, 1, "autonomous"))
            self.assertLessEqual(len(report["frames"]), 180)
            self.assertGreater(len(report["frames"]), 5)
            for row in report["frames"]:
                record, reward, _ = batch["paths"][0][row["tick"]-batch["firstTick"]]
                x, action, output = record
                a,b,c,d,_,_ = self.actor.weights
                h = np.tanh(a@x+b)
                np.testing.assert_array_equal(row["h1"], np.rint(100*h))
                np.testing.assert_array_equal(row["h2"], np.rint(100*np.tanh(c@h+d)))
                self.assertEqual(len(row["inputs"]), 882)
                np.testing.assert_allclose(row["action"], np.clip(action,-1,1), atol=.000051)
                self.assertAlmostEqual(row["reward"], reward, places=4)
                self.assertAlmostEqual(row["value"], output[-1], places=3)
                self.assertEqual(row["cars"][0][0], 1)
                self.assertAlmostEqual(row["read"][0], x[10]*100, delta=.051)
        self.assertEqual(len(list(self.file.parent.glob("*.json"))), 1)

    def test_missing_expired_and_mismatched_do_not_publish(self):
        game=next(self.game())
        publish(self.home,self.actor,7,dict(game))
        self.assertFalse(self.file.exists())
        self.marker.touch()
        os.utime(self.marker,(time()-30,time()-30))
        publish(self.home,self.actor,7,dict(game))
        self.assertFalse(self.file.exists())
        self.marker.touch()
        publish(self.home,actor_for(Controls()),7,dict(game))
        self.assertFalse(self.file.exists())

    def test_assisted_toggles_and_fractional_kickoff_response_match_the_actual_model(self):
        sim=Simulation(13,1)
        sim.reset("kickoff")
        frame=sim.neural_frame(0)
        ref=Controls(.3,-.8,.3,.2,.6,True,False,True)
        actor=actor_for(Controls(.41,.03,.08,.15,-.28,False,True,True),ref)
        x=Adapter(actor,None).prepare(frame,None,ref)
        action,_=sample(actor,x,None)
        row=decision(actor,x,frame,action,0)
        np.testing.assert_allclose(row["action"],values(action),atol=.000051)
        np.testing.assert_allclose(row["policy"][:5],values(action)[:5],atol=.000051)
        self.assertEqual([n>=.5 for n in row["policy"][5:]],[False,True,True])
