"""Check that approach controls come from qualified practice and transfer to fresh fields."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from academy_decisions import Decisions
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import Player, _upgrade, controls
from academy_model import Driver
from academy_routes import PER_STEP, plan_burst
from academy_suite import curriculum
from neural_features import OBJECTIVES, V3_WIDTH


FINAL = dict(level=7, practiceRadius=2.)


def untrained():
    # Start with only the forward-throttle prior. No learned jump, boost
    # or steering action can be attributed to a random network prediction.
    policy = Player(Driver(precision=True)).eval()
    with torch.no_grad():
        for parameter in policy.net.parameters():
            parameter.zero_()
    return policy


class ApproachTests(TestCase):
    def test_incomplete_late_or_low_quality_evidence_is_rejected(self):
        p = untrained()
        old = {k: v for k, v in p.state_dict().items() if not k.startswith(("opening.", "routes."))}
        p.load_state_dict(_upgrade(old))
        for key in ("boost", "small_pads", "kickoff"):
            row = episode(key, 1, 7, .75)
            bad = [dict(row, **change) for change in (
                dict(success=False), dict(error=2.01), dict(seconds=7.), dict(stability=.49),
                dict(efficiency=.49), dict(proposals=2))]
            if key == "kickoff":
                p.opening.fit(bad, curriculum(key), FINAL)
            else:
                p.routes.fit(key, bad, curriculum(key), FINAL)
        self.assertFalse(p.routes.examples.any())
        self.assertFalse(p.opening.counts.any())

    def test_kickoff_uses_observed_poses_and_stops_at_contact(self):
        p = untrained()
        skill = curriculum("kickoff")
        demo = episode("kickoff", 1, 7, 1.)
        self.assertTrue(demo["success"])
        p.opening.fit([demo]*4, skill, FINAL)
        frozen = untrained()
        frozen.load_state_dict(p.state_dict())
        # Same lane in a team match, with no access to the instructor.
        with patch("academy_episode._Proposal", side_effect=AssertionError("Instructor in assessment")):
            result = episode("kickoff", 3, 7, .83, controls(frozen))
        self.assertEqual(measures(skill, FINAL, [result])[0]["passed"], 1)
        x = np.repeat(demo["states"][:1], 4, axis=0)
        x[1, 3] = 0
        x[2, 21] += .2
        x[3, OBJECTIVES["kickoff"][1]] = 0
        commands = np.zeros((4, 8), dtype=np.float32)
        frozen.opening.apply(x, commands)
        self.assertTrue(commands[0].any())
        self.assertFalse(commands[1:].any())

    def test_steering_calibration_centers_fresh_routes_without_affecting_other_skills(self):
        p = untrained()
        key = "small_pads"
        skill = curriculum(key)
        demos = [episode(key, 1, i, i/25) for i in range(26)]
        p.routes.fit(key, demos, skill, FINAL)
        args = [(key, 1+i%3, 792+i, i/8) for i in range(9)]
        with patch("academy_episode._Proposal", side_effect=AssertionError("Instructor in assessment")):
            rows = episodes_batch(args, Decisions(p, args))
        self.assertEqual(measures(skill, FINAL, rows)[0]["passed"], len(rows))
        x = np.repeat(demos[0]["states"][:1], 3, axis=0)
        x[1, OBJECTIVES[key][0]] = 0
        x[2, 35] = 0
        choices = np.zeros((3, 8))
        p.routes.steer(x, choices)
        self.assertFalse(choices[1:].any())

    def test_burst_tracks_each_budget_after_a_pickup_and_as_arenas_finish(self):
        p = untrained()
        key = "boost"
        demos = [episode(key, 1, 82+i, i/25) for i in range(26)]
        p.routes.fit(key, demos, curriculum(key), FINAL)
        self.assertGreaterEqual(int(p.routes.burst), 4)
        x = np.repeat(demos[0]["states"][:1], 3, axis=0)
        x[:, 34] = (float(p.routes.reserve) + np.array([2.1, 4.1, 3.1])*PER_STEP)/100.
        limit = plan_burst(p, x)
        x[:, 34] = 1.  # Subsequent pickups do not buy additional burn time.
        for tick in range(5):
            indices = [0, 1, 2] if tick < 3 else [1, 2]
            rows = x[indices]
            rows[:, V3_WIDTH+6] = 1 if tick else 0
            actions = np.ones((len(indices), 8))
            limit(rows, actions, indices)
            np.testing.assert_array_equal(actions[:, 6], (np.array([2, 4, 3])[indices] > tick))
        actions[:, 6] = 0
        limit(rows, actions, indices)
        self.assertFalse(actions[:, 6].any())
