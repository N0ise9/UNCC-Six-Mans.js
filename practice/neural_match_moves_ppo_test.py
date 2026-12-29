"""Check the joint distribution used by worker sampling and the PPO update."""
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from torch.distributions import kl_divergence

from arena import Controls
from match_freedom import DirectLearner, INPUTS, MAX_KL, PRESSES, _batch
from match_moves import Batch, COMMIT, Record, Sequence, STEPS, Strategy, center
from match_retention import LENGTH, Retention


def observation():
    x = np.zeros(INPUTS, np.float32)
    x[10:13] = (.5, 1., 1.)
    return x


def driver(saved=None):
    learner = DirectLearner("cpu", saved and saved[0])
    learner.strategy = Strategy("cpu", saved and saved[1])
    learner.memory = Retention(saved and saved[2])
    learner.launches = np.zeros((5, STEPS, 8), np.float32)
    learner.launches[:, :, [0, 6]] = 1.
    if saved is None:
        demo = [(observation(), Controls(1., steer=-.8, jump=i == 0), 1.) for i in range(LENGTH)]
        game = dict(examples=[demo], events=[(LENGTH-1, 0, "shot")], source="retry")
        learner.memory.collect([game], direct=False)
    return learner


def trajectories(learner):
    actor = learner.export()
    car = SimpleNamespace(demolished=False, pos=(0., -4608., 17.), vel=(0.,)*3, direction=1)
    frame = SimpleNamespace(me=car, kickoff=False, touched=False, velocity=(0.,)*3)

    def play(sequence, seed, reward, kickoff=False, role=0):
        x = observation()
        x[13], x[26] = kickoff, role/2
        frame.kickoff = kickoff
        _, record, _ = sequence.choose(actor, x, frame, role, np.random.default_rng(seed))
        return record, reward, False

    # The first seat tries an approach, abandons it, then samples raw inputs.
    # A separate seat is the taker at the next kickoff.
    one = Sequence()
    # Seed 588 draws .99846 and explicitly interrupts the accepted sequence.
    return [[play(one, 1, .7), play(one, 588, -.8), play(one, 3, .2)],
            [play(Sequence(), 3, 1., kickoff=True), play(Sequence(), 5, -.5, kickoff=True, role=1)]]


def batch(learner, paths):
    choices = []
    observations, actions, old, *_ = _batch(paths, direct=True, choices=choices)
    return (Batch(learner.strategy, choices, len(actions), "cpu"),
            torch.tensor(observations), torch.tensor(actions), torch.tensor(old))


def binary(logits, bits):
    return -np.logaddexp(0., np.where(bits, -logits, logits)).sum()


def density(output, action, bias):
    """Independent Gaussian and Bernoulli log density, before control clipping."""
    mean = 1.1*np.tanh(output[:5])
    sigma = .14*np.exp(np.tanh(output[5:10]))
    norm = ((action[:5]-mean)/sigma)**2
    analog = -.5*(norm+np.log(2*np.pi*sigma**2)).sum()
    return analog + binary(bias+9.*np.tanh(output[10:13]/9.), action[5:])


class MovesPPO(TestCase):
    def test_continuation_and_interrupt_have_their_own_exact_conditional_likelihood(self):
        learner = driver()
        learner.memory = Retention()
        actor = learner.export()
        seq = Sequence()
        frame = SimpleNamespace(me=SimpleNamespace(demolished=False), kickoff=False,
                                velocity=(0., 0., 0.), touched=False)
        path = []
        # Accept, stay, interrupt, drive independently, switch back early.
        for seed in (1, 4, 588, 2, 3):
            cmd, record, move = seq.choose(actor, observation(), frame, None, np.random.default_rng(seed),
                                           academy=Controls(throttle=1.))
            self.assertIsNotNone(move)
            path.append((record, 0., False))
        self.assertEqual([r.move.taken for r, _, _ in path], [True, True, False, False, True])
        moves, _, action, old = batch(learner, [path])
        self.assertEqual((moves.metrics["academyContinued"], moves.metrics["directContinued"]), (1, 1))
        self.assertEqual(moves.metrics["interrupted"], 1)
        self.assertEqual(moves.metrics["savedInterrupted"], 0)
        raw = sum(d.log_prob(a).sum(1) for d, a in
                  zip(learner._distribution(old), (action[:, :5], action[:, 5:])))
        want = []
        for (record, _, _), gate, offset in zip(path, (2.1, 4.5, 4.5, -1.5, -1.5),
                                                (-5., -6., -6., -5., -5.), strict=True):
            m = record.move
            logp = density(m.output, m.adjustment, offset) if m.taken else density(
                record.raw.output, record.raw.action, PRESSES)
            want.append(logp+binary(gate+m.output[13], m.taken))
        np.testing.assert_allclose(moves.likelihood(raw, old=True).numpy(), want[::-1], atol=1e-5)
        np.testing.assert_allclose(moves.likelihood(raw).detach().numpy(), want[::-1], atol=1e-5)

    def test_complete_and_collision_interrupted_saved_runs_are_distinct(self):
        learner = driver()
        actor = learner.export()
        seq = Sequence()
        frame = SimpleNamespace(me=SimpleNamespace(demolished=False), kickoff=False,
                                velocity=(0., 0., 0.), touched=False)
        path = []
        for i in range(LENGTH+2):
            if i == LENGTH+1:
                frame.velocity = (0., 0., 1100.)
            _, record, _ = seq.choose(actor, observation(), frame, None, np.random.default_rng(1))
            path.append((record, 0., False))
        moves, *_ = batch(learner, [path])
        self.assertEqual(moves.metrics["savedOffered"], 3)
        self.assertEqual(moves.metrics["savedStarted"], 3)
        self.assertEqual(moves.metrics["savedCompleted"], 1)
        self.assertEqual(moves.metrics["savedInterrupted"], 1)

    def test_continuation_reassesses_threat_and_retains_precise_and_full_range_controls(self):
        learner = driver()
        learner.memory = Retention()
        frame = SimpleNamespace(me=SimpleNamespace(demolished=False), kickoff=False,
                                velocity=(0., 0., 0.), touched=False)
        with torch.no_grad():
            learner.strategy.model[-1].bias[:5].copy_(torch.tensor([.25, -.28, 3.5, -4., .01]))
        actor = learner.export()
        seq = Sequence()
        x = observation()
        phases = []
        for i in range(COMMIT+3):
            x[27] = i == COMMIT+2
            cmd, _, move = seq.choose(actor, x, frame, None, None, academy=Controls())
            phases.append(move.features[-1])
            self.assertEqual(cmd, center(move)[0])
            self.assertTrue(0. < cmd.throttle < .02)
            self.assertTrue(-.02 < cmd.steer < 0.)
            self.assertEqual((cmd.pitch, cmd.yaw), (1., -1.))
            self.assertTrue(0. < cmd.roll < .001)
        self.assertEqual(phases, [0]+[1]*(COMMIT-1)+[0, 1, 0])

    def test_joint_log_prob_in_reversed_seat_order_counts_only_the_sampled_branch(self):
        learner = driver()
        paths = trajectories(learner)
        moves, x, action, old = batch(learner, paths)
        self.assertEqual(moves.indices.tolist(), [1, 2, 4])
        self.assertEqual(moves.taken.tolist(), [0., 1., 1.])
        self.assertEqual(moves.metrics, dict(offered=3, chosen=2, interrupted=1, runUps=1, openPlay=1, academy=0,
                                          savedOffered=1, savedStarted=1, savedCompleted=0, savedInterrupted=1,
                                          academyContinued=0, directContinued=0))
        records = [record for path in paths for record, _, _ in reversed(path)]
        with torch.no_grad():
            learner.strategy.model[-1].bias.add_(torch.linspace(-.1, .2, 14))
            learner.model[-1].bias.add_(.05)
        for prior in (True, False):
            outputs = old if prior else learner.model(x).detach()
            raw = sum(d.log_prob(a).sum(1) for d, a in
                      zip(learner._distribution(outputs), (action[:, :5], action[:, 5:])))
            actual = moves.likelihood(raw.requires_grad_(), old=prior)
            expected = []
            for i, record in enumerate(records):
                lp = density(outputs[i].numpy(), action[i].numpy(), PRESSES)
                if isinstance(record, Record):
                    m = record.move
                    out = m.output if prior else learner.strategy.model(torch.tensor(m.features)).detach().numpy()
                    if m.taken:
                        lp = density(out, m.adjustment, -8. if m.features[-3] else -6.)
                    bias = 5.5 if m.features[-3] else 4.5 if m.features[-1] else 2.1
                    lp += binary(out[13]+bias, m.taken)
                expected.append(lp)
            np.testing.assert_allclose(actual.detach().numpy(), expected, atol=1e-5)
            np.testing.assert_equal(torch.autograd.grad(actual.sum(), raw)[0].numpy(), [1., 1., 0., 1., 0.])

    def test_rejected_proposal_updates_only_the_gate_in_the_movement_network(self):
        learner = driver()
        moves, *_ = batch(learner, trajectories(learner))
        likelihood = moves.likelihood(torch.zeros(5))
        params = learner.strategy.model[-1].bias
        declined, = torch.autograd.grad(likelihood[1], params, retain_graph=True)
        self.assertEqual(declined[:13].count_nonzero(), 0)
        self.assertLess(declined[-1], 0.)
        taken, = torch.autograd.grad(likelihood[2], params)
        self.assertGreater(taken[-1], 0.)
        self.assertGreater(taken[:13].abs().sum(), 0.)

    def test_exact_joint_kl_and_entropy_include_both_possible_actions(self):
        learner = driver()
        moves, *_ = batch(learner, trajectories(learner))
        with torch.no_grad():
            learner.strategy.model[-1].bias.add_(torch.linspace(-.25, .15, 14))
        raw = torch.linspace(.1, .5, 5)
        kl, entropy = raw.clone(), raw.clone()
        old_gate, old_axes, old_bits = moves.before
        gate, axes, bits = moves.dist()
        conditional = kl_divergence(old_axes, axes).sum(1)+kl_divergence(old_bits, bits).sum(1)
        kl[moves.indices] = (kl_divergence(old_gate, gate)+old_gate.probs*conditional
                            + (1.-old_gate.probs)*raw[moves.indices])
        entropy[moves.indices] = (gate.entropy()+gate.probs*(axes.entropy().sum(1)+bits.entropy().sum(1))
                                 + (1.-gate.probs)*raw[moves.indices])
        torch.testing.assert_close(moves.divergence(raw), kl)
        torch.testing.assert_close(moves.entropy(raw), entropy.mean())

    def test_exploration_cannot_pay_gate_for_selecting_noisier_controls(self):
        learner = driver()
        moves, *_ = batch(learner, trajectories(learner))
        bias = learner.strategy.model[-1].bias
        gradients = []
        for entropy in (-20., 20.):
            raw = torch.full((5,), entropy, requires_grad=True)
            gate_grad, raw_grad = torch.autograd.grad(moves.entropy(raw), (bias, raw))
            gradients.append(gate_grad[-1])
            self.assertTrue(torch.all(raw_grad > 0))
            self.assertGreater(gate_grad[5:10].abs().sum(), 0.)
        torch.testing.assert_close(*gradients)
        # Gate exploration remains active and points towards lower certainty.
        self.assertLess(gradients[0], 0.)

    def test_stale_combined_policy_and_diluted_opening_are_both_rejected(self):
        learner = driver()
        paths = trajectories(learner)
        # Each component by itself is under the budget. Their joint KL isn't.
        with torch.no_grad():
            learner.model[-1].bias[1] += .0272
            learner.strategy.model[-1].bias[1] += .0292
        moves, x, _, old = batch(learner, [[paths[0][0]]])
        current = learner._distribution(learner.model(x))
        raw = sum(kl_divergence(p, q).sum(1) for p, q in zip(learner._distribution(old), current))
        self.assertLess(raw.item(), MAX_KL)
        self.assertLess(moves.divergence(torch.zeros_like(raw)).item(), MAX_KL)
        self.assertGreater(moves.divergence(raw).item(), MAX_KL)
        with self.assertRaisesRegex(ValueError, "stale"):
            learner.update([[paths[0][0]]])
        learner = driver()
        record, reward, _ = paths[1][0]
        output = record.move.output.copy()
        output[1] += .05
        stale = replace(record, move=replace(record.move, output=output))
        with self.assertRaisesRegex(ValueError, "stale"):
            learner.update([paths[0]*8, [(stale, reward, True)]])
        self.assertEqual(learner.steps, 0)

    def test_malformed_or_unhandled_move_records_fail_before_updates(self):
        learner = driver()
        paths = trajectories(learner)
        with self.assertRaisesRegex(ValueError, "branch-aware"):
            _batch(paths, direct=True)
        with self.assertRaisesRegex(ValueError, "policy missing"):
            DirectLearner("cpu").update(paths)
        paths[0][0][0].move.adjustment[5] = .75
        with self.assertRaisesRegex(ValueError, "Invalid movement sample"):
            learner.update(paths)
        self.assertEqual(learner.steps, 0)

    def test_failed_movement_step_rolls_back_both_policies_and_adam_moments(self):
        learner = driver()
        learner.update(trajectories(learner))
        paths = trajectories(learner)
        strategy = learner.strategy
        raw, move = learner.state(), strategy.state()
        step = strategy.optimizer.step

        def overshoot():
            step()
            # Even the last allowed backtrack will exceed the trust region.
            with torch.no_grad():
                strategy.model[-1].bias[1] += 1000.

        with patch.object(strategy.optimizer, "step", overshoot):
            learner.update(paths)
        for key in ("model", "optimizer"):
            torch.testing.assert_close(learner.state()[key], raw[key], rtol=0, atol=0)
        torch.testing.assert_close(strategy.state(), move, rtol=0, atol=0)

    def test_resume_preserves_both_adam_histories_and_skips_strategy_when_unoffered(self):
        learner = driver()
        learner.update(trajectories(learner))
        snapshot = learner.state(), learner.strategy.state(), learner.memory.state()
        data = BytesIO()
        torch.save(snapshot, data)
        expected = learner.update(trajectories(learner))
        data.seek(0)
        saved = torch.load(data, map_location="cpu", weights_only=True)
        torch.testing.assert_close(snapshot[:2], saved[:2], rtol=0, atol=0)
        resumed = driver(saved)
        self.assertEqual(expected, resumed.update(trajectories(resumed)))
        for a, b in zip(learner.export().weights, resumed.export().weights):
            np.testing.assert_array_equal(a, b)
        torch.testing.assert_close(learner.strategy.state(), resumed.strategy.state(), rtol=0, atol=0)
        frozen = resumed.strategy.state()
        raw = trajectories(resumed)[0][-1]
        self.assertNotIsInstance(raw[0], Record)
        resumed.update([[raw]])
        torch.testing.assert_close(frozen, resumed.strategy.state(), rtol=0, atol=0)
