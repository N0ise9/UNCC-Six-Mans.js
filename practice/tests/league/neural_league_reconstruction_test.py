"""Motion reconstruction checks with independent RocketSim ground truth."""
from math import cos, sin
from unittest import TestCase, skipUnless

import numpy as np
import torch

from league_imitation import _targets
from league_inverse import Inverse, _predict, _synthetic, _transitions
from league_reconstruction import reconstruct
from tests.league.neural_league_replay_air_test import _coast
from simulation import Simulation, rs


def _controls():
    """Mirrored and diagonal flips at speed, mixed early/late replication."""
    sim = Simulation(471, 1, reference=True)
    car = sim._cars[0]
    rng = np.random.default_rng(7306)
    samples = []
    for speed in (-900, 0, 1200):
        for i in range(25):
            angle = i*np.pi/12
            pitch, yaw = (-cos(angle), sin(angle)) if i != 24 else (0., 0.)
            heading = rng.uniform(-2.25, 2.25)
            car.set_state(rs.CarState(pos=rs.Vec(0., -1200., 215.),
                                      vel=rs.Vec(speed*cos(heading), speed*sin(heading), 0.),
                                      rot_mat=rs.Angle(yaw=heading).as_rot_mat(), boost=50.,
                                      has_jumped=True, air_time=.3, air_time_since_jump=.2,
                                      is_on_ground=False))
            # Equivalent lateral dodge on yaw, roll or a combination of both.
            split = (i % 3)/2
            controls = rs.CarControls(throttle=.5, pitch=pitch, yaw=yaw*split,
                                      roll=yaw*(1.-split), jump=True, boost=bool(i % 2))
            car.set_controls(controls)
            rows = np.zeros((5, 58), dtype=np.float32)
            rows[:, 1] = 1
            rows[:, 9] = 93.
            rows[:, 38] = 1200.
            rows[:, 39] = 17.
            rows[:, 46] = 1.
            rows[:, 30] = .5
            rows[:, 33] = int(controls.boost)
            for part in (rows[:3], rows[3:]):
                s = car.get_state()
                f, r, u = s.rot_mat.as_tuple()
                qw = .5*(1+f[0]+r[1]+u[2])**.5
                part[:, 16:29] = (*s.pos.as_tuple(), *s.vel.as_tuple(),
                                  (r[2]-u[1])/(4*qw), (u[0]-f[2])/(4*qw),
                                  (f[1]-r[0])/(4*qw), qw, *s.ang_vel.as_tuple())
                sim._arena.step(4)
            rows[2+i%2:, 36 if i != 24 else 35] = 1.
            rows[:, 2] = len(samples)
            samples.append((rows, [pitch, yaw, 0.]))
    rows = torch.tensor(np.concatenate([pair[0] for pair in samples]))
    rows[:, 0] = torch.arange(len(rows))/30.
    return rows, torch.tensor([pair[1] for pair in samples])


class ReconstructionTests(TestCase):
    def test_boost_supervises_next_interval_only_and_ignores_missing_or_cut_rows(self):
        for size in (1, 2, 3):
            rows = torch.zeros(10, 16+42*size)
            rows[:, 0] = torch.arange(10)/30
            cars = rows[:, 16:].reshape(10, -1, 21)
            cars[:, :, 9] = 1.
            cars[2:4, 0, 17] = 1.
            cars[5, 0, 17] = torch.nan
            rows[7:, 2] = 2.
            rows[8:, 4] = 1.
            rows[9:, 6] = 1.
            expected = torch.tensor([0., 1., 1., 0., torch.nan, 0., *([torch.nan]*4)])
            a = _targets(rows)[0]
            old, copy = a.clone(), rows.clone()
            actual = reconstruct(rows, a)
            torch.testing.assert_close(actual[:, 0, 6], expected, equal_nan=True)
            torch.testing.assert_close(rows, copy, equal_nan=True)
            torch.testing.assert_close(a, old, equal_nan=True)
            self.assertTrue((actual[:6, 1:, 6] == 0).all())

    def test_dodge_impulses_and_centered_double_jump(self):
        rows, expected = _controls()
        y = reconstruct(rows, _targets(rows)[0]).reshape(-1, 5, 2, 8)
        self.assertTrue((y[:, 2, 0, 5] == 1).all())
        self.assertTrue((y[:, :, 0, 5].sum(-1) == 1).all())
        actual = y[:, 2, 0, 2:5]
        self.assertTrue(actual.isfinite().all())
        self.assertLess(float((expected-actual).abs().max()), .02)
        self.assertTrue(y[:, 3:, 0, 2:5].isnan().all())

    def test_ambiguous_impulse_is_not_a_dodge_direction(self):
        sample = _controls()[0][:5]
        for col, value in ((2, 4.), (6, 1.), (35, 1.), (36, 0.), (8, -1200.),
                           (38, -1300.), (19, 2300.), (27, -5.5)):
            rows = sample.clone()
            if col == 36:
                rows[:, col] = value
            else:
                rows[3:, col] = value
                if col == 8:
                    rows[3:, 9] = 200.
                if col == 38:
                    rows[3:, 39] = 210.
            y = reconstruct(rows, _targets(rows)[0])
            self.assertTrue(y[2, 0, 2:5].isnan().all(), col)

    def test_low_flight_after_neutral_jump_but_no_floor_touch_or_flip_credit(self):
        sample = torch.from_numpy(_coast())
        sample[:, 18] -= 700.
        sample[:, 35] = 1.
        a = _targets(sample)[0]
        self.assertTrue(a[:, 0, 2:5].isnan().all())
        new = reconstruct(sample, a)
        self.assertTrue((new[0, 0, 2:5] == 0).all())
        self.assertTrue(new[1:, 0, 2:5].isnan().all())
        for col, value in ((18, 17.), (36, 1.), (2, 13.), (8, -1000.)):
            rows = sample.clone()
            rows[1, col] = value
            self.assertTrue(reconstruct(rows, a)[0, 0, 2:5].isnan().all(), col)
        for n in (0, 1):
            self.assertEqual(reconstruct(sample[:n], a[:n]).shape, a[:n].shape)
        with self.assertRaises(ValueError):
            reconstruct(sample, a.flatten(0, 1))


class InverseTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.random = torch.random.get_rng_state()
        cls.model = Inverse.fit("cpu")

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_clean_unknown_controls_validation_and_checkpoint(self):
        self.assertTrue(torch.equal(self.random, torch.random.get_rng_state()))
        self.assertTrue(self.model.enabled)
        m = Inverse.restore(self.model.state(), "cpu")
        self.assertTrue(torch.equal(self.random, torch.random.get_rng_state()))
        x, y = _synthetic(2048, 305619)
        prediction = _predict(m.models, x)
        self.assertGreater(float(prediction.isfinite().float().mean()), .95)
        self.assertTrue((torch.nanquantile((prediction-y).abs(), .95, dim=0) < .065).all())
        torch.testing.assert_close(_predict(self.model.models, x), prediction, equal_nan=True)

    def test_gate_and_cuts_preserve_unknowns(self):
        frames = torch.tensor(_coast())
        a = _targets(frames)[0]
        a[0, 0, 2] = torch.nan
        a[0, 0, 3] = .5
        old = a.clone()
        state = self.model.state()
        failed = dict(state, report=dict(state["report"], p95=[.4, .1, .1]))
        m = Inverse.restore(failed, "cpu")
        self.assertFalse(m.enabled)
        torch.testing.assert_close(m.apply(frames, a), old, equal_nan=True)
        v = self.model.apply(frames, a)
        self.assertLess(abs(v[0, 0, 2].item()), .04)
        self.assertEqual(v[0, 0, 3].item(), .5)
        self.assertTrue(v[1:, :, 2:5].isnan().all())
        torch.testing.assert_close(old, a, equal_nan=True)
        for idx, col, value in ((1, 2, 13.), (1, 8, -1000.), (2, 36, 1.), (2, 16, 400.)):
            cut = frames.clone()
            cut[idx:, col] = value
            if col == 8:
                cut[idx:, 9] = 800.
            self.assertTrue(self.model.apply(cut, a)[0, 0, 2].isnan(), col)

    def test_known_slow_flights_missing_from_the_physics_labels(self):
        # A slow-moving car gives too little translation to resolve the
        # packet interval from position alone. Include duplicate network
        # bodies, a new segment per example and a measured time different
        # from the underlying physics time.
        n = 1536
        packets, _, truth = _transitions(n, 319885, max_velocity=100.)
        rows = torch.zeros(n*3, 58)
        rows[:, 0] = torch.arange(n*3)/30.
        rows[:, 1] = 1
        rows[:, 2] = torch.arange(n).repeat_interleave(3)
        rows[:, 9] = 93.
        rows[:, 16:29] = packets[:, [0, 0, 1]].reshape(-1, 13)
        rows[:, 38] = 1700.
        rows[:, 39] = 17.
        rows[:, 46] = 1.
        base = reconstruct(rows, _targets(rows)[0])
        self.assertTrue(base[..., 2:5].isnan().all())
        labels = self.model.apply(rows, base)
        self.assertTrue(labels.reshape(n, 3, 2, 8)[:, 1:, :, 2:5].isnan().all())
        err = (labels[::3, 0, 2:5]-truth).abs()
        self.assertTrue((err.isfinite().sum(0) > 1200).all())
        self.assertTrue((torch.nanquantile(err, .95, dim=0) < .06).all())

    @skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_device_parity(self):
        model = Inverse.restore(self.model.state(), "cuda")
        rows = torch.tensor(_coast())
        labels = _targets(rows)[0]
        labels[:, :, 2:5] = torch.nan
        actual = model.apply(rows.cuda(), labels.cuda())
        torch.testing.assert_close(actual.cpu(), self.model.apply(rows, labels), equal_nan=True,
                                   atol=.001, rtol=.001)
        rows = _controls()[0]
        labels = _targets(rows)[0]
        torch.testing.assert_close(reconstruct(rows.cuda(), labels.cuda()).cpu(),
                                   reconstruct(rows, labels), equal_nan=True, atol=.001, rtol=.001)
