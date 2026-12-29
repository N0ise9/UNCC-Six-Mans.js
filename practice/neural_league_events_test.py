"""Native v3 Soccar event attribution at the actual league control cadence."""
from unittest import TestCase, skipUnless

import torch

from gpu_fields import Fields, LIBRARY


def starts(n, size):
    data = torch.zeros(n, 9+19*2*size)
    data[:, 1:3] = torch.tensor([3200., 93.])
    cars = data[:, 9:].view(n, 2*size, 19)
    cars[..., 0] = torch.tensor([-3000., -2100., -1200., 1200., 2100., 3000.])[:2*size]
    cars[..., 1] = 850.
    cars[..., 2] = 17.
    cars[..., 9] = cars[..., 13] = cars[..., 17] = 1.
    return data, cars


@skipUnless(LIBRARY.name == "norm_gpu_v3.dll" and LIBRARY.is_file() and torch.cuda.is_available(),
            "Requires the v3 CUDA simulator")
class NativeLeagueEvents(TestCase):
    def test_every_attacker_and_target_pair_in_both_halves_of_a_captured_step(self):
        for size in (1, 2, 3):
            # Includes all opposing seat offsets and friendly contacts on both
            # teams. A supersonic demo occurs before the midpoint, a slower
            # bump after it. Reading the midpoint cannot consume either event.
            cases = [(a, b, v) for a in range(2*size) for b in range(2*size)
                     if a != b for v in (2300., 1200.)]
            n = len(cases)
            data, cars = starts(n, size)
            expected = torch.zeros(n, 2*size, 3)
            fast = torch.zeros(n, 2*size)
            controls = torch.zeros(n, 2*size, 8)
            for i, (actor, target, speed) in enumerate(cases):
                cars[i, actor, 0] = -260.
                cars[i, actor, 3] = speed
                cars[i, target, 0] = 0.
                controls[i, actor, 0] = 1.
                fast[i, actor] = speed == 2300.
                if actor//size != target//size:
                    if speed == 2300.:
                        expected[i, actor, 0] = expected[i, target, 1] = 1.
                    else:
                        expected[i, actor, 2] = 1.
            with self.subTest(size=size), torch.cuda.stream(torch.cuda.Stream()), Fields(n, size, 14) as f:
                self.assertIsNotNone(f.events)
                command = controls.to(f.device)
                midpoint = torch.empty_like(f.events)

                def step():
                    f.half_step(command, False)
                    midpoint.copy_(f.events)
                    f.half_step(command, True)

                step()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=f.stream):
                    step()
                f.load(data, 142)
                self.assertFalse(f.events.any())
                graph.replay()
                torch.testing.assert_close(f.events[..., 5].cpu(), fast)
                self.assertFalse(f.events[..., :3].any())
                graph.replay()
                torch.testing.assert_close(midpoint[..., :2].cpu(), expected[..., :2])
                self.assertFalse(midpoint[..., 2].any())
                torch.testing.assert_close(f.events[..., :3].cpu(), expected)
                torch.testing.assert_close(f.cars[..., 18].cpu(), expected[..., 1])
                # Alternate post-goal and new-match resets immediately after a hit.
                seeds = torch.arange(n, device=f.device)
                f.reset((1+seeds%2).byte(), seeds)
                self.assertFalse(f.events.any())
                graph.replay()
                self.assertFalse(f.events[..., :5].any())
                f.load(data, 142)
                f.step(command)
                f.step(command)
                torch.testing.assert_close(f.events[..., :3].cpu(), expected)
                f.step(command)
                self.assertFalse(f.events[..., :3].any())

    def test_demolition_respawn_refill_does_not_award_a_pickup(self):
        data, cars = starts(1, 2)
        cars[0, 0, 0], cars[0, 0, 3], cars[0, 2, 0] = -260., 2300., 0.
        with torch.cuda.stream(torch.cuda.Stream()), Fields(1, 2, 14) as f:
            f.load(data, 142)
            controls = f.cars.new_zeros((1, 4, 8))
            controls[0, 0, 0] = 1.
            f.step(controls)
            f.step(controls)
            self.assertEqual(f.events[0, 2, 1], 1.)
            self.assertEqual(f.cars[0, 2, 18], 1.)
            before = f.cars[0, 2, 15].clone()
            controls.zero_()
            during = torch.zeros_like(f.events[0, 2])
            for _ in range(50):
                f.step(controls)
                during.add_(f.events[0, 2])
            self.assertFalse(f.cars[0, 2, 18])
            self.assertGreater(f.cars[0, 2, 15], before)
            self.assertFalse(during.any())

    def test_pad_gain_reports_only_accepted_fuel_and_empty_boost_is_not_spending(self):
        data, cars = starts(8, 2)
        cars[:6:2, 0, :2] = torch.tensor([0., -2816.])
        cars[1:6:2, 0, :2] = torch.tensor([-3072., 4096.])
        cars[2:4, 0, 18] = 94.
        cars[4:6, 0, 18] = 100.
        cars[6:, 0, :2] = torch.tensor([[-100., 750.], [100., 750.]])
        cars[6, 0, 18] = 25.
        with torch.cuda.stream(torch.cuda.Stream()), Fields(8, 2, 14) as f:
            f.load(data, 142)
            controls = f.cars.new_zeros((8, 4, 8))
            controls[6:, 0, 6] = 1.
            for second in (False, True):
                f.half_step(controls, second)
                torch.testing.assert_close(f.events[:, 0, 3].cpu(),
                                           torch.tensor([12., 100., 6., 6., 0., 0., 0., 0.]))
                torch.testing.assert_close(f.events[6:, 0, 6].cpu(), torch.tensor([1., 0.]))
            f.step(controls)
            self.assertFalse(f.events[:, 0, 3].any())

    def test_directional_flip_is_one_event_and_a_straight_double_jump_is_not(self):
        data, cars = starts(3, 2)
        cars[:, 0, 0] = 0.
        with torch.cuda.stream(torch.cuda.Stream()), Fields(3, 2, 14) as f:
            f.load(data, 142)
            controls = f.cars.new_zeros((3, 4, 8))
            controls[0, 0, 2] = -1.
            controls[1, 0, 3] = .9
            for tick in range(9):
                controls[:, 0, 5] = float(tick in (0, 1, 4, 5))
                for second in (False, True):
                    f.half_step(controls, second)
                    expected = torch.tensor([1., 1., 0.]) if tick == 4 else torch.zeros(3)
                    torch.testing.assert_close(f.events[:, 0, 4].cpu(), expected)
            self.assertTrue((f.cars[:, 0, 2] > 100.).all())
