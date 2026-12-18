import unittest

import torch
import torch_flux


class ScanTest(unittest.TestCase):
    def test_scan_gradient(self):
        torch.random.default_generator.manual_seed(88)
        for shape in [(), (0, 4), (1,), (11, 17), (2, 257, 3), (3, 1025), (1, 33, 513)]:
            data = torch.randint(-4, 5, (*shape, 2)).float() / 8
            grad = torch.randint(-4, 5, shape).float() / 8
            for axis in range(-max(1, len(shape)), 0):
                with self.subTest(shape=shape, axis=axis):
                    def run(device):
                        x = data.to(device)[..., 1].requires_grad_()
                        y = x.cumsum(axis)
                        dx, = torch.autograd.grad(y, x, grad.to(device))
                        return y.detach().cpu(), dx.cpu()
                    torch.testing.assert_close(run("flux"), run("cpu"), atol=0, rtol=0)

    def test_flip(self):
        x = torch.arange(105, dtype=torch.float32).view(3, 5, 7)
        for dims in [[], [1], [0, -1], [0, 1, 2]]:
            actual = x.to("flux").transpose(0, 1).flip(dims)
            torch.testing.assert_close(actual.cpu(), x.transpose(0, 1).flip(dims))
        with self.assertRaises(RuntimeError):
            x.to("flux").flip([1, -2])
        with self.assertRaises(IndexError):
            x.to("flux").cumsum(3)
