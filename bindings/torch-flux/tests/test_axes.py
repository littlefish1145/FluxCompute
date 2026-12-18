import copy
import unittest

import torch
import torch_flux


class Axes(unittest.TestCase):
    def test_axes(self):
        torch.random.default_generator.manual_seed(123)
        for shape in [(5, 17, 9), (2, 0, 7), (3, 1, 1025), (33, 32, 17)]:
            base = torch.randn(shape)
            dev = base.to("flux")
            for x, y in [(base, dev), (base.transpose(0, 2)[1::2], dev.transpose(0, 2)[1::2]),
                         (base[:1].expand(4, -1, -1), dev[:1].expand(4, -1, -1))]:
                for dims in (0, -1, (0, 2), (1, -1), ()):
                    for op in (torch.sum, torch.mean):
                        for keep in (True, False):
                            with self.subTest(shape=shape, dims=dims, op=op, keep=keep):
                                ref = op(x, dim=dims, keepdim=keep)
                                val = op(y, dim=dims, keepdim=keep)
                                torch.testing.assert_close(val.cpu(), ref, equal_nan=True,
                                                           rtol=2e-5, atol=3e-5)
        with self.assertRaises(RuntimeError):
            dev.sum((1, -2))
        with self.assertRaises(IndexError):
            dev.mean(dim=3)
        scalar = torch.tensor(3.0).to("flux")
        torch.testing.assert_close(scalar.sum(dim=-1, keepdim=True).cpu(), torch.tensor(3.0))

    def test_linear_bias_training(self):
        torch.random.default_generator.manual_seed(33)
        net = torch.nn.Sequential(torch.nn.Linear(11, 19), torch.nn.SiLU(), torch.nn.Linear(19, 7))
        data = torch.randn(13, 11)
        labels = torch.randn(13, 7)

        def train(device):
            model = copy.deepcopy(net).to(device)
            x, target = data.to(device), labels.to(device)
            opt = torch.optim.SGD(model.parameters(), lr=0.05, foreach=False)
            history = []
            for _ in range(4):
                opt.zero_grad(set_to_none=True)
                delta = model(x) - target
                loss = (delta * delta).mean(dim=1).mean()
                loss.backward()
                history.extend([loss.detach(), *[p.grad for p in model.parameters()]])
                opt.step()
            return [v.detach().cpu() for v in [*history, *model.parameters()]]

        torch.testing.assert_close(train("flux"), train("cpu"), atol=3e-6, rtol=3e-5)
