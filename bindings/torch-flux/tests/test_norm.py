import copy
import unittest

import torch
import torch_flux


class Normalization(unittest.TestCase):
    def setUp(self):
        torch.random.default_generator.manual_seed(128)

    def test_layer_norm(self):
        for shape, dims in [((3, 5, 13), 1), ((2, 7, 9), 2), ((9,), 1),
                            ((0, 3, 7), 2), ((2, 1), 1), ((4, 1025), 1)]:
            data = torch.randn(*shape, 2)
            grad = torch.randn(*shape)
            normalized = shape[-dims:]
            params = [torch.randn(normalized) for _ in range(2)]
            for affine in (0, 1, 2):
                def run(device):
                    x = data.to(device)[..., 1].requires_grad_()
                    args = [v.to(device).requires_grad_() for v in params[:affine]]
                    y, mean, inv = torch.native_layer_norm(
                        x, normalized, *(args + [None] * (2-affine)), 1e-5)
                    grads = torch.autograd.grad(y, [x, *args], grad.to(device))
                    return [t.detach().cpu() for t in (y, mean, inv, *grads)]
                with self.subTest(shape=shape, affine=affine):
                    torch.testing.assert_close(run("flux"), run("cpu"), rtol=1e-4, atol=1e-4)

    def test_softmax_gradient(self):
        for shape in [(), (5, 1), (3, 0), (5, 7, 33), (4, 1025)]:
            x, g = torch.randn(shape), torch.randn((*shape, 2))
            def run(device):
                t = x.to(device).requires_grad_()
                out = t.softmax(-1)
                return torch.autograd.grad(out, t, g.to(device)[..., 1])[0].cpu()
            torch.testing.assert_close(run("flux"), run("cpu"), atol=1e-6, rtol=2e-5)

    def test_normalized_classifier(self):
        model = torch.nn.Sequential(torch.nn.Linear(13, 32), torch.nn.LayerNorm(32),
                                    torch.nn.SiLU(), torch.nn.Linear(32, 7), torch.nn.Softmax(-1))
        data, target = torch.randn(16, 13), torch.randn(16, 7)
        def train(device):
            net = copy.deepcopy(model).to(device)
            opt = torch.optim.SGD(net.parameters(), lr=0.1, foreach=False)
            x, y = data.to(device), target.to(device)
            trace = []
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                loss = (net(x) * y).mean()
                loss.backward()
                trace.extend([loss.detach(), *[p.grad for p in net.parameters()]])
                opt.step()
            return [v.detach().cpu() for v in [*trace, *net.parameters()]]
        torch.testing.assert_close(train("flux"), train("cpu"), atol=2e-6, rtol=2e-5)

    def test_fused_rows(self):
        for shape in [(7, 1), (11, 3, 17), (9, 1025), (131, 1), (131, 13), (133, 31), (135, 63)]:
            x = torch.randn(shape)
            g = torch.randn(shape)
            w, b = torch.randn(shape[1:]), torch.randn(shape[1:])
            def run(device):
                z, a, c = [v.to(device).requires_grad_() for v in (x, w, b)]
                grad = g.to(device)
                start = torch_flux.memory_stats()["dispatches"]
                y, m, r = torch.native_layer_norm(z, shape[1:], a, c, 1e-4)
                if device == "flux":
                    self.assertEqual(torch_flux.memory_stats()["dispatches"] - start, 1)
                grads = torch.autograd.grad(y, (z, a, c), grad)
                p = z.softmax(-1)
                start = torch_flux.memory_stats()["dispatches"]
                dx, = torch.autograd.grad(p, z, grad)
                if device == "flux":
                    self.assertEqual(torch_flux.memory_stats()["dispatches"] - start, 1)
                return [t.detach().cpu() for t in (y, m, r, *grads, dx)]
            torch.testing.assert_close(run("flux"), run("cpu"), rtol=1e-4, atol=1e-4)

    def test_short_rows_do_not_share_state(self):
        x = torch.randn(131, 13)
        x[1].fill_(-torch.inf)
        x[2, 0] = torch.inf
        x[4, 2] = torch.nan
        x[-1, 3] = 1e20
        for op in [torch.softmax, torch.ops.aten._safe_softmax.default]:
            expected = op(x, -1)
            actual = op(x.to("flux"), -1)
            torch.testing.assert_close(actual.cpu(), expected, equal_nan=True)
