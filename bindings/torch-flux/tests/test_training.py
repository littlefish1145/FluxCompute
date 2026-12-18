import unittest

import torch
import torch_flux


class ActivationTraining(unittest.TestCase):
    def test_unary_strides(self):
        x = torch.linspace(-6, 6, 77).reshape(7, 11)
        for op in (torch.abs, torch.neg, torch.rsqrt):
            data = x.abs() + 0.25 if op == torch.rsqrt else x
            actual = op(data.to("flux").T[1::2])
            self.assertEqual(actual.device.type, "flux")
            torch.testing.assert_close(actual.cpu(), op(data.T[1::2]))

    def test_activation_gradients(self):
        torch.random.default_generator.manual_seed(314)
        for op in (torch.nn.functional.silu, torch.sigmoid, torch.tanh):
            with self.subTest(op=op):
                x = torch.randn(19, 7) * 8
                grad = torch.randn_like(x)
                def run(device):
                    leaf = x.to(device).T.requires_grad_()
                    out = op(leaf)
                    dx, = torch.autograd.grad(out, leaf, grad.to(device).T)
                    self.assertEqual(dx.device.type, device)
                    return out.detach().cpu(), dx.cpu()
                torch.testing.assert_close(run("flux"), run("cpu"), atol=2e-6, rtol=2e-5)

    def test_mlp(self):
        torch.random.default_generator.manual_seed(8)
        inputs = [torch.randn(5, 13), torch.randn(13, 21), torch.randn(21, 3)]
        def run(device):
            x, a, b = leaves = [v.to(device).requires_grad_() for v in inputs]
            y = torch.nn.functional.silu(x @ a) @ b
            grads = torch.autograd.grad(y.mean(), leaves)
            return [t.detach().cpu() for t in (y, *grads)]
        torch.testing.assert_close(run("flux"), run("cpu"), atol=2e-5, rtol=2e-5)

    def test_training_steps(self):
        torch.random.default_generator.manual_seed(22)
        x, a, b, target = [torch.randn(*s) * 0.3 for s in
                           [(12, 9), (9, 15), (15, 4), (12, 4)]]

        def train(device):
            inputs, labels = x.to(device), target.to(device)
            w, v = (torch.nn.Parameter(t.clone().to(device)) for t in (a, b))
            optimizer = torch.optim.SGD([w, v], lr=0.1, foreach=False)
            losses = []
            for _ in range(5):
                optimizer.zero_grad(set_to_none=True)
                diff = torch.nn.functional.silu(inputs @ w) @ v - labels
                loss = (diff * diff).mean()
                loss.backward()
                optimizer.step()
                losses.append(loss.detach())
            return [t.detach().cpu() for t in (*losses, w, v)]

        actual = train("flux")
        self.assertLess(actual[4].item(), actual[0].item())
        torch.testing.assert_close(actual, train("cpu"), atol=2e-6, rtol=2e-5)

    def test_add_inplace_alias(self):
        x = torch.arange(12, dtype=torch.float32).reshape(3, 4).to("flux")
        alias = x.T
        version = x._version
        x.add_(x, alpha=2)
        self.assertEqual(x._version, version + 1)
        torch.testing.assert_close(alias.cpu(), 3 * torch.arange(12, dtype=torch.float32).reshape(3, 4).T)
        with self.assertRaises(RuntimeError):
            alias.add_(alias)
