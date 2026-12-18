import unittest
import torch
import torch_flux


class OptimizerTest(unittest.TestCase):
    def setUp(self):
        torch.random.default_generator.manual_seed(404)

    def test_adamw(self):
        for shape in [(), (0,), (7, 13), (64, 128)]:
            initial = torch.randn(shape)
            gradients = [torch.randn(shape) for _ in range(6)]
            def run(device):
                p = torch.nn.Parameter(initial.clone().to(device))
                opt = torch.optim.AdamW([p], lr=0.003, betas=(0.8, 0.95),
                                        weight_decay=0.04, foreach=False, fused=False)
                trace = []
                for grad in gradients:
                    p.grad = grad.to(device)
                    opt.step()
                    state = opt.state[p]
                    trace.extend(t.detach().cpu().clone() for t in
                                 (p, state["exp_avg"], state["exp_avg_sq"], state["step"]))
                return trace
            with self.subTest(shape=shape):
                torch.testing.assert_close(run("flux"), run("cpu"), atol=3e-6, rtol=2e-5)

    def test_inplace(self):
        x, a, b = torch.randn(3, 11), torch.randn(11, 3), torch.rand(3, 11) + 0.25
        for op in [lambda t, u, v: t.lerp_(u, 0.75), lambda t, u, v: t.mul_(u),
                   lambda t, u, v: t.mul_(0.75), lambda t, u, v: t.add_(0.25),
                   lambda t, u, v: t.addcmul_(u, v, value=-0.5),
                   lambda t, u, v: t.addcdiv_(u, v, value=0.2)]:
            dst = x.to("flux")
            alias, version = dst.T, dst._version
            op(dst, a.to("flux").T, b.to("flux"))
            self.assertEqual(dst._version, version + 1)
            torch.testing.assert_close(alias.cpu(), op(x.clone(), a.T, b).T)

    def test_explicit_overloads(self):
        for n in (13, 1024):
            a = torch.randn(n)
            b = torch.rand(n) + 0.1
            x = torch.randn(n)
            for op in (lambda d, u, v: torch.ops.aten.mul_.Scalar(d, 0.75),
                       lambda d, u, v: torch.ops.aten.add_.Scalar(d, -0.5, 2),
                       lambda d, u, v: torch.ops.aten.mul_.Tensor(d, u),
                       lambda d, u, v: torch.ops.aten.add_.Tensor(d, u, alpha=0.3),
                       lambda d, u, v: torch.ops.aten.lerp_.Scalar(d, u, 0.3),
                       lambda d, u, v: torch.ops.aten.addcmul_.default(d, u, v, value=0.25),
                       lambda d, u, v: torch.ops.aten.addcdiv_.default(d, u, v, value=-0.1)):
                dst = x.to("flux")
                view, version = dst.view(-1), dst._version
                op(dst, a.to("flux"), b.to("flux"))
                self.assertEqual(dst._version, version + 1)
                torch.testing.assert_close(view.cpu(), op(x.clone(), a, b))
