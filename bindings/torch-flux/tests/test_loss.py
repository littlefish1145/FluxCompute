import copy
import unittest

import torch
import torch.nn.functional as F
import torch_flux


class Loss(unittest.TestCase):
    def setUp(self):
        torch.random.default_generator.manual_seed(810)

    def test_log_softmax(self):
        for shape in [(0, 7), (1, 1), (3, 513), (7, 8192)]:
            x = torch.randn(shape) * 200
            if shape[1] > 500:
                x[0, :2] = torch.tensor([10000., -10000.])
                x[1] = -torch.inf
            g = torch.randn_like(x)
            def run(dev):
                a = x.to(dev).requires_grad_()
                y = a.log_softmax(-1)
                grad, = torch.autograd.grad(y, a, g.to(dev))
                return y.detach().cpu(), grad.cpu()
            torch.testing.assert_close(run("flux"), run("cpu"), equal_nan=True,
                                       atol=2e-4, rtol=2e-5)

    def test_cross_entropy(self):
        for n, c in [(0, 3), (1, 7), (17, 31), (513, 257)]:
            x = torch.randn(c, n) * 3
            ids = torch.randint(c, (2*n,))
            ids[::6] = -100
            for reduction in ("sum", "none", "mean"):
                g = torch.randn(n) if reduction == "none" else torch.randn(())
                for w in (None, torch.rand(c)):
                    def run(dev):
                        a = x.to(dev).T.requires_grad_()
                        y = F.cross_entropy(a, ids.to(dev)[::2], weight=None if w is None else w.to(dev),
                                            reduction=reduction)
                        grad, = torch.autograd.grad(y, a, g.to(dev))
                        return y.detach().cpu(), grad.cpu()
                    with self.subTest(n=n, reduction=reduction, weighted=w is not None):
                        torch.testing.assert_close(run("flux"), run("cpu"), rtol=3e-5,
                                                   atol=1e-5, equal_nan=True)

    def test_nll(self):
        x = torch.randn(4, 7)
        ids = torch.tensor([1, 6, 3, 1])
        w = torch.rand(7)
        for red in range(3):
            def run(dev):
                return tuple(t.cpu() for t in torch.ops.aten.nll_loss_forward(
                    x.to(dev), ids.to(dev), w.to(dev), red, 6))
            torch.testing.assert_close(run("flux"), run("cpu"))
        for label in [-1, 7, 2**32 + 1]:
            with self.assertRaisesRegex(RuntimeError, "target out of range"):
                F.nll_loss(x.to("flux"), torch.full((4,), label).to("flux"))

    def test_token_training(self):
        model = torch.nn.Sequential(torch.nn.Embedding(31, 32),
            torch.nn.TransformerEncoderLayer(32, 4, 64, dropout=0., batch_first=True,
                                             activation="gelu"), torch.nn.Linear(32, 31))
        batches = [torch.randint(31, (2, n)) for n in (9, 17)]
        def run(dev):
            net = copy.deepcopy(model).to(dev)
            opt = torch.optim.AdamW(net.parameters(), foreach=False, fused=False)
            trace = []
            for batch in batches:
                opt.zero_grad(set_to_none=True)
                logits = net(batch.to(dev))
                loss = F.cross_entropy(logits.flatten(0, 1), batch.flatten().to(dev))
                loss.backward()
                trace.extend([loss.detach(), net[0].weight.grad, net[-1].weight.grad])
                opt.step()
            return [t.detach().cpu() for t in [*trace, net[-1].weight]]
        torch.testing.assert_close(run("flux"), run("cpu"), rtol=3e-4, atol=3e-5)

    def test_amp(self):
        x, labels = torch.randn(31, 33), torch.randint(33, (31,))
        a = x.to("flux").requires_grad_()
        with torch.autocast("flux"):
            y = F.cross_entropy(a.half(), labels.to("flux"))
        y.backward()
        b = x.half().float().requires_grad_()
        ref = F.cross_entropy(b, labels)
        ref.backward()
        torch.testing.assert_close(y.detach().cpu(), ref.detach())
        torch.testing.assert_close(a.grad.cpu(), b.grad.half().float(), atol=1e-5, rtol=1e-3)
