import unittest
import torch
import torch_flux


class Join(unittest.TestCase):
    def setUp(self):
        torch.random.default_generator.manual_seed(758)

    def test_cat(self):
        for dtype in [torch.bool, torch.uint8, torch.float16, torch.float32, torch.bfloat16,
                      torch.int32, torch.int64, torch.uint32]:
            tensors = [torch.randint(0, 4, (n, 7)).to(dtype) for n in [3, 0, 5, 1, 9]]
            if dtype == torch.bool:
                tensors[0] = ~tensors[0]
            expected = torch.cat([t.T for t in tensors], dim=-1)
            actual = torch.cat([t.to("flux").T for t in tensors], dim=-1)
            torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        a = torch.randn(3, 5)
        mixed = [torch.empty(0), a.half(), a]
        torch.testing.assert_close(torch.cat([x.to("flux") for x in mixed]).cpu(), torch.cat(mixed))
        x = a.to("flux")
        single = torch.cat([x])
        single.zero_()
        torch.testing.assert_close(x.cpu(), a)
        with self.assertRaises(RuntimeError):
            torch.cat([x, x.T])

    def test_join_gradients(self):
        x, g = torch.randn(7, 11), torch.randn(7, 11)
        for op in [lambda t: torch.cat(t.split([2, 0, 5]), dim=0),
                   lambda t: torch.cat(t.chunk(3, dim=1), dim=1),
                   lambda t: torch.stack([t, t], dim=-1),
                   lambda t: torch.cat([t, t], dim=1)]:
            def run(dev):
                a = x.to(dev).detach().requires_grad_()
                y = op(a)
                dy = g.to(dev) if y.shape == a.shape else torch.ones(y.shape).to(dev)
                grad, = torch.autograd.grad(y, a, dy)
                return y.detach().cpu(), grad.cpu()
            torch.testing.assert_close(run("flux"), run("cpu"))

    def test_partial_split(self):
        x = torch.randn(3, 7).to("flux").requires_grad_()
        x.chunk(3, 1)[1].sum().backward()
        expected = torch.zeros(3, 7)
        expected[:, 3:6] = 1
        torch.testing.assert_close(x.grad.cpu(), expected)
