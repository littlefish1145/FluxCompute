import unittest
import torch
import torch_flux


class Masks(unittest.TestCase):
    def setUp(self):
        torch.random.default_generator.manual_seed(352)

    def test_comparison(self):
        for dtype in (torch.int32, torch.int64, torch.float32, torch.bool):
            x = torch.randint(-4, 5, (7, 5)).to(dtype)
            b = torch.randint(-4, 5, (7,)).to(dtype)
            if dtype == torch.float32:
                x[0, 0] = torch.nan
                b[1] = -torch.inf
            if dtype == torch.int64:
                x[0, 0] = -(2**48)
                b[1] = 2**40
            for op in (torch.eq, torch.ne, torch.lt, torch.le, torch.gt, torch.ge):
                with self.subTest(dtype=dtype, op=op):
                    a = x.to("flux").T
                    torch.testing.assert_close(op(a, b.to("flux")).cpu(), op(x.T, b))
                    torch.testing.assert_close(op(a, 1).cpu(), op(x.T, 1))
            torch.testing.assert_close(x.to("flux").logical_not().cpu(), x.logical_not())

    def test_boolean_logic(self):
        a, b = torch.rand(7, 1) > .4, torch.rand(1, 5) > .6
        for op in (torch.logical_and, torch.logical_or, torch.logical_xor,
                   torch.bitwise_and, torch.bitwise_or, torch.bitwise_xor):
            torch.testing.assert_close(op(a.to("flux"), b.to("flux")).cpu(), op(a, b))
        torch.testing.assert_close((~a.to("flux")).cpu(), ~a)
        x = torch.randn(7, 5)
        mask = (a.to("flux") & ~b.to("flux"))
        torch.testing.assert_close(torch.where(mask, 0., x.to("flux")).cpu(), torch.where(a & ~b, 0., x))
        with self.assertRaises(RuntimeError):
            torch.where(a, torch.tensor(0.), x.to("flux"))
        empty = torch.empty(0, 7).to("flux")
        self.assertEqual((empty < 0).shape, (0, 7))

    def test_where(self):
        x, y = torch.randn(7, 3), torch.randn(1, 7)
        mask = torch.rand(3, 1) > .4
        g = torch.randn(3, 7)
        def run(dev):
            a, b = [t.to(dev).detach().requires_grad_() for t in (x,y)]
            out = torch.where(mask.to(dev), a.T, b)
            grads = torch.autograd.grad(out, (a,b), g.to(dev))
            return [t.detach().cpu() for t in (out,*grads)]
        torch.testing.assert_close(run("flux"), run("cpu"))

    def test_fill(self):
        mask = torch.rand(1, 7) < .5
        x = torch.randn(3, 7)
        a = x.to("flux").requires_grad_()
        out = a.masked_fill(mask.to("flux"), -torch.inf)
        torch.testing.assert_close(out.detach().cpu(), x.masked_fill(mask, -torch.inf))
        out.sum().backward()
        torch.testing.assert_close(a.grad.cpu(), torch.ones_like(x).masked_fill(mask, 0))
        a = x.to("flux")
        a[:, 1::2].masked_fill_(mask[:, 1::2].to("flux"), 2.)
        x[:, 1::2].masked_fill_(mask[:, 1::2], 2.)
        torch.testing.assert_close(a.cpu(), x)

    def test_bool_attention(self):
        data = [torch.randn(2, 3, 9, 8) for _ in range(3)]
        mask = torch.rand(9, 9) > .25
        mask[2] = False
        g = torch.randn_like(data[0])
        def run(dev):
            args = [x.to(dev).detach().requires_grad_() for x in data]
            y = torch.nn.functional.scaled_dot_product_attention(*args, attn_mask=mask.to(dev))
            grads = torch.autograd.grad(y, args, g.to(dev))
            return [t.detach().cpu() for t in (y, *grads)]
        torch.testing.assert_close(run("flux"), run("cpu"), rtol=3e-5, atol=2e-5)
