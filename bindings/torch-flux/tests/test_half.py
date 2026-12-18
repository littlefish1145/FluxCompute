import unittest
import torch
import torch_flux


class HalfGemm(unittest.TestCase):
    def setUp(self):
        torch.random.default_generator.manual_seed(829)

    def test_half_gradients(self):
        for shape in [(3, 5, 7), (16, 48, 32), (32, 64, 128), (11, 0, 3)]:
            m, k, n = shape
            for batch in [(), (3,)]:
                x = torch.randn(*batch, m, k).half()
                w = torch.randn(*batch, n, k).half()
                g = torch.randn(*batch, m, n).half()
                def run(device, dtype):
                    a, b = [v.to(dtype).to(device).requires_grad_() for v in (x, w)]
                    op = torch.bmm if batch else torch.mm
                    y = op(a, b.transpose(-1, -2))
                    grads = torch.autograd.grad(y, (a, b), g.to(dtype).to(device))
                    return [t.detach().cpu().half() for t in (y, *grads)]
                with self.subTest(shape=shape, batch=batch):
                    torch.testing.assert_close(run("flux", torch.float16), run("cpu", torch.float32),
                                               rtol=0.0011, atol=0.0001)

    def test_half_affine(self):
        for m, k, n in [(17, 7, 9), (32, 48, 64), (2, 0, 5)]:
            x, w = torch.randn(m, k).half(), torch.randn(n, k).half()
            bias = torch.randn(n).half()
            a, b, c = [v.to("flux") for v in (x, w, bias)]
            for alpha, beta in [(0.5, -0.25), (0.0, 1.0), (1.0, 0.0)]:
                expected = torch.addmm(bias.float(), x.float(), w.float().T, alpha=alpha, beta=beta)
                actual = torch.addmm(c, a, b.T, alpha=alpha, beta=beta)
                torch.testing.assert_close(actual.cpu(), expected.half(), rtol=0.0011, atol=0.0001)
            y = torch.nn.functional.linear(a, b, c)
            torch.testing.assert_close(y.cpu(), (x.float() @ w.float().T + bias.float()).half(),
                                       rtol=0.0011, atol=0.0001)
