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

    def test_float_cast(self):
        x = torch.tensor([0., -0., 1., -13.25, 1e-6, 65504., 1e6,
                          float("inf"), -float("inf"), float("nan"), 0.1])
        actual = x.to("flux").half().float().cpu()
        torch.testing.assert_close(actual, x.half().float(), equal_nan=True, atol=0, rtol=0)
        x = torch.randn(5, 9)
        device = x.to("flux")[:, 1::2].half()
        for op in (torch.sum, torch.mean):
            for dtype in (torch.float16, torch.float32):
                torch.testing.assert_close(op(device, 0, dtype=dtype).cpu(),
                                           op(x[:, 1::2].half(), 0, dtype=dtype))

    def test_mixed_adamw(self):
        import copy
        model = torch.nn.Linear(64, 32)
        batches = [(torch.randn(32, 64), torch.randn(32, 32)) for _ in range(4)]
        def train(device, amp=False):
            layer = copy.deepcopy(model).to(device)
            opt = torch.optim.AdamW(layer.parameters(), lr=0.001, foreach=False, fused=False)
            trace = []
            for features, target in batches:
                opt.zero_grad(set_to_none=True)
                if amp:
                    with torch.autocast(device):
                        pred = layer(features.to(device)).float()
                else:
                    pred = torch.nn.functional.linear(features.to(device).half(),
                        layer.weight.half(), layer.bias.half()).float()
                delta = pred - target.to(device)
                loss = (delta * delta).mean()
                loss.backward()
                trace.extend([loss.detach(), layer.weight.grad, layer.bias.grad])
                opt.step()
            for param in layer.parameters():
                trace.extend([param.detach(), opt.state[param]["exp_avg"], opt.state[param]["exp_avg_sq"]])
            return [v.cpu() for v in trace]
        expected = train("cpu")
        for amp in (False, True):
            torch.testing.assert_close(train("flux", amp), expected, rtol=2e-3, atol=4e-5)

    def test_autocast(self):
        x = torch.randn(17, 64).to("flux")
        layer = torch.nn.Linear(64, 32).to("flux")
        with torch.autocast("flux"):
            y = layer(x)
            self.assertEqual(y.dtype, torch.float16)
            before = torch_flux.memory_stats()["dispatches"]
            layer(x)
            self.assertEqual(torch_flux.memory_stats()["dispatches"] - before, 2)
            self.assertEqual(y.mean().dtype, torch.float32)
            self.assertEqual(y.sum(dtype=torch.float16).dtype, torch.float16)
            self.assertEqual(y.softmax(-1).dtype, torch.float32)
            self.assertEqual(torch.nn.functional.silu(y).dtype, torch.float32)
            product = torch.mm(x, layer.weight.T)
            self.assertEqual(product.dtype, torch.float16)
        expected = x.cpu().half() @ layer.weight.detach().cpu().half().T
        torch.testing.assert_close(product.detach().cpu(), expected, rtol=0.002, atol=1e-4)
        self.assertEqual(layer(x).dtype, torch.float32)

    def test_half_map(self):
        for n in [0, 1, 513, 3168]:
            x, y = torch.randn(n).half(), torch.randn(n).half()
            if n > 1:
                x[:3] = torch.tensor([float("inf"), float("nan"), -1.])
                y[:3] = 0
            a, b = x.to("flux"), y.to("flux")
            for op in (torch.add, torch.sub, torch.mul, torch.div):
                kwargs = dict(alpha=0.5) if op in (torch.add, torch.sub) else {}
                before = torch_flux.memory_stats()["dispatches"]
                result = op(a, b, **kwargs)
                self.assertEqual(torch_flux.memory_stats()["dispatches"] - before, int(n > 0))
                expected = op(x.float(), y.float(), **kwargs).half()
                torch.testing.assert_close(result.cpu(), expected, equal_nan=True)
            a.add_(b)
            torch.testing.assert_close(a.cpu(), x + y, equal_nan=True)
