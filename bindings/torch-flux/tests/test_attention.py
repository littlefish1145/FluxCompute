import unittest
import torch
import torch_flux


class Attention(unittest.TestCase):
    def setUp(self):
        torch.random.default_generator.manual_seed(71)

    def test_bmm(self):
        for batch, m, k, n in [(0, 5, 3, 7), (3, 0, 2, 1), (3, 4, 0, 5),
                               (5, 11, 19, 7), (3, 64, 32, 68), (2, 65, 80, 96)]:
            left = torch.randn(1, m, 2*k+1)
            right = torch.randn(batch, n, k)
            grad = torch.randn(batch, m, n)
            def run(device):
                a = left.to(device)[:, :, 1::2].expand(batch, m, k).requires_grad_()
                b = right.to(device).transpose(1, 2).requires_grad_()
                start = torch_flux.memory_stats()["dispatches"]
                out = torch.bmm(a, b)
                if device == "flux" and out.numel() and k:
                    self.assertEqual(torch_flux.memory_stats()["dispatches"] - start, 1)
                grads = torch.autograd.grad(out, (a,b), grad.to(device))
                return [t.detach().cpu() for t in (out, *grads)]
            with self.subTest(shape=(batch,m,k,n)):
                torch.testing.assert_close(run("flux"), run("cpu"), rtol=2e-5, atol=2e-5)

    def test_sdpa(self):
        vals = [torch.randn(2, 3, n, 16) for n in (9, 13, 13)]
        grad = torch.randn_like(vals[0])
        def run(device):
            q, k, v = [x.to(device).requires_grad_() for x in vals]
            y = torch.nn.functional.scaled_dot_product_attention(q, k, v)
            grads = torch.autograd.grad(y, (q,k,v), grad.to(device))
            return [t.detach().cpu() for t in (y, *grads)]
        torch.testing.assert_close(run("flux"), run("cpu"), rtol=2e-5, atol=2e-5)

    def test_masks(self):
        q, k, v = (torch.randn(2, 2, 17, 16) for _ in range(3))
        g = torch.randn_like(q)
        mask = torch.zeros(17, 17).masked_fill(torch.ones(17, 17).triu(1).bool(), -torch.inf)
        mask[3] = -torch.inf
        def run(device):
            leaves = [t.to(device).requires_grad_() for t in (q, k, v)]
            y = torch.nn.functional.scaled_dot_product_attention(*leaves, attn_mask=mask.to(device))
            grads = torch.autograd.grad(y, leaves, g.to(device))
            return [t.detach().cpu() for t in (y, *grads)]
        torch.testing.assert_close(run("flux"), run("cpu"), rtol=2e-5, atol=2e-5)

    def test_register_bmm(self):
        for transpose in [False, True]:
            a = torch.randn(3, 67, 36)
            b = torch.randn(3, 68, 36) if transpose else torch.randn(3, 36, 68)
            g = torch.randn(3, 67, 68)
            def run(device):
                x, y = (t.to(device).requires_grad_() for t in (a, b))
                z = torch.bmm(x, y.transpose(1, 2) if transpose else y)
                grads = torch.autograd.grad(z, (x, y), g.to(device))
                return [t.detach().cpu() for t in (z, *grads)]
            torch.testing.assert_close(run("flux"), run("cpu"), rtol=2e-5, atol=2e-5)

    def test_transformer(self):
        import copy
        model = torch.nn.TransformerEncoderLayer(32, 4, dim_feedforward=64,
            activation=torch.nn.functional.silu, batch_first=True, dropout=0.0)
        data, target = torch.randn(3, 11, 32), torch.randn(3, 11, 32)
        def train(device):
            net = copy.deepcopy(model).to(device).train()
            opt = torch.optim.SGD(net.parameters(), lr=0.02, foreach=False)
            x, y = data.to(device), target.to(device)
            trace = []
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                out = net(x)
                diff = out - y
                loss = (diff * diff).mean()
                loss.backward()
                trace.extend([out.detach(), loss.detach(), *[p.grad for p in net.parameters()]])
                opt.step()
            return [t.detach().cpu() for t in [*trace, *net.parameters()]]
        torch.testing.assert_close(train("flux"), train("cpu"), rtol=5e-5, atol=5e-5)

    def test_gradient_view_copy(self):
        src = torch.arange(20, dtype=torch.float32).view(4, 5)
        dst = torch.ones(5, 9).to("flux")
        alias = dst[:, 1::2].T
        alias.copy_(src.to("flux"))
        ref = torch.ones(5, 9)
        ref[:, 1::2].T.copy_(src)
        torch.testing.assert_close(dst.cpu(), ref)
        with self.assertRaises(RuntimeError):
            dst[:1, :5].expand(4, 5).copy_(src.to("flux"))
        dst.zero_()
        torch.testing.assert_close(alias.cpu(), torch.zeros_like(src))

    def test_half_slice_copy(self):
        for start, size in [(0, 1), (1, 4), (2, 5), (3, 513)]:
            ref = torch.ones(519).half()
            dst = ref.to("flux")
            values = torch.randn(size).half()
            ref[start:start+size] = values
            dst[start:start+size].copy_(values.to("flux"))
            torch.testing.assert_close(dst.cpu(), ref, rtol=0, atol=0)

    def test_amp_encoder(self):
        for activation, depth in [(torch.nn.functional.silu, 1), ("gelu", 2), ("relu", 2)]:
            with self.subTest(activation=activation):
                self.check_amp_encoder(activation, depth)

    def check_amp_encoder(self, activation, depth):
        import copy
        model = torch.nn.Sequential(*[
            torch.nn.TransformerEncoderLayer(32, 4, 64, dropout=0.,
                activation=activation, batch_first=True) for _ in range(depth)])
        batches = [(torch.randn(b, n, 32), torch.randn(b, n, 32))
                   for b, n in [(3, 11), (1, 7), (2, 16)]]

        def train(device):
            net = copy.deepcopy(model).to(device)
            opt = torch.optim.SGD(net.parameters(), lr=0.02, foreach=False)
            trace = []
            for x, target in batches:
                opt.zero_grad(set_to_none=True)
                x, target = x.to(device).requires_grad_(), target.to(device)
                with torch.autocast("flux", enabled=device == "flux"):
                    out = net(x)
                    delta = out - target
                    loss = (delta * delta).mean()
                loss.backward()
                trace.extend([out.detach(), loss.detach(), x.grad, *[p.grad for p in net.parameters()]])
                opt.step()
            return [t.detach().cpu() for t in [*trace, *net.parameters()]]

        torch.testing.assert_close(train("flux"), train("cpu"), rtol=0.003, atol=0.001)

    def test_activation_vjp(self):
        for size in [0, 1, 512, 513]:
            data = torch.randn(size, 3) * 3
            if size:
                data[0] = torch.tensor([-9., 0., 9.])
            grad = torch.randn_like(data)
            for op in (torch.relu, torch.nn.GELU(), torch.nn.GELU("tanh")):
                def run(device):
                    x = data.to(device).T.requires_grad_()
                    y = op(x)
                    return y.detach().cpu(), torch.autograd.grad(y, x, grad.to(device).T)[0].cpu()
                with self.subTest(op=op, size=size):
                    torch.testing.assert_close(run("flux"), run("cpu"), rtol=2e-5, atol=2e-6)
        x = torch.tensor([-2., 0., 1., 2., float("nan")])
        g = torch.tensor([float("nan"), 2., 3., 4., 5.])
        op = torch.ops.aten.threshold_backward.default
        torch.testing.assert_close(op(g.to("flux"), x.to("flux"), 1.).cpu(), op(g, x, 1.))

    def test_short_sdpa(self):
        for m, n, d, causal, scale in [
            (1, 1, 1, True, None), (3, 7, 5, True, -0.25), (11, 7, 9, True, 0.),
            (1, 127, 64, False, None), (7, 128, 128, True, None),
            (13, 129, 16, False, None), (5, 3, 129, False, None)
        ]:
            data = [torch.randn(2, s+1, 3, d) for s in (m, n, n)]
            g = torch.randn(2, 3, m, d)

            def run(dev):
                q, k, v = [x.to(dev)[:, 1:].transpose(1, 2).requires_grad_() for x in data]
                before = torch_flux.memory_stats()["dispatches"]
                if dev == "cpu" and causal and scale is not None and scale <= 0:
                    # CPU flash SDPA in 2.9.1 returns NaNs here. Apply the mask after scaling.
                    scores = (q @ k.transpose(-1, -2)) * scale
                    future = torch.ones(m, n, dtype=torch.bool).triu(1)
                    y = scores.masked_fill(future, -torch.inf).softmax(-1) @ v
                else:
                    y = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=scale)
                if dev == "flux" and max(n, d) <= 128:
                    self.assertEqual(torch_flux.memory_stats()["dispatches"] - before, 1)
                grads = torch.autograd.grad(y, (q, k, v), g.to(dev))
                return [t.detach().cpu() for t in (y, *grads)]

            with self.subTest(m=m, n=n, d=d):
                torch.testing.assert_close(run("flux"), run("cpu"), rtol=4e-5, atol=3e-5)

    def test_long_sdpa(self):
        for m, n, d, causal in [(1, 2048, 64, False), (5, 257, 33, True),
                               (9, 129, 64, False), (33, 257, 64, True),
                               (17, 513, 64, False), (8, 8192, 64, False)]:
            inputs = [torch.randn(1, s+1, 2, d) for s in (m, n, n)]
            g = torch.randn(1, 2, m, d)

            def run(dev):
                q, k, v = [x.to(dev)[:, 1:].transpose(1, 2).requires_grad_() for x in inputs]
                before = torch_flux.memory_stats()
                with torch.no_grad():
                    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal)
                if dev == "flux":
                    after = torch_flux.memory_stats()
                    self.assertEqual(after["dispatches"] - before["dispatches"], 1)
                    self.assertEqual(after["allocated_bytes"] - before["allocated_bytes"], out.nbytes)
                y = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal)
                grads = torch.autograd.grad(y, (q, k, v), g.to(dev))
                return [t.detach().cpu() for t in (out, y, *grads)]

            with self.subTest(m=m, n=n, d=d, causal=causal):
                torch.testing.assert_close(run("flux"), run("cpu"), rtol=6e-5, atol=4e-5)

    def test_compact_vjp(self):
        for m, n, causal, scale in [(8, 128, True, 0.), (15, 131, False, -.125),
                                    (139, 129, True, .125), (16, 513, False, .25)]:
            data = [torch.randn(2, 2, length, 64) for length in (m, n, n)]
            upstream = torch.randn(2, 2, 64, m)
            def run(device):
                q, k, v = [a.to(device).requires_grad_() for a in data]
                g = upstream.to(device).transpose(-1, -2)
                before = torch_flux.memory_stats()
                if device == "flux":
                    y = torch.nn.functional.scaled_dot_product_attention(
                        q, k, v, is_causal=causal, scale=scale)
                    after = torch_flux.memory_stats()
                    self.assertEqual(after["allocated_bytes"] - before["allocated_bytes"],
                                     y.nbytes + 2 * 2 * m * 8)
                else:
                    scores = (q @ k.transpose(-1, -2)) * scale
                    if causal:
                        scores = scores.masked_fill(torch.ones(m,n,dtype=torch.bool).triu(1), -torch.inf)
                    y = scores.softmax(-1) @ v
                grads = torch.autograd.grad(y, (q, k, v), g)
                return [a.detach().cpu() for a in (y, *grads)]
            with self.subTest(m=m, n=n, causal=causal, scale=scale):
                torch.testing.assert_close(run("flux"), run("cpu"), atol=4e-5, rtol=6e-5)
