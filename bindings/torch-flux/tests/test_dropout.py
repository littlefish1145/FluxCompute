import unittest
import torch
import torch_flux


def reference_mask(count, seed, call, p):
    # Independent integer reference using full 64-bit products.
    low = (1 << 32) - 1
    out = []
    for group in range((count + 3) // 4):
        a, b, c, d = group, 0, call & low, call >> 32
        for r in range(10):
            k0 = (seed + r * 0x9E3779B9) & low
            k1 = ((seed >> 32) + r * 0xBB67AE85) & low
            u, v = a * 0xD2511F53, c * 0xCD9E8D57
            a, b, c, d = (v >> 32) ^ b ^ k0, v & low, (u >> 32) ^ d ^ k1, u & low
        out.extend(x >= int(p * 2**32) for x in (a, b, c, d))
    return torch.tensor(out[:count], dtype=torch.bool)


class Dropout(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch_flux.set_rng_state, torch_flux.get_rng_state())
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.manual_seed(71)

    def test_mask(self):
        seed = 0xFEDCBA9876543210
        torch.manual_seed(seed)
        x = torch.ones(4099).to("flux")
        state = torch_flux.get_rng_state()
        for i, p in enumerate([0.125, 0.5, 0.72]):
            before = torch_flux.memory_stats()["dispatches"]
            y, mask = torch.native_dropout(x, p, True)
            self.assertEqual(torch_flux.memory_stats()["dispatches"] - before, 1)
            torch.testing.assert_close(mask.cpu(), reference_mask(x.numel(), seed, i, p))
            torch.testing.assert_close(y.cpu(), mask.cpu().float() / (1-p))
        torch_flux.set_rng_state(state)
        torch.testing.assert_close(torch.native_dropout(x, 0.125, True)[1].cpu(),
                                   reference_mask(x.numel(), seed, 0, 0.125))

    def test_gradients(self):
        for dtype in (torch.float16, torch.float32):
            for size, p, train in [(0, .2, True), (1, 1., True), (7, 0., True),
                                   (17, .7, False), (513, .3, True)]:
                x = torch.randn(size, 3).to(dtype)
                g = torch.randn_like(x)
                a = x.to("flux").T.requires_grad_()
                y, mask = torch.native_dropout(a, p, train)
                scale = (0 if p == 1 else 1/(1-p)) if train else 1
                m = mask.cpu()
                torch.testing.assert_close(y.detach().cpu(), (x.T.float() * m * scale).to(dtype))
                grad, = torch.autograd.grad(y, a, g.to("flux").T)
                expected = torch.ops.aten.native_dropout_backward(g.T.float(), m, scale)
                torch.testing.assert_close(grad.cpu(), expected.to(dtype))

    def test_encoder_replay(self):
        model = torch.nn.Sequential(*[
            torch.nn.TransformerEncoderLayer(32, 4, 64, dropout=.15, activation="gelu",
                                             batch_first=True) for _ in range(2)]).to("flux")
        x, target = [torch.randn(2, 9, 32).to("flux") for _ in range(2)]
        def run():
            with torch.autocast("flux"):
                y = model(x)
                loss = ((y - target) * (y - target)).mean()
            grads = torch.autograd.grad(loss, tuple(model.parameters()))
            return [v.detach().cpu() for v in (y, *grads)]
        state = torch_flux.get_rng_state()
        first = run()
        self.assertFalse(torch.equal(first[0], run()[0]))
        torch_flux.set_rng_state(state)
        torch.testing.assert_close(first, run(), rtol=0, atol=0)
