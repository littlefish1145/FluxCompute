import unittest

import torch
import torch_flux


class VulkanLinearTest(unittest.TestCase):
    def test_linear_inference(self):
        torch.random.default_generator.manual_seed(7)
        model = torch.nn.Sequential(
            torch.nn.Linear(32, 64), torch.nn.GELU(), torch.nn.Linear(64, 10)
        ).eval()
        inputs = torch.linspace(-1, 1, 5 * 32).view(5, 32)
        with torch.no_grad():
            reference = model(inputs)
            model.to("flux")
            before = torch_flux.memory_stats()["dispatches"]
            output = model(inputs.to("flux"))
            self.assertEqual(output.device.type, "flux")
            self.assertGreater(torch_flux.memory_stats()["dispatches"], before)
            torch.testing.assert_close(output.cpu(), reference, rtol=2e-5, atol=1e-6)

    def test_addmm_scalar_factors_and_ignored_bias(self):
        left = torch.arange(20, dtype=torch.float32).view(4, 5) / 10
        right = torch.arange(15, dtype=torch.float32).view(5, 3) / 10
        bias = torch.tensor([2.0, -1.0, 3.0])
        a, b = left.to("flux"), right.to("flux")
        for alpha, beta in ((0.0, 0.0), (0.0, 2.0), (1.0, 0.0), (0.75, -0.5)):
            expected = torch.addmm(bias, left, right, alpha=alpha, beta=beta)
            actual = torch.addmm(bias.to("flux"), a, b, alpha=alpha, beta=beta)
            torch.testing.assert_close(actual.cpu(), expected, rtol=2e-6, atol=1e-6)
        ignored = torch.full((3,), float("nan")).to("flux")
        torch.testing.assert_close(torch.addmm(ignored, a, b, beta=0).cpu(), left @ right)

    def test_transposed_epilogue(self):
        torch.random.default_generator.manual_seed(911)
        for m, k, n in [(3, 11, 7), (65, 36, 68), (128, 64, 96)]:
            x, w = torch.randn(m, k), torch.randn(n, k)
            a, b = x.to("flux"), w.to("flux").T
            for shape in [(), (n,), (m, 1), (m, n)]:
                bias = torch.randn(shape)
                device_bias = bias.to("flux")
                start = torch_flux.memory_stats()["dispatches"]
                out = torch.addmm(device_bias, a, b, alpha=-0.75, beta=0.25)
                self.assertEqual(torch_flux.memory_stats()["dispatches"] - start, 1)
                ref = torch.addmm(bias, x, w.T, alpha=-0.75, beta=0.25)
                torch.testing.assert_close(out.cpu(), ref, atol=3e-5, rtol=3e-5)
            ignored = torch.full((n,), float("nan")).to("flux")
            torch.testing.assert_close(torch.addmm(ignored, a, b, beta=0).cpu(), x @ w.T,
                                       atol=3e-5, rtol=3e-5)
