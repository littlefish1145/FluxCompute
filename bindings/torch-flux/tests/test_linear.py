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
