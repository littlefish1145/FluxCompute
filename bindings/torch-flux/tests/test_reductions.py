import unittest

import torch
import torch_flux


class VulkanReductionTest(unittest.TestCase):
    def assert_reductions(self, cpu, flux, *, dtype=None, expect_dispatch=True):
        for operation in (torch.sum, torch.mean):
            with self.subTest(operation=operation.__name__, shape=tuple(cpu.shape), dtype=dtype):
                before = torch_flux.memory_stats()["dispatches"]
                result = operation(flux, dtype=dtype)
                self.assertEqual(result.device, torch.device("flux:0"))
                self.assertEqual(result.dtype, torch.float32)
                self.assertEqual(result.shape, torch.Size([]))
                if expect_dispatch:
                    self.assertGreater(torch_flux.memory_stats()["dispatches"], before)
                torch.testing.assert_close(result.cpu(), operation(cpu, dtype=dtype), equal_nan=True)

    def test_multi_pass_and_strided(self):
        cpu = torch.arange(5 * 2063, dtype=torch.float32).reshape(5, 2063) / 8
        flux = cpu.to("flux")
        self.assert_reductions(cpu, flux)
        self.assert_reductions(cpu[:, 19::3].transpose(0, 1),
                               flux[:, 19::3].transpose(0, 1), dtype=torch.float32)

    def test_scalar_empty_and_nonfinite(self):
        scalar = torch.tensor(-3.25)
        self.assert_reductions(scalar, scalar.to("flux"))

        empty = torch.empty((2, 0, 3))
        self.assert_reductions(empty, empty.to("flux"), expect_dispatch=False)

        for values in ([1.0, float("nan"), -2.0], [1.0, float("inf")],
                       [float("-inf"), float("inf")]):
            cpu = torch.tensor(values)
            self.assert_reductions(cpu, cpu.to("flux"))

    def test_reduction_dtypes(self):
        flux = torch.ones(3, dtype=torch.float32).to("flux")
        half_flux = torch.ones(3, dtype=torch.float16).to("flux")
        for operation in (torch.sum, torch.mean):
            with self.subTest(operation=operation.__name__):
                with self.assertRaises(NotImplementedError):
                    operation(flux, dtype=torch.float64)
                with self.assertRaises(NotImplementedError):
                    operation(half_flux, dtype=torch.float64)
                for dtype in (torch.float16, torch.float32):
                    cpu = torch.randn(7, 17).half()
                    actual = operation(cpu.to("flux").T, dtype=dtype)
                    torch.testing.assert_close(actual.cpu(), operation(cpu.T, dtype=dtype))


if __name__ == "__main__":
    unittest.main()
