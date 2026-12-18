import unittest

import torch
import torch_flux


class VulkanSoftmaxTest(unittest.TestCase):
    def assert_softmax(self, cpu, flux, dim=-1, *, expect_dispatch=True):
        before = torch_flux.memory_stats()["dispatches"]
        result = torch.softmax(flux, dim, dtype=torch.float32)
        after = torch_flux.memory_stats()["dispatches"]
        self.assertEqual(result.device, torch.device("flux:0"))
        self.assertEqual(result.shape, cpu.shape)
        self.assertTrue(result.is_contiguous())
        if expect_dispatch:
            self.assertGreater(after, before)
        else:
            self.assertEqual(after, before)
        torch.testing.assert_close(result.cpu(), torch.softmax(cpu, dim), equal_nan=True)

    def test_strided_batched_odd_and_wide_rows(self):
        cpu = torch.linspace(-70.0, 100.0, steps=3 * 5 * 1579).reshape(3, 5, 1579)
        flux = cpu.to("flux")
        # Exercise the multi-iteration-per-lane loop and a nonzero storage offset.
        self.assert_softmax(cpu[1:, :, 3::2], flux[1:, :, 3::2])
        self.assert_softmax(cpu[:, :1, :7], flux[:, :1, :7], 2)

    def test_nonfinite_and_stable_rows(self):
        inf = float("inf")
        cpu = torch.tensor(
            [
                [1.0, float("nan"), -2.0],
                [inf, 1.0, -inf],
                [-inf, -inf, -inf],
                [-inf, -999.0, -998.0],
                [10000.0, 10001.0, 9997.0],
            ],
            dtype=torch.float32,
        )
        self.assert_softmax(cpu, cpu.to("flux"))

    def test_scalar_singleton_and_empty_rows(self):
        for cpu in (
            torch.tensor(-4.0),
            torch.tensor(float("nan")),
            torch.arange(5, dtype=torch.float32).reshape(5, 1),
            torch.empty((2, 0, 3)),
            torch.empty((2, 3, 0)),
        ):
            with self.subTest(shape=tuple(cpu.shape)):
                self.assert_softmax(cpu, cpu.to("flux"), expect_dispatch=cpu.numel() != 0)

    def test_unsupported_axis_and_dtype(self):
        flux = torch.ones((2, 3), dtype=torch.float32).to("flux")
        with self.assertRaises(NotImplementedError):
            torch.softmax(flux, 0)
        with self.assertRaises(IndexError):
            torch.softmax(flux, -3)
        half_flux = torch.ones((2, 3), dtype=torch.float16).to("flux")
        with self.assertRaises(NotImplementedError):
            torch.ops.aten._softmax.default(half_flux, -1, True)


if __name__ == "__main__":
    unittest.main()
