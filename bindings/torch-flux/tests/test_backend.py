import unittest

import torch
import torch_flux


class VulkanBackendTest(unittest.TestCase):
    def test_device_storage_and_scalar_add(self):
        before = torch_flux.memory_stats()
        x = torch.tensor([1.0, 2.0, 3.0], device="flux")
        after_upload = torch_flux.memory_stats()
        self.assertGreaterEqual(after_upload["allocated_bytes"] - before["allocated_bytes"], 12)
        y = x + 1
        after_add = torch_flux.memory_stats()
        self.assertEqual(y.device, torch.device("flux:0"))
        self.assertEqual(after_add["dispatches"] - after_upload["dispatches"], 1)
        self.assertNotEqual(x.untyped_storage().data_ptr(), y.untyped_storage().data_ptr())
        self.assertEqual(y.cpu().tolist(), [2.0, 3.0, 4.0])
        self.assertEqual(x.cpu().tolist(), [1.0, 2.0, 3.0])

    def test_strided_view_shares_storage_and_preserves_int64(self):
        values = torch.tensor([[2**40, 4, -1], [6, 8, 2**50]])
        x = values.to("flux")
        before = torch_flux.memory_stats()
        y = x.transpose(0, 1)
        z = y.as_strided((2,), (3,), 2)
        self.assertEqual(y.stride(), (1, 3))
        self.assertEqual(y.untyped_storage().data_ptr(), x.untyped_storage().data_ptr())
        self.assertEqual(z.untyped_storage().data_ptr(), x.untyped_storage().data_ptr())
        self.assertEqual(z.storage_offset(), 2)
        self.assertEqual(z.data_ptr() - x.data_ptr(), 16)
        self.assertEqual(torch_flux.memory_stats(), before)
        torch.testing.assert_close(y.cpu(), values.transpose(0, 1))
        self.assertEqual(z.cpu().tolist(), [-1, 2**50])
        self.assertEqual(z.as_strided((), (), 5).item(), 2**50)
        with self.assertRaises(RuntimeError):
            z.as_strided((2,), (9,), 1)

    def test_requested_empty_transpose_and_copy(self):
        x = torch.empty((32, 64), device="flux")
        y = x.transpose(0, 1)
        self.assertEqual(y.shape, (64, 32))
        self.assertEqual(y.stride(), (1, 64))
        self.assertEqual(y.untyped_storage().data_ptr(), x.untyped_storage().data_ptr())

        cpu = torch.arange(5, dtype=torch.float32)
        device = cpu.to("flux")
        dst = torch.empty(5, device="flux")
        dst.copy_(device)
        torch.testing.assert_close(dst.cpu(), cpu)
        torch.testing.assert_close(device[1:4].cpu(), cpu[1:4])
        self.assertEqual(torch.empty((0, 3), device="flux").cpu().shape, (0, 3))
        torch_flux.synchronize()

    def test_matmul_and_gelu_match_cpu(self):
        host_left = torch.linspace(-1.5, 1.0, 35).view(5, 7)
        host_right = torch.linspace(-0.2, 0.9, 63).view(9, 7).transpose(0, 1)
        left = host_left.to("flux")
        right = host_right.transpose(0, 1).contiguous().to("flux").transpose(0, 1)
        before = torch_flux.memory_stats()["dispatches"]
        result = left @ right
        reference = host_left @ host_right
        torch.testing.assert_close(result.cpu(), reference, rtol=2e-6, atol=1e-6)
        for mode in ("none", "tanh"):
            actual = torch.nn.functional.gelu(result, approximate=mode)
            expected = torch.nn.functional.gelu(reference, approximate=mode)
            self.assertEqual(actual.device.type, "flux")
            torch.testing.assert_close(actual.cpu(), expected, rtol=2e-5, atol=1e-6)
        self.assertGreaterEqual(torch_flux.memory_stats()["dispatches"] - before, 3)
        storage = torch.empty(7, device="flux")
        storage.fill_(3.25)
        self.assertEqual(storage.cpu().tolist(), [3.25] * 7)

    def test_strict_dispatch_and_invalid_device(self):
        x = torch.empty(1, device="flux")
        with self.assertRaises(NotImplementedError):
            x.sort()
        with self.assertRaises(RuntimeError):
            torch.empty(1, device="flux:1")

    def test_fp32_operators_with_broadcast_and_nan(self):
        cpu_left = torch.tensor([[[1.0], [-4.0]], [[2.0], [8.0]]])
        cpu_right = torch.tensor([[2.0, 3.0, 0.5]])
        left, right = cpu_left.to("flux"), cpu_right.to("flux")
        before = torch_flux.memory_stats()["dispatches"]
        added = left + right
        self.assertEqual(torch_flux.memory_stats()["dispatches"] - before, 1)
        torch.testing.assert_close(added.cpu(), cpu_left + cpu_right)
        for op in (torch.add, torch.sub, torch.mul, torch.div):
            torch.testing.assert_close(op(left, right).cpu(), op(cpu_left, cpu_right))
            torch.testing.assert_close(op(left, 2.0).cpu(), op(cpu_left, 2.0))
        torch.testing.assert_close(torch.add(left, right, alpha=2).cpu(),
                                   torch.add(cpu_left, cpu_right, alpha=2))
        cpu = torch.tensor([-1.0, 0.0, 0.5, 2.0, float("nan")])
        flux = cpu.to("flux")
        for op in (torch.relu, torch.sigmoid, torch.exp, torch.log, torch.sqrt,
                   torch.sin, torch.cos):
            torch.testing.assert_close(op(flux).cpu(), op(cpu), equal_nan=True)
        self.assertEqual((left[:0] + right).cpu().shape, (0, 2, 3))

    def test_register_tiling_edges(self):
        gen = torch.Generator(device="cpu").manual_seed(7)
        for rows, inner, columns in ((97, 76, 68), (531, 68, 580), (769, 52, 788)):
            with self.subTest(shape=(rows, inner, columns)):
                a = torch.randn((rows, inner), generator=gen)
                b = torch.randn((inner, columns), generator=gen)
                left, right = a.to("flux"), b.to("flux")
                result, elapsed = torch.ops.flux_compute.mm_profiled(left, right)
                self.assertEqual(result.device.type, "flux")
                self.assertGreater(elapsed, 0)
                torch.testing.assert_close(result.cpu(), a @ b, rtol=2e-5, atol=2e-5)
        # A non-vector-aligned matrix still goes through the generic Vulkan kernel.
        a = a[:19].contiguous()
        b = b[:, :17].contiguous()
        torch.testing.assert_close((a.to("flux") @ b.to("flux")).cpu(), a @ b,
                                   rtol=2e-5, atol=2e-5)


if __name__ == "__main__":
    unittest.main()

