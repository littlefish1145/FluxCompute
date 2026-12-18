"""Resident batched QK and PV products. Inputs are exactly representable in FP32."""
import statistics
import time

import torch
import torch_flux


def bench(device, name, left, right, transpose):
    sync = torch_flux.synchronize if device == "flux" else torch.cuda.synchronize
    a, b = left.to(device), right.to(device)
    if transpose:
        b, right = b.transpose(1, 2), right.transpose(1, 2)
    sync()
    before = torch_flux.memory_stats()["dispatches"]
    y = torch.bmm(a, b)
    sync()
    dispatches = torch_flux.memory_stats()["dispatches"] - before if device == "flux" else None
    torch.testing.assert_close(y.cpu(), torch.bmm(left, right), rtol=0, atol=0)
    for _ in range(10):
        torch.bmm(a, b)
    host, wall = [], []
    for _ in range(30):
        sync()
        start = time.perf_counter_ns()
        torch.bmm(a, b)
        host.append((time.perf_counter_ns() - start) / 1000)
        sync()
        wall.append((time.perf_counter_ns() - start) / 1000)
    print(device, name, tuple(a.shape), statistics.median_low(wall),
          sorted(wall)[28], statistics.median_low(host), dispatches)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.random.default_generator.manual_seed(35)
    print(torch.__version__, torch.cuda.get_device_name(), "FP32 warmup=10 samples=30")
    print("device op lhs wall_p50_us wall_p95_us host_p50_us dispatches")
    for length in (64, 128, 256):
        q, k, v, p = [torch.randint(-16, 17, (16, length, d)).float()/8
                      for d in (64, 64, 64, length)]
        for device in ("flux", "cuda"):
            bench(device, "QK", q, k, True)
            bench(device, "PV", p, v, False)
