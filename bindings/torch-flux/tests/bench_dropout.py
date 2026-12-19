"""Resident native dropout, FP32. Forward RNG sequences differ across backends."""
import statistics
import time

import torch
import torch_flux
from bench_norm import measure


def forward(dev, x):
    a = x.to(dev)
    sync = torch_flux.synchronize if dev == "flux" else torch.cuda.synchronize
    sync()
    before = torch_flux.memory_stats()["dispatches"]
    y, mask = torch.native_dropout(a, .25, True)
    sync()
    count = torch_flux.memory_stats()["dispatches"] - before if dev == "flux" else None
    torch.testing.assert_close(y.cpu(), x * mask.cpu() / .75)
    for _ in range(10):
        torch.native_dropout(a, .25, True)
    host, wall = [], []
    for _ in range(30):
        sync()
        start = time.perf_counter_ns()
        torch.native_dropout(a, .25, True)
        host.append((time.perf_counter_ns() - start) / 1000)
        sync()
        wall.append((time.perf_counter_ns() - start) / 1000)
    print(dev, "forward", tuple(x.shape), statistics.median_low(wall),
          sorted(wall)[28], statistics.median_low(host), count)


if __name__ == "__main__":
    torch.manual_seed(31)
    print(torch.__version__, torch.cuda.get_device_name(), "p=.25 warmup=10 samples=30")
    print("device op shape wall_p50_us wall_p95_us host_p50_us dispatches")
    for shape in [(2, 9, 32), (513,), (1024, 1024)]:
        x = torch.randn(shape)
        mask = torch.rand(shape) >= .25
        for device in ("flux", "cuda"):
            forward(device, x)
            measure(device, "backward", lambda g, m: torch.ops.aten.native_dropout_backward(
                g, m, 1/.75), [x, mask])
