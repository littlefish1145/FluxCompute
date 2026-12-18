"""Resident FP32 SiLU latency; no transfers in timed region."""
import statistics
import time
import torch
import torch_flux


def measure(device, name, op):
    sync = torch_flux.synchronize if device == "flux" else torch.cuda.synchronize
    x = data.to(device)
    sync()
    before = torch_flux.memory_stats()["dispatches"]
    out = op(x)
    sync()
    count = torch_flux.memory_stats()["dispatches"] - before if device == "flux" else None
    torch.testing.assert_close(out.cpu(), reference, atol=2e-6, rtol=2e-5)
    for _ in range(10):
        op(x)
    wall, host = [], []
    for _ in range(30):
        sync()
        start = time.perf_counter_ns()
        op(x)
        host.append((time.perf_counter_ns() - start) / 1000)
        sync()
        wall.append((time.perf_counter_ns() - start) / 1000)
    print(device, name, statistics.median_low(wall), sorted(wall)[28],
          statistics.median_low(host), count)


if __name__ == "__main__":
    data = torch.linspace(-9, 9, 2**22)
    reference = torch.nn.functional.silu(data)
    print(torch.__version__, torch.cuda.get_device_name(), "FP32 2^22 warmup=10 samples=30")
    print("device op wall_p50_us wall_p95_us host_p50_us dispatches")
    measure("flux", "composed", lambda x: x * x.sigmoid())
    measure("flux", "silu", torch.nn.functional.silu)
    measure("cuda", "silu", torch.nn.functional.silu)
