"""FP32 AdamW step with resident gradient and parameter, excluding backward."""
import statistics
import time
import torch
import torch_flux


def measure(device, initial, grad):
    sync = {"flux": torch_flux.synchronize, "cuda": torch.cuda.synchronize, "cpu": lambda: None}[device]
    p = torch.nn.Parameter(initial.clone().to(device))
    p.grad = grad.to(device)
    opt = torch.optim.AdamW([p], lr=0.001, foreach=False, fused=False)
    sync()
    start = time.perf_counter_ns()
    opt.step()
    sync()
    first = (time.perf_counter_ns() - start) / 1000
    for _ in range(9):
        opt.step()
    sync()
    before = torch_flux.memory_stats()["dispatches"]
    wall, host = [], []
    for _ in range(30):
        sync()
        start = time.perf_counter_ns()
        opt.step()
        host.append((time.perf_counter_ns() - start) / 1000)
        sync()
        wall.append((time.perf_counter_ns() - start) / 1000)
    count = (torch_flux.memory_stats()["dispatches"] - before) / 30 if device == "flux" else None
    if device != "cpu":
        print(device, initial.numel(), first, statistics.median_low(wall), sorted(wall)[28],
              statistics.median_low(host), count, flush=True)
    return [t.detach().cpu() for t in (p, opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"])]


if __name__ == "__main__":
    torch.random.default_generator.manual_seed(71)
    print(torch.__version__, torch.cuda.get_device_name(), "FP32 warmup=10 samples=30")
    print("device numel first_us wall_p50_us wall_p95_us host_p50_us dispatches")
    for size in (4096, 1048576):
        x, g = torch.randn(size), torch.randn(size)
        ref = measure("cpu", x, g)
        for dev in ("flux", "cuda"):
            torch.testing.assert_close(measure(dev, x, g), ref, atol=3e-6, rtol=2e-5)
