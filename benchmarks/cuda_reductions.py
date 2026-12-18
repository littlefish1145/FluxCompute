"""Independent CUDA eager reference for benches/operators.rs, resident FP32 data."""
import math
import statistics
import time
import torch


def measure(name, op, expected, samples=30, warmup=10):
    sync = torch.cuda.synchronize
    sync()
    start = time.perf_counter_ns()
    result = op()
    sync()
    first = (time.perf_counter_ns() - start) / 1000
    torch.testing.assert_close(result, torch.full_like(result, expected), atol=0, rtol=0)
    for _ in range(warmup):
        op()
    sync()
    wall, cpu, events = [], [], []
    for _ in range(samples):
        sync()
        start = time.perf_counter_ns()
        op()
        cpu.append((time.perf_counter_ns() - start) / 1000)
        sync()
        wall.append((time.perf_counter_ns() - start) / 1000)
    begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for _ in range(samples):
        begin.record()
        op()
        end.record()
        end.synchronize()
        events.append(begin.elapsed_time(end) * 1000)
    print(name, *(round(t, 2) for t in (
        first, statistics.median_low(wall), sorted(wall)[math.ceil(.95*samples)-1],
        statistics.median_low(cpu), statistics.median_low(events))))


if __name__ == "__main__":
    print(torch.__version__, torch.cuda.get_device_name(), "FP32 10M warmup=10 samples=30")
    x = torch.full((10_000_000,), 0.75, dtype=torch.float32, device="cuda")
    print("us: first wall_p50 wall_p95 cpu_p50 event_p50")
    measure("sum", x.sum, 7_500_000)
    measure("square.sum", lambda: (x*x).sum(), 5_625_000)
    measure("mean", x.mean, 0.75)
    measure("square.mean", lambda: (x*x).mean(), 0.5625)
