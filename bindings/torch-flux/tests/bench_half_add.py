"""Resident half-precision residual/gradient accumulation."""
import torch
from bench_norm import measure

if __name__ == "__main__":
    torch.random.default_generator.manual_seed(739)
    print(torch.__version__, torch.cuda.get_device_name(), "warmup=10 samples=30")
    print("device op shape wall_p50_us wall_p95_us host_p50_us dispatches")
    for shape in [(3, 11, 3, 32), (513,), (1024, 1024)]:
        args = [torch.randint(-128, 128, shape).half()/64 for _ in range(2)]
        for dev in ("flux", "cuda"):
            measure(dev, "half_add", torch.add, args)
