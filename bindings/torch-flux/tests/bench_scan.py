"""Compare resident FP32 scans on the same generated tensors."""
import torch
from bench_norm import measure

if __name__ == "__main__":
    torch.random.default_generator.manual_seed(36)
    print(torch.__version__, torch.cuda.get_device_name(), "FP32 warmup=10 samples=30")
    print("device op shape wall_p50_us wall_p95_us host_p50_us dispatches")
    for shape, axis in [((1024, 128), 1), ((256, 1025), 1), ((256, 1025), 0),
                        ((10_000_000,), 0)]:
        x = torch.randint(-8, 9, shape).float() / 8
        for device in ("flux", "cuda"):
            measure(device, f"scan{axis}", lambda a: a.cumsum(axis), [x])
