"""FP32 reduction performance, including a transposed view with no host packing."""
import statistics
import time
import torch
import torch_flux


def bench(data, device, dim, transposed):
    sync = torch_flux.synchronize if device == "flux" else torch.cuda.synchronize
    x = data.to(device)
    if transposed:
        x, data = x.T, data.T
    sync()
    before = torch_flux.memory_stats()["dispatches"]
    result = x.sum(dim=dim)
    sync()
    count = torch_flux.memory_stats()["dispatches"] - before if device == "flux" else None
    torch.testing.assert_close(result.cpu(), data.sum(dim=dim), atol=0, rtol=0)
    for _ in range(10):
        x.sum(dim=dim)
    wall, host = [], []
    for _ in range(30):
        sync()
        start = time.perf_counter_ns()
        x.sum(dim=dim)
        host.append((time.perf_counter_ns() - start) / 1000)
        sync()
        wall.append((time.perf_counter_ns() - start) / 1000)
    print(device, tuple(x.shape), dim, transposed, statistics.median_low(wall),
          sorted(wall)[28], statistics.median_low(host), count)


if __name__ == "__main__":
    print(torch.__version__, torch.cuda.get_device_name(), "FP32 warmup=10 samples=30")
    print("device shape axis transpose wall_p50_us wall_p95_us host_p50_us dispatches")
    torch.random.default_generator.manual_seed(42)
    for shape in [(128, 1024), (4096, 1024)]:
        data = torch.randint(-16, 17, shape).float() / 8
        for dim, transposed in [(0, False), (1, False), (1, True)]:
            for device in ("flux", "cuda"):
                bench(data, device, dim, transposed)
