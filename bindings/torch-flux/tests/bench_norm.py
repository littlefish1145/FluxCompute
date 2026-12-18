"""Compare device-resident FP32 work with a CPU correctness reference."""
import statistics
import time
import torch
import torch_flux


def measure(device, label, op, args):
    reference = op(*args)
    values = [v.to(device) for v in args]
    sync = torch_flux.synchronize if device == "flux" else torch.cuda.synchronize
    sync()
    before = torch_flux.memory_stats()["dispatches"]
    output = op(*values)
    sync()
    count = torch_flux.memory_stats()["dispatches"] - before if device == "flux" else None
    torch.testing.assert_close(output.cpu(), reference, rtol=1e-4, atol=2e-5)
    for _ in range(10):
        op(*values)
    host, wall = [], []
    for _ in range(30):
        sync()
        start = time.perf_counter_ns()
        op(*values)
        host.append((time.perf_counter_ns() - start) / 1000)
        sync()
        wall.append((time.perf_counter_ns() - start) / 1000)
    print(device, label, tuple(args[0].shape), statistics.median_low(wall),
          sorted(wall)[28], statistics.median_low(host), count)


if __name__ == "__main__":
    torch.random.default_generator.manual_seed(331)
    print(torch.__version__, torch.cuda.get_device_name(), "FP32 warmup=10 samples=30")
    print("device op shape wall_p50_us wall_p95_us host_p50_us dispatches")
    for width in (128, 1024):
        x = torch.randn(1024, width)
        grad = torch.randn_like(x)
        p = torch.softmax(x, -1)
        w, b = torch.randn(width), torch.randn(width)
        for dev in ("flux", "cuda"):
            measure(dev, "softmax_backward", lambda g, y: torch.ops.aten._softmax_backward_data(
                g, y, -1, torch.float32), [grad, p])
            measure(dev, "layer_norm", lambda z, a, c: torch.nn.functional.layer_norm(
                z, (width,), a, c), [x, w, b])
