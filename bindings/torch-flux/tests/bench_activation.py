"""Resident FP32 activation gradients. Run without Vulkan validation layers."""
import torch
from bench_norm import measure


if __name__ == "__main__":
    torch.random.default_generator.manual_seed(710)
    print(torch.__version__, torch.cuda.get_device_name(), "warmup=10 samples=30")
    print("device op shape wall_p50_us wall_p95_us host_p50_us dispatches")
    for shape in [(3, 11, 64), (513,), (1024, 1024)]:
        args = [torch.randn(shape) for _ in range(2)]
        for label, op in [
            ("relu_grad", lambda g, x: torch.ops.aten.threshold_backward(g, x, 0)),
            ("gelu_grad", lambda g, x: torch.ops.aten.gelu_backward(g, x)),
            ("tanh_gelu_grad", lambda g, x: torch.ops.aten.gelu_backward(g, x, approximate="tanh")),
        ]:
            for dev in ("flux", "cuda"):
                measure(dev, label, op, args)
