"""Resident FP32 linear, autocast to FP16, FP32 output, no_grad inference."""
import torch
from bench_norm import measure


def linear(x, w, b):
    if x.device.type == "cpu":
        return torch.nn.functional.linear(x.half(), w.half(), b.half()).float()
    # Model parameters are leaves even under no_grad.
    if not w.requires_grad:
        w.requires_grad_()
        b.requires_grad_()
    return torch.nn.functional.linear(x, w, b).float()


if __name__ == "__main__":
    torch.random.default_generator.manual_seed(418)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    print(torch.__version__, torch.cuda.get_device_name(), "warmup=10 samples=30")
    print("device op shape wall_p50_us wall_p95_us host_p50_us first_dispatches")
    for m, k, n in [(32, 64, 32), (127, 65, 31), (128, 512, 512)]:
        args = [torch.randint(-4, 5, shape).float()/8 for shape in [(m,k), (n,k), (n,)]]
        for dev in ("flux", "cuda"):
            for cache in (False, True):
                with torch.no_grad(), torch.autocast(dev, cache_enabled=cache):
                    measure(dev, f"linear_{k}x{n}_cache={cache}", linear, args)
