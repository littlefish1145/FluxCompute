"""Explicit mixed precision, including weight and input conversion every call."""
import torch
from bench_norm import measure

if __name__ == "__main__":
    torch.random.default_generator.manual_seed(418)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    print(torch.__version__, torch.cuda.get_device_name(), "FP32 to FP16 to FP32 warmup=10 samples=30")
    print("device op shape wall_p50_us wall_p95_us host_p50_us dispatches")
    for m,k,n in [(32, 64, 32), (127, 65, 31), (128, 512, 512)]:
        x, w, b = [torch.randint(-4,5,shape).float()/8 for shape in [(m,k), (n,k), (n,)]]
        for dev in ["flux", "cuda"]:
            measure(dev, "mixed_linear", lambda a, w, b: torch.nn.functional.linear(
                a.half(), w.half(), b.half()).float(), [x, w, b])
