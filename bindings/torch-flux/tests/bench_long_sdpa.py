"""Resident FP32 SDPA inference with variable key lengths."""
import torch
from bench_norm import measure

if __name__ == "__main__":
    torch.manual_seed(902)
    torch.backends.cuda.matmul.allow_tf32 = False
    print(torch.__version__, torch.cuda.get_device_name(), "warmup=10 samples=30")
    print("device op shape wall_p50_us wall_p95_us host_p50_us dispatches")
    for h,m,n,d in [(8,1,129,64),(8,1,512,64),(8,1,2048,64),
                     (8,128,128,64),(4,129,257,64),(4,256,256,64),(2,512,512,64)]:
        args = [torch.randn(1,h,s,d) for s in (m,n,n)]
        for dev in ("flux","cuda"):
            measure(dev, f"sdpa_keys_{n}", torch.nn.functional.scaled_dot_product_attention, args)
