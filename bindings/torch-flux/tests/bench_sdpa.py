"""Device resident FP32 SDPA with matched CPU checks."""
import torch
from bench_norm import measure

if __name__ == "__main__":
    torch.manual_seed(902)
    torch.backends.cuda.matmul.allow_tf32 = False
    print(torch.__version__, torch.cuda.get_device_name(), "warmup=10 samples=30")
    print("device op shape wall_p50_us wall_p95_us host_p50_us dispatches")
    for b,h,m,n,d in [(2,4,9,9,8),(1,8,1,127,64),(2,3,31,47,16),(1,8,128,128,64)]:
        args = [torch.randn(b,h,s,d) for s in (m,n,n)]
        for dev in ("flux","cuda"):
            measure(dev, f"sdpa_keys_{n}", torch.nn.functional.scaled_dot_product_attention, args)
