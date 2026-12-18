"""Compare exact dyadic FP16 inputs with FP32 accumulation and FP16 outputs."""
import torch
from bench_norm import measure

if __name__ == "__main__":
    torch.random.default_generator.manual_seed(781)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    print(torch.__version__, torch.cuda.get_device_name(), "FP16 FP32-acc warmup=10 samples=30")
    print("device op shape wall_p50_us wall_p95_us host_p50_us dispatches")
    for m,k,n in [(8, 128, 256), (64, 256, 256), (128, 512, 512), (512, 512, 512), (1024, 1024, 1024)]:
        x, w = [torch.randint(-4,5,shape).half()/8 for shape in [(m,k), (n,k)]]
        for dev in ["flux", "cuda"]:
            measure(dev, "mm_T", lambda a, b: a @ b.T, [x, w])
