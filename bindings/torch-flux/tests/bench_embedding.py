"""Resident dense FP32 embedding lookup and VJP, int64 token IDs."""
import torch
from bench_norm import measure

if __name__ == "__main__":
    torch.manual_seed(112)
    print(torch.__version__, torch.cuda.get_device_name(), "warmup=10 samples=30")
    print("device op shape wall_p50_us wall_p95_us host_p50_us dispatches")
    for rows, count, width in [(128, 32, 64), (8192, 512, 128), (32768, 2049, 256)]:
        weight = torch.randn(rows, width)
        ids = torch.randint(0, rows, (count,))
        grad = torch.randn(count, width)
        for dev in ("flux", "cuda"):
            measure(dev, f"gather_{count}", lambda w, i: w.index_select(0, i), [weight, ids])
            measure(dev, f"grad_{rows}", lambda g, i: torch.ops.aten.embedding_dense_backward(
                g, i, rows, -1, False), [grad, ids])
            # Include CPU index scanning and transfer. The table stays resident.
            measure(dev, f"upload_gather_{count}", lambda w: w.index_select(
                0, ids.to(w.device)), [weight])
