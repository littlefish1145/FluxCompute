"""Compare PyTorch Flux and CUDA on resident inputs with the same FP32 math mode."""

import argparse
import json
import time
from datetime import datetime, timezone

import torch
import torch_flux

from bench_scalar import summary


def measure_pair(flux, cuda, runs, warmup, check_device, work=None):
    before = torch_flux.memory_stats()["dispatches"]
    flux_cpu, flux_wall, cuda_cpu, cuda_wall = [], [], [], []
    torch_flux.synchronize()
    torch.cuda.synchronize()
    # Keep one backend active per block to avoid Windows GPU context-switch costs.
    for op, synchronize, cpu, wall, name in (
        (flux, torch_flux.synchronize, flux_cpu, flux_wall, "flux"),
        (cuda, torch.cuda.synchronize, cuda_cpu, cuda_wall, "cuda"),
    ):
        for i in range(warmup + runs):
            start = time.perf_counter_ns()
            result = op()
            submitted = time.perf_counter_ns()
            synchronize()
            completed = time.perf_counter_ns()
            if i >= warmup:
                cpu.append(submitted - start)
                wall.append(completed - start)
            if i == 0:
                check_device(name, result)
    flux_dispatches = torch_flux.memory_stats()["dispatches"] - before
    assert flux_dispatches >= warmup + runs, flux_dispatches

    # Time the compute itself separately from Python and device synchronization.
    # Older Flux builds can still produce the comparable wall-clock baseline.
    event_start = torch.cuda.Event(enable_timing=True)
    event_end = torch.cuda.Event(enable_timing=True)
    cuda_gpu = []
    for _ in range(runs):
        event_start.record()
        result = cuda()
        event_end.record()
        event_end.synchronize()
        cuda_gpu.append(event_start.elapsed_time(event_end) * 1_000_000)
    out = {
        "flux": {"return_us": summary(flux_cpu), "wall_us": summary(flux_wall)},
        "cuda": {"return_us": summary(cuda_cpu), "wall_us": summary(cuda_wall),
                 "event_gpu_us": summary(cuda_gpu)},
        "flux_dispatches_including_warmup": flux_dispatches,
    }
    out["flux_over_cuda_wall_p50"] = out["flux"]["wall_us"]["p50"] / out["cuda"]["wall_us"]["p50"]
    if work:
        out["cuda"]["gpu_tflops"] = work / (out["cuda"]["event_gpu_us"]["p50"] * 1e6)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=31)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--matrix", type=int, nargs="+", default=[256, 1024, 2048])
    parser.add_argument("--elements", type=int, default=10_000_000)
    args = parser.parse_args()
    if min(args.samples, args.warmup, args.elements, *args.matrix) <= 0:
        parser.error("all sample counts and dimensions must be positive")
    if not torch.cuda.is_available() or not torch_flux.is_available():
        raise SystemExit("Vulkan and CUDA must both be available")
    torch.backends.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    generator = torch.Generator(device="cpu").manual_seed(8247)
    results = {}
    for size in args.matrix:
        host_a = torch.randn((size, size), generator=generator, dtype=torch.float32)
        host_b = torch.randn((size, size), generator=generator, dtype=torch.float32)
        fa, fb = host_a.to("flux"), host_b.to("flux")
        ca, cb = host_a.to("cuda"), host_b.to("cuda")
        expected = host_a @ host_b

        def verify_mm(name, result):
            assert result.device.type == name
            torch.testing.assert_close(result.cpu(), expected, rtol=2e-5, atol=5e-4)

        result = measure_pair(lambda: fa @ fb, lambda: ca @ cb, args.samples, args.warmup,
                              verify_mm, work=2 * size**3)
        if hasattr(torch.ops.flux_compute, "mm_profiled"):
            values = []
            for _ in range(args.samples):
                output, nanoseconds = torch.ops.flux_compute.mm_profiled(fa, fb)
                if nanoseconds > 0:
                    values.append(nanoseconds)
            if values:
                result["flux"]["timestamp_gpu_us"] = summary(values)
                result["flux"]["gpu_tflops"] = 2 * size**3 / (summary(values)["p50"] * 1e6)
                result["flux_over_cuda_gpu_p50"] = (
                    result["flux"]["timestamp_gpu_us"]["p50"] / result["cuda"]["event_gpu_us"]["p50"]
                )
        results[f"mm_{size}"] = result

    host = torch.randn(args.elements, generator=generator, dtype=torch.float32)
    flux, cuda = host.to("flux"), host.to("cuda")

    def verify_add(name, result):
        assert result.device.type == name
        torch.testing.assert_close(result.cpu(), host + 1)

    results["add_scalar"] = measure_pair(lambda: flux + 1, lambda: cuda + 1, args.samples,
                                         args.warmup, verify_add)
    print(json.dumps({
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "torch": torch.__version__,
        "cuda_adapter": torch.cuda.get_device_name(0),
        "cuda_matmul_fp32_precision": torch.backends.cuda.matmul.fp32_precision,
        "wall_sampling": "separate warmed backend blocks",
        "seed": 8247,
        "samples": args.samples,
        "warmup": args.warmup,
        "add_elements": args.elements,
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()

