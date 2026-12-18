"""Check and measure the actual FluxCompute scalar dispatch and synchronization."""

import argparse
import json
import math
import time

import torch
import torch_flux


def summary(samples_ns):
    ordered = sorted(samples_ns)
    return {
        "samples": len(ordered),
        "p50": ordered[len(ordered) // 2] / 1000,
        "p95": ordered[math.ceil(0.95 * len(ordered)) - 1] / 1000,
        "min": ordered[0] / 1000,
        "max": ordered[-1] / 1000,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--elements", type=int, default=1_000_000)
    parser.add_argument("--samples", type=int, default=51)
    args = parser.parse_args()
    if args.elements <= 0 or args.samples <= 0:
        parser.error("elements and samples must be positive")

    host = torch.full((args.elements,), 1.25, dtype=torch.float32)
    x = host.to("flux")
    for _ in range(5):
        y = x + 0.5
        torch_flux.synchronize()
    torch.testing.assert_close(y.cpu(), host + 0.5)

    before = torch_flux.memory_stats()
    cpu, wall = [], []
    for _ in range(args.samples):
        start = time.perf_counter_ns()
        y = x + 0.5
        submitted = time.perf_counter_ns()
        torch_flux.synchronize()
        cpu.append(submitted - start)
        wall.append(time.perf_counter_ns() - start)
    after = torch_flux.memory_stats()
    dispatches = after["dispatches"] - before["dispatches"]
    assert dispatches == args.samples
    torch.testing.assert_close(y.cpu(), host + 0.5)
    print(json.dumps({
        "torch": torch.__version__,
        "device": str(x.device),
        "elements": args.elements,
        "dtype": "f32",
        "warmup": 5,
        "dispatches": dispatches,
        "submissions_including_sync": after["submissions"] - before["submissions"],
        "eager_return_us": summary(cpu),
        "eager_and_sync_wall_us": summary(wall),
    }, indent=2))


if __name__ == "__main__":
    main()

