"""Resident FP32 SDPA forward + first VJP. Count live bytes after forward separately."""
import statistics
import time
import torch
import sys


def run(dev, data, reference):
    if dev == "flux":
        import torch_flux
        stats = torch_flux.memory_stats
        sync = torch_flux.synchronize
    else:
        def stats():
            return dict(allocated_bytes=0, dispatches=0)
        sync = torch.cuda.synchronize
    q, k, v, g = [x.to(dev).requires_grad_() for x in data]
    def step():
        y = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        return (y, *torch.autograd.grad(y, (q, k, v), g))
    sync()
    before = stats()
    y = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    sync()
    live = stats()["allocated_bytes"] - before["allocated_bytes"]
    grads = torch.autograd.grad(y, (q, k, v), g)
    sync()
    dispatches = stats()["dispatches"] - before["dispatches"]
    torch.testing.assert_close([x.detach().cpu() for x in (y,*grads)], reference,
                               rtol=1e-4, atol=5e-5)
    del y, grads
    for _ in range(10):
        step()
    host, wall = [], []
    for _ in range(30):
        sync()
        start = time.perf_counter_ns()
        step()
        host.append((time.perf_counter_ns()-start)/1000)
        sync()
        wall.append((time.perf_counter_ns()-start)/1000)
    print(dev, tuple(q.shape), statistics.median_low(wall), sorted(wall)[28],
          statistics.median_low(host), dispatches if dev=="flux" else None,
          live if dev=="flux" else None)


if __name__ == "__main__":
    torch.manual_seed(423)
    torch.backends.cuda.matmul.allow_tf32 = False
    print(torch.__version__, torch.cuda.get_device_name() if sys.argv[1]=="cuda" else "Vulkan", "warmup=10 samples=30")
    print("device shape wall_p50_us wall_p95_us host_p50_us dispatches forward_live_delta_bytes")
    for n in (128, 256, 512, 1024):
        data = [torch.randn(1,2,n,64) for _ in range(4)]
        q,k,v = [t.detach().requires_grad_() for t in data[:3]]
        y = torch.nn.functional.scaled_dot_product_attention(q,k,v)
        ref = [y.detach(), *torch.autograd.grad(y,(q,k,v),data[3])]
        run(sys.argv[1], data, ref)

