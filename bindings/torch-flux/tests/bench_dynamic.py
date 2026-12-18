"""FP32 transposed linear and row benchmarks on resident inputs."""
import torch
from bench_norm import measure

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.random.default_generator.manual_seed(72)
    print(torch.__version__, torch.cuda.get_device_name(), "FP32 warmup=10 samples=30")
    print("device op shape wall_p50_us wall_p95_us host_p50_us dispatches")
    for m,k,n in [(8,128,256), (64,256,256), (128,512,512)]:
        x,w,b = [torch.randint(-8,9,shape).float()/8 for shape in [(m,k),(n,k),(n,)]]
        for device in ("flux","cuda"):
            measure(device,"mm_T",lambda x,w:x @ w.T,[x,w])
            measure(device,"addmm_T",lambda x,w,b:torch.addmm(b,x,w.T,alpha=0.5,beta=-0.25),[x,w,b])
    for width in [16, 32, 64, 128, 1024]:
        x = torch.randn(1024, width)
        w,b = torch.randn(width),torch.randn(width)
        for device in ("flux","cuda"):
            measure(device,"softmax",lambda x:x.softmax(-1),[x])
            measure(device,"layer_norm",lambda x,w,b:torch.nn.functional.layer_norm(x,(width,),w,b),[x,w,b])
