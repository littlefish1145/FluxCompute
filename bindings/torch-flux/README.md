# torch-flux

在 Windows x64、CPython 3.12、PyTorch 2.9.1+cu128 上验证的 PrivateUse1 后端。PyTorch Wheel 的 CUDA 路径用于独立性能对照。Flux 的设备内存、提交与算子执行均由 Rust Vulkan Runtime 管理。

在配置 MSVC x64 和 Windows SDK 的 PowerShell 中，从仓库根目录构建并运行测试。

```powershell
pwsh -File bindings/torch-flux/build.ps1
$env:PYTHONPATH = (Resolve-Path bindings/torch-flux).Path
python -m unittest discover -s bindings/torch-flux/tests -v
```

构建完成后，可用 `python -m pip wheel --no-build-isolation --no-deps bindings/torch-flux` 打包当前平台的二进制 Wheel。Python 包与 Rust 主库可以独立使用。

```python
import torch
import torch_flux

x = torch.tensor([1.0, 2.0, 3.0], device="flux")
assert (x + 1).cpu().tolist() == [2.0, 3.0, 4.0]

with torch.no_grad():
    model = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.GELU()).to("flux")
    values = torch.ones((5, 32)).to("flux")
    result = model(values)
    assert result.device.type == "flux"
```

当前支持一个设备 `flux:0`。设备指针是 Windows 保留的不可访问地址，C10 DataPtr 持有对应的 Rust Storage Handle。View 通过同一个 Storage 和以元素为单位的 offset/stride 定位数据。涉及 CPU 的传输由调用者显式发起，未注册算子由 PyTorch Dispatcher 报错。

当前计算路径以 FP32 前向为主。矩阵产品支持二维、非连续输入和不规则边界。Tensor 逐元素算术支持广播。Softmax 支持末轴，`sum` 和 `mean` 支持整张量归约。设备 RNG、训练、独立 Stream/Event 和 `torch.compile` 仍待接入。 [已注册的 ATen overload](coverage.json)

CUDA 对照使用同一份输入和 `ieee` FP32 矩阵乘法模式。对照脚本分别保存 Eager 墙钟、CUDA Event 与 Vulkan timestamp。 [PyTorch 2.9 的 CUDA 精度设置](https://docs.pytorch.org/docs/2.9/notes/cuda.html#tensorfloat-32-tf32-on-ampere-and-later-devices)

```powershell
python bindings/torch-flux/tests/bench_operators.py
```

[PrivateUse1 官方接入文档](https://docs.pytorch.org/tutorials/advanced/privateuseone.html) · [完整性能记录](../../benchmarks/torch-flux-operators.json)
