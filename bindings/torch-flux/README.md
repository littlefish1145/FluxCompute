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

当前计算路径以 FP32 前向为主。矩阵产品支持二维、非连续输入和不规则边界。Tensor 逐元素算术支持广播。Softmax 支持末轴，`sum` 和 `mean` 支持整张量和按维归约。设备 RNG、通用训练、独立 Stream/Event 和 `torch.compile` 仍待接入。 [已注册的 ATen overload](coverage.json)

CUDA 对照使用同一份输入和 `ieee` FP32 矩阵乘法模式。对照脚本分别保存 Eager 墙钟、CUDA Event 与 Vulkan timestamp。 [PyTorch 2.9 的 CUDA 精度设置](https://docs.pytorch.org/docs/2.9/notes/cuda.html#tensorfloat-32-tf32-on-ampere-and-later-devices)

```powershell
python bindings/torch-flux/tests/bench_operators.py
```

[PrivateUse1 官方接入文档](https://docs.pytorch.org/tutorials/advanced/privateuseone.html) · [完整性能记录](../../benchmarks/torch-flux-operators.json)

## FP32 训练验证

重新执行 build.ps1 后运行 tests/test_training.py 对应的 unittest。SiLU、Tanh 和 Sigmoid 的一阶反向由 PyTorch Autograd 调用 PrivateUse1，Rust 通过标量表达式生成 Vulkan 内核。非连续输入先在设备上打包。add_.Tensor 对完整连续存储先计算再复制写回，保留别名及版本计数，拒绝非连续目标。

在 PyTorch 2.9.1+cu128 下，22 项 Torch 测试和 21 项 Rust 工作区测试通过。两层无偏置矩阵乘法与 SiLU 组合使用均方误差和 torch.optim.SGD(foreach=False) 迭代五次，与 CPU 对照各步损失和最终权重。尚未验证混合精度、AdamW 或高阶梯度。

运行 tests/bench_silu.py 测量设备驻留的 4194304 个 FP32 元素，预热 10 次，逐样本同步 30 次。[实测结果](../../benchmarks/torch-silu.txt) 中显式 sigmoid 与乘法共两次调度，端到端 P50 为 248.6 微秒。融合 SiLU 一次调度为 96.3 微秒，PyTorch CUDA Eager 为 42.7 微秒。主机调用分别为 49.9、29.6 和 7.1 微秒。设备独立执行时间与实际显存流量未测，下一步需区分框架开销、内核缓存与设备耗时。

## 按维归约与带偏置训练

FP32 的 sum.dim_IntList 和 mean.dim 支持负轴、多轴、keepdim 及空轴列表。ATen 规范化为最多 64 维的位掩码，TensorDesc 按输出和归约坐标分别生成步幅寻址，保留偏移与零步幅。部分轴非空归约只提交一次 dispatch。整张量走原有分层归约，空归约按输出形状填充零或 NaN。形状和步幅目前参与内核编译，频繁变形场景的编译开销待测。

tests/test_axes.py 验证切片、转置、广播和空维度。两层带偏置 nn.Linear 与 SiLU 使用逐样本均方误差和 SGD 连续训练四步，对照 CPU 的各步损失、所有参数的梯度和最终权重。全套 24 项 Torch 测试与 22 项 Rust 测试通过。仍需验证更多模型、混合精度和优化器。

tests/bench_axes.py 使用同一份设备驻留 FP32 数据，预热 10 次，逐样本同步 30 次。RTX 5060 Laptop 的端到端中位数如下，单位为微秒。所有 Vulkan 数据点均为一次 dispatch。未测设备时间、物理流量和冷启动。

|输入与求和轴|[初版](../../benchmarks/axes-pre.txt)|[采用的交错读取](../../benchmarks/axes-post.txt)|[已撤销的短轴策略](../../benchmarks/axes-final.txt)|CUDA Eager 与交错读取同轮|
|---|---:|---:|---:|---:|
|128×1024 轴 0|68.7|86.8|97.0|17.5|
|128×1024 轴 1|64.2|64.0|66.0|16.7|
|转置后 1024×128 轴 1|74.4|66.5|98.5|18.5|
|4096×1024 轴 0|274.3|122.1|127.8|40.8|
|4096×1024 轴 1|138.3|140.6|142.4|36.6|
|转置后 1024×4096 轴 1|266.1|131.0|127.2|39.9|

交错读取让邻近线程沿输出的连续维取数。小矩阵轴 0 出现回退，全部样例仍慢于 CUDA。下一步需要分离主机开销与设备耗时，并实测选择分块大小。

## LayerNorm 与 Softmax 梯度

新增 FP32 native_layer_norm、native_layer_norm_backward 和 _softmax_backward_data。仿射 LayerNorm 前向和末轴 Softmax 反向共用行归约模板。每个工作组处理一行，LayerNorm 使用两遍中心化方差计算并保存均值与标准差倒数。融合要求非空、连续且覆盖完整存储，仿射路径还要求权重、偏置和六个存储绑定。其余布局及 LayerNorm 反向由已有 Vulkan 原语组合。没有引入 CPU 回退。

在 RTX 5060 Laptop 和 PyTorch 2.9.1+cu128 上，tests/bench_norm.py 对驻留 FP32 输入预热 10 次，逐样本同步 30 次。下表为端到端 P50 微秒。CPU 参考验证在计时外完成。[组合路径记录](../../benchmarks/norm-composed.txt)和[融合路径记录](../../benchmarks/norm-fused.txt)包含 P95、主机调用时间和 Vulkan 调度数。

|操作|形状|组合|融合|同轮 CUDA Eager|
|---|---|---:|---:|---:|
|LayerNorm 前向|1024×128|229.3|91.0|23.9|
|LayerNorm 前向|1024×1024|273.8|114.9|38.4|
|Softmax 反向|1024×128|126.9|81.0|23.2|
|Softmax 反向|1024×1024|169.0|101.6|41.0|

前向归一化从 9 次调度减少到 1 次，Softmax 反向从 4 次减少到 1 次。四组均慢于 CUDA。设备时间、显存流量和冷启动尚未分离，后续需测行宽调度与主机提交开销。

28 项 Torch 测试和 22 项 Rust 测试通过。tests/test_norm.py 对照 CPU 验证非连续视图、空批次、多维归一化、仿射参数梯度和宽行。Linear、LayerNorm、SiLU、Linear、Softmax 组合网络用加权输出均值训练三步，比较每步损失、各参数梯度和最终参数。尚未验证混合精度、极端动态范围和二阶导数。

## 批量矩阵乘法与 Transformer

FP32 bmm 将批次映射到 Vulkan 工作组 Z 维，受设备单次调度维度上限约束。普通分块路径支持正步幅、零步幅和偏移。寄存器路径复用 64×64 分块，需要 256 线程、8 KiB 共享内存、连续左输入，右输入可为连续矩阵或其末两维转置。直接在共享内存内调整右矩阵排列，避免单独转置。矩阵高度和宽度至少 64，内维至少 32，内维与输出宽度均需为 4 的倍数。

SDPA 使用 PyTorch 数学分解，_safe_softmax 对全负无穷行输出零。普通 Softmax 保留原语义。新增整块连续 FP32 zero_ 和不同分配间的 FP32 视图写回，后者保守拒绝无法证明不重叠的目标。没有 CPU 计算回退。

tests/test_attention.py 验证随机尺寸输入、空维、边界、广播、转置、切片、Q/K/V 梯度及浮点加法掩码，包含完全屏蔽行。标准 TransformerEncoderLayer 使用 batch_first、32 维、4 头、SiLU 和零 Dropout，训练两步 SGD 并对照 CPU 的输出、损失、所有参数梯度和最终权重。Torch 测试共 34 项通过，Rust 工作区共 22 项通过。尚未验证布尔掩码、is_causal、非零 Dropout、混合精度和推理专用快速路径。

tests/bench_attention.py 在 RTX 5060 Laptop 上关闭 CUDA TF32，使用相同的设备驻留 FP32 数据，16 批、头维 64。10 次预热，30 次逐样本同步，计时外精确核对结果。表中数字为端到端 P50 微秒。两组 Vulkan 均每项一次调度。[普通分块](../../benchmarks/bmm-tiled.txt)与[寄存器分块](../../benchmarks/bmm-register.txt)附 P95 及主机调用时间。

|序列长度|乘积|普通分块|寄存器分块|同轮 CUDA Eager|
|---|---|---:|---:|---:|
|64|QKᵀ|104.7|67.2|31.4|
|64|PV|90.0|70.6|31.1|
|128|QKᵀ|144.9|79.6|32.6|
|128|PV|132.6|89.5|32.0|
|256|QKᵀ|370.6|113.2|56.4|
|256|PV|323.5|123.0|55.5|

六项仍慢于 CUDA。这里只测独立矩阵乘法，完整注意力仍会物化分数矩阵。后续需测完整 SDPA、设备耗时、峰值显存及二维矩阵的性能回归。

## AdamW 与动态系数

新增 mul_.Scalar、mul_.Tensor、add_.Scalar、lerp_.Scalar、addcmul_、addcdiv_。连续 FP32 的标量更新、插值和乘除加直接写回原缓冲。其他支持的布局通过设备表达式和复制写回。动态系数使用 Vulkan push constant，避免按数值重编译。tests/test_optimizer.py 验证别名、版本计数、非连续源和显式重载。标准 AdamW 使用 foreach=False、fused=False，连续六步对照 CPU 的权重、步数及两个矩估计。37 项 Torch 测试和 23 项 Rust 测试通过。

tests/bench_adam.py 在 RTX 5060 Laptop 上测单个驻留 FP32 参数与固定梯度，前 10 步预热，后 30 步逐步同步，末步对照 CPU。端到端 P50 单位为微秒。4096 和 1048576 个参数按此顺序在同一进程测试，后者可能复用前者的缓存。

|元素数|[组合](../../benchmarks/adam-pre.txt)|[动态系数](../../benchmarks/adam-push.txt)|[原地融合](../../benchmarks/adam-fused.txt)|同轮 CUDA Eager|
|---|---:|---:|---:|---:|
|4096|17754.8|479.0|267.6|129.9|
|1048576|660.7|657.3|320.5|144.5|

每步从 14 次调度降至 8 次，仍慢于 CUDA。未测设备独立耗时、峰值和整模型训练吞吐。没有验证 AMSGrad、foreach、融合版 AdamW 或混合精度。

## 动态形状与缓存

GEMM 各分块变体、批矩阵步幅和偏移、Softmax 列数、行归约列数及按轴归约元数据改由 Dispatch 传入。普通布局使用最多 128 字节的 Vulkan push constants，按轴归约超过 15 维使用独立元数据缓冲。工作组大小、分块、转置模式、轴划分与交错策略仍区分 pipeline。录制重放固定录制时的参数。

运行 cargo test --release --test dynamic -- --nocapture。在 RTX 5060 Laptop 上依次改变八组尺寸，每次同步后计时、提交并同步，校验读回在计时外。下表为八次总耗时，单位微秒。第一遍包含缓存未命中与设备执行，第二遍复用同一进程内的缓存。没有清空驱动缓存，不能将第一遍视为独立编译时间。

|操作|初版未命中|改后未命中|初版首遍|改后首遍|初版第二遍|改后第二遍|
|---|---:|---:|---:|---:|---:|---:|
|mm|8|1|666672|179410|631|594|
|bmm|8|1|652280|81340|638|597|
|Softmax|8|1|300203|36560|616|591|
|按轴归约|8|2|240191|61552|609|589|

第二遍均无未命中。测试还验证 16 维归约。37 项 Torch 测试和 24 项 Rust 测试通过。逐元素广播的通用寻址、部分专用算子及其他图级缓存仍可能按形状编译。

## 转置权重与 addmm 写回

mm 和 addmm 将二维视图作为单批次交给步幅及转置寄存器路径。addmm 在输出写回时应用运行时 alpha、beta 和广播偏置的偏移与步幅。beta 为零时跳过偏置读取。空矩阵、alpha 为零和不满足绑定上限时保留原路径。

tests/bench_dynamic.py 在 RTX 5060 Laptop 上测设备驻留 FP32，关闭 TF32，预热 10 次、逐样本同步 30 次。下表是端到端 P50 微秒。[改前](../../benchmarks/linear-before.txt)与[改后](../../benchmarks/linear-after.txt)包含 P95、主机调用、调度数和行内核对照。

|M×K×N|mm 改前/改后|addmm 改前/改后|同轮 CUDA mm/addmm|
|---|---:|---:|---:|
|8×128×256|328.1 / 85.0|471.0 / 71.8|21.1 / 30.9|
|64×256×256|367.9 / 77.7|409.0 / 87.6|33.6 / 45.0|
|128×512×512|429.2 / 107.8|471.9 / 112.8|50.1 / 56.4|

mm 从两次调度降到一次，addmm 从四次降到一次。38 项 Torch 和 24 项 Rust 测试通过，包含转置尾块、广播偏置、忽略 NaN 偏置。开发中一次并行 Vulkan 测试进程异常退出，串行及随后两次完整复跑通过，原因尚未定位。

## 短行调度

当行数至少 128 时，Softmax、Softmax 反向和仿射 LayerNorm 前向在工作组中并行处理多条短行，总线程数至少达到设备支持的 128 以内的最大二次幂。尾组无效行参与同步但不写回。Softmax 保留每线程首个指数值，短行无需再次计算指数。39 项 Torch 和 25 项 Rust 测试通过，覆盖非整组尾行、单列、全屏蔽和非有限值。另有大块显存测试单独运行。

同一 bench_dynamic.py、1024 行、FP32，10 次预热、30 次同步测量。端到端 P50 微秒如下。[原始数据](../../benchmarks/linear-after.txt)及[多行结果](../../benchmarks/rows-multi.txt)含 CUDA 对照。

|列数|Softmax 原始/多行|LayerNorm 原始/多行|
|---|---:|---:|
|16|76.5 / 67.2|77.3 / 71.3|
|32|68.6 / 73.4|82.9 / 81.8|
|64|77.4 / 75.8|80.7 / 86.9|
|128|77.9 / 80.5|87.4 / 90.5|
|1024|103.2 / 106.3|117.9 / 108.9|

仅 16 列同时呈现明显改善，部分尺寸回退。128 和 1024 列仍为单行调度。没有单独测量设备时间，需继续评估主机提交波动。

## 分段扫描与反向

FP32 cumsum 支持单个正轴、负轴、标量和空张量。任意轴按逻辑段索引，非连续视图先在设备上打包。flip 在设备上逐轴反向，用于 Autograd 反向扫描。tests/test_scan.py 在随机切片、空张量、跨块长行和多轴翻转上与 CPU 对照。41 项 Torch 测试及 26 项 Rust 测试通过，另有显存测试需单独运行。

[bench_scan.py 测量结果](../../benchmarks/torch-scan.txt)来自 RTX 5060 Laptop 驻留 FP32 输入，预热 10 次、同步 30 次。1024×128 末轴扫描端到端 P50 为 89.3 微秒，CUDA Eager 为 18.8 微秒。1000 万长向量为 3954.4 和 262.9 微秒。长向量仍有 9 次调度并反复访问全局缓冲，保留原浮点加法树限制了进一步合并。接入分段寻址后复测 Rust 的长向量 P50 为 4337.4 微秒，之前为 4262.5 微秒。

## FP16 存储、FP32 累加的矩阵乘法

mm、bmm 和 addmm 接受 FP16 输入并返回 FP16。FP32 API 保留原精度。需要 storageBuffer16BitAccess。通用 8×8 分块路径处理尾部和不具备协作矩阵能力的设备。硬件路径检查 KHR cooperative matrix 的 16×16×16 精确类型、计算阶段、32 线程子组、完整子组特性、Vulkan 内存模型和设备作用域。对齐时以每子组 16×16 或 32×32 输出运行。编译产物来自 shaders/half_gemm.comp，执行 shaders/build_half.ps1 可用 Vulkan SDK 重新生成三个 SPIR-V 模块并运行 spirv-val。模块只通过内部固定布局注册，沿用同一 Vulkan 队列与 pipeline 缓存。

RTX 5060 Laptop 的 tests/half.rs 实测创建了三条 pipeline，Rust 工作区 27 项测试通过，启用 Khronos 验证层后没有 VUID 报错。Torch 43 项测试通过，包括随机半精度矩阵、转置、奇数尺寸、K 为零及 mm/bmm 一阶梯度。仅测试矩阵路径，不代表全模型 AMP 支持。

[bench_half.py 结果](../../benchmarks/half-gemm.txt)使用设备驻留 FP16、FP32 累加，关闭 CUDA 低精度归约和 TF32。10 次预热、30 次同步。1024 方阵转置右乘 Vulkan 端到端 P50 为 495.6 微秒，CUDA Eager 为 129.5 微秒。小矩阵 8×128×256 为 81.6 与 19.6 微秒。全部形状仍落后，下一步应测设备执行与内存访问，不从扩展支持推断硬件利用率。

## 显式混合精度训练

同一 Flux 设备内支持 FP32 和 FP16 间的 half()、float() 与匹配形状的 copy_，目标需要完整连续存储。FP16 按轴 sum/mean 在设备上提升至 FP32 做归约，默认转回 FP16，也可指定 FP32 输出。tests/test_half.py 验证奇数尾部、切片、非有限值和带偏置线性层四步 AdamW。训练中用 FP32 主参数、FP16 GEMM 输入和输出、FP32 累加、FP32 损失及优化器状态，每步核对损失与参数梯度，末步核对参数和两个矩估计。该路径需要显式转换，未接入自动混合精度、梯度缩放或 BF16。验证层下 45 项 Torch 和 27 项 Rust 测试通过，另有独立大块显存测试。

[显式转换基准](../../benchmarks/torch-mixed.txt)包含每次前向的输入、权重、偏置和输出四次转换及一次 addmm。RTX 5060 Laptop，10 次预热、30 次同步测量。32×64×32 的端到端 P50 是 222.1 微秒，CUDA Eager 为 89.8 微秒。128×512×512 是 216.2 和 66.9 微秒。后续可通过权重版本检查复用转换结果，并将输出转换并入写回。未测转化缓存收益。

## PyTorch 自动混合精度

在支持 FP16 存储的设备上，将前向放进 `with torch.autocast("flux"):`，在上下文外反传和更新参数。AutocastPrivateUse1 为 linear、mm、addmm、matmul、bmm 选择 FP16，沿用底层算子的布局和维度限制。SiLU、ReLU、GELU 和 LayerNorm 提升到 FP32，softmax、sum、mean 默认指定 FP32 输出。其余操作沿用原有分发，可能拒绝半精度输入。未验证 GradScaler、BF16 和完整 Transformer 混合精度训练。全量半精度归约先转换为 FP32，仍需中间缓冲。

启用 Vulkan 验证层后 Torch 46 项测试通过。test_half 覆盖四轮 Linear 与 AdamW 的损失、梯度、FP32 参数和两阶矩对照，以及转置和权重复用。相同上下文内第二次 Linear 只需输入转换和 GEMM 两次派发。更新权重后必须重新进入上下文。

tests/bench_amp.py 使用设备常驻输入、no_grad、FP32 输入输出和可精确表示的随机数据，每组先核对 CPU，再预热 10 次并逐次同步测量 30 次。benchmarks/torch-amp.txt 记录首调用派发数、热运行主机调用耗时和同步墙钟，不含主机传输、编译或独立 GPU 时间。RTX 5060 Laptop 上三组开启缓存后的墙钟中位数分别为 146.7、139.9、165.9 微秒，CUDA Eager 为 60.7、57.0、50.3 微秒。前两组主机调用本身已超过 CUDA 同步耗时，下一步需测量转换和矩阵乘之间的独立提交成本，并验证批量提交收益。

### 动态输入 Encoder

AMP 下高秩带偏置的 Linear 先整理为连续布局，复用 addmm。SDPA 在 FP32 下执行已有数学分解，残差加法按类型提升。QKV 反向支持连续半精度切片写入，每个线程负责一个 32 位字并保留边界外的半字。FP16 清零目前要求偶数元素和完整连续存储。test_attention 的 8 项验证层测试通过，包括三步不同形状的单层 SiLU Encoder（dropout=0，SGD）对照 CPU FP32 的输出、输入和参数梯度、最终参数。尚未验证多层和非零 dropout。未融合的同形半精度加法需要四次派发，见 benchmarks/half-add-before.txt。

### FP16 二元 Map

相同形状且占满连续存储的半精度加减乘除使用一个 Map，每线程解包两个元素，在 FP32 下运算并一次舍入写回。加减的 alpha 走推送常量。广播和非连续输入继续使用显式 FP32 中间张量，add_ 另需写回原存储。test_half_map 覆盖空输入、奇数长度、非有限值、原地相加和派发计数。验证层下 Torch 49 项、Rust 27 项通过，Rust 大池测试本轮跳过。

RTX 5060 Laptop 上 tests/bench_half_add.py 对设备常驻输入先核对 CPU，预热 10 次，同步计时 30 次。benchmarks/half-add-before.txt 和 half-add-after.txt 记录全部样本组统计。三组加法派发均由 4 降至 1，同步中位数依次从 200.9、185.6、189.4 降至 89.2、70.7、72.5 微秒，同轮 CUDA Eager 为 16.2、16.5、18.8 微秒。主机调用中位数 43.7、32.9、24.3 微秒，均超过 CUDA 同步延迟。下一步需分离提交与等待成本；本次未测独立 GPU 时间、显存流量或整层训练加速比。

### ReLU 和 GELU 的反向传播

Expr::select_le 将比较和条件选择编入 Map 或 Map→Reduce。threshold_backward 使用此路径，输入等于阈值时返回零，NaN 比较为假。GELU 的默认前向和一阶导数共用正态 CDF 尾部多项式，替代独立前向 WGSL。tanh 模式按对应近似求导。当前梯度接口要求同形 FP32 输入，非连续输入先整理，尚未验证高阶梯度。

test_activation_vjp 比较 CPU 与 Vulkan 的空输入、转置、随机值、零点和尾部。test_amp_encoder 额外测试两个连续 TransformerEncoderLayer，分别使用 ReLU 和 GELU，dropout 为零，三组动态输入逐步比较 CPU FP32 与 Flux AMP 的输出、损失、输入梯度、全部参数梯度和 SGD 更新结果。未覆盖非零 dropout 或完整语言模型。

tests/bench_activation.py 在 RTX 5060 Laptop 上使用设备常驻 FP32 数据，核对 CPU 后预热 10 次，每组同步测量 30 次。benchmarks/torch-activation.txt 保存三组形状的主机与墙钟统计。对于 3×11×64，ReLU、默认 GELU、tanh GELU 的反向各派发一次，同步中位数为 75.0、87.5、75.7 微秒，CUDA Eager 为 19.8、14.6、15.2 微秒。主机调用中位数为 39.6、48.5、35.2 微秒，需继续分析调度与提交开销。未独立测量 GPU 时间或训练吞吐量。
本轮启用 Vulkan 验证层，Torch 50 项与 Rust 27 项通过，大显存池测试跳过，日志无 VUID。

### 训练随机数和 Dropout

单设备 Flux 使用 Philox4x32-10。每个非空且 0 < p < 1 的训练调用在互斥锁内领取一个 64 位序号，设备计数器的低位按四元素组索引。torch.manual_seed 会重置种子与序号，torch.flux.get_rng_state() 和 set_rng_state(state) 保存和恢复 16 字节 CPU 状态。当前仅 dropout 使用该状态，未实现独立 torch.Generator。随机序列与 CPU、CUDA 各自独立。

native_dropout 在一次连续 FP32 派发内生成随机数、写布尔掩码并缩放输入。native_dropout_backward 复用掩码。FP16 通过设备上 FP32 转换实现，非连续输入可能需要整理。test_dropout 逐位比较独立整数参考的 4099 个掩码位，覆盖三组概率、空输入、边界概率、转置、反向及状态恢复。双层 GELU Encoder 在 p=0.15 和 AMP 下可重放输出与全部一阶参数梯度，该测试未比较跨设备整网训练轨迹。验证层下 Torch 53 项及 Rust 27 项通过，大显存池用例跳过。

tests/bench_dropout.py 使用同一份 FP32 输入，p=0.25。前向按各设备实际掩码核对 CPU 结果，反向使用同一份布尔掩码。设备常驻，预热 10 次，30 次逐次同步。RTX 5060 Laptop 上 2×9×32 的前向与反向各一次派发，墙钟中位数 80.8 和 75.1 微秒，CUDA Eager 为 19.4 和 20.8 微秒。仅主机调用已达 42.8 和 39.1 微秒，需继续分析提交和分配成本。完整统计见 benchmarks/torch-dropout.txt，不含独立 GPU 时间和主机传输。

### 短序列融合 SDPA

标准 torch.nn.functional.scaled_dot_product_attention 在 Flux 上根据输入选择融合前向。支持非空 FP32 [B,H,M,D] 查询及同批次、头数、深度的 [B,H,N,D] 键和值，N 和 D 均不超过 128。支持自定义缩放及左上因果掩码。显式 mask、非零 dropout、GQA、超限形状等转交 PyTorch 原有 composite 实现，仍受底层 Flux 算子限制。AMP 延续 FP32 注意力策略。

shaders/attention.wgsl 每个工作组处理一行，工作组宽度按 N 和 D 的较大值向上取二次幂。形状、偏移、步幅、缩放和因果标志使用 84 字节推送常量。推理不分配全局注意力矩阵。训练要求五个存储绑定，额外保存 B×H×M×N 个 FP32 概率，反向复用矩阵乘和 softmax VJP，只支持一阶梯度。长序列分块、重算式反向和混合精度内核待实现。

test_short_sdpa 对照输出和 Q/K/V 梯度，覆盖偏移、转置、不等长、因果掩码、单元素、128 上界及 129 回退。本机 PyTorch 2.9.1 CPU 默认 SDPA 在因果模式下 scale 为 -0.25 或 0 时出现 NaN，这两组使用 CPU 显式先缩放后掩码的矩阵乘与 softmax 参考。原有 additive mask、双层 AMP 训练和 dropout 回归继续运行。

tests/bench_sdpa.py 在 RTX 5060 Laptop 上使用相同常驻 FP32 输入，关闭 CUDA matmul TF32，先对照 CPU，再预热 10 次、同步测量 30 次。benchmarks/sdpa-before.txt、sdpa-scalar.txt、sdpa-after.txt 分别记录原分解、融合标量循环和最终四元素展开。四组派发都从 6 降至 1。最终 Flux 同步中位数为 91.9、108.0、88.3、353.3 微秒，同轮 CUDA Eager 为 23.4、38.5、25.6、39.3 微秒。展开后最小组比标量循环慢 7.6 微秒，其他三组下降。短序列仍受主机调用影响，128 键的整段注意力主机调用仅占 50.1 微秒，需进一步测量 GPU 时间并评估多查询共享 K/V 分块。本轮没有单独测 GPU 时间、显存流量、编译或训练吞吐量。
启用 Vulkan 验证层后 Torch 54 项、Rust 27 项通过，日志无 VUID，大显存池测试跳过。

### 长序列和多查询 SDPA

仍使用同一 FP32 API、推送常量布局和一阶 VJP。逐行算法支持 D≤128、N≤2048。长行由 128 线程分轮打分，用共享内存归约，再用空闲线程分摊 V 的加权求和。D=64、M≥8、128≤N≤8192 且 Q/K/V 最后一维步幅为 1 时，改用 8 查询 × 16 键的分块算法。每组在共享内存中复用 K/V，以在线 softmax 更新最大值、归一化因子和加权和。因果模式跳过整块未来键。训练额外写出每个分数并在同一次派发中归一化，仍需 O(BHMN) 的概率存储。对于不能分块的非因果 M≥128 且 N>128 的情况，调度器保留 PyTorch composite 路径，避免已观察到的逐行退化。当前阈值来自本机测量，尚未跨设备调优。

tests/bench_long_sdpa.py 对同一份设备常驻 FP32 输入核对 CPU，预热 10 次，同步计时 30 次。RTX 5060 Laptop 数据存于 benchmarks/long-sdpa-{before,row,tile,after}.txt，依次为原版、长行、分块推理、最终训练和推理共用的版本。表内为推理同步墙钟中位数，单位微秒。原版除 N=128 为一次派发外均为六次，最终均为一次。

| 头数 | 查询 | 键 | 原版 | 逐行 | 最终 | CUDA Eager 同轮 |
|---|---|---|---|---|---|---|
| 8 | 1 | 129 | 492.2 | 131.1 | 121.5 | 50.3 |
| 8 | 1 | 512 | 550.9 | 177.1 | 172.2 | 105.2 |
| 8 | 1 | 2048 | 885.9 | 437.5 | 444.5 | 361.5 |
| 8 | 128 | 128 | 352.9 | 352.9 | 128.3 | 39.2 |
| 4 | 129 | 257 | 558.0 | 383.5 | 150.2 | 72.1 |
| 4 | 256 | 256 | 525.5 | 617.3 | 163.5 | 68.6 |
| 2 | 512 | 512 | 539.7 | 1189.2 | 229.3 | 106.5 |

test_long_sdpa 覆盖 129 至 8192 键、非零偏移、转置、非整块尾部、因果和非因果、推理及全部 Q/K/V 梯度。用例中推理返回时活跃分配增量等于输出字节数。未测峰值、实际显存流量、独立 GPU 时间或训练吞吐。单 token 仍只有每头一个工作组，后续要测分段归约与额外派发的权衡。
本轮验证层下 Torch 55 项、Rust 27 项通过，日志无 VUID，大显存池测试跳过。

### 分块 SDPA 的重算式反向

支持八个存储绑定的设备在上述 D=64 分块训练路径中，保留 Q/K/V、前向输出和每个查询的最大分数与指数和。两个 8×8 分块内核分别按查询和键分工，重算概率。用输出与上游梯度的点积求 softmax 修正项。每个梯度元素由一个工作组写入，不需要原子加法或完整概率矩阵。非连续输入在反向会额外整理为连续布局。绑定不足时保留原概率矩阵路径或 PyTorch 分解，未在低绑定数硬件验证。仅支持一阶梯度。

tests/bench_sdpa_train.py 分别传入 flux 和 cuda，独立进程使用同一随机种子、设备常驻 FP32 输入 [1,2,N,64]，核对 CPU 输出和 Q/K/V 梯度，预热 10 次后逐次同步测量 30 次。分进程是因为本机 PyTorch 2.9.1 在同进程先执行 Flux 再执行 CUDA 反向时触发 autograd engine 的 opt_ready_stream 断言，此兼容性问题尚未解决。RTX 5060 Laptop 的记录见 benchmarks/sdpa-train-{before,after,cuda}.txt。

| N | 原前向活跃增量 KiB | 新前向活跃增量 KiB | 原训练步 μs | 新训练步 μs | CUDA Eager μs |
|---|---|---|---|---|---|
| 128 | 192 | 66 | 504.9 | 382.4 | 319.1 |
| 256 | 640 | 132 | 509.6 | 451.5 | 337.4 |
| 512 | 2304 | 264 | 806.8 | 749.4 | 427.8 |
| 1024 | 8704 | 528 | 2543.8 | 2271.6 | 1320.2 |

表中训练步只计 SDPA 前向及一次 VJP 的同步中位耗时，派发从 7 降至 3。活跃增量含输出，未测峰值显存、硬件流量和独立 GPU 时间。长行仍有重复点积和跨块读取，后续需评估更大分块及子组归约。test_compact_vjp 验证非连续上游梯度、负和零缩放、非方形因果掩码、尾块与活跃字节数。验证层下 Torch 56 项、Rust 27 项通过，未见 VUID，大显存池用例跳过。

### Token 查询和稠密 Embedding 梯度

nn.Embedding 沿用 ATen 分解。index_select 用按轴 Gather 支持 FP32 数据和 int32/int64 标量或向量索引。embedding_dense_backward 使用按行的 Scatter-Add，按块逆序构建链表，再按输入位置升序累加，支持 padding_idx 和 scale_grad_by_freq。词表至少 1024 行且 token 数少于行数一半时，先清零稠密梯度，再由每个 token 的首次出现位置负责写回对应行。中间表有 T + V×ceil(T/C) 个 u32，V 为词表行数，T 为 token 数，C 为 128 或 1024。超大词表和长序列仍需控制中间表内存。未覆盖 sparse=True、max_norm、独立 index_select 的反向或 FP16 权重。

完整 CPU 整数上传时按元素宽度记录整块存储的索引上界。视图共享记录，普通 FFI 访问保守失效，拷贝写入时重新建立或清除。已证实范围合法时仍在 GPU 上检查地址，省去错误标志回读。无记录、包含负数或上界过大的索引走同步检查路径。test_embedding 涵盖别名写入、缩小表范围、越界、高 32 位、空索引、重复 token、跨块重复、转置和频率缩放。两步 FP32 AdamW 用例串接 Embedding、GELU Encoder 与 Linear，对照 CPU 的输出、嵌入梯度和更新后嵌入参数。

RTX 5060 Laptop，tests/bench_embedding.py 对照 CPU，预热 10 次，逐次同步测量 30 次。benchmarks/embedding-{before,bound,sparse,after}.txt 分别记录初版、缓存上传范围、按出现行调度以及保留小表原调度的最终结果。初版已经包含新算子。表中为同步中位数，单位微秒，前向和反向分别为一次和两次计算派发。清零与传输不计入计算派发数。

| 词表行数 × 宽度 / token 数 | 查询初版 → 最终 | CUDA 查询 | 反向初版 → 最终 | CUDA 反向 | 含索引上传的查询 Flux / CUDA |
|---|---|---|---|---|---|
| 128 × 64 / 32 | 362.1 → 82.3 | 21.7 | 406.8 → 111.5 | 30.3 | 302.3 / 28.1 |
| 8192 × 128 / 512 | 385.6 → 80.4 | 16.4 | 437.1 → 181.1 | 38.5 | 331.4 / 49.9 |
| 32768 × 256 / 2049 | 372.4 → 91.6 | 26.7 | 1066.8 → 364.1 | 183.0 | 383.8 / 37.2 |

最后一列包含 CPU 索引扫描与上传，其余输入常驻设备。上传对小批次成本显著，后续需测暂存缓冲复用和提交合并。未单独测 GPU 时间、实际流量或峰值。
本轮启用验证层，Torch 61 项、Rust 27 项通过，未见 VUID，大显存池用例跳过。

### 分类损失

_log_softmax 与 _log_softmax_backward_data 复用末轴行归约，以移位后的 logits 减去指数和的对数。nll_loss_forward 归约每行目标类的负对数概率和权重，nll_loss_backward 将梯度写回目标列。标准 CrossEntropyLoss 支持 FP32 [N,C]、非空类别维、int64 [N] 标签、类别权重、ignore_index、none/sum/mean。Token 批次先展平批次与序列维。AMP 交叉熵提升至 FP32。暂未覆盖单个无批次样本、空间损失、标签平滑或软标签。标签范围无法从上传记录确认时会同步检查错误标志。

test_loss 的 5 项验证层测试通过，覆盖非连续输入、极端 logits、空批次、全忽略、越界、AMP 及两步 Embedding + Encoder + Linear 的 AdamW 对照。按本轮优先级暂未进行性能测试。

### 张量拼接与拆分

aten::cat 对同类型存储按字节拼接，支持负轴、空输入张量、非连续布局、奇数长度和 FP16 到 FP32 混合提升。两个输入为一组逐层合并，单输入也返回独立存储。stack 前向、split 和 chunk 的反向复用该路径。test_join 三项验证层测试通过，包括八种存储类型、随机输入、一阶 FP32 梯度和只消费部分分块。未验证 out 重载，暂未进行性能测试。

### 比较、条件选择与布尔掩码

比较原语支持 eq、ne、lt、le、gt、ge 的 Tensor 和 Scalar 重载。支持同类型 FP32、int32、int64 和 bool 输入及可表示的标量。int64 分别比较有符号高字和无符号低字。比较结果按 4 个布尔值一组写入。逻辑与、或、异或及按位组合目前限布尔张量。logical_not 也接受上述数值类型。

where.self、masked_fill.Scalar 和 masked_fill_.Scalar 使用布尔条件和 FP32 分支。广播输入先在设备上整理。原地写回要求非重叠目标。test_masks 核对非连续视图、广播梯度、NaN、64 位整数、空输入、混合设备报错和掩码别名。标准 SDPA 的布尔掩码可走 PyTorch 分解路径，包含全屏蔽行的前向和 Q/K/V 梯度已经对照 CPU。未验证所有 mixed dtype、out 或高阶梯度。

本轮损失函数、拼接和掩码合并回归共通过 74 项 Torch 和 27 项 Rust 测试，大显存池测试跳过。coverage.json 与本机 PrivateUse1 实际注册的 aten:: 集合双向核对，共 90 个含反向、重载及存储的接口。测试环境为 PyTorch 2.9.1+cu128，启用 Vulkan 验证层。本轮按算子覆盖优先的要求暂未跑性能基准。
