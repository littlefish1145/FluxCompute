# FluxCompute

FluxCompute 用 Rust 和 ash 驱动原生 Vulkan 计算队列。数组表达式和 Rust-like Kernel DSL 生成 WGSL，Naga 将 WGSL 编译成 SPIR-V，运行时负责显存分配、绑定、提交与同步。

## 快速开始

需要 Rust 1.88+ 和 Vulkan 1.2 驱动。Windows 还需要完整的 MSVC C++ 工具链与 Windows SDK。Vulkan SDK 的工具和验证层用于开发检查，运行时通过系统 Vulkan loader 加载驱动。

~~~powershell
cargo run --example vector_add
cargo run --example kernel_dsl
cargo run --example custom_kernel
~~~

### Level 3 · Array API

~~~rust
use fluxcompute::prelude::*;

fn main() -> Result<()> {
    let gpu = Gpu::auto()?;
    let a = gpu.array([1.0, 2.0, 3.0])?;
    let b = gpu.array([4.0, 5.0, 6.0])?;
    assert_eq!((&a + &b).eval()?.to_vec()?, [5.0, 7.0, 9.0]);

    let y = ((&a + &b) * 2.0).relu().sqrt().eval()?;
    println!("{:?}", y.to_vec()?);
    Ok(())
}
~~~

提供 `zeros::<T>`、`ones::<T>`、`arange`、`linspace` 和 `random::<T>`。`arange(0..1024)` 返回 FP32 数组，`linspace` 包含起止两端，长度为 1 时取起点。`random` 在主机均匀采样并上传，浮点采样范围为 [0, 1)。

逐元素表达式使用 FP32，等长数组参与计算，标量可广播。`eval()` 从输入推断设备并用一次 dispatch 计算，`to_vec()` 等待回读。`Buffer<T>` 和 `Array<T>` 使用相同的显存表示。旧的 `upload`、`alloc`、`read` 和 `Gpu::eval` 仍可调用。

可以叠加多个 `map`，再执行归约。

~~~rust
let total = gpu.arange(0..1_000_000)?
    .map(kernel!(|x| x * x))
    .map(kernel!(|x| x + 1))
    .sum()
    .eval()?;
println!("{:?}", total.to_vec()?);
~~~

多个 `map` 融合为一次逐元素 dispatch，`sum` 随后执行 GPU 归约并返回长度为 1 的数组。浮点归约顺序和舍入由 GPU 决定。

### Level 2 · Kernel DSL

标量 Kernel 可以混用数组与广播标量。`run` 需要至少一个 GPU 数组，并通过它推断设备和元素数。

~~~rust
use fluxcompute::prelude::*;

#[gpu_kernel]
fn activation(x: f32, bias: f32) -> f32 {
    let v = x + bias;
    if v > 0.0 {
        v
    } else {
        v * 0.01
    }
}

fn main() -> Result<()> {
    let gpu = Gpu::auto()?;
    let x = gpu.arange(-2..3)?;
    let y = activation.run(&x, 0.5)?;
    println!("{:?}", y.to_vec()?);
    Ok(())
}
~~~

参数、结果和数组元素可使用 `f32`、`i32` 或 `u32`，局部表达式还支持 `bool`。支持算术、比较、类型转换、数学函数、局部变量、`if/else` 和带字面量范围的 `for` 循环。每个循环的静态上限是 4096 次。宏在编译期解析语法并验证生成的 WGSL。`kernel!` 接受一个 FP32 参数，捕获主机变量会报编译错误。

并行 Kernel 使用显式数组与线程索引。`launch` 接收精确的逻辑线程数，自动绑定输入和输出，返回可等待的 `Submission`。

~~~rust
#[gpu_kernel(workgroup = 256)]
fn vector_add(
    #[read] a: &[f32],
    #[read] b: &[f32],
    #[write] c: &mut [f32],
) {
    let i = global_id().x;
    if i < c.len() {
        c[i] = a[i] + b[i];
    }
}

let mut c = gpu.zeros::<f32>(a.len())?;
vector_add.launch(&gpu, a.len(), (&a, &b, &mut c))?;
~~~

支持 `global_id()`、`local_id()`、`group_id()` 和 `barrier()`。并行 API 使用一维逻辑索引，跨 Vulkan 网格行时自动线性化。带 `barrier()` 的 Kernel 需要整工作组的启动范围，线程必须以一致的控制流执行同步。共享内存、原子操作和 subgroup 目前可按设备能力使用 Level 1 WGSL，相应的 Rust-like DSL 语法待扩展。

### Level 1 · Runtime API

已有的 WGSL 入口支持手写绑定、工作组网格、批量提交和性能测量。`kernel_with` 支持选择入口和指定 WGSL override。

~~~rust
let input = gpu.upload(&[1.0f32, 2.0, 3.0])?;
let output = gpu.alloc::<f32>(input.len())?;
let kernel = gpu.kernel(include_str!("../shaders/square.wgsl"))?;
let job = gpu.dispatch(&kernel)
    .bind(0, &input)
    .bind(1, &output)
    .workgroups([1, 1, 1])
    .submit()?;
job.wait()?;
assert_eq!(output.read()?, [1.0, 4.0, 9.0]);
~~~

绑定接口支持 `@group(0)` 的 storage buffer，描述符范围使用数组的逻辑大小。参与绑定的缓冲区需要非空，总字节数为 4 的倍数。超出设备单绑定限制时，按 `gpu.capabilities().limits` 分块上传和执行。WGSL 工作组内存与 storage buffer 需要不同的显式布局类型，例如固定长度工作组数组配合运行时长度的 storage array。

同一 `Gpu` 的命令按提交顺序执行。`Submission::wait()` 和 `.await` 都可等待 GPU 完成。`Buffer::read_async()?.await` 用 staging buffer 回读。用 `gpu.batch().push(dispatch)` 批量录制 dispatch。Vulkan fence 完成且引用释放后，显存才回到池中。`gpu.stats()` 返回池化与 Pipeline 缓存计数，`profile()` 报告 CPU 提交和可用的 GPU 时间戳。

内置算子保留加减乘除、数学函数、激活、归约、转置、矩阵乘法、前缀和、直方图、排序、卷积、灰度和高斯模糊。矩阵采用行主序。直方图与排序使用 `u32`，其余内置算子使用 `f32`。`Gpu::autotune` 实测设备支持的 32、64、128、256 工作组宽度，结果可通过 `GpuOptions::tuning_path` 持久化。设备和电源偏好使用 `fluxcompute::PowerPreference`，适配器信息使用库自己的 Vulkan 类型。

## 验证与性能

假设本机 SDK 位于 `M:\VulkanSDK`。在当前 PowerShell 进程中选用该 SDK，并开启 Vulkan 验证层。

~~~powershell
$env:PATH = "M:\VulkanSDK\Bin;$env:PATH"
$env:VK_LAYER_PATH = "M:\VulkanSDK\Bin"
$env:FLUXCOMPUTE_VK_VALIDATION = "1"
$env:FLUXCOMPUTE_REQUIRE_VULKAN = "1"
cargo test --workspace --all-targets
cargo test --workspace --doc
~~~

性能测试应使用普通驱动配置。`--cuda` 启用独立 CUDA 驱动对照。wgpu 和 CUDA 在基准中各自创建独立环境。报告包含计算时间中位数、CPU 提交、传输、融合及缓存统计。

~~~powershell
Remove-Item Env:FLUXCOMPUTE_VK_VALIDATION -ErrorAction SilentlyContinue
cargo bench --bench vector_add -- 10000000 51 --cuda
~~~

Windows 上 1000 万个 FP32 元素的 VectorAdd 实测如下。各组预热 5 次，取 51 次采样的中位数。

| 路径 | GPU 时间 | CPU 提交 |
| --- | ---: | ---: |
| FluxCompute · 手写标量 WGSL | 338.82 µs | 16.00 µs |
| FluxCompute · Array 向量化 | 336.32 µs | 13.40 µs |
| wgpu 对照 | 341.09 µs | 23.10 µs |
| CUDA 对照 | 343.04 µs | 2.90 µs |

同口径的优化前标量基准为 GPU 337.89 µs、CPU 22.10 µs。FluxCompute 的 CPU 指标涵盖准备、命令录制和提交。标量路径分项中位数为准备及录制 4.20 µs、`vkQueueSubmit` 11.60 µs。CUDA 的 CPU 指标是驱动启动调用耗时。符合条件的连续 FP32 表达式每线程处理四个元素。VectorAdd 向量化路径的有效带宽为 356.80 GB/s。

同轮 Add → Mul → ReLU 的 GPU 时间，融合为 393.70 µs，逐步执行为 786.82 µs。包含分配、主机复制与同步的单次主机上传、回读分别约为 2.17 GB/s、2.67 GB/s。

当前实机验证覆盖 Windows、RTX 5060 Laptop 和 NVIDIA 驱动 610.47。Linux 和 macOS 尚待实机验证，macOS 需要 Vulkan loader 和 Vulkan 1.2 portability 驱动。

### 默认显存池

Gpu::auto() 和 GpuOptions::default() 将空闲缓冲预算设为最大设备本地堆的 1/8，上限 1 GiB，并受显式存储上限约束。该预算不预分配显存。Gpu::pool_budget() 返回实际预算，pool_budget 设为 0 禁用缓存，其他显式值按字节计算，u64::MAX 表示自动。分配报告显存不足时会释放空闲块并重试一次。

在 RTX 5060 Laptop 上用 cargo test --release --test pool_large -- --ignored --nocapture 验证。每次申请 160 MiB 并清零、同步、释放，共 13 次，前 3 次预热。旧上限 128 MiB 下 0 次命中、13 次未命中，端到端 P50 为 80733 微秒。自动配置下 12 次命中、1 次未命中，P50 为 543 微秒，保留 256 MiB 大小类，手动清理后为零。该测试含驱动分配和清零，不代表纯 GPU 带宽。大块测试需要可用显存，单独执行。常规工作区测试 25 项通过。

### 排序与扫描调度

FP32 inclusive scan 在共享内存中加载本块及前一块，合并首轮局部步骤。后续每次调度合并两个步长，保持原 Hillis-Steele 加法树。u32 bitonic sort 在共享内存构造有序块，跨块阶段每线程处理一对元素，每轮末尾在组内完成剩余步骤。两者以 push constants 传参。二次幂长度排序直接返回结果，其他长度仍有一次设备内裁剪复制。

RTX 5060 Laptop 上执行 cargo bench --bench operators -- 15 5，预热 5 次，逐样本同步 15 次。对比[旧调度](benchmarks/scan-sort-before.txt)与[新调度](benchmarks/scan-sort-after.txt)。10,000,000 元素 FP32 前缀和端到端 P50 从 11317.2 降至 4262.5 微秒，主机调用 P50 从 4486.6 降至 59.7 微秒。1,048,576 个逆序 u32 排序从 43223.8 降至 1855.8 微秒，主机调用从 38912.9 降至 135.7 微秒。没有单独测量 GPU 时间或 CUB 对照。

常规 Rust 工作区测试 26 项通过。tests/vulkan.rs 用 20 组长度对照 CPU 排序及同顺序的浮点扫描，包含空、重复键、最大值、抵消、非二次幂尾块，并断言扫描和二次幂排序只提交一次。
