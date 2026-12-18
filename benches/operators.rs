//! Per-operator latency benchmark covering the Array/Gpu/Tensor/Stream APIs.
//!
//! Usage: cargo bench --bench operators -- [samples] [warmup]
//! Set FLUXCOMPUTE_BENCH_JSON=<path> to also write machine-readable results.

use std::{
    error::Error,
    fmt::Write as _,
    time::{Duration, Instant},
};

use fluxcompute::{
    BinaryOp, DType, Expr, Gpu, GpuOptions, MemoryFormat, Result, StorageHandle, TensorDesc,
    UnaryOp, kernel,
};

type BenchResult<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Clone, Copy)]
enum Work {
    Bytes(f64),
    Flops(f64),
}

struct Row {
    category: &'static str,
    name: &'static str,
    wall_p50: f64,
    wall_p95: f64,
    cpu_p50: f64,
    gpu_p50: Option<f64>,
    throughput: Option<(&'static str, f64)>,
}

const DEFAULT_SAMPLES: usize = 25;
const DEFAULT_WARMUP: usize = 5;

fn percentile_us(values: &mut [Duration], percent: usize) -> f64 {
    values.sort_unstable();
    let index = (values.len() * percent).div_ceil(100).saturating_sub(1);
    values[index].as_secs_f64() * 1e6
}

fn through(work: Option<Work>, seconds: f64) -> Option<(&'static str, f64)> {
    match work? {
        Work::Bytes(bytes) => Some(("GB/s", bytes / seconds / 1e9)),
        Work::Flops(flops) => Some(("GFLOP/s", flops / seconds / 1e9)),
    }
}

fn bench_wall(
    gpu: &Gpu,
    rows: &mut Vec<Row>,
    category: &'static str,
    name: &'static str,
    work: Option<Work>,
    samples: usize,
    warmup: usize,
    mut op: impl FnMut() -> Result<()>,
) -> Result<()> {
    for _ in 0..warmup {
        op()?;
    }
    gpu.synchronize()?;
    let mut wall = Vec::with_capacity(samples);
    let mut cpu = Vec::with_capacity(samples);
    for _ in 0..samples {
        gpu.synchronize()?;
        let start = Instant::now();
        op()?;
        let queued = start.elapsed();
        gpu.synchronize()?;
        let total = start.elapsed();
        cpu.push(queued);
        wall.push(total);
    }
    let p50 = percentile_us(&mut wall, 50);
    let p95 = percentile_us(&mut wall, 95);
    let cpu_p50 = percentile_us(&mut cpu, 50);
    rows.push(Row {
        category,
        name,
        wall_p50: p50,
        wall_p95: p95,
        cpu_p50,
        gpu_p50: None,
        throughput: through(work, p50 * 1e-6),
    });
    Ok(())
}

fn bench_expr(
    gpu: &Gpu,
    rows: &mut Vec<Row>,
    category: &'static str,
    name: &'static str,
    work: Option<Work>,
    samples: usize,
    warmup: usize,
    expr: &Expr,
) -> Result<()> {
    for _ in 0..warmup {
        let _ = gpu.eval_profiled(expr)?;
    }
    let mut wall = Vec::with_capacity(samples);
    let mut cpu = Vec::with_capacity(samples);
    let mut gpu_times = Vec::with_capacity(samples);
    for _ in 0..samples {
        let start = Instant::now();
        let (output, profile) = gpu.eval_profiled(expr)?;
        wall.push(start.elapsed());
        cpu.push(profile.cpu_submit);
        if let Some(passes) = &profile.gpu_passes {
            gpu_times.push(passes.iter().sum::<Duration>());
        }
        drop(output);
    }
    let p50 = percentile_us(&mut wall, 50);
    let p95 = percentile_us(&mut wall, 95);
    let cpu_p50 = percentile_us(&mut cpu, 50);
    let gpu_p50 = (!gpu_times.is_empty()).then(|| percentile_us(&mut gpu_times, 50));
    rows.push(Row {
        category,
        name,
        wall_p50: p50,
        wall_p95: p95,
        cpu_p50,
        gpu_p50,
        throughput: through(work, gpu_p50.unwrap_or(p50) * 1e-6),
    });
    Ok(())
}

fn tensor(buffer: &fluxcompute::Buffer<f32>, shape: Vec<usize>) -> Result<TensorDesc> {
    TensorDesc::with_format(
        StorageHandle::from_buffer(buffer)?,
        shape,
        DType::F32,
        MemoryFormat::Contiguous,
    )
}

fn main() -> BenchResult<()> {
    // Cargo invokes harness-free benchmarks through `test --all-targets`; skip debug builds.
    if cfg!(debug_assertions) {
        return Ok(());
    }
    let args: Vec<String> = std::env::args()
        .skip(1)
        .filter(|arg| arg != "--bench")
        .collect();
    let samples = args
        .first()
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(DEFAULT_SAMPLES);
    let warmup = args
        .get(1)
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(DEFAULT_WARMUP);
    if args.len() > 2 || samples == 0 || warmup == 0 {
        return Err("usage: cargo bench --bench operators -- [samples] [warmup]".into());
    }

    // Large buffers (10M f32 -> 64 MiB power-of-two pool blocks) exceed the default
    // 128 MiB pool budget once several case buffers are alive, which would make every
    // iteration fall back to vkAllocateMemory. A 1 GiB budget keeps steady-state reuse.
    let gpu = Gpu::new(GpuOptions {
        pool_budget: 1 << 30,
        ..GpuOptions::default()
    })?;
    let caps = gpu.capabilities();
    println!(
        "{} | {:?} | {} {} | samples={samples}, warmup={warmup}",
        caps.adapter.name, caps.adapter.backend, caps.adapter.driver, caps.adapter.driver_info
    );
    println!(
        "FP16={}, subgroups={}, timestamps={}, max_storage_bytes={}\n",
        caps.fp16,
        caps.subgroups,
        caps.timestamps,
        caps.limits.max_storage_buffer_binding_size
    );
    let n = 10_000_000usize;
    let element_bytes = |count: usize| (count * 4) as f64;

    let a = gpu.upload(&vec![0.75f32; n])?;
    let b = gpu.upload(&vec![1.25f32; n])?;
    let c = gpu.upload(&vec![0.5f32; n])?;
    let mut rows = Vec::new();

    // ---------------- Elementwise expressions (GPU timestamps available) ----------------
    bench_expr(
        &gpu,
        &mut rows,
        "elementwise",
        "add",
        Some(Work::Bytes(element_bytes(3 * n))),
        samples,
        warmup,
        &(&a + &b),
    )?;
    bench_expr(
        &gpu,
        &mut rows,
        "elementwise",
        "sub",
        Some(Work::Bytes(element_bytes(3 * n))),
        samples,
        warmup,
        &(&a - &b),
    )?;
    bench_expr(
        &gpu,
        &mut rows,
        "elementwise",
        "mul",
        Some(Work::Bytes(element_bytes(3 * n))),
        samples,
        warmup,
        &(&a * &b),
    )?;
    bench_expr(
        &gpu,
        &mut rows,
        "elementwise",
        "div",
        Some(Work::Bytes(element_bytes(3 * n))),
        samples,
        warmup,
        &(&a / &b),
    )?;
    bench_expr(
        &gpu,
        &mut rows,
        "elementwise",
        "min(expr)",
        Some(Work::Bytes(element_bytes(3 * n))),
        samples,
        warmup,
        &Expr::from(&a).min(&b),
    )?;
    bench_expr(
        &gpu,
        &mut rows,
        "elementwise",
        "max(expr)",
        Some(Work::Bytes(element_bytes(3 * n))),
        samples,
        warmup,
        &Expr::from(&a).max(&b),
    )?;
    let positive = gpu.upload(&vec![0.5f32; n])?;
    for (name, expr) in [
        ("unary: exp", Expr::from(&positive).exp()),
        ("unary: log", Expr::from(&positive).log()),
        ("unary: sqrt", Expr::from(&positive).sqrt()),
        ("unary: sin", Expr::from(&positive).sin()),
        ("unary: cos", Expr::from(&positive).cos()),
        ("unary: relu", Expr::from(&a).relu()),
        ("unary: sigmoid", Expr::from(&a).sigmoid()),
        ("unary: gelu", Expr::from(&a).gelu()),
    ] {
        bench_expr(
            &gpu,
            &mut rows,
            "elementwise",
            name,
            Some(Work::Bytes(element_bytes(2 * n))),
            samples,
            warmup,
            &expr,
        )?;
    }
    bench_expr(
        &gpu,
        &mut rows,
        "elementwise",
        "scalar broadcast: a * 2.0",
        Some(Work::Bytes(element_bytes(2 * n))),
        samples,
        warmup,
        &(Expr::from(&a) * 2.0f32),
    )?;
    bench_expr(
        &gpu,
        &mut rows,
        "elementwise",
        "fused: (a + b) * c -> relu",
        Some(Work::Bytes(element_bytes(4 * n))),
        samples,
        warmup,
        &((&a + &b) * &c).relu(),
    )?;
    let mapped = Expr::from(&a).map(kernel!(|x| x * x + 1.0));
    bench_expr(
        &gpu,
        &mut rows,
        "elementwise",
        "map kernel!(x*x+1)",
        Some(Work::Bytes(element_bytes(2 * n))),
        samples,
        warmup,
        &mapped,
    )?;

    // ---------------- Gpu buffer operators (wall time includes submission) ----------------
    for (name, op) in [
        ("gpu.add", 0u8),
        ("gpu.sub", 1),
        ("gpu.mul", 2),
        ("gpu.div", 3),
    ] {
        let work = Some(Work::Bytes(element_bytes(3 * n)));
        bench_wall(&gpu, &mut rows, "gpu-buffer", name, work, samples, warmup, || {
            let _ = match op {
                0 => gpu.add(&a, &b)?,
                1 => gpu.sub(&a, &b)?,
                2 => gpu.mul(&a, &b)?,
                _ => gpu.div(&a, &b)?,
            };
            Ok(())
        })?;
    }
    macro_rules! gpu_unary {
        ($($name:ident),+) => {$(
            bench_wall(
                &gpu, &mut rows, "gpu-buffer", concat!("gpu.", stringify!($name)),
                Some(Work::Bytes(element_bytes(2 * n))), samples, warmup,
                || { let _ = gpu.$name(&positive)?; Ok(()) },
            )?;
        )+};
    }
    // exp/log/sqrt/sin/cos are applied through Gpu methods on the positive buffer;
    // relu/sigmoid/gelu use the mixed-sign buffer below.
    gpu_unary!(exp, log, sqrt, sin, cos);
    bench_wall(
        &gpu, &mut rows, "gpu-buffer", "gpu.relu",
        Some(Work::Bytes(element_bytes(2 * n))), samples, warmup,
        || { let _ = gpu.relu(&a)?; Ok(()) },
    )?;
    bench_wall(
        &gpu, &mut rows, "gpu-buffer", "gpu.sigmoid",
        Some(Work::Bytes(element_bytes(2 * n))), samples, warmup,
        || { let _ = gpu.sigmoid(&a)?; Ok(()) },
    )?;
    bench_wall(
        &gpu, &mut rows, "gpu-buffer", "gpu.gelu",
        Some(Work::Bytes(element_bytes(2 * n))), samples, warmup,
        || { let _ = gpu.gelu(&a)?; Ok(()) },
    )?;
    bench_wall(
        &gpu, &mut rows, "reduction", "gpu.sum", Some(Work::Bytes(element_bytes(n))),
        samples, warmup, || { let _ = gpu.sum(&a)?; Ok(()) },
    )?;
    assert_eq!(gpu.sum(&a)?.to_vec()?, [7_500_000.0]);
    assert_eq!(gpu.mean(&a)?.to_vec()?, [0.75]);
    let mapped = &a * &a;
    let mean = mapped.clone().mean();
    assert_eq!(mean.eval()?.to_vec()?, [0.5625]);
    bench_wall(
        &gpu, &mut rows, "reduction", "square.mean lazy", Some(Work::Bytes(element_bytes(n))),
        samples, warmup, || { let _ = mean.eval()?; Ok(()) },
    )?;
    let lazy = mapped.clone().sum();
    assert_eq!(lazy.eval()?.to_vec()?, [5_625_000.0]);
    assert_eq!(gpu.sum(&mapped.eval()?)?.to_vec()?, [5_625_000.0]);
    bench_wall(
        &gpu, &mut rows, "reduction", "square.sum lazy", Some(Work::Bytes(element_bytes(n))),
        samples, warmup, || { let _ = lazy.eval()?; Ok(()) },
    )?;
    bench_wall(
        &gpu, &mut rows, "reduction", "square.sum materialized", Some(Work::Bytes(element_bytes(n))),
        samples, warmup, || { let _ = gpu.sum(&mapped.eval()?)?; Ok(()) },
    )?;
    bench_wall(
        &gpu, &mut rows, "reduction", "gpu.mean", Some(Work::Bytes(element_bytes(n))),
        samples, warmup, || { let _ = gpu.mean(&a)?; Ok(()) },
    )?;
    bench_wall(
        &gpu, &mut rows, "reduction", "gpu.max", Some(Work::Bytes(element_bytes(n))),
        samples, warmup, || { let _ = gpu.max(&a)?; Ok(()) },
    )?;
    bench_wall(
        &gpu, &mut rows, "reduction", "gpu.min", Some(Work::Bytes(element_bytes(n))),
        samples, warmup, || { let _ = gpu.min(&a)?; Ok(()) },
    )?;
    bench_wall(
        &gpu, &mut rows, "scan-sort-histogram", "gpu.prefix_sum",
        Some(Work::Bytes(element_bytes(n))), samples, warmup,
        || { let _ = gpu.prefix_sum(&a)?; Ok(()) },
    )?;
    let sort_len = 1usize << 20;
    let sort_input: fluxcompute::Buffer<u32> = gpu.upload(&(0..sort_len as u32).rev().collect::<Vec<_>>())?;
    bench_wall(
        &gpu, &mut rows, "scan-sort-histogram", "gpu.sort (u32, 1M)",
        Some(Work::Bytes(element_bytes(sort_len))), samples, warmup,
        || { let _ = gpu.sort(&sort_input)?; Ok(()) },
    )?;
    let hist_input = gpu.upload(&(0..n as u32).map(|i| i % 256).collect::<Vec<_>>())?;
    let hist_bins = 256usize;
    bench_wall(
        &gpu, &mut rows, "scan-sort-histogram", "gpu.histogram (u32, 256 bins)",
        Some(Work::Bytes(element_bytes(n) + hist_bins as f64 * 4.0)), samples, warmup,
        || { let _ = gpu.histogram(&hist_input, hist_bins)?; Ok(()) },
    )?;

    // ---------------- Matrix / image ----------------
    for size in [256usize, 1024, 2048] {
        let count = size * size;
        let left = gpu.upload(&vec![0.5f32; count])?;
        let right = gpu.upload(&vec![0.25f32; count])?;
        bench_wall(
            &gpu, &mut rows, "matrix", Box::leak(format!("gpu.matmul {size}x{size}").into_boxed_str()),
            Some(Work::Flops(2.0 * (size as f64).powi(3))), samples, warmup,
            || { let _ = gpu.matmul(&left, &right, size, size, size)?; Ok(()) },
        )?;
    }
    let side = 4096usize;
    let square = gpu.upload(&vec![1.0f32; side * side])?;
    bench_wall(
        &gpu, &mut rows, "matrix", "gpu.transpose 4096x4096",
        Some(Work::Bytes(element_bytes(2 * side * side))), samples, warmup,
        || { let _ = gpu.transpose(&square, side, side)?; Ok(()) },
    )?;
    let pixels = 1920usize * 1080;
    let rgba = gpu.upload(&vec![0.5f32; pixels * 4])?;
    bench_wall(
        &gpu, &mut rows, "image", "gpu.grayscale 1920x1080",
        Some(Work::Bytes(element_bytes(pixels * 5))), samples, warmup,
        || { let _ = gpu.grayscale(&rgba)?; Ok(()) },
    )?;
    let [iw, ih] = [512usize, 512];
    let image = gpu.upload(&vec![0.5f32; iw * ih])?;
    let filter3 = gpu.upload(&[0.1f32; 9])?;
    bench_wall(
        &gpu, &mut rows, "image", "gpu.convolve 512x512, 3x3",
        Some(Work::Bytes(element_bytes(2 * iw * ih))), samples, warmup,
        || { let _ = gpu.convolve(&image, [iw, ih], &filter3, [3, 3])?; Ok(()) },
    )?;
    bench_wall(
        &gpu, &mut rows, "image", "gpu.gaussian_blur 512x512, r=3",
        Some(Work::Bytes(element_bytes(2 * iw * ih))), samples, warmup,
        || { let _ = gpu.gaussian_blur(&image, [iw, ih], 3, 1.5)?; Ok(()) },
    )?;

    // ---------------- TensorDesc operators ----------------
    let ta = tensor(&a, vec![n])?;
    bench_wall(
        &gpu, &mut rows, "tensor", "tensor.binary_scalar_f32 (add)",
        Some(Work::Bytes(element_bytes(2 * n))), samples, warmup,
        || { let _ = ta.binary_scalar_f32(1.0, BinaryOp::Add)?; Ok(()) },
    )?;
    let left_t = tensor(&a, vec![2_000, 5_000])?;
    let right_t = tensor(&b, vec![2_000, 5_000])?;
    bench_wall(
        &gpu, &mut rows, "tensor", "tensor.binary_f32 (mul, 10M)",
        Some(Work::Bytes(element_bytes(3 * n))), samples, warmup,
        || { let _ = left_t.binary_f32(&right_t, BinaryOp::Mul, 1.0)?; Ok(()) },
    )?;
    let broadcast_rows = gpu.upload(&vec![0.5f32; 2048 * 2048])?;
    let broadcast_row = gpu.upload(&vec![0.25f32; 2048])?;
    let broadcast_left = tensor(&broadcast_rows, vec![2048, 2048])?;
    let broadcast_right = tensor(&broadcast_row, vec![2048])?;
    bench_wall(
        &gpu, &mut rows, "tensor", "tensor.binary_f32 broadcast [2048,2048]+[2048]",
        Some(Work::Bytes(element_bytes(2048 * 2048 + 2048 + 2048 * 2048))), samples, warmup,
        || { let _ = broadcast_left.binary_f32(&broadcast_right, BinaryOp::Add, 1.0)?; Ok(()) },
    )?;
    bench_wall(
        &gpu, &mut rows, "tensor", "tensor.unary_f32 (sigmoid, 10M)",
        Some(Work::Bytes(element_bytes(2 * n))), samples, warmup,
        || { let _ = left_t.unary_f32(UnaryOp::Sigmoid)?; Ok(()) },
    )?;
    bench_wall(
        &gpu, &mut rows, "tensor", "tensor.sum_f32 (10M)",
        Some(Work::Bytes(element_bytes(n))), samples, warmup,
        || { let _ = left_t.sum_f32()?; Ok(()) },
    )?;
    bench_wall(
        &gpu, &mut rows, "tensor", "tensor.mean_f32 (10M)",
        Some(Work::Bytes(element_bytes(n))), samples, warmup,
        || { let _ = left_t.mean_f32()?; Ok(()) },
    )?;
    let gelu_input_len = 4_000_000usize;
    let gelu_buffer = gpu.upload(&vec![0.5f32; gelu_input_len])?;
    let gelu_tensor = tensor(&gelu_buffer, vec![gelu_input_len])?;
    bench_wall(
        &gpu, &mut rows, "tensor", "tensor.gelu_f32 (erf)",
        Some(Work::Bytes(element_bytes(2 * gelu_input_len))), samples, warmup,
        || { let _ = gelu_tensor.gelu_f32(false)?; Ok(()) },
    )?;
    bench_wall(
        &gpu, &mut rows, "tensor", "tensor.gelu_f32 (tanh)",
        Some(Work::Bytes(element_bytes(2 * gelu_input_len))), samples, warmup,
        || { let _ = gelu_tensor.gelu_f32(true)?; Ok(()) },
    )?;
    let softmax_shape = vec![4096usize, 1024];
    let softmax_buffer = gpu.upload(&vec![0.5f32; 4096 * 1024])?;
    let softmax_tensor = tensor(&softmax_buffer, softmax_shape)?;
    bench_wall(
        &gpu, &mut rows, "tensor", "tensor.softmax_f32 [4096,1024]",
        Some(Work::Bytes(element_bytes(4096 * 1024 * 2))), samples, warmup,
        || { let _ = softmax_tensor.softmax_f32(-1)?; Ok(()) },
    )?;
    for size in [1024usize, 2048] {
        let count = size * size;
        let left_buf = gpu.upload(&vec![0.5f32; count])?;
        let right_buf = gpu.upload(&vec![0.25f32; count])?;
        let bias_buf = gpu.upload(&vec![0.125f32; size])?;
        let left = tensor(&left_buf, vec![size, size])?;
        let right = tensor(&right_buf, vec![size, size])?;
        let bias = tensor(&bias_buf, vec![size])?;
        bench_wall(
            &gpu, &mut rows, "tensor", Box::leak(format!("tensor.mm_f32 {size}x{size}").into_boxed_str()),
            Some(Work::Flops(2.0 * (size as f64).powi(3))), samples, warmup,
            || { let _ = left.mm_f32(&right)?; Ok(()) },
        )?;
        bench_wall(
            &gpu, &mut rows, "tensor", Box::leak(format!("tensor.addmm_f32 {size}x{size}").into_boxed_str()),
            Some(Work::Flops(2.0 * (size as f64).powi(3))), samples, warmup,
            || { let _ = bias.addmm_f32(&left, &right, 1.0, 1.0)?; Ok(()) },
        )?;
    }
    let fill_buffer = gpu.upload(&vec![0.0f32; n])?;
    let fill_tensor = tensor(&fill_buffer, vec![n])?;
    bench_wall(
        &gpu, &mut rows, "tensor", "tensor.fill_f32 (10M)",
        Some(Work::Bytes(element_bytes(n))), samples, warmup,
        || { fill_tensor.fill_f32(3.0)?; Ok(()) },
    )?;

    // ---------------- Stream operators ----------------
    let mut stream_add_wall = Vec::with_capacity(samples);
    let mut stream_add_cpu = Vec::with_capacity(samples);
    {
        let mut stream = gpu.stream_with_capacity(16)?;
        let sa = stream.import(&a)?;
        let sb = stream.import(&b)?;
        for i in 0..warmup + samples {
            stream.synchronize()?;
            let start = Instant::now();
            let out = stream.add(&sa, &sb)?;
            stream.flush()?;
            let queued = start.elapsed();
            stream.synchronize()?;
            let total = start.elapsed();
            if i == 0 {
                let _ = stream.read(&out)?;
            }
            if i >= warmup {
                stream_add_cpu.push(queued);
                stream_add_wall.push(total);
            }
        }
    }
    {
        let p50 = percentile_us(&mut stream_add_wall, 50);
        rows.push(Row {
            category: "stream",
            name: "stream.add (10M)",
            wall_p50: p50,
            wall_p95: percentile_us(&mut stream_add_wall, 95),
            cpu_p50: percentile_us(&mut stream_add_cpu, 50),
            gpu_p50: None,
            throughput: through(Some(Work::Bytes(element_bytes(3 * n))), p50 * 1e-6),
        });
    }
    let mut stream_relu_wall = Vec::with_capacity(samples);
    let mut stream_relu_cpu = Vec::with_capacity(samples);
    {
        let mut stream = gpu.stream_with_capacity(16)?;
        let sa = stream.import(&a)?;
        for i in 0..warmup + samples {
            stream.synchronize()?;
            let start = Instant::now();
            let _ = stream.relu(&sa)?;
            stream.flush()?;
            let queued = start.elapsed();
            stream.synchronize()?;
            let total = start.elapsed();
            if i >= warmup {
                stream_relu_cpu.push(queued);
                stream_relu_wall.push(total);
            }
        }
    }
    {
        let p50 = percentile_us(&mut stream_relu_wall, 50);
        rows.push(Row {
            category: "stream",
            name: "stream.relu (10M)",
            wall_p50: p50,
            wall_p95: percentile_us(&mut stream_relu_wall, 95),
            cpu_p50: percentile_us(&mut stream_relu_cpu, 50),
            gpu_p50: None,
            throughput: through(Some(Work::Bytes(element_bytes(2 * n))), p50 * 1e-6),
        });
    }
    let stream_softmax_len = 65536usize;
    let stream_softmax_buffer = gpu.upload(&vec![0.5f32; stream_softmax_len])?;
    let mut stream_softmax_wall = Vec::with_capacity(samples);
    let mut stream_softmax_cpu = Vec::with_capacity(samples);
    {
        let mut stream = gpu.stream_with_capacity(16)?;
        let input = stream.import(&stream_softmax_buffer)?;
        for i in 0..warmup + samples {
            stream.synchronize()?;
            let start = Instant::now();
            let _ = stream.softmax(&input)?;
            stream.flush()?;
            let queued = start.elapsed();
            stream.synchronize()?;
            let total = start.elapsed();
            if i >= warmup {
                stream_softmax_cpu.push(queued);
                stream_softmax_wall.push(total);
            }
        }
    }
    {
        let p50 = percentile_us(&mut stream_softmax_wall, 50);
        rows.push(Row {
            category: "stream",
            name: "stream.softmax (65536)",
            wall_p50: p50,
            wall_p95: percentile_us(&mut stream_softmax_wall, 95),
            cpu_p50: percentile_us(&mut stream_softmax_cpu, 50),
            gpu_p50: None,
            throughput: through(Some(Work::Bytes(element_bytes(stream_softmax_len * 2))), p50 * 1e-6),
        });
    }
    let stream_mm_size = 1024usize;
    let stream_mm_count = stream_mm_size * stream_mm_size;
    let stream_mm_a = gpu.upload(&vec![0.5f32; stream_mm_count])?;
    let stream_mm_b = gpu.upload(&vec![0.25f32; stream_mm_count])?;
    let mut stream_mm_wall = Vec::with_capacity(samples);
    let mut stream_mm_cpu = Vec::with_capacity(samples);
    {
        let mut stream = gpu.stream_with_capacity(16)?;
        let sa = stream.import(&stream_mm_a)?;
        let sb = stream.import(&stream_mm_b)?;
        for i in 0..warmup + samples {
            stream.synchronize()?;
            let start = Instant::now();
            let _ = stream.matmul(&sa, &sb, stream_mm_size, stream_mm_size, stream_mm_size)?;
            stream.flush()?;
            let queued = start.elapsed();
            stream.synchronize()?;
            let total = start.elapsed();
            if i >= warmup {
                stream_mm_cpu.push(queued);
                stream_mm_wall.push(total);
            }
        }
    }
    {
        let p50 = percentile_us(&mut stream_mm_wall, 50);
        rows.push(Row {
            category: "stream",
            name: "stream.matmul 1024x1024",
            wall_p50: p50,
            wall_p95: percentile_us(&mut stream_mm_wall, 95),
            cpu_p50: percentile_us(&mut stream_mm_cpu, 50),
            gpu_p50: None,
            throughput: through(Some(Work::Flops(2.0 * (stream_mm_size as f64).powi(3))), p50 * 1e-6),
        });
    }

    // ---------------- Creation / transfer ----------------
    bench_wall(
        &gpu, &mut rows, "creation-transfer", "zeros::<f32> (10M)",
        Some(Work::Bytes(element_bytes(n))), samples, warmup,
        || { let _ = gpu.zeros::<f32>(n)?; Ok(()) },
    )?;
    bench_wall(
        &gpu, &mut rows, "creation-transfer", "ones::<f32> (10M)",
        Some(Work::Bytes(element_bytes(n))), samples, warmup,
        || { let _ = gpu.ones::<f32>(n)?; Ok(()) },
    )?;
    bench_wall(
        &gpu, &mut rows, "creation-transfer", "arange (10M)",
        Some(Work::Bytes(element_bytes(n))), samples, warmup,
        || { let _ = gpu.arange(0..n as i32)?; Ok(()) },
    )?;
    bench_wall(
        &gpu, &mut rows, "creation-transfer", "linspace (10M)",
        Some(Work::Bytes(element_bytes(n))), samples, warmup,
        || { let _ = gpu.linspace(0.0, 1.0, n)?; Ok(()) },
    )?;
    bench_wall(
        &gpu, &mut rows, "creation-transfer", "random::<f32> (10M)",
        Some(Work::Bytes(element_bytes(n))), samples, warmup,
        || { let _ = gpu.random::<f32>(n)?; Ok(()) },
    )?;
    let host_data = vec![1.0f32; n];
    bench_wall(
        &gpu, &mut rows, "creation-transfer", "upload (10M)",
        Some(Work::Bytes(element_bytes(n))), samples, warmup,
        || { let _ = gpu.upload(&host_data)?; Ok(()) },
    )?;
    let read_buffer = gpu.upload(&vec![1.0f32; n])?;
    bench_wall(
        &gpu, &mut rows, "creation-transfer", "readback (10M)",
        Some(Work::Bytes(element_bytes(n))), samples, warmup,
        || { let _ = read_buffer.read()?; Ok(()) },
    )?;

    // ---------------- Print + JSON ----------------
    println!(
        "{:<18} {:<46} {:>10} {:>10} {:>10} {:>18}",
        "category", "operator", "wall_p50", "wall_p95", "cpu_p50", "gpu_p50 / metric"
    );
    println!("{}", "-".repeat(118));
    for row in &rows {
        let gpu = match row.gpu_p50 {
            Some(value) => format!("{value:8.2} us"),
            None => "       n/a".to_string(),
        };
        let metric = match row.throughput {
            Some((unit, value)) => format!("{value:8.2} {unit}"),
            None => String::new(),
        };
        println!(
            "{:<18} {:<46} {:>8.2}us {:>8.2}us {:>8.2}us {:>18} {metric}",
            row.category, row.name, row.wall_p50, row.wall_p95, row.cpu_p50, gpu
        );
    }

    if let Ok(path) = std::env::var("FLUXCOMPUTE_BENCH_JSON") {
        let mut json = String::new();
        json.push_str("{\n  \"adapter\": \"");
        json.push_str(&caps.adapter.name.replace('\\', "\\\\").replace('"', "\\\""));
        let _ = writeln!(
            json,
            "\",\n  \"samples\": {samples},\n  \"warmup\": {warmup},\n  \"results\": ["
        );
        for (index, row) in rows.iter().enumerate() {
            let gpu = match row.gpu_p50 {
                Some(value) => format!("{value:.3}"),
                None => "null".to_string(),
            };
            let throughput = match row.throughput {
                Some((unit, value)) => format!("{{\"unit\":\"{unit}\",\"value\":{value:.3}}}"),
                None => "null".to_string(),
            };
            let _ = write!(
                json,
                "\n    {{\"category\":\"{}\",\"operator\":\"{}\",\"wall_p50_us\":{:.3},\"wall_p95_us\":{:.3},\"cpu_p50_us\":{:.3},\"gpu_p50_us\":{},\"throughput\":{}}}{}",
                row.category,
                row.name.replace('\\', "\\\\").replace('"', "\\\""),
                row.wall_p50,
                row.wall_p95,
                row.cpu_p50,
                gpu,
                throughput,
                if index + 1 == rows.len() { "" } else { "," }
            );
        }
        json.push_str("\n  ]\n}\n");
        std::fs::write(&path, json)?;
        println!("\nJSON written to {path}");
    }
    Ok(())
}
