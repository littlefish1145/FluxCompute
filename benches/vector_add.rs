#[path = "support/cuda.rs"]
mod cuda;
#[path = "support/native.rs"]
mod native;
#[path = "support/report.rs"]
mod report;

use std::{
    error::Error,
    time::{Duration, Instant},
};

use fluxcompute::{Expr, Gpu};

type BenchResult<T> = Result<T, Box<dyn Error>>;
const WGSL: &str = include_str!("support/vector_add.wgsl");
const WIDTH: u32 = 256;
const WARMUP: usize = 5;
/// Dispatches recorded into a single submission for the amortized comparison.
const BURST: u32 = 128;

#[derive(Default)]
struct Measurements {
    gpu: Vec<Duration>,
    cpu: Vec<Duration>,
    wall: Vec<Duration>,
}

impl Measurements {
    fn push(&mut self, gpu: Option<Duration>, cpu: Duration, wall: Duration) {
        self.gpu.extend(gpu);
        self.cpu.push(cpu);
        self.wall.push(wall);
    }

    fn print(mut self, name: &str, bytes: usize) {
        let cpu = report::samples(name, "cpu_us", &mut self.cpu).unwrap();
        report::samples(name, "wall_us", &mut self.wall);
        if let Some(gpu) = report::samples(name, "gpu_us", &mut self.gpu) {
            let seconds = gpu * 1e-6;
            report::counter(name, "effective_gb_s", bytes as f64 / seconds / 1e9);
            println!(
                "{name:22} GPU {:8.2} us, CPU {cpu:8.2} us, {:7.2} GB/s",
                seconds * 1e6,
                bytes as f64 / seconds / 1e9
            );
        } else {
            println!("{name:22} GPU timestamps unavailable, CPU {cpu:8.2} us");
        }
    }
}

fn main() -> BenchResult<()> {
    // Cargo also invokes harness-free benchmarks through `test --all-targets`.
    if cfg!(debug_assertions) {
        return Ok(());
    }
    let args: Vec<_> = std::env::args()
        .skip(1)
        .filter(|arg| arg != "--bench")
        .collect();
    let mut positional = args.iter().filter(|arg| arg.as_str() != "--cuda");
    let len = positional
        .next()
        .map(|arg| arg.parse())
        .transpose()?
        .unwrap_or(10_000_000);
    let runs = positional
        .next()
        .map(|arg| arg.parse())
        .transpose()?
        .unwrap_or(21);
    if len == 0 || runs == 0 || positional.next().is_some() {
        return Err(
            "usage: cargo bench --bench vector_add -- [elements] [samples] [--cuda]".into(),
        );
    }
    let start = Instant::now();
    let gpu = Gpu::auto()?;
    report::samples("FluxCompute", "device_startup_us", &mut [start.elapsed()]);
    let caps = gpu.capabilities();
    let max = (caps
        .limits
        .max_buffer_size
        .min(caps.limits.max_storage_buffer_binding_size.into())
        / 4) as usize;
    if len > max {
        return Err(format!("maximum {max} elements for one binding on this device").into());
    }
    let groups = (len as u32).div_ceil(WIDTH);
    let max_groups = caps.limits.max_compute_workgroups_per_dimension;
    let x = groups.min(max_groups);
    let grid = [x, groups.div_ceil(x), 1];
    println!(
        "{} | {:?} | {} {} | n={len}, samples={runs}, warmup={WARMUP}",
        caps.adapter.name, caps.adapter.backend, caps.adapter.driver, caps.adapter.driver_info
    );
    println!(
        "FP16={}, subgroups={}, timestamps={}, max_storage_bytes={}",
        caps.fp16, caps.subgroups, caps.timestamps, caps.limits.max_storage_buffer_binding_size
    );

    let a_data = vec![1.25; len];
    let b_data = vec![2.5; len];
    let upload = Instant::now();
    let a = gpu.upload(&a_data)?;
    let b = gpu.upload(&b_data)?;
    gpu.batch().submit()?.wait()?;
    transfer("Host upload (2×)", len * 8, upload.elapsed());

    let output = gpu.alloc::<f32>(len)?;
    let mut measured = Measurements::default();
    let mut queue_times = Vec::new();
    let mut recording_times = Vec::new();
    for i in 0..WARMUP + runs {
        let start = Instant::now();
        let kernel = gpu.kernel(WGSL)?;
        if i == 0 {
            report::samples(
                "FluxCompute scalar",
                "first_kernel_us",
                &mut [start.elapsed()],
            );
        }
        let profile = gpu
            .dispatch(&kernel)
            .bind(0, &a)
            .bind(1, &b)
            .bind(2, &output)
            .workgroups(grid)
            .profile()?;
        if i >= WARMUP {
            measured.push(pass_sum(&profile), profile.cpu_submit, start.elapsed());
            queue_times.push(profile.queue_submit);
            recording_times.push(profile.cpu_submit.saturating_sub(profile.queue_submit));
        }
    }
    let read = Instant::now();
    let result = output.read()?;
    transfer("Host readback", len * 4, read.elapsed());
    assert!(result.iter().all(|&value| value == 3.75));
    drop(result);
    drop(output);
    measured.print("FluxCompute scalar", len * 12);
    let queue = report::samples("FluxCompute scalar", "queue_submit_us", &mut queue_times).unwrap();
    let prepare = report::samples(
        "FluxCompute scalar",
        "prepare_record_us",
        &mut recording_times,
    )
    .unwrap();
    println!(
        "Vulkan CPU breakdown    Prepare/record {:8.2} us, vkQueueSubmit {:8.2} us",
        prepare, queue,
    );

    // Same shape as the CUDA burst: one submit for BURST dispatches, one wait.
    let kernel = gpu.kernel(WGSL)?;
    let burst_out = gpu.alloc::<f32>(len)?;
    let mut batch = gpu.batch();
    for _ in 0..BURST {
        batch = batch.push(
            gpu.dispatch(&kernel)
                .bind(0, &a)
                .bind(1, &b)
                .bind(2, &burst_out)
                .workgroups(grid),
        );
    }
    let start = Instant::now();
    let executable = batch.compile()?;
    report::samples(
        "FluxCompute burst(128)",
        "batch_compile_us",
        &mut [start.elapsed()],
    );
    executable.launch()?.wait()?;
    assert!(burst_out.read()?.iter().all(|&value| value == 3.75));
    let mut walls = Vec::new();
    for i in 0..WARMUP + runs {
        let start = Instant::now();
        executable.launch()?.wait()?;
        if i >= WARMUP {
            walls.push(start.elapsed() / BURST);
        }
    }
    let per = report::samples("FluxCompute burst(128)", "wall_us", &mut walls).unwrap() * 1e-6;
    report::counter(
        "FluxCompute burst(128)",
        "wall_effective_gb_s",
        (len * 12) as f64 / per / 1e9,
    );
    println!(
        "{:22} {:8.2} us wall, {:7.2} GB/s",
        "FluxCompute burst(128)",
        per * 1e6,
        (len * 12) as f64 / per / 1e9
    );

    let add = &a + &b;
    let mut measured = Measurements::default();
    for i in 0..WARMUP + runs {
        let start = Instant::now();
        let (output, profile) = gpu.eval_profiled(&add)?;
        if i == 0 {
            assert!(output.read()?.iter().all(|&value| value == 3.75));
        }
        if i >= WARMUP {
            measured.push(pass_sum(&profile), profile.cpu_submit, start.elapsed());
        }
    }
    measured.print("FluxCompute Array add", len * 12);

    native::measure(&caps.adapter, grid, &a_data, &b_data, runs, 1, false)?
        .print("Native wgpu VectorAdd", len * 12);
    native::measure(&caps.adapter, grid, &a_data, &b_data, runs, BURST, false)?
        .print("Native wgpu burst(128)", len * 12);
    native::measure(&caps.adapter, grid, &a_data, &b_data, runs, BURST, true)?
        .print("Native wgpu inline(128)", len * 12);
    if args.iter().any(|arg| arg == "--cuda") {
        cuda::measure(&caps.adapter.name, grid, &a_data, &b_data, runs, 1)?
            .print("CUDA VectorAdd", len * 12);
        cuda::measure(&caps.adapter.name, grid, &a_data, &b_data, runs, 128)?
            .print("CUDA burst (128)", len * 12);
    }

    let c = gpu.upload(&vec![0.5; len])?;
    let expr = ((&a + &b) * &c).relu();
    let mut fused = Measurements::default();
    let mut eager = Measurements::default();
    for i in 0..WARMUP + runs {
        let start = Instant::now();
        let (one, profile) = gpu.eval_profiled(&expr)?;
        let fused_wall = start.elapsed();
        let start = Instant::now();
        let (sum, p1) = gpu.eval_profiled(&(&a + &b))?;
        let (prod, p2) = gpu.eval_profiled(&(&sum * &c))?;
        let (many, p3) = gpu.eval_profiled(&Expr::from(&prod).relu())?;
        let eager_wall = start.elapsed();
        if i == 0 {
            let values = one.read()?;
            assert!(values.iter().all(|&value| value == 1.875));
            assert_eq!(values, many.read()?);
        }
        if i >= WARMUP {
            fused.push(pass_sum(&profile), profile.cpu_submit, fused_wall);
            eager.push(
                pass_sum(&p1)
                    .zip(pass_sum(&p2))
                    .zip(pass_sum(&p3))
                    .map(|((a, b), c)| a + b + c),
                p1.cpu_submit + p2.cpu_submit + p3.cpu_submit,
                eager_wall,
            );
        }
    }
    fused.print("Fused (1 dispatch)", len * 16);
    eager.print("Eager (3 dispatches)", len * 32);
    let tuning = gpu.autotune(&(&a + &b))?;
    for sample in &tuning.samples {
        println!(
            "Tune width {:3}: {:8.2} us ({})",
            sample.workgroup,
            sample.elapsed.as_secs_f64() * 1e6,
            if sample.gpu_timestamp { "GPU" } else { "wall" }
        );
    }
    println!("Tuned width: {}", tuning.workgroup);
    report::counter("Autotune", "selected_width", tuning.workgroup.into());
    let stats = gpu.stats();
    hit_rate("Pool", stats.pool_hits, stats.pool_misses);
    hit_rate("Pipeline", stats.pipeline_hits, stats.pipeline_misses);
    Ok(())
}

fn pass_sum(profile: &fluxcompute::Profile) -> Option<Duration> {
    profile
        .gpu_passes
        .as_ref()
        .map(|passes| passes.iter().sum())
}

fn transfer(label: &str, bytes: usize, duration: Duration) {
    let secs = duration.as_secs_f64();
    report::samples(label, "wall_us", &mut [duration]);
    report::counter(label, "bytes", bytes as f64);
    report::counter(label, "effective_gb_s", bytes as f64 / secs / 1e9);
    println!(
        "{label:22} {:8.2} ms, {:7.2} GB/s",
        secs * 1e3,
        bytes as f64 / secs / 1e9
    );
}

fn hit_rate(label: &str, hits: u64, misses: u64) {
    report::counter(label, "hits", hits as f64);
    report::counter(label, "misses", misses as f64);
    let percentage = 100.0 * hits as f64 / (hits + misses) as f64;
    println!("{label} hit rate: {percentage:.1}% ({hits} hits, {misses} misses)");
}
