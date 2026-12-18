use std::time::{Duration, Instant};

use fluxcompute::{Gpu, Result};

#[path = "support/report.rs"]
mod report;

const COMMANDS: usize = 128;
const ELEMENTS: usize = 1024;
const SAMPLES: usize = 31;
const WARMUP: usize = 5;

fn main() -> Result<()> {
    if cfg!(debug_assertions) {
        return Ok(());
    }
    let gpu = Gpu::auto()?;
    let a = gpu.ones::<f32>(ELEMENTS)?;
    let b = gpu.ones::<f32>(ELEMENTS)?;
    let c = gpu.zeros::<f32>(ELEMENTS)?;
    let kernel = gpu.kernel(include_str!("support/vector_add.wgsl"))?;
    let dispatch = || {
        gpu.dispatch(&kernel)
            .bind(0, &a)
            .bind(1, &b)
            .bind(2, &c)
            .workgroups([(ELEMENTS as u32).div_ceil(256), 1, 1])
    };
    let batch = || (0..COMMANDS).fold(gpu.batch(), |batch, _| batch.push(dispatch()));
    let executable = batch().compile()?;
    report::counter("Submission modes", "commands", COMMANDS as f64);
    report::counter("Submission modes", "elements", ELEMENTS as f64);
    report::counter("Submission modes", "warmup_samples", WARMUP as f64);
    gpu.batch().submit()?.wait()?;
    println!(
        "{} | {COMMANDS} dispatches × {ELEMENTS} FP32 elements | {SAMPLES} samples",
        gpu.capabilities().adapter.name
    );
    println!(
        "{:25} {:>14} {:>14} {:>12}",
        "Mode", "CPU us/kernel", "Wall us/kernel", "Submits"
    );

    measure(&gpu, "Wait after each", || {
        let mut cpu = Duration::ZERO;
        for _ in 0..COMMANDS {
            let start = Instant::now();
            let submission = dispatch().submit()?;
            cpu += start.elapsed();
            submission.wait()?;
        }
        Ok(cpu)
    })?;
    measure(&gpu, "Async individual", || {
        let start = Instant::now();
        let mut last = dispatch().submit()?;
        for _ in 1..COMMANDS {
            last = dispatch().submit()?;
        }
        let cpu = start.elapsed();
        last.wait()?;
        Ok(cpu)
    })?;
    measure(&gpu, "Batch", || {
        let start = Instant::now();
        let submission = batch().submit()?;
        let cpu = start.elapsed();
        submission.wait()?;
        Ok(cpu)
    })?;
    let mut stream = gpu.stream_with_capacity(COMMANDS)?;
    measure(&gpu, "Stream", || {
        let start = Instant::now();
        for _ in 0..COMMANDS {
            stream.enqueue(dispatch())?;
        }
        let cpu = start.elapsed();
        stream.synchronize()?;
        Ok(cpu)
    })?;
    measure(&gpu, "Pre-recorded replay", || {
        let start = Instant::now();
        let submission = executable.launch()?;
        let cpu = start.elapsed();
        submission.wait()?;
        Ok(cpu)
    })?;
    assert!(c.to_vec()?.iter().all(|&value| value == 2.0));
    Ok(())
}

fn measure(gpu: &Gpu, name: &str, mut run: impl FnMut() -> Result<Duration>) -> Result<()> {
    let mut cpu = Vec::new();
    let mut wall = Vec::new();
    let mut submissions = 0;
    for sample in 0..WARMUP + SAMPLES {
        let before = gpu.stats().submissions;
        let start = Instant::now();
        let duration = run()?;
        let elapsed = start.elapsed();
        let submitted = gpu.stats().submissions - before;
        if sample >= WARMUP {
            cpu.push(duration / COMMANDS as u32);
            wall.push(elapsed / COMMANDS as u32);
            submissions += submitted;
        }
    }
    let cpu = report::samples(name, "cpu_us_per_kernel", &mut cpu).unwrap();
    let wall = report::samples(name, "wall_us_per_kernel", &mut wall).unwrap();
    let submits = submissions as f64 / SAMPLES as f64;
    report::counter(name, "submits_per_sample", submits);
    println!("{name:25} {cpu:14.3} {wall:14.3} {submits:12.1}");
    Ok(())
}
