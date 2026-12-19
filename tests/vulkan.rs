use std::sync::OnceLock;

use fluxcompute::prelude::*;

fn gpu() -> Option<&'static Gpu> {
    static GPU: OnceLock<Option<Gpu>> = OnceLock::new();
    GPU.get_or_init(|| match Gpu::auto() {
        Ok(gpu) => Some(gpu),
        Err(Error::Adapter(error)) if std::env::var_os("FLUXCOMPUTE_REQUIRE_VULKAN").is_none() => {
            eprintln!("Skipping GPU test: {error}");
            None
        }
        Err(error) => panic!("{error}"),
    })
    .as_ref()
}

fn near(got: &[f32], expected: &[f32]) {
    assert_eq!(got.len(), expected.len());
    for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= 1e-5 * b.abs().max(1.0),
            "element {i}: {a} versus {b}"
        );
    }
}

#[test]
fn stream_batches_dependencies_and_replays_fixed_bindings() -> Result<()> {
    let Some(_) = gpu() else { return Ok(()) };
    let gpu = Gpu::auto()?;
    let x = gpu.array([1.0f32, -2.0])?;
    let y = gpu.array([2.0f32, 4.0])?;
    let w = gpu.array([1.0f32, 0.0, 0.0, -1.0])?;
    let mut stream = gpu.stream_with_capacity(3)?;
    let x = stream.import(&x)?;
    let y = stream.import(&y)?;
    let w = stream.import(&w)?;
    let before = gpu.stats().submissions;
    let sum = stream.add(&x, &y)?;
    let matrix = stream.matmul(&sum, &w, 1, 2, 2)?;
    assert_eq!(gpu.stats().submissions, before);
    let relu = stream.relu(&matrix)?;
    assert_eq!(gpu.stats().submissions, before + 1);
    let probabilities = stream.softmax(&relu)?;
    assert!(gpu.stream()?.read(&probabilities).is_err());
    stream.synchronize()?;
    assert_eq!(gpu.stats().submissions, before + 2);
    near(&stream.read(&probabilities)?, &[0.9525741, 0.047425874]);

    let buffer = gpu.zeros::<u32>(1)?;
    let kernel = gpu.kernel(
        "@group(0) @binding(0) var<storage, read_write> out: array<u32>;
         @compute @workgroup_size(1) fn main() { out[0] += 1u; }",
    )?;
    let executable = gpu
        .batch()
        .push(gpu.dispatch(&kernel).bind(0, &buffer))
        .compile()?;
    let first = executable.launch()?;
    let second = executable.launch()?;
    drop(executable);
    second.wait()?;
    assert!(first.is_complete());
    assert_eq!(buffer.to_vec()?, [2]);
    Ok(())
}

#[test]
fn async_batch_and_recovery() -> Result<()> {
    let Some(gpu) = gpu() else { return Ok(()) };
    assert_eq!(
        gpu.capabilities().adapter.backend,
        fluxcompute::Backend::Vulkan
    );
    let input = gpu.upload(&[2.0f32, 3.0, 4.0])?;
    let scratch = gpu.alloc::<f32>(3)?;
    let output = gpu.alloc::<f32>(3)?;
    let source = include_str!("../shaders/square.wgsl");
    let kernel = gpu.kernel(source)?;
    assert!(matches!(
        gpu.kernel("this is not WGSL"),
        Err(Error::Validation(_))
    ));
    assert!(gpu.dispatch(&kernel).bind(0, &input).submit().is_err());
    assert!(gpu.dispatch(&kernel).submit().is_err());
    assert!(
        gpu.dispatch(&kernel)
            .bind(0, &input)
            .bind(0, &scratch)
            .submit()
            .is_err()
    );
    assert!(
        gpu.dispatch(&kernel)
            .bind(0, &input)
            .bind(1, &output)
            .workgroups([u32::MAX, 1, 1])
            .submit()
            .is_err()
    );
    let batch = gpu
        .batch()
        .push(gpu.dispatch(&kernel).bind(0, &input).bind(1, &scratch))
        .push(
            gpu.dispatch(&gpu.kernel(source)?)
                .bind(0, &scratch)
                .bind(1, &output),
        );
    let submit = batch.submit()?;
    drop(input);
    drop(scratch);
    let read = output.read_async()?;
    drop(output);
    pollster::block_on(submit)?;
    assert_eq!(pollster::block_on(read)?, [16.0, 81.0, 256.0]);
    let bytes = gpu.upload(&[1u8, 2, 3, 4, 5])?;
    assert_eq!(bytes.read()?, [1, 2, 3, 4, 5]);
    Ok(())
}

#[test]
fn pooling_specialization_and_profile() -> Result<()> {
    let Some(_) = gpu() else { return Ok(()) };
    let gpu = Gpu::auto()?;
    let source = "@group(0) @binding(0) var<storage, read_write> dst: array<u32>;
override n: u32;
@compute @workgroup_size(1) fn main() { dst[0] = n; dst[1] = arrayLength(&dst); }";
    let a = gpu.kernel_with(source, "main", &[("n", 13.0)])?;
    let b = gpu.kernel_with(source, "main", &[("n", 42.0)])?;
    gpu.kernel_with(source, "main", &[("n", 42.0)])?;
    let output = gpu.alloc::<u32>(31)?;
    let profile = gpu
        .batch()
        .push(gpu.dispatch(&a).bind(0, &output))
        .push(gpu.dispatch(&b).bind(0, &output))
        .profile()?;
    if gpu.capabilities().timestamps {
        assert_eq!(profile.gpu_passes.unwrap().len(), 2);
    }
    let values = output.read()?;
    assert_eq!(values[0], 42);
    assert_eq!(values[1], 31);
    assert!(values[2..].iter().all(|&v| v == 0));
    drop(output);
    let before = gpu.stats();
    assert_eq!(before.pipeline_hits, 1);
    assert_eq!(before.pipeline_misses, 2);
    let reused = gpu.alloc::<u32>(29)?;
    assert_eq!(gpu.stats().pool_hits, before.pool_hits + 1);
    assert_eq!(reused.read()?, vec![0; 29]);
    Ok(())
}

#[test]
fn foreign_device_and_empty() -> Result<()> {
    let Some(gpu) = gpu() else { return Ok(()) };
    let other = Gpu::auto()?;
    let a = gpu.upload(&[1.0f32])?;
    let b = other.upload(&[2.0f32])?;
    let empty = gpu.upload(&[] as &[f32])?;
    assert!(matches!(gpu.add(&a, &b), Err(Error::DeviceMismatch(_))));
    assert!(gpu.add(&empty, &empty)?.read()?.is_empty());
    assert_eq!(gpu.sum(&empty)?.read()?, [0.0]);
    assert!(gpu.mean(&empty).is_err());
    assert!(gpu.add(&empty, &a).is_err());
    assert_eq!(gpu.eval_n(&Expr::from(-2.5), 3)?.read()?, [-2.5; 3]);
    let keys = gpu.upload(&[-2.0f32, 0.0, 1.0, f32::NAN, 2.0])?;
    let values = gpu.upload(&[f32::NAN, 8.0, 3.0, 4.0, 5.0])?;
    let selected = Expr::from(&keys).select_le(0.0f32, 0.0f32, &values);
    assert_eq!(selected.clone().eval()?.read()?, [0., 0., 3., 4., 5.]);
    assert_eq!(selected.sum().eval()?.read()?, [12.]);
    let kernel = gpu.kernel("@compute @workgroup_size(1) fn main() {}")?;
    gpu.dispatch(&kernel).submit()?.wait()?;
    assert!(matches!(
        other.batch().push(gpu.dispatch(&kernel)).submit(),
        Err(Error::DeviceMismatch(_))
    ));
    Ok(())
}

#[test]
fn storage_budget_tracks_live_in_flight_and_cached_memory() -> Result<()> {
    let Some(_) = gpu() else { return Ok(()) };
    let probe = Gpu::auto()?;
    let probe_buffer = probe.alloc::<u8>(33)?;
    let reserved = probe.storage_stats().reserved_bytes;
    assert!(reserved >= 64);
    probe_buffer.read()?;
    drop(probe_buffer);
    drop(probe);

    let gpu = Gpu::new_with_storage_budget(GpuOptions::default(), reserved)?;
    let buffer = gpu.alloc::<u8>(33)?;
    let stats = gpu.storage_stats();
    assert_eq!(stats.allocated_bytes, 33);
    assert_eq!(stats.reserved_bytes, reserved);
    assert_eq!(stats.internal_fragmentation_bytes, reserved - 33);
    assert!(matches!(gpu.alloc::<u8>(1), Err(Error::Limit { .. })));

    let pending = buffer.read_async()?;
    drop(buffer);
    assert_eq!(pollster::block_on(pending)?, vec![0; 33]);
    assert_eq!(gpu.storage_stats().cached_bytes, reserved);
    assert_eq!(gpu.storage_stats().allocated_bytes, 0);

    let reused = gpu.alloc::<u8>(35)?;
    assert_eq!(gpu.stats().pool_hits, 1);
    assert_eq!(gpu.storage_stats().allocated_bytes, 35);
    reused.read()?;
    drop(reused);
    // A different size class can claim the budget after idle memory is evicted.
    let small = gpu.alloc::<u8>(1)?;
    assert!(gpu.storage_stats().reserved_bytes <= reserved);
    small.read()?;
    drop(small);
    assert!(gpu.trim_storage_cache() > 0);
    let stats = gpu.storage_stats();
    assert_eq!(stats.reserved_bytes, 0);
    assert_eq!(stats.peak_reserved_bytes, reserved);
    assert_eq!(stats.peak_allocated_bytes, 35);
    Ok(())
}

#[test]
fn allocation_overflow_and_vulkan_error_mapping() -> Result<()> {
    use ash::vk;

    assert!(matches!(
        Error::from(vk::Result::ERROR_DEVICE_LOST),
        Error::Vulkan(vk::Result::ERROR_DEVICE_LOST)
    ));
    assert!(matches!(
        Error::from(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
        Error::DeviceMemory(_)
    ));
    assert!(matches!(
        Error::from(vk::Result::ERROR_OUT_OF_HOST_MEMORY),
        Error::DeviceMemory(_)
    ));
    let Some(gpu) = gpu() else { return Ok(()) };
    assert!(matches!(
        gpu.alloc::<u64>(usize::MAX),
        Err(Error::Argument(_))
    ));
    assert!(gpu.alloc::<u8>(0)?.is_empty());
    assert_eq!(gpu.upload(&[4u32])?.read()?, [4]);
    Ok(())
}

#[test]
fn concurrent_submissions_share_a_queue_safely() -> Result<()> {
    let Some(_) = gpu() else { return Ok(()) };
    let gpu = Gpu::auto()?;
    std::thread::scope(|scope| {
        let threads: Vec<_> = (1..=4)
            .map(|thread| {
                scope.spawn({
                    let gpu = &gpu;
                    move || -> Result<()> {
                        for step in 0..8 {
                            let value = thread as f32 + step as f32;
                            let a = gpu.upload(&[value; 67])?;
                            let b = gpu.eval(&(&a + 2.0))?;
                            let read = b.read_async()?;
                            drop((a, b));
                            assert_eq!(pollster::block_on(read)?, [value + 2.0; 67]);
                        }
                        Ok(())
                    }
                })
            })
            .collect();
        for thread in threads {
            thread.join().unwrap()?;
        }
        Ok(())
    })
}

#[test]
fn math_fusion_and_reductions() -> Result<()> {
    let Some(gpu) = gpu() else { return Ok(()) };
    let a = gpu.upload(&[1.0f32, 2.0, 3.0])?;
    let b = gpu.upload(&[-4.0f32, 5.0, 6.0])?;
    let c = gpu.upload(&[2.0f32, 3.0, 4.0])?;
    let additive = &a + &b;
    let expression = (additive.clone() * &c + additive).relu();
    near(&gpu.eval(&expression)?.read()?, &[0.0, 28.0, 45.0]);
    near(&gpu.add(&a, &b)?.read()?, &[-3.0, 7.0, 9.0]);
    near(&gpu.sub(&a, &b)?.read()?, &[5.0, -3.0, -3.0]);
    near(&gpu.mul(&a, &b)?.read()?, &[-4.0, 10.0, 18.0]);
    near(&gpu.div(&a, &b)?.read()?, &[-0.25, 0.4, 0.5]);
    near(&gpu.log(&gpu.exp(&a)?)?.read()?, &[1.0, 2.0, 3.0]);
    near(&gpu.sqrt(&a)?.read()?, &[1.0, 2.0f32.sqrt(), 3.0f32.sqrt()]);
    near(
        &gpu.sin(&a)?.read()?,
        &[1.0f32.sin(), 2.0f32.sin(), 3.0f32.sin()],
    );
    near(
        &gpu.cos(&a)?.read()?,
        &[1.0f32.cos(), 2.0f32.cos(), 3.0f32.cos()],
    );
    near(&gpu.relu(&b)?.read()?, &[0.0, 5.0, 6.0]);
    let zero = gpu.upload(&[0.0f32])?;
    near(&gpu.sigmoid(&zero)?.read()?, &[0.5]);
    near(&gpu.gelu(&zero)?.read()?, &[0.0]);
    let data: Vec<f32> = (0..4099).map(|i| (i % 23) as f32 - 15.0).collect();
    let input = gpu.upload(&data)?;
    let sum = data.iter().sum::<f32>();
    near(&gpu.sum(&input)?.read()?, &[sum]);
    near(&gpu.mean(&input)?.read()?, &[sum / data.len() as f32]);
    near(&gpu.max(&input)?.read()?, &[7.0]);
    near(&gpu.min(&input)?.read()?, &[-15.0]);
    Ok(())
}

#[test]
fn matrix_algorithms_and_images() -> Result<()> {
    let Some(gpu) = gpu() else { return Ok(()) };
    let a = gpu.upload(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    let b = gpu.upload(&[7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0])?;
    near(
        &gpu.matmul(&a, &b, 2, 3, 2)?.read()?,
        &[58.0, 64.0, 139.0, 154.0],
    );
    near(
        &gpu.transpose(&a, 2, 3)?.read()?,
        &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
    );
    near(
        &gpu.prefix_sum(&a)?.read()?,
        &[1.0, 3.0, 6.0, 10.0, 15.0, 21.0],
    );
    let items = gpu.upload(&[3u32, 1, 2, 0, 2, u32::MAX, 4])?;
    assert_eq!(gpu.histogram(&items, 4)?.read()?, [1, 1, 2, 1]);
    assert_eq!(gpu.sort(&items)?.read()?, [0, 1, 2, 2, 3, 4, u32::MAX]);
    let pixels = gpu.upload(&[1.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0])?;
    near(&gpu.grayscale(&pixels)?.read()?, &[0.2126, 0.0722]);
    let filter = gpu.upload(&[1.0f32, 0.0, 0.0])?;
    near(
        &gpu.convolve(&a, [3, 2], &filter, [3, 1])?.read()?,
        &[2.0, 3.0, 0.0, 5.0, 6.0, 0.0],
    );
    let impulse = gpu.upload(&[1.0f32])?;
    let weight = 1.0 / (1.0 + 2.0 * (-0.5f32).exp());
    near(
        &gpu.gaussian_blur(&impulse, [1, 1], 1, 1.0)?.read()?,
        &[weight * weight],
    );
    let data: Vec<u32> = (0..2053).map(|i| (i * 829) % 2063).collect();
    let input = gpu.upload(&data)?;
    let mut expected = data;
    expected.sort_unstable();
    assert_eq!(gpu.sort(&input)?.read()?, expected);

    let (m, k, n) = (17, 21, 19);
    let left: Vec<f32> = (0..m * k).map(|i| (i % 11) as f32 - 5.0).collect();
    let right: Vec<f32> = (0..k * n).map(|i| (i % 13) as f32 - 6.0).collect();
    let got = gpu
        .matmul(&gpu.upload(&left)?, &gpu.upload(&right)?, m, k, n)?
        .read()?;
    let expected: Vec<f32> = (0..m * n)
        .map(|i| {
            (0..k)
                .map(|j| left[(i / n) * k + j] * right[j * n + i % n])
                .sum()
        })
        .collect();
    near(&got, &expected);
    Ok(())
}

#[test]
fn tuning_persists_across_devices() -> Result<()> {
    let Some(_) = gpu() else { return Ok(()) };
    let path = std::env::temp_dir().join(format!("fluxcompute-test-{}.tsv", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let options = GpuOptions {
        tuning_path: Some(path.clone()),
        ..Default::default()
    };
    let gpu = Gpu::new(options.clone())?;
    let data = vec![2.0f32; 4097];
    let a = gpu.upload(&data)?;
    let expression = &a * 3.0;
    let tune = gpu.autotune(&expression)?;
    assert!(!tune.cached);
    assert!(!tune.samples.is_empty());
    assert!(gpu.autotune(&expression)?.cached);
    near(&gpu.eval(&expression)?.read()?, &vec![6.0; data.len()]);
    let reopened = Gpu::new(options)?;
    let input = reopened.upload(&data)?;
    let cached = reopened.autotune(&(&input * 3.0))?;
    assert!(cached.cached);
    assert_eq!(cached.workgroup, tune.workgroup);
    std::fs::remove_file(path)?;
    Ok(())
}

#[test]
fn scan_tree_and_bitonic_boundaries() -> Result<()> {
    use rand::{Rng, SeedableRng};
    if gpu().is_none() {
        return Ok(());
    }
    let gpu = Gpu::auto()?;
    let mut rng = rand::rngs::StdRng::seed_from_u64(239);
    for n in [
        0usize, 1, 2, 3, 31, 63, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025,
        4097, 65537,
    ] {
        let mut keys: Vec<u32> = (0..n)
            .map(|i| {
                if i % 19 == 0 {
                    u32::MAX
                } else {
                    rng.random_range(0..1024)
                }
            })
            .collect();
        let input = gpu.upload(&keys)?;
        let start = gpu.stats();
        let sorted = gpu.sort(&input)?;
        if n > 1 && n.is_power_of_two() {
            assert_eq!(gpu.stats().submissions - start.submissions, 1);
        }
        keys.sort_unstable();
        assert_eq!(sorted.to_vec()?, keys);
        let mut floats: Vec<f32> = (0..n)
            .map(|i| match i % 23 {
                0 => 1e15,
                1 => -1e15,
                _ => rng.random_range(-1.0..1.0),
            })
            .collect();
        let input = gpu.upload(&floats)?;
        let start = gpu.stats();
        let scanned = gpu.prefix_sum(&input)?;
        if n > 1 {
            assert_eq!(gpu.stats().submissions - start.submissions, 1);
        }
        let mut step = 1;
        while step < n {
            for i in (step..n).rev() {
                floats[i] += floats[i - step];
            }
            step *= 2;
        }
        assert_eq!(scanned.to_vec()?, floats, "length {n}");
    }
    Ok(())
}
