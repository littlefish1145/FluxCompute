#[test]
fn lazy_sum_matches_materialized_tree() -> Result<()> {
    use rand::{Rng, SeedableRng};
    let Some(gpu) = gpu()? else { return Ok(()) };
    let mut rng = rand::rngs::StdRng::seed_from_u64(42);
    for n in [0, 1, 255, 511, 512, 513, 4096, 262145] {
        let data: Vec<f32> = (0..n).map(|_| rng.random_range(-8..=8) as f32).collect();
        let a = gpu.upload(&data)?;
        let b = gpu.upload(&vec![1.0f32; n])?;
        let shared = &a + &b;
        let expected = data.iter().map(|x| (x + 1.0) * (x + 1.0)).sum::<f32>();
        for expr in [
            shared.clone() * shared,
            a.map(kernel!(|x| (x + 1) * (x + 1))),
        ] {
            let start = gpu.stats();
            let output = gpu.sum(&expr.eval()?)?;
            let materialized = gpu.stats().dispatches - start.dispatches;
            let reference = output.to_vec()?;
            assert_eq!(reference, [expected]);
            let start = gpu.stats();
            let fused = expr.sum().eval()?;
            let end = gpu.stats();
            if n != 0 {
                assert_eq!(end.submissions - start.submissions, 1);
                assert_eq!(end.dispatches - start.dispatches + 1, materialized);
            }
            assert_eq!(fused.to_vec()?, reference);
        }
    }
    Ok(())
}

use fluxcompute::prelude::*;

#[gpu_kernel]
fn square(x: f32) -> f32 {
    x * x
}

#[gpu_kernel]
fn activation(x: f32, bias: f32) -> f32 {
    let v = x + bias;
    if v > 0.0 { v } else { v * 0.01 }
}

#[gpu_kernel]
fn polynomial(x: f32) -> f32 {
    let mut v = 1.0f32;
    for i in 0..=3 {
        if i > 0 {
            v *= x;
        }
    }
    v.sin() * v.exp()
}

#[gpu_kernel]
fn sign_as_i32(x: f32) -> i32 {
    if x >= 0.0 { 1 } else { -1 }
}

#[gpu_kernel(workgroup = 64)]
fn vector_add(#[read] a: &[f32], #[read] b: &[f32], #[write] c: &mut [f32]) {
    let i = global_id().x;
    if i < c.len() {
        c[i] = a[i] + b[i];
    }
}

#[gpu_kernel(workgroup = 4)]
fn ids(#[write] c: &mut [u32]) {
    barrier();
    let i = global_id().x;
    c[i] = 100u32 * group_id().x + local_id().x;
}

#[gpu_kernel(workgroup = 1)]
fn linear_ids(#[write] c: &mut [u32]) {
    let i = global_id().x;
    c[i] = i;
}

fn gpu() -> Result<Option<Gpu>> {
    match Gpu::auto() {
        Ok(gpu) => Ok(Some(gpu)),
        Err(Error::Adapter(_)) if std::env::var_os("FLUXCOMPUTE_REQUIRE_VULKAN").is_none() => {
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

#[test]
fn arrays_and_fusion() -> Result<()> {
    let Some(gpu) = gpu()? else { return Ok(()) };
    let a = gpu.array([1.0, 2.0, 3.0])?;
    let b = gpu.array([4.0, 5.0, 6.0])?;
    assert_eq!((&a + &b).eval()?.to_vec()?, [5.0, 7.0, 9.0]);
    let before = gpu.stats().dispatches;
    let y = ((&a + &b) * 2.0).relu().sqrt().eval()?;
    assert_eq!(gpu.stats().dispatches, before + 1);
    for (actual, expected) in
        y.to_vec()?
            .iter()
            .zip([10.0f32.sqrt(), 14.0f32.sqrt(), 18.0f32.sqrt()])
    {
        assert!((actual - expected).abs() < 1e-6);
    }
    assert_eq!(gpu.zeros::<f32>(3)?.to_vec()?, [0.0; 3]);
    assert_eq!(gpu.ones::<f32>(3)?.to_vec()?, [1.0; 3]);
    assert_eq!(gpu.ones::<u64>(3)?.to_vec()?, [1; 3]);
    assert_eq!(gpu.arange(-2..3)?.to_vec()?, [-2.0, -1.0, 0.0, 1.0, 2.0]);
    let start = 16_777_217;
    assert_eq!(
        gpu.arange(start..start + 2)?.to_vec()?,
        [start as f32, (start + 1) as f32]
    );
    assert_eq!(
        gpu.linspace(0.0, 1.0, 5)?.to_vec()?,
        [0.0, 0.25, 0.5, 0.75, 1.0]
    );
    assert_eq!(gpu.linspace(0.0, 1.0, 1)?.to_vec()?, [0.0]);
    let random = gpu.random::<f32>(64)?.to_vec()?;
    assert!(random.iter().all(|value| (0.0..1.0).contains(value)));
    assert!(random.iter().any(|&value| value != random[0]));
    for len in [4096, 4097] {
        let values = gpu.arange(-4..len - 4)?;
        let output = ((&values * 2.0) + 1.0).relu().eval()?.to_vec()?;
        assert!(
            output
                .into_iter()
                .eq((-4..len - 4).map(|value| (2 * value + 1).max(0) as f32))
        );
    }
    Ok(())
}

#[test]
fn scalar_macros_and_collection() -> Result<()> {
    let Some(gpu) = gpu()? else { return Ok(()) };
    let x = gpu.arange(-2..4)?;
    assert_eq!(square.run(&x)?.to_vec()?, [4.0, 1.0, 0.0, 1.0, 4.0, 9.0]);
    let y = activation.run(&x, 0.5)?.to_vec()?;
    for (actual, expected) in y.iter().zip([-0.015, -0.005, 0.5, 1.5, 2.5, 3.5]) {
        assert!((actual - expected).abs() < 0.00001);
    }
    assert_eq!(sign_as_i32.run(&x)?.to_vec()?, [-1, -1, 1, 1, 1, 1]);
    let one = gpu.array([1.0])?;
    let value = polynomial.run(&one)?.to_vec()?[0];
    assert!((value - 1.0f32.sin() * 1.0f32.exp()).abs() < 0.00001);
    assert!(square.run(&gpu.arange(0..0)?)?.is_empty());
    assert!(activation.run(&x, &one).is_err());
    let before = gpu.stats().dispatches;
    let mapped = x
        .map(kernel!(|v| v * v))
        .map(kernel!(|v| {
            let c = 1.0;
            v + c
        }))
        .eval()?;
    assert_eq!(gpu.stats().dispatches, before + 1);
    assert_eq!(mapped.to_vec()?, [5.0, 2.0, 1.0, 2.0, 5.0, 10.0]);
    let result = x.map(kernel!(|x| x * x + 1)).sum().eval()?;
    assert_eq!(result.to_vec()?, [25.0]);
    let large = gpu
        .arange(0..1_000_000)?
        .map(kernel!(|x| x * 0.0 + 1))
        .sum()
        .eval()?;
    assert_eq!(large.to_vec()?, [1_000_000.0]);
    Ok(())
}

#[test]
fn parallel_macros_infer_bindings_and_clip_launch() -> Result<()> {
    let Some(gpu) = gpu()? else { return Ok(()) };
    let a = gpu.arange(0..96)?;
    let b = gpu.ones::<f32>(96)?;
    let mut c = gpu.zeros::<f32>(96)?;
    vector_add.launch(&gpu, 65, (&a, &b, &mut c))?.wait()?;
    assert_eq!(
        &c.to_vec()?[..65],
        (1..=65).map(|v| v as f32).collect::<Vec<_>>()
    );
    assert_eq!(&c.to_vec()?[65..], [0.0; 31]);
    let mut index_output = gpu.zeros::<u32>(8)?;
    assert!(ids.launch(&gpu, 7, (&mut index_output,)).is_err());
    pollster::block_on(ids.launch(&gpu, 8, (&mut index_output,))?)?;
    assert_eq!(index_output.to_vec()?, [0, 1, 2, 3, 100, 101, 102, 103]);
    let boundary = gpu
        .capabilities()
        .limits
        .max_compute_workgroups_per_dimension;
    if boundary <= 100_000 {
        let len = boundary as usize + 3;
        let mut output = gpu.zeros::<u32>(len)?;
        linear_ids.launch(&gpu, len, (&mut output,))?.wait()?;
        assert!(output.to_vec()?.into_iter().eq(0..len as u32));
    }
    Ok(())
}

#[test]
fn mapped_reductions_and_math() -> Result<()> {
    use rand::{Rng, SeedableRng};
    let Some(gpu) = gpu()? else { return Ok(()) };
    let mut rng = rand::rngs::StdRng::seed_from_u64(72);
    for n in [0, 1, 127, 256, 511, 512, 513, 262145] {
        let data: Vec<f32> = (0..n).map(|_| rng.random_range(-5..=5) as f32).collect();
        let x = gpu.upload(&data)?;
        let y = Expr::from(&x).square();
        if n == 0 {
            assert!(y.clone().amin().eval().is_err());
            assert!(y.clone().amax().eval().is_err());
            assert!(y.mean().eval().is_err());
            continue;
        }
        let squares = data.iter().map(|v| v * v);
        let expected = squares.clone().sum::<f32>() / n as f32;
        let start = gpu.stats();
        let result = y.clone().mean().eval()?;
        assert_eq!(gpu.stats().submissions - start.submissions, 1);
        assert_eq!(result.to_vec()?, [expected]);
        assert_eq!(
            gpu.mean(&x)?.to_vec()?,
            [data.iter().sum::<f32>() / n as f32]
        );
        assert_eq!(
            y.clone().amin().eval()?.to_vec()?,
            [squares.clone().reduce(f32::min).unwrap()]
        );
        assert_eq!(
            y.amax().eval()?.to_vec()?,
            [squares.reduce(f32::max).unwrap()]
        );
    }
    let a = gpu.upload(&[-2.25f32, 1.75])?;
    assert_eq!(gpu.abs(&a)?.to_vec()?, [2.25, 1.75]);
    assert_eq!(gpu.floor(&a)?.to_vec()?, [-3., 1.]);
    assert_eq!(gpu.ceil(&a)?.to_vec()?, [-2., 2.]);
    assert_eq!(gpu.round(&a)?.to_vec()?, [-2., 2.]);
    assert_eq!(gpu.trunc(&a)?.to_vec()?, [-2., 1.]);
    for (x, y) in Expr::from(&a)
        .exp2()
        .log2()
        .tanh()
        .eval()?
        .to_vec()?
        .into_iter()
        .zip([-2.25f32, 1.75])
    {
        assert!((x - y.tanh()).abs() < 1e-5);
    }
    Ok(())
}

#[test]
fn reduction_preserves_tree_with_cancellation() -> Result<()> {
    let Some(gpu) = gpu()? else { return Ok(()) };
    let limits = &gpu.capabilities().limits;
    let width = 1usize
        << limits
            .max_compute_invocations_per_workgroup
            .min(limits.max_compute_workgroup_size_x)
            .min(256)
            .ilog2();
    let pattern = [1e20f32, 3.5, -1e20, -0.25, 1e-20, -12.75, 0.5];
    let mut values: Vec<_> = pattern
        .into_iter()
        .cycle()
        .take(2 * width * width + 37)
        .collect();
    let input = gpu.upload(&values)?;
    while values.len() > 1 {
        values = values
            .chunks(2 * width)
            .map(|chunk| {
                let mut tmp = chunk.to_vec();
                tmp.resize(width * 2, 0.);
                let mut stride = width;
                while stride != 0 {
                    for i in 0..stride {
                        tmp[i] += tmp[i + stride];
                    }
                    stride /= 2;
                }
                tmp[0]
            })
            .collect();
    }
    assert_eq!(gpu.sum(&input)?.to_vec()?, values);
    Ok(())
}
