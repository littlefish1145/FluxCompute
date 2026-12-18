use fluxcompute::{DType, Gpu, MemoryFormat, Result, StorageHandle, TensorDesc};
use std::time::Instant;

fn ones(gpu: &Gpu, shape: Vec<usize>) -> Result<TensorDesc> {
    let buf = gpu.upload(&vec![1.0f32; shape.iter().product()])?;
    TensorDesc::with_format(
        StorageHandle::from_buffer(&buf)?,
        shape,
        DType::F32,
        MemoryFormat::Contiguous,
    )
}

#[test]
fn changing_shapes() -> Result<()> {
    let gpu = match Gpu::auto() {
        Ok(gpu) => gpu,
        Err(fluxcompute::Error::Adapter(_))
            if std::env::var_os("FLUXCOMPUTE_REQUIRE_VULKAN").is_none() =>
        {
            return Ok(());
        }
        Err(e) => return Err(e),
    };
    let mut inputs = Vec::new();
    for i in 0..8 {
        let (m, k, n) = (13 + i, 33 + i, 23 + i);
        inputs.push((
            ones(&gpu, vec![m, k])?,
            ones(&gpu, vec![k, n])?,
            ones(&gpu, vec![2, m, k])?,
            ones(&gpu, vec![2, k, n])?,
        ));
    }
    for pass in 0..2 {
        let mut elapsed = [0u128; 4];
        let mut misses = [0; 4];
        for (a, b, x, y) in &inputs {
            let k = a.shape()[1];
            for op in 0..4 {
                gpu.synchronize()?;
                let before = gpu.stats().pipeline_misses;
                let start = Instant::now();
                let t = match op {
                    0 => a.mm_f32(b)?,
                    1 => x.bmm_f32(y)?,
                    2 => a.softmax_f32(-1)?,
                    _ => x.slice(2, 1..k, 2)?.reduce_axes_f32(4, false)?,
                };
                gpu.synchronize()?;
                elapsed[op] += start.elapsed().as_micros();
                misses[op] += gpu.stats().pipeline_misses - before;
                let expected = match op {
                    2 => 1. / k as f32,
                    3 => (k / 2) as f32,
                    _ => k as f32,
                };
                for bytes in t.storage().read_bytes()?.chunks_exact(4) {
                    assert!(
                        (f32::from_ne_bytes(bytes.try_into().unwrap()) - expected).abs() < 1e-6
                    );
                }
            }
        }
        if pass == 0 {
            assert_eq!(&misses[..3], &[1, 1, 1]);
            assert!(misses[3] <= 2);
        } else {
            assert_eq!(misses, [0; 4]);
        }
        println!("pass={pass} mm,bmm,softmax,reduce_axes total_us={elapsed:?} misses={misses:?}");
    }
    // Rank 16 exceeds the guaranteed push-constant capacity.
    let mut shape = vec![1; 16];
    shape[0] = 3;
    shape[15] = 5;
    let result = ones(&gpu, shape)?.reduce_axes_f32(1 << 15, false)?;
    assert_eq!(
        result.storage().read_bytes()?,
        bytemuck::cast_slice::<f32, u8>(&[5.; 3])
    );
    Ok(())
}
