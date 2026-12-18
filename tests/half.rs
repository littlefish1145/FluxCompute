use fluxcompute::{DType, Error, Gpu, MemoryFormat, Result, StorageHandle, TensorDesc};

#[test]
fn half_products() -> Result<()> {
    let gpu = match Gpu::auto() {
        Ok(g) => g,
        Err(Error::Adapter(_)) if std::env::var_os("FLUXCOMPUTE_REQUIRE_VULKAN").is_none() => {
            return Ok(());
        }
        Err(e) => return Err(e),
    };
    println!(
        "{} cooperative_f16={}",
        gpu.capabilities().adapter.name,
        gpu.capabilities().cooperative_f16
    );
    if !gpu.capabilities().storage16 {
        return Ok(());
    }
    let ones = |m: usize, n: usize| {
        TensorDesc::with_format(
            StorageHandle::from_buffer(&gpu.upload(&vec![0x3c00u16; m * n])?)?,
            vec![m, n],
            DType::F16,
            MemoryFormat::Contiguous,
        )
    };
    let start = gpu.stats().pipeline_misses;
    for n in [17, 16, 32, 64] {
        let a = ones(n, 16)?;
        let b = ones(16, n)?;
        let out = a.gemm_f16(&b, None, 1., 0.)?;
        let bytes = out.storage().read_bytes()?;
        assert_eq!(
            bytes,
            bytemuck::cast_slice::<u16, u8>(&vec![0x4c00u16; n * n])
        );
    }
    println!("pipelines={}", gpu.stats().pipeline_misses - start);
    assert_eq!(
        gpu.stats().pipeline_misses - start,
        1 + 2 * u64::from(gpu.capabilities().cooperative_f16)
    );
    Ok(())
}
