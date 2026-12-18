use fluxcompute::{DType, Error, Gpu, MemoryFormat, Result, StorageHandle, TensorDesc};

fn gpu() -> Result<Option<Gpu>> {
    match Gpu::auto() {
        Ok(gpu) => Ok(Some(gpu)),
        Err(Error::Adapter(error)) if std::env::var_os("FLUXCOMPUTE_REQUIRE_VULKAN").is_none() => {
            eprintln!("Skipping GPU test: {error}");
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

#[test]
fn views_share_legacy_storage_and_copy_in_logical_order() -> Result<()> {
    let Some(gpu) = gpu()? else { return Ok(()) };
    let values = [i64::MAX, -2, 1 << 40, -4, 5, i64::MIN];
    let legacy = gpu.upload(&values)?;
    let storage = StorageHandle::from_buffer(&legacy)?;
    let alias = StorageHandle::from_buffer(&legacy)?;
    assert!(storage.shares_allocation(&alias));
    let original =
        TensorDesc::with_format(storage, vec![2, 3], DType::I64, MemoryFormat::Contiguous)?;
    let before = gpu.stats().submissions;
    let transposed = original.transpose(0, 1)?;
    let selected = transposed.select(0, 1)?;
    assert_eq!(selected.shape(), [2]);
    assert_eq!(selected.strides(), [3]);
    assert_eq!(selected.storage_offset(), 1);
    assert!(selected.may_overlap(&original));
    assert!(!original.select(0, 0)?.may_overlap(&original.select(0, 1)?));
    assert!(
        original
            .narrow(0, 2, 0)?
            .is_contiguous(MemoryFormat::Contiguous)
    );
    assert_eq!(gpu.stats().submissions, before);

    let subview = selected.view(vec![2, 1])?;
    assert!(subview.storage().shares_allocation(original.storage()));
    assert_eq!(subview.strides(), [3, 3]);
    assert!(transposed.view(vec![6]).is_err());
    let flattened = transposed.reshape(vec![6])?;
    assert!(!flattened.storage().shares_allocation(original.storage()));
    assert_eq!(gpu.stats().dispatches, 1);
    assert_eq!(
        flattened.read_bytes()?,
        bytemuck::cast_slice::<i64, u8>(&[i64::MAX, -4, -2, 5, 1 << 40, i64::MIN,])
    );
    assert_eq!(
        subview.read_bytes()?,
        bytemuck::cast_slice::<i64, u8>(&[-2, 5])
    );
    Ok(())
}

#[test]
fn byte_copy_handles_padding_broadcast_scalars_and_channels_last() -> Result<()> {
    let Some(gpu) = gpu()? else { return Ok(()) };
    let storage = gpu.upload_storage(&[13, 17, 19, 23, 29])?;
    let vector = TensorDesc::with_format(
        storage.clone(),
        vec![5],
        DType::U8,
        MemoryFormat::Contiguous,
    )?;
    assert_eq!(vector.slice(0, 0..5, 2)?.read_bytes()?, [13, 19, 29]);
    let scalar = vector.select(0, 4)?;
    assert_eq!(scalar.shape(), &[] as &[usize]);
    assert_eq!(scalar.numel(), 1);
    assert_eq!(scalar.expand(vec![2, 3])?.read_bytes()?, [29; 6]);
    assert_eq!(scalar.expand(vec![2, 0])?.numel(), 0);

    let encoded = [0x8000u16, 0x7f81, 0x3f80, 0xffff, 0x1111, 0x5555];
    let storage = gpu.upload_storage(bytemuck::cast_slice(&encoded))?;
    let channels = TensorDesc::with_format(
        storage,
        vec![1, 2, 1, 3],
        DType::BF16,
        MemoryFormat::ChannelsLast,
    )?;
    assert_eq!(channels.strides(), [6, 1, 6, 2]);
    assert!(!channels.is_contiguous(MemoryFormat::Contiguous));
    assert!(channels.is_contiguous(MemoryFormat::ChannelsLast));
    assert_eq!(
        channels.read_bytes()?,
        bytemuck::cast_slice::<u16, u8>(&[
            encoded[0], encoded[2], encoded[4], encoded[1], encoded[3], encoded[5],
        ])
    );
    Ok(())
}

#[test]
fn rejects_bad_layouts_and_overflow_before_submitting() -> Result<()> {
    let Some(gpu) = gpu()? else { return Ok(()) };
    let storage = gpu.zeroed_storage(16)?;
    let before = gpu.stats().submissions;
    assert!(TensorDesc::new(storage.clone(), vec![3], vec![1], 0, DType::I64).is_err());
    assert!(TensorDesc::new(storage.clone(), vec![2], vec![usize::MAX], 0, DType::U8).is_err());
    assert!(
        TensorDesc::new(
            storage.clone(),
            vec![usize::MAX, 2],
            vec![0, 0],
            0,
            DType::U8
        )
        .is_err()
    );
    assert!(TensorDesc::new(storage.clone(), vec![0], vec![1], usize::MAX, DType::I64).is_err());
    let empty = TensorDesc::new(storage.clone(), vec![0], vec![1], 25, DType::U8)?;
    assert_eq!(empty.read_bytes()?, []);
    let normal = TensorDesc::new(storage, vec![2, 2], vec![2, 1], 0, DType::I32)?;
    assert!(normal.permute(&[0, 0]).is_err());
    assert!(normal.slice(0, 0..2, 0).is_err());
    assert!(normal.expand(vec![3, 2]).is_err());
    assert!(normal.reshape(vec![5]).is_err());
    assert_eq!(gpu.stats().submissions, before);
    Ok(())
}

#[test]
fn reduce_view_axes_in_one_dispatch() -> Result<()> {
    let Some(gpu) = gpu()? else { return Ok(()) };
    let data: Vec<f32> = (0..17 * 65).map(|i| i as f32).collect();
    let input = TensorDesc::with_format(
        StorageHandle::from_buffer(&gpu.upload(&data)?)?,
        vec![17, 65],
        DType::F32,
        MemoryFormat::Contiguous,
    )?;
    let view = input.transpose(0, 1)?.slice(1, 1..17, 2)?;
    assert!(view.reduce_axes_f32(4, false).is_err());
    let start = gpu.stats();
    let result = view.reduce_axes_f32(2, true)?;
    assert_eq!(gpu.stats().dispatches - start.dispatches, 1);
    assert_eq!(result.shape(), [65]);
    let expected: Vec<f32> = (0..65).map(|i| (8 * 65 + i) as f32).collect();
    assert_eq!(
        result.storage().read_bytes()?,
        bytemuck::cast_slice::<f32, u8>(&expected)
    );
    Ok(())
}

#[test]
fn dynamic_scalar_reuses_pipeline() -> Result<()> {
    let Some(gpu) = gpu()? else { return Ok(()) };
    let buf = gpu.upload(&[1.0f32; 16])?;
    let t = TensorDesc::with_format(
        StorageHandle::from_buffer(&buf)?,
        vec![16],
        DType::F32,
        MemoryFormat::Contiguous,
    )?;
    for v in [0.25, -3.0, 7.5] {
        let out = t.binary_scalar_f32(v, fluxcompute::BinaryOp::Mul)?;
        assert_eq!(
            out.storage().read_bytes()?,
            bytemuck::cast_slice::<f32, u8>(&[v; 16])
        );
    }
    assert_eq!(gpu.stats().pipeline_misses, 1);
    let kernel = gpu.kernel_with(
        "var<push_constant> x:f32;
        @group(0) @binding(0) var<storage,read_write> y:array<f32>;
        @compute @workgroup_size(1) fn main(){y[0]=x;}",
        "main",
        &[],
    )?;
    assert!(gpu.dispatch(&kernel).bind(0, &buf).submit().is_err());
    let replay = gpu
        .batch()
        .push(gpu.dispatch(&kernel).push_f32(42.).bind(0, &buf))
        .compile()?;
    replay.launch()?;
    assert_eq!(buf.to_vec()?[0], 42.);
    Ok(())
}
