use std::{
    cell::RefCell,
    ffi::{CString, c_char},
    panic::{AssertUnwindSafe, catch_unwind},
    slice,
    sync::Mutex,
};

use fluxcompute::{BinaryOp, DType, Error, Gpu, Result, StorageHandle, TensorDesc, UnaryOp};

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

static DEVICE: Mutex<Option<Gpu>> = Mutex::new(None);

#[repr(C)]
pub struct FluxView {
    storage: *const StorageHandle,
    sizes: *const i64,
    strides: *const i64,
    rank: usize,
    storage_offset: i64,
    dtype: u32,
}

#[repr(C)]
pub struct FluxStats {
    allocated_bytes: u64,
    reserved_bytes: u64,
    dispatches: u64,
    submissions: u64,
}

fn device() -> Result<Gpu> {
    let mut device = DEVICE.lock().map_err(|_| invalid("device lock poisoned"))?;
    if let Some(gpu) = &*device {
        return Ok(gpu.clone());
    }
    let gpu = Gpu::auto()?;
    *device = Some(gpu.clone());
    Ok(gpu)
}

fn invalid(message: &str) -> Error {
    Error::Argument(message.into())
}

fn binary_op(op: u32) -> Result<BinaryOp> {
    match op {
        0 => Ok(BinaryOp::Add),
        1 => Ok(BinaryOp::Sub),
        2 => Ok(BinaryOp::Mul),
        3 => Ok(BinaryOp::Div),
        _ => Err(invalid("unknown binary operator")),
    }
}

fn unary_op(op: u32) -> Result<UnaryOp> {
    match op {
        0 => Ok(UnaryOp::Relu),
        1 => Ok(UnaryOp::Sigmoid),
        2 => Ok(UnaryOp::Exp),
        3 => Ok(UnaryOp::Log),
        4 => Ok(UnaryOp::Sqrt),
        5 => Ok(UnaryOp::Sin),
        6 => Ok(UnaryOp::Cos),
        7 => Ok(UnaryOp::Silu),
        8 => Ok(UnaryOp::Tanh),
        9 => Ok(UnaryOp::Neg),
        10 => Ok(UnaryOp::Abs),
        11 => Ok(UnaryOp::Rsqrt),
        _ => Err(invalid("unknown unary operator")),
    }
}

fn boundary(op: impl FnOnce() -> Result<()>) -> i32 {
    let message = match catch_unwind(AssertUnwindSafe(op)) {
        Ok(Ok(())) => return 0,
        Ok(Err(err)) => err.to_string(),
        Err(_) => "Rust panic during FluxCompute operation".into(),
    };
    LAST_ERROR.with(|error| {
        *error.borrow_mut() = CString::new(message.replace('\0', "�")).unwrap_or_default();
    });
    -1
}

unsafe fn input_slice<'a, T>(data: *const T, len: usize) -> Result<&'a [T]> {
    if len == 0 {
        return Ok(&[]);
    }
    if data.is_null() || len > isize::MAX as usize / size_of::<T>() {
        return Err(invalid("invalid input buffer"));
    }
    Ok(unsafe { slice::from_raw_parts(data, len) })
}

unsafe fn output<'a, T>(data: *mut T) -> Result<&'a mut T> {
    unsafe { data.as_mut() }.ok_or_else(|| invalid("missing output pointer"))
}

unsafe fn descriptor(view: *const FluxView) -> Result<TensorDesc> {
    let view = unsafe { view.as_ref() }.ok_or_else(|| invalid("missing tensor descriptor"))?;
    let storage = unsafe { view.storage.as_ref() }.ok_or_else(|| invalid("missing storage"))?;
    let dtype = match view.dtype {
        0 => DType::F32,
        1 => DType::F16,
        2 => DType::BF16,
        3 => DType::I32,
        4 => DType::I64,
        5 => DType::U32,
        6 => DType::U8,
        7 => DType::Bool,
        _ => return Err(invalid("unknown tensor dtype")),
    };
    let to_usize = |value| {
        usize::try_from(value).map_err(|_| invalid("invalid tensor size, stride, or offset"))
    };
    let sizes = unsafe { input_slice(view.sizes, view.rank) }?;
    let strides = unsafe { input_slice(view.strides, view.rank) }?;
    TensorDesc::new(
        storage.clone(),
        sizes.iter().copied().map(to_usize).collect::<Result<_>>()?,
        strides
            .iter()
            .copied()
            .map(to_usize)
            .collect::<Result<_>>()?,
        to_usize(view.storage_offset)?,
        dtype,
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn flux_last_error() -> *const c_char {
    LAST_ERROR.with(|error| error.borrow().as_ptr())
}

/// # Safety
/// `out` must point to a writable storage pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_storage_alloc(len: usize, out: *mut *mut StorageHandle) -> i32 {
    boundary(|| {
        let out = unsafe { output(out) }?;
        *out = Box::into_raw(Box::new(device()?.zeroed_storage(len)?));
        Ok(())
    })
}

/// # Safety
/// `storage` must be null or a unique owned pointer returned by this ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_storage_free(storage: *mut StorageHandle) {
    if !storage.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(storage) })));
    }
}

/// # Safety
/// The storage and host memory must be valid for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_storage_write(
    storage: *const StorageHandle,
    bytes: *const u8,
    len: usize,
) -> i32 {
    boundary(|| {
        let storage = unsafe { storage.as_ref() }.ok_or_else(|| invalid("missing storage"))?;
        storage.write_bytes(unsafe { input_slice(bytes, len) }?)
    })
}

/// # Safety
/// The view, metadata buffers and storage must be valid for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_view_check(view: *const FluxView) -> i32 {
    boundary(|| unsafe { descriptor(view) }.map(|_| ()))
}

/// # Safety
/// The view must be valid. A nonempty output must be writable and not alias Rust storage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_view_read(view: *const FluxView, bytes: *mut u8, len: usize) -> i32 {
    boundary(|| {
        let view = unsafe { descriptor(view) }?;
        if view.numel().checked_mul(view.dtype().bytes()) != Some(len) {
            return Err(invalid("destination size does not match tensor view"));
        }
        if len != 0 {
            if bytes.is_null() || len > isize::MAX as usize {
                return Err(invalid("invalid host destination"));
            }
            let readback = view.read_bytes()?;
            unsafe { bytes.copy_from_nonoverlapping(readback.as_ptr(), len) };
        }
        Ok(())
    })
}

/// # Safety
/// Both storage handles and the view metadata must remain live during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_cast_float(src: *const FluxView, dst: *const FluxView) -> i32 {
    boundary(|| {
        let src = unsafe { descriptor(src) }?;
        let dst = unsafe { descriptor(dst) }?;
        src.cast_float_into(&dst)
    })
}

/// # Safety
/// Both storage handles and view metadata must remain live during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_copy_into_view_f32(
    src: *const FluxView,
    dst: *const FluxView,
) -> i32 {
    boundary(|| {
        let src = unsafe { descriptor(src) }?;
        let dst = unsafe { descriptor(dst) }?;
        src.copy_into_view_f32(&dst)
    })
}

/// # Safety
/// Both storage handles and view metadata must remain live during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_view_copy(view: *const FluxView, dst: *const StorageHandle) -> i32 {
    boundary(|| {
        let source = unsafe { descriptor(view) }?;
        let dst = unsafe { dst.as_ref() }.ok_or_else(|| invalid("missing destination storage"))?;
        source.copy_to_storage(dst)
    })
}

/// # Safety
/// The view must be valid and `out` must point to a writable storage pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_add_scalar_f32(
    view: *const FluxView,
    value: f32,
    out: *mut *mut StorageHandle,
) -> i32 {
    boundary(|| {
        let out = unsafe { output(out) }?;
        let result = unsafe { descriptor(view) }?.add_scalar_f32(value)?;
        *out = Box::into_raw(Box::new(result.storage().clone()));
        Ok(())
    })
}

/// # Safety
/// Both storage handles must remain valid during this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_storage_copy_prefix(
    src: *const StorageHandle,
    dst: *const StorageHandle,
) -> i32 {
    boundary(|| {
        let src = unsafe { src.as_ref() }.ok_or_else(|| invalid("missing source storage"))?;
        let dst = unsafe { dst.as_ref() }.ok_or_else(|| invalid("missing destination storage"))?;
        src.copy_prefix_into(dst)
    })
}

/// # Safety
/// The view, metadata and referenced storage must remain valid during this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_fill_f32(view: *const FluxView, value: f32) -> i32 {
    boundary(|| unsafe { descriptor(view) }?.fill_f32(value))
}

/// # Safety
/// The input views must be valid and `out` must point to a writable storage pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_gemm_f16(
    left: *const FluxView,
    right: *const FluxView,
    bias: *const FluxView,
    alpha: f32,
    beta: f32,
    out: *mut *mut StorageHandle,
) -> i32 {
    boundary(|| {
        let out = unsafe { output(out) }?;
        let lhs = unsafe { descriptor(left) }?;
        let rhs = unsafe { descriptor(right) }?;
        let bias = if bias.is_null() {
            None
        } else {
            Some(unsafe { descriptor(bias) }?)
        };
        let result = lhs.gemm_f16(&rhs, bias.as_ref(), alpha, beta)?;
        *out = Box::into_raw(Box::new(result.storage().clone()));
        Ok(())
    })
}

/// # Safety
/// The views and output pointer must remain valid during this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_bmm_f32(
    left: *const FluxView,
    right: *const FluxView,
    out: *mut *mut StorageHandle,
) -> i32 {
    boundary(|| {
        let out = unsafe { output(out) }?;
        let left = unsafe { descriptor(left) }?;
        let right = unsafe { descriptor(right) }?;
        let result = left.bmm_f32(&right)?;
        *out = Box::into_raw(Box::new(result.storage().clone()));
        Ok(())
    })
}

/// # Safety
/// Views and output must be valid during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_mm_f32(
    left: *const FluxView,
    right: *const FluxView,
    out: *mut *mut StorageHandle,
) -> i32 {
    boundary(|| {
        let out = unsafe { output(out) }?;
        let left = unsafe { descriptor(left) }?;
        let right = unsafe { descriptor(right) }?;
        let result = left.mm_f32(&right)?;
        *out = Box::into_raw(Box::new(result.storage().clone()));
        Ok(())
    })
}

/// # Safety
/// All views and the output pointer must remain valid during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_addmm_f32(
    bias: *const FluxView,
    left: *const FluxView,
    right: *const FluxView,
    alpha: f32,
    beta: f32,
    out: *mut *mut StorageHandle,
) -> i32 {
    boundary(|| {
        let out = unsafe { output(out) }?;
        let bias = unsafe { descriptor(bias) }?;
        let left = unsafe { descriptor(left) }?;
        let right = unsafe { descriptor(right) }?;
        let result = bias.addmm_f32(&left, &right, alpha, beta)?;
        *out = Box::into_raw(Box::new(result.storage().clone()));
        Ok(())
    })
}

/// # Safety
/// Both views and both output pointers must remain valid during this synchronous call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_mm_profiled_f32(
    left: *const FluxView,
    right: *const FluxView,
    out: *mut *mut StorageHandle,
    gpu_ns: *mut i64,
) -> i32 {
    boundary(|| {
        let out = unsafe { output(out) }?;
        let gpu_ns = unsafe { output(gpu_ns) }?;
        let left = unsafe { descriptor(left) }?;
        let right = unsafe { descriptor(right) }?;
        let (result, profile) = left.mm_f32_profiled(&right)?;
        *gpu_ns = profile
            .gpu_passes
            .and_then(|passes| {
                let total: u128 = passes.iter().map(|pass| pass.as_nanos()).sum();
                i64::try_from(total).ok()
            })
            .unwrap_or(-1);
        *out = Box::into_raw(Box::new(result.storage().clone()));
        Ok(())
    })
}

/// # Safety
/// Both views and the output pointer must remain valid during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_binary_f32(
    op: u32,
    left: *const FluxView,
    right: *const FluxView,
    alpha: f32,
    out: *mut *mut StorageHandle,
) -> i32 {
    boundary(|| {
        let out = unsafe { output(out) }?;
        let left = unsafe { descriptor(left) }?;
        let right = unsafe { descriptor(right) }?;
        let result = match op {
            4 => left.activation_backward_f32(&right, UnaryOp::Silu),
            5 => left.activation_backward_f32(&right, UnaryOp::Sigmoid),
            6 => left.activation_backward_f32(&right, UnaryOp::Tanh),
            7 => left.threshold_backward_f32(&right, alpha),
            8 | 9 => left.gelu_backward_f32(&right, op == 9),
            _ if left.dtype() == DType::F16 => left.binary_f16(&right, binary_op(op)?, alpha),
            _ => left.binary_f32(&right, binary_op(op)?, alpha),
        }?;
        *out = Box::into_raw(Box::new(result.storage().clone()));
        Ok(())
    })
}

/// # Safety
/// Destination and the operand views required by the selected operation must remain valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_update_f32(
    op: u32,
    dst: *const FluxView,
    a: *const FluxView,
    b: *const FluxView,
    c: f32,
) -> i32 {
    use fluxcompute::UpdateOp;
    boundary(|| {
        let dst = unsafe { descriptor(dst) }?;
        let (op, count) = match op {
            0 => (UpdateOp::Scale, 0),
            1 => (UpdateOp::Shift, 0),
            2 => (UpdateOp::Lerp, 1),
            3 => (UpdateOp::AddMul, 2),
            4 => (UpdateOp::AddDiv, 2),
            _ => return Err(invalid("invalid update op")),
        };
        let inputs = [a, b]
            .into_iter()
            .take(count)
            .map(|v| unsafe { descriptor(v) })
            .collect::<Result<Vec<_>>>()?;
        dst.update_f32(op, c, &inputs)
    })
}

/// # Safety
/// The view and output pointer must remain valid during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_binary_scalar_f32(
    op: u32,
    view: *const FluxView,
    scalar: f32,
    out: *mut *mut StorageHandle,
) -> i32 {
    boundary(|| {
        let out = unsafe { output(out) }?;
        let result = unsafe { descriptor(view) }?.binary_scalar_f32(scalar, binary_op(op)?)?;
        *out = Box::into_raw(Box::new(result.storage().clone()));
        Ok(())
    })
}

/// # Safety
/// The view and output pointer must remain valid during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_unary_f32(
    op: u32,
    view: *const FluxView,
    out: *mut *mut StorageHandle,
) -> i32 {
    boundary(|| {
        let out = unsafe { output(out) }?;
        let result = unsafe { descriptor(view) }?.unary_f32(unary_op(op)?)?;
        *out = Box::into_raw(Box::new(result.storage().clone()));
        Ok(())
    })
}

/// # Safety
/// The view and output pointer must remain valid during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_reduce_axes_f32(
    op: u32,
    view: *const FluxView,
    mask: u64,
    out: *mut *mut StorageHandle,
) -> i32 {
    boundary(|| {
        let out = unsafe { output(out) }?;
        let input = unsafe { descriptor(view) }?;
        if op > 1 {
            return Err(invalid("unknown reduction operator"));
        }
        let result = input.reduce_axes_f32(mask, op == 1)?;
        *out = Box::into_raw(Box::new(result.storage().clone()));
        Ok(())
    })
}

/// # Safety
/// The view and output pointer must remain valid during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_reduce_f32(
    op: u32,
    view: *const FluxView,
    out: *mut *mut StorageHandle,
) -> i32 {
    boundary(|| {
        let out = unsafe { output(out) }?;
        let input = unsafe { descriptor(view) }?;
        let result = match op {
            0 => input.sum_f32()?,
            1 => input.mean_f32()?,
            _ => return Err(invalid("unknown reduction operator")),
        };
        *out = Box::into_raw(Box::new(result.storage().clone()));
        Ok(())
    })
}

/// # Safety
/// Views and writable storage pointer must be valid for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_softmax_vjp_f32(
    y: *const FluxView,
    g: *const FluxView,
    out: *mut *mut StorageHandle,
) -> i32 {
    boundary(|| {
        let output = unsafe { output(out) }?;
        let y = unsafe { descriptor(y) }?;
        let g = unsafe { descriptor(g) }?;
        *output = Box::into_raw(Box::new(y.softmax_vjp_f32(&g)?));
        Ok(())
    })
}

/// # Safety
/// Views must be valid and out must address three writable storage pointers.
/// Null outputs on success request the generic decomposition.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_affine_norm_f32(
    x: *const FluxView,
    w: *const FluxView,
    b: *const FluxView,
    eps: f32,
    out: *mut [*mut StorageHandle; 3],
) -> i32 {
    boundary(|| {
        let outputs = unsafe { output(out) }?;
        *outputs = [std::ptr::null_mut(); 3];
        let x = unsafe { descriptor(x) }?;
        let limits = &x.device().capabilities().limits;
        if limits.max_storage_buffers_per_shader_stage < 6
            || limits.max_bindings_per_bind_group < 6
            || !eps.is_finite()
        {
            return Ok(());
        }
        let w = unsafe { descriptor(w) }?;
        let b = unsafe { descriptor(b) }?;
        *outputs = x
            .affine_norm_f32(&w, &b, eps)?
            .map(|s| Box::into_raw(Box::new(s)));
        Ok(())
    })
}

/// # Safety
/// The input view and output pointer must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_scan_f32(
    view: *const FluxView,
    axis: u32,
    out: *mut *mut StorageHandle,
) -> i32 {
    boundary(|| {
        let out = unsafe { output(out) }?;
        let result = unsafe { descriptor(view) }?.cumsum_f32(axis as usize)?;
        *out = Box::into_raw(Box::new(result.storage().clone()));
        Ok(())
    })
}

/// # Safety
/// The view and output pointer must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_flip_f32(
    view: *const FluxView,
    mask: u64,
    out: *mut *mut StorageHandle,
) -> i32 {
    boundary(|| {
        let out = unsafe { output(out) }?;
        let result = unsafe { descriptor(view) }?.flip_f32(mask)?;
        *out = Box::into_raw(Box::new(result.storage().clone()));
        Ok(())
    })
}

/// # Safety
/// The view and output pointer must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_safe_softmax_f32(
    view: *const FluxView,
    dim: i64,
    out: *mut *mut StorageHandle,
) -> i32 {
    boundary(|| {
        let out = unsafe { output(out) }?;
        let result = unsafe { descriptor(view) }?.softmax_rows_f32(dim, true)?;
        *out = Box::into_raw(Box::new(result.storage().clone()));
        Ok(())
    })
}

/// # Safety
/// The view and output pointer must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_softmax_f32(
    view: *const FluxView,
    dim: i64,
    out: *mut *mut StorageHandle,
) -> i32 {
    boundary(|| {
        let out = unsafe { output(out) }?;
        let result = unsafe { descriptor(view) }?.softmax_f32(dim)?;
        *out = Box::into_raw(Box::new(result.storage().clone()));
        Ok(())
    })
}

/// # Safety
/// The input view must be valid and `out` must point to a writable storage pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_gelu_f32(
    view: *const FluxView,
    approximate_tanh: u32,
    out: *mut *mut StorageHandle,
) -> i32 {
    boundary(|| {
        let out = unsafe { output(out) }?;
        let result = unsafe { descriptor(view) }?.gelu_f32(approximate_tanh != 0)?;
        *out = Box::into_raw(Box::new(result.storage().clone()));
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn flux_device_available() -> i32 {
    boundary(|| {
        if flux_device_initialized() != 0 {
            Ok(())
        } else {
            Gpu::probe()
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn flux_device_initialized() -> i32 {
    i32::from(DEVICE.lock().is_ok_and(|device| device.is_some()))
}

#[unsafe(no_mangle)]
pub extern "C" fn flux_device_synchronize() -> i32 {
    boundary(|| device()?.synchronize())
}

/// # Safety
/// `out` must reference a writable FluxStats structure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_device_stats(out: *mut FluxStats) -> i32 {
    boundary(|| {
        let out = unsafe { output(out) }?;
        let device = device()?;
        let storage = device.storage_stats();
        let stats = device.stats();
        *out = FluxStats {
            allocated_bytes: storage.allocated_bytes,
            reserved_bytes: storage.reserved_bytes,
            dispatches: stats.dispatches,
            submissions: stats.submissions,
        };
        Ok(())
    })
}
/// # Safety
/// Input views must be live. Supply a saved mask for backward or a writable mask output.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_dropout_f32(
    input: *const FluxView,
    saved: *const FluxView,
    scale: f32,
    threshold: u32,
    seed: u64,
    call: u64,
    out: *mut *mut StorageHandle,
    mask: *mut *mut StorageHandle,
) -> i32 {
    boundary(|| {
        let out = unsafe { output(out) }?;
        let input = unsafe { descriptor(input) }?;
        let saved = if saved.is_null() {
            None
        } else {
            Some(unsafe { descriptor(saved) }?)
        };
        let (y, bits) = input.dropout_f32(saved.as_ref(), scale, threshold, seed, call)?;
        if saved.is_none() {
            *unsafe { output(mask) }? = Box::into_raw(Box::new(bits.storage().clone()));
        }
        *out = Box::into_raw(Box::new(y.storage().clone()));
        Ok(())
    })
}
/// # Safety
/// All views must be live. Output pointers must be writable and distinct.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_attention_f32(
    q: *const FluxView,
    k: *const FluxView,
    v: *const FluxView,
    scale: f32,
    causal: u32,
    out: *mut *mut StorageHandle,
    prob: *mut *mut StorageHandle,
) -> i32 {
    boundary(|| {
        let out = unsafe { output(out) }?;
        let (y, p) = unsafe { descriptor(q) }?.attention_f32(
            &unsafe { descriptor(k) }?,
            &unsafe { descriptor(v) }?,
            scale,
            causal != 0,
            !prob.is_null(),
        )?;
        if let Some(p) = p {
            *unsafe { output(prob) }? = Box::into_raw(Box::new(p));
        }
        *out = Box::into_raw(Box::new(y));
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn flux_attention_training_available() -> i32 {
    boundary(|| {
        let gpu = device()?;
        let limits = &gpu.capabilities().limits;
        if limits.max_storage_buffers_per_shader_stage < 5 || limits.max_bindings_per_bind_group < 5
        {
            return Err(invalid("attention training requires five storage buffers"));
        }
        Ok(())
    })
}

/// # Safety
/// Supply three forward views or six backward views, plus two or three distinct output slots.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_attention_compact(
    views: *const FluxView,
    scale: f32,
    causal: u32,
    backward: u32,
    out: *mut *mut StorageHandle,
) -> i32 {
    boundary(|| {
        let gpu = device()?;
        let limits = &gpu.capabilities().limits;
        if limits.max_storage_buffers_per_shader_stage < 8 || limits.max_bindings_per_bind_group < 8
        {
            unsafe {
                *output(out)? = std::ptr::null_mut();
            }
            return Ok(());
        }
        if views.is_null() || out.is_null() {
            return Err(invalid("missing attention arguments"));
        }
        let view = |i| unsafe { descriptor(views.add(i)) };
        let q = view(0)?;
        let results = if backward != 0 {
            q.attention_vjp_f32(
                [&view(1)?, &view(2)?, &view(3)?, &view(4)?, &view(5)?],
                scale,
                causal != 0,
            )?
            .to_vec()
        } else {
            let (y, s) = q.attention_compact_f32(&view(1)?, &view(2)?, scale, causal != 0)?;
            vec![y, s]
        };
        for (i, result) in results.into_iter().enumerate() {
            unsafe {
                *out.add(i) = Box::into_raw(Box::new(result));
            }
        }
        Ok(())
    })
}

/// # Safety
/// Both views must be live and out must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_index_select_f32(
    input: *const FluxView,
    index: *const FluxView,
    axis: usize,
    verified: u32,
    out: *mut *mut StorageHandle,
) -> i32 {
    boundary(|| {
        let out = unsafe { output(out) }?;
        let result = unsafe { descriptor(input) }?.index_select_f32(
            axis,
            &unsafe { descriptor(index) }?,
            verified != 0,
        )?;
        *out = Box::into_raw(Box::new(result));
        Ok(())
    })
}

/// # Safety
/// Both views must be live and out must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_scatter_rows_f32(
    input: *const FluxView,
    index: *const FluxView,
    rows: usize,
    padding: i64,
    by_freq: u32,
    verified: u32,
    out: *mut *mut StorageHandle,
) -> i32 {
    boundary(|| {
        let out = unsafe { output(out) }?;
        let skip = if padding == -1 {
            None
        } else {
            Some(usize::try_from(padding).map_err(|_| invalid("invalid padding row"))?)
        };
        let result = unsafe { descriptor(input) }?.scatter_rows_f32(
            &unsafe { descriptor(index) }?,
            rows,
            skip,
            by_freq != 0,
            verified != 0,
        )?;
        *out = Box::into_raw(Box::new(result));
        Ok(())
    })
}

/// # Safety
/// All views must be live and output slots writable. Null grad selects forward.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_nll_f32(
    input: *const FluxView,
    target: *const FluxView,
    weight: *const FluxView,
    grad: *const FluxView,
    total: *const FluxView,
    ignore: i64,
    reduction: u32,
    verified: u32,
    out: *mut *mut StorageHandle,
    sum: *mut *mut StorageHandle,
) -> i32 {
    boundary(|| {
        let out = unsafe { output(out) }?;
        let weight = if weight.is_null() {
            None
        } else {
            Some(unsafe { descriptor(weight) }?)
        };
        let back = if grad.is_null() {
            None
        } else {
            Some((unsafe { descriptor(grad) }?, unsafe { descriptor(total) }?))
        };
        let (y, s) = unsafe { descriptor(input) }?.row_nll_f32(
            &unsafe { descriptor(target) }?,
            weight.as_ref(),
            ignore,
            reduction,
            verified != 0,
            back.as_ref().map(|(g, t)| (g, t)),
        )?;
        if let Some(s) = s {
            *unsafe { output(sum) }? = Box::into_raw(Box::new(s));
        }
        *out = Box::into_raw(Box::new(y));
        Ok(())
    })
}

/// # Safety
/// Input and optional upstream gradient must be live. Out must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_log_softmax_f32(
    input: *const FluxView,
    grad: *const FluxView,
    dim: i64,
    out: *mut *mut StorageHandle,
) -> i32 {
    boundary(|| {
        let out = unsafe { output(out) }?;
        let x = unsafe { descriptor(input) }?;
        let y = if grad.is_null() {
            x.normalize_rows_f32(dim, false, true)?.storage().clone()
        } else {
            x.softmax_gradient_f32(&unsafe { descriptor(grad) }?, true)?
        };
        *out = Box::into_raw(Box::new(y));
        Ok(())
    })
}

/// # Safety
/// Supply count live descriptors and one writable output slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_cat(
    views: *const FluxView,
    count: usize,
    axis: usize,
    out: *mut *mut StorageHandle,
) -> i32 {
    boundary(|| {
        let out = unsafe { output(out) }?;
        if views.is_null() {
            return Err(invalid("missing cat arguments"));
        }
        let inputs = (0..count)
            .map(|i| unsafe { descriptor(views.add(i)) })
            .collect::<Result<Vec<_>>>()?;
        let y = TensorDesc::concatenate(&inputs, axis)?;
        *out = Box::into_raw(Box::new(y.storage().clone()));
        Ok(())
    })
}

/// # Safety
/// Views must be live. Null rhs selects the scalar overload. Out must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_compare(
    a: *const FluxView,
    b: *const FluxView,
    predicate: u32,
    scalar: u64,
    out: *mut *mut StorageHandle,
) -> i32 {
    boundary(|| {
        let out = unsafe { output(out) }?;
        let b = if b.is_null() {
            None
        } else {
            Some(unsafe { descriptor(b) }?)
        };
        let result = unsafe { descriptor(a) }?.compare_mask(b.as_ref(), predicate, scalar)?;
        *out = Box::into_raw(Box::new(result));
        Ok(())
    })
}

/// # Safety
/// Views must be live. Null yes selects the scalar overload. Out must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flux_where(
    mask: *const FluxView,
    yes: *const FluxView,
    no: *const FluxView,
    scalar: f32,
    out: *mut *mut StorageHandle,
) -> i32 {
    boundary(|| {
        let out = unsafe { output(out) }?;
        let yes = if yes.is_null() {
            None
        } else {
            Some(unsafe { descriptor(yes) }?)
        };
        let result = unsafe { descriptor(mask) }?.where_f32(
            yes.as_ref(),
            &unsafe { descriptor(no) }?,
            scalar,
        )?;
        *out = Box::into_raw(Box::new(result));
        Ok(())
    })
}
