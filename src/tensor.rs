use std::sync::Arc;
use std::{fmt::Write, ops::Range};

use crate::{Buffer, Error, Expr, Gpu, Profile, Result};

/// Storage encodings. An encoding can be copied without enabling its arithmetic feature.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    BF16,
    I32,
    I64,
    U32,
    U8,
    Bool,
}

impl DType {
    pub const fn bytes(self) -> usize {
        match self {
            Self::U8 | Self::Bool => 1,
            Self::F16 | Self::BF16 => 2,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::I64 => 8,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryFormat {
    Contiguous,
    /// NCHW or NCDHW logical shape with the channel axis stored innermost.
    ChannelsLast,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpdateOp {
    Scale,
    Shift,
    Lerp,
    AddMul,
    AddDiv,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
}

impl BinaryOp {
    fn shader_code(self) -> u32 {
        match self {
            Self::Add => 0,
            Self::Sub => 1,
            Self::Mul => 2,
            Self::Div => 3,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    Relu,
    Sigmoid,
    Exp,
    Log,
    Sqrt,
    Sin,
    Cos,
    Silu,
    Tanh,
    Neg,
    Abs,
    Rsqrt,
}

/// Shared Vulkan storage with a logical byte length independent of tensor views.
#[derive(Clone)]
pub struct StorageHandle(Arc<Buffer<u8>>);

impl StorageHandle {
    /// Share a legacy Buffer allocation as byte storage without transferring any data.
    pub fn from_buffer<T: bytemuck::Pod>(buffer: &Buffer<T>) -> Result<Self> {
        Ok(Self(Arc::new(buffer.reinterpret(buffer.bytes as usize)?)))
    }

    pub fn len_bytes(&self) -> usize {
        self.0.len()
    }

    pub fn device(&self) -> &Gpu {
        self.0.gpu()
    }

    pub fn shares_allocation(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
            || matches!((&self.0.raw, &other.0.raw), (Some(a), Some(b)) if Arc::ptr_eq(a, b))
    }

    /// Copy the logical contents into the start of a larger allocation on the same device.
    pub fn copy_prefix_into(&self, dest: &Self) -> Result<()> {
        self.device().same(dest.device(), "storage destination")?;
        if self.len_bytes() > dest.len_bytes() {
            return Err(argument("source storage exceeds destination"));
        }
        if !self.shares_allocation(dest)
            && let (Some(source), Some(target)) = (&self.0.raw, &dest.0.raw)
        {
            let gpu = self.device();
            let mut recorder = gpu.recorder(0, 0)?;
            recorder.copy(source.raw(), target.raw(), self.0.bytes);
            recorder.storage.extend([source.clone(), target.clone()]);
            gpu.submit_recorded(recorder, 0)?;
        }
        Ok(())
    }

    /// Replace the logical byte contents with an explicit host upload.
    pub fn write_bytes(&self, bytes: &[u8]) -> Result<()> {
        if bytes.len() != self.len_bytes() {
            return Err(argument("upload size does not match tensor storage"));
        }
        self.device().upload_into(&self.0, bytes)
    }

    /// Explicitly download the entire storage allocation's logical bytes.
    pub fn read_bytes(&self) -> Result<Vec<u8>> {
        self.0.read()
    }
}

impl Gpu {
    pub fn upload_storage(&self, bytes: &[u8]) -> Result<StorageHandle> {
        Ok(StorageHandle(Arc::new(self.upload(bytes)?)))
    }

    pub fn zeroed_storage(&self, len_bytes: usize) -> Result<StorageHandle> {
        Ok(StorageHandle(Arc::new(self.alloc(len_bytes)?)))
    }
}

/// Checked tensor metadata. Strides and storage offsets are in elements of the tensor dtype.
/// Tensor metadata may describe overlapping elements, including stride-zero broadcast views.
#[derive(Clone)]
pub struct TensorDesc {
    storage: StorageHandle,
    shape: Vec<usize>,
    strides: Vec<usize>,
    storage_offset: usize,
    dtype: DType,
    numel: usize,
    byte_span: Range<usize>,
}

impl TensorDesc {
    pub fn new(
        storage: StorageHandle,
        shape: Vec<usize>,
        strides: Vec<usize>,
        storage_offset: usize,
        dtype: DType,
    ) -> Result<Self> {
        if shape.len() != strides.len() {
            return Err(argument("tensor shape and strides must have the same rank"));
        }
        let numel = element_count(&shape)?;
        let start = storage_offset
            .checked_mul(dtype.bytes())
            .ok_or_else(overflow)?;
        let end = if numel == 0 {
            start
        } else {
            let last = shape
                .iter()
                .zip(&strides)
                .try_fold(storage_offset, |offset, (&size, &stride)| {
                    (size - 1).checked_mul(stride)?.checked_add(offset)
                })
                .ok_or_else(overflow)?;
            let end = last
                .checked_add(1)
                .and_then(|elements| elements.checked_mul(dtype.bytes()))
                .ok_or_else(overflow)?;
            if end > storage.len_bytes() {
                return Err(argument("tensor addresses exceed storage bounds"));
            }
            end
        };
        Ok(Self {
            storage,
            shape,
            strides,
            storage_offset,
            dtype,
            numel,
            byte_span: start..end,
        })
    }

    pub fn with_format(
        storage: StorageHandle,
        shape: Vec<usize>,
        dtype: DType,
        format: MemoryFormat,
    ) -> Result<Self> {
        let strides = dense_strides(&shape, format)?;
        Self::new(storage, shape, strides, 0, dtype)
    }

    pub fn storage(&self) -> &StorageHandle {
        &self.storage
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }
    pub fn storage_offset(&self) -> usize {
        self.storage_offset
    }
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn device(&self) -> &Gpu {
        self.storage.device()
    }
    pub fn numel(&self) -> usize {
        self.numel
    }

    /// Test whether byte spans on the same allocation intersect.
    /// Gaps in strided views can give conservative positives.
    pub fn may_overlap(&self, other: &Self) -> bool {
        !self.byte_span.is_empty()
            && !other.byte_span.is_empty()
            && self.storage.shares_allocation(&other.storage)
            && self.byte_span.start < other.byte_span.end
            && other.byte_span.start < self.byte_span.end
    }

    pub fn is_contiguous(&self, format: MemoryFormat) -> bool {
        let Ok(expected) = dense_strides(&self.shape, format) else {
            return false;
        };
        (self.numel == 0 && format == MemoryFormat::Contiguous)
            || self
                .shape
                .iter()
                .zip(&self.strides)
                .zip(expected)
                .all(|((&size, &actual), stride)| size == 1 || actual == stride)
    }

    pub fn as_strided(
        &self,
        shape: Vec<usize>,
        strides: Vec<usize>,
        storage_offset: usize,
    ) -> Result<Self> {
        Self::new(
            self.storage.clone(),
            shape,
            strides,
            storage_offset,
            self.dtype,
        )
    }

    pub fn permute(&self, axes: &[usize]) -> Result<Self> {
        if axes.len() != self.shape.len() {
            return Err(argument("permutation must contain every tensor axis"));
        }
        let mut seen = vec![false; axes.len()];
        let mut shape = Vec::with_capacity(axes.len());
        let mut strides = Vec::with_capacity(axes.len());
        for &axis in axes {
            let Some(seen) = seen.get_mut(axis) else {
                return Err(argument("permutation axis is out of range"));
            };
            if std::mem::replace(seen, true) {
                return Err(argument("permutation repeats an axis"));
            }
            shape.push(self.shape[axis]);
            strides.push(self.strides[axis]);
        }
        self.as_strided(shape, strides, self.storage_offset)
    }

    pub fn transpose(&self, first: usize, second: usize) -> Result<Self> {
        let mut axes: Vec<_> = (0..self.shape.len()).collect();
        if first >= axes.len() || second >= axes.len() {
            return Err(argument("transpose axis is out of range"));
        }
        axes.swap(first, second);
        self.permute(&axes)
    }

    /// Create a positive-step slice using a half-open range.
    pub fn slice(&self, axis: usize, range: Range<usize>, step: usize) -> Result<Self> {
        let Some(&size) = self.shape.get(axis) else {
            return Err(argument("slice axis is out of range"));
        };
        if step == 0 || range.start > range.end || range.end > size {
            return Err(argument("invalid tensor slice range or step"));
        }
        let mut shape = self.shape.clone();
        let mut strides = self.strides.clone();
        shape[axis] = range.len().div_ceil(step);
        strides[axis] = strides[axis].checked_mul(step).ok_or_else(overflow)?;
        self.as_strided(shape, strides, self.offset_at(axis, range.start)?)
    }

    pub fn narrow(&self, axis: usize, start: usize, len: usize) -> Result<Self> {
        self.slice(axis, start..start.checked_add(len).ok_or_else(overflow)?, 1)
    }

    pub fn select(&self, axis: usize, index: usize) -> Result<Self> {
        if self.shape.get(axis).is_none_or(|&size| index >= size) {
            return Err(argument("select axis or index is out of range"));
        }
        let mut shape = self.shape.clone();
        let mut strides = self.strides.clone();
        shape.remove(axis);
        strides.remove(axis);
        self.as_strided(shape, strides, self.offset_at(axis, index)?)
    }

    /// Broadcast into a right-aligned shape. New or expanded axes have stride zero.
    pub fn expand(&self, shape: Vec<usize>) -> Result<Self> {
        let leading = shape
            .len()
            .checked_sub(self.shape.len())
            .ok_or_else(|| argument("cannot expand to a lower rank"))?;
        let mut strides = vec![0; leading];
        for ((&size, &stride), &target) in
            self.shape.iter().zip(&self.strides).zip(&shape[leading..])
        {
            if size == target {
                strides.push(stride);
            } else if size == 1 {
                strides.push(0);
            } else {
                return Err(argument("incompatible broadcast dimensions"));
            }
        }
        self.as_strided(shape, strides, self.storage_offset)
    }

    /// Reshape by sharing storage, if the new shape is compatible with the original strides.
    pub fn view(&self, shape: Vec<usize>) -> Result<Self> {
        self.check_reshape_count(&shape)?;
        let strides = self
            .view_strides(&shape)
            .ok_or_else(|| argument("shape requires a contiguous tensor copy"))?;
        self.as_strided(shape, strides, self.storage_offset)
    }

    /// Reshape, copying to contiguous Vulkan storage only when needed.
    pub fn reshape(&self, shape: Vec<usize>) -> Result<Self> {
        self.check_reshape_count(&shape)?;
        if let Some(strides) = self.view_strides(&shape) {
            return self.as_strided(shape, strides, self.storage_offset);
        }
        self.contiguous()?.view(shape)
    }

    /// Return a row-major tensor, recording a Vulkan copy for non-contiguous views.
    pub fn contiguous(&self) -> Result<Self> {
        if self.is_contiguous(MemoryFormat::Contiguous) {
            return Ok(self.clone());
        }
        self.materialize()
    }

    /// Explicitly download logical bytes in row-major order.
    pub fn read_bytes(&self) -> Result<Vec<u8>> {
        if self.numel == 0 {
            return Ok(Vec::new());
        }
        self.packed()?.storage.read_bytes()
    }

    /// Record a device-to-device copy to a full-size, contiguous storage destination.
    pub fn copy_to_storage(&self, storage: &StorageHandle) -> Result<()> {
        self.device().same(storage.device(), "tensor destination")?;
        if self.numel.checked_mul(self.dtype.bytes()) != Some(storage.len_bytes()) {
            return Err(argument("copy size does not match destination storage"));
        }
        if self.numel == 0 {
            return Ok(());
        }
        let packed = self.packed()?;
        if packed.storage.shares_allocation(storage) {
            return Ok(());
        }
        self.device().copy_into(&packed.storage.0, &storage.0)
    }

    /// Convert between FP16 and FP32 on device. One lane owns a whole packed word.
    pub fn cast_float_into(&self, dst: &Self) -> Result<()> {
        let gpu = self.device();
        gpu.same(dst.device(), "cast destination")?;
        if self.shape != dst.shape || !dst.is_packed() {
            return Err(argument(
                "float cast requires matching shapes and contiguous destination",
            ));
        }
        let body = match (self.dtype, dst.dtype) {
            (DType::F32, DType::F16) => {
                r#"
                @group(0) @binding(0) var<storage,read> x:array<f32>;
                @group(0) @binding(1) var<storage,read_write> y:array<u32>;
                fn compute_at(i:u32) {
                    if i>=arrayLength(&y) { return; }
                    var pair=vec2<f32>(x[2u*i],0.0);
                    if 2u*i+1u<arrayLength(&x) {pair.y=x[2u*i+1u];}
                    y[i]=pack2x16float(pair);
                }"#
            }
            (DType::F16, DType::F32) => {
                r#"
                @group(0) @binding(0) var<storage,read> x:array<u32>;
                @group(0) @binding(1) var<storage,read_write> y:array<f32>;
                fn compute_at(i:u32) {
                    if i>=arrayLength(&x) {return;}
                    let pair=unpack2x16float(x[i]);
                    y[2u*i]=pair.x;
                    if 2u*i+1u<arrayLength(&y) {y[2u*i+1u]=pair.y;}
                }"#
            }
            _ => return Err(argument("expected FP16 to FP32 or FP32 to FP16")),
        };
        if self.numel == 0 {
            return Ok(());
        }
        if self.storage.shares_allocation(&dst.storage) {
            return Err(argument("cast destination aliases input"));
        }
        let src = self.packed()?;
        let input = src
            .storage
            .0
            .reinterpret::<u32>(src.storage.len_bytes().div_ceil(4))?;
        let out = dst
            .storage
            .0
            .reinterpret::<u32>(dst.storage.len_bytes().div_ceil(4))?;
        gpu.dispatch(&gpu.linear_kernel(body)?)
            .bind(0, &input)
            .bind(1, &out)
            .workgroups(gpu.linear_grid(self.numel.div_ceil(2))?)
            .submit()?;
        Ok(())
    }

    /// Copy FP32 gradients into nonoverlapping views or FP16 gradients into contiguous slices.
    pub fn copy_into_view_f32(&self, dst: &Self) -> Result<()> {
        let gpu = self.device();
        gpu.same(dst.device(), "view copy")?;
        if self.dtype == DType::F16 && dst.dtype == DType::F16 && self.shape == dst.shape {
            if self.numel == 0 {
                return Ok(());
            }
            if !dst.is_contiguous(MemoryFormat::Contiguous)
                || self.storage.shares_allocation(&dst.storage)
            {
                return Err(argument(
                    "half copy requires a distinct contiguous destination",
                ));
            }
            let packed = self.packed()?;
            let src = packed
                .storage
                .0
                .reinterpret::<u32>(packed.storage.len_bytes().div_ceil(4))?;
            let out = dst
                .storage
                .0
                .reinterpret::<u32>(dst.storage.len_bytes().div_ceil(4))?;
            // Each invocation owns a whole word, including both partial boundary words.
            let body = r#"
                var<push_constant> bounds:vec2<u32>;
                @group(0) @binding(0) var<storage,read> src:array<u32>;
                @group(0) @binding(1) var<storage,read_write> dst:array<u32>;
                fn compute_at(i:u32) {
                    let word = bounds.x/2u + i;
                    if word*2u >= bounds.y { return; }
                    var value = dst[word];
                    for(var lane=0u; lane<2u; lane++) {
                        let j = word*2u + lane;
                        if j>=bounds.x && j<bounds.y {
                            let k = j-bounds.x;
                            let bits = (src[k/2u] >> ((k%2u)*16u)) & 65535u;
                            let shift = lane*16u;
                            value = (value & ~(65535u << shift)) | (bits << shift);
                        }
                    }
                    dst[word] = value;
                }
            "#;
            let start = dst.storage_offset;
            let end = start.checked_add(self.numel).ok_or_else(overflow)?;
            gpu.dispatch(&gpu.linear_kernel(body)?)
                .bind(0, &src)
                .bind(1, &out)
                .push_words(&[gpu_index(start)?, gpu_index(end)?])
                .workgroups(gpu.linear_grid(end.div_ceil(2) - start / 2)?)
                .submit()?;
            return Ok(());
        }
        if self.shape != dst.shape || self.dtype != DType::F32 || dst.dtype != DType::F32 {
            return Err(argument("view copy requires matching FP32 tensors"));
        }
        if self.numel == 0 {
            return Ok(());
        }
        if self.storage.shares_allocation(&dst.storage) {
            return Err(argument("view copy requires distinct allocations"));
        }
        let mut axes: Vec<_> = dst
            .strides
            .iter()
            .copied()
            .zip(dst.shape.iter().copied())
            .filter(|&(_, n)| n > 1)
            .collect();
        axes.sort_unstable();
        let mut span = 1usize;
        for (stride, size) in axes {
            if stride < span {
                return Err(argument("overlapping view destination"));
            }
            span = span
                .checked_add(stride.checked_mul(size - 1).ok_or_else(overflow)?)
                .ok_or_else(overflow)?;
        }
        let src = self
            .storage
            .0
            .reinterpret::<u32>(self.storage.len_bytes() / 4)?;
        let out = dst
            .storage
            .0
            .reinterpret::<u32>(dst.storage.len_bytes() / 4)?;
        let body = format!(
            "@group(0) @binding(0) var<storage,read> src:array<u32>;
            @group(0) @binding(1) var<storage,read_write> dst:array<u32>;
            fn compute_at(i:u32) {{ if i<{}u {{ dst[{}]=src[{}]; }} }}",
            gpu_index(self.numel)?,
            dst.linear_offset()?,
            self.linear_offset()?
        );
        let kernel = gpu.linear_kernel(&body)?;
        gpu.dispatch(&kernel)
            .bind(0, &src)
            .bind(1, &out)
            .workgroups(gpu.linear_grid(self.numel)?)
            .submit()?;
        Ok(())
    }

    /// Enqueue FP32 scalar addition and return a contiguous tensor on the same device.
    pub fn add_scalar_f32(&self, value: f32) -> Result<Self> {
        self.binary_scalar_f32(value, BinaryOp::Add)
    }

    /// A coefficient is dynamic. Only the scalar expression and lane count specialize the pipeline.
    pub fn update_f32(&self, op: UpdateOp, coefficient: f32, inputs: &[Self]) -> Result<()> {
        let gpu = self.device();
        let (arity, expr) = match op {
            UpdateOp::Scale => (0, "x * c"),
            UpdateOp::Shift => (0, "x + c"),
            UpdateOp::Lerp => (
                1,
                "select(a - (a-x) * (Value(1.0)-c), x + (a-x)*c, abs(scale)<0.5)",
            ),
            UpdateOp::AddMul => (2, "x + (c * a) * b"),
            UpdateOp::AddDiv => (2, "x + (c * a) / b"),
        };
        if self.dtype != DType::F32 || !self.is_packed() || inputs.len() != arity {
            return Err(argument("invalid FP32 update destination or arity"));
        }
        for t in inputs {
            gpu.same(t.device(), "update operand")?;
            if t.dtype != DType::F32
                || t.shape != self.shape
                || !t.is_packed()
                || (self.numel != 0 && t.storage.shares_allocation(&self.storage))
            {
                return Err(argument(
                    "update requires packed FP32 inputs separate from destination",
                ));
            }
        }
        if self.numel == 0 {
            return Ok(());
        }
        let (ty, lanes) = if self.numel.is_multiple_of(4) {
            ("vec4<f32>", 4)
        } else {
            ("f32", 1)
        };
        let mut body = format!(
            "alias Value = {ty};
            var<push_constant> scale:f32;
            @group(0) @binding(0) var<storage,read_write> dst:array<Value>;"
        );
        let mut loads = String::new();
        for (i, name) in ["a", "b"].iter().take(arity).enumerate() {
            writeln!(
                body,
                "@group(0) @binding({}) var<storage,read> src_{name}:array<Value>;",
                i + 1
            )
            .unwrap();
            writeln!(loads, "let {name}=src_{name}[i];").unwrap();
        }
        writeln!(
            body,
            "fn compute_at(i:u32) {{
            if i>=arrayLength(&dst) {{return;}}
            let x=dst[i]; let c=Value(scale); {loads}
            dst[i]={expr};
        }}"
        )
        .unwrap();
        let kernel = gpu.linear_kernel(&body)?;
        let mut command = gpu
            .dispatch(&kernel)
            .push_f32(coefficient)
            .bind(0, &self.storage.0);
        for (i, t) in inputs.iter().enumerate() {
            command = command.bind(i as u32 + 1, &t.storage.0);
        }
        command
            .workgroups(gpu.linear_grid(self.numel / lanes)?)
            .submit()?;
        Ok(())
    }

    pub fn binary_scalar_f32(&self, value: f32, op: BinaryOp) -> Result<Self> {
        let input = self.packed_f32()?;
        if !input.is_empty() {
            let (ty, lanes) = if input.len().is_multiple_of(4) {
                ("vec4<f32>", 4)
            } else {
                ("f32", 1)
            };
            let gpu = self.device();
            let output: Buffer<f32> = gpu.allocate(input.len())?;
            let width = gpu.max_linear_width().min(128);
            let kernel = gpu.kernel_with(
                &format!(
                    "alias Value = {ty};\n{}",
                    include_str!("../shaders/tensor_scalar.wgsl")
                ),
                "main",
                &[
                    ("workgroup_width", width.into()),
                    ("operation", op.shader_code().into()),
                ],
            )?;
            gpu.dispatch(&kernel)
                .bind(0, &input)
                .bind(1, &output)
                .push_f32(value)
                .workgroups(gpu.grid((input.len() / lanes).div_ceil(width as usize))?)
                .submit()?;
            return Self::with_format(
                StorageHandle::from_buffer(&output)?,
                self.shape.clone(),
                DType::F32,
                MemoryFormat::Contiguous,
            );
        }
        let expression = binary_expression(Expr::from(&input), Expr::from(value), op);
        self.evaluate_f32(&expression, self.shape.clone())
    }

    /// Map pairs of packed half values with FP32 intermediates and one rounding on store.
    pub fn binary_f16(&self, other: &Self, op: BinaryOp, alpha: f32) -> Result<Self> {
        let gpu = self.device();
        gpu.same(other.device(), "right operand")?;
        if self.dtype != DType::F16
            || other.dtype != DType::F16
            || self.shape != other.shape
            || !self.is_packed()
            || !other.is_packed()
        {
            return Err(argument(
                "packed half map requires matching contiguous half tensors",
            ));
        }
        let words = self.numel.div_ceil(2);
        gpu_index(words)?;
        let output: Buffer<u16> = gpu.allocate(self.numel)?;
        let result = Self::with_format(
            StorageHandle::from_buffer(&output)?,
            self.shape.clone(),
            DType::F16,
            MemoryFormat::Contiguous,
        )?;
        if words == 0 {
            return Ok(result);
        }
        let expr = match op {
            BinaryOp::Add => "a + b * scale",
            BinaryOp::Sub => "a - b * scale",
            BinaryOp::Mul => "a * b",
            BinaryOp::Div => "a / b",
        };
        let body = format!(
            r#"
            var<push_constant> scale:f32;
            @group(0) @binding(0) var<storage,read> x:array<u32>;
            @group(0) @binding(1) var<storage,read> y:array<u32>;
            @group(0) @binding(2) var<storage,read_write> out_data:array<u32>;
            fn compute_at(i:u32) {{
                if i>=arrayLength(&out_data) {{ return; }}
                let a = unpack2x16float(x[i]);
                let b = unpack2x16float(y[i]);
                out_data[i] = pack2x16float({expr});
            }}
        "#
        );
        let left = self.storage.0.reinterpret::<u32>(words)?;
        let right = other.storage.0.reinterpret::<u32>(words)?;
        let out = result.storage.0.reinterpret::<u32>(words)?;
        let kernel = gpu.linear_kernel(&body)?;
        let command = gpu
            .dispatch(&kernel)
            .bind(0, &left)
            .bind(1, &right)
            .bind(2, &out);
        let command = if matches!(op, BinaryOp::Add | BinaryOp::Sub) {
            command.push_f32(alpha)
        } else {
            command
        };
        command.workgroups(gpu.linear_grid(words)?).submit()?;
        Ok(result)
    }

    /// Apply a binary operator with right-aligned broadcasting.
    pub fn binary_f32(&self, other: &Self, op: BinaryOp, alpha: f32) -> Result<Self> {
        self.device().same(other.device(), "right operand")?;
        if self.dtype != DType::F32 || other.dtype != DType::F32 {
            return Err(argument("binary operator requires FP32"));
        }
        let shape = broadcast_shape(&self.shape, &other.shape)?;
        if self.shape != other.shape || !self.is_packed() || !other.is_packed() {
            return self.binary_strided(other, op, alpha, shape);
        }
        let left = self.packed_f32()?;
        let right = other.packed_f32()?;
        let mut rhs = Expr::from(&right);
        if matches!(op, BinaryOp::Add | BinaryOp::Sub) && alpha != 1.0 {
            rhs = rhs * alpha;
        }
        self.evaluate_f32(&binary_expression(Expr::from(&left), rhs, op), shape)
    }

    fn binary_strided(
        &self,
        other: &Self,
        op: BinaryOp,
        alpha: f32,
        shape: Vec<usize>,
    ) -> Result<Self> {
        let gpu = self.device();
        let len = element_count(&shape)?;
        let result: Buffer<f32> = gpu.allocate(len)?;
        if len != 0 {
            let left = self.expand(shape.clone())?;
            let right = other.expand(shape.clone())?;
            let left_buffer = left
                .storage
                .0
                .reinterpret::<f32>(left.storage.len_bytes() / 4)?;
            let right_buffer = right
                .storage
                .0
                .reinterpret::<f32>(right.storage.len_bytes() / 4)?;
            let a = left.linear_offset()?;
            let b = right.linear_offset()?;
            let symbol = match op {
                BinaryOp::Add => "+",
                BinaryOp::Sub => "-",
                BinaryOp::Mul => "*",
                BinaryOp::Div => "/",
            };
            let rhs = if matches!(op, BinaryOp::Add | BinaryOp::Sub) && alpha != 1.0 {
                format!("(b[{b}] * bitcast<f32>(0x{:08x}u))", alpha.to_bits())
            } else {
                format!("b[{b}]")
            };
            let body = format!(
                "@group(0) @binding(0) var<storage, read> a: array<f32>;
                 @group(0) @binding(1) var<storage, read> b: array<f32>;
                 @group(0) @binding(2) var<storage, read_write> out: array<f32>;
                 fn compute_at(i: u32) {{
                     if i < arrayLength(&out) {{
                         out[i] = a[{a}] {symbol} {rhs};
                     }}
                 }}"
            );
            let kernel = gpu.linear_kernel(&body)?;
            gpu.dispatch(&kernel)
                .bind(0, &left_buffer)
                .bind(1, &right_buffer)
                .bind(2, &result)
                .workgroups(gpu.linear_grid(len)?)
                .submit()?;
        }
        Self::with_format(
            StorageHandle::from_buffer(&result)?,
            shape,
            DType::F32,
            MemoryFormat::Contiguous,
        )
    }

    fn linear_offset(&self) -> Result<String> {
        let mut terms = format!("{}u", gpu_index(self.storage_offset)?);
        let mut divisor = 1u32;
        for (&size, &stride) in self.shape.iter().zip(&self.strides).rev() {
            let size = gpu_index(size)?;
            if size > 1 && stride != 0 {
                let stride = gpu_index(stride)?;
                write!(terms, " + ((i / {divisor}u) % {size}u) * {stride}u").unwrap();
            }
            divisor = divisor.checked_mul(size).ok_or_else(overflow)?;
        }
        Ok(terms)
    }

    pub fn unary_f32(&self, op: UnaryOp) -> Result<Self> {
        let input = self.packed_f32()?;
        let input = Expr::from(&input);
        let expression = match op {
            UnaryOp::Relu => input.relu(),
            UnaryOp::Sigmoid => input.sigmoid(),
            UnaryOp::Exp => input.exp(),
            UnaryOp::Log => input.log(),
            UnaryOp::Sqrt => input.sqrt(),
            UnaryOp::Sin => input.sin(),
            UnaryOp::Cos => input.cos(),
            UnaryOp::Silu => input.clone() * input.sigmoid(),
            UnaryOp::Tanh => input.tanh(),
            UnaryOp::Neg => input * -1.0,
            UnaryOp::Abs => input.abs(),
            UnaryOp::Rsqrt => 1.0f32 / input.sqrt(),
        };
        self.evaluate_f32(&expression, self.shape.clone())
    }

    /// SiLU saves the input; sigmoid and tanh save the forward output.
    pub fn activation_backward_f32(&self, saved: &Self, op: UnaryOp) -> Result<Self> {
        let (g, x) = self.gradient_inputs(saved)?;
        let grad = match op {
            UnaryOp::Silu => {
                let s = x.clone().sigmoid();
                g * s.clone() * (1.0f32 + x * (1.0f32 - s))
            }
            UnaryOp::Sigmoid => g * (1.0f32 - x.clone()) * x,
            UnaryOp::Tanh => g * (1.0f32 - x.square()),
            _ => return Err(argument("unsupported activation backward")),
        };
        self.evaluate_f32(&grad, self.shape.clone())
    }

    fn evaluate_f32(&self, expression: &Expr, shape: Vec<usize>) -> Result<Self> {
        let result = self.device().eval(expression)?;
        Self::with_format(
            StorageHandle::from_buffer(&result)?,
            shape,
            DType::F32,
            MemoryFormat::Contiguous,
        )
    }

    fn packed_f32(&self) -> Result<Buffer<f32>> {
        if self.dtype != DType::F32 {
            return Err(argument("operator requires FP32"));
        }
        self.packed()?.storage.0.reinterpret(self.numel)
    }

    /// Reduce the dimensions selected by a bit mask. The result drops these axes.
    pub fn reduce_axes_f32(&self, mask: u64, mean: bool) -> Result<Self> {
        let rank = self.shape.len();
        if rank > 64 || mask == 0 || (rank < 64 && mask >> rank != 0) || self.dtype != DType::F32 {
            return Err(argument("invalid FP32 reduction mask or dtype"));
        }
        let reduced = |axis: usize| mask & (1u64 << axis) != 0;
        let shape: Vec<_> = self
            .shape
            .iter()
            .enumerate()
            .filter_map(|(i, &n)| (!reduced(i)).then_some(n))
            .collect();
        if shape.is_empty() {
            return if mean {
                self.mean_f32()
            } else {
                self.sum_f32()
            };
        }
        let rows = element_count(&shape)?;
        let gpu = self.device();
        let result: Buffer<f32> = gpu.allocate(rows)?;
        let output = Self::with_format(
            StorageHandle::from_buffer(&result)?,
            shape,
            DType::F32,
            MemoryFormat::Contiguous,
        )?;
        if rows != 0 && self.numel == 0 {
            output.fill_f32(if mean { f32::NAN } else { 0.0 })?;
        }
        if self.numel != 0 {
            gpu_index(self.numel)?;
            let input = self
                .storage
                .0
                .reinterpret::<f32>(self.storage.len_bytes() / 4)?;
            let count = gpu_index(self.numel / rows)?;
            let mut params = vec![count, gpu_index(self.storage_offset)?];
            let mut terms = String::from("var pos = layout_data[1]; var r = row; var t = k;");
            // Only rank and the axis partition affect generated addressing instructions.
            let mut remaining = [output.shape.len(), rank - output.shape.len()];
            for axis in (0..rank).rev() {
                let index = usize::from(reduced(axis));
                let coord = ["r", "t"][index];
                let slot = params.len();
                params.push(gpu_index(self.shape[axis])?);
                params.push(if self.shape[axis] == 1 {
                    0
                } else {
                    gpu_index(self.strides[axis])?
                });
                remaining[index] -= 1;
                if remaining[index] == 0 {
                    write!(terms, "pos += {coord} * layout_data[{}];", slot + 1).unwrap();
                } else {
                    write!(
                        terms,
                        "pos += ({coord} % layout_data[{slot}]) * layout_data[{}]; {coord} /= layout_data[{slot}];",
                        slot + 1
                    )
                    .unwrap();
                }
            }
            let metadata = if params.len() <= 32 {
                format!(
                    "var<push_constant> layout_data:array<u32,{}>;",
                    params.len()
                )
            } else {
                "@group(0) @binding(2) var<storage,read> layout_data:array<u32>;".into()
            };
            let width = 1u32 << gpu.max_linear_width().min(256).ilog2();
            // Interleave adjacent output elements when the reduced axis is strided.
            let inner_stride = |reduce: bool| {
                (0..rank)
                    .rev()
                    .find(|&i| reduced(i) == reduce && self.shape[i] > 1)
                    .map(|i| self.strides[i])
            };
            let interleave =
                rows >= 16 && inner_stride(false) == Some(1) && inner_stride(true) != Some(1);
            let limit = if interleave {
                (width / 16).max(1)
            } else {
                width
            };
            let lanes = count.min(limit).next_power_of_two();
            let source = format!(
                "{metadata}
                const width = {width}u; const lanes = {lanes}u;
                const interleave = {interleave}; const average = {mean};
                fn offset(row:u32,k:u32)->u32 {{ {terms} return pos; }}
                {}",
                include_str!("../shaders/reduce_axes.wgsl")
            );
            let kernel = gpu.kernel_with(&source, "main", &[])?;
            let command = gpu.dispatch(&kernel).bind(0, &input).bind(1, &result);
            let command = if params.len() <= 32 {
                command.push_words(&params)
            } else {
                command.bind(2, &gpu.upload(&params)?)
            };
            command
                .workgroups(gpu.grid(rows.div_ceil((width / lanes) as usize))?)
                .submit()?;
        }
        Ok(output)
    }

    /// Inclusive scan over a single logical axis.
    pub fn cumsum_f32(&self, axis: usize) -> Result<Self> {
        if axis >= self.shape.len().max(1) {
            return Err(argument("invalid scan axis"));
        }
        let input = self.packed_f32()?;
        let (cols, inner) = if self.shape.is_empty() || self.numel == 0 {
            (1, 1)
        } else {
            (self.shape[axis], element_count(&self.shape[axis + 1..])?)
        };
        let out = self.device().segmented_scan(&input, cols, inner)?;
        Self::with_format(
            StorageHandle::from_buffer(&out)?,
            self.shape.clone(),
            DType::F32,
            MemoryFormat::Contiguous,
        )
    }

    /// Reverse selected dimensions, including the adjoint of an inclusive scan.
    pub fn flip_f32(&self, mask: u64) -> Result<Self> {
        let gpu = self.device();
        let rank = self.shape.len();
        if rank > 64 || (rank < 64 && mask >> rank != 0) {
            return Err(argument("invalid flip axes"));
        }
        let mut input = self.packed_f32()?;
        if input.is_empty() || mask == 0 {
            return self.materialize();
        }
        let kernel = gpu.linear_kernel(
            "@group(0) @binding(0) var<storage,read> x:array<u32>;
            @group(0) @binding(1) var<storage,read_write> y:array<u32>;
            var<push_constant> p:vec2<u32>;
            fn compute_at(i:u32) {
                if i>=arrayLength(&y) {return;}
                let d=(i/p.y)%p.x;
                y[i]=x[i-d*p.y+(p.x-1u-d)*p.y];
            }",
        )?;
        let grid = gpu.linear_grid(self.numel)?;
        let mut batch = gpu.batch();
        for axis in 0..rank {
            if mask & (1u64 << axis) == 0 {
                continue;
            }
            let out = gpu.allocate(self.numel)?;
            let inner = element_count(&self.shape[axis + 1..])?;
            batch = batch.push(
                gpu.dispatch(&kernel)
                    .bind(0, &input)
                    .bind(1, &out)
                    .push_words(&[gpu_index(self.shape[axis])?, gpu_index(inner)?])
                    .workgroups(grid),
            );
            input = out;
        }
        batch.submit()?;
        Self::with_format(
            StorageHandle::from_buffer(&input)?,
            self.shape.clone(),
            DType::F32,
            MemoryFormat::Contiguous,
        )
    }

    /// Sum all FP32 elements into a scalar on the same device.
    pub fn sum_f32(&self) -> Result<Self> {
        self.reduce_f32(Gpu::sum)
    }

    /// Average all FP32 elements into a scalar on the same device.
    pub fn mean_f32(&self) -> Result<Self> {
        self.reduce_f32(|gpu, input| {
            if input.is_empty() {
                gpu.upload(&[f32::NAN])
            } else {
                gpu.mean(input)
            }
        })
    }

    fn reduce_f32(
        &self,
        reduce: impl FnOnce(&Gpu, &Buffer<f32>) -> Result<Buffer<f32>>,
    ) -> Result<Self> {
        let input = self.packed_f32()?;
        let result = reduce(self.device(), &input)?;
        Self::with_format(
            StorageHandle::from_buffer(&result)?,
            vec![],
            DType::F32,
            MemoryFormat::Contiguous,
        )
    }

    /// FP16 storage with FP32 accumulation. Two or three logical dimensions,
    /// with optional broadcast affine output on rank-two products.
    pub fn gemm_f16(
        &self,
        right: &Self,
        bias: Option<&Self>,
        alpha: f32,
        beta: f32,
    ) -> Result<Self> {
        let gpu = self.device();
        gpu.same(right.device(), "FP16 right matrix")?;
        if !gpu.0.core.storage16 || self.dtype != DType::F16 || right.dtype != DType::F16 {
            return Err(argument(
                "FP16 GEMM requires half inputs and storageBuffer16BitAccess",
            ));
        }
        let (batch, m, k, n, shape) = match (self.shape.as_slice(), right.shape.as_slice()) {
            ([m, k], [j, n]) if k == j => (1, *m, *k, *n, vec![*m, *n]),
            ([b, m, k], [d, j, n]) if b == d && k == j && bias.is_none() => {
                (*b, *m, *k, *n, vec![*b, *m, *n])
            }
            _ => return Err(argument("invalid FP16 GEMM shapes")),
        };
        let bias = match bias {
            Some(t) => {
                gpu.same(t.device(), "FP16 bias")?;
                if t.dtype != DType::F16 {
                    return Err(argument("FP16 bias required"));
                }
                Some(t.expand(shape.clone())?)
            }
            None => None,
        };
        let size = element_count(&shape)?;
        gpu_index(size)?;
        let out: Buffer<u16> = gpu.allocate(size)?;
        let result = Self::with_format(
            StorageHandle::from_buffer(&out)?,
            shape,
            DType::F16,
            MemoryFormat::Contiguous,
        )?;
        if size == 0 {
            return Ok(result);
        }
        let inner = if alpha == 0.0 { 0 } else { k };
        let transpose = right.storage_offset == 0
            && right.storage.len_bytes() / 2 == right.numel
            && right.strides.ends_with(&[1, k])
            && (batch == 1 || right.strides[0] == k * n);
        let (a, b) = if inner == 0 {
            // Never bind empty storage. No matrix load executes with K=0.
            let dummy = gpu.allocate::<u16>(1)?;
            (dummy.clone(), dummy)
        } else {
            gpu_index(self.numel)?;
            gpu_index(right.numel)?;
            let a = self.packed()?.storage.0.reinterpret::<u16>(self.numel)?;
            let b = if transpose {
                right.storage.0.reinterpret::<u16>(right.numel)?
            } else {
                right.packed()?.storage.0.reinterpret::<u16>(right.numel)?
            };
            (a, b)
        };
        let mut params = [
            gpu_index(m)?,
            gpu_index(inner)?,
            gpu_index(n)?,
            u32::from(transpose),
            alpha.to_bits(),
            0,
            0,
            0,
            0,
        ];
        let bias_buffer = if let Some(t) = bias.filter(|_| beta != 0.0) {
            params[5] = beta.to_bits();
            params[6] = gpu_index(t.storage_offset)?;
            params[7] = gpu_index(t.strides[0])?;
            params[8] = gpu_index(t.strides[1])?;
            t.storage.0.reinterpret::<u16>(t.storage.len_bytes() / 2)?
        } else {
            a.clone()
        };
        let coop = gpu.capabilities().cooperative_f16
            && inner != 0
            && [m, inner, n].iter().all(|d| d.is_multiple_of(16));
        let (kernel, block) = if coop {
            let tile = if m % 32 == 0 && n % 32 == 0 { 32 } else { 16 };
            match gpu.half_kernel(tile) {
                Ok(k) => (k, tile),
                Err(Error::Vulkan(_)) => (gpu.half_kernel(8)?, 8),
                Err(err) => return Err(err),
            }
        } else {
            (gpu.half_kernel(8)?, 8)
        };
        // Descriptor sizes are word-aligned, shader bounds use logical FP16 dimensions.
        let words = |t: &Buffer<u16>| t.reinterpret::<u32>(t.len().div_ceil(2));
        gpu.dispatch(&kernel)
            .bind(0, &words(&a)?)
            .bind(1, &words(&b)?)
            .bind(2, &words(&out)?)
            .bind(3, &words(&bias_buffer)?)
            .push_words(&params)
            .workgroups([
                gpu_index(n.div_ceil(block))?,
                gpu_index(m.div_ceil(block))?,
                gpu_index(batch)?,
            ])
            .submit()?;
        Ok(result)
    }

    /// Strided batched contraction, with the batch index mapped to workgroup Z.
    pub fn bmm_f32(&self, other: &Self) -> Result<Self> {
        let (out, command) = self.contract_batch(other, None)?;
        if let Some(command) = command {
            command.submit()?;
        }
        Ok(out)
    }

    fn contract_batch(
        &self,
        other: &Self,
        epilogue: Option<(&Self, f32, f32)>,
    ) -> Result<(Self, Option<crate::Dispatch>)> {
        let gpu = self.device();
        gpu.same(other.device(), "right batch")?;
        let ([batch, m, k], [batch_b, k_b, n]) = (self.shape.as_slice(), other.shape.as_slice())
        else {
            return Err(argument("bmm requires two rank-three inputs"));
        };
        if batch != batch_b || k != k_b || self.dtype != DType::F32 || other.dtype != DType::F32 {
            return Err(argument("bmm requires compatible FP32 batches"));
        }
        let (batch, m, k, n) = (*batch, *m, *k, *n);
        let shape = vec![batch, m, n];
        let len = element_count(&shape)?;
        gpu_index(len)?;
        let out: Buffer<f32> = gpu.allocate(len)?;
        let output = Self::with_format(
            StorageHandle::from_buffer(&out)?,
            shape,
            DType::F32,
            MemoryFormat::Contiguous,
        )?;
        if len == 0 {
            return Ok((output, None));
        }
        if k == 0 {
            output.fill_f32(0.0)?;
            return Ok((output, None));
        }
        let mut tail = [0u32; 5];
        let bias = if let Some((bias, alpha, beta)) = epilogue {
            tail = [
                alpha.to_bits(),
                beta.to_bits(),
                gpu_index(bias.storage_offset)?,
                gpu_index(bias.strides[0])?,
                gpu_index(bias.strides[1])?,
            ];
            Some(
                bias.storage
                    .0
                    .reinterpret::<f32>(bias.storage.len_bytes() / 4)?,
            )
        } else {
            None
        };
        let fused = u32::from(bias.is_some()) as f64;
        let a = self
            .storage
            .0
            .reinterpret::<f32>(self.storage.len_bytes() / 4)?;
        let b = other
            .storage
            .0
            .reinterpret::<f32>(other.storage.len_bytes() / 4)?;
        let limits = &gpu.capabilities().limits;
        let large = limits.max_compute_invocations_per_workgroup >= 256
            && limits.max_compute_workgroup_size_x >= 16
            && limits.max_compute_workgroup_size_y >= 16;
        let transposed = (batch == 1 || other.strides[0] == k * n)
            && other.strides[1..] == [1, k]
            && other.storage_offset == 0
            && other.storage.len_bytes() / 4 == other.numel;
        if large
            && gpu.0.core.shared_memory >= 8192
            && m >= 64
            && n >= 64
            && k >= 32
            && n.is_multiple_of(4)
            && k.is_multiple_of(4)
            && self.is_packed()
            && (other.is_packed() || transposed)
        {
            let kernel = gpu.gemm_kernel(
                include_str!("../shaders/matmul_register.wgsl"),
                &[
                    ("epilogue", fused),
                    ("rhs_transposed", u32::from(transposed).into()),
                ],
            )?;
            let mut params = vec![gpu_index(m)?, gpu_index(k)?, gpu_index(n)?];
            params.extend(tail);
            let command = gpu
                .dispatch(&kernel)
                .bind_if_used(3, bias.as_ref().unwrap_or(&a))
                .push_words(&params)
                .bind(0, &a)
                .bind(1, &b)
                .bind(2, &out)
                .workgroups([
                    gpu_index(n.div_ceil(64))?,
                    gpu_index(m.div_ceil(64))?,
                    gpu_index(batch)?,
                ]);
            return Ok((output, Some(command)));
        }
        let tile: usize = if large { 16 } else { 8 };
        let mut params = vec![gpu_index(m)?, gpu_index(k)?, gpu_index(n)?];
        for t in [self, other] {
            params.push(gpu_index(t.storage_offset)?);
            for (&size, &stride) in t.shape.iter().zip(&t.strides) {
                params.push(if size == 1 { 0 } else { gpu_index(stride)? });
            }
        }
        params.extend(tail);
        let kernel = gpu.kernel_with(
            include_str!("../shaders/matmul.wgsl"),
            "main",
            &[("tile", tile as f64), ("strided", 1.0), ("epilogue", fused)],
        )?;
        let command = gpu
            .dispatch(&kernel)
            .bind_if_used(3, bias.as_ref().unwrap_or(&a))
            .push_words(&params)
            .bind(0, &a)
            .bind(1, &b)
            .bind(2, &out)
            .workgroups([
                gpu_index(n.div_ceil(tile))?,
                gpu_index(m.div_ceil(tile))?,
                gpu_index(batch)?,
            ]);
        Ok((output, Some(command)))
    }

    /// Matrix product of two FP32 rank-two tensors, materializing strided operands on device.
    pub fn mm_f32(&self, other: &Self) -> Result<Self> {
        let (output, _) = self.matrix_product(other, false)?;
        Ok(output)
    }

    pub fn mm_f32_profiled(&self, other: &Self) -> Result<(Self, Profile)> {
        let (output, profile) = self.matrix_product(other, true)?;
        Ok((output, profile.unwrap()))
    }

    fn matrix_dimensions(&self, other: &Self) -> Result<[usize; 3]> {
        self.device().same(other.device(), "right matrix")?;
        if self.dtype != DType::F32 || other.dtype != DType::F32 {
            return Err(argument("matrix multiplication requires FP32"));
        }
        let ([rows, inner], [rhs_inner, columns]) = (self.shape.as_slice(), other.shape.as_slice())
        else {
            return Err(argument(
                "matrix multiplication requires two rank-two tensors",
            ));
        };
        if inner != rhs_inner {
            return Err(argument("incompatible matrix dimensions"));
        }
        Ok([*rows, *inner, *columns])
    }

    /// Compute alpha * left @ right + beta * bias with device-side broadcasting.
    pub fn addmm_f32(&self, left: &Self, right: &Self, alpha: f32, beta: f32) -> Result<Self> {
        self.device().same(left.device(), "matrix bias")?;
        if self.dtype != DType::F32 {
            return Err(argument("matrix bias requires FP32"));
        }
        let [rows, _, columns] = left.matrix_dimensions(right)?;
        let shape = vec![rows, columns];
        let bias = self.expand(shape.clone())?;
        if alpha == 0.0 {
            return if beta == 0.0 {
                let result = self
                    .device()
                    .eval_n(&Expr::from(0.0), element_count(&shape)?)?;
                Self::with_format(
                    StorageHandle::from_buffer(&result)?,
                    shape,
                    DType::F32,
                    MemoryFormat::Contiguous,
                )
            } else {
                bias.binary_scalar_f32(beta, BinaryOp::Mul)
            };
        }
        if left.shape[1] != 0
            && rows != 0
            && columns != 0
            && self
                .device()
                .capabilities()
                .limits
                .max_storage_buffers_per_shader_stage
                >= 4
        {
            let (out, command) = left
                .batch_view()?
                .contract_batch(&right.batch_view()?, Some((&bias, alpha, beta)))?;
            if let Some(command) = command {
                command.submit()?;
            }
            return out.view(shape);
        }
        let mut result = left.mm_f32(right)?;
        if alpha != 1.0 {
            result = result.binary_scalar_f32(alpha, BinaryOp::Mul)?;
        }
        if beta == 0.0 {
            return Ok(result);
        }
        result.binary_f32(&bias, BinaryOp::Add, beta)
    }

    fn batch_view(&self) -> Result<Self> {
        self.expand(vec![1, self.shape[0], self.shape[1]])
    }

    fn matrix_product(&self, other: &Self, profile: bool) -> Result<(Self, Option<Profile>)> {
        let [rows, inner, columns] = self.matrix_dimensions(other)?;
        let gpu = self.device();
        let (output, dispatch) = if self.is_packed() && other.is_packed() {
            let (result, command) = gpu.prepare_matmul(
                &self.packed_f32()?,
                &other.packed_f32()?,
                rows,
                inner,
                columns,
            )?;
            (
                Self::with_format(
                    StorageHandle::from_buffer(&result)?,
                    vec![rows, columns],
                    self.dtype,
                    MemoryFormat::Contiguous,
                )?,
                command,
            )
        } else {
            let (out, command) = self
                .batch_view()?
                .contract_batch(&other.batch_view()?, None)?;
            (out.view(vec![rows, columns])?, command)
        };
        let timing = if profile {
            let batch = gpu.batch();
            Some(match dispatch {
                Some(dispatch) => batch.push(dispatch).profile()?,
                None => batch.profile()?,
            })
        } else {
            if let Some(dispatch) = dispatch {
                dispatch.submit()?;
            }
            None
        };
        Ok((output, timing))
    }

    /// Enqueue FP32 GELU using the erf form or the tanh approximation.
    pub fn gelu_f32(&self, approximate_tanh: bool) -> Result<Self> {
        if self.dtype != DType::F32 {
            return Err(argument("GELU requires FP32"));
        }
        if self.numel == 0 {
            return Self::with_format(
                self.device().zeroed_storage(0)?,
                self.shape.clone(),
                self.dtype,
                MemoryFormat::Contiguous,
            );
        }
        let x = Expr::from(self.packed_f32()?);
        let y = if approximate_tanh {
            x.gelu()
        } else {
            x.clone() * normal_cdf(x)
        };
        self.evaluate_f32(&y, self.shape.clone())
    }

    /// First-order GELU derivative for the normal CDF and tanh approximations.
    pub fn gelu_backward_f32(&self, saved: &Self, tanh: bool) -> Result<Self> {
        let (g, x) = self.gradient_inputs(saved)?;
        let square = x.clone().square();
        let slope = if tanh {
            let u = (0.79788456f32 * (x.clone() + 0.044715f32 * square.clone() * x.clone())).tanh();
            let du = 0.79788456f32 * (1.0f32 + 0.134145f32 * square);
            0.5f32 * (1.0f32 + u.clone()) + 0.5f32 * x * (1.0f32 - u.square()) * du
        } else {
            normal_cdf(x.clone()) + x * 0.3989423f32 * (-0.5f32 * square).exp()
        };
        self.evaluate_f32(&(g * slope), self.shape.clone())
    }

    pub fn threshold_backward_f32(&self, saved: &Self, threshold: f32) -> Result<Self> {
        let (g, x) = self.gradient_inputs(saved)?;
        self.evaluate_f32(&x.select_le(threshold, 0.0f32, g), self.shape.clone())
    }

    fn gradient_inputs(&self, saved: &Self) -> Result<(Expr, Expr)> {
        self.device().same(saved.device(), "saved activation")?;
        if self.shape != saved.shape {
            return Err(argument(
                "activation gradient and saved tensor shapes differ",
            ));
        }
        Ok((
            Expr::from(self.packed_f32()?),
            Expr::from(saved.packed_f32()?),
        ))
    }

    /// Generate a dropout mask or reuse one for the VJP. Each invocation owns four bytes.
    pub fn dropout_f32(
        &self,
        saved: Option<&Self>,
        scale: f32,
        threshold: u32,
        seed: u64,
        call: u64,
    ) -> Result<(Self, Self)> {
        let gpu = self.device();
        gpu_index(self.numel)?;
        let x = self.packed_f32()?;
        let words = self.numel.div_ceil(4);
        let mask = if let Some(view) = saved {
            gpu.same(view.device(), "dropout mask")?;
            if view.shape != self.shape || view.dtype != DType::Bool {
                return Err(argument("dropout requires a matching boolean mask"));
            }
            view.packed()?
        } else {
            Self::with_format(
                StorageHandle::from_buffer(&gpu.allocate::<u8>(self.numel)?)?,
                self.shape.clone(),
                DType::Bool,
                MemoryFormat::Contiguous,
            )?
        };
        let y = gpu.allocate::<f32>(self.numel)?;
        let result = Self::with_format(
            StorageHandle::from_buffer(&y)?,
            self.shape.clone(),
            DType::F32,
            MemoryFormat::Contiguous,
        )?;
        if words > 0 {
            let bits = mask.storage.0.reinterpret::<u32>(words)?;
            let (helpers, access, prepare) = if saved.is_some() {
                ("", "read", "let flags = masks[i];")
            } else {
                (
                    include_str!("../shaders/philox.wgsl"),
                    "read_write",
                    r#"
                    let samples = random4(i,vec2<u32>(p[0],p[1]),vec2<u32>(p[2],p[3]));
                    var flags = 0u;
                    for(var j=0u;j<4u;j++) {
                        if samples[j]>=p[4] && p[5]!=0u { flags |= 1u << (8u*j); }
                    }
                    masks[i] = flags;
                "#,
                )
            };
            let body = format!(
                r#"{helpers}
                var<push_constant> p:array<u32,6>;
                @group(0) @binding(0) var<storage,read> x:array<f32>;
                @group(0) @binding(1) var<storage,{access}> masks:array<u32>;
                @group(0) @binding(2) var<storage,read_write> y:array<f32>;
                fn compute_at(i:u32) {{
                    if i>=arrayLength(&masks) {{return;}}
                    {prepare}
                    for(var lane=0u;lane<4u;lane++) {{
                        let idx = 4u*i+lane;
                        if idx<arrayLength(&y) {{
                            let keep = (flags >> (8u*lane)) & 1u;
                            y[idx] = x[idx] * f32(keep) * bitcast<f32>(p[5]);
                        }}
                    }}
                }}
            "#
            );
            gpu.dispatch(&gpu.linear_kernel(&body)?)
                .bind(0, &x)
                .bind(1, &bits)
                .bind(2, &y)
                .push_words(&[
                    seed as u32,
                    (seed >> 32) as u32,
                    call as u32,
                    (call >> 32) as u32,
                    threshold,
                    scale.to_bits(),
                ])
                .workgroups(gpu.linear_grid(words)?)
                .submit()?;
        }
        Ok((result, mask))
    }

    /// FP32 attention on [batch,head,sequence,depth] views.
    pub fn attention_f32(
        &self,
        k: &Self,
        v: &Self,
        scale: f32,
        causal: bool,
        save: bool,
    ) -> Result<(StorageHandle, Option<StorageHandle>)> {
        self.attention_impl(k, v, scale, causal, save, false)
    }

    /// D=64 forward with two normalization scalars per query.
    pub fn attention_compact_f32(
        &self,
        k: &Self,
        v: &Self,
        scale: f32,
        causal: bool,
    ) -> Result<(StorageHandle, StorageHandle)> {
        let (out, state) = self.attention_impl(k, v, scale, causal, true, true)?;
        Ok((
            out,
            state.ok_or_else(|| argument("missing attention statistics"))?,
        ))
    }

    /// dQ and dK/dV own disjoint tiles. Layout conversions stay on device.
    pub fn attention_vjp_f32(
        &self,
        inputs: [&Self; 5],
        scale: f32,
        causal: bool,
    ) -> Result<[StorageHandle; 3]> {
        let [k, v, y, g, stats] = inputs;
        let gpu = self.device();
        let [b, h, m, 64] = self.shape[..] else {
            return Err(argument("invalid query shape"));
        };
        let n = *k
            .shape
            .get(2)
            .ok_or_else(|| argument("invalid key shape"))?;
        if self.numel == 0
            || n == 0
            || k.shape != [b, h, n, 64]
            || v.shape != k.shape
            || y.shape != self.shape
            || g.shape != self.shape
            || stats.shape != [b, h, m, 2]
        {
            return Err(argument("invalid attention gradient inputs"));
        }
        gpu_index(self.numel)?;
        gpu_index(k.numel)?;
        let mut buffers = Vec::new();
        for x in [self, k, v, y, g, stats] {
            gpu.same(x.device(), "attention VJP")?;
            buffers.push(x.packed_f32()?);
        }
        let dq = gpu.allocate::<f32>(self.numel)?;
        let dk = gpu.allocate::<f32>(k.numel)?;
        let dv = gpu.allocate::<f32>(k.numel)?;
        for (pass, rows, dst) in [(1.0, m, &dq), (0.0, n, &dk)] {
            let kernel = gpu.kernel_with(
                include_str!("../shaders/attention_vjp.wgsl"),
                "main",
                &[("query_pass", pass)],
            )?;
            gpu.dispatch(&kernel)
                .bind(0, &buffers[0])
                .bind(1, &buffers[1])
                .bind(2, &buffers[2])
                .bind(3, &buffers[3])
                .bind(4, &buffers[4])
                .bind(5, &buffers[5])
                .bind(6, dst)
                .bind(7, &dv)
                .push_words(&[gpu_index(m)?, gpu_index(n)?, causal as u32, scale.to_bits()])
                .workgroups(gpu.grid(b * h * rows.div_ceil(8))?)
                .submit()?;
        }
        Ok([
            StorageHandle::from_buffer(&dq)?,
            StorageHandle::from_buffer(&dk)?,
            StorageHandle::from_buffer(&dv)?,
        ])
    }

    fn attention_impl(
        &self,
        k: &Self,
        v: &Self,
        scale: f32,
        causal: bool,
        save: bool,
        compact: bool,
    ) -> Result<(StorageHandle, Option<StorageHandle>)> {
        let gpu = self.device();
        let [_, h, m, d] = self.shape[..] else {
            return Err(argument("expected rank four queries"));
        };
        if k.shape.len() != 4
            || v.shape != k.shape
            || self.shape[..2] != k.shape[..2]
            || k.shape[3] != d
            || k.numel == 0
            || self.numel == 0
        {
            return Err(argument("invalid attention shapes"));
        }
        let n = k.shape[2];
        let tiled = d == 64 && m >= 8 && n >= 128 && [self, k, v].iter().all(|x| x.strides[3] == 1);
        if (compact && !tiled) || n > 8192 || (n > 2048 && !tiled) || d > 128 {
            return Err(argument(
                "attention dimensions exceed the shared row capacity",
            ));
        }
        let width = gpu_index(n.min(128).max(d))?
            .checked_next_power_of_two()
            .ok_or_else(overflow)?;
        if width > 128 || width > gpu.max_linear_width() {
            return Err(argument("unsupported attention row width"));
        }
        let rows = self.numel / d;
        let mut params = vec![
            gpu_index(h)?,
            gpu_index(m)?,
            gpu_index(n)?,
            gpu_index(d)?,
            causal as u32,
            scale.to_bits(),
        ];
        let mut inputs = Vec::new();
        for x in [self, k, v] {
            gpu.same(x.device(), "attention input")?;
            if x.dtype != DType::F32 {
                return Err(argument("attention requires FP32"));
            }
            gpu_index(x.byte_span.end / 4)?;
            params.push(gpu_index(x.storage_offset)?);
            for &s in &x.strides {
                params.push(gpu_index(s)?);
            }
            inputs.push(x.storage.0.reinterpret::<f32>(x.storage.len_bytes() / 4)?);
        }
        gpu_index(self.numel)?;
        let out = gpu.allocate::<f32>(self.numel)?;
        let mut source = String::from(include_str!("../shaders/attention.wgsl"));
        let groups = if tiled {
            source.push_str(include_str!("../shaders/attention_tile.wgsl"));
            rows / m * m.div_ceil(8)
        } else {
            let (capacity, body) = if n <= 128 {
                ("128", include_str!("../shaders/attention_short.wgsl"))
            } else {
                ("2048", include_str!("../shaders/attention_long.wgsl"))
            };
            source.push_str(
                &include_str!("../shaders/attention_row.wgsl")
                    .replace("ROW_CAPACITY", capacity)
                    .replace("// ROW_BODY", body),
            );
            rows
        };
        let prob = if save {
            let count = rows
                .checked_mul(if compact { 2 } else { n })
                .ok_or_else(overflow)?;
            gpu_index(count)?;
            source = source
                .replace(
                    "// SAVE_BINDING",
                    "@group(0) @binding(4) var<storage,read_write> prob:array<f32>;",
                )
                .replace(
                    "// SAVE_PROB",
                    "for(var t=lane;t<n;t+=width) {prob[row*n+t]=weights[t];}",
                );
            // Each tile lane rereads only its own scores. Masked keys beyond
            // the final causal tile have no score and are written as zeros.
            if compact {
                source = source.replace(
                    "// NORMALIZE",
                    "if lane==0u {let idx=(bh*m+i)*2u; prob[idx]=peak; prob[idx+1u]=denom;}",
                );
            } else if tiled {
                source = source
                    .replace(
                        "// SAVE_SCORE",
                        r#"
                    if first+r<m && start+lane<n {
                        prob[(bh*m+i)*n+start+lane]=score;
                    }
                "#,
                    )
                    .replace(
                        "// NORMALIZE",
                        r#"
                    for(var t=lane;t<n;t+=16u) {
                        let idx=(bh*m+i)*n+t;
                        var value=0.0;
                        if t<limit {value=exp(prob[idx]-peak)/denom;}
                        prob[idx]=value;
                    }
                "#,
                    );
            }
            Some(gpu.allocate::<f32>(count)?)
        } else {
            None
        };
        let constants = [("width", width.into())];
        let kernel = gpu.kernel_with(&source, "main", if tiled { &[] } else { &constants })?;
        let cmd = gpu
            .dispatch(&kernel)
            .bind(0, &inputs[0])
            .bind(1, &inputs[1])
            .bind(2, &inputs[2])
            .bind(3, &out);
        let cmd = if let Some(ref p) = prob {
            cmd.bind(4, p)
        } else {
            cmd
        };
        cmd.push_words(&params)
            .workgroups(gpu.grid(groups)?)
            .submit()?;
        Ok((
            StorageHandle::from_buffer(&out)?,
            prob.as_ref().map(StorageHandle::from_buffer).transpose()?,
        ))
    }

    fn index_words(&self) -> Result<(Buffer<u32>, u32)> {
        let words = match self.dtype {
            DType::I32 => 1,
            DType::I64 => 2,
            _ => return Err(argument("indices must be int32 or int64")),
        };
        let size = self.numel.checked_mul(words).ok_or_else(overflow)?;
        gpu_index(size)?;
        Ok((self.packed()?.storage.0.reinterpret(size)?, words as u32))
    }

    /// Gather a scalar or vector of indices along a single axis.
    /// Set verified only for indices already proven in range. Otherwise read back an error flag.
    pub fn index_select_f32(
        &self,
        axis: usize,
        index: &Self,
        verified: bool,
    ) -> Result<StorageHandle> {
        let gpu = self.device();
        gpu.same(index.device(), "gather indices")?;
        if self.dtype != DType::F32
            || index.shape.len() > 1
            || axis >= self.shape.len().max(1)
            || (self.shape.is_empty() && index.numel != 1)
        {
            return Err(argument("invalid index_select shape or dtype"));
        }
        let (ids, words) = index.index_words()?;
        let extent = self.shape.get(axis).copied().unwrap_or(1);
        let mut shape = self.shape.clone();
        if !shape.is_empty() {
            shape[axis] = index.numel;
        }
        let count = element_count(&shape)?;
        gpu_index(count)?;
        gpu_index(self.numel)?;
        if extent == 0 && index.numel != 0 {
            return Err(argument("index out of range"));
        }
        if count == 0 {
            return gpu.zeroed_storage(0);
        }
        let inner = element_count(self.shape.get(axis + 1..).unwrap_or_default())?;
        let src = self.packed_f32()?;
        let out = gpu.allocate::<f32>(count)?;
        let error = if verified {
            gpu.allocate::<u32>(1)?
        } else {
            gpu.alloc::<u32>(1)?
        };
        let kernel = gpu.linear_kernel(include_str!("../shaders/gather_axis.wgsl"))?;
        gpu.dispatch(&kernel)
            .bind(0, &src)
            .bind(1, &ids)
            .bind(2, &out)
            .bind(3, &error)
            .push_words(&[
                gpu_index(inner)?,
                gpu_index(extent)?,
                gpu_index(index.numel)?,
                words,
            ])
            .workgroups(gpu.linear_grid(count)?)
            .submit()?;
        if !verified && error.read()?[0] != 0 {
            return Err(argument("index out of range"));
        }
        StorageHandle::from_buffer(&out)
    }

    /// Deterministic row scatter-add, optionally skipping a row and scaling by frequency.
    /// As with index_select_f32, verified skips the synchronous bounds report.
    pub fn scatter_rows_f32(
        &self,
        index: &Self,
        rows: usize,
        padding: Option<usize>,
        by_freq: bool,
        verified: bool,
    ) -> Result<StorageHandle> {
        let gpu = self.device();
        gpu.same(index.device(), "scatter indices")?;
        if self.dtype != DType::F32
            || self.shape.len() != index.shape.len() + 1
            || !self.shape.starts_with(&index.shape)
            || padding.is_some_and(|r| r >= rows)
        {
            return Err(argument("invalid row scatter shape, padding or dtype"));
        }
        let cols = *self.shape.last().unwrap();
        let count = rows.checked_mul(cols).ok_or_else(overflow)?;
        gpu_index(count)?;
        gpu_index(self.numel)?;
        let (ids, words) = index.index_words()?;
        if rows == 0 && index.numel != 0 {
            return Err(argument("index out of range"));
        }
        if index.numel == 0 || cols == 0 {
            return gpu.zeroed_storage(count.checked_mul(4).ok_or_else(overflow)?);
        }
        // Each chunk owns a separate table of one-based list heads. Build in
        // reverse order so reduction traverses positions in their original order.
        let sparse = rows >= 1024 && index.numel < rows / 2;
        let chunk_size = if sparse && rows <= 65536 && index.numel <= 8192 {
            128
        } else {
            1024
        };
        let chunks = index.numel.div_ceil(chunk_size);
        let heads = rows.checked_mul(chunks).ok_or_else(overflow)?;
        let size = heads.checked_add(index.numel).ok_or_else(overflow)?;
        gpu_index(size)?;
        let links = gpu.alloc::<u32>(size)?;
        let error = if verified {
            gpu.allocate::<u32>(1)?
        } else {
            gpu.alloc::<u32>(1)?
        };
        let params = [
            gpu_index(rows)?,
            gpu_index(cols)?,
            gpu_index(index.numel)?,
            words,
            gpu_index(chunks)?,
            gpu_index(padding.unwrap_or(rows))?,
            by_freq as u32,
            chunk_size as u32,
            sparse as u32,
        ];
        gpu.dispatch(&gpu.linear_kernel(include_str!("../shaders/row_lists.wgsl"))?)
            .bind(0, &ids)
            .bind(1, &links)
            .bind(2, &error)
            .push_words(&params)
            .workgroups(gpu.linear_grid(chunks)?)
            .submit()?;
        let grad = self.packed_f32()?;
        let out = if sparse {
            gpu.alloc::<f32>(count)?
        } else {
            gpu.allocate::<f32>(count)?
        };
        gpu.dispatch(&gpu.linear_kernel(include_str!("../shaders/scatter_rows.wgsl"))?)
            .bind(0, &grad)
            .bind(1, &links)
            .bind(2, &out)
            .bind(3, &ids)
            .push_words(&params)
            .workgroups(gpu.linear_grid(if sparse { self.numel } else { count })?)
            .submit()?;
        if !verified && error.read()?[0] != 0 {
            return Err(argument("index out of range"));
        }
        StorageHandle::from_buffer(&out)
    }

    /// Indexed negative log likelihood. A supplied upstream gradient and weight sum
    /// select the row-scatter adjoint. Reduction codes follow ATen (none, mean, sum).
    pub fn row_nll_f32(
        &self,
        target: &Self,
        weight: Option<&Self>,
        ignore: i64,
        reduction: u32,
        verified: bool,
        backward: Option<(&Self, &Self)>,
    ) -> Result<(StorageHandle, Option<StorageHandle>)> {
        let gpu = self.device();
        gpu.same(target.device(), "labels")?;
        let [rows, cols] = self.shape[..] else {
            return Err(argument("expected [rows, classes]"));
        };
        if self.dtype != DType::F32
            || target.dtype != DType::I64
            || target.shape != [rows]
            || reduction > 2
            || cols == 0
        {
            return Err(argument("invalid NLL labels, shape or reduction"));
        }
        gpu_index(self.numel)?;
        let params = [
            gpu_index(rows)?,
            gpu_index(cols)?,
            ignore as u32,
            (ignore as u64 >> 32) as u32,
            reduction,
            weight.is_some() as u32,
        ];
        let weights = if let Some(w) = weight {
            gpu.same(w.device(), "class weights")?;
            if w.shape != [cols] {
                return Err(argument("invalid class weights"));
            }
            Some(w.packed_f32()?)
        } else {
            None
        };
        let size = if reduction == 0 { rows } else { 1 };
        if rows == 0 {
            if backward.is_some() {
                return Ok((gpu.zeroed_storage(0)?, None));
            }
            let loss = if reduction == 1 {
                StorageHandle::from_buffer(&gpu.upload(&[f32::NAN])?)?
            } else {
                gpu.zeroed_storage(size * 4)?
            };
            return Ok((loss, Some(gpu.zeroed_storage(4)?)));
        }
        let (ids, _) = target.index_words()?;
        if let Some((grad, total)) = backward {
            gpu.same(grad.device(), "NLL gradient")?;
            gpu.same(total.device(), "total weight")?;
            if grad.numel != size || total.numel != 1 {
                return Err(argument("invalid NLL gradient shape"));
            }
            let grad = grad.packed_f32()?;
            let total = total.packed_f32()?;
            let out = gpu.alloc::<f32>(self.numel)?;
            gpu.dispatch(&gpu.linear_kernel(include_str!("../shaders/row_nll_vjp.wgsl"))?)
                .bind(0, &grad)
                .bind(1, &ids)
                .bind(2, weights.as_ref().unwrap_or(&grad))
                .bind(3, &out)
                .bind(4, &total)
                .push_words(&params)
                .workgroups(gpu.linear_grid(rows)?)
                .submit()?;
            return Ok((StorageHandle::from_buffer(&out)?, None));
        }
        let x = self.packed_f32()?;
        let out = gpu.allocate::<f32>(size)?;
        let total = gpu.allocate::<f32>(1)?;
        let bad = if verified {
            gpu.allocate::<u32>(1)?
        } else {
            gpu.alloc::<u32>(1)?
        };
        let width = 1u32 << gpu.max_linear_width().min(256).ilog2();
        let kernel = gpu.kernel_with(
            include_str!("../shaders/row_nll.wgsl"),
            "main",
            &[("width", width.into())],
        )?;
        gpu.dispatch(&kernel)
            .bind(0, &x)
            .bind(1, &ids)
            .bind(2, weights.as_ref().unwrap_or(&x))
            .bind(3, &out)
            .bind(4, &total)
            .bind(5, &bad)
            .push_words(&params)
            .workgroups([1, 1, 1])
            .submit()?;
        if !verified && bad.read()?[0] != 0 {
            return Err(argument("target out of range"));
        }
        Ok((
            StorageHandle::from_buffer(&out)?,
            Some(StorageHandle::from_buffer(&total)?),
        ))
    }

    /// Byte-preserving concatenation. A balanced tree keeps binding count
    /// fixed and avoids repeatedly copying an ever-growing prefix.
    pub fn concatenate(inputs: &[Self], axis: usize) -> Result<Self> {
        let first = inputs
            .first()
            .ok_or_else(|| argument("cat needs at least one tensor"))?;
        let gpu = first.device();
        if axis >= first.shape.len() {
            return Err(argument("invalid concatenation axis"));
        }
        let mut shape = first.shape.clone();
        shape[axis] = 0;
        for input in inputs {
            gpu.same(input.device(), "cat input")?;
            if input.dtype != first.dtype
                || input.shape.len() != shape.len()
                || input
                    .shape
                    .iter()
                    .enumerate()
                    .any(|(i, &n)| i != axis && n != shape[i])
            {
                return Err(argument(
                    "cat requires matching types and non-concatenated dimensions",
                ));
            }
            shape[axis] = shape[axis]
                .checked_add(input.shape[axis])
                .ok_or_else(overflow)?;
        }
        let count = element_count(&shape)?;
        let bytes = count
            .checked_mul(first.dtype.bytes())
            .ok_or_else(overflow)?;
        gpu_index(bytes)?;
        let mut level = inputs
            .iter()
            .filter(|x| x.numel > 0)
            .map(|x| x.packed())
            .collect::<Result<Vec<_>>>()?;
        if level.len() < 2 {
            let storage = gpu.zeroed_storage(bytes)?;
            if let Some(x) = level.first() {
                x.copy_to_storage(&storage)?;
            }
            return Self::with_format(storage, shape, first.dtype, MemoryFormat::Contiguous);
        }
        let outer = element_count(&shape[..axis])?;
        let kernel = gpu.linear_kernel(include_str!("../shaders/join_axis.wgsl"))?;
        while level.len() > 1 {
            let mut next = Vec::with_capacity(level.len().div_ceil(2));
            for pair in level.chunks(2) {
                let [a, b] = pair else {
                    next.push(pair[0].clone());
                    continue;
                };
                let left = a.storage.len_bytes();
                let right = b.storage.len_bytes();
                let len = left + right;
                let x = a.storage.0.reinterpret::<u32>(left.div_ceil(4))?;
                let y = b.storage.0.reinterpret::<u32>(right.div_ceil(4))?;
                let storage = StorageHandle(Arc::new(gpu.allocate(len)?));
                let out = storage.0.reinterpret::<u32>(len.div_ceil(4))?;
                gpu.dispatch(&kernel)
                    .bind(0, &x)
                    .bind(1, &y)
                    .bind(2, &out)
                    .push_words(&[
                        gpu_index(left / outer)?,
                        gpu_index(right / outer)?,
                        gpu_index(len)?,
                    ])
                    .workgroups(gpu.linear_grid(len.div_ceil(4))?)
                    .submit()?;
                let mut dims = a.shape.clone();
                dims[axis] += b.shape[axis];
                next.push(Self::with_format(
                    storage,
                    dims,
                    first.dtype,
                    MemoryFormat::Contiguous,
                )?);
            }
            level = next;
        }
        Ok(level.pop().unwrap())
    }

    /// Compare matching typed operands or an encoded scalar with broadcast semantics.
    pub fn compare_mask(
        &self,
        rhs: Option<&Self>,
        predicate: u32,
        scalar: u64,
    ) -> Result<StorageHandle> {
        let gpu = self.device();
        let dtype = match self.dtype {
            DType::F32 => 0,
            DType::I32 => 1,
            DType::I64 => 2,
            DType::Bool => 3,
            _ => return Err(argument("unsupported comparison dtype")),
        };
        if predicate > 8 || (predicate > 5 && self.dtype != DType::Bool) {
            return Err(argument("invalid comparison"));
        }
        let shape = if let Some(b) = rhs {
            gpu.same(b.device(), "comparison input")?;
            if b.dtype != self.dtype {
                return Err(argument("comparison requires matching dtypes"));
            }
            broadcast_shape(&self.shape, &b.shape)?
        } else {
            self.shape.clone()
        };
        let count = element_count(&shape)?;
        gpu_index(count)?;
        if count == 0 {
            return gpu.zeroed_storage(0);
        }
        let packed = |x: &Self| -> Result<Buffer<u32>> {
            let view = x.expand(shape.clone())?.packed()?;
            let words = view.storage.len_bytes().div_ceil(4);
            gpu_index(words)?;
            view.storage.0.reinterpret(words)
        };
        let a = packed(self)?;
        let b = rhs.map(packed).transpose()?;
        let result = StorageHandle(Arc::new(gpu.allocate(count)?));
        let out = result.0.reinterpret::<u32>(count.div_ceil(4))?;
        gpu.dispatch(&gpu.linear_kernel(include_str!("../shaders/compare.wgsl"))?)
            .bind(0, &a)
            .bind(1, b.as_ref().unwrap_or(&a))
            .bind(2, &out)
            .push_words(&[
                gpu_index(count)?,
                dtype,
                predicate,
                rhs.is_none() as u32,
                scalar as u32,
                (scalar >> 32) as u32,
            ])
            .workgroups(gpu.linear_grid(count.div_ceil(4))?)
            .submit()?;
        Ok(result)
    }

    /// Select FP32 values by boolean mask. A scalar true branch implements masked_fill.
    pub fn where_f32(&self, yes: Option<&Self>, no: &Self, scalar: f32) -> Result<StorageHandle> {
        let gpu = self.device();
        gpu.same(no.device(), "false branch")?;
        if self.dtype != DType::Bool || no.dtype != DType::F32 {
            return Err(argument("expected bool mask and FP32 values"));
        }
        let mut shape = broadcast_shape(&self.shape, &no.shape)?;
        if let Some(y) = yes {
            gpu.same(y.device(), "true branch")?;
            if y.dtype != DType::F32 {
                return Err(argument("expected FP32 true branch"));
            }
            shape = broadcast_shape(&shape, &y.shape)?;
        }
        let count = element_count(&shape)?;
        gpu_index(count)?;
        if count == 0 {
            return gpu.zeroed_storage(0);
        }
        let mask = self
            .expand(shape.clone())?
            .packed()?
            .storage
            .0
            .reinterpret::<u32>(count.div_ceil(4))?;
        let a = yes
            .map(|x| x.expand(shape.clone())?.packed_f32())
            .transpose()?;
        let b = no.expand(shape)?.packed_f32()?;
        let out = gpu.allocate::<f32>(count)?;
        gpu.dispatch(&gpu.linear_kernel(include_str!("../shaders/where.wgsl"))?)
            .bind(0, &mask)
            .bind(1, a.as_ref().unwrap_or(&b))
            .bind(2, &b)
            .bind(3, &out)
            .push_words(&[yes.is_none() as u32, scalar.to_bits()])
            .workgroups(gpu.linear_grid(count)?)
            .submit()?;
        StorageHandle::from_buffer(&out)
    }

    fn row_schedule(&self, cols: u32) -> Result<(u32, u32, [u32; 3])> {
        let gpu = self.device();
        let max = 1u32 << gpu.max_linear_width().min(256).ilog2();
        let lanes = cols.min(max).next_power_of_two();
        let rows = self.numel / cols as usize;
        let width = if rows >= 128 {
            lanes.max(max.min(128))
        } else {
            lanes
        };
        let grid = gpu.grid(rows.div_ceil((width / lanes) as usize))?;
        Ok((lanes, width, grid))
    }

    fn row_kernel(&self, cols: usize, body: &str) -> Result<(crate::Kernel, [u32; 3])> {
        let (lanes, width, grid) = self.row_schedule(gpu_index(cols)?)?;
        let kernel = self.device().kernel_with(
            &format!("{}\n{body}", include_str!("../shaders/row_map_reduce.wgsl")),
            "main",
            &[("lanes", lanes.into()), ("width", width.into())],
        )?;
        Ok((kernel, grid))
    }

    /// Fused last-axis softmax VJP for nonempty rows.
    pub fn softmax_vjp_f32(&self, grad: &Self) -> Result<StorageHandle> {
        self.softmax_gradient_f32(grad, false)
    }

    pub fn softmax_gradient_f32(&self, grad: &Self, logarithmic: bool) -> Result<StorageHandle> {
        self.device().same(grad.device(), "softmax gradient")?;
        if self.shape != grad.shape || self.numel == 0 {
            return Err(argument("invalid softmax gradient shape"));
        }
        let cols = self.shape.last().copied().unwrap_or(1);
        let y = self.packed_f32()?;
        let g = grad.packed_f32()?;
        let gpu = self.device();
        let out: Buffer<f32> = gpu.allocate(self.numel)?;
        let body = r#"
            @group(0) @binding(0) var<storage,read> y:array<f32>;
            @group(0) @binding(1) var<storage,read> g:array<f32>;
            @group(0) @binding(2) var<storage,read_write> out:array<f32>;
            fn map_value(i:u32)->f32 { return MAP; }
            fn finalize(lane:u32,row:u32,base:u32,total:f32)->f32 { return total; }
            fn transform(i:u32,j:u32,total:f32)->f32 { return VJP; }
        "#;
        let (map, vjp) = if logarithmic {
            ("g[i]", "g[i]-exp(y[i])*total")
        } else {
            ("g[i]*y[i]", "y[i]*(g[i]-total)")
        };
        let (kernel, grid) =
            self.row_kernel(cols, &body.replace("MAP", map).replace("VJP", vjp))?;
        gpu.dispatch(&kernel)
            .push_words(&[gpu_index(cols)?])
            .bind(0, &y)
            .bind(1, &g)
            .bind(2, &out)
            .workgroups(grid)
            .submit()?;
        StorageHandle::from_buffer(&out)
    }

    /// Two-pass affine normalization over a nonempty trailing shape.
    pub fn affine_norm_f32(
        &self,
        weight: &Self,
        bias: &Self,
        eps: f32,
    ) -> Result<[StorageHandle; 3]> {
        let gpu = self.device();
        gpu.same(weight.device(), "normalization weight")?;
        gpu.same(bias.device(), "normalization bias")?;
        if weight.shape != bias.shape
            || weight.shape.is_empty()
            || !self.shape.ends_with(&weight.shape)
            || self.numel == 0
            || !eps.is_finite()
            || gpu
                .capabilities()
                .limits
                .max_storage_buffers_per_shader_stage
                < 6
        {
            return Err(argument(
                "invalid affine normalization arguments or device limits",
            ));
        }
        let cols = weight.numel;
        let rows = self.numel / cols;
        let x = self.packed_f32()?;
        let w = weight.packed_f32()?;
        let b = bias.packed_f32()?;
        let out: Buffer<f32> = gpu.allocate(self.numel)?;
        let mean: Buffer<f32> = gpu.allocate(rows)?;
        let inv: Buffer<f32> = gpu.allocate(rows)?;
        let body = r#"
            @group(0) @binding(0) var<storage,read> x:array<f32>;
            @group(0) @binding(1) var<storage,read> weight:array<f32>;
            @group(0) @binding(2) var<storage,read> bias:array<f32>;
            @group(0) @binding(3) var<storage,read_write> out:array<f32>;
            @group(0) @binding(4) var<storage,read_write> means:array<f32>;
            @group(0) @binding(5) var<storage,read_write> invs:array<f32>;
            fn map_value(i:u32)->f32 { return x[i]; }
            fn finalize(lane:u32,row:u32,base:u32,total:f32)->vec2<f32> {
                let m=total/f32(cols);
                var sq=0.0;
                for(var j=lane;j<cols;j+=lanes) {
                    let d=x[base+j]-m;
                    sq+=d*d;
                }
                let inv=1.0/sqrt(row_sum(lane,sq)/f32(cols)+bitcast<f32>(EPS_BITS));
                if lane==0u && row<arrayLength(&means) { means[row]=m; invs[row]=inv; }
                return vec2<f32>(m,inv);
            }
            fn transform(i:u32,j:u32,s:vec2<f32>)->f32 {
                return (x[i]-s.x)*s.y*weight[j]+bias[j];
            }
        "#
        .replace("EPS_BITS", &format!("{}u", eps.to_bits()));
        let (kernel, grid) = self.row_kernel(cols, &body)?;
        gpu.dispatch(&kernel)
            .push_words(&[gpu_index(cols)?])
            .bind(0, &x)
            .bind(1, &w)
            .bind(2, &b)
            .bind(3, &out)
            .bind(4, &mean)
            .bind(5, &inv)
            .workgroups(grid)
            .submit()?;
        Ok([
            StorageHandle::from_buffer(&out)?,
            StorageHandle::from_buffer(&mean)?,
            StorageHandle::from_buffer(&inv)?,
        ])
    }

    /// Apply stable FP32 softmax independently to each last-dimension row.
    pub fn softmax_f32(&self, dim: i64) -> Result<Self> {
        self.softmax_rows_f32(dim, false)
    }

    /// SDPA requests zero probabilities for rows entirely masked with negative infinity.
    pub fn softmax_rows_f32(&self, dim: i64, safe: bool) -> Result<Self> {
        self.normalize_rows_f32(dim, safe, false)
    }

    pub fn normalize_rows_f32(&self, dim: i64, safe: bool, logarithmic: bool) -> Result<Self> {
        let rank = i64::try_from(self.shape.len().max(1)).map_err(|_| overflow())?;
        if dim != -1 && dim != rank - 1 {
            return Err(argument("softmax requires the last dimension"));
        }

        let input = self.packed_f32()?;
        let gpu = self.device();
        let result: Buffer<f32> = gpu.allocate(self.numel)?;
        if self.numel != 0 {
            let columns = gpu_index(self.shape.last().copied().unwrap_or(1))?;
            let (lanes, width, grid) = self.row_schedule(columns)?;
            let kernel = gpu.kernel_with(
                include_str!("../shaders/tensor_softmax.wgsl"),
                "main",
                &[
                    ("lanes", lanes.into()),
                    ("width", width.into()),
                    ("safe_rows", u32::from(safe).into()),
                    ("logarithmic", u32::from(logarithmic).into()),
                ],
            )?;
            gpu.dispatch(&kernel)
                .push_words(&[columns])
                .bind(0, &input)
                .bind(1, &result)
                .workgroups(grid)
                .submit()?;
        }

        Self::with_format(
            StorageHandle::from_buffer(&result)?,
            self.shape.clone(),
            DType::F32,
            MemoryFormat::Contiguous,
        )
    }

    /// Fill a whole FP32 storage with a Vulkan transfer command.
    pub fn fill_f32(&self, value: f32) -> Result<()> {
        if self.numel == 0 {
            return Ok(());
        }
        let half_zero = self.dtype == DType::F16 && value.to_bits() == 0 && self.numel % 2 == 0;
        if !(self.dtype == DType::F32 || half_zero)
            || !self.is_contiguous(MemoryFormat::Contiguous)
            || self.byte_span != (0..self.storage.len_bytes())
        {
            return Err(argument("FP32 fill requires contiguous whole storage"));
        }
        if let Some(raw) = &self.storage.0.raw {
            let gpu = self.device();
            let mut recorder = gpu.recorder(0, 0)?;
            recorder.fill(raw.raw(), self.storage.len_bytes() as u64, value.to_bits());
            recorder.storage.push(raw.clone());
            gpu.submit_recorded(recorder, 0)?;
        }
        Ok(())
    }

    fn packed(&self) -> Result<Self> {
        if self.is_packed() {
            return Ok(self.clone());
        }
        self.materialize()
    }

    fn is_packed(&self) -> bool {
        self.is_contiguous(MemoryFormat::Contiguous)
            && self.byte_span == (0..self.storage.len_bytes())
    }

    fn offset_at(&self, axis: usize, index: usize) -> Result<usize> {
        self.strides[axis]
            .checked_mul(index)
            .and_then(|offset| offset.checked_add(self.storage_offset))
            .ok_or_else(overflow)
    }

    fn check_reshape_count(&self, shape: &[usize]) -> Result<()> {
        if element_count(shape)? != self.numel {
            return Err(argument("reshape must preserve the element count"));
        }
        Ok(())
    }

    fn view_strides(&self, shape: &[usize]) -> Option<Vec<usize>> {
        if self.shape == shape {
            return Some(self.strides.clone());
        }
        if self.numel == 0 || self.shape.is_empty() || self.is_contiguous(MemoryFormat::Contiguous)
        {
            return dense_strides(shape, MemoryFormat::Contiguous).ok();
        }

        // Match each contiguous run of old axes to an equal-sized run of new axes.
        let mut target_strides = vec![0; shape.len()];
        let mut target = shape.len();
        let mut base_stride = *self.strides.last()?;
        let mut source_elements = 1usize;
        let mut target_elements = 1usize;
        for axis in (0..self.shape.len()).rev() {
            source_elements = source_elements.checked_mul(self.shape[axis])?;
            if axis > 0
                && (self.shape[axis - 1] == 1
                    || source_elements.checked_mul(base_stride) == Some(self.strides[axis - 1]))
            {
                continue;
            }

            while target > 0 && (target_elements < source_elements || shape[target - 1] == 1) {
                target -= 1;
                target_strides[target] = target_elements.checked_mul(base_stride)?;
                target_elements = target_elements.checked_mul(shape[target])?;
            }
            if target_elements != source_elements {
                return None;
            }
            if axis > 0 {
                base_stride = self.strides[axis - 1];
                source_elements = 1;
                target_elements = 1;
            }
        }
        (target == 0).then_some(target_strides)
    }

    fn materialize(&self) -> Result<Self> {
        let gpu = self.device();
        let element_bytes = self.dtype.bytes();
        let bytes = self.numel.checked_mul(element_bytes).ok_or_else(overflow)?;
        let storage = StorageHandle(Arc::new(gpu.allocate(bytes)?));
        if bytes != 0 {
            let word_count = bytes.div_ceil(4);
            let input = self
                .storage
                .0
                .reinterpret::<u32>(self.storage.len_bytes().div_ceil(4))?;
            let output = storage.0.reinterpret::<u32>(word_count)?;
            let mut params = vec![
                gpu_index(self.byte_span.start)?,
                gpu_index(self.shape.len())?,
                gpu_index(element_bytes)?,
                gpu_index(bytes)?,
            ];
            for &size in &self.shape {
                params.push(gpu_index(size)?);
            }
            for (&size, &stride) in self.shape.iter().zip(&self.strides) {
                let stride = if size == 1 { 0 } else { stride };
                params.push(gpu_index(
                    stride.checked_mul(element_bytes).ok_or_else(overflow)?,
                )?);
            }
            let params = gpu.upload(&params)?;
            let kernel = gpu.linear_kernel(include_str!("../shaders/tensor_copy.wgsl"))?;
            gpu.dispatch(&kernel)
                .bind(0, &input)
                .bind(1, &params)
                .bind(2, &output)
                .workgroups(gpu.linear_grid(word_count)?)
                .submit()?;
        }
        Self::with_format(
            storage,
            self.shape.clone(),
            self.dtype,
            MemoryFormat::Contiguous,
        )
    }
}

fn binary_expression(left: Expr, right: Expr, op: BinaryOp) -> Expr {
    match op {
        BinaryOp::Add => left + right,
        BinaryOp::Sub => left - right,
        BinaryOp::Mul => left * right,
        BinaryOp::Div => left / right,
    }
}

fn broadcast_shape(left: &[usize], right: &[usize]) -> Result<Vec<usize>> {
    let rank = left.len().max(right.len());
    let left = left.iter().rev().copied().chain(std::iter::repeat(1));
    let right = right.iter().rev().copied().chain(std::iter::repeat(1));
    let mut shape = left
        .zip(right)
        .take(rank)
        .map(|(left, right)| match (left, right) {
            (1, right) => Ok(right),
            (left, 1) => Ok(left),
            (left, right) if left == right => Ok(left),
            _ => Err(argument("incompatible broadcast dimensions")),
        })
        .collect::<Result<Vec<_>>>()?;
    shape.reverse();
    Ok(shape)
}

fn dense_strides(shape: &[usize], format: MemoryFormat) -> Result<Vec<usize>> {
    let axes: &[usize] = match (format, shape.len()) {
        (MemoryFormat::Contiguous, _) => &[],
        (MemoryFormat::ChannelsLast, 4) => &[1, 3, 2, 0],
        (MemoryFormat::ChannelsLast, 5) => &[1, 4, 3, 2, 0],
        _ => return Err(argument("channels-last format requires rank 4 or 5")),
    };
    let mut strides = vec![0; shape.len()];
    let mut stride = 1usize;
    for index in 0..shape.len() {
        let axis = axes.get(index).copied().unwrap_or(shape.len() - 1 - index);
        strides[axis] = stride;
        stride = stride
            .checked_mul(shape[axis].max(1))
            .ok_or_else(overflow)?;
    }
    Ok(strides)
}

fn element_count(shape: &[usize]) -> Result<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape
        .iter()
        .try_fold(1usize, |count, &size| count.checked_mul(size))
        .ok_or_else(overflow)
}

fn gpu_index(value: usize) -> Result<u32> {
    u32::try_from(value).map_err(|_| argument("tensor offset exceeds the Vulkan copy index range"))
}

fn argument(message: &str) -> Error {
    Error::Argument(message.into())
}

fn overflow() -> Error {
    argument("tensor size or address overflow")
}

// Approximate erfc in the smaller tail to avoid cancellation for negative inputs.
fn normal_cdf(x: Expr) -> Expr {
    let z = x.clone().abs() * std::f32::consts::FRAC_1_SQRT_2;
    let t = 1.0f32 / (1.0f32 + 0.3275911f32 * z.clone());
    let p = ((((1.061405429f32 * t.clone() - 1.453152027f32) * t.clone() + 1.421413741f32)
        * t.clone()
        - 0.284496736f32)
        * t.clone()
        + 0.254829592f32)
        * t;
    let tail = 0.5f32 * p * (-1.0f32 * z.square()).exp();
    x.select_le(0.0f32, tail.clone(), 1.0f32 - tail)
}
