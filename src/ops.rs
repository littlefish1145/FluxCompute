use crate::Reduction;
use crate::{Buffer, Dispatch, Error, Expr, Gpu, Kernel, Result, fusion::LINEAR_INDEX, limit};

macro_rules! binary {
    ($($method:ident $op:tt),+) => {$(
        pub fn $method(&self, a: &Buffer<f32>, b: &Buffer<f32>) -> Result<Buffer<f32>> {
            self.eval(&(a $op b))
        }
    )+};
}

macro_rules! unary {
    ($($method:ident),+) => {$(
        pub fn $method(&self, input: &Buffer<f32>) -> Result<Buffer<f32>> {
            self.eval(&Expr::from(input).$method())
        }
    )+};
}

impl Gpu {
    binary!(add +, sub -, mul *, div /);
    unary!(
        exp, log, sqrt, sin, cos, relu, sigmoid, gelu, abs, tanh, floor, ceil, round, trunc, exp2,
        log2
    );

    pub fn sum(&self, input: &Buffer<f32>) -> Result<Buffer<f32>> {
        self.reduce(input, Reduction::Sum)
    }

    pub fn mean(&self, input: &Buffer<f32>) -> Result<Buffer<f32>> {
        self.reduce(input, Reduction::Mean)
    }
    pub fn max(&self, input: &Buffer<f32>) -> Result<Buffer<f32>> {
        self.reduce(input, Reduction::Max)
    }
    pub fn min(&self, input: &Buffer<f32>) -> Result<Buffer<f32>> {
        self.reduce(input, Reduction::Min)
    }

    fn width(&self) -> u32 {
        self.max_linear_width().min(256)
    }

    pub(crate) fn reduce(&self, input: &Buffer<f32>, mode: Reduction) -> Result<Buffer<f32>> {
        self.same(&input.gpu, "reduction input")?;
        self.reduce_passes(input, mode, None)
    }

    pub(crate) fn reduce_map(
        &self,
        plan: crate::fusion::MapPlan,
        mode: Reduction,
    ) -> Result<Buffer<f32>> {
        self.reduce_passes(&plan.inputs[0], mode, Some(&plan))
    }

    fn reduce_passes(
        &self,
        input: &Buffer<f32>,
        op: Reduction,
        mut map: Option<&crate::fusion::MapPlan>,
    ) -> Result<Buffer<f32>> {
        if input.is_empty() {
            return if op == Reduction::Sum {
                self.upload(&[0.0])
            } else {
                Err(Error::Argument("reduction needs a nonempty buffer".into()))
            };
        }
        let mode: u32 = match op {
            Reduction::Max => 1,
            Reduction::Min => 2,
            _ => 0,
        };
        const LOAD: &str = "@group(0) @binding(0) var<storage, read> input: array<f32>;
        @group(0) @binding(1) var<storage, read_write> output: array<f32>;
        fn read_value(i:u32) -> f32 { return input[i]; }
        fn input_count() -> u32 { return arrayLength(&input); }";
        let width = 1 << self.width().ilog2();
        let compile = |prefix: &str, final_mean: bool| {
            let finish = if final_mean {
                "@group(0) @binding(2) var<storage,read> original:array<f32>;
                 fn finish(v:f32)->f32 {return v / f32(arrayLength(&original));}"
            } else if op == Reduction::Mean && input.len() <= width as usize * 2 {
                "fn finish(v:f32)->f32 {return v / f32(input_count());}"
            } else {
                "fn finish(v:f32)->f32 {return v;}"
            };
            self.kernel_with(
                &format!(
                    "{prefix}\n{finish}\n{}",
                    include_str!("../shaders/reduce.wgsl")
                ),
                "main",
                &[
                    ("tree_width", width.into()),
                    (
                        "workgroup_width",
                        (if width >= 8 { width / 8 } else { width }).into(),
                    ),
                    ("mode", mode.into()),
                ],
            )
        };
        let mut batch = self.batch();
        let mut current = input.clone();
        let mut plain = None;
        loop {
            let count = current.len().div_ceil(width as usize * 2);
            let next = self.allocate(count)?;
            let command = if let Some(plan) = map.take() {
                let mut command = self.dispatch(&compile(&plan.reduction_source(), false)?);
                for (slot, buffer) in plan.inputs.iter().enumerate() {
                    command = command.bind(slot as u32, buffer);
                }
                command.bind(plan.inputs.len() as u32, &next)
            } else if op == Reduction::Mean && count == 1 && current.len() != input.len() {
                self.dispatch(&compile(LOAD, true)?)
                    .bind(0, &current)
                    .bind(1, &next)
                    .bind(2, input)
            } else {
                if plain.is_none() {
                    plain = Some(compile(LOAD, false)?);
                }
                self.dispatch(plain.as_ref().unwrap())
                    .bind(0, &current)
                    .bind(1, &next)
            };
            batch = batch.push(command.workgroups(self.grid(count)?));
            current = next;
            if count == 1 {
                batch.submit()?;
                return Ok(current);
            }
        }
    }

    pub(crate) fn linear_kernel(&self, body: &str) -> Result<Kernel> {
        let source = format!(
            "{body}
override workgroup_width: u32;
@compute @workgroup_size(workgroup_width)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {{
    {LINEAR_INDEX}
    compute_at(i);
}}"
        );
        self.kernel_with(&source, "main", &[("workgroup_width", self.width().into())])
    }

    pub(crate) fn linear_grid(&self, len: usize) -> Result<[u32; 3]> {
        self.grid(len.div_ceil(self.width() as usize))
    }

    /// Inclusive prefix sum of f32 elements, using an ordered batch of scan passes.
    pub fn prefix_sum(&self, input: &Buffer<f32>) -> Result<Buffer<f32>> {
        self.segmented_scan(input, input.len(), 1)
    }

    pub(crate) fn segmented_scan(
        &self,
        input: &Buffer<f32>,
        cols: usize,
        inner: usize,
    ) -> Result<Buffer<f32>> {
        self.same(&input.gpu, "scan input")?;
        let len = input.len();
        if len <= 1 || cols <= 1 {
            let out = self.allocate(len)?;
            self.copy_into(input, &out)?;
            return Ok(out);
        }
        let width = 1usize << self.width().ilog2();
        let tile = self.kernel_with(
            include_str!("../shaders/scan_tile.wgsl"),
            "main",
            &[("width", width as f64)],
        )?;
        let mut current = self.allocate(len)?;
        let mut batch = self.batch().push(
            self.dispatch(&tile)
                .push_words(&[cols as u32, inner as u32])
                .bind(0, input)
                .bind(1, &current)
                .workgroups(self.grid(len.div_ceil(width))?),
        );
        if cols > width {
            let kernel = self.linear_kernel(include_str!("../shaders/scan.wgsl"))?;
            let grid = self.linear_grid(len)?;
            let mut next = self.allocate(len)?;
            let mut stride = width;
            while stride < cols {
                batch = batch.push(
                    self.dispatch(&kernel)
                        .bind(0, &current)
                        .bind(1, &next)
                        .push_words(&[stride as u32, cols as u32, inner as u32])
                        .workgroups(grid),
                );
                std::mem::swap(&mut current, &mut next);
                stride *= 4;
            }
        }
        batch.submit()?;
        Ok(current)
    }

    /// Count u32 values in `0..bins`. Values outside this range are ignored.
    pub fn histogram(&self, input: &Buffer<u32>, bins: usize) -> Result<Buffer<u32>> {
        self.same(&input.gpu, "histogram input")?;
        let out = self.alloc(bins)?;
        if !input.is_empty() && bins != 0 {
            let kernel = self.linear_kernel(include_str!("../shaders/histogram.wgsl"))?;
            self.dispatch(&kernel)
                .bind(0, input)
                .bind(1, &out)
                .workgroups(self.linear_grid(input.len())?)
                .submit()?;
        }
        Ok(out)
    }

    /// Sort u32 elements ascending using a GPU bitonic network.
    pub fn sort(&self, input: &Buffer<u32>) -> Result<Buffer<u32>> {
        self.same(&input.gpu, "sort input")?;
        let len = input.len();
        if len <= 1 {
            let out = self.allocate(len)?;
            self.copy_into(input, &out)?;
            return Ok(out);
        }
        let padded = len.next_power_of_two();
        let scratch: Buffer<u32> = self.allocate(padded)?;
        let init = self.linear_kernel(include_str!("../shaders/sort_init.wgsl"))?;
        let width = (1usize << self.width().ilog2()).min(padded / 2);
        let tile = self.kernel_with(
            include_str!("../shaders/sort_tile.wgsl"),
            "main",
            &[("width", width as f64)],
        )?;
        let tile_grid = self.grid(padded / (width * 2))?;
        let local = |span: u32| {
            self.dispatch(&tile)
                .bind(0, &scratch)
                .push_words(&[span])
                .workgroups(tile_grid)
        };
        let mut batch = self
            .batch()
            .push(
                self.dispatch(&init)
                    .bind(0, input)
                    .bind(1, &scratch)
                    .workgroups(self.linear_grid(padded)?),
            )
            .push(local(0));
        if padded > width * 2 {
            let sort = self.linear_kernel(include_str!("../shaders/sort.wgsl"))?;
            let grid = self.linear_grid(padded / 2)?;
            let mut span = width * 4;
            while span <= padded {
                let mut step = span / 2;
                while step > width {
                    batch = batch.push(
                        self.dispatch(&sort)
                            .bind(0, &scratch)
                            .push_words(&[span as u32, step as u32])
                            .workgroups(grid),
                    );
                    step /= 2;
                }
                batch = batch.push(local(span as u32));
                span *= 2;
            }
        }
        batch.submit()?;
        if padded == len {
            return Ok(scratch);
        }
        let out = self.allocate(len)?;
        self.copy_into(&scratch, &out)?;
        Ok(out)
    }

    /// Transpose a row-major matrix. The result has shape `cols × rows`.
    pub fn transpose(&self, input: &Buffer<f32>, rows: usize, cols: usize) -> Result<Buffer<f32>> {
        self.same(&input.gpu, "transpose input")?;
        check_len("matrix", input.len(), elements(rows, cols)?)?;
        let out = self.allocate(input.len())?;
        if !out.is_empty() {
            let shape = self.upload(&[rows as u32, cols as u32])?;
            let kernel = self.linear_kernel(include_str!("../shaders/transpose.wgsl"))?;
            self.dispatch(&kernel)
                .bind(0, input)
                .bind(1, &out)
                .bind(2, &shape)
                .workgroups(self.linear_grid(out.len())?)
                .submit()?;
        }
        Ok(out)
    }

    /// Multiply row-major matrices with shapes `m × k` and `k × n`.
    pub fn matmul(
        &self,
        a: &Buffer<f32>,
        b: &Buffer<f32>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Buffer<f32>> {
        let (out, dispatch) = self.prepare_matmul(a, b, m, k, n)?;
        if let Some(dispatch) = dispatch {
            dispatch.submit()?;
        }
        Ok(out)
    }

    pub(crate) fn prepare_matmul(
        &self,
        a: &Buffer<f32>,
        b: &Buffer<f32>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(Buffer<f32>, Option<Dispatch>)> {
        self.same(&a.gpu, "left matrix")?;
        self.same(&b.gpu, "right matrix")?;
        check_len("left matrix", a.len(), elements(m, k)?)?;
        check_len("right matrix", b.len(), elements(k, n)?)?;
        let len = elements(m, n)?;
        if len == 0 || k == 0 {
            return self.prepare_expression(&Expr::from(0.0), Some(len));
        }
        let out = self.allocate(len)?;
        let limits = &self.capabilities().limits;
        let supports_large_group = limits.max_compute_invocations_per_workgroup >= 256
            && limits.max_compute_workgroup_size_x >= 16
            && limits.max_compute_workgroup_size_y >= 16;
        let registers = supports_large_group
            && self.0.core.shared_memory >= 8192
            && m >= 64
            && n >= 64
            && k >= 32
            && n.is_multiple_of(4)
            && k.is_multiple_of(4);
        let mut constants = Vec::new();
        let (source, block) =
            if registers && m >= 768 && n >= 768 && self.0.core.shared_memory >= 16512 {
                (include_str!("../shaders/matmul_register_large.wgsl"), 128)
            } else if registers && m >= 512 && n >= 512 && self.0.core.shared_memory >= 16640 {
                (include_str!("../shaders/matmul_register_wide.wgsl"), 64)
            } else if registers {
                (include_str!("../shaders/matmul_register.wgsl"), 64)
            } else {
                let tile = if supports_large_group { 16 } else { 8 };
                constants.push(("tile", tile as f64));
                (include_str!("../shaders/matmul.wgsl"), tile)
            };
        let x = n.div_ceil(block);
        let y = m.div_ceil(block);
        let max = u64::from(limits.max_compute_workgroups_per_dimension);
        limit("matrix workgroups x", x as u64, max)?;
        limit("matrix workgroups y", y as u64, max)?;
        let kernel = if registers {
            // The register shaders use guarded vector loads and stores, and the dimensions
            // and lengths above ensure that every full vector falls inside the binding.
            self.gemm_kernel(source, &constants)?
        } else {
            self.kernel_with(source, "main", &constants)?
        };
        let mut params = [0u32; 16];
        params[..3].copy_from_slice(&[m as u32, k as u32, n as u32]);
        let words = kernel.pipeline.push_bytes as usize / 4;
        let dispatch = self
            .dispatch(&kernel)
            .push_words(&params[..words])
            .bind_if_used(3, a)
            .bind(0, a)
            .bind(1, b)
            .bind(2, &out)
            .workgroups([x as u32, y as u32, 1]);
        Ok((out, Some(dispatch)))
    }

    /// Convert interleaved RGBA f32 pixels to luminance using Rec. 709 coefficients.
    pub fn grayscale(&self, rgba: &Buffer<f32>) -> Result<Buffer<f32>> {
        self.same(&rgba.gpu, "RGBA input")?;
        if !rgba.len().is_multiple_of(4) {
            return Err(Error::Argument(
                "RGBA requires four values per pixel".into(),
            ));
        }
        let out = self.allocate(rgba.len() / 4)?;
        if !out.is_empty() {
            let kernel = self.linear_kernel(include_str!("../shaders/grayscale.wgsl"))?;
            self.dispatch(&kernel)
                .bind(0, rgba)
                .bind(1, &out)
                .workgroups(self.linear_grid(out.len())?)
                .submit()?;
        }
        Ok(out)
    }

    /// Apply a single-channel 2D convolution with zero padding and odd filter dimensions.
    pub fn convolve(
        &self,
        image: &Buffer<f32>,
        shape: [usize; 2],
        filter: &Buffer<f32>,
        filter_shape: [usize; 2],
    ) -> Result<Buffer<f32>> {
        self.same(&image.gpu, "image")?;
        self.same(&filter.gpu, "filter")?;
        let [w, h] = shape;
        let [fw, fh] = filter_shape;
        if fw % 2 != 1 || fh % 2 != 1 {
            return Err(Error::Argument(
                "filter width and height must be odd".into(),
            ));
        }
        check_len("image", image.len(), elements(w, h)?)?;
        check_len("filter", filter.len(), elements(fw, fh)?)?;
        let out = self.allocate(image.len())?;
        if !out.is_empty() {
            let params = self.upload(&[w as u32, h as u32, fw as u32, fh as u32])?;
            let kernel = self.linear_kernel(include_str!("../shaders/convolve.wgsl"))?;
            self.dispatch(&kernel)
                .bind(0, image)
                .bind(1, filter)
                .bind(2, &out)
                .bind(3, &params)
                .workgroups(self.linear_grid(out.len())?)
                .submit()?;
        }
        Ok(out)
    }

    /// Apply a separable Gaussian blur to a single-channel image with zero padding.
    pub fn gaussian_blur(
        &self,
        image: &Buffer<f32>,
        shape: [usize; 2],
        radius: usize,
        sigma: f32,
    ) -> Result<Buffer<f32>> {
        self.same(&image.gpu, "image")?;
        check_len("image", image.len(), elements(shape[0], shape[1])?)?;
        if !(sigma.is_finite() && sigma > 0.0) {
            return Err(Error::Argument("sigma must be positive and finite".into()));
        }
        if radius == 0 || image.is_empty() {
            let out = self.allocate(image.len())?;
            self.copy_into(image, &out)?;
            return Ok(out);
        }
        let span = radius
            .checked_mul(2)
            .and_then(|width| width.checked_add(1))
            .ok_or_else(|| Error::Argument("Gaussian radius overflow".into()))?;
        limit(
            "Gaussian filter bytes",
            (span as u64).saturating_mul(4),
            self.capabilities()
                .limits
                .max_storage_buffer_binding_size
                .into(),
        )?;
        let mut weights = Vec::with_capacity(span);
        for i in 0..span {
            let x = i.abs_diff(radius) as f64 / f64::from(sigma);
            weights.push((-0.5 * x * x).exp() as f32);
        }
        let sum: f32 = weights.iter().sum();
        for weight in &mut weights {
            *weight /= sum;
        }
        let weights = self.upload(&weights)?;
        let horizontal = self.convolve(image, shape, &weights, [span, 1])?;
        self.convolve(&horizontal, shape, &weights, [1, span])
    }
}

fn elements(x: usize, y: usize) -> Result<usize> {
    x.checked_mul(y)
        .ok_or_else(|| Error::Argument("shape overflow".into()))
}

fn check_len(label: &str, actual: usize, expected: usize) -> Result<()> {
    if actual != expected {
        return Err(Error::Argument(format!(
            "{label} has {actual} elements, expected {expected}"
        )));
    }
    Ok(())
}
