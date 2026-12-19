use std::{
    collections::HashMap,
    fmt::Write,
    ops::{Add, Div, Mul, Sub},
    sync::Arc,
};

use crate::{Buffer, Dispatch, Error, Gpu, Profile, Result, limit};

const MAX_NODES: usize = 256;

/// A lazy, reusable elementwise expression over f32 GPU buffers.
#[derive(Clone)]
pub struct Expr(Arc<Node>);

/// A scalar f32 transform produced by the `kernel!` macro.
#[derive(Clone, Copy)]
pub struct MapKernel {
    parameter: &'static str,
    body: &'static str,
}

impl MapKernel {
    #[doc(hidden)]
    pub const fn from_wgsl(parameter: &'static str, body: &'static str) -> Self {
        Self { parameter, body }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Reduction {
    Sum,
    Max,
    Min,
    Mean,
}

/// Deferred full reduction over a scalar map.
pub struct ReduceExpr(Expr, Reduction);
pub type SumExpr = ReduceExpr;

impl ReduceExpr {
    pub fn eval(&self) -> Result<Buffer<f32>> {
        if let Node::Input(input) = self.0.0.as_ref() {
            return input.gpu.reduce(input, self.1);
        }
        let gpu = self.0.gpu()?;
        gpu.reduce_map(gpu.compile_map(&self.0, None)?, self.1)
    }
}

enum Node {
    Input(Buffer<f32>),
    Scalar(f32),
    Unary(&'static str, Expr),
    Binary(&'static str, Expr, Expr),
    SelectLe(Expr, Expr, Expr, Expr),
    Map(MapKernel, Expr),
}

pub(crate) struct Program {
    pub source: String,
    pub inputs: Vec<Buffer<f32>>,
    pub len: usize,
    pub lanes: usize,
}

struct Lower<'a> {
    gpu: &'a Gpu,
    len: Option<usize>,
    nodes: HashMap<*const Node, usize>,
    inputs: Vec<Buffer<f32>>,
    values: Vec<Scalar>,
    has_map: bool,
}

impl From<&Buffer<f32>> for Expr {
    fn from(value: &Buffer<f32>) -> Self {
        Self(Arc::new(Node::Input(value.clone())))
    }
}

impl From<Buffer<f32>> for Expr {
    fn from(value: Buffer<f32>) -> Self {
        Self(Arc::new(Node::Input(value)))
    }
}

impl From<f32> for Expr {
    fn from(value: f32) -> Self {
        Self(Arc::new(Node::Scalar(value)))
    }
}

macro_rules! binary_operator {
    ($trait:ident, $method:ident, $op:literal) => {
        impl<T: Into<Expr>> $trait<T> for Expr {
            type Output = Expr;
            fn $method(self, rhs: T) -> Expr {
                Expr(Arc::new(Node::Binary($op, self, rhs.into())))
            }
        }
        impl<T: Into<Expr>> $trait<T> for &Buffer<f32> {
            type Output = Expr;
            fn $method(self, rhs: T) -> Expr {
                Expr::from(self).$method(rhs)
            }
        }
        impl<T: Into<Expr>> $trait<T> for Buffer<f32> {
            type Output = Expr;
            fn $method(self, rhs: T) -> Expr {
                Expr::from(self).$method(rhs)
            }
        }
        impl $trait<Expr> for f32 {
            type Output = Expr;
            fn $method(self, rhs: Expr) -> Expr {
                Expr::from(self).$method(rhs)
            }
        }
        impl $trait<&Buffer<f32>> for f32 {
            type Output = Expr;
            fn $method(self, rhs: &Buffer<f32>) -> Expr {
                Expr::from(self).$method(rhs)
            }
        }
    };
}

binary_operator!(Add, add, "+");
binary_operator!(Sub, sub, "-");
binary_operator!(Mul, mul, "*");
binary_operator!(Div, div, "/");

macro_rules! unary {
    ($($name:ident),+) => {
        $(pub fn $name(self) -> Self {
            Self(Arc::new(Node::Unary(stringify!($name), self)))
        })+
    };
}

impl Expr {
    unary!(
        exp, log, sqrt, sin, cos, relu, sigmoid, gelu, abs, tanh, floor, ceil, round, trunc, exp2,
        log2
    );

    /// Evaluate on the device of the input arrays.
    pub fn eval(&self) -> Result<Buffer<f32>> {
        self.gpu()?.eval(self)
    }

    /// Choose a value per element. Unordered comparisons take the false branch.
    pub fn select_le(
        self,
        rhs: impl Into<Expr>,
        yes: impl Into<Expr>,
        no: impl Into<Expr>,
    ) -> Self {
        Self(Arc::new(Node::SelectLe(
            self,
            rhs.into(),
            yes.into(),
            no.into(),
        )))
    }

    pub fn map(self, kernel: MapKernel) -> Self {
        Self(Arc::new(Node::Map(kernel, self)))
    }

    pub fn sum(self) -> SumExpr {
        self.reduce(Reduction::Sum)
    }

    pub fn reduce(self, op: Reduction) -> ReduceExpr {
        ReduceExpr(self, op)
    }
    pub fn mean(self) -> ReduceExpr {
        self.reduce(Reduction::Mean)
    }
    pub fn amax(self) -> ReduceExpr {
        self.reduce(Reduction::Max)
    }
    pub fn amin(self) -> ReduceExpr {
        self.reduce(Reduction::Min)
    }
    pub fn square(self) -> Expr {
        self.clone() * self
    }

    fn gpu(&self) -> Result<&Gpu> {
        let mut pending = vec![self];
        let mut visited = std::collections::HashSet::new();
        while let Some(expr) = pending.pop() {
            if !visited.insert(Arc::as_ptr(&expr.0)) {
                continue;
            }
            match expr.0.as_ref() {
                Node::Input(buffer) => return Ok(&buffer.gpu),
                Node::Unary(_, child) | Node::Map(_, child) => pending.push(child),
                Node::Binary(_, lhs, rhs) => pending.extend([rhs, lhs]),
                Node::SelectLe(a, b, t, f) => pending.extend([f, t, b, a]),
                Node::Scalar(_) => {}
            }
        }
        Err(Error::Argument(
            "use Gpu::eval_n for a scalar-only expression".into(),
        ))
    }

    pub fn max(self, rhs: impl Into<Self>) -> Self {
        Self(Arc::new(Node::Binary("max", self, rhs.into())))
    }

    pub fn min(self, rhs: impl Into<Self>) -> Self {
        Self(Arc::new(Node::Binary("min", self, rhs.into())))
    }
}

impl Buffer<f32> {
    pub fn map(&self, kernel: MapKernel) -> Expr {
        Expr::from(self).map(kernel)
    }

    pub fn sum(&self) -> SumExpr {
        Expr::from(self).sum()
    }
}

// SSA IDs are indices into values. All operands precede their users.
enum Scalar {
    Load(usize),
    Literal(u32),
    Unary(&'static str, usize),
    Binary(&'static str, usize, usize),
    SelectLe(usize, usize, usize, usize),
    Call(MapKernel, usize),
}

pub(crate) struct MapPlan {
    pub inputs: Vec<Buffer<f32>>,
    pub len: usize,
    values: Vec<Scalar>,
    root: usize,
    has_map: bool,
}

impl Lower<'_> {
    fn visit(&mut self, expr: &Expr, depth: usize) -> Result<usize> {
        let key = Arc::as_ptr(&expr.0);
        if let Some(&id) = self.nodes.get(&key) {
            return Ok(id);
        }
        limit(
            "expression nodes",
            (self.nodes.len() + depth + 1) as u64,
            MAX_NODES as u64,
        )?;
        let value = match expr.0.as_ref() {
            Node::Input(buffer) => {
                self.gpu.same(&buffer.gpu, "expression input")?;
                if *self.len.get_or_insert(buffer.len()) != buffer.len() {
                    return Err(Error::Argument(
                        "expression inputs must have equal lengths".into(),
                    ));
                }
                let slot = self
                    .inputs
                    .iter()
                    .position(|other| match (&other.raw, &buffer.raw) {
                        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                        (None, None) => true,
                        _ => false,
                    })
                    .unwrap_or_else(|| {
                        self.inputs.push(buffer.clone());
                        self.inputs.len() - 1
                    });
                Scalar::Load(slot)
            }
            Node::Scalar(value) => {
                if !value.is_finite() {
                    return Err(Error::Argument(
                        "expression constants must be finite".into(),
                    ));
                }
                Scalar::Literal(value.to_bits())
            }
            Node::Unary(op, input) => {
                let id = self.visit(input, depth + 1)?;
                Scalar::Unary(op, id)
            }
            Node::Binary(op, lhs, rhs) => {
                let lhs = self.visit(lhs, depth + 1)?;
                let rhs = self.visit(rhs, depth + 1)?;
                Scalar::Binary(op, lhs, rhs)
            }
            Node::SelectLe(a, b, t, f) => Scalar::SelectLe(
                self.visit(a, depth + 1)?,
                self.visit(b, depth + 1)?,
                self.visit(t, depth + 1)?,
                self.visit(f, depth + 1)?,
            ),
            Node::Map(map, input) => {
                self.has_map = true;
                let input = self.visit(input, depth + 1)?;
                Scalar::Call(*map, input)
            }
        };
        let id = self.nodes.len();
        self.values.push(value);
        self.nodes.insert(key, id);
        Ok(id)
    }
}

impl MapPlan {
    fn wgsl(&self, element: &str) -> String {
        let mut source = format!("alias Value = {element};\n");
        for slot in 0..self.inputs.len() {
            writeln!(
                source,
                "@group(0) @binding({slot}) var<storage, read> input_{slot}: array<Value>;"
            )
            .unwrap();
        }
        let mut code = String::new();
        for (id, scalar) in self.values.iter().enumerate() {
            let value = match scalar {
                Scalar::Load(slot) => format!("input_{slot}[i]"),
                Scalar::Literal(bits) => format!("Value(bitcast<f32>(0x{bits:08x}u))"),
                Scalar::Unary(op, id) => match *op {
                    "relu" => format!("select(v{id}, Value(0.0), v{id} < Value(0.0))"),
                    "sigmoid" => format!("Value(1.0) / (Value(1.0) + exp(-v{id}))"),
                    "gelu" => format!(
                        "0.5 * v{id} * (Value(1.0) + tanh(0.79788456 * (v{id} + 0.044715 * v{id} * v{id} * v{id})))"
                    ),
                    _ => format!("{op}(v{id})"),
                },
                Scalar::Binary(op, lhs, rhs) => match *op {
                    "min" | "max" => format!("{op}(v{lhs}, v{rhs})"),
                    _ => format!("v{lhs} {op} v{rhs}"),
                },
                Scalar::SelectLe(a, b, t, f) => format!("select(v{f}, v{t}, v{a} <= v{b})"),
                Scalar::Call(map, input) => {
                    writeln!(
                        source,
                        "fn map_{id}({}: f32) -> f32 {{ {} }}",
                        map.parameter, map.body
                    )
                    .unwrap();
                    format!("map_{id}(v{input})")
                }
            };
            writeln!(code, "let v{id} = {value};").unwrap();
        }
        writeln!(
            source,
            "fn read_value(i:u32) -> Value {{ {code} return v{}; }}",
            self.root
        )
        .unwrap();
        source
    }

    pub(crate) fn reduction_source(&self) -> String {
        format!(
            "{} @group(0) @binding({}) var<storage, read_write> output: array<f32>;
        fn input_count() -> u32 {{ return arrayLength(&input_0); }}",
            self.wgsl("f32"),
            self.inputs.len()
        )
    }
}

pub(crate) const LINEAR_INDEX: &str = "let i = id.x + id.y * groups.x * workgroup_width;";

impl Gpu {
    /// Evaluate a lazy expression in one dispatch. The first input supplies its length.
    pub fn eval(&self, expr: &Expr) -> Result<Buffer<f32>> {
        self.eval_program(self.lower(expr, None)?)
    }

    /// Evaluate an expression with an explicit output length, including scalar-only expressions.
    pub fn eval_n(&self, expr: &Expr, len: usize) -> Result<Buffer<f32>> {
        self.eval_program(self.lower(expr, Some(len))?)
    }

    /// Evaluate an expression and report timings for its compute pass.
    pub fn eval_profiled(&self, expr: &Expr) -> Result<(Buffer<f32>, Profile)> {
        let program = self.lower(expr, None)?;
        let out = self.allocate(program.len)?;
        let profile = if out.is_empty() {
            self.batch().profile()?
        } else {
            self.expr_dispatch(&program, &out, self.tuned_width(&program))?
                .profile()?
        };
        Ok((out, profile))
    }

    fn eval_program(&self, program: Program) -> Result<Buffer<f32>> {
        let output = self.allocate(program.len)?;
        if !output.is_empty() {
            let width = self.tuned_width(&program);
            self.expr_dispatch(&program, &output, width)?.submit()?;
        }
        Ok(output)
    }

    pub(crate) fn prepare_expression(
        &self,
        expr: &Expr,
        len: Option<usize>,
    ) -> Result<(Buffer<f32>, Option<Dispatch>)> {
        let program = self.lower(expr, len)?;
        let output = self.allocate(program.len)?;
        let command = (!output.is_empty())
            .then(|| self.expr_dispatch(&program, &output, self.tuned_width(&program)))
            .transpose()?;
        Ok((output, command))
    }

    fn compile_map(&self, expr: &Expr, len: Option<usize>) -> Result<MapPlan> {
        let mut lower = Lower {
            gpu: self,
            len,
            nodes: HashMap::new(),
            inputs: Vec::new(),
            values: Vec::new(),
            has_map: false,
        };
        let root = lower.visit(expr, 0)?;
        let len = lower
            .len
            .ok_or_else(|| Error::Argument("use eval_n for a scalar-only expression".into()))?;
        let slots = lower.inputs.len();
        let limits = &self.capabilities().limits;
        limit(
            "storage buffers per compute stage",
            slots as u64 + 1,
            limits.max_storage_buffers_per_shader_stage.into(),
        )?;
        limit(
            "bindings per group",
            slots as u64 + 1,
            limits.max_bindings_per_bind_group.into(),
        )?;
        Ok(MapPlan {
            inputs: lower.inputs,
            len,
            values: lower.values,
            root,
            has_map: lower.has_map,
        })
    }

    pub(crate) fn lower(&self, expr: &Expr, len: Option<usize>) -> Result<Program> {
        let lower = self.compile_map(expr, len)?;
        let len = lower.len;
        let slots = lower.inputs.len();
        let (element, lanes) = if !lower.has_map && len.is_multiple_of(4) && len >= 4096 {
            ("vec4<f32>", 4)
        } else {
            ("f32", 1)
        };
        let mut source = lower.wgsl(element);
        writeln!(
            source,
            "
@group(0) @binding({slots}) var<storage, read_write> output: array<Value>;
override workgroup_width: u32;
@compute @workgroup_size(workgroup_width)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {{
    {LINEAR_INDEX}
    if i >= arrayLength(&output) {{ return; }}
    output[i] = read_value(i);
}}"
        )
        .unwrap();
        Ok(Program {
            source,
            inputs: lower.inputs,
            len,
            lanes,
        })
    }

    pub(crate) fn expr_dispatch(
        &self,
        program: &Program,
        out: &Buffer<f32>,
        width: u32,
    ) -> Result<Dispatch> {
        let kernel = self.kernel_with(
            &program.source,
            "main",
            &[("workgroup_width", width.into())],
        )?;
        let mut command = self.dispatch(&kernel);
        for (slot, input) in program.inputs.iter().enumerate() {
            command = command.bind(slot as u32, input);
        }
        Ok(command
            .bind(program.inputs.len() as u32, out)
            .workgroups(self.grid(program.len.div_ceil(width as usize * program.lanes))?))
    }

    pub(crate) fn grid(&self, groups: usize) -> Result<[u32; 3]> {
        if groups == 0 {
            return Ok([0, 1, 1]);
        }
        let max = self
            .capabilities()
            .limits
            .max_compute_workgroups_per_dimension as usize;
        let x = groups.min(max);
        let y = groups.div_ceil(x);
        limit("workgroups per dimension", y as u64, max as u64)?;
        Ok([x as u32, y as u32, 1])
    }
}
