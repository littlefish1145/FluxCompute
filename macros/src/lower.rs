use std::{collections::HashSet, fmt::Write};

use quote::ToTokens;
use syn::{BinOp, Block, Expr, Ident, Lit, Pat, RangeLimits, Stmt, Type, UnOp, ext::IdentExt};

pub fn error(node: impl ToTokens, message: &str) -> syn::Error {
    syn::Error::new_spanned(node, message)
}

pub fn name(ident: &Ident) -> String {
    format!("v_{}", ident.unraw())
}

pub fn type_name(ty: &Type, local: bool) -> syn::Result<&'static str> {
    if let Type::Path(path) = ty
        && let Some(ident) = path.path.get_ident()
    {
        return match ident.to_string().as_str() {
            "f32" => Ok("f32"),
            "i32" => Ok("i32"),
            "u32" => Ok("u32"),
            "bool" if local => Ok("bool"),
            _ => Err(error(
                ty,
                "kernel arrays and scalar parameters use f32, i32, or u32",
            )),
        };
    }
    Err(error(ty, "expected a scalar type"))
}

pub struct Lower {
    buffers: HashSet<String>,
    pub uses_barrier: bool,
    loops: usize,
    advanced: bool,
}

impl Lower {
    pub fn new(advanced: bool, buffers: impl IntoIterator<Item = String>) -> Self {
        Self {
            buffers: buffers.into_iter().collect(),
            uses_barrier: false,
            loops: 0,
            advanced,
        }
    }

    pub fn block(&mut self, block: &Block, returns: bool) -> syn::Result<String> {
        let mut out = String::new();
        for (i, stmt) in block.stmts.iter().enumerate() {
            let code = match stmt {
                Stmt::Local(local) => {
                    let (pat, ty) = match &local.pat {
                        Pat::Type(pat) => (&*pat.pat, format!(": {}", type_name(&pat.ty, true)?)),
                        pat => (pat, String::new()),
                    };
                    let Pat::Ident(pat) = pat else {
                        return Err(error(pat, "expected a local identifier"));
                    };
                    if pat.by_ref.is_some() || pat.subpat.is_some() {
                        return Err(error(pat, "unsupported local pattern"));
                    }
                    let init = local
                        .init
                        .as_ref()
                        .ok_or_else(|| error(local, "kernel locals require an initializer"))?;
                    if init.diverge.is_some() {
                        return Err(error(local, "let-else is unsupported"));
                    }
                    let value = self.expr(&init.expr)?;
                    let storage = if pat.mutability.is_some() {
                        "var"
                    } else {
                        "let"
                    };
                    format!("{storage} {}{ty} = {value};", name(&pat.ident))
                }
                Stmt::Expr(expr, semi) => self.statement(
                    expr,
                    returns && i + 1 == block.stmts.len() && semi.is_none(),
                )?,
                _ => {
                    return Err(error(
                        stmt,
                        "kernel bodies support locals, expressions and control flow",
                    ));
                }
            };
            writeln!(out, "{code}").unwrap();
        }
        Ok(out)
    }

    fn statement(&mut self, expr: &Expr, returns: bool) -> syn::Result<String> {
        match expr {
            Expr::If(branch) => {
                let cond = self.expr(&branch.cond)?;
                let pass = self.block(&branch.then_branch, returns)?;
                let fail = if let Some((_, expr)) = &branch.else_branch {
                    let body = self.statement(expr, returns)?;
                    format!("else {{ {body} }}")
                } else {
                    String::new()
                };
                Ok(format!("if ({cond}) {{ {pass} }} {fail}"))
            }
            Expr::Block(block) if block.label.is_none() => {
                Ok(format!("{{ {} }}", self.block(&block.block, returns)?))
            }
            Expr::Return(value) => match &value.expr {
                Some(value) => self.statement(value, true),
                None => Ok("return;".into()),
            },
            Expr::ForLoop(loop_) if !returns => self.for_loop(loop_),
            Expr::Break(value) if value.expr.is_none() && value.label.is_none() && !returns => {
                Ok("break;".into())
            }
            Expr::Continue(value) if value.label.is_none() && !returns => Ok("continue;".into()),
            Expr::Assign(assign) if !returns => Ok(format!(
                "{} = {};",
                self.expr(&assign.left)?,
                self.expr(&assign.right)?
            )),
            Expr::Binary(binary) if is_assign(&binary.op) && !returns => Ok(format!(
                "{} {} {};",
                self.expr(&binary.left)?,
                binary.op.to_token_stream(),
                self.expr(&binary.right)?
            )),
            Expr::Call(call) if call_name(call).as_deref() == Some("barrier") && !returns => {
                if !self.advanced || !call.args.is_empty() {
                    return Err(error(
                        expr,
                        "barrier() requires a parallel kernel and no arguments",
                    ));
                }
                self.uses_barrier = true;
                Ok("workgroupBarrier();".into())
            }
            value if returns => Ok(format!("return {};", self.expr(value)?)),
            call @ (Expr::Call(_) | Expr::MethodCall(_)) => {
                Ok(format!("_ = {};", self.expr(call)?))
            }
            _ => Err(error(expr, "unsupported kernel statement")),
        }
    }

    fn for_loop(&mut self, loop_: &syn::ExprForLoop) -> syn::Result<String> {
        let (Pat::Ident(pat), Expr::Range(range)) = (&*loop_.pat, &*loop_.expr) else {
            return Err(error(
                loop_,
                "for loops require an identifier and a literal range",
            ));
        };
        if loop_.label.is_some()
            || pat.by_ref.is_some()
            || pat.mutability.is_some()
            || pat.subpat.is_some()
        {
            return Err(error(loop_, "unsupported loop pattern"));
        }
        let start = range.start.as_deref().and_then(integer);
        let end = range.end.as_deref().and_then(integer);
        let (Some((start, unsigned_a)), Some((end, unsigned_b))) = (start, end) else {
            return Err(error(range, "kernel loops require literal integer bounds"));
        };
        let unsigned = unsigned_a || unsigned_b;
        let valid = |bound| {
            if unsigned {
                u32::try_from(bound).is_ok()
            } else {
                i32::try_from(bound).is_ok()
            }
        };
        if !valid(start) || !valid(end) {
            return Err(error(
                range,
                "kernel loop bounds must fit their 32-bit integer type",
            ));
        }
        let inclusive = i64::from(matches!(range.limits, RangeLimits::Closed(_)));
        let count = (end - start + inclusive).max(0);
        if count > 4096 {
            return Err(error(
                range,
                "a kernel loop supports at most 4096 iterations",
            ));
        }
        let suffix = if unsigned { "u" } else { "i" };
        let scalar = if unsigned { "u32" } else { "i32" };
        let id = self.loops;
        self.loops += 1;
        let body = self.block(&loop_.body, false)?;
        Ok(format!(
            "for (var fc_loop_{id} = 0u; fc_loop_{id} < {count}u; fc_loop_{id} += 1u) {{
                 let {} = {start}{suffix} + {scalar}(fc_loop_{id});
                 {body}
             }}",
            name(&pat.ident)
        ))
    }

    pub fn expr(&self, expr: &Expr) -> syn::Result<String> {
        match expr {
            Expr::Path(path) if path.qself.is_none() && path.path.get_ident().is_some() => {
                Ok(name(path.path.get_ident().unwrap()))
            }
            Expr::Lit(value) => match &value.lit {
                Lit::Int(int) => {
                    let n: u64 = int.base10_parse()?;
                    let suffix = match int.suffix() {
                        "" => "",
                        "u32" => "u",
                        "i32" => "i",
                        _ => return Err(error(value, "expected an i32 or u32 literal")),
                    };
                    Ok(format!("{n}{suffix}"))
                }
                Lit::Float(float) if matches!(float.suffix(), "" | "f32") => {
                    let suffix = if float.suffix() == "f32" { "f" } else { "" };
                    Ok(format!("{}{suffix}", float.base10_digits()))
                }
                Lit::Bool(value) => Ok(value.value.to_string()),
                _ => Err(error(value, "unsupported kernel literal")),
            },
            Expr::Binary(binary) if !is_assign(&binary.op) => Ok(format!(
                "({} {} {})",
                self.expr(&binary.left)?,
                binary.op.to_token_stream(),
                self.expr(&binary.right)?,
            )),
            Expr::Unary(unary) => {
                let op = match unary.op {
                    UnOp::Neg(_) => "-",
                    UnOp::Not(_) => "!",
                    _ => return Err(error(unary, "unsupported unary operation")),
                };
                Ok(format!("({op}{})", self.expr(&unary.expr)?))
            }
            Expr::Paren(paren) => Ok(format!("({})", self.expr(&paren.expr)?)),
            Expr::Group(group) => self.expr(&group.expr),
            Expr::Cast(cast) => Ok(format!(
                "{}({})",
                type_name(&cast.ty, true)?,
                self.expr(&cast.expr)?
            )),
            Expr::Index(access) if self.advanced && self.is_buffer(&access.expr) => Ok(format!(
                "{}[{}]",
                self.expr(&access.expr)?,
                self.expr(&access.index)?
            )),
            Expr::Field(field) if self.advanced => {
                let member = field.member.to_token_stream().to_string();
                if !matches!(member.as_str(), "x" | "y" | "z") {
                    return Err(error(field, "expected x, y, or z"));
                }
                Ok(format!("{}.{}", self.expr(&field.base)?, member))
            }
            Expr::Call(call) => {
                let function = call_name(call)
                    .ok_or_else(|| error(call, "kernel calls must name a supported builtin"))?;
                match function.as_str() {
                    "global_id" | "local_id" | "group_id"
                        if self.advanced && call.args.is_empty() =>
                    {
                        Ok(format!("fc_{function}"))
                    }
                    _ => self.math(call, &function, call.args.iter()),
                }
            }
            Expr::MethodCall(call) if call.turbofish.is_none() => {
                if self.advanced
                    && call.method == "len"
                    && call.args.is_empty()
                    && self.is_buffer(&call.receiver)
                {
                    return Ok(format!("arrayLength(&{})", self.expr(&call.receiver)?));
                }
                self.math(
                    call,
                    &call.method.to_string(),
                    std::iter::once(&*call.receiver).chain(call.args.iter()),
                )
            }
            _ => Err(error(expr, "unsupported expression in the GPU DSL")),
        }
    }

    fn is_buffer(&self, expr: &Expr) -> bool {
        matches!(expr, Expr::Path(path) if path.path.get_ident().is_some_and(|ident| self.buffers.contains(&name(ident))))
    }

    fn math<'a>(
        &self,
        node: impl ToTokens,
        function: &str,
        args: impl Iterator<Item = &'a Expr>,
    ) -> syn::Result<String> {
        let (function, count) = match function {
            "powf" | "pow" => ("pow", 2),
            "ln" | "log" => ("log", 1),
            "abs" | "acos" | "asin" | "atan" | "ceil" | "cos" | "exp" | "exp2" | "floor"
            | "fract" | "log2" | "round" | "sign" | "sin" | "sqrt" | "tan" | "tanh" | "trunc" => {
                (function, 1)
            }
            "max" | "min" | "atan2" => (function, 2),
            "clamp" | "fma" => (function, 3),
            "mul_add" => ("fma", 3),
            _ => return Err(error(node, "unsupported call in the GPU DSL")),
        };
        let args = args
            .map(|arg| self.expr(arg))
            .collect::<syn::Result<Vec<_>>>()?;
        if args.len() != count {
            return Err(error(node, "invalid argument count for GPU builtin"));
        }
        Ok(format!("{function}({})", args.join(", ")))
    }
}

fn integer(expr: &Expr) -> Option<(i64, bool)> {
    match expr {
        Expr::Lit(value) => match &value.lit {
            Lit::Int(value) if matches!(value.suffix(), "" | "i32" | "u32") => {
                Some((value.base10_parse().ok()?, value.suffix() == "u32"))
            }
            _ => None,
        },
        Expr::Unary(unary) if matches!(unary.op, UnOp::Neg(_)) => {
            let (value, false) = integer(&unary.expr)? else {
                return None;
            };
            Some((value.checked_neg()?, false))
        }
        _ => None,
    }
}

fn call_name(call: &syn::ExprCall) -> Option<String> {
    let Expr::Path(path) = call.func.as_ref() else {
        return None;
    };
    path.path.get_ident().map(ToString::to_string)
}

fn is_assign(op: &BinOp) -> bool {
    matches!(
        op,
        BinOp::AddAssign(_)
            | BinOp::SubAssign(_)
            | BinOp::MulAssign(_)
            | BinOp::DivAssign(_)
            | BinOp::RemAssign(_)
            | BinOp::BitXorAssign(_)
            | BinOp::BitAndAssign(_)
            | BinOp::BitOrAssign(_)
            | BinOp::ShlAssign(_)
            | BinOp::ShrAssign(_)
    )
}
