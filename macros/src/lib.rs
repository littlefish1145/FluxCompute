use std::fmt::Write;

use proc_macro::TokenStream;
use proc_macro2::TokenStream as Tokens;
use quote::{format_ident, quote};
use syn::{
    Expr, ExprClosure, FnArg, Ident, ItemFn, LitInt, Pat, ReturnType, Type, ext::IdentExt,
    parse::Parser, parse_macro_input,
};

mod lower;
use lower::{Lower, error, name, type_name};

/// Compile a Rust-like GPU kernel into WGSL and generate its typed launcher.
///
/// Unbounded loop syntax is rejected during macro expansion.
///
/// ```compile_fail
/// use fluxcompute_macros::gpu_kernel;
///
/// #[gpu_kernel]
/// fn unsupported(x: f32) -> f32 {
///     loop {}
/// }
/// ```
#[proc_macro_attribute]
pub fn gpu_kernel(args: TokenStream, input: TokenStream) -> TokenStream {
    let mut width = None;
    let options = syn::meta::parser(|meta| {
        if !meta.path.is_ident("workgroup") || width.is_some() {
            return Err(meta.error("expected one workgroup = N option"));
        }
        let value: LitInt = meta.value()?.parse()?;
        let value = value.base10_parse::<u32>()?;
        if value == 0 {
            return Err(meta.error("workgroup width must be positive"));
        }
        width = Some(value);
        Ok(())
    });
    if let Err(error) = options.parse(args) {
        return error.to_compile_error().into();
    }
    let function = parse_macro_input!(input as ItemFn);
    expand(function, width.unwrap_or(0))
        .unwrap_or_else(|error| error.to_compile_error())
        .into()
}

/// Compile a single-input f32 transform for `Array::map`.
///
/// Capture host values through kernel parameters. A map closure cannot capture them.
///
/// ```compile_fail
/// use fluxcompute_macros::kernel;
///
/// let scale = 2.0f32;
/// let _ = kernel!(|value| value * scale);
/// ```
#[proc_macro]
pub fn kernel(input: TokenStream) -> TokenStream {
    let closure = parse_macro_input!(input as ExprClosure);
    expand_map(&closure)
        .unwrap_or_else(|error| error.to_compile_error())
        .into()
}

fn expand_map(closure: &ExprClosure) -> syn::Result<Tokens> {
    if closure.inputs.len() != 1
        || closure.asyncness.is_some()
        || closure.movability.is_some()
        || closure.capture.is_some()
        || closure.constness.is_some()
        || closure.lifetimes.is_some()
    {
        return Err(error(
            closure,
            "kernel! expects a single f32 argument without captures",
        ));
    }
    let parameter = match &closure.inputs[0] {
        Pat::Type(pat) if type_name(&pat.ty, false)? == "f32" => &*pat.pat,
        parameter => parameter,
    };
    let Pat::Ident(parameter) = parameter else {
        return Err(error(parameter, "expected a single f32 argument"));
    };
    if parameter.mutability.is_some() || parameter.by_ref.is_some() || parameter.subpat.is_some() {
        return Err(error(parameter, "expected a plain parameter name"));
    }
    if let ReturnType::Type(_, ty) = &closure.output
        && type_name(ty, false)? != "f32"
    {
        return Err(error(ty, "kernel! returns f32"));
    }
    let parameter = name(&parameter.ident);
    let mut lower = Lower::new(false, []);
    let body = match closure.body.as_ref() {
        Expr::Block(value) if value.label.is_none() => lower.block(&value.block, true)?,
        value => format!("return {};", lower.expr(value)?),
    };
    validate(
        closure,
        &format!("fn fc_map({parameter}: f32) -> f32 {{ {body} }}"),
    )?;
    Ok(quote!(::fluxcompute::MapKernel::from_wgsl(#parameter, #body)))
}

struct Param<'a> {
    ty: &'a Type,
    wgsl: &'static str,
    name: String,
    writable: bool,
    index: syn::Index,
    rust: Ident,
}

fn expand(function: ItemFn, width: u32) -> syn::Result<Tokens> {
    let signature = &function.sig;
    if signature.constness.is_some()
        || signature.asyncness.is_some()
        || signature.unsafety.is_some()
        || signature.abi.is_some()
        || !signature.generics.params.is_empty()
        || signature.generics.where_clause.is_some()
        || signature.variadic.is_some()
    {
        return Err(error(
            signature,
            "expected a plain, non-generic kernel function",
        ));
    }
    if signature.inputs.is_empty() {
        return Err(error(signature, "a kernel needs at least one argument"));
    }
    let advanced = signature.inputs.iter().any(
        |param| matches!(param, FnArg::Typed(param) if matches!(*param.ty, Type::Reference(_))),
    );
    let params: Vec<_> = signature
        .inputs
        .iter()
        .enumerate()
        .map(|(index, param)| parse_param(param, index, advanced))
        .collect::<syn::Result<_>>()?;
    let mut lower = Lower::new(advanced, params.iter().map(|param| param.name.clone()));
    let vis = &function.vis;
    let ident = &signature.ident;
    let ty = format_ident!("__FluxKernel_{}", ident.unraw());
    let cfg: Vec<_> = function
        .attrs
        .iter()
        .filter(|attr| attr.path().is_ident("cfg"))
        .collect();
    let docs: Vec<_> = function
        .attrs
        .iter()
        .filter(|attr| attr.path().is_ident("doc"))
        .collect();
    let method = if advanced {
        match &signature.output {
            ReturnType::Default => {}
            ReturnType::Type(_, ty) if matches!(&**ty, Type::Tuple(tuple) if tuple.elems.is_empty()) =>
                {}
            _ => {
                return Err(error(
                    &signature.output,
                    "parallel kernels write outputs through their buffers",
                ));
            }
        }
        let body = lower.block(&function.block, false)?;
        parallel(&function, &params, &body, width, lower.uses_barrier)?
    } else {
        let ReturnType::Type(_, output) = &signature.output else {
            return Err(error(
                signature,
                "elementwise kernels return f32, i32, or u32",
            ));
        };
        let wgsl = type_name(output, false)?;
        let body = lower.block(&function.block, true)?;
        elementwise(&function, &params, output, wgsl, &body, width)?
    };
    Ok(quote! {
        #(#cfg)*
        #[doc(hidden)]
        #[allow(non_camel_case_types)]
        #vis struct #ty {
            _private: (),
        }
        #(#cfg)*
        impl #ty { #method }
        #(#cfg)*
        #(#docs)*
        #[allow(non_upper_case_globals)]
        #vis const #ident: #ty = #ty { _private: () };
    })
}

fn parse_param(param: &FnArg, index: usize, advanced: bool) -> syn::Result<Param<'_>> {
    let FnArg::Typed(param) = param else {
        return Err(error(param, "kernel parameters cannot use self"));
    };
    let Pat::Ident(pat) = &*param.pat else {
        return Err(error(&param.pat, "expected a parameter identifier"));
    };
    if pat.by_ref.is_some() || pat.mutability.is_some() || pat.subpat.is_some() {
        return Err(error(pat, "expected a plain parameter identifier"));
    }
    let (ty, writable) = if advanced {
        let Type::Reference(reference) = &*param.ty else {
            return Err(error(
                &param.ty,
                "parallel parameters use #[read] &[T] or #[write] &mut [T]",
            ));
        };
        let Type::Slice(slice) = &*reference.elem else {
            return Err(error(reference, "parallel parameters require slices"));
        };
        let writable = reference.mutability.is_some();
        let marker = if writable { "write" } else { "read" };
        if param.attrs.len() != 1
            || !param.attrs[0].path().is_ident(marker)
            || !matches!(param.attrs[0].meta, syn::Meta::Path(_))
        {
            return Err(error(param, "use #[read] &[T] or #[write] &mut [T]"));
        }
        (&*slice.elem, writable)
    } else {
        if !param.attrs.is_empty() {
            return Err(error(param, "elementwise parameters are plain scalars"));
        }
        (&*param.ty, false)
    };
    Ok(Param {
        ty,
        wgsl: type_name(ty, false)?,
        name: name(&pat.ident),
        writable,
        index: syn::Index::from(index),
        rust: format_ident!("__flux_arg_{index}"),
    })
}

const ENTRY: &str = "
override workgroup_width: u32;
@compute @workgroup_size(workgroup_width)
fn main(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) fc_local_id: vec3<u32>,
) {
    let fc_index = id.x + id.y * groups.x * workgroup_width;
";

fn elementwise(
    function: &ItemFn,
    params: &[Param<'_>],
    output: &Type,
    output_type: &str,
    body: &str,
    width: u32,
) -> syn::Result<Tokens> {
    let count = params.len() as u32;
    let mut source = String::new();
    let mut formal = Vec::new();
    let mut actual = Vec::new();
    for param in params {
        let Param {
            name, wgsl, index, ..
        } = param;
        let index = index.index;
        writeln!(
            source,
            "@group(0) @binding({index}) var<storage, read> fc_arg_{index}: array<{wgsl}>;"
        )
        .unwrap();
        formal.push(format!("{name}: {wgsl}"));
        actual.push(format!(
            "fc_arg_{index}[min(fc_index, arrayLength(&fc_arg_{index}) - 1u)]"
        ));
    }
    writeln!(
        source,
        "@group(0) @binding({count}) var<storage, read_write> fc_out: array<{output_type}>;"
    )
    .unwrap();
    writeln!(
        source,
        "fn fc_element({}) -> {output_type} {{ {body} }}",
        formal.join(", ")
    )
    .unwrap();
    source.push_str(ENTRY);
    writeln!(
        source,
        "if fc_index >= arrayLength(&fc_out) {{ return; }}
        fc_out[fc_index] = fc_element({});
    }}",
        actual.join(", ")
    )
    .unwrap();
    validate(function, &source)?;
    let ty: Vec<_> = params.iter().map(|param| param.ty).collect();
    let args: Vec<_> = params.iter().map(|param| &param.rust).collect();
    let slot: Vec<_> = params.iter().map(|param| param.index.index).collect();
    Ok(quote! {
        pub fn run(&self, #(#args: impl ::fluxcompute::__dsl::Argument<#ty>),*) -> ::fluxcompute::Result<::fluxcompute::Array<#output>> {
            let mut call = ::fluxcompute::__dsl::Invocation::default();
            #(
                let #args = ::fluxcompute::__dsl::Argument::into_input(#args);
                call.register(&#args)?;
            )*
            let (gpu, len) = call.finish()?;
            let output = ::fluxcompute::__dsl::output(&gpu, len)?;
            if len != 0 {
                let mut command = ::fluxcompute::__dsl::dispatch(&gpu, #source, #width, len, false)?;
                #(
                    command = ::fluxcompute::__dsl::bind(command, #slot, &#args.buffer(&gpu)?);
                )*
                ::fluxcompute::__dsl::bind(command, #count, &output).submit()?;
            }
            Ok(output)
        }
    })
}

fn parallel(
    function: &ItemFn,
    params: &[Param<'_>],
    body: &str,
    width: u32,
    barrier: bool,
) -> syn::Result<Tokens> {
    let mut source = String::new();
    for param in params {
        let Param {
            name,
            wgsl,
            index,
            writable,
            ..
        } = param;
        let index = index.index;
        let access = if *writable { "read_write" } else { "read" };
        writeln!(
            source,
            "@group(0) @binding({index}) var<storage, {access}> {name}: array<{wgsl}>;"
        )
        .unwrap();
    }
    let count = params.len() as u32;
    if !barrier {
        writeln!(
            source,
            "@group(0) @binding({count}) var<storage, read> fc_count: u32;"
        )
        .unwrap();
    }
    source.push_str(ENTRY);
    if !barrier {
        source.push_str("if fc_index >= fc_count { return; }\n");
    }
    writeln!(
        source,
        "
        let fc_global_id = vec3<u32>(fc_index, 0u, 0u);
        let fc_group_id = vec3<u32>(group.x + group.y * groups.x, 0u, 0u);
        {body}
    }}"
    )
    .unwrap();
    validate(function, &source)?;
    let ty = params.iter().map(|param| {
        let ty = param.ty;
        if param.writable {
            quote!(&mut ::fluxcompute::Array<#ty>)
        } else {
            quote!(&::fluxcompute::Array<#ty>)
        }
    });
    let indexes: Vec<_> = params.iter().map(|param| &param.index).collect();
    let slots = indexes.iter().map(|index| index.index);
    let bind_size = (!barrier).then(|| {
        quote! {
            command = ::fluxcompute::__dsl::bind(command, #count, &gpu.upload(&[launch_size])?);
        }
    });
    Ok(quote! {
        pub fn launch(&self, gpu: &::fluxcompute::Gpu, len: usize, args: (#(#ty,)*)) -> ::fluxcompute::Result<::fluxcompute::Submission> {
            #(::fluxcompute::__dsl::check_device(gpu, &*args.#indexes)?;)*
            if len == 0 {
                return gpu.batch().submit();
            }
            let launch_size = u32::try_from(len).map_err(|_| ::fluxcompute::Error::Argument("launch size exceeds u32".into()))?;
            let mut command = ::fluxcompute::__dsl::dispatch(gpu, #source, #width, launch_size as usize, #barrier)?;
            #(command = ::fluxcompute::__dsl::bind(command, #slots, &*args.#indexes);)*
            #bind_size
            command.submit()
        }
    })
}

fn validate(node: impl quote::ToTokens, source: &str) -> syn::Result<()> {
    let module = naga::front::wgsl::parse_str(source)
        .map_err(|error_| error(&node, &error_.emit_to_string(source)))?;
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::default(),
    )
    .validate(&module)
    .map_err(|error_| error(&node, &error_.emit_to_string(source)))?;
    Ok(())
}
