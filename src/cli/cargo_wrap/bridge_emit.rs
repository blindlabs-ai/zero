//! Safe/unsafe FFI bridge codegen and rlib compilation for `zero cargo`.

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::asm::{LoweredFunction, LoweredOp};
use crate::cli::offload_tier as ot;
use crate::ir::{BufAccess, ElemTy, Function};
use crate::monoid::{
    CanonVecAlgebraKind, MonoidEpilogueOp, MonoidVecKind, classify_monoid_theta_raw,
    classify_vec_algebra_raw,
};
use crate::opt::monoid_vec::normalize_monoid_theta_ir;

use super::bridge::BridgeFnSpec;
use super::bridge_epilogue::zero_d0_ret_expr;
pub use super::bridge_epilogue::{PostEpilogueKind, classify_post_epilogue};
pub use super::bridge_tokens::fn_has_inline_attr;
use super::bridge_tokens::{orig_body_refs_file_static, starts_with_inner_attr};
use super::discover::DiscoveredFn;
use super::type_alias::strip_ws;

fn format_inline_binds(spec: &BridgeFnSpec) -> String {
    let mut binds = String::new();
    for (name, expr) in &spec.inline_binds {
        let _ = write!(binds, "let {name} = {expr}; ");
    }
    binds
}

/// Emits a line-preserving inline `unsafe extern "C"` body when `forbid(unsafe_code)` is absent.
#[must_use]
pub fn emit_inline_unsafe_body(spec: &BridgeFnSpec, orig_newlines: usize) -> String {
    let (p, b, d, e) = (
        spec.pair_struct.unwrap_or(""),
        format_inline_binds(spec),
        &spec.extern_decl,
        &spec.ret_expr,
    );
    let pad = "\n".repeat(orig_newlines);
    format!("{{ {p} {b}unsafe extern \"C\" {{ {d} }} {e}{pad} }}")
}

/// Emits a line-preserving safe bridge call body for `#![forbid(unsafe_code)]` crates.
#[must_use]
pub fn emit_safe_bridge_body(
    bridge_crate: &str,
    idx: usize,
    spec: &BridgeFnSpec,
    orig_newlines: usize,
) -> String {
    format!(
        "{{ extern crate {bridge_crate} as __zw; __zw::call_{idx}({}){} }}",
        spec.call_args,
        "\n".repeat(orig_newlines),
    )
}

/// Computes `(min_dyn_len_expr, vec_width)` for packed AVX2 kernels with dynamic slices.
#[must_use]
pub fn build_hybrid_guard(
    func: &Function,
    lf: &LoweredFunction,
    buf_outer_expr: &[String],
) -> Option<(String, usize)> {
    build_hybrid_guards(func, func, lf, buf_outer_expr, "", false).0
}

fn is_first_match_byte_scan(func: &Function, opt_func: &Function) -> bool {
    if func.bufs.len() != 1
        || !matches!(func.bufs[0].elem_ty, ElemTy::U8 | ElemTy::I8)
        || matches!(func.bufs[0].access, BufAccess::MutNoAlias)
    {
        return false;
    }
    let cands = if opt_func.bufs.len() == 1 {
        [opt_func, func]
    } else {
        [func, opt_func]
    };
    for cand in cands {
        if cand.bufs.len() != 1 {
            continue;
        }
        let mut nf = cand.clone();
        let _ = normalize_monoid_theta_ir(&mut nf);
        if let Some(m) = classify_monoid_theta_raw(&nf, None) {
            if matches!(m.kind, MonoidVecKind::BytePredScan { elem_bits: 8 }) {
                return m.epilogue_op == MonoidEpilogueOp::FirstMatchIndexOrBound;
            }
        } else if let Ok(p) = classify_vec_algebra_raw(&nf, None, true)
            && let CanonVecAlgebraKind::BytePredScan(m) = p.kind
        {
            return m.epilogue_op == MonoidEpilogueOp::FirstMatchIndexOrBound;
        }
    }
    false
}

/// Computes `(hybrid_guard, bound_ret_by_guard_len)` for packed dynamic-slice kernels.
#[must_use]
pub fn build_hybrid_guards(
    func: &Function,
    opt_func: &Function,
    lf: &LoweredFunction,
    buf_outer_expr: &[String],
    rust_ret_ty: &str,
    has_post_epilogue: bool,
) -> (Option<(String, usize)>, bool) {
    if lf.packed_info.is_none() && !ot::has_theta_hw_popcnt(lf) && !ot::has_theta_avx2_fma(lf) {
        return (None, false);
    }
    let dl: Vec<String> = func
        .bufs
        .iter()
        .enumerate()
        .filter(|(_, b)| b.known_len().is_none())
        .filter_map(|(i, _)| buf_outer_expr.get(i).filter(|s| !s.is_empty()))
        .map(|e| format!("{e}.len()"))
        .collect();
    let lhs = match dl.as_slice() {
        [a] => a.clone(),
        [a, b] => format!("{a}.min({b})"),
        _ => return (None, false),
    };
    let cutoff = ot::compute_hybrid_cutoff_elems(func, lf, has_post_epilogue);
    if cutoff == 0 {
        return (None, false);
    }
    (
        Some((lhs, cutoff)),
        strip_ws(rust_ret_ty) == "usize" && is_first_match_byte_scan(func, opt_func),
    )
}

/// Returns `true` when IR is a single-slice non-reduction kernel safe for `#[inline]`.
#[must_use]
pub fn ir_allows_inline_wrap(func: &Function, lf: &LoweredFunction) -> bool {
    func.bufs.len() == 1
        && !ot::has_theta_hw_popcnt(lf)
        && !ot::has_theta_avx2_fma(lf)
        && !lf.blocks.iter().any(|b| {
            b.instrs
                .iter()
                .any(|i| matches!(i.op, LoweredOp::SimdHReduceSum { .. }))
        })
}

/// Returns `true` when IR is a multi-slice hardware `popcnt` kernel over `u8` inputs.
#[must_use]
pub fn ir_is_byte_hw_popcnt(func: &Function, lf: &LoweredFunction) -> bool {
    ot::has_theta_hw_popcnt(lf)
        && func.bufs.iter().filter(|b| b.known_len().is_none()).count() >= 2
        && (func.bufs.iter().any(|b| b.elem_ty == ElemTy::U8)
            || lf.buf_elems.iter().any(|t| *t == ElemTy::U8))
}

/// Returns `true` for `pub` single-slice non-reduction leaf predicates (`<= 256` B)
/// without file `static` refs.
#[must_use]
pub fn should_inject_inline(
    df: &DiscoveredFn,
    file_src: &str,
    orig_body: &str,
    ir_allows: bool,
) -> bool {
    df.is_pub
        && ir_allows
        && !df.has_inline_attr
        && !df.has_inline_never_attr
        && !df.is_extern_abi
        && !df.has_no_mangle_or_export
        && orig_body.len() <= 256
        && !orig_body_refs_file_static(file_src, orig_body)
}

/// Returns `true` when `df`/`func` passes the 0D dispatch admissibility gate.
#[must_use]
pub fn is_fn_0d_dispatch_admissible(
    df: &DiscoveredFn,
    func: &Function,
    lowered: &LoweredFunction,
) -> bool {
    let dyn_b = func.bufs.iter().filter(|b| b.known_len().is_none()).count();
    let rets = func.return_tys.iter().filter(|t| !t.is_mem_token()).count();
    if matches!(dyn_b, 1 | 2)
        && ((!df.is_pub && df.has_inline_never_attr)
            || (!df.has_any_pub && !df.has_inline_attr && rets >= 2))
    {
        return false;
    }
    ot::is_0d_dispatch_admissible(func, lowered, df.has_inline_attr)
}

fn inner_guard_len_expr(spec: &BridgeFnSpec, cond_lhs: &str) -> String {
    spec.inline_binds
        .iter()
        .find_map(|(bp, o)| {
            cond_lhs
                .strip_prefix(o.as_str())
                .map(|r| format!("{bp}{r}"))
        })
        .unwrap_or_else(|| cond_lhs.to_owned())
}

fn wrap_bound_ret_expr(spec: &BridgeFnSpec) -> String {
    match (spec.bound_ret_by_guard_len, &spec.hybrid_guard) {
        (true, Some((lhs, _))) => format!(
            "({}).min({})",
            spec.ret_expr,
            inner_guard_len_expr(spec, lhs)
        ),
        _ => spec.ret_expr.clone(),
    }
}

fn ret_sig(spec: &BridgeFnSpec) -> String {
    if spec.rust_ret_ty == "()" {
        String::new()
    } else {
        format!(" -> {}", spec.rust_ret_ty)
    }
}

/// Emits a minimal hybrid `>= vec_width` body with direct guarded FFI/bridge dispatch.
#[must_use]
pub fn emit_hybrid_body(
    bridge_crate: Option<&str>,
    idx: usize,
    spec: &BridgeFnSpec,
    orig_body: &str,
    mask_cutoff: bool,
) -> Option<String> {
    let (cond_lhs, vec_width) = spec.hybrid_guard.as_ref()?;
    let orig_inner = orig_body
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))?;
    if starts_with_inner_attr(orig_inner) {
        return None;
    }
    let epilogue_kind = classify_post_epilogue(spec);
    let (ret, params, args) = (ret_sig(spec), &spec.bridge_params, &spec.hybrid_call_args);
    let cold = |nm: &str, body: &str| {
        format!("#[cold] #[inline(never)] fn {nm}({params}){ret} {{ {body} }} {nm}({args})")
    };
    let fast_expr = if let Some(bc) = bridge_crate {
        if !epilogue_kind.uses_cold_shrink_wrap() {
            format!("extern crate {bc} as __zw; __zw::call_{idx}({args})")
        } else {
            let ca = spec.bridge_param_names.join(", ");
            cold(
                "__zw_cold",
                &format!("extern crate {bc} as __zw; __zw::call_{idx}({ca})"),
            )
        }
    } else {
        let p = spec.pair_struct.unwrap_or("");
        let b = if epilogue_kind.needs_inline_binds() {
            format_inline_binds(spec)
        } else {
            String::new()
        };
        let raw = format!(
            "{p}{b}unsafe extern \"C\" {{ {} }} {}",
            spec.extern_decl,
            wrap_bound_ret_expr(spec)
        );
        if !epilogue_kind.uses_cold_shrink_wrap() {
            raw
        } else {
            cold("__zw_fast", &raw)
        }
    };
    let slow_expr = if !mask_cutoff
        && orig_inner.contains(".contains(")
        && spec.inline_binds.is_empty()
        && !params.is_empty()
        && !params.contains("__zero_self")
        && !params.contains("__zw_")
        && !args.contains(['&', '.'])
        && !orig_inner.contains("self")
        && !orig_inner.contains("Self")
    {
        format!("#[inline(never)] fn __zw_slow({params}){ret} {{ {orig_inner} }} __zw_slow({args})")
    } else {
        orig_inner.to_owned()
    };
    if !mask_cutoff && let Some(zret) = zero_d0_ret_expr(spec, orig_inner) {
        return Some(format!(
            "{{ let __zw_n = {cond_lhs}; if __zw_n == 0 {{ return {zret}; }} if __zw_n >= {vec_width} {{ return {{ {fast_expr} }}; }} {slow_expr} }}"
        ));
    }
    let cond = if mask_cutoff
        && let Some((a, b_rest)) = cond_lhs.split_once(".min(")
        && let Some(b) = b_rest.strip_suffix(')')
    {
        format!("({a} >= {vec_width}) & ({b} >= {vec_width})")
    } else {
        format!("{cond_lhs} >= {vec_width}")
    };
    Some(format!(
        "{{ if {cond} {{ return {{ {fast_expr} }}; }} {slow_expr} }}"
    ))
}

/// Renders the `#![no_std]` Rust bridge source bundled into `lib__zero_wrap_bridge_<hash16>.rlib`.
#[must_use]
pub fn bridge_rlib_source(specs: &[&BridgeFnSpec]) -> String {
    let mut src = String::from("#![no_std]\n");
    let mut seen_pair = [false; 3];
    let mut ext = String::new();
    let mut fns = String::new();
    for (idx, s) in specs.iter().enumerate() {
        if let Some(ps) = s.pair_struct {
            let slot = usize::from(ps.contains("F32")) + 2 * usize::from(ps.contains("ZeroCos3"));
            if !seen_pair[slot] {
                seen_pair[slot] = true;
                let _ = writeln!(src, "{ps}");
            }
        }
        let _ = writeln!(ext, "    {}", s.extern_decl);
        let (ret, expr) = (ret_sig(s), wrap_bound_ret_expr(s));
        let attr = if s.hybrid_guard.is_some() {
            "#[inline(always)]"
        } else {
            "#[inline]"
        };
        let p = &s.bridge_params;
        let _ = writeln!(
            fns,
            "{attr}\npub fn call_{idx}({p}){ret} {{\n    {expr}\n}}"
        );
    }
    let _ = writeln!(src, "unsafe extern \"C\" {{\n{ext}}}\n{fns}");
    src
}

/// Compiles `lib__zero_wrap_bridge_<hash16>.rlib` bundling `libzero_wrap_<hash16>.a`.
pub fn compile_bridge_rlib(
    rustc_bin: &Path,
    edition: &str,
    shadow_dir: &Path,
    out_dir: &Path,
    lib_hash16: &str,
    specs: &[&BridgeFnSpec],
) -> Result<PathBuf, String> {
    let cn = format!("__zero_wrap_bridge_{lib_hash16}");
    let (rs, rlib) = (
        shadow_dir.join("zero_wrap_bridge.rs"),
        out_dir.join(format!("lib{cn}.rlib")),
    );
    fs::write(&rs, bridge_rlib_source(specs)).map_err(|e| format!("write bridge rs: {e}"))?;
    let nat = format!("native={}", shadow_dir.display());
    let lib = format!("static:+bundle=zero_wrap_{lib_hash16}");
    let mut cmd = Command::new(rustc_bin);
    cmd.args(["--crate-type=rlib", "--edition", edition]);
    cmd.args(["--crate-name", &cn, "-Copt-level=3"]);
    cmd.args(["-Crelro-level=partial", "-Awarnings"]);
    cmd.args(["-L", &nat, "-l", &lib, "-o"]);
    let out = cmd
        .args([&rlib, &rs])
        .output()
        .map_err(|e| format!("spawn bridge: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "bridge rlib compile failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(rlib)
}
