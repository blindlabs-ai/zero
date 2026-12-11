//! Safe/unsafe FFI bridge codegen and rlib compilation for `zero cargo`.

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::asm::{LoweredFunction, LoweredOp};
use crate::ir::{BufAccess, ElemTy, Function};
use crate::monoid::{
    CanonVecAlgebraKind, MonoidEpilogueOp, MonoidVecKind, classify_monoid_theta_raw,
    classify_vec_algebra_raw,
};
use crate::opt::monoid_vec::normalize_monoid_theta_ir;

use super::bridge::BridgeFnSpec;
use super::discover::DiscoveredFn;
use super::lex::{TokKind, tokenize_rust, txt};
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
    let pair = spec.pair_struct.unwrap_or("");
    let self_bind = format_inline_binds(spec);
    let pad = "\n".repeat(orig_newlines);
    format!(
        "{{ {pair} {self_bind}unsafe extern \"C\" {{ {decl} }} {expr}{pad} }}",
        decl = spec.extern_decl,
        expr = spec.ret_expr
    )
}

/// Emits a line-preserving safe bridge call body for `#![forbid(unsafe_code)]` crates.
#[must_use]
pub fn emit_safe_bridge_body(
    bridge_crate: &str,
    idx: usize,
    spec: &BridgeFnSpec,
    orig_newlines: usize,
) -> String {
    let pad = "\n".repeat(orig_newlines);
    format!(
        "{{ extern crate {bridge_crate} as __zw; __zw::call_{idx}({args}){pad} }}",
        args = spec.call_args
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

/// Returns `true` when the `fn` item ending at `body_start` carries `#[inline]` or `#[inline(always)]`.
#[must_use]
pub fn fn_has_inline_attr(src: &str, body_start: usize, fn_name: &str) -> bool {
    let prefix = src.get(..body_start).unwrap_or("");
    let toks = tokenize_rust(prefix);
    let (mut dp, mut db, mut dc) = (0isize, 0isize, 0isize);
    let mut fn_idx = None;
    let mut i = toks.len();
    while i > 0 {
        i -= 1;
        match toks[i].kind {
            TokKind::Punct(b')') => dp += 1,
            TokKind::Punct(b'(') => dp -= 1,
            TokKind::Punct(b']') => db += 1,
            TokKind::Punct(b'[') => db -= 1,
            TokKind::Punct(b'}') => dc += 1,
            TokKind::Punct(b'{') => dc -= 1,
            TokKind::Ident
                if dp == 0
                    && db == 0
                    && dc == 0
                    && txt(prefix, &toks[i]) == "fn"
                    && toks
                        .get(i + 1)
                        .is_some_and(|n| n.kind == TokKind::Ident && txt(prefix, n) == fn_name) =>
            {
                fn_idx = Some(i);
                break;
            }
            _ => {}
        }
        if dp < 0 || db < 0 || dc < 0 {
            return false;
        }
    }
    let Some(mut j) = fn_idx else {
        return false;
    };
    while j > 0 {
        j -= 1;
        match toks[j].kind {
            TokKind::Punct(b')') => dp += 1,
            TokKind::Punct(b'(') => dp -= 1,
            TokKind::Punct(b';' | b'{' | b'}') if dp == 0 && db == 0 && dc == 0 => break,
            TokKind::Punct(b'}') => dc += 1,
            TokKind::Punct(b'{') => dc -= 1,
            TokKind::Punct(b']') if dp == 0 && db == 0 && dc == 0 => {
                let close_idx = j;
                let mut depth = 1isize;
                while j > 0 && depth > 0 {
                    j -= 1;
                    match toks[j].kind {
                        TokKind::Punct(b']') => depth += 1,
                        TokKind::Punct(b'[') => depth -= 1,
                        _ => {}
                    }
                }
                if depth != 0 {
                    break;
                }
                if j > 0 && toks[j - 1].kind == TokKind::Punct(b'#') {
                    let inner = &toks[j + 1..close_idx];
                    let is_inline = inner.len() == 1 && txt(prefix, &inner[0]) == "inline";
                    let is_always = inner.len() == 4
                        && txt(prefix, &inner[0]) == "inline"
                        && inner[1].kind == TokKind::Punct(b'(')
                        && txt(prefix, &inner[2]) == "always"
                        && inner[3].kind == TokKind::Punct(b')');
                    if is_inline || is_always {
                        return true;
                    }
                    j -= 1;
                }
            }
            _ => {}
        }
        if dp < 0 || dc < 0 {
            break;
        }
    }
    false
}

fn is_first_match_byte_scan(func: &Function, opt_func: &Function) -> bool {
    if func.bufs.len() != 1
        || !matches!(func.bufs[0].elem_ty, ElemTy::U8 | ElemTy::I8)
        || matches!(func.bufs[0].access, BufAccess::MutNoAlias)
    {
        return false;
    }
    let candidates: [&Function; 2] = if opt_func.bufs.len() == 1 {
        [opt_func, func]
    } else {
        [func, opt_func]
    };
    for cand in candidates {
        if cand.bufs.len() != 1 {
            continue;
        }
        let mut norm_fn = cand.clone();
        let _ = normalize_monoid_theta_ir(&mut norm_fn);
        if let Some(m) = classify_monoid_theta_raw(&norm_fn, None) {
            if matches!(m.kind, MonoidVecKind::BytePredScan { elem_bits: 8 }) {
                return m.epilogue_op == MonoidEpilogueOp::FirstMatchIndexOrBound;
            }
        } else if let Ok(plan) = classify_vec_algebra_raw(&norm_fn, None, true)
            && let CanonVecAlgebraKind::BytePredScan(m) = plan.kind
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
    if lf.packed_info.is_none()
        && !crate::cli::offload_tier::has_theta_hw_popcnt(lf)
        && !crate::cli::offload_tier::has_theta_avx2_fma(lf)
    {
        return (None, false);
    }
    let dyn_lens: Vec<String> = func
        .bufs
        .iter()
        .enumerate()
        .filter(|(_, b)| b.known_len().is_none())
        .filter_map(|(bid, _)| buf_outer_expr.get(bid).filter(|s| !s.is_empty()))
        .map(|e| format!("{e}.len()"))
        .collect();
    let guard_lhs = match dyn_lens.as_slice() {
        [one] => one.clone(),
        [a, b] => format!("{a}.min({b})"),
        _ => return (None, false),
    };
    let cutoff = crate::cli::offload_tier::compute_hybrid_cutoff_elems(func, lf, has_post_epilogue);
    if cutoff == 0 {
        return (None, false);
    }
    let bound_ret = strip_ws(rust_ret_ty) == "usize" && is_first_match_byte_scan(func, opt_func);
    (Some((guard_lhs, cutoff)), bound_ret)
}

fn starts_with_inner_attr(mut s: &str) -> bool {
    loop {
        s = s.trim_start();
        if let Some(rest) = s.strip_prefix("//") {
            s = rest.split_once('\n').map_or("", |(_, tail)| tail);
        } else if let Some(rest) = s.strip_prefix("/*") {
            s = rest.split_once("*/").map_or("", |(_, tail)| tail);
        } else {
            return s.starts_with("#![");
        }
    }
}

/// Returns `true` when IR is a single-slice non-reduction kernel safe for `#[inline]`.
#[must_use]
pub fn ir_allows_inline_wrap(func: &Function, lf: &LoweredFunction) -> bool {
    if func.bufs.len() != 1
        || crate::cli::offload_tier::has_theta_hw_popcnt(lf)
        || crate::cli::offload_tier::has_theta_avx2_fma(lf)
    {
        return false;
    }
    !lf.blocks.iter().any(|b| {
        b.instrs
            .iter()
            .any(|i| matches!(i.op, LoweredOp::SimdHReduceSum { .. }))
    })
}

/// Returns `true` when IR is a multi-slice hardware `popcnt` kernel over `u8` inputs.
#[must_use]
pub fn ir_is_byte_hw_popcnt(func: &Function, lf: &LoweredFunction) -> bool {
    crate::cli::offload_tier::has_theta_hw_popcnt(lf)
        && func.bufs.iter().filter(|b| b.known_len().is_none()).count() >= 2
        && (func.bufs.iter().any(|b| b.elem_ty == ElemTy::U8)
            || lf.buf_elems.iter().any(|t| *t == ElemTy::U8))
}

fn orig_body_refs_file_static(file_src: &str, orig_body: &str) -> bool {
    let ftoks = tokenize_rust(file_src);
    let mut statics = Vec::new();
    for i in 0..ftoks.len() {
        if ftoks[i].kind != TokKind::Ident || txt(file_src, &ftoks[i]) != "static" {
            continue;
        }
        let mut ni = i + 1;
        if ftoks
            .get(ni)
            .is_some_and(|t| t.kind == TokKind::Ident && txt(file_src, t) == "mut")
        {
            ni += 1;
        }
        if let Some(nt) = ftoks.get(ni)
            && nt.kind == TokKind::Ident
            && ftoks
                .get(ni + 1)
                .is_some_and(|t| t.kind == TokKind::Punct(b':'))
        {
            statics.push(txt(file_src, nt));
        }
    }
    if statics.is_empty() {
        return false;
    }
    tokenize_rust(orig_body)
        .iter()
        .any(|t| t.kind == TokKind::Ident && statics.contains(&txt(orig_body, t)))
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

/// Returns `true` when `df`/`func` passes the 0D vacuum admissibility gate.
#[must_use]
pub fn is_fn_0d_vacuum_admissible(
    df: &DiscoveredFn,
    func: &Function,
    lowered: &LoweredFunction,
) -> bool {
    let dyn_bufs = func.bufs.iter().filter(|b| b.known_len().is_none()).count();
    let non_mem_rets = func.return_tys.iter().filter(|t| !t.is_mem_token()).count();
    if matches!(dyn_bufs, 1 | 2)
        && ((!df.is_pub && df.has_inline_never_attr)
            || (!df.has_any_pub && !df.has_inline_attr && non_mem_rets >= 2))
    {
        return false;
    }
    crate::cli::offload_tier::is_0d_vacuum_admissible(func, lowered, df.has_inline_attr)
}

fn inner_guard_len_expr(spec: &BridgeFnSpec, cond_lhs: &str) -> String {
    for (bp, outer) in &spec.inline_binds {
        if let Some(rest) = cond_lhs.strip_prefix(outer.as_str()) {
            return format!("{bp}{rest}");
        }
    }
    cond_lhs.to_owned()
}

fn wrap_bound_ret_expr(spec: &BridgeFnSpec) -> String {
    if spec.bound_ret_by_guard_len
        && let Some((cond_lhs, _)) = &spec.hybrid_guard
    {
        let inner_len = inner_guard_len_expr(spec, cond_lhs);
        return format!("({}).min({inner_len})", spec.ret_expr);
    }
    spec.ret_expr.clone()
}

fn zero_d0_ret_expr(spec: &BridgeFnSpec) -> Option<&'static str> {
    if spec.pair_struct.is_some_and(|p| p.contains("ZeroCos3")) && spec.ret_expr.contains("0.0f32")
    {
        Some("0.0f32")
    } else {
        None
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
    let ret = if spec.rust_ret_ty == "()" {
        String::new()
    } else {
        format!(" -> {}", spec.rust_ret_ty)
    };
    let fast_expr = if let Some(bc) = bridge_crate {
        let cold_args = spec.bridge_param_names.join(", ");
        format!(
            "#[cold] #[inline(never)] fn __zw_cold({params}){ret} {{ extern crate {bc} as __zw; __zw::call_{idx}({cold_args}) }} __zw_cold({args})",
            params = spec.bridge_params,
            args = spec.hybrid_call_args,
        )
    } else {
        let pair = spec.pair_struct.unwrap_or("");
        let inner_expr = wrap_bound_ret_expr(spec);
        format!(
            "#[cold] #[inline(never)] fn __zw_fast({params}){ret} {{ {pair}unsafe extern \"C\" {{ {decl} }} {inner_expr} }} __zw_fast({args})",
            params = spec.bridge_params,
            decl = spec.extern_decl,
            args = spec.hybrid_call_args,
        )
    };
    if !mask_cutoff && let Some(zret) = zero_d0_ret_expr(spec) {
        return Some(format!(
            "{{ let __zw_n = {cond_lhs}; if __zw_n == 0 {{ return {zret}; }} if __zw_n >= {vec_width} {{ return {{ {fast_expr} }}; }} {orig_inner} }}"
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
    let has_slow_loop = orig_inner.contains(".contains(")
        || orig_inner.contains("for ")
        || orig_inner.contains("while ");
    let slow_expr = if !mask_cutoff
        && has_slow_loop
        && spec.inline_binds.is_empty()
        && !spec.bridge_params.is_empty()
        && !spec.bridge_params.contains("__zero_self")
        && !spec.bridge_params.contains("__zw_")
        && !spec.hybrid_call_args.contains(['&', '.'])
        && !orig_inner.contains("self")
        && !orig_inner.contains("Self")
    {
        format!(
            "#[inline(never)] fn __zw_slow({params}){ret} {{ {orig_inner} }} __zw_slow({args})",
            params = spec.bridge_params,
            args = spec.hybrid_call_args,
        )
    } else {
        orig_inner.to_owned()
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
            let slot = if ps.contains("ZeroCos3") {
                2
            } else {
                usize::from(ps.contains("F32"))
            };
            if !seen_pair[slot] {
                seen_pair[slot] = true;
                src.push_str(ps);
                src.push('\n');
            }
        }
        let _ = writeln!(ext, "    {}", s.extern_decl);
        let ret = if s.rust_ret_ty == "()" {
            String::new()
        } else {
            format!(" -> {}", s.rust_ret_ty)
        };
        let attrs = if s.hybrid_guard.is_some() {
            "#[inline(always)]\n"
        } else {
            "#[inline]\n"
        };
        let expr = wrap_bound_ret_expr(s);
        let _ = writeln!(
            fns,
            "{attrs}pub fn call_{idx}({params}){ret} {{\n    {expr}\n}}",
            params = s.bridge_params,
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
    let crate_name = format!("__zero_wrap_bridge_{lib_hash16}");
    let rs_path = shadow_dir.join("zero_wrap_bridge.rs");
    let rlib_path = out_dir.join(format!("lib{crate_name}.rlib"));
    let src = bridge_rlib_source(specs);
    fs::write(&rs_path, src).map_err(|e| format!("write bridge rs: {e}"))?;

    let out = Command::new(rustc_bin)
        .args([
            "--crate-type=rlib",
            "--edition",
            edition,
            "--crate-name",
            &crate_name,
            "-Copt-level=3",
            "-Crelro-level=partial",
            "-Awarnings",
            "-L",
            &format!("native={}", shadow_dir.display()),
            "-l",
            &format!("static:+bundle=zero_wrap_{lib_hash16}"),
            "-o",
        ])
        .arg(&rlib_path)
        .arg(&rs_path)
        .output()
        .map_err(|e| format!("spawn rustc for bridge rlib: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "bridge rlib compile failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(rlib_path)
}
