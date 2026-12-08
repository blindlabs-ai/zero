//! ABI matching and safe/unsafe FFI bridge emission for spliced `zero cargo` kernels.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::asm::LoweredFunction;
use crate::ir::{BufAccess, ElemTy, Function, RegClass};

use super::discover::DiscoveredFn;

/// Exact C-ABI and Rust-bridge call specification for one compiled kernel.
#[derive(Clone, Debug)]
pub struct BridgeFnSpec {
    pub fn_name: String,
    pub symbol_name: String,
    pub extern_decl: String,
    pub call_args: String,
    pub ret_expr: String,
    pub rust_ret_ty: String,
    pub bridge_params: String,
    pub pair_struct: Option<&'static str>,
}

fn abi_ty(ty: ElemTy) -> &'static str {
    match ty {
        ElemTy::Bool => "u8",
        ElemTy::Ptr | ElemTy::MemToken => "u64",
        _ => ty.rust_name(),
    }
}

fn strip_ws(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

fn elem_matches_rust(elem: ElemTy, rust_ty: &str) -> bool {
    let clean = strip_ws(rust_ty);
    match elem {
        ElemTy::U64 => clean == "u64" || clean == "usize",
        ElemTy::I64 => clean == "i64" || clean == "isize",
        _ => clean == elem.rust_name(),
    }
}

fn slice_elem_matches(ty_str: &str, is_mut: bool, elem: ElemTy) -> bool {
    let clean = strip_ws(ty_str);
    let inner = if is_mut {
        clean.strip_prefix("&mut[")
    } else {
        clean.strip_prefix("&[")
    };
    let Some(rest) = inner.and_then(|s| s.strip_suffix(']')) else {
        return false;
    };
    let elem_part = rest.split(';').next().unwrap_or(rest);
    elem_matches_rust(elem, elem_part)
}

fn cast_ret(v: &str, ty: ElemTy, rust_ret: &str) -> String {
    let clean = strip_ws(rust_ret);
    match ty {
        ElemTy::Bool => format!("({v} & 1) != 0"),
        ElemTy::F32 => format!("f32::from_bits({v} as u32)"),
        ElemTy::U64 if clean == "usize" => format!("({v} as usize)"),
        ElemTy::I64 if clean == "isize" => format!("({v} as isize)"),
        _ => format!("({v} as {})", ty.rust_name()),
    }
}

/// Validates parameter/return ABI parity between Rust source `df` and lowered `(func, lf)`.
pub fn build_bridge_spec(
    df: &DiscoveredFn,
    func: &Function,
    lf: &LoweredFunction,
    symbol_name: &str,
) -> Result<BridgeFnSpec, String> {
    if func.params.len() != df.params.len() {
        return Err(format!(
            "param count mismatch for `{}`: src={} ir={}",
            df.fn_name,
            df.params.len(),
            func.params.len()
        ));
    }
    let mut buf_param_names = vec![String::new(); func.bufs.len()];
    let mut scalar_indices = Vec::new();
    let mut bridge_params = String::new();
    for (idx, (sp, ip)) in df.params.iter().zip(&func.params).enumerate() {
        if ip.ty.is_mem_token() {
            return Err("unexpected MemToken param".into());
        }
        if idx > 0 {
            bridge_params.push_str(", ");
        }
        let _ = write!(bridge_params, "{}: {}", sp.name, sp.ty.trim());
        if let Some(bid) = ip.buf {
            let b = func.bufs.get(usize::from(bid)).ok_or("missing buf")?;
            let is_mut = matches!(b.access, BufAccess::MutNoAlias);
            if !slice_elem_matches(&sp.ty, is_mut, b.elem_ty) {
                return Err(format!(
                    "slice type mismatch on `{}` param `{}`: `{}` vs {:?}",
                    df.fn_name, sp.name, sp.ty, b.elem_ty
                ));
            }
            buf_param_names[usize::from(bid)] = sp.name.clone();
        } else {
            if !elem_matches_rust(ip.ty, &sp.ty) {
                return Err(format!(
                    "scalar type mismatch on `{}` param `{}`: `{}` vs {:?}",
                    df.fn_name, sp.name, sp.ty, ip.ty
                ));
            }
            scalar_indices.push((idx, sp.name.clone(), strip_ws(&sp.ty), ip.ty));
        }
    }

    let mut decls = String::new();
    let mut args = String::new();
    let mut push_arg = |decl: String, arg: String| {
        if !decls.is_empty() {
            decls.push_str(", ");
            args.push_str(", ");
        }
        decls.push_str(&decl);
        args.push_str(&arg);
    };

    for (bid, b) in func.bufs.iter().enumerate() {
        let pn = buf_param_names
            .get(bid)
            .filter(|s| !s.is_empty())
            .ok_or("unbound buffer param")?;
        let is_mut = matches!(b.access, BufAccess::MutNoAlias);
        let (pt, mt) = if is_mut {
            ("*mut", "as_mut_ptr")
        } else {
            ("*const", "as_ptr")
        };
        if lf.reg_map.buf_regs.is_empty() || lf.reg_map.buf_regs.contains_key(&(bid as u8)) {
            let at = abi_ty(b.elem_ty);
            let a = if at == b.elem_ty.rust_name() {
                format!("{pn}.{mt}()")
            } else {
                format!("{pn}.{mt}() as {pt} {at}")
            };
            push_arg(format!("b_{bid}: {pt} {at}"), a);
        }
        if lf.buf_dyn_len.get(bid).copied().unwrap_or(false) {
            push_arg(format!("l_{bid}: u64"), format!("{pn}.len() as u64"));
        }
    }

    for (si, (_p_idx, pn, clean_ty, ty)) in scalar_indices.iter().enumerate() {
        let Some(reg) = lf.scalar_param_regs.get(si) else {
            continue;
        };
        if !matches!(reg.class, RegClass::Gpr | RegClass::Vec) {
            continue;
        }
        let at = abi_ty(*ty);
        let arg = if *ty == ElemTy::Bool {
            format!("u8::from({pn})")
        } else if clean_ty == at {
            pn.clone()
        } else {
            format!("{pn} as {at}")
        };
        push_arg(format!("s_{si}: {at}"), arg);
    }

    let call = format!("unsafe {{ {symbol_name}({args}) }}");
    let clean_ret = strip_ws(&df.ret_ty);
    let ret_tys: Vec<ElemTy> = func
        .return_tys
        .iter()
        .copied()
        .filter(|t| !t.is_mem_token())
        .collect();
    let (ret_decl, ret_expr, rust_ret_ty, pair_struct) = match ret_tys.as_slice() {
        [] => {
            if !clean_ret.is_empty() && clean_ret != "()" {
                return Err("return type mismatch: expected unit".into());
            }
            (String::new(), format!("{call};"), "()".to_owned(), None)
        }
        [t] => {
            if !elem_matches_rust(*t, &clean_ret) {
                return Err(format!("return type mismatch: `{}` vs {t:?}", df.ret_ty));
            }
            let at = abi_ty(*t);
            let expr = if *t == ElemTy::Bool {
                format!("({call} & 1) != 0")
            } else if strip_ws(at) == clean_ret {
                call
            } else {
                format!("({call} as {clean_ret})")
            };
            (format!(" -> {at}"), expr, df.ret_ty.trim().to_owned(), None)
        }
        [ElemTy::F32, ElemTy::F32] => {
            if clean_ret != "(f32,f32)" {
                return Err("return tuple mismatch: expected (f32, f32)".into());
            }
            (
                " -> ZeroRetF32Pair".to_owned(),
                format!("let _r = {call}; (_r.0, _r.1)"),
                "(f32, f32)".to_owned(),
                Some("#[repr(C)] pub struct ZeroRetF32Pair(pub f32, pub f32);"),
            )
        }
        [a, b] if *a != ElemTy::F32 && *b != ElemTy::F32 => {
            let expected = format!("({},{})", a.rust_name(), b.rust_name());
            if clean_ret != expected {
                return Err(format!("return tuple mismatch: expected {expected}"));
            }
            (
                " -> ZeroRetPair".to_owned(),
                format!(
                    "let _r = {call}; ({}, {})",
                    cast_ret("_r.0", *a, a.rust_name()),
                    cast_ret("_r.1", *b, b.rust_name())
                ),
                df.ret_ty.trim().to_owned(),
                Some("#[repr(C)] pub struct ZeroRetPair(pub u64, pub u64);"),
            )
        }
        _ => return Err("unsupported multi-value return type".into()),
    };

    Ok(BridgeFnSpec {
        fn_name: df.fn_name.clone(),
        symbol_name: symbol_name.to_owned(),
        extern_decl: format!("fn {symbol_name}({decls}){ret_decl};"),
        call_args: df
            .params
            .iter()
            .map(|p| p.name.as_str())
            .collect::<Vec<_>>()
            .join(", "),
        ret_expr,
        rust_ret_ty,
        bridge_params,
        pair_struct,
    })
}

/// Emits a line-preserving inline `unsafe extern "C"` body when `forbid(unsafe_code)` is absent.
#[must_use]
pub fn emit_inline_unsafe_body(spec: &BridgeFnSpec, orig_newlines: usize) -> String {
    let pair = spec.pair_struct.unwrap_or("");
    let pad = "\n".repeat(orig_newlines);
    format!(
        "{{ {pair} unsafe extern \"C\" {{ {decl} }} {expr}{pad} }}",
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
        "{{ {bridge_crate}::call_{idx}({args}){pad} }}",
        args = spec.call_args
    )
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

    let mut src = String::from("#![no_std]\n");
    let mut seen_pair = [false; 2];
    let mut ext = String::new();
    let mut fns = String::new();
    for (idx, s) in specs.iter().enumerate() {
        if let Some(ps) = s.pair_struct {
            let slot = usize::from(ps.contains("F32"));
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
        let _ = writeln!(
            fns,
            "#[inline]\npub fn call_{idx}({params}){ret} {{\n    {expr}\n}}",
            params = s.bridge_params,
            expr = s.ret_expr
        );
    }
    let _ = writeln!(src, "unsafe extern \"C\" {{\n{ext}}}\n{fns}");
    fs::write(&rs_path, src).map_err(|e| format!("write bridge rs: {e}"))?;

    let out = Command::new(rustc_bin)
        .args([
            "--crate-type",
            "rlib",
            "--edition",
            edition,
            "--crate-name",
            &crate_name,
            "-C",
            "opt-level=3",
            "-A",
            "warnings",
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
