//! ABI matching and safe/unsafe FFI bridge emission for spliced `zero cargo` kernels.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::asm::LoweredFunction;
use crate::ir::{BufAccess, ElemTy, Function, RegClass};

use super::discover::{CrateTree, DiscoveredFn};
use super::receiver::{bridge_buf_receiver, bridge_scalar_receiver};
use super::type_alias::{
    parse_option_inner, parse_pair_ret, parse_slice_or_array_ref, resolve_non_char_ty,
    resolve_rust_ty, strip_ws,
};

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
    pub self_expr: Option<String>,
}

fn abi_ty(ty: ElemTy) -> &'static str {
    match ty {
        ElemTy::Bool => "u8",
        ElemTy::Ptr | ElemTy::MemToken => "u64",
        _ => ty.rust_name(),
    }
}

pub(crate) fn strip_ref_ty(rust_ty: &str) -> Option<(bool, &str)> {
    let mut s = rust_ty.trim().strip_prefix('&')?.trim_start();
    if let Some(after_q) = s.strip_prefix('\'') {
        let len = after_q
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
            .count();
        s = after_q[len..].trim_start();
    }
    if let Some(rest) = s.strip_prefix("mut")
        && rest
            .as_bytes()
            .first()
            .is_none_or(|b| !b.is_ascii_alphanumeric() && *b != b'_')
    {
        return Some((true, rest.trim_start()));
    }
    Some((false, s.trim()))
}

fn strip_imm_ref(rust_ty: &str) -> Option<&str> {
    let (is_mut, target) = strip_ref_ty(rust_ty)?;
    (!is_mut).then_some(target)
}

enum ScalarArgKind {
    Direct(String),
    Char,
    Deref(String),
    DerefChar,
}

fn cast_ret(v: &str, ty: ElemTy, prim_ret: &str) -> String {
    let clean = strip_ws(prim_ret);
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
    tree: &CrateTree,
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
    let mut scalar_indices: Vec<(usize, String, ElemTy, ScalarArgKind)> = Vec::new();
    let mut call_args_vec = Vec::with_capacity(df.params.len());
    let mut self_expr = None;
    let mut bridge_params = String::new();
    let aliases = &tree.type_aliases;
    for (idx, (sp, ip)) in df.params.iter().zip(&func.params).enumerate() {
        if ip.ty.is_mem_token() {
            return Err("unexpected MemToken param".into());
        }
        if idx > 0 {
            bridge_params.push_str(", ");
        }
        let bp_name = if sp.name == "self" {
            "__zero_self"
        } else {
            sp.name.as_str()
        };
        if let Some(bid) = ip.buf {
            let b = func.bufs.get(usize::from(bid)).ok_or("missing buf")?;
            let is_mut = matches!(b.access, BufAccess::MutNoAlias);
            let (bp_ty, carg) = if sp.name == "self"
                && let Some(rc) = bridge_buf_receiver(tree, df, &sp.ty, b)
            {
                self_expr = Some(rc.1.clone());
                rc
            } else {
                let (elem_str, is_fixed) =
                    parse_slice_or_array_ref(&sp.ty, is_mut).ok_or_else(|| {
                        format!("slice type mismatch on `{}` `{}`", df.fn_name, sp.name)
                    })?;
                let elem_prim =
                    resolve_non_char_ty(aliases, b.elem_ty, elem_str).ok_or_else(|| {
                        format!("slice elem mismatch on `{}` `{}`", df.fn_name, sp.name)
                    })?;
                let bp = if is_mut {
                    format!("&mut [{elem_prim}]")
                } else {
                    format!("&[{elem_prim}]")
                };
                let ca = if is_fixed {
                    if is_mut {
                        format!("&mut {}[..]", sp.name)
                    } else {
                        format!("&{}[..]", sp.name)
                    }
                } else {
                    sp.name.clone()
                };
                (bp, ca)
            };
            let _ = write!(bridge_params, "{bp_name}: {bp_ty}");
            call_args_vec.push(carg);
            buf_param_names[usize::from(bid)] = bp_name.to_owned();
        } else {
            let (bp_ty, kind, carg) = if sp.name == "self"
                && let Some((prim, se)) = bridge_scalar_receiver(tree, df, &sp.ty, ip.ty)
            {
                self_expr = Some(se.clone());
                let c = strip_ws(&prim);
                (prim, ScalarArgKind::Direct(c), se)
            } else if let Some(prim) = resolve_rust_ty(aliases, ip.ty, &sp.ty) {
                let c = strip_ws(&prim);
                let k = if ip.ty == ElemTy::U32 && c == "char" {
                    ScalarArgKind::Char
                } else {
                    ScalarArgKind::Direct(c)
                };
                (prim, k, sp.name.clone())
            } else if let Some(inner) = strip_imm_ref(&sp.ty) {
                let Some(prim) = resolve_rust_ty(aliases, ip.ty, inner) else {
                    return Err(format!("scalar mismatch `{}` `{}`", df.fn_name, sp.name));
                };
                let c = strip_ws(&prim);
                let (bt, k) = if ip.ty == ElemTy::U32 && c == "char" {
                    ("&char".to_owned(), ScalarArgKind::DerefChar)
                } else {
                    (format!("&{prim}"), ScalarArgKind::Deref(c))
                };
                (bt, k, sp.name.clone())
            } else {
                return Err(format!("scalar mismatch `{}` `{}`", df.fn_name, sp.name));
            };
            let _ = write!(bridge_params, "{bp_name}: {bp_ty}");
            call_args_vec.push(carg);
            scalar_indices.push((idx, bp_name.to_owned(), ip.ty, kind));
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

    for (si, (_p_idx, pn, ty, kind)) in scalar_indices.iter().enumerate() {
        let Some(reg) = lf.scalar_param_regs.get(si) else {
            continue;
        };
        if !matches!(reg.class, RegClass::Gpr | RegClass::Vec) {
            continue;
        }
        let at = abi_ty(*ty);
        let arg = match kind {
            ScalarArgKind::Direct(clean_ty) => {
                if *ty == ElemTy::Bool {
                    format!("u8::from({pn})")
                } else if clean_ty == at {
                    pn.clone()
                } else {
                    format!("{pn} as {at}")
                }
            }
            ScalarArgKind::Char => format!("{pn} as u32"),
            ScalarArgKind::Deref(clean_inner) => {
                if *ty == ElemTy::Bool {
                    format!("u8::from(*{pn})")
                } else if clean_inner == at {
                    format!("*{pn}")
                } else {
                    format!("(*{pn} as {at})")
                }
            }
            ScalarArgKind::DerefChar => format!("(*{pn} as u32)"),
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
        [ElemTy::Bool]
            if parse_option_inner(&df.ret_ty).is_some_and(|inner| strip_ws(inner) == "()") =>
        {
            (
                " -> u8".to_owned(),
                format!(
                    "if ({call} & 1) != 0 {{ ::core::option::Option::Some(()) }} else {{ ::core::option::Option::None }}"
                ),
                "::core::option::Option<()>".to_owned(),
                None,
            )
        }
        [t] => {
            let prim_ret = resolve_non_char_ty(aliases, *t, &df.ret_ty)
                .ok_or_else(|| format!("return mismatch: `{}` vs {t:?}", df.ret_ty))?;
            let at = abi_ty(*t);
            let clean_prim = strip_ws(&prim_ret);
            let expr = if *t == ElemTy::Bool {
                format!("({call} & 1) != 0")
            } else if strip_ws(at) == clean_prim {
                call
            } else {
                format!("({call} as {clean_prim})")
            };
            (format!(" -> {at}"), expr, prim_ret, None)
        }
        [ElemTy::F32, ElemTy::F32] => {
            if clean_ret != "(f32,f32)" {
                return Err("return tuple mismatch: expected (f32, f32)".into());
            }
            (
                " -> ZeroRetF32Pair".to_owned(),
                format!("let _r = {call}; (_r.0, _r.1)"),
                "(f32, f32)".to_owned(),
                Some("#[repr(C)] struct ZeroRetF32Pair(f32, f32);"),
            )
        }
        [ElemTy::Bool, b] if *b != ElemTy::F32 && parse_option_inner(&df.ret_ty).is_some() => {
            let inner = parse_option_inner(&df.ret_ty).unwrap_or("");
            let prim_inner = resolve_non_char_ty(aliases, *b, inner)
                .ok_or_else(|| format!("return Option mismatch: `{}` vs {b:?}", df.ret_ty))?;
            let val_expr = cast_ret("_r.1", *b, &prim_inner);
            (
                " -> ZeroRetPair".to_owned(),
                format!(
                    "let _r = {call}; if (_r.0 & 1) != 0 {{ ::core::option::Option::Some({val_expr}) }} else {{ ::core::option::Option::None }}"
                ),
                format!("::core::option::Option<{prim_inner}>"),
                Some("#[repr(C)] struct ZeroRetPair(u64, u64);"),
            )
        }
        [a, b] if *a != ElemTy::F32 && *b != ElemTy::F32 => {
            let Some((r0, r1)) = parse_pair_ret(&df.ret_ty) else {
                return Err(format!(
                    "return tuple mismatch: `{}` vs ({a:?}, {b:?})",
                    df.ret_ty
                ));
            };
            let p0 = resolve_non_char_ty(aliases, *a, r0)
                .ok_or_else(|| format!("return tuple mismatch: `{}`", df.ret_ty))?;
            let p1 = resolve_non_char_ty(aliases, *b, r1)
                .ok_or_else(|| format!("return tuple mismatch: `{}`", df.ret_ty))?;
            (
                " -> ZeroRetPair".to_owned(),
                format!(
                    "let _r = {call}; ({}, {})",
                    cast_ret("_r.0", *a, &p0),
                    cast_ret("_r.1", *b, &p1)
                ),
                format!("({p0}, {p1})"),
                Some("#[repr(C)] struct ZeroRetPair(u64, u64);"),
            )
        }
        _ => return Err("unsupported multi-value return type".into()),
    };

    Ok(BridgeFnSpec {
        fn_name: df.fn_name.clone(),
        symbol_name: symbol_name.to_owned(),
        extern_decl: format!("fn {symbol_name}({decls}){ret_decl};"),
        call_args: call_args_vec.join(", "),
        ret_expr,
        rust_ret_ty,
        bridge_params,
        pair_struct,
        self_expr,
    })
}

/// Emits a line-preserving inline `unsafe extern "C"` body when `forbid(unsafe_code)` is absent.
#[must_use]
pub fn emit_inline_unsafe_body(spec: &BridgeFnSpec, orig_newlines: usize) -> String {
    let pair = spec.pair_struct.unwrap_or("");
    let self_bind = if spec.bridge_params.starts_with("__zero_self:") {
        format!(
            "let __zero_self = {}; ",
            spec.self_expr.as_deref().unwrap_or("self")
        )
    } else {
        String::new()
    };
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
