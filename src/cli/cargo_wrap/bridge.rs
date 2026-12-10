//! ABI matching and safe/unsafe FFI bridge emission for spliced `zero cargo` kernels.

use std::fmt::Write as _;

use crate::asm::LoweredFunction;
use crate::ir::{BufAccess, ElemTy, Function, RegClass};

use super::discover::{CrateTree, DiscoveredFn};
use super::receiver::{bridge_buf_receiver, bridge_scalar_receiver};
use super::struct_receiver::bridge_multi_struct_params;
use super::type_alias::{
    is_imm_str_ref, parse_option_inner, parse_pair_ret, parse_slice_or_array_ref,
    resolve_non_char_ty, resolve_rust_ty, strip_ws,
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
    pub bridge_param_names: Vec<String>,
    pub hybrid_call_args: String,
    pub hybrid_guard: Option<(String, usize)>,
    pub bound_ret_by_guard_len: bool,
    pub has_post_epilogue: bool,
    pub pair_struct: Option<&'static str>,
    pub inline_binds: Vec<(String, String)>,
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
        ElemTy::U64 if clean == "usize" => format!("{v} as usize"),
        ElemTy::I64 if clean == "isize" => format!("{v} as isize"),
        _ => format!("{v} as {}", ty.rust_name()),
    }
}

/// Validates parameter/return ABI parity between Rust source `df` and lowered `(func, lf)`.
pub fn build_bridge_spec(
    tree: &CrateTree,
    df: &DiscoveredFn,
    func: &Function,
    opt_func: &Function,
    lf: &LoweredFunction,
    symbol_name: &str,
) -> Result<BridgeFnSpec, String> {
    let mut buf_param_names = vec![String::new(); func.bufs.len()];
    let mut buf_outer_expr = vec![String::new(); func.bufs.len()];
    let mut buf_read_only = vec![false; func.bufs.len()];
    let mut buf_is_str = vec![false; func.bufs.len()];
    let mut scalar_indices: Vec<(String, ElemTy, ScalarArgKind)> = Vec::new();
    let mut call_args_vec = Vec::with_capacity(func.params.len());
    let mut hybrid_args_vec = Vec::with_capacity(func.params.len());
    let mut bridge_param_names = Vec::with_capacity(func.params.len());
    let mut inline_binds = Vec::new();
    let mut bridge_params = String::new();
    let aliases = &tree.type_aliases;
    let mut push_bp = |name: &str, ty: &str| {
        if !bridge_params.is_empty() {
            bridge_params.push_str(", ");
        }
        let _ = write!(bridge_params, "{name}: {ty}");
        bridge_param_names.push(name.to_owned());
    };
    let mut ir_idx = 0usize;
    for (sp_idx, sp) in df.params.iter().enumerate() {
        if let Some((consumed, bindings)) =
            bridge_multi_struct_params(tree, df, sp_idx, sp, func, ir_idx)
        {
            for b in bindings {
                push_bp(&b.bp_name, &b.bp_ty);
                call_args_vec.push(b.carg.clone());
                hybrid_args_vec.push(b.carg.clone());
                inline_binds.push((b.bp_name.clone(), b.carg.clone()));
                if let Some(bid) = b.buf_id {
                    buf_param_names[usize::from(bid)] = b.bp_name;
                    buf_outer_expr[usize::from(bid)] = b.carg;
                    buf_read_only[usize::from(bid)] = b.read_only_mut_buf;
                } else if let Some((elem_ty, is_char, clean)) = b.scalar_ty {
                    let kind = if is_char {
                        ScalarArgKind::Char
                    } else {
                        ScalarArgKind::Direct(clean)
                    };
                    scalar_indices.push((b.bp_name, elem_ty, kind));
                }
            }
            ir_idx += consumed;
            continue;
        }
        let ip = func
            .params
            .get(ir_idx)
            .ok_or_else(|| format!("param count mismatch for `{}`", df.fn_name))?;
        if ip.ty.is_mem_token() {
            return Err("unexpected MemToken param".into());
        }
        let safe_bp = if sp.name == "self" {
            "__zero_self".to_owned()
        } else {
            sp.name.clone()
        };
        if let Some(bid) = ip.buf {
            let b = func.bufs.get(usize::from(bid)).ok_or("missing buf")?;
            let is_mut = matches!(b.access, BufAccess::MutNoAlias);
            let (bp_name, bp_ty, carg, harg, outer_len_expr) =
                if let Some(rc) = bridge_buf_receiver(tree, df, &sp.name, &sp.ty, b) {
                    let bn = format!("__zw_p{sp_idx}");
                    inline_binds.push((bn.clone(), rc.1.clone()));
                    (bn, rc.0, rc.1.clone(), rc.1.clone(), rc.1)
                } else if !is_mut && b.elem_ty == ElemTy::U8 && is_imm_str_ref(aliases, &sp.ty) {
                    buf_is_str[usize::from(bid)] = true;
                    if sp.name == "self" {
                        inline_binds.push((safe_bp.clone(), sp.name.clone()));
                    }
                    (
                        safe_bp,
                        "&str".to_owned(),
                        sp.name.clone(),
                        sp.name.clone(),
                        sp.name.clone(),
                    )
                } else {
                    let (elem_str, is_fixed) = parse_slice_or_array_ref(&sp.ty, is_mut)
                        .ok_or_else(|| {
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
                    let ha = if is_mut && !is_fixed {
                        format!("&mut *{}", sp.name)
                    } else {
                        ca.clone()
                    };
                    if sp.name == "self" {
                        inline_binds.push((safe_bp.clone(), ca.clone()));
                    }
                    (safe_bp, bp, ca, ha, sp.name.clone())
                };
            push_bp(&bp_name, &bp_ty);
            call_args_vec.push(carg);
            hybrid_args_vec.push(harg);
            buf_param_names[usize::from(bid)] = bp_name;
            buf_outer_expr[usize::from(bid)] = outer_len_expr;
        } else {
            let (bp_name, bp_ty, kind, carg) = if let Some((prim, se)) =
                bridge_scalar_receiver(tree, df, &sp.name, &sp.ty, ip.ty)
            {
                let bn = format!("__zw_p{sp_idx}");
                inline_binds.push((bn.clone(), se.clone()));
                let c = strip_ws(&prim);
                (bn, prim, ScalarArgKind::Direct(c), se)
            } else if let Some(prim) = resolve_rust_ty(aliases, ip.ty, &sp.ty) {
                let c = strip_ws(&prim);
                let k = if ip.ty == ElemTy::U32 && c == "char" {
                    ScalarArgKind::Char
                } else {
                    ScalarArgKind::Direct(c)
                };
                if sp.name == "self" {
                    inline_binds.push((safe_bp.clone(), sp.name.clone()));
                }
                (safe_bp, prim, k, sp.name.clone())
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
                if sp.name == "self" {
                    inline_binds.push((safe_bp.clone(), sp.name.clone()));
                }
                (safe_bp, bt, k, sp.name.clone())
            } else {
                return Err(format!("scalar mismatch `{}` `{}`", df.fn_name, sp.name));
            };
            push_bp(&bp_name, &bp_ty);
            call_args_vec.push(carg.clone());
            hybrid_args_vec.push(carg);
            scalar_indices.push((bp_name, ip.ty, kind));
        }
        ir_idx += 1;
    }
    if ir_idx != func.params.len() {
        return Err(format!(
            "param count mismatch for `{}`: ir_used={} ir={}",
            df.fn_name,
            ir_idx,
            func.params.len()
        ));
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
        let ro_mut = buf_read_only.get(bid).copied().unwrap_or(false);
        let access_expr = if buf_is_str.get(bid).copied().unwrap_or(false) {
            format!("{pn}.as_bytes()")
        } else {
            pn.clone()
        };
        let (pt, mt) = if is_mut {
            ("*mut", "as_mut_ptr")
        } else {
            ("*const", "as_ptr")
        };
        if lf.reg_map.buf_regs.is_empty() || lf.reg_map.buf_regs.contains_key(&(bid as u8)) {
            let at = abi_ty(b.elem_ty);
            let a = if ro_mut {
                format!("{access_expr}.as_ptr() as *mut {at}")
            } else if at == b.elem_ty.rust_name() {
                format!("{access_expr}.{mt}()")
            } else {
                format!("{access_expr}.{mt}() as {pt} {at}")
            };
            push_arg(format!("b_{bid}: {pt} {at}"), a);
        }
        if lf.buf_dyn_len.get(bid).copied().unwrap_or(false) {
            push_arg(
                format!("l_{bid}: u64"),
                format!("{access_expr}.len() as u64"),
            );
        }
    }

    for (si, (pn, ty, kind)) in scalar_indices.iter().enumerate() {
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
                    format!("*{pn} as {at}")
                }
            }
            ScalarArgKind::DerefChar => format!("*{pn} as u32"),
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
                " -> bool".to_owned(),
                format!(
                    "if {call} {{ ::core::option::Option::Some(()) }} else {{ ::core::option::Option::None }}"
                ),
                "::core::option::Option<()>".to_owned(),
                None,
            )
        }
        [t] => {
            let prim_ret = resolve_non_char_ty(aliases, *t, &df.ret_ty)
                .ok_or_else(|| format!("return mismatch: `{}` vs {t:?}", df.ret_ty))?;
            let at = if *t == ElemTy::Bool {
                "bool"
            } else {
                abi_ty(*t)
            };
            let clean_prim = strip_ws(&prim_ret);
            let expr = if *t == ElemTy::Bool || strip_ws(at) == clean_prim {
                call
            } else {
                format!("({call}) as {clean_prim}")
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
                    "let _r = {call}; if (_r.0 as u8) != 0 {{ ::core::option::Option::Some({val_expr}) }} else {{ ::core::option::Option::None }}"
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

    let has_post_epilogue =
        rust_ret_ty.starts_with("::core::option::Option<") || ret_expr.contains(" as f32");
    let (hybrid_guard, bound_ret_by_guard_len) = super::bridge_emit::build_hybrid_guards(
        func,
        opt_func,
        lf,
        &buf_outer_expr,
        &rust_ret_ty,
        has_post_epilogue,
    );

    Ok(BridgeFnSpec {
        fn_name: df.fn_name.clone(),
        symbol_name: symbol_name.to_owned(),
        extern_decl: format!("fn {symbol_name}({decls}){ret_decl};"),
        call_args: call_args_vec.join(", "),
        ret_expr,
        rust_ret_ty,
        bridge_params,
        bridge_param_names,
        hybrid_call_args: hybrid_args_vec.join(", "),
        hybrid_guard,
        bound_ret_by_guard_len,
        has_post_epilogue,
        pair_struct,
        inline_binds,
    })
}
