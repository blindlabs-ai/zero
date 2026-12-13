//! C-ABI argument lowering and return-type marshalling for `zero cargo` bridges.

use crate::asm::LoweredFunction;
use crate::ir::{BufAccess, ElemTy, Function, RegClass};

use super::discover::DiscoveredFn;
use super::type_alias::{
    TypeAliasMap, parse_option_inner, parse_pair_ret, resolve_non_char_ty, strip_ws,
};

fn abi_ty(ty: ElemTy) -> &'static str {
    match ty {
        ElemTy::Bool => "u8",
        ElemTy::Ptr | ElemTy::MemToken => "u64",
        _ => ty.rust_name(),
    }
}

pub(super) enum ScalarArgKind {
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
        ElemTy::F64 => format!("f64::from_bits({v})"),
        ElemTy::U64 if clean == "usize" => format!("{v} as usize"),
        ElemTy::I64 if clean == "isize" => format!("{v} as isize"),
        _ => format!("{v} as {}", ty.rust_name()),
    }
}

pub(super) fn build_c_abi_call_args(
    func: &Function,
    lf: &LoweredFunction,
    buf_param_names: &[String],
    buf_read_only: &[bool],
    buf_is_str: &[bool],
    scalar_indices: &[(String, ElemTy, ScalarArgKind)],
) -> Result<(String, String), String> {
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
    Ok((decls, args))
}

pub(super) fn build_bridge_ret_spec(
    aliases: &TypeAliasMap,
    df: &DiscoveredFn,
    func: &Function,
    call: String,
) -> Result<(String, String, String, Option<&'static str>), String> {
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
        [ElemTy::F64, ElemTy::F64] => {
            if clean_ret != "(f64,f64)" {
                return Err("return tuple mismatch: expected (f64, f64)".into());
            }
            (
                " -> ZeroRetF64Pair".to_owned(),
                format!("let _r = {call}; (_r.0, _r.1)"),
                "(f64, f64)".to_owned(),
                Some("#[repr(C)] struct ZeroRetF64Pair(f64, f64);"),
            )
        }
        [ElemTy::Bool, b] if !b.is_float() && parse_option_inner(&df.ret_ty).is_some() => {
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
        [a, b] if !a.is_float() && !b.is_float() => {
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
    Ok((ret_decl, ret_expr, rust_ret_ty, pair_struct))
}
