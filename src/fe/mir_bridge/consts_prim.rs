//! Pure primitive associated constants, layout rvalues (`SizeOf`/`AlignOf`), and ptr/ref helpers.

use super::parse_place::split_top_level_commas;
use super::{MirOperand, MirRvalue};
use crate::fe::parse_i64_lit;
use crate::ir::ElemTy;

pub(super) fn resolve_assoc_prim_const(s: &str) -> Option<MirOperand> {
    let (ty_name, bound) = s.rsplit_once("::")?;
    let clean_ty = strip_std_num_prefix(ty_name);
    match bound.trim() {
        "BITS" => {
            let bits = match clean_ty {
                "u8" | "i8" => 8,
                "u16" | "i16" => 16,
                "u32"
                | "i32"
                | "char"
                | "Ipv4Addr"
                | "net::Ipv4Addr"
                | "net::ip_addr::Ipv4Addr" => 32,
                "u64" | "i64" | "usize" | "isize" => 64,
                "u128" | "i128" | "Ipv6Addr" | "net::Ipv6Addr" | "net::ip_addr::Ipv6Addr" => 128,
                _ => return None,
            };
            Some(MirOperand::ConstInt(bits, ElemTy::U32))
        }
        b @ ("MIN" | "MAX") => {
            let ty = ElemTy::from_rust_name(clean_ty)?;
            let val = match (ty, b) {
                (ElemTy::I8, "MIN") => i64::from(i8::MIN),
                (ElemTy::I8, "MAX") => i64::from(i8::MAX),
                (ElemTy::I16, "MIN") => i64::from(i16::MIN),
                (ElemTy::I16, "MAX") => i64::from(i16::MAX),
                (ElemTy::I32, "MIN") => i64::from(i32::MIN),
                (ElemTy::I32, "MAX") => i64::from(i32::MAX),
                (ElemTy::I64, "MIN") => i64::MIN,
                (ElemTy::I64, "MAX") => i64::MAX,
                (ElemTy::U8, "MAX") => i64::from(u8::MAX),
                (ElemTy::U16, "MAX") => i64::from(u16::MAX),
                (ElemTy::U32, "MAX") => i64::from(u32::MAX),
                (ElemTy::U64, "MAX") => u64::MAX as i64,
                (_, "MIN") => 0,
                _ => i64::MAX,
            };
            Some(MirOperand::ConstInt(val, ty))
        }
        _ => None,
    }
}

fn strip_std_num_prefix(ty_name: &str) -> &str {
    let mut s = ty_name.trim();
    if let Some(inner) = s
        .strip_prefix("core::num::<impl ")
        .or_else(|| s.strip_prefix("std::num::<impl "))
    {
        s = inner.trim_end_matches('>').trim();
    }
    strip_core_or_std(s)
}

pub(super) fn parse_layout_rvalue(s: &str) -> Option<MirRvalue> {
    let (inner, is_align) =
        if let Some(r) = s.strip_prefix("SizeOf(").and_then(|r| r.strip_suffix(')')) {
            (r, false)
        } else if let Some(r) = s.strip_prefix("AlignOf(").and_then(|r| r.strip_suffix(')')) {
            (r, true)
        } else {
            return None;
        };
    let (sz, al) = type_layout_x64(inner, 0)?;
    let v = i64::try_from(if is_align { al } else { sz }).ok()?;
    Some(MirRvalue::Use(MirOperand::ConstInt(v, ElemTy::U64)))
}

fn type_layout_x64(ty_s: &str, depth: usize) -> Option<(usize, usize)> {
    if depth > 16 {
        return None;
    }
    let s = ty_s.trim();
    match s {
        "()" | "!" => return Some((0, 1)),
        "bool" | "u8" | "i8" => return Some((1, 1)),
        "u16" | "i16" => return Some((2, 2)),
        "u32" | "i32" | "f32" | "char" => return Some((4, 4)),
        "u64" | "i64" | "f64" | "usize" | "isize" => return Some((8, 8)),
        "u128" | "i128" => return Some((16, 16)),
        _ => {}
    }
    if let Some((_, target)) = strip_ref_or_raw_ptr(s) {
        return ptr_layout_for_target(target, depth + 1);
    }
    if let Some(inner) = s.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
        let (elem_s, len_s) = split_top_level_semicolon(inner)?;
        let len = usize::try_from(parse_i64_lit(len_s.trim())?).ok()?;
        let (esz, eal) = type_layout_x64(elem_s, depth + 1)?;
        return Some((esz.checked_next_multiple_of(eal)?.checked_mul(len)?, eal));
    }
    if let Some(inner) = s.strip_prefix('(').and_then(|r| r.strip_suffix(')')) {
        let parts = split_top_level_commas(inner);
        return match parts.as_slice() {
            [] => Some((0, 1)),
            [single] => type_layout_x64(single, depth + 1),
            _ => {
                let layouts: Vec<_> = parts
                    .into_iter()
                    .map(|p| type_layout_x64(p, depth + 1))
                    .collect::<Option<_>>()?;
                let max_al = layouts.iter().map(|&(_, al)| al).max().unwrap_or(1);
                if let Some(&(_, nz_al)) = layouts.iter().find(|&&(sz, _)| sz > 0)
                    && layouts
                        .iter()
                        .any(|&(sz, al)| sz > 0 && (al != nz_al || sz % nz_al != 0))
                {
                    return None;
                }
                let total = layouts
                    .iter()
                    .try_fold(0usize, |acc, &(sz, _)| acc.checked_add(sz))?;
                Some((total.checked_next_multiple_of(max_al)?, max_al))
            }
        };
    }
    if let Some(inner) = strip_transparent_wrapper(s) {
        return type_layout_x64(inner, depth + 1);
    }
    if let Some(bits) = parse_nonzero_layout(s) {
        return Some((bits / 8, (bits / 8).min(16)));
    }
    strip_nonnull_target(s).and_then(|inner| ptr_layout_for_target(inner, depth + 1))
}

fn ptr_layout_for_target(target: &str, depth: usize) -> Option<(usize, usize)> {
    let t = target.trim();
    if t == "str"
        || t.strip_prefix('[')
            .and_then(|r| r.strip_suffix(']'))
            .is_some_and(|i| split_top_level_semicolon(i).is_none())
    {
        return Some((16, 8));
    }
    (type_layout_x64(t, depth).is_some()
        || is_known_sized_wrapper(t)
        || t.starts_with("fn(")
        || t.starts_with("unsafe fn("))
    .then_some((8, 8))
}

fn strip_core_or_std(s: &str) -> &str {
    let s = s.trim();
    s.strip_prefix("core::")
        .or_else(|| s.strip_prefix("std::"))
        .unwrap_or(s)
        .trim()
}

fn is_known_sized_wrapper(s: &str) -> bool {
    let clean = strip_core_or_std(s);
    [
        "mem::MaybeUninit<",
        "MaybeUninit<",
        "num::NonZero<",
        "NonZero<",
    ]
    .iter()
    .any(|p| clean.starts_with(p))
        || parse_nonzero_layout(s).is_some()
}

fn strip_transparent_wrapper(s: &str) -> Option<&str> {
    let clean = strip_core_or_std(s);
    for p in [
        "mem::MaybeUninit<",
        "MaybeUninit<",
        "mem::ManuallyDrop<",
        "ManuallyDrop<",
        "cell::Cell<",
        "Cell<",
        "cell::UnsafeCell<",
        "UnsafeCell<",
        "num::NonZero<",
        "NonZero<",
    ] {
        if let Some(inner) = clean.strip_prefix(p).and_then(|r| r.strip_suffix('>')) {
            return Some(inner.trim());
        }
    }
    None
}

fn strip_nonnull_target(s: &str) -> Option<&str> {
    let clean = strip_core_or_std(s);
    clean
        .strip_prefix("ptr::NonNull<")
        .or_else(|| clean.strip_prefix("NonNull<"))
        .and_then(|r| r.strip_suffix('>'))
        .map(str::trim)
}

fn parse_nonzero_layout(s: &str) -> Option<usize> {
    match s.rsplit("::").next().unwrap_or(s).trim() {
        "NonZeroU8" | "NonZeroI8" => Some(8),
        "NonZeroU16" | "NonZeroI16" => Some(16),
        "NonZeroU32" | "NonZeroI32" => Some(32),
        "NonZeroU64" | "NonZeroI64" | "NonZeroUsize" | "NonZeroIsize" => Some(64),
        "NonZeroU128" | "NonZeroI128" => Some(128),
        _ => None,
    }
}

pub(super) fn split_top_level_semicolon(s: &str) -> Option<(&str, &str)> {
    let mut depth = 0usize;
    for (i, ch) in s.char_indices() {
        match ch {
            '(' | '[' | '<' | '{' => depth += 1,
            ')' | ']' | '>' | '}' => depth = depth.saturating_sub(1),
            ';' if depth == 0 => return Some((s[..i].trim(), s[i + 1..].trim())),
            _ => {}
        }
    }
    None
}

pub(super) fn strip_ref_or_raw_ptr(s: &str) -> Option<(bool, &str)> {
    let s = s.trim();
    if let Some(r) = s.strip_prefix("*mut ") {
        return Some((true, r.trim()));
    }
    if let Some(r) = s.strip_prefix("*const ") {
        return Some((false, r.trim()));
    }
    let after = s.strip_prefix('&')?.trim_start();
    if after.starts_with("raw ") || after.starts_with("raw\t") {
        return None;
    }
    let after_lt = match after.strip_prefix('\'') {
        Some(lt) => lt.split_once(char::is_whitespace)?.1.trim_start(),
        None => after,
    };
    if let Some(mr) = after_lt
        .strip_prefix("mut ")
        .or_else(|| after_lt.strip_prefix("mut\t"))
    {
        Some((true, mr.trim()))
    } else {
        (after_lt != "mut").then_some((false, after_lt.trim()))
    }
}

pub(super) fn is_deref_copy_allowed_ty(ty_s: &str, permissive: bool) -> bool {
    let t = ty_s.trim();
    if let Some(r) = t.strip_prefix("*const ") {
        return permissive && !r.trim().is_empty();
    }
    strip_ref_or_raw_ptr(t).is_some_and(|(m, tgt)| !m && !tgt.is_empty() && !tgt.starts_with('*'))
}
