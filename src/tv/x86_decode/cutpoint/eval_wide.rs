use std::collections::HashMap;

use crate::tv::sexpr::{bv_mask, parse_bv_lit};
use crate::tv::smt2_tactics::{parse_extend_parts, parse_extract_parts};

use super::eval::{DeclInfo, Expr, FastMap};

#[derive(Clone)]
pub(crate) enum EvalVal {
    Bv(u128, u16),
    BvWide([u128; 4], u16),
    Fp32(u32),
    Arr(HashMap<u128, u128>, u64, u16),
    Other,
}

pub(super) fn wide_mask_top(limbs: &mut [u128; 4], w: u16) {
    if w == 0 || w > 512 {
        *limbs = [0; 4];
        return;
    }
    let hi = usize::from((w - 1) / 128);
    let rem = u32::from(w % 128);
    if rem != 0 {
        limbs[hi] &= (1u128 << rem) - 1;
    }
    for slot in &mut limbs[(hi + 1)..] {
        *slot = 0;
    }
}

pub(super) fn eval_to_limbs(v: &EvalVal) -> Option<([u128; 4], u16)> {
    match *v {
        EvalVal::Bv(x, w) if w > 0 && w <= 128 => Some(([x, 0, 0, 0], w)),
        EvalVal::BvWide(l, w) if w > 128 && w <= 512 => Some((l, w)),
        _ => None,
    }
}

pub(super) fn eval_from_limbs(mut limbs: [u128; 4], w: u16) -> EvalVal {
    if w == 0 || w > 512 {
        return EvalVal::Other;
    }
    wide_mask_top(&mut limbs, w);
    if w <= 128 {
        EvalVal::Bv(limbs[0], w)
    } else {
        EvalVal::BvWide(limbs, w)
    }
}

pub(super) fn wide_shl_or(dst: &mut [u128; 4], src: [u128; 4], shift: u16) {
    if shift >= 512 {
        return;
    }
    let word_sh = usize::from(shift / 128);
    let bit_sh = u32::from(shift % 128);
    for (i, &v) in src.iter().enumerate() {
        if v == 0 {
            continue;
        }
        if i + word_sh < 4 {
            dst[i + word_sh] |= v << bit_sh;
        }
        if bit_sh != 0 && i + word_sh + 1 < 4 {
            dst[i + word_sh + 1] |= v >> (128 - bit_sh);
        }
    }
}

pub(super) fn wide_shr(src: [u128; 4], shift: u16) -> [u128; 4] {
    let mut out = [0u128; 4];
    if shift >= 512 {
        return out;
    }
    let word_sh = usize::from(shift / 128);
    let bit_sh = u32::from(shift % 128);
    for i in word_sh..4 {
        let mut v = src[i] >> bit_sh;
        if bit_sh != 0 && i + 1 < 4 {
            v |= src[i + 1] << (128 - bit_sh);
        }
        out[i - word_sh] = v;
    }
    out
}

pub(super) fn parse_wide_bv_lit(e: &Expr) -> Option<([u128; 4], u16)> {
    if let Some((val, w)) = parse_expr_bv_lit(e) {
        return Some(([val, 0, 0, 0], w));
    }
    match e {
        Expr::Atom(s) => {
            if let Some(hex) = s.strip_prefix("#x")
                && !hex.is_empty()
                && hex.len() <= 128
                && hex.bytes().all(|b| b.is_ascii_hexdigit())
            {
                let w = u16::try_from(hex.len() * 4).ok()?;
                let mut limbs = [0u128; 4];
                for (ci, ch) in hex.bytes().rev().enumerate() {
                    let nib = match ch {
                        b'0'..=b'9' => u128::from(ch - b'0'),
                        b'a'..=b'f' => u128::from(ch - b'a' + 10),
                        b'A'..=b'F' => u128::from(ch - b'A' + 10),
                        _ => return None,
                    };
                    limbs[ci / 32] |= nib << ((ci % 32) * 4);
                }
                wide_mask_top(&mut limbs, w);
                return Some((limbs, w));
            }
            if let Some(bits) = s.strip_prefix("#b")
                && !bits.is_empty()
                && bits.len() <= 512
                && bits.bytes().all(|b| b == b'0' || b == b'1')
            {
                let w = u16::try_from(bits.len()).ok()?;
                let mut limbs = [0u128; 4];
                for (bi, ch) in bits.bytes().rev().enumerate() {
                    if ch == b'1' {
                        limbs[bi / 128] |= 1u128 << (bi % 128);
                    }
                }
                wide_mask_top(&mut limbs, w);
                return Some((limbs, w));
            }
            None
        }
        Expr::List(parts) if parts.len() == 3 && parts[0].is_atom("_") => {
            let val = parts[1]
                .as_atom()?
                .strip_prefix("bv")?
                .parse::<u128>()
                .ok()?;
            let w = parts[2].as_atom()?.parse::<u16>().ok()?;
            if (1..=512).contains(&w) {
                let mut limbs = [val, 0, 0, 0];
                wide_mask_top(&mut limbs, w);
                Some((limbs, w))
            } else {
                None
            }
        }
        _ => None,
    }
}

pub(in crate::tv::x86_decode::cutpoint) fn parse_expr_bv_lit(e: &Expr) -> Option<(u128, u16)> {
    match e {
        Expr::Sym(_) => None,
        Expr::Atom(s) => parse_bv_lit(s),
        Expr::List(parts) => {
            if parts.len() == 3 && parts[0].is_atom("_") {
                let val = parts[1]
                    .as_atom()?
                    .strip_prefix("bv")?
                    .parse::<u128>()
                    .ok()?;
                let w = parts[2].as_atom()?.parse::<u16>().ok()?;
                (1..=128).contains(&w).then_some((val & bv_mask(w), w))
            } else {
                None
            }
        }
    }
}

pub(super) fn indexed_parts(head: &Expr) -> Option<&[Expr]> {
    let Expr::List(parts) = head else {
        return None;
    };
    parts
        .first()
        .is_some_and(|h| h.is_atom("_"))
        .then_some(&parts[1..])
}

pub(super) fn parse_indexed_extract(head: &Expr) -> Option<(u16, u16)> {
    let [op, hi_e, lo_e] = indexed_parts(head)? else {
        return None;
    };
    parse_extract_parts(op.as_atom()?, hi_e.as_atom()?, lo_e.as_atom()?)
}

pub(super) fn parse_indexed_extend(head: &Expr) -> Option<(bool, u16)> {
    let [op, amt] = indexed_parts(head)? else {
        return None;
    };
    parse_extend_parts(op.as_atom()?, amt.as_atom()?)
}

fn bv_leading_zeros(val: u128, w: u16) -> u16 {
    let lz = u16::try_from(val.leading_zeros()).unwrap_or(128);
    lz.saturating_sub(128u16.saturating_sub(w)).min(w)
}

/// Strictly syntactic upper-bit zeroing count for `w`-bit bitvectors (`w <= 128`).
pub(super) fn syntactic_zero_upper_bits(
    e: &Expr,
    zext_bits: &[u16],
    decls: &[DeclInfo],
    decl_map: &FastMap<String, usize>,
    target_w: u16,
) -> u16 {
    if target_w == 0 || target_w > 128 {
        return 0;
    }
    if let Some((val, w)) = parse_expr_bv_lit(e)
        && w == target_w
    {
        return bv_leading_zeros(val, w);
    }
    match e {
        Expr::Sym(i) => {
            if decls[*i].bv_width == Some(target_w) {
                zext_bits[*i].min(target_w)
            } else {
                0
            }
        }
        Expr::Atom(s) => decl_map
            .get(s.as_str())
            .filter(|&&i| decls[i].bv_width == Some(target_w))
            .map_or(0, |&i| zext_bits[i].min(target_w)),
        Expr::List(items) if !items.is_empty() => {
            if let Some((false, zb)) = parse_indexed_extend(&items[0])
                && items.len() == 2
            {
                let inner_zb = if target_w > zb {
                    syntactic_zero_upper_bits(&items[1], zext_bits, decls, decl_map, target_w - zb)
                } else {
                    0
                };
                return zb.saturating_add(inner_zb).min(target_w);
            }
            if let Some((hi, 0)) = parse_indexed_extract(&items[0])
                && items.len() == 2
                && hi + 1 == target_w
                && let Some(i) = items[1].sym_idx(decl_map)
                && let Some(iw) = decls[i].bv_width
                && iw >= target_w
            {
                let active = iw.saturating_sub(zext_bits[i]);
                return target_w.saturating_sub(active);
            }
            match items[0].as_atom() {
                Some("bvand") if items.len() == 3 => {
                    let a =
                        syntactic_zero_upper_bits(&items[1], zext_bits, decls, decl_map, target_w);
                    let b =
                        syntactic_zero_upper_bits(&items[2], zext_bits, decls, decl_map, target_w);
                    a.max(b)
                }
                Some("bvlshr") if items.len() == 3 => {
                    if let Some((k, w)) = parse_expr_bv_lit(&items[2])
                        && w == target_w
                    {
                        let base = syntactic_zero_upper_bits(
                            &items[1], zext_bits, decls, decl_map, target_w,
                        );
                        let shift = u16::try_from(k).unwrap_or(target_w).min(target_w);
                        base.saturating_add(shift).min(target_w)
                    } else {
                        0
                    }
                }
                Some("concat") if items.len() >= 3 => {
                    let mut zeros = 0u16;
                    for part in &items[1..] {
                        if let Some((0, w_hi)) = parse_expr_bv_lit(part) {
                            zeros = zeros.saturating_add(w_hi);
                        } else {
                            break;
                        }
                    }
                    zeros.min(target_w)
                }
                Some("bvadd") if items.len() == 3 => {
                    let a =
                        syntactic_zero_upper_bits(&items[1], zext_bits, decls, decl_map, target_w);
                    let b =
                        syntactic_zero_upper_bits(&items[2], zext_bits, decls, decl_map, target_w);
                    a.min(b).saturating_sub(1)
                }
                Some("bvurem") if items.len() == 3 => {
                    if let Some((d, w)) = parse_expr_bv_lit(&items[2])
                        && w == target_w
                        && d > 0
                    {
                        bv_leading_zeros(d - 1, w)
                    } else {
                        0
                    }
                }
                Some("bvudiv") if items.len() == 3 => {
                    if let Some((d, w)) = parse_expr_bv_lit(&items[2])
                        && w == target_w
                        && d > 0
                    {
                        let base = syntactic_zero_upper_bits(
                            &items[1], zext_bits, decls, decl_map, target_w,
                        );
                        let max_a = if base >= target_w {
                            0
                        } else {
                            bv_mask(target_w - base)
                        };
                        bv_leading_zeros(max_a / d, target_w)
                    } else {
                        0
                    }
                }
                Some("ite") if items.len() == 4 => {
                    let t =
                        syntactic_zero_upper_bits(&items[2], zext_bits, decls, decl_map, target_w);
                    let f =
                        syntactic_zero_upper_bits(&items[3], zext_bits, decls, decl_map, target_w);
                    t.min(f)
                }
                _ => 0,
            }
        }
        _ => 0,
    }
}

pub(super) fn syntactic_sext_upper_bits(
    e: &Expr,
    sext_bits: &[u16],
    decls: &[DeclInfo],
    decl_map: &FastMap<String, usize>,
    target_w: u16,
) -> u16 {
    if target_w <= 1 || target_w > 128 {
        return 0;
    }
    match e {
        Expr::Sym(i) => {
            if decls[*i].bv_width == Some(target_w) {
                sext_bits[*i].min(target_w - 1)
            } else {
                0
            }
        }
        Expr::Atom(s) => decl_map
            .get(s.as_str())
            .filter(|&&i| decls[i].bv_width == Some(target_w))
            .map_or(0, |&i| sext_bits[i].min(target_w - 1)),
        Expr::List(items) if items.len() == 2 => {
            if let Some((true, sb)) = parse_indexed_extend(&items[0])
                && sb < target_w
            {
                let inner_sb =
                    syntactic_sext_upper_bits(&items[1], sext_bits, decls, decl_map, target_w - sb);
                sb.saturating_add(inner_sb).min(target_w - 1)
            } else {
                0
            }
        }
        Expr::List(items) if items.len() == 4 && items[0].is_atom("ite") => {
            let t = syntactic_sext_upper_bits(&items[2], sext_bits, decls, decl_map, target_w);
            let f = syntactic_sext_upper_bits(&items[3], sext_bits, decls, decl_map, target_w);
            t.min(f)
        }
        _ => 0,
    }
}
