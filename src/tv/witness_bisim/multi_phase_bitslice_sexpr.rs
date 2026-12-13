//! S-expression width inference, `concat` slicing, and 1-bit popcount leaf collection
//! for `multi_phase_bitslice` (`+0` TCB).

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};

use crate::tv::sexpr::{SExpr, format_sexpr, parse_sexpr_bv_lit};

pub(super) fn parse_extract_bounds(op: &SExpr<'_>) -> Option<(u16, u16)> {
    let SExpr::List(p) = op else {
        return None;
    };
    if p.len() == 4 && p[0].is_atom("_") && p[1].is_atom("extract") {
        let hi = p[2].as_atom()?.parse::<u16>().ok()?;
        let lo = p[3].as_atom()?.parse::<u16>().ok()?;
        return Some((hi, lo));
    }
    None
}

pub(super) fn parse_zext_extra(op: &SExpr<'_>) -> Option<u16> {
    let SExpr::List(p) = op else {
        return None;
    };
    if p.len() == 3 && p[0].is_atom("_") && p[1].is_atom("zero_extend") {
        return p[2].as_atom()?.parse::<u16>().ok();
    }
    None
}

pub(super) fn parse_defs<'a>(
    cmds: &'a [SExpr<'a>],
) -> (
    HashMap<&'a str, &'a SExpr<'a>>,
    HashMap<&'a str, u16>,
    HashMap<&'a str, u16>,
) {
    let mut defs = HashMap::new();
    let mut widths = HashMap::new();
    let mut arr_widths = HashMap::new();
    for cmd in cmds {
        let SExpr::List(items) = cmd else {
            continue;
        };
        if items.len() == 3
            && items[0].is_atom("declare-const")
            && let Some(nm) = items[1].borrowed_atom()
            && let SExpr::List(s) = &items[2]
        {
            if s.len() == 3
                && s[0].is_atom("_")
                && s[1].is_atom("BitVec")
                && let Some(Ok(w)) = s[2].as_atom().map(str::parse::<u16>)
            {
                widths.insert(nm, w);
            } else if s.len() == 3
                && s[0].is_atom("Array")
                && let SExpr::List(vs) = &s[2]
                && vs.len() == 3
                && vs[0].is_atom("_")
                && vs[1].is_atom("BitVec")
                && let Some(Ok(w)) = vs[2].as_atom().map(str::parse::<u16>)
            {
                arr_widths.insert(nm, w);
            }
        } else if items.len() == 2
            && items[0].is_atom("assert")
            && let SExpr::List(eq) = &items[1]
            && eq.len() == 3
            && eq[0].is_atom("=")
            && let Some(lhs) = eq[1].borrowed_atom()
        {
            defs.insert(lhs, &eq[2]);
        }
    }
    (defs, widths, arr_widths)
}

pub(super) fn infer_w<'a>(
    node: &SExpr<'_>,
    defs: &HashMap<&'a str, &'a SExpr<'a>>,
    widths: &HashMap<&'a str, u16>,
    arr_widths: &HashMap<&'a str, u16>,
    depth: u16,
) -> Option<u16> {
    if depth > 256 {
        return None;
    }
    if let Some((_, w)) = parse_sexpr_bv_lit(node) {
        return Some(w);
    }
    match node {
        SExpr::Atom(s) => {
            if let Some(&w) = widths.get(s.as_ref()) {
                return Some(w);
            }
            let &rhs = defs.get(s.as_ref())?;
            infer_w(rhs, defs, widths, arr_widths, depth + 1)
        }
        SExpr::List(items) => {
            if items.len() == 3 && items[0].is_atom("select") {
                return items[1].as_atom().and_then(|a| arr_widths.get(a).copied());
            }
            if items.len() == 2 {
                if let Some((hi, lo)) = parse_extract_bounds(&items[0]) {
                    return Some(hi.checked_sub(lo)? + 1);
                }
                if let Some(ex) = parse_zext_extra(&items[0]) {
                    return infer_w(&items[1], defs, widths, arr_widths, depth + 1)?
                        .checked_add(ex);
                }
            }
            if items.len() >= 2 && items[0].is_atom("concat") {
                let mut sum = 0u16;
                for c in &items[1..] {
                    sum = sum.checked_add(infer_w(c, defs, widths, arr_widths, depth + 1)?)?;
                }
                return Some(sum);
            }
            if items.len() >= 2
                && let Some(op) = items[0].as_atom()
                && matches!(
                    op,
                    "bvadd" | "bvsub" | "bvxor" | "bvand" | "bvor" | "bvlshr" | "bvshl" | "bvnot"
                )
            {
                return infer_w(&items[1], defs, widths, arr_widths, depth + 1);
            }
            None
        }
    }
}

pub(super) fn slice_concat<'a>(
    node: &'a SExpr<'a>,
    hi: u16,
    lo: u16,
    defs: &HashMap<&'a str, &'a SExpr<'a>>,
    widths: &HashMap<&'a str, u16>,
    arr_widths: &HashMap<&'a str, u16>,
    depth: u16,
) -> Option<(&'a SExpr<'a>, u16, u16)> {
    if depth > 256 {
        return None;
    }
    if lo == 0 && infer_w(node, defs, widths, arr_widths, 0) == Some(hi + 1) {
        return Some((node, hi, 0));
    }
    match node {
        SExpr::Atom(s) => {
            let &rhs = defs.get(s.as_ref())?;
            slice_concat(rhs, hi, lo, defs, widths, arr_widths, depth + 1)
        }
        SExpr::List(items) if items.len() >= 2 && items[0].is_atom("concat") => {
            let mut cur_lo = 0u16;
            for part in items[1..].iter().rev() {
                let pw = infer_w(part, defs, widths, arr_widths, 0)?;
                let cur_hi = cur_lo + pw - 1;
                if lo >= cur_lo && hi <= cur_hi {
                    let sub_lo = lo - cur_lo;
                    let sub_hi = hi - cur_lo;
                    if sub_lo == 0 && sub_hi + 1 == pw {
                        return Some((part, sub_hi, sub_lo));
                    }
                    if let Some(deeper) =
                        slice_concat(part, sub_hi, sub_lo, defs, widths, arr_widths, depth + 1)
                    {
                        return Some(deeper);
                    }
                    return Some((part, sub_hi, sub_lo));
                }
                cur_lo += pw;
            }
            None
        }
        SExpr::List(items) if items.len() == 2 => {
            if let Some((ehi, elo)) = parse_extract_bounds(&items[0]) {
                let nlo = elo + lo;
                let nhi = elo + hi;
                if nhi <= ehi {
                    if let Some(deeper) =
                        slice_concat(&items[1], nhi, nlo, defs, widths, arr_widths, depth + 1)
                    {
                        return Some(deeper);
                    }
                    return Some((&items[1], nhi, nlo));
                }
            }
            if parse_zext_extra(&items[0]).is_some() {
                let inner_w = infer_w(&items[1], defs, widths, arr_widths, 0)?;
                if hi < inner_w {
                    if let Some(deeper) =
                        slice_concat(&items[1], hi, lo, defs, widths, arr_widths, depth + 1)
                    {
                        return Some(deeper);
                    }
                    return Some((&items[1], hi, lo));
                }
            }
            None
        }
        _ => None,
    }
}

pub(super) fn eval_idx_off<'a>(
    node: &SExpr<'_>,
    hw_ri_bv: &str,
    ir_ri_bv: &str,
    defs: &HashMap<&'a str, &'a SExpr<'a>>,
    active: &mut HashSet<&'a str>,
) -> Option<i64> {
    if let Some((v, _)) = parse_sexpr_bv_lit(node) {
        return i64::try_from(v).ok();
    }
    match node {
        SExpr::Atom(s) => {
            let nm = s.as_ref();
            if nm == hw_ri_bv || nm == ir_ri_bv {
                return Some(0);
            }
            let (&k, &rhs) = defs.get_key_value(nm)?;
            if !active.insert(k) {
                return None;
            }
            let res = eval_idx_off(rhs, hw_ri_bv, ir_ri_bv, defs, active);
            active.remove(k);
            res
        }
        SExpr::List(items) if items.len() >= 3 && items[0].is_atom("bvadd") => {
            let mut sum = 0i64;
            for child in &items[1..] {
                sum = sum.checked_add(eval_idx_off(child, hw_ri_bv, ir_ri_bv, defs, active)?)?;
            }
            Some(sum)
        }
        SExpr::List(items) if items.len() == 3 && items[0].is_atom("bvsub") => {
            let a = eval_idx_off(&items[1], hw_ri_bv, ir_ri_bv, defs, active)?;
            let b = eval_idx_off(&items[2], hw_ri_bv, ir_ri_bv, defs, active)?;
            a.checked_sub(b)
        }
        SExpr::List(items) if items.len() == 3 && items[0].is_atom("bvmul") => {
            let a = eval_idx_off(&items[1], hw_ri_bv, ir_ri_bv, defs, active)?;
            let b = eval_idx_off(&items[2], hw_ri_bv, ir_ri_bv, defs, active)?;
            a.checked_mul(b)
        }
        SExpr::List(items) if items.len() == 3 && items[0].is_atom("bvlshr") => {
            let a = eval_idx_off(&items[1], hw_ri_bv, ir_ri_bv, defs, active)?;
            let (sh, _) = parse_sexpr_bv_lit(&items[2])?;
            let sh32 = u32::try_from(sh).ok()?;
            if sh32 < 64 { Some(a >> sh32) } else { Some(0) }
        }
        _ => None,
    }
}

fn collect_u8_bit_leaves<'a>(
    node: &'a SExpr<'a>,
    defs: &HashMap<&'a str, &'a SExpr<'a>>,
    widths: &HashMap<&'a str, u16>,
    arr_widths: &HashMap<&'a str, u16>,
    out: &mut Vec<String>,
    depth: u8,
) -> bool {
    if depth > 48 || out.len() > 255 {
        return false;
    }
    if let Some((0, _)) = parse_sexpr_bv_lit(node) {
        return true;
    }
    match node {
        SExpr::Atom(s) => {
            let Some(&rhs) = defs.get(s.as_ref()) else {
                return false;
            };
            collect_u8_bit_leaves(rhs, defs, widths, arr_widths, out, depth + 1)
        }
        SExpr::List(items) => {
            if items.len() >= 3 && items[0].is_atom("bvadd") {
                return items[1..]
                    .iter()
                    .all(|a| collect_u8_bit_leaves(a, defs, widths, arr_widths, out, depth + 1));
            }
            if items.len() == 2 && parse_zext_extra(&items[0]) == Some(7) {
                if infer_w(&items[1], defs, widths, arr_widths, 0) != Some(1) || out.len() >= 255 {
                    return false;
                }
                out.push(format_sexpr(&items[1]));
                return true;
            }
            if items.len() == 2
                && let Some((hi, lo)) = parse_extract_bounds(&items[0])
                && hi - lo + 1 == 8
                && let Some((part, shi, slo)) =
                    slice_concat(&items[1], hi, lo, defs, widths, arr_widths, 0)
                && slo == 0
                && shi == 7
                && infer_w(part, defs, widths, arr_widths, 0) == Some(8)
            {
                return collect_u8_bit_leaves(part, defs, widths, arr_widths, out, depth + 1);
            }
            false
        }
    }
}

fn unwrap_bvadd_pair<'a>(
    node: &'a SExpr<'a>,
    defs: &HashMap<&'a str, &'a SExpr<'a>>,
    widths: &HashMap<&'a str, u16>,
    arr_widths: &HashMap<&'a str, u16>,
    depth: u8,
) -> Option<(&'a SExpr<'a>, &'a SExpr<'a>)> {
    if depth > 24 {
        return None;
    }
    match node {
        SExpr::Atom(s) => {
            unwrap_bvadd_pair(defs.get(s.as_ref())?, defs, widths, arr_widths, depth + 1)
        }
        SExpr::List(items) if items.len() == 3 && items[0].is_atom("bvadd") => {
            Some((&items[1], &items[2]))
        }
        SExpr::List(items) if items.len() == 2 => {
            if let Some((hi, lo)) = parse_extract_bounds(&items[0])
                && let Some((part, shi, slo)) =
                    slice_concat(&items[1], hi, lo, defs, widths, arr_widths, 0)
                && slo == 0
                && shi == hi - lo
            {
                return unwrap_bvadd_pair(part, defs, widths, arr_widths, depth + 1);
            }
            None
        }
        _ => None,
    }
}

fn same_lane_expr<'a>(
    a: &'a SExpr<'a>,
    b: &'a SExpr<'a>,
    defs: &HashMap<&'a str, &'a SExpr<'a>>,
    widths: &HashMap<&'a str, u16>,
    arr_widths: &HashMap<&'a str, u16>,
) -> bool {
    if format_sexpr(a) == format_sexpr(b) {
        return true;
    }
    if let SExpr::Atom(s) = a
        && let Some(&ra) = defs.get(s.as_ref())
        && format_sexpr(ra) == format_sexpr(b)
    {
        return true;
    }
    if let SExpr::Atom(s) = b
        && let Some(&rb) = defs.get(s.as_ref())
        && format_sexpr(a) == format_sexpr(rb)
    {
        return true;
    }
    if let SExpr::List(ia) = a
        && ia.len() == 2
        && let Some((hi, lo)) = parse_extract_bounds(&ia[0])
        && let Some((pa, shi, slo)) = slice_concat(&ia[1], hi, lo, defs, widths, arr_widths, 0)
        && slo == 0
        && shi == hi - lo
    {
        return same_lane_expr(pa, b, defs, widths, arr_widths);
    }
    false
}

/// Collects 1-bit leaves from a 64-bit popcount sum (canceling `bvsub(bvadd(x, d), x)`).
pub(super) fn collect_u64_bit_leaves<'a>(
    node: &'a SExpr<'a>,
    defs: &HashMap<&'a str, &'a SExpr<'a>>,
    widths: &HashMap<&'a str, u16>,
    arr_widths: &HashMap<&'a str, u16>,
    out: &mut Vec<String>,
    depth: u8,
) -> bool {
    if depth > 48 || out.len() > 8192 {
        return false;
    }
    if let Some((0, _)) = parse_sexpr_bv_lit(node) {
        return true;
    }
    match node {
        SExpr::Atom(s) => {
            let Some(&rhs) = defs.get(s.as_ref()) else {
                return false;
            };
            collect_u64_bit_leaves(rhs, defs, widths, arr_widths, out, depth + 1)
        }
        SExpr::List(items) => {
            if items.len() == 3 && items[0].is_atom("bvsub") {
                let Some((a, b)) = unwrap_bvadd_pair(&items[1], defs, widths, arr_widths, 0) else {
                    return false;
                };
                if same_lane_expr(a, &items[2], defs, widths, arr_widths) {
                    return collect_u64_bit_leaves(b, defs, widths, arr_widths, out, depth + 1);
                }
                if same_lane_expr(b, &items[2], defs, widths, arr_widths) {
                    return collect_u64_bit_leaves(a, defs, widths, arr_widths, out, depth + 1);
                }
                return false;
            }
            if items.len() >= 3 && items[0].is_atom("bvadd") {
                return items[1..]
                    .iter()
                    .all(|a| collect_u64_bit_leaves(a, defs, widths, arr_widths, out, depth + 1));
            }
            if items.len() == 2 && parse_zext_extra(&items[0]) == Some(56) {
                let mut byte_leaves = Vec::new();
                if !collect_u8_bit_leaves(&items[1], defs, widths, arr_widths, &mut byte_leaves, 0)
                    || byte_leaves.len() > 255
                {
                    return false;
                }
                out.extend(byte_leaves);
                return true;
            }
            if items.len() == 2 && parse_zext_extra(&items[0]) == Some(63) {
                if infer_w(&items[1], defs, widths, arr_widths, 0) != Some(1) {
                    return false;
                }
                out.push(format_sexpr(&items[1]));
                return true;
            }
            if items.len() == 2
                && let Some((hi, lo)) = parse_extract_bounds(&items[0])
                && hi - lo + 1 == 64
                && let Some((part, shi, slo)) =
                    slice_concat(&items[1], hi, lo, defs, widths, arr_widths, 0)
                && slo == 0
                && shi == 63
            {
                return collect_u64_bit_leaves(part, defs, widths, arr_widths, out, depth + 1);
            }
            false
        }
    }
}

pub(super) fn collect_atoms_in_expr(node: &SExpr<'_>, out: &mut HashSet<String>) {
    match node {
        SExpr::Atom(s) => {
            out.insert(s.as_ref().to_owned());
        }
        SExpr::List(items) => {
            for item in items {
                collect_atoms_in_expr(item, out);
            }
        }
    }
}
