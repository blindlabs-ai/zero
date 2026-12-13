//! Sound Fubini bit-slice factorization + pure `QF_BV` congruence Ackermannization for
//! bit-parallel popcount compressors (Harley-Seal 3:2 CSA trees) in multi-phase TV (`+0` TCB).
//!
//! Soundness chain per 64-bit accumulator lane:
//! 1. Unwind `hw_delta` and `ir_lane` through exact bitvector identities (`bvsub(bvadd(x,y),x)=y`,
//!    `extract(concat)`, `bvadd` AC, non-wrapping `zero_extend(56, bvadd_8)` with `M <= 255`).
//! 2. Partition all 1-bit leaves exhaustively into 64 bit-position buckets `(byte_j, bit_p)` and
//!    push `extract(p, p, ...)` down to `(select mem addr)` leaves.
//! 3. Prove in `QF_BV` that every HW/IR memory index equals `ir_ri + off` (`< 5 ms`).
//! 4. By congruence (`addr_hw == addr_ir`), Ackermannize `(select m0 addr)[p] ^ (select m1 addr)[p]`
//!    (and standalone leaves) into pure 1-bit `QF_BV` constants (`8` vars for 8-way CSA) and prove
//!    all 64 bit-slices `UNSAT` in one batched `(push/pop)` Z3 query (`~50 ms/lane`).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;

use crate::tv::sexpr::{SExpr, format_sexpr, parse_all_sexprs, parse_sexpr_bv_lit};
use crate::tv::smt2::{
    SmtBuilder, TvError, TvVerdict, Z3Session, bv_u64, bvadd, bveq, smt_not, zero_extend,
};

use super::multi_phase_bitslice_sexpr::{
    collect_atoms_in_expr, collect_u64_bit_leaves, eval_idx_off, infer_w, parse_defs,
    parse_extract_bounds, parse_zext_extra,
};

fn trace_bit_bucket<'a>(
    node: &SExpr<'_>,
    bit_pos: Option<u16>,
    elem_bytes: u8,
    hw_ri_bv: &str,
    ir_ri_bv: &str,
    defs: &HashMap<&'a str, &'a SExpr<'a>>,
    widths: &HashMap<&'a str, u16>,
    arr_widths: &HashMap<&'a str, u16>,
    tb_memo: &mut HashMap<(&'a str, Option<u16>), Option<Option<u16>>>,
    out_bucket: &mut Option<u16>,
    depth: u16,
) -> bool {
    if depth > 256 {
        return false;
    }
    if parse_sexpr_bv_lit(node).is_some() {
        return true;
    }
    match node {
        SExpr::Atom(s) => {
            let Some((&sym_k, &rhs)) = defs.get_key_value(s.as_ref()) else {
                return false;
            };
            if let Some(&cached) = tb_memo.get(&(sym_k, bit_pos)) {
                let Some(b_opt) = cached else {
                    return false;
                };
                if let Some(b) = b_opt {
                    if let Some(prev) = *out_bucket {
                        return prev == b;
                    }
                    *out_bucket = Some(b);
                }
                return true;
            }
            let mut local_b = None;
            let ok = trace_bit_bucket(
                rhs,
                bit_pos,
                elem_bytes,
                hw_ri_bv,
                ir_ri_bv,
                defs,
                widths,
                arr_widths,
                tb_memo,
                &mut local_b,
                depth + 1,
            );
            tb_memo.insert((sym_k, bit_pos), if ok { Some(local_b) } else { None });
            if !ok {
                return false;
            }
            if let Some(b) = local_b {
                if let Some(prev) = *out_bucket {
                    return prev == b;
                }
                *out_bucket = Some(b);
            }
            true
        }
        SExpr::List(items) => {
            if items.len() == 3 && items[0].is_atom("select") {
                let Some(bp) = bit_pos else {
                    return false;
                };
                let bucket = if elem_bytes == 8 {
                    if bp >= 64 {
                        return false;
                    }
                    bp
                } else if elem_bytes == 1 {
                    if bp >= 8 {
                        return false;
                    }
                    let mut act = HashSet::new();
                    let Some(off) = eval_idx_off(&items[2], hw_ri_bv, ir_ri_bv, defs, &mut act)
                    else {
                        return false;
                    };
                    let j = u16::try_from(off.rem_euclid(8)).unwrap_or(0);
                    j * 8 + bp
                } else {
                    return false;
                };
                if let Some(prev) = *out_bucket {
                    return prev == bucket;
                }
                *out_bucket = Some(bucket);
                return true;
            }
            if items.len() == 2 {
                if let Some((hi, lo)) = parse_extract_bounds(&items[0]) {
                    let next_bp = match bit_pos {
                        Some(p) if lo + p <= hi => Some(lo + p),
                        None if hi == lo => Some(lo),
                        _ => return false,
                    };
                    return trace_bit_bucket(
                        &items[1], next_bp, elem_bytes, hw_ri_bv, ir_ri_bv, defs, widths,
                        arr_widths, tb_memo, out_bucket, depth + 1,
                    );
                }
                if parse_zext_extra(&items[0]).is_some() {
                    let Some(bp) = bit_pos else {
                        return false;
                    };
                    let iw = infer_w(&items[1], defs, widths, arr_widths, 0).unwrap_or(0);
                    if bp >= iw {
                        return true;
                    }
                    return trace_bit_bucket(
                        &items[1],
                        Some(bp),
                        elem_bytes,
                        hw_ri_bv,
                        ir_ri_bv,
                        defs,
                        widths,
                        arr_widths,
                        tb_memo,
                        out_bucket,
                        depth + 1,
                    );
                }
                if items[0].is_atom("bvnot") {
                    return trace_bit_bucket(
                        &items[1], bit_pos, elem_bytes, hw_ri_bv, ir_ri_bv, defs, widths,
                        arr_widths, tb_memo, out_bucket, depth + 1,
                    );
                }
            }
            if items.len() >= 2 && items[0].is_atom("concat") {
                let Some(bp) = bit_pos else {
                    return false;
                };
                let mut cur_lo = 0u16;
                for part in items[1..].iter().rev() {
                    let Some(pw) = infer_w(part, defs, widths, arr_widths, 0) else {
                        return false;
                    };
                    if bp >= cur_lo && bp < cur_lo + pw {
                        return trace_bit_bucket(
                            part,
                            Some(bp - cur_lo),
                            elem_bytes,
                            hw_ri_bv,
                            ir_ri_bv,
                            defs,
                            widths,
                            arr_widths,
                            tb_memo,
                            out_bucket,
                            depth + 1,
                        );
                    }
                    cur_lo += pw;
                }
                return false;
            }
            if items.len() == 3
                && let Some(op) = items[0].as_atom()
                && matches!(op, "bvxor" | "bvand" | "bvor")
            {
                return trace_bit_bucket(
                    &items[1], bit_pos, elem_bytes, hw_ri_bv, ir_ri_bv, defs, widths, arr_widths,
                    tb_memo, out_bucket, depth + 1,
                ) && trace_bit_bucket(
                    &items[2], bit_pos, elem_bytes, hw_ri_bv, ir_ri_bv, defs, widths, arr_widths,
                    tb_memo, out_bucket, depth + 1,
                );
            }
            if items.len() == 3
                && items[0].is_atom("bvlshr")
                && let Some((sh, _)) = parse_sexpr_bv_lit(&items[2])
                && let Some(bp) = bit_pos
                && let Ok(sh16) = u16::try_from(sh)
            {
                let Some(w) = infer_w(&items[1], defs, widths, arr_widths, 0) else {
                    return false;
                };
                if bp + sh16 >= w {
                    return true;
                }
                return trace_bit_bucket(
                    &items[1],
                    Some(bp + sh16),
                    elem_bytes,
                    hw_ri_bv,
                    ir_ri_bv,
                    defs,
                    widths,
                    arr_widths,
                    tb_memo,
                    out_bucket,
                    depth + 1,
                );
            }
            false
        }
    }
}

fn extract_1bit_expr<'a>(
    node: &SExpr<'_>,
    bit_pos: Option<u16>,
    defs: &HashMap<&'a str, &'a SExpr<'a>>,
    widths: &HashMap<&'a str, u16>,
    arr_widths: &HashMap<&'a str, u16>,
    memo: &mut HashMap<(&'a str, Option<u16>), String>,
    depth: u16,
) -> Option<String> {
    if depth > 256 {
        return None;
    }
    if let Some((v, w)) = parse_sexpr_bv_lit(node) {
        let bp = bit_pos.unwrap_or(0);
        if bp >= w {
            return Some("#b0".to_owned());
        }
        return Some(if ((v >> bp) & 1) != 0 {
            "#b1".to_owned()
        } else {
            "#b0".to_owned()
        });
    }
    match node {
        SExpr::Atom(s) => {
            let (&sym_k, &rhs) = defs.get_key_value(s.as_ref())?;
            if let Some(cached) = memo.get(&(sym_k, bit_pos)) {
                return Some(cached.clone());
            }
            let res = extract_1bit_expr(rhs, bit_pos, defs, widths, arr_widths, memo, depth + 1)?;
            memo.insert((sym_k, bit_pos), res.clone());
            Some(res)
        }
        SExpr::List(items) => {
            if items.len() == 3 && items[0].is_atom("select") {
                let bp = bit_pos?;
                let sel_str = format_sexpr(node);
                Some(format!("((_ extract {bp} {bp}) {sel_str})"))
            } else if items.len() == 2 {
                if let Some((hi, lo)) = parse_extract_bounds(&items[0]) {
                    let next_bp = match bit_pos {
                        Some(p) if lo + p <= hi => Some(lo + p),
                        None if hi == lo => Some(lo),
                        _ => return None,
                    };
                    extract_1bit_expr(
                        &items[1], next_bp, defs, widths, arr_widths, memo, depth + 1,
                    )
                } else if parse_zext_extra(&items[0]).is_some() {
                    let bp = bit_pos?;
                    let iw = infer_w(&items[1], defs, widths, arr_widths, 0)?;
                    if bp >= iw {
                        Some("#b0".to_owned())
                    } else {
                        extract_1bit_expr(
                            &items[1],
                            Some(bp),
                            defs,
                            widths,
                            arr_widths,
                            memo,
                            depth + 1,
                        )
                    }
                } else if items[0].is_atom("bvnot") {
                    let sub = extract_1bit_expr(
                        &items[1], bit_pos, defs, widths, arr_widths, memo, depth + 1,
                    )?;
                    Some(match sub.as_str() {
                        "#b0" => "#b1".to_owned(),
                        "#b1" => "#b0".to_owned(),
                        _ => format!("(bvnot {sub})"),
                    })
                } else {
                    None
                }
            } else if items.len() >= 2 && items[0].is_atom("concat") {
                let bp = bit_pos?;
                let mut cur_lo = 0u16;
                for part in items[1..].iter().rev() {
                    let pw = infer_w(part, defs, widths, arr_widths, 0)?;
                    if bp >= cur_lo && bp < cur_lo + pw {
                        return extract_1bit_expr(
                            part,
                            Some(bp - cur_lo),
                            defs,
                            widths,
                            arr_widths,
                            memo,
                            depth + 1,
                        );
                    }
                    cur_lo += pw;
                }
                None
            } else if items.len() == 3
                && let Some(op) = items[0].as_atom()
                && matches!(op, "bvxor" | "bvand" | "bvor")
            {
                let a = extract_1bit_expr(
                    &items[1], bit_pos, defs, widths, arr_widths, memo, depth + 1,
                )?;
                let b = extract_1bit_expr(
                    &items[2], bit_pos, defs, widths, arr_widths, memo, depth + 1,
                )?;
                Some(match (op, a.as_str(), b.as_str()) {
                    ("bvand", "#b0", _) | ("bvand", _, "#b0") => "#b0".to_owned(),
                    ("bvand", "#b1", _) => b,
                    ("bvand", _, "#b1") => a,
                    ("bvor", "#b1", _) | ("bvor", _, "#b1") => "#b1".to_owned(),
                    ("bvor", "#b0", _) => b,
                    ("bvor", _, "#b0") => a,
                    ("bvxor", "#b0", _) => b,
                    ("bvxor", _, "#b0") => a,
                    ("bvxor", x, y) if x == y => "#b0".to_owned(),
                    _ => format!("({op} {a} {b})"),
                })
            } else if items.len() == 3
                && items[0].is_atom("bvlshr")
                && let Some((sh, _)) = parse_sexpr_bv_lit(&items[2])
                && let Some(bp) = bit_pos
                && let Ok(sh16) = u16::try_from(sh)
            {
                let w = infer_w(&items[1], defs, widths, arr_widths, 0)?;
                if bp + sh16 >= w {
                    Some("#b0".to_owned())
                } else {
                    extract_1bit_expr(
                        &items[1],
                        Some(bp + sh16),
                        defs,
                        widths,
                        arr_widths,
                        memo,
                        depth + 1,
                    )
                }
            } else {
                None
            }
        }
    }
}

fn bucket_leaves<'a>(
    leaves: &[String],
    elem_bytes: u8,
    hw_ri_bv: &str,
    ir_ri_bv: &str,
    defs: &HashMap<&'a str, &'a SExpr<'a>>,
    widths: &HashMap<&'a str, u16>,
    arr_widths: &HashMap<&'a str, u16>,
) -> Option<[Vec<String>; 64]> {
    let mut buckets: [Vec<String>; 64] = std::array::from_fn(|_| Vec::new());
    let mut memo = HashMap::new();
    let mut tb_memo = HashMap::new();
    for leaf in leaves {
        let parsed = parse_all_sexprs(leaf)?;
        if parsed.len() != 1 {
            return None;
        }
        let mut bk = None;
        if !trace_bit_bucket(
            &parsed[0],
            None,
            elem_bytes,
            hw_ri_bv,
            ir_ri_bv,
            defs,
            widths,
            arr_widths,
            &mut tb_memo,
            &mut bk,
            0,
        ) {
            return None;
        }
        if let Some(b) = bk {
            let idx = usize::from(b);
            if idx >= 64 || buckets[idx].len() >= 255 {
                return None;
            }
            let flat = extract_1bit_expr(&parsed[0], None, defs, widths, arr_widths, &mut memo, 0)?;
            if flat != "#b0" {
                buckets[idx].push(flat);
            }
        } else if leaf != "#b0" {
            return None;
        }
    }
    Some(buckets)
}

fn sum_u8_bits(bits: &[String]) -> String {
    if bits.is_empty() {
        return bv_u64(0, 8);
    }
    let mut acc = zero_extend(7, &bits[0]);
    for b in &bits[1..] {
        acc = bvadd(&acc, &zero_extend(7, b));
    }
    acc
}

fn parse_select_bit<'a>(
    node: &SExpr<'_>,
    hw_ri_bv: &str,
    ir_ri_bv: &str,
    defs: &HashMap<&'a str, &'a SExpr<'a>>,
) -> Option<(String, String, i64, u16)> {
    let SExpr::List(items) = node else {
        return None;
    };
    if items.len() == 2
        && let Some((hi, lo)) = parse_extract_bounds(&items[0])
        && hi == lo
        && let SExpr::List(sel) = &items[1]
        && sel.len() == 3
        && sel[0].is_atom("select")
        && let Some(mem_nm) = sel[1].as_atom()
    {
        let mut act = HashSet::new();
        let off = eval_idx_off(&sel[2], hw_ri_bv, ir_ri_bv, defs, &mut act)?;
        return Some((mem_nm.to_owned(), format_sexpr(&sel[2]), off, lo));
    }
    None
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum AckKey {
    Single(String, i64, u16),
    XorPair(String, String, i64, u16),
}

fn record_addr(addr_checks: &mut BTreeMap<String, i64>, addr: String, off: i64) -> bool {
    if let Some(&prev) = addr_checks.get(&addr)
        && prev != off
    {
        return false;
    }
    addr_checks.insert(addr, off);
    true
}

fn ackermannize_1bit_leaves<'a>(
    node: &SExpr<'_>,
    hw_ri_bv: &str,
    ir_ri_bv: &str,
    defs: &HashMap<&'a str, &'a SExpr<'a>>,
    var_map: &mut BTreeMap<AckKey, String>,
    addr_checks: &mut BTreeMap<String, i64>,
) -> Option<String> {
    if let Some((mem, addr, off, bp)) = parse_select_bit(node, hw_ri_bv, ir_ri_bv, defs) {
        if !record_addr(addr_checks, addr, off) {
            return None;
        }
        let next_id = var_map.len();
        let v = var_map
            .entry(AckKey::Single(mem, off, bp))
            .or_insert_with(|| format!("b_{next_id}"))
            .clone();
        return Some(v);
    }
    match node {
        SExpr::Atom(s) => Some(s.as_ref().to_owned()),
        SExpr::List(items) => {
            // Sound congruence lift: `(select m0 a)[p] ^ (select m1 b)[p]` at the same offset
            // `off` (verified by Step 1 `a == ir_ri + off == b`) abstracts to one 1-bit var `x_i`.
            if items.len() == 3
                && items[0].is_atom("bvxor")
                && let Some((m0, a0, o0, p0)) =
                    parse_select_bit(&items[1], hw_ri_bv, ir_ri_bv, defs)
                && let Some((m1, a1, o1, p1)) =
                    parse_select_bit(&items[2], hw_ri_bv, ir_ri_bv, defs)
                && o0 == o1
                && p0 == p1
                && m0 != m1
            {
                if !record_addr(addr_checks, a0, o0) || !record_addr(addr_checks, a1, o1) {
                    return None;
                }
                let (lo_m, hi_m) = if m0 <= m1 { (m0, m1) } else { (m1, m0) };
                let next_id = var_map.len();
                let v = var_map
                    .entry(AckKey::XorPair(lo_m, hi_m, o0, p0))
                    .or_insert_with(|| format!("x_{next_id}"))
                    .clone();
                return Some(v);
            }
            let mut parts = Vec::with_capacity(items.len());
            for item in items {
                parts.push(ackermannize_1bit_leaves(
                    item,
                    hw_ri_bv,
                    ir_ri_bv,
                    defs,
                    var_map,
                    addr_checks,
                )?);
            }
            Some(format!("({})", parts.join(" ")))
        }
    }
}

fn verify_addr_offsets_qfbv<'a>(
    b_l: &SmtBuilder,
    hw_ri_bv: &str,
    ir_ri_bv: &str,
    addr_checks: &BTreeMap<String, i64>,
    defs: &HashMap<&'a str, &'a SExpr<'a>>,
    widths: &HashMap<&'a str, u16>,
    arr_widths: &HashMap<&'a str, u16>,
    sess: &mut Z3Session,
    timeout_ms: u32,
    total_ms: &mut u64,
    max_ms: &mut u64,
) -> Result<Option<TvVerdict>, TvError> {
    let mut idx_disj: Vec<String> = Vec::with_capacity(addr_checks.len());
    for (addr_str, &off) in addr_checks {
        let exp = if off == 0 {
            ir_ri_bv.to_owned()
        } else {
            bvadd(ir_ri_bv, &bv_u64(off as u64, 64))
        };
        if *addr_str != exp {
            idx_disj.push(smt_not(&bveq(addr_str, &exp)));
        }
    }
    if idx_disj.is_empty() {
        return Ok(Some(TvVerdict::ProvenEquivalent));
    }

    let mut needed: HashSet<String> = HashSet::new();
    needed.insert(hw_ri_bv.to_owned());
    needed.insert(ir_ri_bv.to_owned());
    for addr_str in addr_checks.keys() {
        if let Some(ps) = parse_all_sexprs(addr_str) {
            for p in &ps {
                collect_atoms_in_expr(p, &mut needed);
            }
        }
    }
    let mut work: Vec<String> = needed.iter().cloned().collect();
    while let Some(sym) = work.pop() {
        if let Some(&rhs) = defs.get(sym.as_str()) {
            let mut sub = HashSet::new();
            collect_atoms_in_expr(rhs, &mut sub);
            for s in sub {
                if needed.insert(s.clone()) {
                    work.push(s);
                }
            }
        }
    }
    let mut idx_script = format!(
        "(set-logic QF_BV)\n(set-option :timeout {})\n",
        timeout_ms.min(1_000)
    );
    for decl in &b_l.declarations {
        if let Some(ps) = parse_all_sexprs(decl)
            && let Some(SExpr::List(items)) = ps.first()
            && items.len() == 3
            && items[0].is_atom("declare-const")
            && let Some(nm) = items[1].as_atom()
            && needed.contains(nm)
            && !arr_widths.contains_key(nm)
        {
            idx_script.push_str(decl);
            idx_script.push('\n');
        }
    }
    for asrt in b_l.assertions() {
        if let Some(ps) = parse_all_sexprs(asrt)
            && let Some(SExpr::List(items)) = ps.first()
            && items.len() == 2
            && items[0].is_atom("assert")
        {
            let mut atoms = HashSet::new();
            collect_atoms_in_expr(&items[1], &mut atoms);
            let touches_ymm_or_arr = atoms.iter().any(|a| {
                widths.get(a.as_str()).is_some_and(|&w| w > 64)
                    || arr_widths.contains_key(a.as_str())
            });
            let all_known = atoms
                .iter()
                .all(|a| !widths.contains_key(a.as_str()) || needed.contains(a));
            let touches_needed = atoms.iter().any(|a| needed.contains(a));
            if !touches_ymm_or_arr && all_known && touches_needed {
                idx_script.push_str(asrt);
                idx_script.push('\n');
            }
        }
    }
    if hw_ri_bv != ir_ri_bv {
        idx_script.push_str(&format!("(assert (= {hw_ri_bv} {ir_ri_bv}))\n"));
    }
    let neg_all = if idx_disj.len() == 1 {
        idx_disj[0].clone()
    } else {
        format!("(or {})", idx_disj.join(" "))
    };
    idx_script.push_str(&format!("(assert {neg_all})\n(check-sat)\n"));

    let t0 = Instant::now();
    let idx_out = sess.run_query_wall(&idx_script, u64::from(timeout_ms).max(500))?;
    let ms = t0.elapsed().as_millis() as u64;
    *total_ms = total_ms.saturating_add(ms);
    if ms > *max_ms {
        *max_ms = ms;
    }
    let st = idx_out
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    match st {
        "unsat" => Ok(Some(TvVerdict::ProvenEquivalent)),
        "sat" => Ok(Some(TvVerdict::Counterexample(
            "popcnt bit-slice index mismatch (sat)".to_owned(),
        ))),
        _ => Ok(None),
    }
}

pub(super) fn try_verify_popcnt_lane_bitsliced(
    b_l: &SmtBuilder,
    hw_arms: &[(String, String)],
    ir_lane: &str,
    elem_bytes: u8,
    hw_ri_bv: &str,
    ir_ri_bv: &str,
    sess: &mut Z3Session,
    timeout_ms: u32,
    total_ms: &mut u64,
    max_ms: &mut u64,
) -> Result<Option<TvVerdict>, TvError> {
    if hw_arms.is_empty() || (elem_bytes != 1 && elem_bytes != 8) {
        return Ok(None);
    }
    let mut all_text = b_l.declarations.join("\n");
    all_text.push('\n');
    all_text.push_str(&b_l.assertions().join("\n"));
    let Some(cmds) = parse_all_sexprs(&all_text) else {
        return Ok(None);
    };
    let (defs, widths, arr_widths) = parse_defs(&cmds);

    let ir_parsed = match parse_all_sexprs(ir_lane) {
        Some(v) if v.len() == 1 => v,
        _ => return Ok(None),
    };
    let mut ir_leaves = Vec::new();
    if !collect_u64_bit_leaves(&ir_parsed[0], &defs, &widths, &arr_widths, &mut ir_leaves, 0) {
        return Ok(None);
    }
    let Some(ir_buckets) = bucket_leaves(
        &ir_leaves, elem_bytes, hw_ri_bv, ir_ri_bv, &defs, &widths, &arr_widths,
    ) else {
        return Ok(None);
    };

    let mut seen_hw: HashSet<&str> = HashSet::new();
    let mut addr_checks: BTreeMap<String, i64> = BTreeMap::new();
    let mut seen_slices: HashSet<(Vec<String>, String, String)> = HashSet::new();
    let mut slice_scripts: Vec<(Vec<String>, String, String)> = Vec::with_capacity(8);

    for (_cond, hw_delta) in hw_arms {
        if !seen_hw.insert(hw_delta.as_str()) {
            continue;
        }
        let hw_parsed = match parse_all_sexprs(hw_delta) {
            Some(v) if v.len() == 1 => v,
            _ => return Ok(None),
        };
        let mut hw_leaves = Vec::new();
        if !collect_u64_bit_leaves(&hw_parsed[0], &defs, &widths, &arr_widths, &mut hw_leaves, 0) {
            return Ok(None);
        }
        let Some(hw_buckets) = bucket_leaves(
            &hw_leaves, elem_bytes, hw_ri_bv, ir_ri_bv, &defs, &widths, &arr_widths,
        ) else {
            return Ok(None);
        };
        for k in 0..64usize {
            let lhs_raw = sum_u8_bits(&hw_buckets[k]);
            let rhs_raw = sum_u8_bits(&ir_buckets[k]);
            if lhs_raw == rhs_raw {
                continue;
            }
            let (Some(lp), Some(rp)) = (parse_all_sexprs(&lhs_raw), parse_all_sexprs(&rhs_raw))
            else {
                return Ok(None);
            };
            if lp.len() != 1 || rp.len() != 1 {
                return Ok(None);
            }
            let mut var_map = BTreeMap::new();
            let Some(lhs_bv) = ackermannize_1bit_leaves(
                &lp[0],
                hw_ri_bv,
                ir_ri_bv,
                &defs,
                &mut var_map,
                &mut addr_checks,
            ) else {
                return Ok(None);
            };
            let Some(rhs_bv) = ackermannize_1bit_leaves(
                &rp[0],
                hw_ri_bv,
                ir_ri_bv,
                &defs,
                &mut var_map,
                &mut addr_checks,
            ) else {
                return Ok(None);
            };
            let entry = (var_map.into_values().collect(), lhs_bv, rhs_bv);
            if seen_slices.insert(entry.clone()) {
                slice_scripts.push(entry);
            }
        }
    }

    if slice_scripts.is_empty() {
        return Ok(Some(TvVerdict::ProvenEquivalent));
    }

    match verify_addr_offsets_qfbv(
        b_l,
        hw_ri_bv,
        ir_ri_bv,
        &addr_checks,
        &defs,
        &widths,
        &arr_widths,
        sess,
        timeout_ms,
        total_ms,
        max_ms,
    )? {
        Some(TvVerdict::ProvenEquivalent) => {}
        other => return Ok(other),
    }

    let mut bv_script = format!(
        "(set-logic QF_BV)\n(set-option :timeout {})\n",
        timeout_ms.min(1_000)
    );
    for (decls, lhs_bv, rhs_bv) in &slice_scripts {
        bv_script.push_str("(push 1)\n");
        for d in decls {
            bv_script.push_str(&format!("(declare-const {d} (_ BitVec 1))\n"));
        }
        bv_script.push_str("(assert ");
        bv_script.push_str(&smt_not(&bveq(lhs_bv, rhs_bv)));
        bv_script.push_str(")\n(check-sat)\n(pop 1)\n");
    }

    let t0 = Instant::now();
    let wall_ms = u64::from(timeout_ms).max(500).saturating_mul(2);
    let stdout = sess.run_query_wall(&bv_script, wall_ms)?;
    let ms = t0.elapsed().as_millis() as u64;
    *total_ms = total_ms.saturating_add(ms);
    if ms > *max_ms {
        *max_ms = ms;
    }

    let statuses: Vec<&str> = stdout
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if statuses.len() != slice_scripts.len() {
        return Ok(None);
    }
    if let Some(i) = statuses.iter().position(|&s| s == "sat") {
        return Ok(Some(TvVerdict::Counterexample(format!(
            "popcnt bit-slice {i} counterexample (sat)"
        ))));
    }
    if statuses.iter().all(|&s| s == "unsat") {
        Ok(Some(TvVerdict::ProvenEquivalent))
    } else {
        Ok(None)
    }
}
