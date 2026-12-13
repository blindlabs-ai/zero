//! Bitvector lane decomposition, zero-literal tracking, and IEEE-754 strict-order
//! algebraic identities for `SmtNormalizer`.

use std::collections::{HashMap, HashSet};

use crate::tv::sexpr::{
    SExpr, bv_mask, format_sexpr, parse_bv_lit, parse_indexed_bv_lit, parse_sexpr_bv_lit,
    parse_single_sexpr,
};
use crate::tv::smt2::{SmtBuilder, bv_u64, bv_u128, bvadd, bvxor, concat, extract, zero_extend};

use super::smt2_tactics::{parse_extend_op, parse_extract_op, parse_extract_parts, simplify_not};

/// Tracks 128/256-bit `concat`/`zero_extend` lane decompositions, zero BV bindings,
/// and `(fp.to_ieee_bv fp_sym)` aliases for `SmtNormalizer`.
#[derive(Clone, Debug, Default)]
pub(crate) struct BvLaneNorm {
    bv_parts: HashMap<String, Vec<(u16, String)>>,
    fp_ieee_bvs: HashMap<String, String>,
    zero_bvs: HashMap<String, u16>,
    bool_flag_bvs: HashMap<String, (u128, u128, u16, String)>,
    bv_add_const: HashMap<String, (String, u128, u16)>,
    lo32_ext: HashMap<String, String>,
    fp_sub_args: HashMap<String, (String, String)>,
    bv_ands: HashMap<String, (String, String)>,
    ub_u8: HashMap<String, u16>,
    ub_u128: HashMap<String, u128>,
    vec_ub_u8: HashMap<String, Vec<(u16, u16)>>,
    simd_bv_tactic: bool,
}

impl BvLaneNorm {
    pub(crate) fn mark_simd_bv_tactic(&mut self) {
        self.simd_bv_tactic = true;
    }
    pub(crate) fn lookup_bv_and(&self, sym: &str) -> Option<(&str, &str)> {
        self.bv_ands.get(sym).map(|(a, b)| (a.as_str(), b.as_str()))
    }
    pub(crate) fn lookup_fp_ieee(&self, sym: &str) -> Option<&str> {
        self.fp_ieee_bvs.get(sym).map(String::as_str)
    }

    pub(crate) fn lookup_add_const(&self, sym: &str) -> Option<(&str, u128, u16)> {
        self.bv_add_const
            .get(sym)
            .map(|(base, c, w)| (base.as_str(), *c, *w))
    }

    pub(crate) fn lookup_lo32_ext_ast<'a>(&'a self, sym: &str) -> Option<SExpr<'a>> {
        parse_single_sexpr(self.lo32_ext.get(sym)?.as_str())
    }

    pub(crate) fn record_fp_sub(&mut self, sym: &str, canonical: &str) {
        if !canonical.starts_with("(fp.sub RNE ") {
            return;
        }
        let Some(SExpr::List(items)) = parse_single_sexpr(canonical) else {
            return;
        };
        if let [_, _, b_ast, a_ast] = items.as_slice() {
            let (b, a) = (format_sexpr(b_ast), format_sexpr(a_ast));
            if a.len() + b.len() <= 512 {
                self.fp_sub_args.insert(sym.to_owned(), (b, a));
            }
        }
    }

    pub(crate) fn rewrite_fp_lt<'a>(&'a self, lhs: SExpr<'a>, rhs: SExpr<'a>) -> SExpr<'a> {
        if is_fp32_pos_zero(&lhs)
            && let Some(sym) = rhs.as_atom()
            && let Some((b_str, a_str)) = self.fp_sub_args.get(sym)
            && let (Some(a_ast), Some(b_ast)) = (
                parse_single_sexpr(a_str.as_str()),
                parse_single_sexpr(b_str.as_str()),
            )
        {
            return SExpr::List(vec![SExpr::lit("fp.lt"), a_ast, b_ast]);
        }
        SExpr::List(vec![SExpr::lit("fp.lt"), lhs, rhs])
    }

    pub(crate) fn get_parts(&self, sym: &str) -> Option<&[(u16, String)]> {
        self.bv_parts.get(sym).map(Vec::as_slice)
    }

    pub(crate) fn expr_ub_u8(
        &self,
        node: &SExpr<'_>,
        infer_width: &impl Fn(&SExpr<'_>) -> Option<u16>,
    ) -> u16 {
        if let Some((v, w)) = parse_sexpr_bv_lit(node) {
            return if w == 8 {
                u16::try_from(v).unwrap_or(255)
            } else {
                256
            };
        }
        if infer_width(node) != Some(8) {
            return 256;
        }
        match node {
            SExpr::Atom(s) => self.ub_u8.get(s.as_ref()).copied().unwrap_or(255),
            SExpr::List(items) => {
                if items.len() == 2
                    && let SExpr::List(ref op_parts) = items[0]
                    && let [p0, p1, p2, p3] = op_parts.as_slice()
                    && p0.is_atom("_")
                    && let (Some(op), Some(hi_s), Some(lo_s)) =
                        (p1.as_atom(), p2.as_atom(), p3.as_atom())
                    && let Some((hi, lo)) = parse_extract_parts(op, hi_s, lo_s)
                    && hi - lo + 1 == 8
                    && let Some(sym) = items[1].as_atom()
                    && let Some(part_ubs) = self.vec_ub_u8.get(sym)
                {
                    let mut cur_lo = 0u16;
                    for &(pw, ub) in part_ubs {
                        if cur_lo == lo && pw == 8 {
                            return ub;
                        }
                        cur_lo = cur_lo.saturating_add(pw);
                        if cur_lo > lo {
                            break;
                        }
                    }
                }
                if items.len() == 2
                    && let SExpr::List(ref op_parts) = items[0]
                    && let Some((false, extra)) = parse_extend_op(op_parts)
                    && (1..=7).contains(&extra)
                {
                    return (1u16 << (8 - extra)) - 1;
                }
                if items.len() == 3 && items[0].is_atom("bvand") {
                    let ua = self.expr_ub_u8(&items[1], infer_width);
                    let ub = self.expr_ub_u8(&items[2], infer_width);
                    return ua.min(ub).min(255);
                }
                if items.len() == 4 && items[0].is_atom("ite") {
                    let ut = self.expr_ub_u8(&items[2], infer_width);
                    let uf = self.expr_ub_u8(&items[3], infer_width);
                    return ut.max(uf);
                }
                if items.len() >= 3 && items[0].is_atom("bvadd") {
                    return items[1..].iter().fold(0u16, |acc, arg| {
                        acc.saturating_add(self.expr_ub_u8(arg, infer_width))
                            .min(256)
                    });
                }
                255
            }
        }
    }

    pub(crate) fn expr_ub_u128(
        &self,
        node: &SExpr<'_>,
        infer_width: &impl Fn(&SExpr<'_>) -> Option<u16>,
        depth: u8,
    ) -> Option<(u16, u128)> {
        let w = infer_width(node)?;
        if !(1..=128).contains(&w) {
            return None;
        }
        let mask = bv_mask(w);
        if let Some((v, lw)) = parse_sexpr_bv_lit(node) {
            return (lw == w).then_some((w, v & mask));
        }
        if self.parse_zero_bv_width(node) == Some(w) {
            return Some((w, 0));
        }
        if w == 8 {
            let ub8 = self.expr_ub_u8(node, infer_width);
            return Some((8, u128::from(ub8).min(255)));
        }
        if depth >= 64 {
            return Some((w, mask));
        }
        match node {
            SExpr::Atom(s) => Some((
                w,
                self.ub_u128
                    .get(s.as_ref())
                    .copied()
                    .unwrap_or(mask)
                    .min(mask),
            )),
            SExpr::List(items) => {
                if let Some((v, lw)) = parse_indexed_bv_lit(items) {
                    return (lw == w).then_some((w, v & mask));
                }
                if items.len() == 2
                    && let SExpr::List(ref op_parts) = items[0]
                {
                    if let Some((false, extra)) = parse_extend_op(op_parts)
                        && let Some((xw, xub)) =
                            self.expr_ub_u128(&items[1], infer_width, depth + 1)
                        && xw + extra == w
                    {
                        return Some((w, xub));
                    }
                    if let Some((hi, lo)) = parse_extract_op(op_parts)
                        && hi - lo + 1 == w
                        && let Some((xw, xub)) =
                            self.expr_ub_u128(&items[1], infer_width, depth + 1)
                    {
                        if lo < 128 && xub < (1u128 << u32::from(lo)) {
                            return Some((w, 0));
                        }
                        if hi + 1 == xw {
                            return Some((w, (xub >> u32::from(lo)) & mask));
                        }
                        if lo == 0 && xub <= mask {
                            return Some((w, xub));
                        }
                    }
                }
                if items.len() == 3
                    && items[0].is_atom("concat")
                    && let (Some((hw, hub)), Some((lw, lub))) = (
                        self.expr_ub_u128(&items[1], infer_width, depth + 1),
                        self.expr_ub_u128(&items[2], infer_width, depth + 1),
                    )
                    && hw + lw == w
                    && lw < 128
                {
                    return Some((w, (hub << u32::from(lw)) | lub));
                }
                if items.len() >= 3 && items[0].is_atom("bvadd") {
                    let mut sum = 0u128;
                    let mut ok = true;
                    for term in &items[1..] {
                        let Some((tw, tub)) = self.expr_ub_u128(term, infer_width, depth + 1)
                        else {
                            ok = false;
                            break;
                        };
                        if tw != w {
                            ok = false;
                            break;
                        }
                        let Some(next) = sum.checked_add(tub) else {
                            ok = false;
                            break;
                        };
                        if next > mask {
                            ok = false;
                            break;
                        }
                        sum = next;
                    }
                    if ok {
                        return Some((w, sum));
                    }
                }
                if items.len() == 3
                    && items[0].is_atom("bvand")
                    && let (Some((wa, ua)), Some((wb, ub))) = (
                        self.expr_ub_u128(&items[1], infer_width, depth + 1),
                        self.expr_ub_u128(&items[2], infer_width, depth + 1),
                    )
                    && wa == w
                    && wb == w
                {
                    return Some((w, ua.min(ub)));
                }
                if items.len() == 3
                    && items[0].is_atom("bvlshr")
                    && let Some((k, kw)) = parse_sexpr_bv_lit(&items[2])
                    && kw == w
                    && let Some((xw, xub)) = self.expr_ub_u128(&items[1], infer_width, depth + 1)
                    && xw == w
                {
                    let ub = if k >= u128::from(w) {
                        0
                    } else {
                        xub >> (k as u32)
                    };
                    return Some((w, ub));
                }
                if items.len() == 4
                    && items[0].is_atom("ite")
                    && let (Some((wt, ut)), Some((wf, uf))) = (
                        self.expr_ub_u128(&items[2], infer_width, depth + 1),
                        self.expr_ub_u128(&items[3], infer_width, depth + 1),
                    )
                    && wt == w
                    && wf == w
                {
                    return Some((w, ut.max(uf)));
                }
                Some((w, mask))
            }
        }
    }

    pub(crate) fn record_bv_metadata(
        &mut self,
        name: &str,
        bits: u16,
        canonical: &str,
        infer_width: &impl Fn(&SExpr<'_>) -> Option<u16>,
    ) {
        let Some(ast) = parse_single_sexpr(canonical) else {
            return;
        };
        if bits == 8 {
            let ub = self.expr_ub_u8(&ast, infer_width);
            self.ub_u8.insert(name.to_owned(), ub);
        }
        if (1..=128).contains(&bits)
            && let Some((uw, ub)) = self.expr_ub_u128(&ast, infer_width, 0)
            && uw == bits
            && ub < bv_mask(bits)
        {
            self.ub_u128.insert(name.to_owned(), ub);
        }
        if let Some(zw) = self.parse_zero_bv_width(&ast) {
            self.zero_bvs.insert(name.to_owned(), zw);
        }
        if let SExpr::List(ref items) = ast
            && items.len() == 2
            && items[0].is_atom("fp.to_ieee_bv")
            && let Some(fp_sym) = items[1].as_atom()
        {
            self.fp_ieee_bvs.insert(name.to_owned(), fp_sym.to_owned());
        }
        if let SExpr::List(ref items) = ast
            && items.len() == 4
            && items[0].is_atom("ite")
            && let (Some((vt, wt)), Some((vf, wf))) =
                (parse_sexpr_bv_lit(&items[2]), parse_sexpr_bv_lit(&items[3]))
            && wt == bits
            && wf == bits
            && wt <= 128
            && vt != vf
            && ((vt != 0 && vf == 0) || (vt == 0 && vf != 0))
        {
            let cond_s = format_sexpr(&items[1]);
            if cond_s.len() <= 4_096 {
                self.bool_flag_bvs
                    .insert(name.to_owned(), (vt, vf, wt, cond_s));
            }
        }
        if bits <= 128
            && let SExpr::List(ref items) = ast
            && items.len() == 3
            && items[0].is_atom("bvadd")
        {
            for (lit_slot, other_slot) in [(1usize, 2usize), (2, 1)] {
                if let Some((c, w)) = parse_sexpr_bv_lit(&items[lit_slot])
                    && w == bits
                    && let Some(base) = items[other_slot].as_atom()
                    && parse_bv_lit(base).is_none()
                {
                    let (root, total_c) = if let Some((prev_base, prev_c, prev_w)) =
                        self.bv_add_const.get(base)
                        && *prev_w == w
                    {
                        (prev_base.clone(), c.wrapping_add(*prev_c) & bv_mask(w))
                    } else {
                        (base.to_owned(), c)
                    };
                    self.bv_add_const
                        .insert(name.to_owned(), (root, total_c, w));
                    break;
                }
            }
        }
        if bits == 64
            && let SExpr::List(ref items) = ast
            && items.len() == 2
            && let SExpr::List(ref op_parts) = items[0]
            && parse_extend_op(op_parts) == Some((false, 32))
            && is_simple_lo32_inner(&items[1])
        {
            let inner32 = format_sexpr(&items[1]);
            if inner32.len() <= 256 {
                self.lo32_ext.insert(name.to_owned(), inner32);
            }
        }
        if let SExpr::List(ref items) = ast
            && items.len() == 3
            && items[0].is_atom("bvand")
        {
            let (a_s, b_s) = (format_sexpr(&items[1]), format_sexpr(&items[2]));
            if a_s.len() + b_s.len() <= 4_096 {
                self.bv_ands.insert(name.to_owned(), (a_s, b_s));
            }
        }
        if bits >= 128 {
            let mut parts = Vec::new();
            if self
                .collect_bv_parts(&ast, &mut parts, infer_width)
                .is_some()
                && parts.len() >= 2
                && parts.len() <= 32
                && parts.iter().map(|(w, _)| u32::from(*w)).sum::<u32>() == u32::from(bits)
            {
                let part_ubs: Vec<(u16, u16)> = parts
                    .iter()
                    .map(|(w, s)| {
                        let ub = if *w == 8 {
                            parse_single_sexpr(s.as_str())
                                .map_or(255, |p_ast| self.expr_ub_u8(&p_ast, infer_width))
                        } else {
                            256
                        };
                        (*w, ub)
                    })
                    .collect();
                if part_ubs.iter().any(|&(w, ub)| w == 8 && ub < 255) {
                    self.vec_ub_u8.insert(name.to_owned(), part_ubs);
                }
                let (max_part_len, max_total_len) = if self.simd_bv_tactic {
                    (4_096usize, 16_384usize)
                } else {
                    (32_768usize, 131_072usize)
                };
                if parts.iter().all(|(_, s)| s.len() <= max_part_len)
                    && parts.iter().map(|(_, s)| s.len()).sum::<usize>() <= max_total_len
                {
                    self.bv_parts.insert(name.to_owned(), parts);
                }
            }
        }
    }

    fn collect_bv_parts(
        &self,
        node: &SExpr<'_>,
        out: &mut Vec<(u16, String)>,
        infer_width: &impl Fn(&SExpr<'_>) -> Option<u16>,
    ) -> Option<()> {
        if out.len() > 32 {
            return None;
        }
        match node {
            SExpr::Atom(s) => {
                if let Some(sub) = self.bv_parts.get(s.as_ref()) {
                    out.extend(sub.iter().cloned());
                    return Some(());
                }
                let w = infer_width(node)?;
                out.push((w, s.as_ref().to_owned()));
                Some(())
            }
            SExpr::List(items) => {
                if items.len() == 3 && items[0].is_atom("concat") {
                    self.collect_bv_parts(&items[2], out, infer_width)?;
                    return self.collect_bv_parts(&items[1], out, infer_width);
                }
                if items.len() == 2
                    && let SExpr::List(ref op_parts) = items[0]
                    && let Some((false, extra)) = parse_extend_op(op_parts)
                    && infer_width(&items[1]).is_some()
                {
                    self.collect_bv_parts(&items[1], out, infer_width)?;
                    let mut rem = extra;
                    while rem > 0 {
                        let chunk = rem.min(128);
                        out.push((chunk, bv_u128(0, chunk)));
                        rem -= chunk;
                    }
                    return Some(());
                }
                let w = infer_width(node)?;
                out.push((w, format_sexpr(node)));
                Some(())
            }
        }
    }

    pub(crate) fn parse_zero_bv_width(&self, node: &SExpr<'_>) -> Option<u16> {
        match node {
            SExpr::Atom(s) => {
                if let Some((0, w)) = parse_bv_lit(s.as_ref()) {
                    return Some(w);
                }
                if let Some(hex) = s.strip_prefix("#x")
                    && !hex.is_empty()
                    && hex.bytes().all(|b| b == b'0')
                {
                    return u16::try_from(hex.len().checked_mul(4)?).ok();
                }
                if let Some(bin) = s.strip_prefix("#b")
                    && !bin.is_empty()
                    && bin.bytes().all(|b| b == b'0')
                {
                    return u16::try_from(bin.len()).ok();
                }
                self.zero_bvs.get(s.as_ref()).copied()
            }
            SExpr::List(parts) => {
                if parts.len() == 3 && parts[0].is_atom("_") && parts[1].is_atom("bv0") {
                    parts[2].as_atom()?.parse::<u16>().ok()
                } else {
                    None
                }
            }
        }
    }

    pub(crate) fn is_extract_foldable(
        &self,
        node: &SExpr<'_>,
        hi: u16,
        infer_width: &impl Fn(&SExpr<'_>) -> Option<u16>,
    ) -> bool {
        if parse_sexpr_bv_lit(node).is_some() || self.parse_zero_bv_width(node).is_some() {
            return true;
        }
        let SExpr::List(items) = node else {
            return false;
        };
        if items.len() == 3 && items[0].is_atom("concat") {
            return true;
        }
        if items.len() == 2
            && let SExpr::List(ref op_parts) = items[0]
            && parse_extend_op(op_parts).is_some()
        {
            return infer_width(&items[1]).is_some_and(|w| hi < w);
        }
        false
    }

    pub(crate) fn extract_from_parts<'a>(
        &'a self,
        hi: u16,
        lo: u16,
        parts: &'a [(u16, String)],
        simplify_ext: &impl Fn(u16, u16, SExpr<'a>) -> SExpr<'a>,
        simplify_cat: &impl Fn(SExpr<'a>, SExpr<'a>) -> SExpr<'a>,
    ) -> Option<SExpr<'a>> {
        let mut slices = Vec::new();
        let mut cur_lo = 0u16;
        for (pw, p_str) in parts {
            let cur_hi = cur_lo.checked_add(*pw)?.checked_sub(1)?;
            if cur_hi >= lo && cur_lo <= hi {
                let ov_lo = lo.max(cur_lo);
                let ov_hi = hi.min(cur_hi);
                let ast = parse_single_sexpr(p_str.as_str())?;
                slices.push(simplify_ext(ov_hi - cur_lo, ov_lo - cur_lo, ast));
            }
            cur_lo = cur_lo.checked_add(*pw)?;
        }
        let mut iter = slices.into_iter();
        let mut acc = iter.next()?;
        for hi_piece in iter {
            acc = simplify_cat(hi_piece, acc);
        }
        Some(acc)
    }

    fn matches_fp_bv(&self, fp: &SExpr<'_>, bv: &SExpr<'_>) -> bool {
        if let SExpr::List(fp_items) = fp
            && fp_items.len() == 2
            && let SExpr::List(ref op_parts) = fp_items[0]
            && is_to_fp_bv_op(op_parts)
            && &fp_items[1] == bv
        {
            return true;
        }
        if let SExpr::List(bv_items) = bv
            && bv_items.len() == 2
            && bv_items[0].is_atom("fp.to_ieee_bv")
            && &bv_items[1] == fp
        {
            return true;
        }
        if let (Some(bv_sym), Some(fp_sym)) = (bv.as_atom(), fp.as_atom()) {
            return self.fp_ieee_bvs.get(bv_sym).map(String::as_str) == Some(fp_sym);
        }
        false
    }

    pub(crate) fn simplify_ite_eq<'a>(
        &'a self,
        is_distinct: bool,
        ite_node: &SExpr<'a>,
        other: &SExpr<'a>,
    ) -> Option<SExpr<'a>> {
        if let Some(sym) = ite_node.as_atom()
            && let Some((vt, vf, w, cond_s)) = self.bool_flag_bvs.get(sym)
            && let Some((vo, wo)) = parse_sexpr_bv_lit(other)
            && *w == wo
            && let Some(cond_ast) = parse_single_sexpr(cond_s.as_str())
        {
            return resolve_ite_branch_eq(is_distinct, cond_ast, *vt, *vf, vo);
        }
        let SExpr::List(items) = ite_node else {
            return None;
        };
        if items.len() != 4 || !items[0].is_atom("ite") {
            return None;
        }
        let cond = &items[1];
        let t_e = &items[2];
        let f_e = &items[3];
        if let (Some((vt, wt)), Some((vf, wf)), Some((vo, wo))) = (
            parse_sexpr_bv_lit(t_e),
            parse_sexpr_bv_lit(f_e),
            parse_sexpr_bv_lit(other),
        ) && wt == wf
            && wf == wo
            && wt <= 128
            && vt != vf
        {
            return resolve_ite_branch_eq(is_distinct, cond.clone(), vt, vf, vo);
        }
        if other == f_e
            && let SExpr::List(c_items) = cond
            && c_items.len() == 3
            && c_items[0]
                .as_atom()
                .is_some_and(|op| op == "fp.lt" || op == "fp.gt")
        {
            let (fx, fy) = (&c_items[1], &c_items[2]);
            let direct = self.matches_fp_bv(fx, t_e) && self.matches_fp_bv(fy, f_e);
            let swapped = self.matches_fp_bv(fx, f_e) && self.matches_fp_bv(fy, t_e);
            if direct || swapped {
                return Some(if is_distinct {
                    cond.clone()
                } else {
                    simplify_not(cond.clone())
                });
            }
        }
        None
    }
}

pub(crate) fn is_to_fp_bv_op(parts: &[SExpr<'_>]) -> bool {
    parts.len() == 4
        && parts[0].is_atom("_")
        && parts[1].is_atom("to_fp")
        && parts[2].as_atom().is_some()
        && parts[3].as_atom().is_some()
}

pub(crate) fn bv_const_add_fold(c1: u128, c2: u128, w: u16) -> SExpr<'static> {
    SExpr::owned(bv_u128(c1.wrapping_add(c2) & bv_mask(w), w))
}

fn resolve_ite_branch_eq<'a>(
    is_distinct: bool,
    cond: SExpr<'a>,
    vt: u128,
    vf: u128,
    vo: u128,
) -> Option<SExpr<'a>> {
    if vo == vt {
        Some(if is_distinct {
            simplify_not(cond)
        } else {
            cond
        })
    } else if vo == vf {
        Some(if is_distinct {
            cond
        } else {
            simplify_not(cond)
        })
    } else {
        None
    }
}

fn is_simple_lo32_inner(node: &SExpr<'_>) -> bool {
    match node {
        SExpr::Atom(_) => true,
        SExpr::List(items) if items.len() == 2 => {
            if let SExpr::List(ref op) = items[0]
                && op.len() == 4
                && op[0].is_atom("_")
                && op[1].is_atom("extract")
                && op[2].is_atom("31")
                && op[3].is_atom("0")
                && let SExpr::List(ref sub) = items[1]
            {
                return sub.len() == 3 && sub[0].is_atom("select");
            }
            false
        }
        _ => false,
    }
}

fn is_fp32_pos_zero(node: &SExpr<'_>) -> bool {
    if let SExpr::List(items) = node
        && items.len() == 2
        && let SExpr::List(ref op) = items[0]
        && op.len() == 4
        && op[0].is_atom("_")
        && op[1].is_atom("to_fp")
        && op[2].is_atom("8")
        && op[3].is_atom("24")
    {
        return items[1].is_atom("#x00000000");
    }
    false
}

pub(crate) fn cse_bv_atom<'a>(
    bv_cse: &'a HashMap<(u16, String), String>,
    w: Option<u16>,
    node: &SExpr<'a>,
) -> Option<SExpr<'a>> {
    if !matches!(node, SExpr::Atom(_))
        && let Some(sym) = bv_cse.get(&(w?, format_sexpr(node)))
    {
        return Some(SExpr::lit(sym));
    }
    None
}

pub(crate) fn simplify_store_cse<'a>(
    bv_cse: &'a HashMap<(u16, String), String>,
    arr_cse: &'a HashMap<String, String>,
    idx_w: Option<u16>,
    arr: SExpr<'a>,
    idx: SExpr<'a>,
    val: SExpr<'a>,
) -> SExpr<'a> {
    let idx = cse_bv_atom(bv_cse, idx_w, &idx).unwrap_or(idx);
    let node = SExpr::List(vec![SExpr::lit("store"), arr, idx, val]);
    if let Some(sym) = arr_cse.get(&format_sexpr(&node)) {
        return SExpr::lit(sym);
    }
    node
}

/// Sound definitional CSE and `0..=64` range-preserving truncation collapse
/// for `bv_popcnt64` across IR and decoded x86 `SmtBuilder` encodings.
#[derive(Clone, Debug, Default)]
pub(crate) struct PopcntCseState {
    bv_defs: HashMap<String, String>,
    popcnt_cache: HashMap<(bool, String), String>,
    popcnt_syms: HashSet<String>,
    popcnt_truncs: HashMap<String, (u16, String)>,
}

impl PopcntCseState {
    pub(crate) fn record_bv_def(&mut self, bits: u16, name: &str, canonical: &str) {
        if bits == 64
            && canonical.len() <= 512
            && (canonical.starts_with("(bvxor ") || canonical.starts_with("(select "))
        {
            self.bv_defs.insert(name.to_owned(), canonical.to_owned());
        } else if (8..=32).contains(&bits)
            && !self.popcnt_syms.is_empty()
            && let Some(SExpr::List(items)) = parse_single_sexpr(canonical)
            && items.len() == 2
            && let SExpr::List(ref op) = items[0]
            && op.len() == 4
            && op[0].is_atom("_")
            && op[1].is_atom("extract")
            && op[3].is_atom("0")
            && let Ok(hi) = op[2].as_atom().unwrap_or("").parse::<u16>()
            && hi + 1 == bits
            && let Some(sym) = items[1].as_atom()
            && self.popcnt_syms.contains(sym)
        {
            self.popcnt_truncs
                .insert(name.to_owned(), (bits, sym.to_owned()));
        }
    }

    pub(crate) fn collapse_zext_popcnt(&self, expr: &str) -> Option<String> {
        if self.popcnt_syms.is_empty() {
            return None;
        }
        let SExpr::List(items) = parse_single_sexpr(expr)? else {
            return None;
        };
        if items.len() != 2 {
            return None;
        }
        let SExpr::List(ref zop) = items[0] else {
            return None;
        };
        let Some((false, extra)) = parse_extend_op(zop) else {
            return None;
        };
        if let Some(inner_sym) = items[1].as_atom()
            && let Some((w, pop_sym)) = self.popcnt_truncs.get(inner_sym)
            && *w + extra == 64
        {
            return Some(pop_sym.clone());
        }
        let SExpr::List(ref ext_items) = items[1] else {
            return None;
        };
        if ext_items.len() != 2 {
            return None;
        }
        let SExpr::List(ref eop) = ext_items[0] else {
            return None;
        };
        if eop.len() == 4
            && eop[0].is_atom("_")
            && eop[1].is_atom("extract")
            && eop[3].is_atom("0")
            && let Ok(hi) = eop[2].as_atom()?.parse::<u16>()
            && (7..=63).contains(&hi)
            && (hi + 1) + extra == 64
            && let Some(sym) = ext_items[1].as_atom()
            && self.popcnt_syms.contains(sym)
        {
            return Some(sym.to_owned());
        }
        None
    }

    fn resolve_and_canon<'a>(&'a self, node: SExpr<'a>, depth: u8) -> SExpr<'a> {
        match node {
            SExpr::Atom(s) => {
                if depth < 4
                    && let Some(def_str) = self.bv_defs.get(s.as_ref())
                    && let Some(def_ast) = parse_single_sexpr(def_str.as_str())
                {
                    return self.resolve_and_canon(def_ast, depth + 1);
                }
                SExpr::Atom(s)
            }
            SExpr::List(items) => {
                if items.len() == 3 && items[0].is_atom("bvxor") {
                    let mut it = items.into_iter();
                    let head = it.next().unwrap();
                    let a = self.resolve_and_canon(it.next().unwrap(), depth);
                    let b = self.resolve_and_canon(it.next().unwrap(), depth);
                    let (sa, sb) = (format_sexpr(&a), format_sexpr(&b));
                    if sa <= sb {
                        SExpr::List(vec![head, a, b])
                    } else {
                        SExpr::List(vec![head, b, a])
                    }
                } else {
                    SExpr::List(
                        items
                            .into_iter()
                            .map(|c| self.resolve_and_canon(c, depth))
                            .collect(),
                    )
                }
            }
        }
    }

    pub(crate) fn canonicalize_popcnt_arg(&self, x: &str) -> String {
        let Some(ast) = parse_single_sexpr(x) else {
            return x.to_owned();
        };
        format_sexpr(&self.resolve_and_canon(ast, 0))
    }

    pub(crate) fn lookup_popcnt(&self, simd_bv: bool, canon_x: &str) -> Option<String> {
        self.popcnt_cache
            .get(&(simd_bv, canon_x.to_owned()))
            .cloned()
    }

    pub(crate) fn insert_popcnt(&mut self, simd_bv: bool, canon_x: String, sym: &str) {
        self.popcnt_syms.insert(sym.to_owned());
        self.popcnt_cache.insert((simd_bv, canon_x), sym.to_owned());
    }
}

fn extract_byte_over_bvxor(canon_x: &str, hi: u16, lo: u16) -> String {
    if let Some(SExpr::List(items)) = parse_single_sexpr(canon_x)
        && items.len() == 3
        && items[0].is_atom("bvxor")
    {
        let ea = extract(hi, lo, &format_sexpr(&items[1]));
        let eb = extract(hi, lo, &format_sexpr(&items[2]));
        if ea <= eb {
            return bvxor(&ea, &eb);
        }
        return bvxor(&eb, &ea);
    }
    extract(hi, lo, canon_x)
}

/// Pure `QF_BV` population count over a 64-bit bitvector, factorized per byte.
#[must_use]
pub fn bv_popcnt64(b: &mut SmtBuilder, x: &str) -> String {
    let canon_x = b.popcnt_norm.canonicalize_popcnt_arg(x);
    if let Some(hit) = b.popcnt_norm.lookup_popcnt(b.simd_bv_tactic, &canon_x) {
        return hit;
    }
    let (mut acc, mut par) = (None::<String>, None::<String>);
    for j in 0u16..8 {
        let raw_bj = extract_byte_over_bvxor(&canon_x, 8 * j + 7, 8 * j);
        let bj = b.normalize_term(&raw_bj, Some(8));
        if bj == "#x00" {
            continue;
        }
        let s = b.define_bv("pop_b", 8, &bj);
        let sum4 = |b: &mut SmtBuilder, base: u16, tag: &str| {
            let b0 = zero_extend(7, &extract(base, base, &s));
            let b1 = zero_extend(7, &extract(base + 1, base + 1, &s));
            let b2 = zero_extend(7, &extract(base + 2, base + 2, &s));
            let b3 = zero_extend(7, &extract(base + 3, base + 3, &s));
            let expr = bvadd(&bvadd(&b0, &b1), &bvadd(&b2, &b3));
            if b.simd_bv_tactic {
                b.define_bv(tag, 8, &expr)
            } else {
                expr
            }
        };
        let lo = sum4(b, 0, "p8_lo");
        let hi = sum4(b, 4, "p8_hi");
        let p8_expr = bvadd(&lo, &hi);
        let p8 = if b.simd_bv_tactic {
            b.define_bv("p8_3", 8, &p8_expr)
        } else {
            p8_expr
        };
        let p64 = zero_extend(56, &p8);
        acc = Some(acc.map_or(p64.clone(), |a| bvadd(&a, &p64)));
        if b.simd_bv_tactic {
            for k in 0u16..8 {
                let bk = b.normalize_term(&extract(k, k, &bj), Some(1));
                if bk != "#b0" {
                    par = Some(par.map_or(bk.clone(), |p| bvxor(&p, &bk)));
                }
            }
        }
    }
    let res = if let Some(sum) = acc {
        let s64 = b.define_bv("popcnt", 64, &sum);
        if !b.simd_bv_tactic {
            s64
        } else {
            let b0 = b.define_bv("pop_p0", 1, par.as_deref().unwrap_or("#b0"));
            let hi = b.define_bv("pop_hi", 63, &extract(63, 1, &s64));
            b.define_bv("popcnt", 64, &concat(&hi, &b0))
        }
    } else {
        bv_u64(0, 64)
    };
    b.popcnt_norm.insert_popcnt(b.simd_bv_tactic, canon_x, &res);
    res
}

#[cfg(test)]
mod tests {
    use crate::tv::smt2::{SmtBuilder, TvVerdict};
    use crate::tv::smt2_fp_mem::fp_cse::define_fp32;

    #[test]
    fn qf_bvfp_sub_rne_zero_lt_identity_and_negative_swap() {
        let mut b = SmtBuilder::new();
        b.mark_uses_fp();
        let a = b.declare_bv("a", 32);
        let c = b.declare_bv("b", 32);
        let fa = format!("((_ to_fp 8 24) {a})");
        let fc = format!("((_ to_fp 8 24) {c})");
        let sub_ba = format!("(fp.sub RNE {fc} {fa})");
        b.assert(&format!(
            "(distinct (fp.lt {fa} {fc}) (fp.lt ((_ to_fp 8 24) #x00000000) {sub_ba}))"
        ));
        assert_eq!(
            b.check_sat().expect("z3 qf_bvfp"),
            TvVerdict::ProvenEquivalent
        );

        let mut neg = SmtBuilder::new();
        neg.mark_uses_fp();
        let a2 = neg.declare_bv("a", 32);
        let c2 = neg.declare_bv("b", 32);
        let fa2 = format!("((_ to_fp 8 24) {a2})");
        let fc2 = format!("((_ to_fp 8 24) {c2})");
        neg.assert(&format!(
            "(distinct (fp.lt {fc2} {fa2}) (fp.lt ((_ to_fp 8 24) #x00000000) (fp.sub RNE {fc2} {fa2})))"
        ));
        assert!(matches!(
            neg.check_sat().expect("z3 qf_bvfp neg"),
            TvVerdict::Counterexample(_)
        ));

        let mut norm_b = SmtBuilder::new();
        let na = norm_b.declare_bv("a", 32);
        let nb = norm_b.declare_bv("b", 32);
        let fp_sym = define_fp32(
            &mut norm_b,
            "sub_ba",
            &format!("(fp.sub RNE ((_ to_fp 8 24) {nb}) ((_ to_fp 8 24) {na}))"),
        );
        let rewritten = norm_b.normalize_term(
            &format!("(fp.lt ((_ to_fp 8 24) #x00000000) {fp_sym})"),
            None,
        );
        assert_eq!(
            rewritten,
            format!("(fp.lt ((_ to_fp 8 24) {na}) ((_ to_fp 8 24) {nb}))")
        );
    }
}
