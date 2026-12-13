//! Algebraic, array, extract/extend, shift and commutative-binary simplification
//! rules for `SmtNormalizer`.

use super::SmtNormalizer;
use super::normalize::*;
use crate::tv::sexpr::{SExpr, bv_mask, format_sexpr, parse_sexpr_bv_lit, parse_single_sexpr};
use crate::tv::smt2::bv_u128;
use crate::tv::smt2_bv_norm::{bv_const_add_fold, cse_bv_atom};

fn extract_wide_bv_lit(arg: &SExpr<'_>, hi: u16, lo: u16) -> Option<u128> {
    let out_w = hi.checked_sub(lo)? + 1;
    if out_w > 128 {
        return None;
    }
    let s = arg.as_atom()?;
    if let Some(hex) = s.strip_prefix("#x") {
        let total_bits = hex.len().checked_mul(4)?;
        if usize::from(hi) >= total_bits {
            return None;
        }
        let hb = hex.as_bytes();
        let mut acc = 0u128;
        for bit in lo..=hi {
            let b_idx = usize::from(bit);
            let ch = hb[hb.len() - 1 - (b_idx / 4)];
            let nib = match ch {
                b'0'..=b'9' => ch - b'0',
                b'a'..=b'f' => ch - b'a' + 10,
                b'A'..=b'F' => ch - b'A' + 10,
                _ => return None,
            };
            acc |= u128::from((nib >> (b_idx % 4)) & 1) << u32::from(bit - lo);
        }
        return Some(acc);
    }
    if let Some(bin) = s.strip_prefix("#b") {
        if usize::from(hi) >= bin.len() {
            return None;
        }
        let bb = bin.as_bytes();
        let mut acc = 0u128;
        for bit in lo..=hi {
            let b_idx = usize::from(bit);
            let bit_val = match bb[bb.len() - 1 - b_idx] {
                b'0' => 0u128,
                b'1' => 1u128,
                _ => return None,
            };
            acc |= bit_val << u32::from(bit - lo);
        }
        return Some(acc);
    }
    None
}

fn unwrap_zext_min1<'a>(node: &SExpr<'a>) -> Option<(SExpr<'a>, u16)> {
    let SExpr::List(items) = node else {
        return None;
    };
    if items.len() == 2
        && let SExpr::List(ref op_parts) = items[0]
        && let Some((false, k)) = parse_extend_op(op_parts)
        && k >= 1
    {
        return Some((items[1].clone(), k));
    }
    if items.len() == 3
        && items[0].is_atom("concat")
        && let Some((0, k)) = parse_sexpr_bv_lit(&items[1])
        && k >= 1
    {
        return Some((items[2].clone(), k));
    }
    None
}

impl SmtNormalizer {
    fn is_extract_reducible(&self, node: &SExpr<'_>) -> bool {
        if parse_sexpr_bv_lit(node).is_some() || self.lanes.parse_zero_bv_width(node).is_some() {
            return true;
        }
        match node {
            SExpr::Atom(sym) => self.lanes.get_parts(sym.as_ref()).is_some(),
            SExpr::List(items) => match items.first() {
                Some(SExpr::Atom(op)) => {
                    matches!(op.as_ref(), "concat" | "bvxor" | "bvlshr")
                }
                Some(SExpr::List(op_parts)) => {
                    parse_extract_op(op_parts).is_some() || parse_extend_op(op_parts).is_some()
                }
                _ => false,
            },
        }
    }

    /// Strictly sound concrete-index store-to-load forwarding:
    /// - Forward `(select (store m a1 v) a2)` ONLY when `a1 == a2` syntactically.
    /// - Step past a store ONLY when BOTH `a1` and `a2` are concrete constants with `a1 != a2`.
    /// - NEVER step past any symbolic or potentially aliasing store.
    pub(super) fn simplify_select<'a>(&'a self, arr: SExpr<'a>, idx: SExpr<'a>) -> SExpr<'a> {
        let idx = cse_bv_atom(&self.bv_cse, self.infer_width(&idx), &idx).unwrap_or(idx);
        let idx_str = format_sexpr(&idx);
        let idx_lit = parse_sexpr_bv_lit(&idx);
        let mut cur = arr;
        for _ in 0..256 {
            let store_parts = match &cur {
                SExpr::List(items) if items.len() == 4 && items[0].is_atom("store") => {
                    Some((items[1].clone(), items[2].clone(), items[3].clone()))
                }
                SExpr::Atom(sym) => self.arr_stores.get(sym.as_ref()).and_then(|(b, a, v)| {
                    Some((
                        parse_single_sexpr(b)?,
                        parse_single_sexpr(a)?,
                        parse_single_sexpr(v)?,
                    ))
                }),
                _ => None,
            };
            let Some((base, a1, val)) = store_parts else {
                match &cur {
                    SExpr::List(items)
                        if items.len() == 2
                            && matches!(
                                &items[0],
                                SExpr::List(as_items)
                                    if as_items.len() == 3
                                        && as_items[0].is_atom("as")
                                        && as_items[1].is_atom("const")
                            ) =>
                    {
                        return items[1].clone();
                    }
                    SExpr::Atom(sym) => {
                        if let Some(val) = self.arr_consts.get(sym.as_ref()) {
                            return parse_single_sexpr(val)
                                .unwrap_or_else(|| SExpr::owned(val.clone()));
                        }
                    }
                    _ => {}
                }
                break;
            };
            let a1_str = format_sexpr(&a1);
            if a1_str == idx_str {
                return val;
            }
            if let (Some((c1, w1)), Some((c2, w2))) = (parse_sexpr_bv_lit(&a1), idx_lit)
                && w1 == w2
                && c1 != c2
            {
                cur = base;
                continue;
            }
            break;
        }
        SExpr::List(vec![SExpr::lit("select"), cur, idx])
    }

    pub(super) fn simplify_concat<'a>(&'a self, hi: SExpr<'a>, lo: SExpr<'a>) -> SExpr<'a> {
        if let (Some((v_hi, w_hi)), Some((v_lo, w_lo))) =
            (parse_sexpr_bv_lit(&hi), parse_sexpr_bv_lit(&lo))
            && w_hi + w_lo <= 128
        {
            let combined = (v_hi << u32::from(w_lo)) | v_lo;
            return SExpr::owned(bv_u128(combined, w_hi + w_lo));
        }
        if let Some(hi_sym) = hi.as_atom()
            && let Some((base_x, mask_w)) = self.sign_masks.get(hi_sym)
            && lo.is_atom(base_x)
            && self.infer_width(&lo) == Some(*mask_w)
        {
            return make_extend(true, *mask_w, lo);
        }
        if let Some((base_x, mask_w)) = match_sign_mask_sexpr(&hi, &self.widths)
            && lo.is_atom(&base_x)
            && self.infer_width(&lo) == Some(mask_w)
        {
            return make_extend(true, mask_w, lo);
        }
        if let Some(k) = self.lanes.parse_zero_bv_width(&hi)
            && k >= 1
            && let SExpr::List(ref lo_items) = lo
            && lo_items.len() == 2
            && let SExpr::List(ref op_parts) = lo_items[0]
            && let Some((m_hi, 0)) = parse_extract_op(op_parts)
            && let Some(m) = m_hi.checked_add(1)
            && m < 128
            && let Some(new_hi) = m_hi.checked_add(k)
            && let Some((w_s, ub_s)) =
                self.lanes
                    .expr_ub_u128(&lo_items[1], &|n| self.infer_width(n), 0)
            && new_hi < w_s
            && ub_s < (1u128 << u32::from(m))
        {
            return self.simplify_extract(new_hi, 0, lo_items[1].clone());
        }
        SExpr::List(vec![SExpr::lit("concat"), hi, lo])
    }

    pub(super) fn simplify_extract<'a>(&'a self, hi: u16, lo: u16, arg: SExpr<'a>) -> SExpr<'a> {
        let out_w = hi - lo + 1;
        if let Some((val, w)) = parse_sexpr_bv_lit(&arg)
            && w <= 128
            && hi < w
        {
            let shifted = val >> u32::from(lo);
            return SExpr::owned(bv_u128(shifted & bv_mask(out_w), out_w));
        }
        if let Some(val) = extract_wide_bv_lit(&arg, hi, lo) {
            return SExpr::owned(bv_u128(val, out_w));
        }
        if out_w <= 128
            && let Some(zw) = self.lanes.parse_zero_bv_width(&arg)
            && hi < zw
        {
            return SExpr::owned(bv_u128(0, out_w));
        }
        if self.infer_width(&arg) == Some(out_w) && lo == 0 {
            return arg;
        }
        if lo < 128
            && out_w <= 128
            && let Some((w_s, ub_s)) = self.lanes.expr_ub_u128(&arg, &|n| self.infer_width(n), 0)
            && hi < w_s
            && ub_s < (1u128 << u32::from(lo))
        {
            return SExpr::owned(bv_u128(0, out_w));
        }
        if self.uses_fp
            && hi == 31
            && lo == 0
            && let Some(sym) = arg.as_atom()
            && let Some(inner_ast) = self.lanes.lookup_lo32_ext_ast(sym)
        {
            return inner_ast;
        }
        if let Some(sym) = arg.as_atom()
            && let Some(parts) = self.lanes.get_parts(sym)
            && let Some(resolved) = self.lanes.extract_from_parts(
                hi,
                lo,
                parts,
                &|h, l, a| self.simplify_extract(h, l, a),
                &|h, l| self.simplify_concat(h, l),
            )
        {
            return resolved;
        }
        if out_w <= 128 {
            let bvand_pair = match &arg {
                SExpr::Atom(sym) => self
                    .lanes
                    .lookup_bv_and(sym.as_ref())
                    .and_then(|(a, b)| Some((parse_single_sexpr(a)?, parse_single_sexpr(b)?))),
                SExpr::List(inner) if inner.len() == 3 && inner[0].is_atom("bvand") => {
                    Some((inner[1].clone(), inner[2].clone()))
                }
                _ => None,
            };
            if let Some((a, b)) = bvand_pair {
                let is_zero = |e: &SExpr<'_>| {
                    parse_sexpr_bv_lit(e).is_some_and(|(v, _)| v == 0)
                        || self.lanes.parse_zero_bv_width(e).is_some()
                };
                let all_ones = bv_mask(out_w);
                let is_ones = |e: &SExpr<'_>| {
                    parse_sexpr_bv_lit(e).is_some_and(|(v, w)| w == out_w && v == all_ones)
                };
                let ea = self.simplify_extract(hi, lo, a);
                let eb = self.simplify_extract(hi, lo, b);
                if is_zero(&ea) || is_zero(&eb) {
                    return SExpr::owned(bv_u128(0, out_w));
                }
                if is_ones(&ea) {
                    return eb;
                }
                if is_ones(&eb) {
                    return ea;
                }
            }
            if let SExpr::List(ref inner) = arg
                && inner.len() == 3
                && inner[0].is_atom("bvxor")
                && (self.is_extract_reducible(&inner[1]) || self.is_extract_reducible(&inner[2]))
            {
                let ea = self.simplify_extract(hi, lo, inner[1].clone());
                let eb = self.simplify_extract(hi, lo, inner[2].clone());
                return self.simplify_comm_bin("bvxor", ea, eb, Some(out_w));
            }
        }
        if let SExpr::List(ref inner) = arg {
            if let Some(SExpr::List(op_parts)) = inner.first() {
                if let Some((hi2, lo2)) = parse_extract_op(op_parts)
                    && inner.len() == 2
                {
                    let _ = hi2;
                    return self.simplify_extract(lo2 + hi, lo2 + lo, inner[1].clone());
                }
                if let Some((_, _extra)) = parse_extend_op(op_parts)
                    && inner.len() == 2
                    && let Some(xw) = self.infer_width(&inner[1])
                    && hi < xw
                {
                    return self.simplify_extract(hi, lo, inner[1].clone());
                }
            }
            if inner.len() == 3
                && inner[0].is_atom("bvlshr")
                && let Some((k, w)) = parse_sexpr_bv_lit(&inner[2])
                && w <= 128
                && hi < w
                && self.infer_width(&inner[1]) == Some(w)
            {
                if u128::from(lo) + k >= u128::from(w) {
                    return SExpr::owned(bv_u128(0, out_w));
                }
                if let Ok(sh) = u16::try_from(k)
                    && u32::from(hi) + u32::from(sh) < u32::from(w)
                {
                    return self.simplify_extract(hi + sh, lo + sh, inner[1].clone());
                }
            }
            if inner.len() == 3 && inner[0].is_atom("concat") {
                let hi_e = &inner[1];
                let lo_e = &inner[2];
                if let Some(lo_w) = self.infer_width(lo_e) {
                    if hi < lo_w {
                        return self.simplify_extract(hi, lo, lo_e.clone());
                    }
                    if lo >= lo_w {
                        return self.simplify_extract(hi - lo_w, lo - lo_w, hi_e.clone());
                    }
                    if self.infer_width(hi_e).is_some_and(|hw| hi - lo_w < hw) {
                        let hi_part = self.simplify_extract(hi - lo_w, 0, hi_e.clone());
                        let lo_part = self.simplify_extract(lo_w - 1, lo, lo_e.clone());
                        return self.simplify_concat(hi_part, lo_part);
                    }
                }
            }
            let widths = &self.widths;
            let iw = |n: &SExpr<'_>| infer_expr_width(n, widths);
            if inner.len() == 4
                && inner[0].is_atom("ite")
                && self.lanes.is_extract_foldable(&inner[2], hi, &iw)
                && self.lanes.is_extract_foldable(&inner[3], hi, &iw)
            {
                let nt = self.simplify_extract(hi, lo, inner[2].clone());
                let nf = self.simplify_extract(hi, lo, inner[3].clone());
                return simplify_ite(inner[1].clone(), nt, nf);
            }
            if lo == 0
                && inner.len() == 3
                && let Some(dop) = inner[0].as_atom()
                && matches!(dop, "bvsdiv" | "bvsrem" | "bvudiv" | "bvurem")
            {
                let signed_div = matches!(dop, "bvsdiv" | "bvsrem");
                if let (Some(x), Some(y)) = (
                    unwrap_double_ext(&inner[1], out_w, signed_div, self),
                    unwrap_double_ext(&inner[2], out_w, signed_div, self),
                ) {
                    return SExpr::List(vec![SExpr::owned(dop.to_owned()), x, y]);
                }
            }
        }
        make_extract(hi, lo, arg)
    }

    pub(super) fn simplify_extend<'a>(
        &'a self,
        is_sign: bool,
        extra: u16,
        arg: SExpr<'a>,
    ) -> SExpr<'a> {
        if extra == 0 {
            return arg;
        }
        if let Some((val, w)) = parse_sexpr_bv_lit(&arg) {
            let new_w = w + extra;
            if (1..=128).contains(&w) && new_w <= 128 {
                let ext = if is_sign && ((val >> u32::from(w - 1)) & 1) == 1 {
                    val | (bv_mask(new_w) ^ bv_mask(w))
                } else {
                    val
                };
                return SExpr::owned(bv_u128(ext, new_w));
            }
        }
        if let SExpr::List(ref inner) = arg
            && inner.len() == 2
            && let SExpr::List(ref op_parts) = inner[0]
            && let Some((inner_sign, inner_extra)) = parse_extend_op(op_parts)
            && inner_sign == is_sign
        {
            return make_extend(is_sign, extra + inner_extra, inner[1].clone());
        }
        if !is_sign
            && let SExpr::List(ref inner) = arg
            && inner.len() == 2
            && let SExpr::List(ref op_parts) = inner[0]
            && let Some((m_hi, 0)) = parse_extract_op(op_parts)
            && let Some(m) = m_hi.checked_add(1)
            && m < 128
            && let Some(new_hi) = m_hi.checked_add(extra)
            && let Some((w_s, ub_s)) =
                self.lanes
                    .expr_ub_u128(&inner[1], &|n| self.infer_width(n), 0)
            && new_hi < w_s
            && ub_s < (1u128 << u32::from(m))
        {
            return self.simplify_extract(new_hi, 0, inner[1].clone());
        }
        if !is_sign
            && let SExpr::List(ref inner) = arg
            && inner.len() >= 3
            && inner[0].is_atom("bvadd")
            && self.infer_width(&arg) == Some(8)
        {
            let iw = |n: &SExpr<'_>| self.infer_width(n);
            let sum_ub: u32 = inner[1..].iter().fold(0u32, |acc, t| {
                acc.saturating_add(u32::from(self.lanes.expr_ub_u8(t, &iw)))
            });
            let allow_dist = if self.simd_bv_tactic {
                let is_bvadd = |n: &SExpr<'_>| matches!(n, SExpr::List(xs) if xs.len() >= 3 && xs[0].is_atom("bvadd"));
                inner.len() == 3
                    && (self.lanes.expr_ub_u8(&inner[1], &iw) > 4
                        || self.lanes.expr_ub_u8(&inner[2], &iw) > 4
                        || is_bvadd(&inner[1])
                        || is_bvadd(&inner[2]))
            } else {
                true
            };
            if sum_ub <= 255 && allow_dist {
                let mut iter = inner[1..]
                    .iter()
                    .map(|t| self.simplify_extend(false, extra, t.clone()));
                if let Some(first) = iter.next() {
                    let mut acc = first;
                    for ei in iter {
                        acc = self.simplify_comm_bin("bvadd", acc, ei, Some(8 + extra));
                    }
                    return acc;
                }
            }
        }
        if is_sign
            && let SExpr::List(ref inner) = arg
            && inner.len() == 3
            && inner[0].is_atom("bvsub")
            && let (Some((xa, ka)), Some((xb, kb))) =
                (unwrap_zext_min1(&inner[1]), unwrap_zext_min1(&inner[2]))
        {
            let ea = self.simplify_extend(false, ka + extra, xa);
            let eb = self.simplify_extend(false, kb + extra, xb);
            return SExpr::List(vec![SExpr::lit("bvsub"), ea, eb]);
        }
        make_extend(is_sign, extra, arg)
    }

    pub(super) fn simplify_shift<'a>(
        &'a self,
        op: &str,
        lhs: SExpr<'a>,
        sh: SExpr<'a>,
        expected_bits: Option<u16>,
    ) -> SExpr<'a> {
        let sh_lit = parse_sexpr_bv_lit(&sh);
        let lhs_lit = parse_sexpr_bv_lit(&lhs);
        let width = sh_lit
            .map(|(_, w)| w)
            .or_else(|| self.infer_width(&lhs))
            .or(expected_bits);
        if let Some((0, _)) = sh_lit {
            return lhs;
        }
        if let Some((0, _)) = lhs_lit {
            return lhs;
        }
        if op == "bvshl"
            && let (Some((k, w)), Some(_)) = (sh_lit, width)
            && w <= 128
        {
            if k >= u128::from(w) {
                return SExpr::owned(bv_u128(0, w));
            }
            let factor = 1u128 << (k as u32);
            if let Some((lv, lw)) = lhs_lit
                && lw == w
            {
                return SExpr::owned(bv_u128(lv.wrapping_mul(factor) & bv_mask(w), w));
            }
            return self.simplify_comm_bin("bvmul", lhs, SExpr::owned(bv_u128(factor, w)), Some(w));
        }
        if let (Some((lv, lw)), Some((kv, kw))) = (lhs_lit, sh_lit)
            && lw == kw
            && lw <= 128
            && op == "bvlshr"
        {
            let out = if kv >= u128::from(lw) {
                0
            } else {
                (lv & bv_mask(lw)) >> (kv as u32)
            };
            return SExpr::owned(bv_u128(out, lw));
        }
        SExpr::List(vec![SExpr::owned(op.to_owned()), lhs, sh])
    }

    pub(super) fn fold_add_const<'a>(
        &'a self,
        c1: u128,
        w: u16,
        add_node: &SExpr<'a>,
    ) -> Option<SExpr<'a>> {
        if let Some(sym) = add_node.as_atom()
            && let Some((base, c2, w2)) = self.lanes.lookup_add_const(sym)
            && w == w2
        {
            let sum = bv_const_add_fold(c1, c2, w);
            return Some(self.simplify_comm_bin(
                "bvadd",
                sum,
                SExpr::owned(base.to_owned()),
                Some(w),
            ));
        }
        let SExpr::List(items) = add_node else {
            return None;
        };
        if items.len() != 3 || !items[0].is_atom("bvadd") {
            return None;
        }
        for (lit_slot, other_slot) in [(1usize, 2usize), (2, 1)] {
            if let Some((c2, w2)) = parse_sexpr_bv_lit(&items[lit_slot])
                && w == w2
            {
                let sum = bv_const_add_fold(c1, c2, w);
                return Some(self.simplify_comm_bin(
                    "bvadd",
                    sum,
                    items[other_slot].clone(),
                    Some(w),
                ));
            }
        }
        None
    }

    pub(super) fn distribute_mul_add<'a>(
        &'a self,
        c_lit: &SExpr<'a>,
        w: u16,
        add_node: &SExpr<'a>,
    ) -> Option<SExpr<'a>> {
        let SExpr::List(items) = add_node else {
            return None;
        };
        if items.len() != 3 || !items[0].is_atom("bvadd") {
            return None;
        }
        if parse_sexpr_bv_lit(&items[1]).is_none() && parse_sexpr_bv_lit(&items[2]).is_none() {
            return None;
        }
        let p1 = self.simplify_comm_bin("bvmul", c_lit.clone(), items[1].clone(), Some(w));
        let p2 = self.simplify_comm_bin("bvmul", c_lit.clone(), items[2].clone(), Some(w));
        Some(self.simplify_comm_bin("bvadd", p1, p2, Some(w)))
    }

    pub(super) fn simplify_comm_bin<'a>(
        &'a self,
        op: &str,
        lhs: SExpr<'a>,
        rhs: SExpr<'a>,
        expected_bits: Option<u16>,
    ) -> SExpr<'a> {
        let la = parse_sexpr_bv_lit(&lhs);
        let lb = parse_sexpr_bv_lit(&rhs);
        let w = expected_bits
            .or_else(|| self.infer_width(&lhs))
            .or_else(|| self.infer_width(&rhs));

        if let (Some((va, wa)), Some((vb, wb))) = (la, lb)
            && wa == wb
            && wa <= 128
        {
            let m = bv_mask(wa);
            match op {
                "bvadd" => return SExpr::owned(bv_u128(va.wrapping_add(vb) & m, wa)),
                "bvmul" => return SExpr::owned(bv_u128(va.wrapping_mul(vb) & m, wa)),
                "bvand" => return SExpr::owned(bv_u128(va & vb, wa)),
                "bvor" => return SExpr::owned(bv_u128(va | vb, wa)),
                "bvxor" => return SExpr::owned(bv_u128(va ^ vb, wa)),
                "=" => return SExpr::lit(if va == vb { "true" } else { "false" }),
                "distinct" => {
                    return SExpr::lit(if va != vb { "true" } else { "false" });
                }
                _ => {}
            }
        }

        if lhs == rhs {
            match op {
                "bvand" | "bvor" => return lhs,
                "bvxor" => {
                    if let Some(bw) = w {
                        return SExpr::owned(bv_u128(0, bw));
                    }
                }
                "=" => return SExpr::lit("true"),
                "distinct" => return SExpr::lit("false"),
                _ => {}
            }
        }

        match op {
            "=" | "distinct" => {
                let is_distinct = op == "distinct";
                if let Some(res) = self
                    .lanes
                    .simplify_ite_eq(is_distinct, &lhs, &rhs)
                    .or_else(|| self.lanes.simplify_ite_eq(is_distinct, &rhs, &lhs))
                {
                    return res;
                }
            }
            "bvadd" => {
                if matches!(la, Some((0, _))) {
                    return rhs;
                }
                if matches!(lb, Some((0, _))) {
                    return lhs;
                }
                if let Some((c1, w1)) = la.filter(|(_, w)| *w <= 128)
                    && let Some(folded) = self.fold_add_const(c1, w1, &rhs)
                {
                    return folded;
                }
                if let Some((c1, w1)) = lb.filter(|(_, w)| *w <= 128)
                    && let Some(folded) = self.fold_add_const(c1, w1, &lhs)
                {
                    return folded;
                }
            }
            "bvor" | "bvxor" => {
                if matches!(la, Some((0, _))) {
                    return rhs;
                }
                if matches!(lb, Some((0, _))) {
                    return lhs;
                }
            }
            "bvmul" => {
                if matches!(la, Some((0, _))) {
                    return lhs;
                }
                if matches!(lb, Some((0, _))) {
                    return rhs;
                }
                if matches!(la, Some((1, _))) {
                    return rhs;
                }
                if matches!(lb, Some((1, _))) {
                    return lhs;
                }
                if let Some((_, w1)) = la
                    && w1 <= 128
                    && let Some(dist) = self.distribute_mul_add(&lhs, w1, &rhs)
                {
                    return dist;
                }
                if let Some((_, w2)) = lb
                    && w2 <= 128
                    && let Some(dist) = self.distribute_mul_add(&rhs, w2, &lhs)
                {
                    return dist;
                }
            }
            "bvand" => {
                if matches!(la, Some((0, _))) {
                    return lhs;
                }
                if matches!(lb, Some((0, _))) {
                    return rhs;
                }
                if let Some((va, wa)) = la
                    && wa <= 128
                    && va == bv_mask(wa)
                {
                    return rhs;
                }
                if let Some((vb, wb)) = lb
                    && wb <= 128
                    && vb == bv_mask(wb)
                {
                    return lhs;
                }
                if let (Some((vb, wb)), SExpr::List(inner)) = (lb, &lhs)
                    && inner.len() == 3
                    && inner[0].is_atom("bvand")
                    && let Some((vm, wm)) = parse_sexpr_bv_lit(&inner[2])
                    && wb == wm
                    && wb <= 128
                {
                    return self.simplify_comm_bin(
                        "bvand",
                        inner[1].clone(),
                        SExpr::owned(bv_u128(vb & vm, wb)),
                        Some(wb),
                    );
                }
            }
            _ => {}
        }

        let sa = format_sexpr(&lhs);
        let sb = format_sexpr(&rhs);
        if sa <= sb {
            SExpr::List(vec![SExpr::owned(op.to_owned()), lhs, rhs])
        } else {
            SExpr::List(vec![SExpr::owned(op.to_owned()), rhs, lhs])
        }
    }

    pub(super) fn simplify_noncomm_bin<'a>(
        &self,
        op: &str,
        lhs: SExpr<'a>,
        rhs: SExpr<'a>,
        expected_bits: Option<u16>,
    ) -> SExpr<'a> {
        let la = parse_sexpr_bv_lit(&lhs);
        let lb = parse_sexpr_bv_lit(&rhs);
        let w = expected_bits
            .or_else(|| self.infer_width(&lhs))
            .or_else(|| self.infer_width(&rhs));
        match op {
            "bvsub" => {
                if matches!(lb, Some((0, _))) {
                    return lhs;
                }
                if lhs == rhs
                    && let Some(bw) = w
                {
                    return SExpr::owned(bv_u128(0, bw));
                }
                if let (Some((va, wa)), Some((vb, wb))) = (la, lb)
                    && wa == wb
                    && wa <= 128
                {
                    return SExpr::owned(bv_u128(va.wrapping_sub(vb) & bv_mask(wa), wa));
                }
            }
            "bvudiv" | "bvsdiv" => {
                if matches!(lb, Some((1, _))) {
                    return lhs;
                }
            }
            _ => {}
        }
        SExpr::List(vec![SExpr::owned(op.to_owned()), lhs, rhs])
    }

    pub(super) fn simplify_unary_bv<'a>(&self, op: &str, arg: SExpr<'a>) -> SExpr<'a> {
        if let Some((v, w)) = parse_sexpr_bv_lit(&arg)
            && w <= 128
        {
            let m = bv_mask(w);
            return match op {
                "bvneg" => SExpr::owned(bv_u128((!v).wrapping_add(1) & m, w)),
                "bvnot" => SExpr::owned(bv_u128((!v) & m, w)),
                _ => SExpr::List(vec![SExpr::owned(op.to_owned()), arg]),
            };
        }
        if let SExpr::List(ref inner) = arg
            && inner.len() == 2
            && inner[0].is_atom(op)
        {
            return inner[1].clone();
        }
        SExpr::List(vec![SExpr::owned(op.to_owned()), arg])
    }
}
