//! Sound SMT-LIB2 bitvector DAG CSE, algebraic/array normalization, and
//! Z3 4.15.1 tactic portfolio for `SmtBuilder`.

use std::collections::{HashMap, HashSet};

use crate::tv::sexpr::{
    SExpr, bv_mask, format_sexpr, parse_bv_lit, parse_indexed_bv_lit, parse_sexpr_bv_lit,
    parse_single_sexpr,
};
use crate::tv::smt2::bv_u128;
use crate::tv::smt2_bv_norm::{
    BvLaneNorm, bv_const_add_fold, cse_bv_atom, is_to_fp_bv_op, simplify_store_cse,
};

/// Result of preparing a bitvector or array definition for DAG hash-consing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DefinePlan {
    Reuse(String),
    Emit { canonical: String },
}

/// Per-`SmtBuilder` hash-consing, alias, width, and array-store tracker.
#[derive(Clone, Debug, Default)]
pub(crate) struct SmtNormalizer {
    aliases: HashMap<String, String>,
    widths: HashMap<String, u16>,
    bv_cse: HashMap<(u16, String), String>,
    bool_cse: HashMap<String, String>,
    arr_cse: HashMap<String, String>,
    arr_stores: HashMap<String, (String, String, String)>,
    sign_masks: HashMap<String, (String, u16)>,
    lanes: BvLaneNorm,
    seen_assertions: HashSet<String>,
    uses_fp: bool,
}

impl SmtNormalizer {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn mark_uses_fp(&mut self) {
        self.uses_fp = true;
    }

    pub(crate) fn register_bv_const(&mut self, name: &str, bits: u16) {
        self.widths.insert(name.to_owned(), bits);
    }

    pub(crate) fn normalize_term(&self, expr: &str, expected_bits: Option<u16>) -> String {
        let Some(ast) = parse_single_sexpr(expr) else {
            return expr.to_owned();
        };
        let resolved = self.resolve_aliases(ast);
        let simplified = self.simplify(resolved, expected_bits);
        format_sexpr(&simplified)
    }

    fn prepare_cse<'a>(
        &'a self,
        expr: &str,
        expected_bits: Option<u16>,
        lookup: impl FnOnce(&str) -> Option<&'a String>,
    ) -> DefinePlan {
        let canonical = self.normalize_term(expr, expected_bits);
        if !canonical.starts_with('(') {
            return DefinePlan::Reuse(canonical);
        }
        match lookup(&canonical) {
            Some(existing) => DefinePlan::Reuse(existing.clone()),
            None => DefinePlan::Emit { canonical },
        }
    }

    pub(crate) fn prepare_bv(&self, bits: u16, expr: &str) -> DefinePlan {
        self.prepare_cse(expr, Some(bits), |c| self.bv_cse.get(&(bits, c.to_owned())))
    }

    pub(crate) fn commit_bv(&mut self, name: String, bits: u16, canonical: String) {
        self.widths.insert(name.clone(), bits);
        if let Some((base_x, mask_w)) = match_sign_mask(&canonical, &self.widths)
            && mask_w == bits
        {
            self.sign_masks.insert(name.clone(), (base_x, mask_w));
        }
        let widths = &self.widths;
        self.lanes
            .record_bv_metadata(&name, bits, &canonical, &|n| infer_expr_width(n, widths));
        self.bv_cse.insert((bits, canonical), name);
    }

    pub(crate) fn prepare_array(&self, expr: &str) -> DefinePlan {
        self.prepare_cse(expr, None, |c| self.arr_cse.get(c))
    }

    pub(crate) fn commit_array(&mut self, name: String, canonical: String) {
        if let Some(SExpr::List(items)) = parse_single_sexpr(&canonical)
            && items.len() == 4
            && items[0].is_atom("store")
        {
            let base = format_sexpr(&items[1]);
            let idx = format_sexpr(&items[2]);
            let val = format_sexpr(&items[3]);
            self.arr_stores.insert(name.clone(), (base, idx, val));
        }
        self.arr_cse.insert(canonical, name);
    }

    pub(crate) fn prepare_bool(&self, expr: &str) -> DefinePlan {
        self.prepare_cse(expr, None, |c| self.bool_cse.get(c))
    }

    pub(crate) fn commit_bool(&mut self, name: String, canonical: String) {
        self.bool_cse.insert(canonical, name);
    }

    pub(crate) fn record_fp_sub(&mut self, sym: &str, canonical: &str) {
        self.lanes.record_fp_sub(sym, canonical);
    }

    pub(crate) fn normalize_assertion(&mut self, pred: &str) -> Option<String> {
        let norm = self.normalize_term(pred, None);
        if norm == "true" {
            return None;
        }
        if !self.seen_assertions.insert(norm.clone()) {
            return None;
        }
        Some(norm)
    }

    fn resolve_aliases<'a>(&'a self, node: SExpr<'a>) -> SExpr<'a> {
        match node {
            SExpr::Atom(s) => {
                if let Some(target) = self.aliases.get(s.as_ref()) {
                    parse_single_sexpr(target).unwrap_or_else(|| SExpr::lit(target.as_str()))
                } else {
                    SExpr::Atom(s)
                }
            }
            SExpr::List(items) => {
                SExpr::List(items.into_iter().map(|c| self.resolve_aliases(c)).collect())
            }
        }
    }

    fn infer_width(&self, node: &SExpr<'_>) -> Option<u16> {
        infer_expr_width(node, &self.widths)
    }

    fn simplify<'a>(&'a self, node: SExpr<'a>, expected_bits: Option<u16>) -> SExpr<'a> {
        let SExpr::List(items) = node else {
            return node;
        };
        if items.is_empty() {
            return SExpr::List(items);
        }
        if let Some((val, w)) = parse_indexed_bv_lit(&items) {
            return SExpr::owned(bv_u128(val, w));
        }

        let mut children: Vec<SExpr<'a>> = Vec::with_capacity(items.len());
        let mut iter = items.into_iter();
        let head = iter.next().unwrap_or(SExpr::List(Vec::new()));
        children.push(head);
        for arg in iter {
            children.push(self.simplify(arg, None));
        }

        if let SExpr::List(ref op_parts) = children[0] {
            if let Some((hi, lo)) = parse_extract_op(op_parts)
                && children.len() == 2
            {
                return self.simplify_extract(hi, lo, children.pop().unwrap());
            }
            if let Some((is_sign, extra)) = parse_extend_op(op_parts)
                && children.len() == 2
            {
                return self.simplify_extend(is_sign, extra, children.pop().unwrap());
            }
            if is_to_fp_bv_op(op_parts) && children.len() == 2 {
                let arg = children.pop().unwrap();
                if let SExpr::List(ref sub) = arg
                    && sub.len() == 2
                    && sub[0].is_atom("fp.to_ieee_bv")
                {
                    return sub[1].clone();
                }
                if let Some(sym) = arg.as_atom()
                    && let Some(fp_sym) = self.lanes.lookup_fp_ieee(sym)
                {
                    return SExpr::lit(fp_sym);
                }
                children.push(arg);
            }
            return SExpr::List(children);
        }

        let Some(op_str) = children[0].as_atom() else {
            return SExpr::List(children);
        };
        let op = op_str.to_owned();
        match op.as_str() {
            "select" if children.len() == 3 => {
                let idx = children.pop().unwrap();
                let arr = children.pop().unwrap();
                self.simplify_select(arr, idx)
            }
            "store" if children.len() == 4 => {
                let (v, i, a) = (
                    children.pop().unwrap(),
                    children.pop().unwrap(),
                    children.pop().unwrap(),
                );
                let iw = self.infer_width(&i);
                simplify_store_cse(&self.bv_cse, &self.arr_cse, iw, a, i, v)
            }
            "fp.to_ieee_bv" if children.len() == 2 => {
                let node = SExpr::List(children);
                self.bv_cse
                    .get(&(32, format_sexpr(&node)))
                    .map(|s| SExpr::lit(s))
                    .unwrap_or(node)
            }
            "concat" if children.len() == 3 => {
                let lo = children.pop().unwrap();
                let hi = children.pop().unwrap();
                self.simplify_concat(hi, lo)
            }
            "bvshl" | "bvlshr" | "bvashr" if children.len() == 3 => {
                let sh = children.pop().unwrap();
                let lhs = children.pop().unwrap();
                self.simplify_shift(&op, lhs, sh, expected_bits)
            }
            "bvadd" | "bvmul" | "bvand" | "bvor" | "bvxor" | "=" | "distinct"
                if children.len() == 3 =>
            {
                let rhs = children.pop().unwrap();
                let lhs = children.pop().unwrap();
                self.simplify_comm_bin(&op, lhs, rhs, expected_bits)
            }
            "bvsub" | "bvudiv" | "bvsdiv" if children.len() == 3 => {
                let rhs = children.pop().unwrap();
                let lhs = children.pop().unwrap();
                self.simplify_noncomm_bin(&op, lhs, rhs, expected_bits)
            }
            "bvneg" | "bvnot" if children.len() == 2 => {
                let arg = children.pop().unwrap();
                self.simplify_unary_bv(&op, arg)
            }
            "ite" if children.len() == 4 => {
                let f_e = children.pop().unwrap();
                let t_e = children.pop().unwrap();
                let c_e = children.pop().unwrap();
                simplify_ite(c_e, t_e, f_e)
            }
            "not" if children.len() == 2 => {
                let arg = children.pop().unwrap();
                simplify_not(arg)
            }
            "fp.lt" if children.len() == 3 => {
                let rhs = children.pop().unwrap();
                let lhs = children.pop().unwrap();
                self.lanes.rewrite_fp_lt(lhs, rhs)
            }
            "fp.gt" if children.len() == 3 => {
                let rhs = children.pop().unwrap();
                let lhs = children.pop().unwrap();
                self.lanes.rewrite_fp_lt(rhs, lhs)
            }
            "fp.geq" if children.len() == 3 => {
                let rhs = children.pop().unwrap();
                let lhs = children.pop().unwrap();
                SExpr::List(vec![SExpr::lit("fp.leq"), rhs, lhs])
            }
            _ => SExpr::List(children),
        }
    }

    /// Strictly sound concrete-index store-to-load forwarding:
    /// - Forward `(select (store m a1 v) a2)` ONLY when `a1 == a2` syntactically.
    /// - Step past a store ONLY when BOTH `a1` and `a2` are concrete constants with `a1 != a2`.
    /// - NEVER step past any symbolic or potentially aliasing store.
    fn simplify_select<'a>(&'a self, arr: SExpr<'a>, idx: SExpr<'a>) -> SExpr<'a> {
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

    fn simplify_concat<'a>(&'a self, hi: SExpr<'a>, lo: SExpr<'a>) -> SExpr<'a> {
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
        SExpr::List(vec![SExpr::lit("concat"), hi, lo])
    }

    fn simplify_extract<'a>(&'a self, hi: u16, lo: u16, arg: SExpr<'a>) -> SExpr<'a> {
        let out_w = hi - lo + 1;
        if let Some((val, w)) = parse_sexpr_bv_lit(&arg)
            && w <= 128
            && hi < w
        {
            let shifted = val >> u32::from(lo);
            return SExpr::owned(bv_u128(shifted & bv_mask(out_w), out_w));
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

    fn simplify_extend<'a>(&self, is_sign: bool, extra: u16, arg: SExpr<'a>) -> SExpr<'a> {
        if extra == 0 {
            return arg;
        }
        if !is_sign && let Some((val, w)) = parse_sexpr_bv_lit(&arg) {
            let new_w = w + extra;
            if new_w <= 128 {
                return SExpr::owned(bv_u128(val, new_w));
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
        make_extend(is_sign, extra, arg)
    }

    fn simplify_shift<'a>(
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

    fn fold_add_const<'a>(&'a self, c1: u128, w: u16, add_node: &SExpr<'a>) -> Option<SExpr<'a>> {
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

    fn distribute_mul_add<'a>(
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

    fn simplify_comm_bin<'a>(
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

    fn simplify_noncomm_bin<'a>(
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

    fn simplify_unary_bv<'a>(&self, op: &str, arg: SExpr<'a>) -> SExpr<'a> {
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

/// Returns the tuned Z3 4.15.1 `(check-sat...)` command for `body`.
pub(crate) fn check_sat_tactic_cmd(body: &str, timeout_ms: Option<u32>, simd_bv: bool) -> String {
    if (body.contains("(set-logic ALL)")
        || body.contains("(set-logic QF_BVFP)")
        || body.contains("(set-logic QF_ABVFP)"))
        && let Some(ms) = timeout_ms
        && ms >= 150
    {
        let bb_stage = "(try-for (then simplify ctx-simplify solve-eqs propagate-values elim-uncnstr ackermannize_bv fpa2bv aig bit-blast (if is-propositional sat smt)) ";
        if body.len() > 24_000 {
            let t_smt = (ms / 5).min(80).max(25);
            let t_bb = (ms / 2).min(450).max(60);
            let t_def = ms.saturating_sub(t_smt + t_bb).max(20);
            return format!(
                "(check-sat-using (or-else (try-for (then simplify ctx-simplify solve-eqs (using-params simplify :som true :flat true :bv_sort_ac true) propagate-values elim-uncnstr ackermannize_bv smt) {t_smt}) {bb_stage}{t_bb}) (try-for default {t_def})))\n"
            );
        }
        let t_bb = (ms / 2).min(450).max(80);
        let t_def = ms.saturating_sub(t_bb).max(20);
        return format!(
            "(check-sat-using (or-else {bb_stage}{t_bb}) (try-for default {t_def})))\n"
        );
    }
    if body.contains("(set-logic QF_FP)")
        || body.contains("(set-logic QF_BVFP)")
        || body.contains("(_ FloatingPoint")
    {
        return "(check-sat)\n".to_owned();
    }
    if body.contains("(set-logic QF_ABV)")
        && let Some(ms) = timeout_ms
        && ms >= 100
    {
        let has_arx_ops = body.contains("bvlshr")
            && body.contains("bvor")
            && body.contains("bvxor")
            && body.contains("bvadd")
            && (body.contains("bvshl") || body.contains("concat"));
        let is_arx = has_arx_ops
            && ((ms <= 450 && body.len() > 8_192) || (ms <= 1_500 && body.len() > 24_000));
        if is_arx {
            return "(check-sat-using (try-for (then simplify ctx-simplify propagate-values solve-eqs ackermannize_bv smt) 40))\n".to_owned();
        }
        if ms >= 200 {
            let t1 = (ms / 6).min(500).max(50);
            return format!(
                "(check-sat-using (or-else (try-for (then simplify ctx-simplify propagate-values solve-eqs ackermannize_bv smt) {t1}) (try-for (then simplify solve-eqs (using-params simplify :som true :flat true :bv_sort_ac true) propagate-values elim-uncnstr smt) {t1}) (try-for (then simplify solve-eqs (using-params simplify :som true :flat true :bv_sort_ac true) propagate-values elim-uncnstr ackermannize_bv aig bit-blast (if is-propositional sat smt)) {t1}) default))\n"
            );
        }
    }
    if body.contains("(set-logic QF_BV)")
        && let Some(ms) = timeout_ms
        && ms >= 200
    {
        let t1 = (ms / 5).min(600).max(200);
        let pipeline = if simd_bv {
            "(then (using-params simplify :flat false :mul2concat true) solve-eqs (using-params simplify :som true :flat true :bv_sort_ac true :mul2concat true) propagate-values elim-uncnstr aig bit-blast sat)"
        } else {
            "(then simplify solve-eqs (using-params simplify :som true :flat true :bv_sort_ac true) propagate-values elim-uncnstr aig bit-blast sat)"
        };
        return format!("(check-sat-using (or-else (try-for {pipeline} {t1}) default))\n");
    }
    "(check-sat)\n".to_owned()
}

fn unwrap_double_ext<'a>(
    node: &SExpr<'a>,
    target_w: u16,
    signed: bool,
    norm: &SmtNormalizer,
) -> Option<SExpr<'a>> {
    if let Some((val, w)) = parse_sexpr_bv_lit(node)
        && w == target_w * 2
        && target_w <= 64
    {
        if !signed && (val >> target_w) == 0 {
            return Some(SExpr::owned(bv_u128(val, target_w)));
        }
        if signed {
            let mask = bv_mask(target_w);
            let low = val & mask;
            let expected_hi = if (low >> (target_w - 1)) & 1 == 1 {
                mask
            } else {
                0
            };
            if (val >> target_w) == expected_hi {
                return Some(SExpr::owned(bv_u128(low, target_w)));
            }
        }
    }
    let SExpr::List(items) = node else {
        return None;
    };
    if items.len() == 2
        && let SExpr::List(ref op_parts) = items[0]
        && let Some((is_sign, extra)) = parse_extend_op(op_parts)
        && is_sign == signed
        && extra == target_w
        && norm.infer_width(&items[1]) == Some(target_w)
    {
        return Some(items[1].clone());
    }
    if !signed
        && items.len() == 3
        && items[0].is_atom("concat")
        && let Some((0, w_hi)) = parse_sexpr_bv_lit(&items[1])
        && w_hi == target_w
        && norm.infer_width(&items[2]) == Some(target_w)
    {
        return Some(items[2].clone());
    }
    None
}

fn match_sign_mask(canonical: &str, widths: &HashMap<String, u16>) -> Option<(String, u16)> {
    let ast = parse_single_sexpr(canonical)?;
    match_sign_mask_sexpr(&ast, widths)
}

fn match_sign_mask_sexpr(ast: &SExpr<'_>, widths: &HashMap<String, u16>) -> Option<(String, u16)> {
    let SExpr::List(items) = ast else {
        return None;
    };
    if items.len() != 4 || !items[0].is_atom("ite") {
        return None;
    }
    let SExpr::List(ref cond) = items[1] else {
        return None;
    };
    if cond.len() != 3 || !cond[0].is_atom("bvslt") {
        return None;
    }
    let x = cond[1].as_atom()?;
    let (0, w0) = parse_sexpr_bv_lit(&cond[2])? else {
        return None;
    };
    let (vt, wt) = parse_sexpr_bv_lit(&items[2])?;
    let (0, wf) = parse_sexpr_bv_lit(&items[3])? else {
        return None;
    };
    if w0 == wt && wt == wf && wt <= 128 && vt == bv_mask(wt) && widths.get(x) == Some(&wt) {
        return Some((x.to_owned(), wt));
    }
    None
}

fn simplify_ite<'a>(c: SExpr<'a>, t_e: SExpr<'a>, f_e: SExpr<'a>) -> SExpr<'a> {
    if c.is_atom("true") || t_e == f_e {
        return t_e;
    }
    if c.is_atom("false") {
        return f_e;
    }
    match c {
        SExpr::List(ref inner) if inner.len() == 2 && inner[0].is_atom("not") => {
            SExpr::List(vec![SExpr::lit("ite"), inner[1].clone(), f_e, t_e])
        }
        _ => SExpr::List(vec![SExpr::lit("ite"), c, t_e, f_e]),
    }
}

pub(crate) fn simplify_not<'a>(arg: SExpr<'a>) -> SExpr<'a> {
    if arg.is_atom("true") {
        SExpr::lit("false")
    } else if arg.is_atom("false") {
        SExpr::lit("true")
    } else if let SExpr::List(ref inner) = arg
        && inner.len() == 2
        && inner[0].is_atom("not")
    {
        inner[1].clone()
    } else {
        SExpr::List(vec![SExpr::lit("not"), arg])
    }
}

fn make_indexed_app<'a>(
    op: &'a str,
    indices: impl IntoIterator<Item = String>,
    arg: SExpr<'a>,
) -> SExpr<'a> {
    let mut head = vec![SExpr::lit("_"), SExpr::lit(op)];
    head.extend(indices.into_iter().map(SExpr::owned));
    SExpr::List(vec![SExpr::List(head), arg])
}

fn make_extract(hi: u16, lo: u16, arg: SExpr<'_>) -> SExpr<'_> {
    make_indexed_app("extract", [hi.to_string(), lo.to_string()], arg)
}

fn make_extend(is_sign: bool, extra: u16, arg: SExpr<'_>) -> SExpr<'_> {
    let op = if is_sign {
        "sign_extend"
    } else {
        "zero_extend"
    };
    make_indexed_app(op, [extra.to_string()], arg)
}

pub(crate) fn parse_extract_parts(op: &str, hi_s: &str, lo_s: &str) -> Option<(u16, u16)> {
    if op != "extract" {
        return None;
    }
    let hi = hi_s.parse::<u16>().ok()?;
    let lo = lo_s.parse::<u16>().ok()?;
    (hi >= lo).then_some((hi, lo))
}

fn parse_extract_op(parts: &[SExpr<'_>]) -> Option<(u16, u16)> {
    match parts {
        [p0, p1, p2, p3] if p0.is_atom("_") => {
            parse_extract_parts(p1.as_atom()?, p2.as_atom()?, p3.as_atom()?)
        }
        _ => None,
    }
}

pub(crate) fn parse_extend_parts(op: &str, amt_str: &str) -> Option<(bool, u16)> {
    let amt = amt_str.parse::<u16>().ok()?;
    match op {
        "sign_extend" => Some((true, amt)),
        "zero_extend" => Some((false, amt)),
        _ => None,
    }
}

pub(crate) fn parse_extend_op(parts: &[SExpr<'_>]) -> Option<(bool, u16)> {
    if parts.len() != 3 || !parts[0].is_atom("_") {
        return None;
    }
    parse_extend_parts(parts[1].as_atom()?, parts[2].as_atom()?)
}

fn infer_expr_width(node: &SExpr<'_>, widths: &HashMap<String, u16>) -> Option<u16> {
    match node {
        SExpr::Atom(s) => parse_bv_lit(s.as_ref())
            .map(|(_, w)| w)
            .or_else(|| widths.get(s.as_ref()).copied()),
        SExpr::List(items) => {
            let first = items.first()?;
            match first {
                SExpr::Atom(op) => match op.as_ref() {
                    "concat" if items.len() == 3 => Some(
                        infer_expr_width(&items[1], widths)? + infer_expr_width(&items[2], widths)?,
                    ),
                    "bvadd" | "bvsub" | "bvmul" | "bvudiv" | "bvsdiv" | "bvurem" | "bvsrem"
                    | "bvshl" | "bvlshr" | "bvashr" | "bvand" | "bvor" | "bvxor"
                        if items.len() == 3 =>
                    {
                        infer_expr_width(&items[1], widths)
                            .or_else(|| infer_expr_width(&items[2], widths))
                    }
                    "bvneg" | "bvnot" if items.len() == 2 => infer_expr_width(&items[1], widths),
                    "ite" if items.len() == 4 => infer_expr_width(&items[2], widths)
                        .or_else(|| infer_expr_width(&items[3], widths)),
                    "select" if items.len() == 3 => Some(64),
                    "fp.to_ieee_bv" if items.len() == 2 => Some(32),
                    "_" if items.len() == 3
                        && items[1].as_atom().is_some_and(|s| s.starts_with("bv")) =>
                    {
                        items[2].as_atom()?.parse::<u16>().ok()
                    }
                    _ => None,
                },
                SExpr::List(idx_items) => {
                    if let Some((hi, lo)) = parse_extract_op(idx_items) {
                        return hi.checked_sub(lo).map(|d| d + 1);
                    }
                    if let Some((_, extra)) = parse_extend_op(idx_items)
                        && items.len() == 2
                    {
                        return infer_expr_width(&items[1], widths).map(|w| w + extra);
                    }
                    None
                }
            }
        }
    }
}
