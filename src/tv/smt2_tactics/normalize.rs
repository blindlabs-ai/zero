//! Alias resolution, hash-consing plans, and the top-level `simplify` dispatch
//! for `SmtNormalizer`, plus shared S-expression construction helpers.

use std::collections::HashMap;

use super::{DefinePlan, SmtNormalizer};
use crate::tv::sexpr::{
    SExpr, bv_mask, format_sexpr, parse_bv_lit, parse_indexed_bv_lit, parse_sexpr_bv_lit,
    parse_single_sexpr,
};
use crate::tv::smt2::bv_u128;
use crate::tv::smt2_bv_norm::{is_to_fp_bv_op, simplify_store_cse};

impl SmtNormalizer {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn mark_uses_fp(&mut self) {
        self.uses_fp = true;
    }

    pub(crate) fn mark_simd_bv_tactic(&mut self) {
        self.simd_bv_tactic = true;
        self.lanes.mark_simd_bv_tactic();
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

    pub(super) fn prepare_cse<'a>(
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
        if let Some(SExpr::List(items)) = parse_single_sexpr(&canonical) {
            if items.len() == 4 && items[0].is_atom("store") {
                let base = format_sexpr(&items[1]);
                let idx = format_sexpr(&items[2]);
                let val = format_sexpr(&items[3]);
                self.arr_stores.insert(name.clone(), (base, idx, val));
            } else if items.len() == 2
                && let SExpr::List(as_items) = &items[0]
                && as_items.len() == 3
                && as_items[0].is_atom("as")
                && as_items[1].is_atom("const")
            {
                self.arr_consts
                    .insert(name.clone(), format_sexpr(&items[1]));
            }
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
        if let Some(ast) = parse_single_sexpr(&norm) {
            self.record_unsigned_bound_fact(&ast);
        }
        Some(norm)
    }

    fn match_add_const_atom<'a>(&'a self, node: &'a SExpr<'a>) -> Option<(&'a str, u128, u16)> {
        if let Some(sym) = node.as_atom()
            && parse_bv_lit(sym).is_none()
            && let Some((base, s, w)) = self.lanes.lookup_add_const(sym)
        {
            return Some((base, s, w));
        }
        let SExpr::List(items) = node else {
            return None;
        };
        if items.len() != 3 || !items[0].is_atom("bvadd") {
            return None;
        }
        for (lit_slot, other_slot) in [(1usize, 2usize), (2, 1)] {
            if let Some((s, w)) = parse_sexpr_bv_lit(&items[lit_slot])
                && let Some(base) = items[other_slot].as_atom()
                && parse_bv_lit(base).is_none()
            {
                return Some((base, s, w));
            }
        }
        None
    }

    fn record_unsigned_bound_fact(&mut self, ast: &SExpr<'_>) {
        let SExpr::List(items) = ast else {
            return;
        };
        if items.is_empty() {
            return;
        }
        if items[0].is_atom("and") {
            for arg in &items[1..] {
                self.record_unsigned_bound_fact(arg);
            }
            return;
        }
        if items.len() != 3 {
            return;
        }
        if items[0].is_atom("bvult") {
            if let Some(base) = items[1].as_atom()
                && parse_bv_lit(base).is_none()
                && let Some((rhs_base, s, w)) = self.match_add_const_atom(&items[2])
                && rhs_base == base
                && s > 0
                && (1..=128).contains(&w)
                && self.widths.get(base).is_none_or(|&bw| bw == w)
            {
                let base_owned = base.to_owned();
                self.nowrap_strides
                    .entry((base_owned, w))
                    .and_modify(|cur| *cur = (*cur).max(s))
                    .or_insert(s);
            }
        } else if items[0].is_atom("bvule")
            && let Some((base, s, w)) = self.match_add_const_atom(&items[1])
            && s > 0
            && (1..=128).contains(&w)
            && self.widths.get(base).is_none_or(|&bw| bw == w)
        {
            let base_owned = base.to_owned();
            let mut leaves = Vec::new();
            collect_unsigned_min_leaves(&items[2], &mut leaves);
            let entries: Vec<(String, u16, u128, String)> = leaves
                .into_iter()
                .filter(|lim| {
                    if let Some((_, lw)) = parse_bv_lit(lim) {
                        lw == w
                    } else {
                        self.widths.get(*lim).is_none_or(|&lw| lw == w)
                    }
                })
                .map(|lim| (base_owned.clone(), w, s, lim.to_owned()))
                .collect();
            for entry in entries {
                if !self.unsigned_upper_bounds.contains(&entry) {
                    self.unsigned_upper_bounds.push(entry);
                }
            }
        }
    }

    fn resolve_bv_add_const<'a>(&'a self, node: &'a SExpr<'a>) -> Option<(&'a str, u128, u16)> {
        if let Some(sym) = node.as_atom() {
            if parse_bv_lit(sym).is_some() {
                return None;
            }
            if let Some((base, k, w)) = self.lanes.lookup_add_const(sym) {
                return Some((base, k, w));
            }
            if let Some(&w) = self.widths.get(sym) {
                return Some((sym, 0, w));
            }
            return None;
        }
        let SExpr::List(items) = node else {
            return None;
        };
        if items.len() != 3 || !items[0].is_atom("bvadd") {
            return None;
        }
        for (lit_slot, other_slot) in [(1usize, 2usize), (2, 1)] {
            if let Some((k, w)) = parse_sexpr_bv_lit(&items[lit_slot])
                && let Some(sym) = items[other_slot].as_atom()
                && parse_bv_lit(sym).is_none()
            {
                if let Some((base, prev_k, prev_w)) = self.lanes.lookup_add_const(sym)
                    && prev_w == w
                {
                    return Some((base, k.wrapping_add(prev_k) & bv_mask(w), w));
                }
                if self.widths.get(sym).is_none_or(|&bw| bw == w) {
                    return Some((sym, k, w));
                }
            }
        }
        None
    }

    fn simplify_bvult<'a>(&'a self, lhs: SExpr<'a>, rhs: SExpr<'a>) -> SExpr<'a> {
        if let (Some((va, wa)), Some((vb, wb))) =
            (parse_sexpr_bv_lit(&lhs), parse_sexpr_bv_lit(&rhs))
            && wa == wb
            && (1..=128).contains(&wa)
        {
            let m = bv_mask(wa);
            return SExpr::lit(if (va & m) < (vb & m) { "true" } else { "false" });
        }
        if let Some(lim) = rhs.as_atom()
            && !self.unsigned_upper_bounds.is_empty()
            && let Some((base, k, w)) = self.resolve_bv_add_const(&lhs)
            && (1..=128).contains(&w)
            && let Some(&nw_s) = self.nowrap_strides.get(&(base.to_owned(), w))
            && nw_s > 0
            && self.unsigned_upper_bounds.iter().any(|(b, bw, s, l)| {
                b == base && *bw == w && *s > 0 && *s <= nw_s && k < *s && l == lim
            })
        {
            return SExpr::lit("true");
        }
        SExpr::List(vec![SExpr::lit("bvult"), lhs, rhs])
    }

    fn simplify_bvsle<'a>(&self, lhs: SExpr<'a>, rhs: SExpr<'a>) -> SExpr<'a> {
        if let (Some((va, wa)), Some((vb, wb))) =
            (parse_sexpr_bv_lit(&lhs), parse_sexpr_bv_lit(&rhs))
            && wa == wb
            && (1..=128).contains(&wa)
        {
            let m = bv_mask(wa);
            let sign = 1u128 << u32::from(wa - 1);
            let sa = (va & m) ^ sign;
            let sb = (vb & m) ^ sign;
            return SExpr::lit(if sa <= sb { "true" } else { "false" });
        }
        SExpr::List(vec![SExpr::lit("bvsle"), lhs, rhs])
    }

    pub(super) fn resolve_aliases<'a>(&'a self, node: SExpr<'a>) -> SExpr<'a> {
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

    pub(super) fn infer_width(&self, node: &SExpr<'_>) -> Option<u16> {
        infer_expr_width(node, &self.widths)
    }

    pub(super) fn simplify<'a>(&'a self, node: SExpr<'a>, expected_bits: Option<u16>) -> SExpr<'a> {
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
            "bvult" if children.len() == 3 => {
                let rhs = children.pop().unwrap();
                let lhs = children.pop().unwrap();
                self.simplify_bvult(lhs, rhs)
            }
            "bvsle" if children.len() == 3 => {
                let rhs = children.pop().unwrap();
                let lhs = children.pop().unwrap();
                self.simplify_bvsle(lhs, rhs)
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
}

pub(super) fn unwrap_double_ext<'a>(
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

pub(super) fn match_sign_mask(
    canonical: &str,
    widths: &HashMap<String, u16>,
) -> Option<(String, u16)> {
    let ast = parse_single_sexpr(canonical)?;
    match_sign_mask_sexpr(&ast, widths)
}

pub(super) fn match_sign_mask_sexpr(
    ast: &SExpr<'_>,
    widths: &HashMap<String, u16>,
) -> Option<(String, u16)> {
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

fn collect_unsigned_min_leaves<'a>(node: &'a SExpr<'a>, out: &mut Vec<&'a str>) {
    match node {
        SExpr::Atom(s) => out.push(s.as_ref()),
        SExpr::List(items) if items.len() == 4 && items[0].is_atom("ite") => {
            if let SExpr::List(ref cond) = items[1]
                && cond.len() == 3
                && (cond[0].is_atom("bvule") || cond[0].is_atom("bvult"))
                && cond[1] == items[2]
                && cond[2] == items[3]
            {
                collect_unsigned_min_leaves(&items[2], out);
                collect_unsigned_min_leaves(&items[3], out);
            }
        }
        _ => {}
    }
}

pub(super) fn simplify_ite<'a>(c: SExpr<'a>, t_e: SExpr<'a>, f_e: SExpr<'a>) -> SExpr<'a> {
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

pub(super) fn make_indexed_app<'a>(
    op: &'a str,
    indices: impl IntoIterator<Item = String>,
    arg: SExpr<'a>,
) -> SExpr<'a> {
    let mut head = vec![SExpr::lit("_"), SExpr::lit(op)];
    head.extend(indices.into_iter().map(SExpr::owned));
    SExpr::List(vec![SExpr::List(head), arg])
}

pub(super) fn make_extract(hi: u16, lo: u16, arg: SExpr<'_>) -> SExpr<'_> {
    make_indexed_app("extract", [hi.to_string(), lo.to_string()], arg)
}

pub(super) fn make_extend(is_sign: bool, extra: u16, arg: SExpr<'_>) -> SExpr<'_> {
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

pub(crate) fn parse_extract_op(parts: &[SExpr<'_>]) -> Option<(u16, u16)> {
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

pub(super) fn infer_expr_width(node: &SExpr<'_>, widths: &HashMap<String, u16>) -> Option<u16> {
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
                    "bvadd" | "bvmul" | "bvand" | "bvor" | "bvxor" if items.len() >= 3 => items
                        [1..]
                        .iter()
                        .find_map(|arg| infer_expr_width(arg, widths)),
                    "bvsub" | "bvudiv" | "bvsdiv" | "bvurem" | "bvsrem" | "bvshl" | "bvlshr"
                    | "bvashr"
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
