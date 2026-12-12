//! Per-`SmtBuilder` IEEE-754 FP CSE, canonical `BitVec 32` low-lane tracking,
//! and boolean condition unwrapping (`vucomiss`/`Setcc`/`TestRmReg`/`path_cond`).

use std::collections::HashMap;

use crate::tv::sexpr::{
    SExpr, bv_mask, format_sexpr, parse_bv_atom_lit, parse_sexpr_bv_lit, parse_single_sexpr,
};
use crate::tv::smt2::{SmtBuilder, extract, smt_ite};
use crate::tv::smt2_fp::FP32_SORT;
use crate::tv::smt2_tactics::{parse_extend_parts, parse_extract_parts};

/// Per-`SmtBuilder` FP CSE and canonical 32-bit low-lane tracker.
#[derive(Clone, Debug, Default)]
pub(crate) struct FpCseState {
    widths: HashMap<String, u16>,
    lo32: HashMap<String, String>,
    pub(crate) fp_cse: HashMap<String, String>,
    bv1_cond: HashMap<String, String>,
    lo8_bv1: HashMap<String, String>,
    bool_canon: HashMap<String, String>,
    pub(crate) ucomiss_flags: HashMap<String, (String, String, bool)>,
}

impl FpCseState {
    pub(crate) fn on_declare(&mut self, bits: u16, name: &str) {
        self.widths.insert(name.to_owned(), bits);
        if bits == 32 {
            self.lo32.insert(name.to_owned(), name.to_owned());
        }
    }

    pub(crate) fn on_bool(&mut self, name: &str, canonical: &str) {
        if let Some(c) = self.canon_bool_str(canonical)
            && c.len() <= 512
        {
            self.bool_canon.insert(name.to_owned(), c);
        }
    }

    pub(crate) fn on_define(&mut self, bits: u16, name: &str, canonical: &str) {
        self.widths.insert(name.to_owned(), bits);
        let ast = parse_single_sexpr(canonical);
        if let Some(ref node) = ast {
            if let Some(c) = self.canon_bv1_for_width(node, bits)
                && c.len() <= 512
            {
                self.bv1_cond.insert(name.to_owned(), c.clone());
                if bits >= 8 {
                    self.lo8_bv1.insert(name.to_owned(), c);
                }
            } else if bits > 8
                && let Some(c) = self.extract_lo8_concat_bv1(node)
                && c.len() <= 512
            {
                self.lo8_bv1.insert(name.to_owned(), c);
            }
        }
        if bits == 32 {
            self.lo32.insert(name.to_owned(), name.to_owned());
        } else if bits > 32
            && let Some(lo) = self
                .lo32
                .get(canonical)
                .cloned()
                .or_else(|| bv_lit_lo32(canonical))
                .or_else(|| ast.as_ref().and_then(|n| self.extract_lo32_sexpr(n)))
            && lo.len() <= 2_048
        {
            self.lo32.insert(name.to_owned(), lo);
        }
    }

    pub(crate) fn canon_bool_str(&self, expr: &str) -> Option<String> {
        lookup_or_parse(&self.bool_canon, expr, |ast| self.canon_bool_sexpr(ast))
    }

    fn canon_or_format_bool(&self, node: &SExpr<'_>) -> String {
        self.canon_bool_sexpr(node)
            .unwrap_or_else(|| format_sexpr(node))
    }

    fn extract_lo8_concat_bv1(&self, node: &SExpr<'_>) -> Option<String> {
        let SExpr::List(items) = node else {
            return None;
        };
        if items.len() == 3
            && items[0].is_atom("concat")
            && self.infer_bv_width(&items[2]) == Some(8)
        {
            return self.canon_bv1_for_width(&items[2], 8);
        }
        None
    }

    fn canon_bv1_for_width(&self, node: &SExpr<'_>, width: u16) -> Option<String> {
        match node {
            SExpr::Atom(s) => (self.widths.get(s.as_ref()) == Some(&width))
                .then(|| self.bv1_cond.get(s.as_ref()).cloned())
                .flatten(),
            SExpr::List(items) => {
                if let Some(SExpr::List(op_parts)) = items.first()
                    && items.len() == 2
                    && op_parts.len() >= 3
                    && op_parts[0].is_atom("_")
                {
                    let op = op_parts[1].as_atom()?;
                    if op_parts.len() == 4
                        && let Some((hi, lo)) =
                            parse_extract_parts(op, op_parts[2].as_atom()?, op_parts[3].as_atom()?)
                        && lo == 0
                        && hi + 1 == width
                    {
                        if hi == 7 {
                            if let Some(s) = items[1].as_atom()
                                && let Some(c) = self.lo8_bv1.get(s)
                            {
                                return Some(c.clone());
                            }
                            if let Some(c) = self.extract_lo8_concat_bv1(&items[1]) {
                                return Some(c);
                            }
                        }
                        if hi >= 7
                            && let Some(iw) = self.infer_bv_width(&items[1])
                            && iw >= width
                        {
                            return self.canon_bv1_for_width(&items[1], iw);
                        }
                    }
                    if op_parts.len() == 3
                        && let Some((false, extra)) = parse_extend_parts(op, op_parts[2].as_atom()?)
                        && let Some(iw) = self.infer_bv_width(&items[1])
                        && iw + extra == width
                        && iw >= 1
                    {
                        return self.canon_bv1_for_width(&items[1], iw);
                    }
                    return None;
                }
                let head = items.first()?.as_atom()?;
                match head {
                    "ite" if items.len() == 4 => {
                        let t1 = parse_sexpr_bv_lit(&items[2]);
                        let f1 = parse_sexpr_bv_lit(&items[3]);
                        if t1 == Some((1, width)) && f1 == Some((0, width)) {
                            Some(self.canon_or_format_bool(&items[1]))
                        } else if t1 == Some((0, width)) && f1 == Some((1, width)) {
                            Some(negate_bool(&self.canon_or_format_bool(&items[1])))
                        } else {
                            None
                        }
                    }
                    "bvand" if items.len() == 3 => {
                        let ca = self.canon_bv1_for_width(&items[1], width);
                        let cb = self.canon_bv1_for_width(&items[2], width);
                        if let (Some(a), Some(b)) = (&ca, &cb)
                            && a == b
                        {
                            return ca;
                        }
                        if ca.is_some() && is_bv1_keep_mask(&items[2], width) {
                            return ca;
                        }
                        if cb.is_some() && is_bv1_keep_mask(&items[1], width) {
                            return cb;
                        }
                        None
                    }
                    _ => None,
                }
            }
        }
    }

    fn canon_zero_cmp_bv1(&self, lhs: &SExpr<'_>, rhs: &SExpr<'_>) -> Option<String> {
        if let Some((0, w)) = parse_sexpr_bv_lit(lhs) {
            return self.canon_bv1_for_width(rhs, w);
        }
        if let Some((0, w)) = parse_sexpr_bv_lit(rhs) {
            return self.canon_bv1_for_width(lhs, w);
        }
        None
    }

    fn canon_bool_sexpr(&self, node: &SExpr<'_>) -> Option<String> {
        match node {
            SExpr::Atom(s) => {
                if let Some(c) = self.bool_canon.get(s.as_ref()) {
                    return Some(c.clone());
                }
                if let Some((fa, fb, is_zf)) = self.ucomiss_flags.get(s.as_ref())
                    && !is_zf
                {
                    return Some(format!("(not (fp.geq {fa} {fb}))"));
                }
                None
            }
            SExpr::List(items) => {
                let head = items.first()?.as_atom()?;
                match head {
                    "not" if items.len() == 2 => {
                        Some(negate_bool(&self.canon_or_format_bool(&items[1])))
                    }
                    "or" if items.len() >= 2 => {
                        if items.len() == 3
                            && let (Some(a), Some(b)) = (items[1].as_atom(), items[2].as_atom())
                            && let (Some((fa, fb, az)), Some((fa2, fb2, bz))) =
                                (self.ucomiss_flags.get(a), self.ucomiss_flags.get(b))
                            && fa == fa2
                            && fb == fb2
                            && az != bz
                        {
                            return Some(format!("(not (fp.lt {fb} {fa}))"));
                        }
                        self.canon_nary_bool(false, &items[1..])
                    }
                    "and" if items.len() >= 2 => self.canon_nary_bool(true, &items[1..]),
                    "bvsle" if items.len() == 3 => {
                        if parse_sexpr_bv_lit(&items[2]) == Some((0, 64))
                            && let Some(c) = self.canon_bv1_for_width(&items[1], 64)
                        {
                            return Some(negate_bool(&c));
                        }
                        None
                    }
                    "=" if items.len() == 3 => self
                        .canon_zero_cmp_bv1(&items[1], &items[2])
                        .map(|c| negate_bool(&c)),
                    "distinct" if items.len() == 3 => self.canon_zero_cmp_bv1(&items[1], &items[2]),
                    "fp.gt" if items.len() == 3 => Some(format!(
                        "(fp.lt {} {})",
                        format_sexpr(&items[2]),
                        format_sexpr(&items[1])
                    )),
                    "fp.geq" if items.len() == 3 => Some(format!(
                        "(fp.leq {} {})",
                        format_sexpr(&items[2]),
                        format_sexpr(&items[1])
                    )),
                    "fp.lt" | "fp.leq" | "fp.eq" if items.len() == 3 => Some(format_sexpr(node)),
                    _ => None,
                }
            }
        }
    }

    fn canon_nary_bool(&self, is_and: bool, args: &[SExpr<'_>]) -> Option<String> {
        let (absorb, identity, op) = if is_and {
            ("false", "true", "and")
        } else {
            ("true", "false", "or")
        };
        let mut kept: Vec<String> = Vec::with_capacity(args.len());
        for arg in args {
            let c = self.canon_or_format_bool(arg);
            if c == absorb {
                return Some(absorb.to_owned());
            }
            if c != identity && !kept.contains(&c) {
                kept.push(c);
            }
        }
        if kept.is_empty() {
            return Some(identity.to_owned());
        }
        for i in 0..kept.len() {
            for j in (i + 1)..kept.len() {
                if are_complementary(&kept[i], &kept[j]) {
                    return Some(absorb.to_owned());
                }
            }
        }
        if kept.len() == 1 {
            return Some(kept.pop().unwrap_or_default());
        }
        let joined = format!("({op} {})", kept.join(" "));
        (joined.len() <= 512).then_some(joined)
    }

    fn infer_bv_width(&self, node: &SExpr<'_>) -> Option<u16> {
        match node {
            SExpr::Atom(s) => {
                bv_lit_width(s.as_ref()).or_else(|| self.widths.get(s.as_ref()).copied())
            }
            SExpr::List(items) => {
                if let Some(SExpr::List(op_parts)) = items.first()
                    && items.len() == 2
                    && op_parts.len() >= 3
                    && op_parts[0].is_atom("_")
                {
                    let op = op_parts[1].as_atom()?;
                    if op_parts.len() == 4
                        && let Some((hi, lo)) =
                            parse_extract_parts(op, op_parts[2].as_atom()?, op_parts[3].as_atom()?)
                    {
                        return hi.checked_sub(lo).map(|d| d + 1);
                    }
                    if op_parts.len() == 3
                        && let Some((_, extra)) = parse_extend_parts(op, op_parts[2].as_atom()?)
                    {
                        return self.infer_bv_width(&items[1]).map(|w| w + extra);
                    }
                }
                let head = items.first()?.as_atom()?;
                match head {
                    "concat" if items.len() == 3 => {
                        Some(self.infer_bv_width(&items[1])? + self.infer_bv_width(&items[2])?)
                    }
                    "fp.to_ieee_bv" if items.len() == 2 => Some(32),
                    "ite" if items.len() == 4 => self
                        .infer_bv_width(&items[2])
                        .or_else(|| self.infer_bv_width(&items[3])),
                    _ => None,
                }
            }
        }
    }

    fn extract_ite_branch_lo32(&self, node: &SExpr<'_>) -> Option<String> {
        self.extract_lo32_sexpr(node).or_else(|| {
            let s = node.as_atom()?;
            self.widths
                .get(s)
                .copied()
                .filter(|&w| w > 32)
                .map(|_| extract(31, 0, s))
        })
    }

    fn extract_lo32_sexpr(&self, node: &SExpr<'_>) -> Option<String> {
        match node {
            SExpr::Atom(s) => {
                if let Some(lo) = self.lo32.get(s.as_ref()) {
                    return Some(lo.clone());
                }
                bv_lit_lo32(s.as_ref())
            }
            SExpr::List(items) => {
                if let Some(SExpr::List(op_parts)) = items.first()
                    && items.len() == 2
                    && op_parts.len() >= 3
                    && op_parts[0].is_atom("_")
                {
                    let op = op_parts[1].as_atom()?;
                    if op_parts.len() == 4
                        && let Some((hi, lo)) =
                            parse_extract_parts(op, op_parts[2].as_atom()?, op_parts[3].as_atom()?)
                        && lo == 0
                        && hi >= 31
                    {
                        return self
                            .extract_lo32_sexpr(&items[1])
                            .or_else(|| (hi == 31).then(|| format_sexpr(node)));
                    }
                    if op_parts.len() == 3
                        && parse_extend_parts(op, op_parts[2].as_atom()?).is_some()
                        && self.infer_bv_width(&items[1]).is_some_and(|w| w >= 32)
                    {
                        return self.extract_lo32_sexpr(&items[1]);
                    }
                }
                let head = items.first()?.as_atom()?;
                match head {
                    "concat" if items.len() == 3 => self
                        .infer_bv_width(&items[2])
                        .is_some_and(|w| w >= 32)
                        .then(|| self.extract_lo32_sexpr(&items[2]))
                        .flatten(),
                    "fp.to_ieee_bv" if items.len() == 2 => Some(format_sexpr(node)),
                    "ite" if items.len() == 4 => {
                        let lt = self.extract_ite_branch_lo32(&items[2])?;
                        let lf = self.extract_ite_branch_lo32(&items[3])?;
                        if lt == lf {
                            return Some(lt);
                        }
                        let c_str = self.canon_or_format_bool(&items[1]);
                        if c_str == "true" {
                            return Some(lt);
                        }
                        if c_str == "false" {
                            return Some(lf);
                        }
                        if let Some(inner) = strip_not(&c_str) {
                            return Some(smt_ite(&inner, &lf, &lt));
                        }
                        Some(smt_ite(&c_str, &lt, &lf))
                    }
                    _ => None,
                }
            }
        }
    }

    pub(crate) fn resolve_expr_lo32(&self, expr: &str) -> Option<String> {
        if let Some(lit) = bv_lit_lo32(expr) {
            return Some(lit);
        }
        lookup_or_parse(&self.lo32, expr, |ast| self.extract_lo32_sexpr(ast))
    }
}

fn lookup_or_parse(
    map: &HashMap<String, String>,
    expr: &str,
    on_ast: impl FnOnce(&SExpr<'_>) -> Option<String>,
) -> Option<String> {
    if let Some(cached) = map.get(expr) {
        return Some(cached.clone());
    }
    on_ast(&parse_single_sexpr(expr)?)
}

fn strip_not(expr: &str) -> Option<String> {
    match parse_single_sexpr(expr)? {
        SExpr::List(sub) if sub.len() == 2 && sub[0].is_atom("not") => Some(format_sexpr(&sub[1])),
        _ => None,
    }
}

fn negate_bool(expr: &str) -> String {
    match expr {
        "true" => "false".to_owned(),
        "false" => "true".to_owned(),
        _ => strip_not(expr).unwrap_or_else(|| format!("(not {expr})")),
    }
}

fn are_complementary(a: &str, b: &str) -> bool {
    matches!((a, b), ("true", "false") | ("false", "true"))
        || strip_not(a).as_deref() == Some(b)
        || strip_not(b).as_deref() == Some(a)
}

fn is_bv1_keep_mask(node: &SExpr<'_>, width: u16) -> bool {
    parse_sexpr_bv_lit(node)
        .is_some_and(|(v, w)| w == width && (v == 1 || (w <= 128 && v == bv_mask(w))))
}

fn bv_prefixed_digits(s: &str) -> Option<(bool, &str)> {
    if let Some(h) = s.strip_prefix("#x")
        && !h.is_empty()
        && h.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Some((true, h));
    }
    s.strip_prefix("#b")
        .filter(|b| !b.is_empty() && b.bytes().all(|c| c == b'0' || c == b'1'))
        .map(|b| (false, b))
}

fn bv_lit_width(s: &str) -> Option<u16> {
    if let Some((_, w)) = parse_bv_atom_lit(s) {
        return Some(w);
    }
    let (is_hex, digits) = bv_prefixed_digits(s)?;
    let bits = if is_hex {
        digits.len().checked_mul(4)?
    } else {
        digits.len()
    };
    u16::try_from(bits).ok()
}

fn bv_lit_lo32(s: &str) -> Option<String> {
    if let Some((val, w)) = parse_bv_atom_lit(s) {
        return (w >= 32).then(|| format!("#x{:08x}", (val & 0xffff_ffff) as u32));
    }
    let (is_hex, digits) = bv_prefixed_digits(s)?;
    if is_hex && digits.len() >= 8 {
        return Some(format!(
            "#x{}",
            &digits[digits.len() - 8..].to_ascii_lowercase()
        ));
    }
    if !is_hex && digits.len() >= 32 {
        let lo = u32::from_str_radix(&digits[digits.len() - 32..], 2).ok()?;
        return Some(format!("#x{lo:08x}"));
    }
    None
}

/// Resolves the canonical `(_ BitVec 32)` low-lane expression for `expr`,
/// unwrapping `zero_extend`/`concat` aliases tracked by `builder`.
#[must_use]
pub(crate) fn resolve_lo32(builder: &SmtBuilder, expr: &str) -> String {
    builder
        .fp
        .resolve_expr_lo32(expr)
        .unwrap_or_else(|| builder.normalize_term(&extract(31, 0, expr), Some(32)))
}

/// Defines a named `(_ FloatingPoint 8 24)` SSA binding in `builder` with exact CSE.
pub fn define_fp32(builder: &mut SmtBuilder, prefix: &str, expr: &str) -> String {
    builder.mark_uses_fp();
    let canonical = builder.normalize_term(expr, None);
    if let Some(existing) = builder.fp.fp_cse.get(&canonical) {
        return existing.clone();
    }
    let sym = builder.emit_binding(prefix, FP32_SORT, &canonical);
    builder.record_fp_sub(&sym, &canonical);
    builder.fp.fp_cse.insert(canonical, sym.clone());
    sym
}
