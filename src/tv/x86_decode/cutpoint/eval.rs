//! S-expression AST, syntactic upper-bit invariants, and concrete DAG evaluator
//! used strictly as an untrusted candidate proposer for cut-point equivalence.

use std::collections::HashMap;

use crate::tv::fuzz_rvsdg::SplitMix64;
use crate::tv::sexpr::{SExpr, bv_mask, parse_all_sexprs, parse_bv_lit};
use crate::tv::smt2_prune::parse_bv_sort_bits;
use crate::tv::smt2_tactics::{parse_extend_parts, parse_extract_parts};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum Expr {
    Atom(String),
    List(Vec<Expr>),
}

impl Expr {
    pub(super) fn from_sexpr(s: &SExpr<'_>) -> Self {
        match s {
            SExpr::Atom(a) => Self::Atom(a.as_ref().to_owned()),
            SExpr::List(items) => Self::List(items.iter().map(Self::from_sexpr).collect()),
        }
    }

    pub(super) fn as_atom(&self) -> Option<&str> {
        match self {
            Self::Atom(s) => Some(s.as_str()),
            Self::List(_) => None,
        }
    }

    pub(super) fn is_atom(&self, expected: &str) -> bool {
        self.as_atom() == Some(expected)
    }
}

pub(super) fn parse_one_expr(text: &str) -> Option<Expr> {
    let sexprs = parse_all_sexprs(text)?;
    (sexprs.len() == 1).then(|| Expr::from_sexpr(&sexprs[0]))
}

pub(super) struct DeclInfo {
    pub name: String,
    pub sort_str: String,
    pub bv_width: Option<u16>,
    pub is_array: bool,
    pub is_bool: bool,
    pub is_fp32: bool,
    pub arr_elem_width: Option<u16>,
}

pub(super) struct DefInfo {
    pub rhs: Expr,
    pub deps: Vec<usize>,
    pub has_nontrivial_ir_op: bool,
}

pub(super) struct NonDefInfo {
    pub expr: Expr,
    pub refs: Vec<usize>,
}

pub(super) struct ScriptData {
    pub decls: Vec<DeclInfo>,
    pub decl_map: HashMap<String, usize>,
    pub defs: Vec<Option<DefInfo>>,
    pub defs_order: Vec<usize>,
    pub def_rank: Vec<usize>,
    pub non_defs: Vec<NonDefInfo>,
    pub zext_bits: Vec<u16>,
    pub sext_bits: Vec<u16>,
    pub depends_on_arr: Vec<bool>,
    pub depends_on_ir_g: Vec<bool>,
    pub uses_fp: bool,
    pub has_vec128: bool,
    pub has_sdiv_rem: bool,
}

#[derive(Clone)]
pub(super) enum EvalVal {
    Bv(u128, u16),
    BvWide([u128; 4], u16),
    Fp32(u32),
    Arr(HashMap<u128, u128>, u64, u16),
    Other,
}

fn wide_mask_top(limbs: &mut [u128; 4], w: u16) {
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

fn eval_to_limbs(v: &EvalVal) -> Option<([u128; 4], u16)> {
    match *v {
        EvalVal::Bv(x, w) if w > 0 && w <= 128 => Some(([x, 0, 0, 0], w)),
        EvalVal::BvWide(l, w) if w > 128 && w <= 512 => Some((l, w)),
        _ => None,
    }
}

fn eval_from_limbs(mut limbs: [u128; 4], w: u16) -> EvalVal {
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

fn wide_shl_or(dst: &mut [u128; 4], src: [u128; 4], shift: u16) {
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

fn wide_shr(src: [u128; 4], shift: u16) -> [u128; 4] {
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

fn parse_wide_bv_lit(e: &Expr) -> Option<([u128; 4], u16)> {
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

pub(super) fn parse_expr_bv_lit(e: &Expr) -> Option<(u128, u16)> {
    match e {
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

pub(super) fn collect_expr_refs(e: &Expr, decl_map: &HashMap<String, usize>, out: &mut Vec<usize>) {
    match e {
        Expr::Atom(s) => {
            if let Some(&idx) = decl_map.get(s.as_str()) {
                out.push(idx);
            }
        }
        Expr::List(items) => {
            for item in items {
                collect_expr_refs(item, decl_map, out);
            }
        }
    }
}

fn has_zero_bvsub(e: &Expr) -> bool {
    match e {
        Expr::Atom(_) => false,
        Expr::List(items) => {
            (items.len() == 3
                && items[0].is_atom("bvsub")
                && matches!(parse_expr_bv_lit(&items[1]), Some((0, _))))
                || items.iter().any(has_zero_bvsub)
        }
    }
}

pub(super) fn expr_has_any_op(e: &Expr, ops: &[&str]) -> bool {
    match e {
        Expr::Atom(_) => false,
        Expr::List(items) => {
            items
                .first()
                .and_then(Expr::as_atom)
                .is_some_and(|h| ops.contains(&h))
                || items.iter().any(|c| expr_has_any_op(c, ops))
        }
    }
}

fn is_bv_01_or_bool_lit(e: &Expr) -> bool {
    matches!(parse_expr_bv_lit(e), Some((0 | 1, _)))
        || e.as_atom().is_some_and(|a| a == "true" || a == "false")
}

fn unwrap_bv_ext(mut e: &Expr) -> &Expr {
    while let Expr::List(items) = e
        && items.len() == 2
        && (parse_indexed_extract(&items[0]).is_some() || parse_indexed_extend(&items[0]).is_some())
    {
        e = &items[1];
    }
    e
}

fn expr_has_compound_bv_op(e: &Expr, compound: &[bool], decl_map: &HashMap<String, usize>) -> bool {
    match e {
        Expr::Atom(s) => decl_map.get(s.as_str()).is_some_and(|&idx| compound[idx]),
        Expr::List(items) => {
            if let Some(op) = items.first().and_then(Expr::as_atom)
                && matches!(
                    op,
                    "bvadd"
                        | "bvsub"
                        | "bvmul"
                        | "bvxor"
                        | "bvor"
                        | "bvand"
                        | "bvshl"
                        | "bvlshr"
                        | "bvashr"
                        | "bvurem"
                        | "bvudiv"
                        | "bvsrem"
                        | "bvsdiv"
                        | "ite"
                )
            {
                return true;
            }
            items
                .iter()
                .any(|c| expr_has_compound_bv_op(c, compound, decl_map))
        }
    }
}

fn has_nontrivial_op(e: &Expr, exp: bool) -> bool {
    match e {
        Expr::Atom(_) => false,
        Expr::List(items) => {
            if let Some(Expr::List(head)) = items.first()
                && head.len() >= 2
                && head[0].is_atom("_")
                && head[1]
                    .as_atom()
                    .is_some_and(super::fp_cut::is_fp_nontrivial_op)
            {
                return true;
            }
            if let Some(op) = items.first().and_then(Expr::as_atom) {
                if matches!(op, "bvurem" | "bvudiv" | "bvsrem" | "bvsdiv")
                    || super::fp_cut::is_fp_nontrivial_op(op)
                {
                    return true;
                }
                if op == "bvmul"
                    && items.len() == 3
                    && !matches!(parse_expr_bv_lit(&items[1]), Some((v, _)) if v == 0 || v.is_power_of_two())
                    && !matches!(parse_expr_bv_lit(&items[2]), Some((v, _)) if v == 0 || v.is_power_of_two())
                {
                    return true;
                }
                if op == "bvsub"
                    && items.len() == 3
                    && !matches!(parse_expr_bv_lit(&items[1]), Some((0, _)))
                {
                    return true;
                }
                if exp
                    && op == "ite"
                    && items.len() == 4
                    && (super::fp_cut::expr_uses_fp(e)
                        || !(is_bv_01_or_bool_lit(&items[2]) && is_bv_01_or_bool_lit(&items[3])))
                {
                    return true;
                }
            }
            items.iter().any(|c| has_nontrivial_op(c, exp))
        }
    }
}

fn indexed_parts(head: &Expr) -> Option<&[Expr]> {
    let Expr::List(parts) = head else {
        return None;
    };
    parts
        .first()
        .is_some_and(|h| h.is_atom("_"))
        .then_some(&parts[1..])
}

fn parse_indexed_extract(head: &Expr) -> Option<(u16, u16)> {
    let [op, hi_e, lo_e] = indexed_parts(head)? else {
        return None;
    };
    parse_extract_parts(op.as_atom()?, hi_e.as_atom()?, lo_e.as_atom()?)
}

fn parse_indexed_extend(head: &Expr) -> Option<(bool, u16)> {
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
fn syntactic_zero_upper_bits(
    e: &Expr,
    zext_bits: &[u16],
    decls: &[DeclInfo],
    decl_map: &HashMap<String, usize>,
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
                && let Some(name) = items[1].as_atom()
                && let Some(&i) = decl_map.get(name)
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

fn syntactic_sext_upper_bits(
    e: &Expr,
    sext_bits: &[u16],
    decls: &[DeclInfo],
    decl_map: &HashMap<String, usize>,
    target_w: u16,
) -> u16 {
    if target_w <= 1 || target_w > 128 {
        return 0;
    }
    match e {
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

pub(super) fn parse_script_data(script_text: &str, drop_last_assert: bool) -> Option<ScriptData> {
    let cmds = parse_all_sexprs(script_text)?;
    let empty_data = ScriptData {
        decls: Vec::new(),
        decl_map: HashMap::new(),
        defs: Vec::new(),
        defs_order: Vec::new(),
        def_rank: Vec::new(),
        non_defs: Vec::new(),
        zext_bits: Vec::new(),
        sext_bits: Vec::new(),
        depends_on_arr: Vec::new(),
        depends_on_ir_g: Vec::new(),
        uses_fp: false,
        has_vec128: false,
        has_sdiv_rem: false,
    };
    let mut decls = Vec::new();
    let mut decl_map = HashMap::new();
    let mut raw_asserts = Vec::new();
    for cmd in cmds {
        let SExpr::List(items) = cmd else {
            return None;
        };
        let head = items.first()?.as_atom()?;
        match head {
            "set-logic" | "set-option" => {}
            "declare-const" if items.len() == 3 => {
                let name = items[1].as_atom()?.to_owned();
                let sort = Expr::from_sexpr(&items[2]);
                let mut sort_str = String::new();
                sort.fmt_into(&mut sort_str, &HashMap::new(), &empty_data);
                let bv_width = parse_bv_sort_bits(&items[2]);
                let is_array = sort_str.contains("Array");
                let is_bool = sort_str == "Bool";
                let is_fp32 = super::fp_cut::is_fp32_sort(&sort_str);
                let arr_elem_width = if is_array
                    && let SExpr::List(s_items) = &items[2]
                    && s_items.len() == 3
                {
                    parse_bv_sort_bits(&s_items[2])
                } else {
                    None
                };
                let idx = decls.len();
                decl_map.insert(name.clone(), idx);
                decls.push(DeclInfo {
                    name,
                    sort_str,
                    bv_width,
                    is_array,
                    is_bool,
                    is_fp32,
                    arr_elem_width,
                });
            }
            "assert" if items.len() == 2 => raw_asserts.push(Expr::from_sexpr(&items[1])),
            _ => return None,
        }
    }
    if drop_last_assert {
        raw_asserts.pop()?;
    }
    let n = decls.len();
    let mut eq_counts = vec![0usize; n];
    let mut cand_defs: Vec<Option<(Expr, Vec<usize>)>> = (0..n).map(|_| None).collect();
    let mut assert_sym: Vec<Option<usize>> = vec![None; raw_asserts.len()];
    for (a_idx, expr) in raw_asserts.iter().enumerate() {
        if let Expr::List(items) = expr
            && items.len() == 3
            && items[0].is_atom("=")
            && let Some(lhs) = items[1].as_atom()
            && let Some(&d_idx) = decl_map.get(lhs)
        {
            eq_counts[d_idx] += 1;
            let mut deps = Vec::new();
            collect_expr_refs(&items[2], &decl_map, &mut deps);
            deps.sort_unstable();
            deps.dedup();
            if !deps.contains(&d_idx) {
                cand_defs[d_idx] = Some((items[2].clone(), deps));
                assert_sym[a_idx] = Some(d_idx);
            }
        }
    }
    let mut defs: Vec<Option<DefInfo>> = (0..n).map(|_| None).collect();
    let mut defs_order = Vec::new();
    let mut non_defs = Vec::new();
    for (a_idx, expr) in raw_asserts.into_iter().enumerate() {
        if let Some(d_idx) = assert_sym[a_idx]
            && eq_counts[d_idx] == 1
            && let Some((rhs, deps)) = cand_defs[d_idx].take()
        {
            defs[d_idx] = Some(DefInfo {
                rhs,
                deps,
                has_nontrivial_ir_op: false,
            });
            defs_order.push(d_idx);
        } else {
            let mut refs = Vec::new();
            collect_expr_refs(&expr, &decl_map, &mut refs);
            refs.sort_unstable();
            refs.dedup();
            non_defs.push(NonDefInfo { expr, refs });
        }
    }
    let has_vec128 = decls.iter().any(|d| d.bv_width == Some(128));
    let mut uses_fp = decls.iter().any(|d| d.is_fp32);
    let mut has_sdiv_rem = false;
    for ex in defs
        .iter()
        .flatten()
        .map(|d| &d.rhs)
        .chain(non_defs.iter().map(|nd| &nd.expr))
    {
        uses_fp |= super::fp_cut::expr_uses_fp(ex);
        has_sdiv_rem |= expr_has_any_op(ex, &["bvsrem", "bvsdiv"]);
    }
    let exp = uses_fp || has_vec128 || has_sdiv_rem;
    for def in defs.iter_mut().flatten() {
        def.has_nontrivial_ir_op = has_nontrivial_op(&def.rhs, exp);
    }
    let mut zext_bits = vec![0u16; n];
    let mut sext_bits = vec![0u16; n];
    let mut depends_on_arr: Vec<bool> = decls.iter().map(|d| d.is_array).collect();
    let mut depends_on_ir_g: Vec<bool> = decls.iter().map(|d| d.name.starts_with("ir_g")).collect();
    let mut zero_sub_mask = vec![false; n];
    let mut compound_bv = vec![false; n];
    let mut state_or_store_deps = Vec::new();
    let mut crc_round_hits = 0usize;
    for &d_idx in &defs_order {
        if let Some(def) = &defs[d_idx] {
            if let Some(w) = decls[d_idx].bv_width {
                zext_bits[d_idx] =
                    syntactic_zero_upper_bits(&def.rhs, &zext_bits, &decls, &decl_map, w);
                sext_bits[d_idx] =
                    syntactic_sext_upper_bits(&def.rhs, &sext_bits, &decls, &decl_map, w);
            }
            if exp {
                let mut is_bvadd_join = false;
                if !def.has_nontrivial_ir_op
                    && decls[d_idx].name.starts_with("ir_")
                    && let Expr::List(add_items) = unwrap_bv_ext(&def.rhs)
                    && add_items.len() == 3
                    && add_items[0].is_atom("bvadd")
                    && expr_has_compound_bv_op(&add_items[1], &compound_bv, &decl_map)
                    && expr_has_compound_bv_op(&add_items[2], &compound_bv, &decl_map)
                {
                    state_or_store_deps.push(d_idx);
                    is_bvadd_join = true;
                }
                if !def.has_nontrivial_ir_op && !is_bvadd_join {
                    compound_bv[d_idx] = expr_has_compound_bv_op(&def.rhs, &compound_bv, &decl_map);
                }
                if !def.has_nontrivial_ir_op
                    && decls[d_idx].name.starts_with("ir_g")
                    && let Expr::List(items) = &def.rhs
                    && items.first().is_some_and(|h| h.is_atom("ite"))
                    && (decls[d_idx].is_fp32
                        || decls[d_idx].bv_width == Some(128)
                        || def.deps.iter().any(|&dep| {
                            decls[dep].is_fp32
                                || decls[dep].bv_width == Some(128)
                                || defs[dep].as_ref().is_some_and(|d| d.has_nontrivial_ir_op)
                        }))
                {
                    state_or_store_deps.push(d_idx);
                }
                if decls[d_idx].name.starts_with("ir_")
                    && expr_has_any_op(&def.rhs, &["bvurem", "bvudiv", "bvsrem", "bvsdiv"])
                {
                    for &dep in &def.deps {
                        if decls[dep].name.starts_with("ir_")
                            && !decls[dep].is_array
                            && compound_bv[dep]
                        {
                            state_or_store_deps.push(dep);
                        }
                    }
                }
            }
            if def.deps.iter().any(|&dep| depends_on_arr[dep]) {
                depends_on_arr[d_idx] = true;
            }
            if def.deps.iter().any(|&dep| depends_on_ir_g[dep]) {
                depends_on_ir_g[d_idx] = true;
            }
            if has_zero_bvsub(&def.rhs) {
                zero_sub_mask[d_idx] = true;
            } else if expr_has_any_op(&def.rhs, &["bvand"])
                && def.deps.iter().any(|&dep| zero_sub_mask[dep])
            {
                zero_sub_mask[d_idx] = true;
            } else if expr_has_any_op(&def.rhs, &["bvxor"])
                && def.deps.iter().any(|&dep| zero_sub_mask[dep])
            {
                crc_round_hits += 1;
                if crc_round_hits % 8 == 4 {
                    state_or_store_deps.push(d_idx);
                }
            }
            if decls[d_idx].name.starts_with("ir_t") && decls[d_idx].name.contains("_s") {
                for &dep in &def.deps {
                    if decls[dep].name.starts_with("ir_") && !decls[dep].is_array {
                        state_or_store_deps.push(dep);
                    }
                }
            } else if let Expr::List(items) = &def.rhs
                && items.len() == 4
                && items[0].is_atom("store")
            {
                collect_expr_refs(&items[3], &decl_map, &mut state_or_store_deps);
            }
        }
    }
    for dep in state_or_store_deps {
        if decls[dep].name.starts_with("ir_")
            && !decls[dep].is_array
            && let Some(def) = &mut defs[dep]
        {
            def.has_nontrivial_ir_op = true;
        }
    }
    let mut def_rank = vec![usize::MAX; n];
    for (rank, &d_idx) in defs_order.iter().enumerate() {
        def_rank[d_idx] = rank;
    }
    Some(ScriptData {
        decls,
        decl_map,
        defs,
        defs_order,
        def_rank,
        non_defs,
        zext_bits,
        sext_bits,
        depends_on_arr,
        depends_on_ir_g,
        uses_fp,
        has_vec128,
        has_sdiv_rem,
    })
}

pub(super) fn eval_expr(e: &Expr, env: &[EvalVal], decl_map: &HashMap<String, usize>) -> EvalVal {
    if let Some((limbs, w)) = parse_wide_bv_lit(e) {
        return eval_from_limbs(limbs, w);
    }
    match e {
        Expr::Atom(s) => match s.as_str() {
            "true" => EvalVal::Bv(1, 1),
            "false" => EvalVal::Bv(0, 1),
            other => decl_map
                .get(other)
                .map_or(EvalVal::Other, |&idx| env[idx].clone()),
        },
        Expr::List(items) if !items.is_empty() => {
            if let Some((hi, lo)) = parse_indexed_extract(&items[0])
                && items.len() == 2
            {
                let v = eval_expr(&items[1], env, decl_map);
                if let Some((limbs, w)) = eval_to_limbs(&v)
                    && lo <= hi
                    && hi < w
                {
                    let nw = hi - lo + 1;
                    return eval_from_limbs(wide_shr(limbs, lo), nw);
                }
                return EvalVal::Other;
            }
            if let Some((is_sign, k)) = parse_indexed_extend(&items[0])
                && items.len() == 2
            {
                let v = eval_expr(&items[1], env, decl_map);
                if let Some((mut limbs, w)) = eval_to_limbs(&v)
                    && w + k <= 512
                {
                    if is_sign && w > 0 {
                        let sb_word = usize::from((w - 1) / 128);
                        let sb_bit = u32::from((w - 1) % 128);
                        if ((limbs[sb_word] >> sb_bit) & 1) == 1 {
                            let top_bit = u32::from(w % 128);
                            if top_bit != 0 {
                                limbs[usize::from(w / 128)] |= u128::MAX << top_bit;
                            }
                            for slot in &mut limbs[usize::from(w.div_ceil(128))..] {
                                *slot = u128::MAX;
                            }
                        }
                    }
                    return eval_from_limbs(limbs, w + k);
                }
                return EvalVal::Other;
            }
            if let Some(fp_val) = super::fp_cut::eval_fp_expr(items, env, decl_map) {
                return fp_val;
            }
            let Some(op) = items[0].as_atom() else {
                return EvalVal::Other;
            };
            match op {
                "ite" if items.len() == 4 => match eval_expr(&items[1], env, decl_map) {
                    EvalVal::Bv(c, _) => {
                        eval_expr(if c != 0 { &items[2] } else { &items[3] }, env, decl_map)
                    }
                    _ => EvalVal::Other,
                },
                "not" if items.len() == 2 => match eval_expr(&items[1], env, decl_map) {
                    EvalVal::Bv(v, _) => EvalVal::Bv(u128::from(v == 0), 1),
                    _ => EvalVal::Other,
                },
                "and" => {
                    let mut all_t = true;
                    for arg in &items[1..] {
                        match eval_expr(arg, env, decl_map) {
                            EvalVal::Bv(0, _) => return EvalVal::Bv(0, 1),
                            EvalVal::Bv(_, _) => {}
                            _ => all_t = false,
                        }
                    }
                    if all_t {
                        EvalVal::Bv(1, 1)
                    } else {
                        EvalVal::Other
                    }
                }
                "or" => {
                    let mut all_f = true;
                    for arg in &items[1..] {
                        match eval_expr(arg, env, decl_map) {
                            EvalVal::Bv(v, _) if v != 0 => return EvalVal::Bv(1, 1),
                            EvalVal::Bv(0, _) => {}
                            _ => all_f = false,
                        }
                    }
                    if all_f {
                        EvalVal::Bv(0, 1)
                    } else {
                        EvalVal::Other
                    }
                }
                "bvnot" | "bvneg" if items.len() == 2 => {
                    let v = eval_expr(&items[1], env, decl_map);
                    match v {
                        EvalVal::Bv(a, w) if w <= 128 => {
                            let res = if op == "bvnot" {
                                !a
                            } else {
                                (!a).wrapping_add(1)
                            };
                            EvalVal::Bv(res & bv_mask(w), w)
                        }
                        EvalVal::BvWide(mut limbs, w) if op == "bvnot" => {
                            for slot in &mut limbs {
                                *slot = !*slot;
                            }
                            eval_from_limbs(limbs, w)
                        }
                        _ => EvalVal::Other,
                    }
                }
                "concat" => {
                    let mut limbs = [0u128; 4];
                    let mut tot = 0u16;
                    for arg in items[1..].iter().rev() {
                        let ev = eval_expr(arg, env, decl_map);
                        let Some((pl, pw)) = eval_to_limbs(&ev) else {
                            return EvalVal::Other;
                        };
                        if tot + pw > 512 {
                            return EvalVal::Other;
                        }
                        wide_shl_or(&mut limbs, pl, tot);
                        tot += pw;
                    }
                    eval_from_limbs(limbs, tot)
                }
                "select" if items.len() == 3 => match (
                    eval_expr(&items[1], env, decl_map),
                    eval_expr(&items[2], env, decl_map),
                ) {
                    (EvalVal::Arr(map, seed, elem_w), EvalVal::Bv(idx, _)) => {
                        let raw = map.get(&idx).copied().unwrap_or_else(|| {
                            let s = seed ^ (idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                            u128::from(SplitMix64::new(s).next_u64())
                        });
                        EvalVal::Bv(raw & bv_mask(elem_w), elem_w)
                    }
                    _ => EvalVal::Other,
                },
                "store" if items.len() == 4 => match (
                    eval_expr(&items[1], env, decl_map),
                    eval_expr(&items[2], env, decl_map),
                    eval_expr(&items[3], env, decl_map),
                ) {
                    (
                        EvalVal::Arr(mut map, seed, elem_w),
                        EvalVal::Bv(idx, _),
                        EvalVal::Bv(v, _),
                    ) => {
                        map.insert(idx, v & bv_mask(elem_w));
                        EvalVal::Arr(map, seed, elem_w)
                    }
                    _ => EvalVal::Other,
                },
                _ if items.len() == 3 => {
                    let va = eval_expr(&items[1], env, decl_map);
                    let vb = eval_expr(&items[2], env, decl_map);
                    if let (EvalVal::Fp32(fa), EvalVal::Fp32(fb)) = (&va, &vb) {
                        return match op {
                            "=" => EvalVal::Bv(u128::from(fa == fb), 1),
                            "distinct" => EvalVal::Bv(u128::from(fa != fb), 1),
                            _ => EvalVal::Other,
                        };
                    }
                    if let (EvalVal::BvWide(la, wa), EvalVal::BvWide(lb, wb)) = (&va, &vb)
                        && wa == wb
                    {
                        return match op {
                            "=" => EvalVal::Bv(u128::from(la == lb), 1),
                            "distinct" => EvalVal::Bv(u128::from(la != lb), 1),
                            "bvand" => eval_from_limbs(
                                [la[0] & lb[0], la[1] & lb[1], la[2] & lb[2], la[3] & lb[3]],
                                *wa,
                            ),
                            "bvor" => eval_from_limbs(
                                [la[0] | lb[0], la[1] | lb[1], la[2] | lb[2], la[3] | lb[3]],
                                *wa,
                            ),
                            "bvxor" => eval_from_limbs(
                                [la[0] ^ lb[0], la[1] ^ lb[1], la[2] ^ lb[2], la[3] ^ lb[3]],
                                *wa,
                            ),
                            _ => EvalVal::Other,
                        };
                    }
                    let (EvalVal::Bv(a, w), EvalVal::Bv(b, _)) = (va, vb) else {
                        return EvalVal::Other;
                    };
                    if w == 0 || w > 128 {
                        return EvalVal::Other;
                    }
                    let m = bv_mask(w);
                    let sh = u32::try_from(b.min(u128::from(w))).unwrap_or(u32::from(w));
                    let sext = |x: u128| -> i128 {
                        let shift = 128u32 - u32::from(w);
                        ((x << shift) as i128) >> shift
                    };
                    match op {
                        "=" => EvalVal::Bv(u128::from(a == b), 1),
                        "distinct" => EvalVal::Bv(u128::from(a != b), 1),
                        "bvadd" => EvalVal::Bv(a.wrapping_add(b) & m, w),
                        "bvsub" => EvalVal::Bv(a.wrapping_sub(b) & m, w),
                        "bvmul" => EvalVal::Bv(a.wrapping_mul(b) & m, w),
                        "bvand" => EvalVal::Bv(a & b, w),
                        "bvor" => EvalVal::Bv(a | b, w),
                        "bvxor" => EvalVal::Bv(a ^ b, w),
                        "bvshl" => {
                            EvalVal::Bv(if sh >= u32::from(w) { 0 } else { (a << sh) & m }, w)
                        }
                        "bvlshr" => EvalVal::Bv(if sh >= u32::from(w) { 0 } else { a >> sh }, w),
                        "bvashr" => EvalVal::Bv(((sext(a) >> sh.min(127)) as u128) & m, w),
                        "bvurem" => EvalVal::Bv(if b == 0 { a } else { a % b }, w),
                        "bvudiv" => EvalVal::Bv(if b == 0 { m } else { a / b }, w),
                        "bvsrem" => EvalVal::Bv(
                            if b == 0 {
                                a
                            } else {
                                (sext(a).wrapping_rem(sext(b)) as u128) & m
                            },
                            w,
                        ),
                        "bvsdiv" => EvalVal::Bv(
                            if b == 0 {
                                if sext(a) < 0 { 1 } else { m }
                            } else {
                                (sext(a).wrapping_div(sext(b)) as u128) & m
                            },
                            w,
                        ),
                        "bvult" => EvalVal::Bv(u128::from(a < b), 1),
                        "bvule" => EvalVal::Bv(u128::from(a <= b), 1),
                        "bvugt" => EvalVal::Bv(u128::from(a > b), 1),
                        "bvuge" => EvalVal::Bv(u128::from(a >= b), 1),
                        "bvslt" => EvalVal::Bv(u128::from(sext(a) < sext(b)), 1),
                        "bvsle" => EvalVal::Bv(u128::from(sext(a) <= sext(b)), 1),
                        "bvsgt" => EvalVal::Bv(u128::from(sext(a) > sext(b)), 1),
                        "bvsge" => EvalVal::Bv(u128::from(sext(a) >= sext(b)), 1),
                        _ => EvalVal::Other,
                    }
                }
                _ => EvalVal::Other,
            }
        }
        _ => EvalVal::Other,
    }
}
