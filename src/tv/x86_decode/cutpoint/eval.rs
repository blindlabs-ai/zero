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
    pub depends_on_arr: Vec<bool>,
}

#[derive(Clone)]
pub(super) enum EvalVal {
    Bv(u128, u16),
    Arr(HashMap<u128, u128>, u64),
    Other,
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

fn has_nontrivial_op(e: &Expr) -> bool {
    match e {
        Expr::Atom(_) => false,
        Expr::List(items) => {
            if let Some(op) = items.first().and_then(Expr::as_atom) {
                if matches!(op, "bvurem" | "bvudiv" | "bvsrem" | "bvsdiv") {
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
            }
            items.iter().any(has_nontrivial_op)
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

/// Strictly syntactic upper-bit zeroing count for 64-bit bitvectors.
fn syntactic_zero_upper_bits(
    e: &Expr,
    zext_bits: &[u16],
    decls: &[DeclInfo],
    decl_map: &HashMap<String, usize>,
) -> u16 {
    if let Some((val, 64)) = parse_expr_bv_lit(e) {
        return u16::try_from((val as u64).leading_zeros()).unwrap_or(64);
    }
    match e {
        Expr::Atom(s) => decl_map
            .get(s.as_str())
            .filter(|&&i| decls[i].bv_width == Some(64))
            .map_or(0, |&i| zext_bits[i]),
        Expr::List(items) if !items.is_empty() => {
            if let Some((false, zb)) = parse_indexed_extend(&items[0])
                && items.len() == 2
            {
                return zb.min(64);
            }
            match items[0].as_atom() {
                Some("bvand") if items.len() == 3 => {
                    let a = syntactic_zero_upper_bits(&items[1], zext_bits, decls, decl_map);
                    let b = syntactic_zero_upper_bits(&items[2], zext_bits, decls, decl_map);
                    a.max(b)
                }
                Some("bvlshr") if items.len() == 3 => {
                    if let Some((k, 64)) = parse_expr_bv_lit(&items[2]) {
                        let base = syntactic_zero_upper_bits(&items[1], zext_bits, decls, decl_map);
                        base.saturating_add(u16::try_from(k).unwrap_or(64).min(64))
                            .min(64)
                    } else {
                        0
                    }
                }
                Some("concat") if items.len() == 3 => {
                    if let Some((0, w_hi)) = parse_expr_bv_lit(&items[1]) {
                        w_hi.min(64)
                    } else {
                        0
                    }
                }
                Some("bvadd") if items.len() == 3 => {
                    let a = syntactic_zero_upper_bits(&items[1], zext_bits, decls, decl_map);
                    let b = syntactic_zero_upper_bits(&items[2], zext_bits, decls, decl_map);
                    a.min(b).saturating_sub(1)
                }
                Some("bvurem") if items.len() == 3 => {
                    if let Some((d, 64)) = parse_expr_bv_lit(&items[2])
                        && d > 0
                    {
                        u16::try_from(((d - 1) as u64).leading_zeros()).unwrap_or(64)
                    } else {
                        0
                    }
                }
                Some("bvudiv") if items.len() == 3 => {
                    if let Some((d, 64)) = parse_expr_bv_lit(&items[2])
                        && d > 0
                    {
                        let base = syntactic_zero_upper_bits(&items[1], zext_bits, decls, decl_map);
                        let max_a = if base >= 64 { 0 } else { u64::MAX >> base };
                        let max_q = max_a / (d as u64);
                        u16::try_from(max_q.leading_zeros()).unwrap_or(64)
                    } else {
                        0
                    }
                }
                Some("ite") if items.len() == 4 => {
                    let t = syntactic_zero_upper_bits(&items[2], zext_bits, decls, decl_map);
                    let f = syntactic_zero_upper_bits(&items[3], zext_bits, decls, decl_map);
                    t.min(f)
                }
                _ => 0,
            }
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
        depends_on_arr: Vec::new(),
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
                let idx = decls.len();
                decl_map.insert(name.clone(), idx);
                decls.push(DeclInfo {
                    name,
                    sort_str,
                    bv_width,
                    is_array,
                    is_bool,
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
            let has_nontrivial_ir_op = has_nontrivial_op(&rhs);
            defs[d_idx] = Some(DefInfo {
                rhs,
                deps,
                has_nontrivial_ir_op,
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
    let mut zext_bits = vec![0u16; n];
    let mut depends_on_arr: Vec<bool> = decls.iter().map(|d| d.is_array).collect();
    let mut zero_sub_mask = vec![false; n];
    let mut state_or_store_deps = Vec::new();
    let mut crc_round_hits = 0usize;
    for &d_idx in &defs_order {
        if let Some(def) = &defs[d_idx] {
            if decls[d_idx].bv_width == Some(64) {
                zext_bits[d_idx] =
                    syntactic_zero_upper_bits(&def.rhs, &zext_bits, &decls, &decl_map);
            }
            if def.deps.iter().any(|&dep| depends_on_arr[dep]) {
                depends_on_arr[d_idx] = true;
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
        depends_on_arr,
    })
}

pub(super) fn eval_expr(e: &Expr, env: &[EvalVal], decl_map: &HashMap<String, usize>) -> EvalVal {
    if let Some((val, w)) = parse_expr_bv_lit(e) {
        return EvalVal::Bv(val, w);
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
                return match eval_expr(&items[1], env, decl_map) {
                    EvalVal::Bv(v, w) if lo <= hi && hi < w && lo < 128 && (hi - lo + 1) <= 128 => {
                        let nw = hi - lo + 1;
                        EvalVal::Bv((v >> lo) & bv_mask(nw), nw)
                    }
                    _ => EvalVal::Other,
                };
            }
            if let Some((is_sign, k)) = parse_indexed_extend(&items[0])
                && items.len() == 2
            {
                return match eval_expr(&items[1], env, decl_map) {
                    EvalVal::Bv(v, w) if w + k <= 128 => {
                        let mut out = v;
                        if is_sign && w > 0 && w < 128 && ((v >> (w - 1)) & 1) == 1 {
                            out |= bv_mask(k) << w;
                        }
                        EvalVal::Bv(out & bv_mask(w + k), w + k)
                    }
                    _ => EvalVal::Other,
                };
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
                    match eval_expr(&items[1], env, decl_map) {
                        EvalVal::Bv(a, w) if w <= 128 => {
                            let res = if op == "bvnot" {
                                !a
                            } else {
                                (!a).wrapping_add(1)
                            };
                            EvalVal::Bv(res & bv_mask(w), w)
                        }
                        _ => EvalVal::Other,
                    }
                }
                "concat" => {
                    let (mut val, mut tot) = (0u128, 0u16);
                    for arg in &items[1..] {
                        match eval_expr(arg, env, decl_map) {
                            EvalVal::Bv(cv, cw) if tot + cw <= 128 => {
                                val = (if cw == 128 { 0 } else { val << cw }) | cv;
                                tot += cw;
                            }
                            _ => return EvalVal::Other,
                        }
                    }
                    EvalVal::Bv(val, tot)
                }
                "select" if items.len() == 3 => match (
                    eval_expr(&items[1], env, decl_map),
                    eval_expr(&items[2], env, decl_map),
                ) {
                    (EvalVal::Arr(map, seed), EvalVal::Bv(idx, _)) => {
                        let val = map.get(&idx).copied().unwrap_or_else(|| {
                            let s = seed ^ (idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                            u128::from(SplitMix64::new(s).next_u64())
                        });
                        EvalVal::Bv(val, 64)
                    }
                    _ => EvalVal::Other,
                },
                "store" if items.len() == 4 => match (
                    eval_expr(&items[1], env, decl_map),
                    eval_expr(&items[2], env, decl_map),
                    eval_expr(&items[3], env, decl_map),
                ) {
                    (EvalVal::Arr(mut map, seed), EvalVal::Bv(idx, _), EvalVal::Bv(v, _)) => {
                        map.insert(idx, v);
                        EvalVal::Arr(map, seed)
                    }
                    _ => EvalVal::Other,
                },
                _ if items.len() == 3 => {
                    let (EvalVal::Bv(a, w), EvalVal::Bv(b, _)) = (
                        eval_expr(&items[1], env, decl_map),
                        eval_expr(&items[2], env, decl_map),
                    ) else {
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
