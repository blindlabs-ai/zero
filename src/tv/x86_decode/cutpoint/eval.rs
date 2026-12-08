//! S-expression AST, syntactic upper-bit invariants, and concrete DAG evaluator
//! used strictly as an untrusted candidate proposer for cut-point equivalence.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

#[derive(Clone, Copy)]
pub(crate) struct FnvHasher(u64);

impl Default for FnvHasher {
    #[inline]
    fn default() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl Hasher for FnvHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        self.0 = h;
    }
}

pub(crate) type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FnvHasher>>;

use crate::tv::fuzz_rvsdg::SplitMix64;
use crate::tv::sexpr::{SExpr, bv_mask, parse_all_sexprs};

pub(super) use super::eval_parse::{collect_expr_refs, expr_has_any_op};
pub(crate) use super::eval_parse::{parse_script_data, parse_script_data_with_tail};
pub(crate) use super::eval_wide::EvalVal;
use super::eval_wide::{eval_from_limbs, eval_to_limbs, parse_wide_bv_lit, wide_shl_or, wide_shr};
pub(super) use super::eval_wide::{parse_expr_bv_lit, parse_indexed_extend, parse_indexed_extract};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Expr {
    Atom(String),
    Sym(usize),
    List(Vec<Expr>),
}

impl Expr {
    pub(super) fn from_sexpr(s: &SExpr<'_>) -> Self {
        match s {
            SExpr::Atom(a) => Self::Atom(a.as_ref().to_owned()),
            SExpr::List(items) => Self::List(items.iter().map(Self::from_sexpr).collect()),
        }
    }

    pub(super) fn from_sexpr_interned(s: &SExpr<'_>, decl_map: &FastMap<String, usize>) -> Self {
        match s {
            SExpr::Atom(a) => match decl_map.get(a.as_ref()) {
                Some(&idx) => Self::Sym(idx),
                None => Self::Atom(a.as_ref().to_owned()),
            },
            SExpr::List(items) => Self::List(
                items
                    .iter()
                    .map(|item| Self::from_sexpr_interned(item, decl_map))
                    .collect(),
            ),
        }
    }

    pub(super) fn intern_syms(&mut self, decl_map: &FastMap<String, usize>) {
        match self {
            Self::Atom(s) => {
                if let Some(&idx) = decl_map.get(s.as_str()) {
                    *self = Self::Sym(idx);
                }
            }
            Self::Sym(_) => {}
            Self::List(items) => {
                for item in items {
                    item.intern_syms(decl_map);
                }
            }
        }
    }

    pub(super) fn sym_idx(&self, decl_map: &FastMap<String, usize>) -> Option<usize> {
        match self {
            Self::Sym(idx) => Some(*idx),
            Self::Atom(s) => decl_map.get(s.as_str()).copied(),
            Self::List(_) => None,
        }
    }

    pub(super) fn as_atom(&self) -> Option<&str> {
        if let Self::Atom(s) = self {
            Some(s.as_str())
        } else {
            None
        }
    }

    pub(super) fn is_atom(&self, expected: &str) -> bool {
        self.as_atom() == Some(expected)
    }
}

pub(crate) fn parse_one_expr(text: &str) -> Option<Expr> {
    let sexprs = parse_all_sexprs(text)?;
    (sexprs.len() == 1).then(|| Expr::from_sexpr(&sexprs[0]))
}

pub(crate) struct DeclInfo {
    pub name: String,
    pub sort_str: String,
    pub bv_width: Option<u16>,
    pub is_array: bool,
    pub is_bool: bool,
    pub is_fp32: bool,
    pub arr_elem_width: Option<u16>,
}

pub(crate) struct DefInfo {
    pub rhs: Expr,
    pub deps: Vec<usize>,
    pub has_nontrivial_ir_op: bool,
}

pub(crate) struct NonDefInfo {
    pub expr: Expr,
    pub refs: Vec<usize>,
}

pub(crate) struct ScriptData {
    pub decls: Vec<DeclInfo>,
    pub decl_map: FastMap<String, usize>,
    pub defs: Vec<Option<DefInfo>>,
    pub defs_order: Vec<usize>,
    pub def_rank: Vec<usize>,
    pub non_defs: Vec<NonDefInfo>,
    pub zext_bits: Vec<u16>,
    pub sext_bits: Vec<u16>,
    pub depends_on_arr: Vec<bool>,
    pub depends_on_ir_g: Vec<bool>,
    pub ext_inner: Vec<Option<(usize, u16)>>,
    pub uses_fp: bool,
    pub has_vec128: bool,
    pub has_sdiv_rem: bool,
}

fn arr_lookup(map: &HashMap<u128, u128>, seed: u64, elem_w: u16, idx: u128) -> u128 {
    let raw = map.get(&idx).copied().unwrap_or_else(|| {
        let s = seed ^ (idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        u128::from(SplitMix64::new(s).next_u64())
    });
    raw & bv_mask(elem_w)
}

pub(crate) fn eval_expr(e: &Expr, env: &[EvalVal], decl_map: &FastMap<String, usize>) -> EvalVal {
    if let Expr::Sym(idx) = e {
        return env[*idx].clone();
    }
    if let Some((limbs, w)) = parse_wide_bv_lit(e) {
        return eval_from_limbs(limbs, w);
    }
    match e {
        Expr::Sym(idx) => env[*idx].clone(),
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
                        EvalVal::Bv(arr_lookup(&map, seed, elem_w, idx), elem_w)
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
                    if let (EvalVal::Arr(ma, sa, wa), EvalVal::Arr(mb, sb, wb)) = (&va, &vb)
                        && sa == sb
                        && wa == wb
                    {
                        return match op {
                            "=" | "distinct" => {
                                let eq = ma.iter().all(|(&k, &v)| v == arr_lookup(mb, *sb, *wb, k))
                                    && mb.iter().all(|(&k, &v)| {
                                        ma.contains_key(&k) || v == arr_lookup(ma, *sa, *wa, k)
                                    });
                                let bit = if op == "=" { eq } else { !eq };
                                EvalVal::Bv(u128::from(bit), 1)
                            }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arr_extensional_eq_and_distinct_respect_default_and_seed() {
        let seed = 0x1234_5678_9abc_def0u64;
        let def_v = arr_lookup(&HashMap::new(), seed, 32, 7);
        let arr_empty = EvalVal::Arr(HashMap::new(), seed, 32);
        let arr_same = EvalVal::Arr(HashMap::from([(7u128, def_v)]), seed, 32);
        let arr_diff = EvalVal::Arr(HashMap::from([(7u128, def_v ^ 1)]), seed, 32);
        let arr_other_seed = EvalVal::Arr(HashMap::new(), seed ^ 1, 32);
        let dm = FastMap::default();
        let eq = Expr::List(vec![Expr::Atom("=".to_owned()), Expr::Sym(0), Expr::Sym(1)]);
        let ne = Expr::List(vec![
            Expr::Atom("distinct".to_owned()),
            Expr::Sym(0),
            Expr::Sym(1),
        ]);
        assert!(matches!(
            eval_expr(&eq, &[arr_empty.clone(), arr_same.clone()], &dm),
            EvalVal::Bv(1, 1)
        ));
        assert!(matches!(
            eval_expr(&ne, &[arr_empty.clone(), arr_same], &dm),
            EvalVal::Bv(0, 1)
        ));
        assert!(matches!(
            eval_expr(&eq, &[arr_empty.clone(), arr_diff.clone()], &dm),
            EvalVal::Bv(0, 1)
        ));
        assert!(matches!(
            eval_expr(&ne, &[arr_empty.clone(), arr_diff], &dm),
            EvalVal::Bv(1, 1)
        ));
        assert!(matches!(
            eval_expr(&eq, &[arr_empty, arr_other_seed], &dm),
            EvalVal::Other
        ));
    }
}
