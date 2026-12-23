// Copyright 2026 BlindLabs
//! Verified modular `Z/2^64Z` Cubical algebraic rewrite rules and E-matching.
//!
//! Every built-in rule in [`builtin_cubical_laws`] holds unconditionally for all
//! `a, b, c` in two's-complement modular `u64` (`Z/2^64Z`) with zero overflow UB
//! and zero signed/unsigned confusion.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use crate::fe::agda::{AgdaPathLaw, PatExpr};
use crate::ir::CmpKind;

use super::{EGraph, ENode};

/// Explicit recursion depth ceiling for pattern conversion, e-matching, and instantiation.
pub(crate) const MAX_PAT_DEPTH: usize = 256;

/// Pattern AST for E-Graph rewrite rules over modular `u64` (`Z/2^64Z`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EPat {
    Var(usize),
    Const(u64),
    Add(Box<EPat>, Box<EPat>),
    Sub(Box<EPat>, Box<EPat>),
    Mul(Box<EPat>, Box<EPat>),
    BitXor(Box<EPat>, Box<EPat>),
    BitAnd(Box<EPat>, Box<EPat>),
    BitOr(Box<EPat>, Box<EPat>),
    Shl(Box<EPat>, Box<EPat>),
    Ushr(Box<EPat>, Box<EPat>),
    Cmp(CmpKind, Box<EPat>, Box<EPat>),
    Select(Box<EPat>, Box<EPat>, Box<EPat>),
}

/// One algebraic rewrite rule (`lhs -> rhs`, or `lhs <-> rhs` when `bidirectional`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RewriteRule {
    pub name: String,
    pub bidirectional: bool,
    pub lhs: EPat,
    pub rhs: EPat,
}

impl RewriteRule {
    /// Constructs a unidirectional rewrite rule `lhs -> rhs`.
    #[must_use]
    pub fn uni(name: &str, lhs: EPat, rhs: EPat) -> Self {
        Self {
            name: name.to_owned(),
            bidirectional: false,
            lhs,
            rhs,
        }
    }

    /// Constructs a bidirectional rewrite rule `lhs <-> rhs`.
    #[must_use]
    pub fn bi(name: &str, lhs: EPat, rhs: EPat) -> Self {
        Self {
            name: name.to_owned(),
            bidirectional: true,
            lhs,
            rhs,
        }
    }
}

fn v(i: usize) -> EPat {
    EPat::Var(i)
}

fn c(k: u64) -> EPat {
    EPat::Const(k)
}

fn add(a: EPat, b: EPat) -> EPat {
    EPat::Add(Box::new(a), Box::new(b))
}

fn sub(a: EPat, b: EPat) -> EPat {
    EPat::Sub(Box::new(a), Box::new(b))
}

fn mul(a: EPat, b: EPat) -> EPat {
    EPat::Mul(Box::new(a), Box::new(b))
}

fn bxor(a: EPat, b: EPat) -> EPat {
    EPat::BitXor(Box::new(a), Box::new(b))
}

fn band(a: EPat, b: EPat) -> EPat {
    EPat::BitAnd(Box::new(a), Box::new(b))
}

fn bor(a: EPat, b: EPat) -> EPat {
    EPat::BitOr(Box::new(a), Box::new(b))
}

fn shl(a: EPat, b: EPat) -> EPat {
    EPat::Shl(Box::new(a), Box::new(b))
}

fn cmp(kind: CmpKind, a: EPat, b: EPat) -> EPat {
    EPat::Cmp(kind, Box::new(a), Box::new(b))
}

fn sel(cond: EPat, t: EPat, f: EPat) -> EPat {
    EPat::Select(Box::new(cond), Box::new(t), Box::new(f))
}

/// Returns the built-in Cubical-Agda-verified algebraic rule basis for `Z/2^64Z`.
///
/// Every rule is exact for all `a, b, c: u64` under two's-complement wrapping arithmetic:
/// - Identities and annihilation: `a + 0 <-> a`, `a - 0 <-> a`, `a - a -> 0`,
///   `a * 1 <-> a`, `a * 0 -> 0`
/// - Commutativity and associativity: `a + b <-> b + a`, `a * b <-> b * a`,
///   `(a + b) + c <-> a + (b + c)`
/// - Distributive factoring: `(a * c) + (b * c) <-> (a + b) * c`
/// - Strength reduction: `a * 2 <-> a + a`, `a * 4 -> a << 2`, `a * 8 -> a << 3`
/// - Bitwise ring/Boolean laws: `a ^ 0 -> a`, `a ^ a -> 0`, `a & 0 -> 0`,
///   `a & a -> a`, `a | 0 -> a`, `a | a -> a`, `a ^ b <-> b ^ a`,
///   `a & b <-> b & a`, `a | b <-> b | a`
/// - Select law: `Select(c, a, a) -> a`
#[must_use]
pub fn builtin_cubical_laws() -> Vec<RewriteRule> {
    vec![
        // Additive/multiplicative identities and annihilation
        RewriteRule::bi("cubical-add-zero-r", add(v(0), c(0)), v(0)),
        RewriteRule::bi("cubical-sub-zero-r", sub(v(0), c(0)), v(0)),
        RewriteRule::uni("cubical-sub-self", sub(v(0), v(0)), c(0)),
        RewriteRule::bi("cubical-mul-one-r", mul(v(0), c(1)), v(0)),
        RewriteRule::uni("cubical-mul-zero-r", mul(v(0), c(0)), c(0)),
        // Commutativity and associativity
        RewriteRule::bi("cubical-add-comm", add(v(0), v(1)), add(v(1), v(0))),
        RewriteRule::bi("cubical-mul-comm", mul(v(0), v(1)), mul(v(1), v(0))),
        RewriteRule::bi(
            "cubical-add-assoc",
            add(add(v(0), v(1)), v(2)),
            add(v(0), add(v(1), v(2))),
        ),
        // Distributive factoring in Z/2^W Z for all W in {8, 32, 64}
        RewriteRule::bi(
            "cubical-distrib-r",
            add(mul(v(0), v(2)), mul(v(1), v(2))),
            mul(add(v(0), v(1)), v(2)),
        ),
        RewriteRule::uni(
            "cubical-distrib-sub-r",
            sub(mul(v(0), v(2)), mul(v(1), v(2))),
            mul(sub(v(0), v(1)), v(2)),
        ),
        // Strength reduction in Z/2^W Z (shift 1, 2, 3 < W for W in {8, 32, 64})
        RewriteRule::bi("cubical-mul-two-add", mul(v(0), c(2)), add(v(0), v(0))),
        RewriteRule::uni(
            "cubical-mul-three-shl-add",
            mul(v(0), c(3)),
            add(shl(v(0), c(1)), v(0)),
        ),
        RewriteRule::uni("cubical-mul-four-shl", mul(v(0), c(4)), shl(v(0), c(2))),
        RewriteRule::uni("cubical-mul-eight-shl", mul(v(0), c(8)), shl(v(0), c(3))),
        // Bitwise ring/Boolean laws (universal across W in {8, 32, 64})
        RewriteRule::uni("cubical-xor-zero-r", bxor(v(0), c(0)), v(0)),
        RewriteRule::uni("cubical-xor-self", bxor(v(0), v(0)), c(0)),
        RewriteRule::uni("cubical-xor-cancel-r", bxor(bxor(v(0), v(1)), v(1)), v(0)),
        RewriteRule::uni("cubical-and-zero-r", band(v(0), c(0)), c(0)),
        RewriteRule::uni("cubical-and-self", band(v(0), v(0)), v(0)),
        RewriteRule::uni("cubical-and-absorb", band(v(0), bor(v(0), v(1))), v(0)),
        RewriteRule::uni("cubical-or-zero-r", bor(v(0), c(0)), v(0)),
        RewriteRule::uni("cubical-or-self", bor(v(0), v(0)), v(0)),
        RewriteRule::uni("cubical-or-absorb", bor(v(0), band(v(0), v(1))), v(0)),
        RewriteRule::bi("cubical-xor-comm", bxor(v(0), v(1)), bxor(v(1), v(0))),
        RewriteRule::bi("cubical-and-comm", band(v(0), v(1)), band(v(1), v(0))),
        RewriteRule::bi("cubical-or-comm", bor(v(0), v(1)), bor(v(1), v(0))),
        // Select laws (sound for non-zero truthy `cond` in Z/2^64Z; NEVER assume `cond ^ 1` negates)
        RewriteRule::uni("cubical-select-same", sel(v(0), v(1), v(1)), v(1)),
        RewriteRule::bi(
            "cubical-select-cmp-ne-eq",
            sel(cmp(CmpKind::Ne, v(0), v(1)), v(2), v(3)),
            sel(cmp(CmpKind::Eq, v(0), v(1)), v(3), v(2)),
        ),
    ]
}

fn pat_expr_to_epat(expr: &PatExpr, depth: usize) -> Result<EPat, String> {
    if depth == 0 {
        return Err("Agda path law pattern nesting depth exceeded".to_owned());
    }
    let next = depth - 1;
    Ok(match expr {
        PatExpr::Var(i) => EPat::Var(*i),
        PatExpr::Const(k) => EPat::Const(*k as u64),
        PatExpr::Add(a, b) => EPat::Add(
            Box::new(pat_expr_to_epat(a, next)?),
            Box::new(pat_expr_to_epat(b, next)?),
        ),
        PatExpr::Sub(a, b) => EPat::Sub(
            Box::new(pat_expr_to_epat(a, next)?),
            Box::new(pat_expr_to_epat(b, next)?),
        ),
        PatExpr::Mul(a, b) => EPat::Mul(
            Box::new(pat_expr_to_epat(a, next)?),
            Box::new(pat_expr_to_epat(b, next)?),
        ),
        PatExpr::BitXor(a, b) => EPat::BitXor(
            Box::new(pat_expr_to_epat(a, next)?),
            Box::new(pat_expr_to_epat(b, next)?),
        ),
        PatExpr::BitAnd(a, b) => EPat::BitAnd(
            Box::new(pat_expr_to_epat(a, next)?),
            Box::new(pat_expr_to_epat(b, next)?),
        ),
        PatExpr::BitOr(a, b) => EPat::BitOr(
            Box::new(pat_expr_to_epat(a, next)?),
            Box::new(pat_expr_to_epat(b, next)?),
        ),
    })
}

/// Converts one proven Cubical Agda `===` theorem into a bidirectional [`RewriteRule`].
pub fn from_agda_path_law(law: &AgdaPathLaw) -> Result<RewriteRule, String> {
    Ok(RewriteRule {
        name: law.name.clone(),
        bidirectional: true,
        lhs: pat_expr_to_epat(&law.lhs, MAX_PAT_DEPTH)?,
        rhs: pat_expr_to_epat(&law.rhs, MAX_PAT_DEPTH)?,
    })
}

/// Converts a slice of [`AgdaPathLaw`] values into [`RewriteRule`] entries.
pub fn agda_laws_to_rewrite_rules(laws: &[AgdaPathLaw]) -> Result<Vec<RewriteRule>, String> {
    laws.iter().map(from_agda_path_law).collect()
}

pub(crate) fn ematch(
    eg: &EGraph,
    pat: &EPat,
    cid: usize,
    subst: &BTreeMap<usize, usize>,
    depth: usize,
) -> Vec<BTreeMap<usize, usize>> {
    if depth == 0 {
        return Vec::new();
    }
    let next = depth - 1;
    match pat {
        EPat::Var(var) => {
            if let Some(&bound) = subst.get(var) {
                if bound == cid {
                    vec![subst.clone()]
                } else {
                    Vec::new()
                }
            } else {
                let mut next_subst = subst.clone();
                next_subst.insert(*var, cid);
                vec![next_subst]
            }
        }
        EPat::Const(k) => {
            let Some(nodes) = eg.classes.get(&cid) else {
                return Vec::new();
            };
            if nodes.iter().any(|nd| *nd == ENode::Const(*k)) {
                vec![subst.clone()]
            } else {
                Vec::new()
            }
        }
        EPat::Add(p1, p2) => ematch_bin(eg, cid, subst, p1, p2, next, |nd| match *nd {
            ENode::Add(a, b) => Some((a, b)),
            _ => None,
        }),
        EPat::Sub(p1, p2) => ematch_bin(eg, cid, subst, p1, p2, next, |nd| match *nd {
            ENode::Sub(a, b) => Some((a, b)),
            _ => None,
        }),
        EPat::Mul(p1, p2) => ematch_bin(eg, cid, subst, p1, p2, next, |nd| match *nd {
            ENode::Mul(a, b) => Some((a, b)),
            _ => None,
        }),
        EPat::BitXor(p1, p2) => ematch_bin(eg, cid, subst, p1, p2, next, |nd| match *nd {
            ENode::BitXor(a, b) => Some((a, b)),
            _ => None,
        }),
        EPat::BitAnd(p1, p2) => ematch_bin(eg, cid, subst, p1, p2, next, |nd| match *nd {
            ENode::BitAnd(a, b) => Some((a, b)),
            _ => None,
        }),
        EPat::BitOr(p1, p2) => ematch_bin(eg, cid, subst, p1, p2, next, |nd| match *nd {
            ENode::BitOr(a, b) => Some((a, b)),
            _ => None,
        }),
        EPat::Shl(p1, p2) => ematch_bin(eg, cid, subst, p1, p2, next, |nd| match *nd {
            ENode::Shl(a, b) => Some((a, b)),
            _ => None,
        }),
        EPat::Ushr(p1, p2) => ematch_bin(eg, cid, subst, p1, p2, next, |nd| match *nd {
            ENode::Ushr(a, b) => Some((a, b)),
            _ => None,
        }),
        EPat::Cmp(kind, p1, p2) => ematch_bin(eg, cid, subst, p1, p2, next, |nd| match *nd {
            ENode::Cmp(k, a, b) if k == *kind => Some((a, b)),
            _ => None,
        }),
        EPat::Select(pc, pt, pf) => {
            let Some(nodes) = eg.classes.get(&cid) else {
                return Vec::new();
            };
            let mut out = Vec::new();
            for nd in nodes {
                if let ENode::Select(nc, nt, nf) = *nd {
                    for s1 in ematch(eg, pc, nc, subst, next) {
                        for s2 in ematch(eg, pt, nt, &s1, next) {
                            out.extend(ematch(eg, pf, nf, &s2, next));
                        }
                    }
                }
            }
            out
        }
    }
}

fn ematch_bin<F: Fn(&ENode) -> Option<(usize, usize)>>(
    eg: &EGraph,
    cid: usize,
    subst: &BTreeMap<usize, usize>,
    p1: &EPat,
    p2: &EPat,
    depth: usize,
    extract: F,
) -> Vec<BTreeMap<usize, usize>> {
    let Some(nodes) = eg.classes.get(&cid) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for nd in nodes {
        if let Some((a, b)) = extract(nd) {
            for s1 in ematch(eg, p1, a, subst, depth) {
                out.extend(ematch(eg, p2, b, &s1, depth));
            }
        }
    }
    out
}

pub(crate) fn instantiate(
    eg: &mut EGraph,
    pat: &EPat,
    subst: &BTreeMap<usize, usize>,
    max_enodes: usize,
    depth: usize,
) -> Option<usize> {
    if depth == 0 || eg.total_enodes() >= max_enodes {
        return None;
    }
    let next = depth - 1;
    match pat {
        EPat::Var(var) => subst.get(var).copied().map(|id| eg.find(id)),
        EPat::Const(k) => Some(eg.add(ENode::Const(*k))),
        EPat::Add(a, b) => {
            let ca = instantiate(eg, a, subst, max_enodes, next)?;
            let cb = instantiate(eg, b, subst, max_enodes, next)?;
            Some(eg.add(ENode::Add(ca, cb)))
        }
        EPat::Sub(a, b) => {
            let ca = instantiate(eg, a, subst, max_enodes, next)?;
            let cb = instantiate(eg, b, subst, max_enodes, next)?;
            Some(eg.add(ENode::Sub(ca, cb)))
        }
        EPat::Mul(a, b) => {
            let ca = instantiate(eg, a, subst, max_enodes, next)?;
            let cb = instantiate(eg, b, subst, max_enodes, next)?;
            Some(eg.add(ENode::Mul(ca, cb)))
        }
        EPat::BitXor(a, b) => {
            let ca = instantiate(eg, a, subst, max_enodes, next)?;
            let cb = instantiate(eg, b, subst, max_enodes, next)?;
            Some(eg.add(ENode::BitXor(ca, cb)))
        }
        EPat::BitAnd(a, b) => {
            let ca = instantiate(eg, a, subst, max_enodes, next)?;
            let cb = instantiate(eg, b, subst, max_enodes, next)?;
            Some(eg.add(ENode::BitAnd(ca, cb)))
        }
        EPat::BitOr(a, b) => {
            let ca = instantiate(eg, a, subst, max_enodes, next)?;
            let cb = instantiate(eg, b, subst, max_enodes, next)?;
            Some(eg.add(ENode::BitOr(ca, cb)))
        }
        EPat::Shl(a, b) => {
            let ca = instantiate(eg, a, subst, max_enodes, next)?;
            let cb = instantiate(eg, b, subst, max_enodes, next)?;
            Some(eg.add(ENode::Shl(ca, cb)))
        }
        EPat::Ushr(a, b) => {
            let ca = instantiate(eg, a, subst, max_enodes, next)?;
            let cb = instantiate(eg, b, subst, max_enodes, next)?;
            Some(eg.add(ENode::Ushr(ca, cb)))
        }
        EPat::Cmp(kind, a, b) => {
            let ca = instantiate(eg, a, subst, max_enodes, next)?;
            let cb = instantiate(eg, b, subst, max_enodes, next)?;
            Some(eg.add(ENode::Cmp(*kind, ca, cb)))
        }
        EPat::Select(c, t, f) => {
            let cc = instantiate(eg, c, subst, max_enodes, next)?;
            let ct = instantiate(eg, t, subst, max_enodes, next)?;
            let cf = instantiate(eg, f, subst, max_enodes, next)?;
            Some(eg.add(ENode::Select(cc, ct, cf)))
        }
    }
}
