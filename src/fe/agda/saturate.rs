// Copyright 2026 BlindLabs
//! Cubical Path-Law E-Graph Saturation (`lhs === rhs` -> Cyclic Equivalence-Class Quotient).
//!
//! Extracts proven Cubical Agda `===` path theorems (`law-*` / `thm-*`) and delegates
//! 100% of E-Graph saturation, congruence closure, cost extraction, and CSE-memoized RVSDG
//! emission to the single-source-of-truth optimizer in `crate::opt::egraph`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use crate::ir::Function;
use crate::opt::egraph::{
    CubicalEGraphConfig, agda_laws_to_rewrite_rules, optimize_function_with_cubical_egraph,
};

/// Pattern AST for one side of a proven Cubical Agda path law (`lhs === rhs`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PatExpr {
    Var(usize),
    Const(i64),
    Add(Box<PatExpr>, Box<PatExpr>),
    Sub(Box<PatExpr>, Box<PatExpr>),
    Mul(Box<PatExpr>, Box<PatExpr>),
    BitXor(Box<PatExpr>, Box<PatExpr>),
    BitAnd(Box<PatExpr>, Box<PatExpr>),
    BitOr(Box<PatExpr>, Box<PatExpr>),
}

/// One bidirectional algebraic rewrite rule extracted directly from a proven Cubical Agda `===` law.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgdaPathLaw {
    pub name: String,
    pub arity: usize,
    pub lhs: PatExpr,
    pub rhs: PatExpr,
}

/// Summary receipt returned by [`saturate_rvsdg_with_agda_laws`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SaturationReceipt {
    pub rules_loaded: usize,
    pub iterations: usize,
    pub converged: bool,
    pub eclasses: usize,
    pub enodes: usize,
    pub merges_applied: usize,
    pub cost_before: u64,
    pub cost_after: u64,
    pub applied_laws: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum PatTok {
    Ident(String),
    Int(i64),
    LParen,
    RParen,
    Plus,
    Minus,
    Star,
}

fn lex_pat(s: &str) -> Option<Vec<PatTok>> {
    let bytes = s.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < n {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        match b {
            b'(' => {
                out.push(PatTok::LParen);
                i += 1;
            }
            b')' => {
                out.push(PatTok::RParen);
                i += 1;
            }
            b'+' => {
                out.push(PatTok::Plus);
                i += 1;
            }
            b'-' => {
                out.push(PatTok::Minus);
                i += 1;
            }
            b'*' => {
                out.push(PatTok::Star);
                i += 1;
            }
            c if c.is_ascii_digit() => {
                let st = i;
                while i < n && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                let v = s.get(st..i)?.parse::<i64>().ok()?;
                out.push(PatTok::Int(v));
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                let st = i;
                while i < n
                    && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'-')
                {
                    i += 1;
                }
                out.push(PatTok::Ident(s.get(st..i)?.to_owned()));
            }
            _ => return None,
        }
    }
    Some(out)
}

struct PatParser<'a> {
    toks: &'a [PatTok],
    pos: usize,
    vars: &'a BTreeMap<String, usize>,
}

impl<'a> PatParser<'a> {
    fn parse_add(&mut self) -> Option<PatExpr> {
        let mut lhs = self.parse_mul()?;
        loop {
            match self.toks.get(self.pos) {
                Some(PatTok::Plus) => {
                    self.pos += 1;
                    let rhs = self.parse_mul()?;
                    lhs = PatExpr::Add(Box::new(lhs), Box::new(rhs));
                }
                Some(PatTok::Minus) => {
                    self.pos += 1;
                    let rhs = self.parse_mul()?;
                    lhs = PatExpr::Sub(Box::new(lhs), Box::new(rhs));
                }
                _ => break,
            }
        }
        Some(lhs)
    }

    fn parse_mul(&mut self) -> Option<PatExpr> {
        let mut lhs = self.parse_app()?;
        while matches!(self.toks.get(self.pos), Some(PatTok::Star)) {
            self.pos += 1;
            let rhs = self.parse_app()?;
            lhs = PatExpr::Mul(Box::new(lhs), Box::new(rhs));
        }
        Some(lhs)
    }

    fn parse_app(&mut self) -> Option<PatExpr> {
        if let Some(PatTok::Ident(nm)) = self.toks.get(self.pos) {
            if matches!(nm.as_str(), "xor" | "and" | "or") {
                let op = nm.as_str();
                self.pos += 1;
                let a = self.parse_atom()?;
                let b = self.parse_atom()?;
                return Some(match op {
                    "xor" => PatExpr::BitXor(Box::new(a), Box::new(b)),
                    "and" => PatExpr::BitAnd(Box::new(a), Box::new(b)),
                    _ => PatExpr::BitOr(Box::new(a), Box::new(b)),
                });
            }
        }
        self.parse_atom()
    }

    fn parse_atom(&mut self) -> Option<PatExpr> {
        let t = self.toks.get(self.pos)?;
        self.pos += 1;
        match t {
            PatTok::Int(k) => Some(PatExpr::Const(*k)),
            PatTok::Ident(nm) => {
                if nm == "zero" {
                    Some(PatExpr::Const(0))
                } else {
                    self.vars.get(nm).copied().map(PatExpr::Var)
                }
            }
            PatTok::LParen => {
                let inner = self.parse_add()?;
                if matches!(self.toks.get(self.pos), Some(PatTok::RParen)) {
                    self.pos += 1;
                    Some(inner)
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}

fn parse_pat_expr(s: &str, vars: &BTreeMap<String, usize>) -> Option<PatExpr> {
    let toks = lex_pat(s)?;
    let mut p = PatParser {
        toks: &toks,
        pos: 0,
        vars,
    };
    let e = p.parse_add()?;
    (p.pos == toks.len()).then_some(e)
}

/// Extracts proven bidirectional algebraic `===` path laws (`law-*` / `thm-*`) from `.agda` source.
#[must_use]
pub fn extract_agda_path_laws(src: &str) -> Vec<AgdaPathLaw> {
    let mut laws = Vec::new();
    let lines: Vec<&str> = src.lines().collect();
    let n = lines.len();
    let mut i = 0usize;

    while i < n {
        let raw = lines[i].split("--").next().unwrap_or("");
        if raw.starts_with(' ') || raw.starts_with('\t') || raw.trim().is_empty() {
            i += 1;
            continue;
        }
        if let Some((lhs_name, rhs_head)) = raw.trim().split_once(" : ") {
            let name = lhs_name.trim();
            if name.starts_with("law-") || name.starts_with("thm-") {
                let mut sig = rhs_head.trim().to_owned();
                let mut j = i + 1;
                while j < n {
                    let nxt = lines[j].split("--").next().unwrap_or("");
                    if (nxt.starts_with(' ') || nxt.starts_with('\t')) && !nxt.trim().is_empty() {
                        sig.push(' ');
                        sig.push_str(nxt.trim());
                        j += 1;
                    } else {
                        break;
                    }
                }
                if let Some((binders, eq_part)) = sig.rsplit_once("->") {
                    if let Some((eq_lhs, eq_rhs)) = eq_part.split_once("===") {
                        let mut vars = BTreeMap::new();
                        let mut next_v = 0usize;
                        for grp in binders.split('(') {
                            let Some(inside) = grp.split(')').next() else {
                                continue;
                            };
                            let Some((vnames, vty)) = inside.split_once(':') else {
                                continue;
                            };
                            let vty = vty.trim();
                            if matches!(vty, "Nat" | "Word64" | "Word32" | "Int" | "I64" | "U64") {
                                for vn in vnames.split_whitespace() {
                                    if !vars.contains_key(vn) {
                                        vars.insert(vn.to_owned(), next_v);
                                        next_v += 1;
                                    }
                                }
                            }
                        }
                        if next_v > 0
                            && let Some(pl) = parse_pat_expr(eq_lhs.trim(), &vars)
                            && let Some(pr) = parse_pat_expr(eq_rhs.trim(), &vars)
                        {
                            laws.push(AgdaPathLaw {
                                name: name.to_owned(),
                                arity: next_v,
                                lhs: pl,
                                rhs: pr,
                            });
                        }
                    }
                }
            }
        }
        i += 1;
    }
    laws
}

/// Saturates `func` via the unified `crate::opt::egraph` cyclic E-Graph using proven Cubical
/// Agda `===` path laws up to Knaster-Tarski fixed point (`max_iters`, node budget `max_enodes`)
/// and extracts the minimum-hardware-cost RVSDG function.
///
/// Constant folding is disabled (`fold_constants: false`) so saturation reflects strictly the
/// supplied Agda path laws (passing `laws = &[]` performs `0` merges and preserves cost).
pub fn saturate_rvsdg_with_agda_laws(
    func: &Function,
    laws: &[AgdaPathLaw],
    max_iters: usize,
    max_enodes: usize,
) -> Result<(Function, SaturationReceipt), String> {
    let rules = agda_laws_to_rewrite_rules(laws)?;
    let cfg = CubicalEGraphConfig {
        max_iters,
        max_enodes,
        fold_constants: false,
    };
    let (opt_fn, rec) = optimize_function_with_cubical_egraph(func, &rules, &cfg)?;
    Ok((
        opt_fn,
        SaturationReceipt {
            rules_loaded: rec.rules_loaded,
            iterations: rec.iterations,
            converged: rec.converged,
            eclasses: rec.eclasses,
            enodes: rec.enodes,
            merges_applied: rec.merges_applied,
            cost_before: rec.cost_before,
            cost_after: rec.cost_after,
            applied_laws: rec.applied_laws,
        },
    ))
}
