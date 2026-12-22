// Copyright 2026 BlindLabs
//! Cubical Path-Law E-Graph Saturation (`lhs === rhs` -> Cyclic Equivalence-Class Quotient).
//!
//! Surpasses fixed pass-order compiler DAGs by extracting proven Cubical Agda `===` path
//! theorems directly as bidirectional E-Graph rewrite rules, saturating the RVSDG scalar
//! expression graph to a Knaster-Tarski fixed point (`F(E^*) = E^*`), and extracting the
//! minimum-hardware-cost RVSDG function with a verifiable rewrite receipt.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use crate::ir::{ElemTy, Function, NodeId, Op, ValueDomain};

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

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum ENode {
    Param(usize),
    Const(i64),
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    BitXor(usize, usize),
    BitAnd(usize, usize),
    BitOr(usize, usize),
    Shl(usize, usize),
    Ushr(usize, usize),
}

impl ENode {
    fn canonicalize(&self, uf: &mut UnionFind) -> Self {
        match *self {
            Self::Param(i) => Self::Param(i),
            Self::Const(k) => Self::Const(k),
            Self::Add(a, b) => Self::Add(uf.find(a), uf.find(b)),
            Self::Sub(a, b) => Self::Sub(uf.find(a), uf.find(b)),
            Self::Mul(a, b) => Self::Mul(uf.find(a), uf.find(b)),
            Self::BitXor(a, b) => Self::BitXor(uf.find(a), uf.find(b)),
            Self::BitAnd(a, b) => Self::BitAnd(uf.find(a), uf.find(b)),
            Self::BitOr(a, b) => Self::BitOr(uf.find(a), uf.find(b)),
            Self::Shl(a, b) => Self::Shl(uf.find(a), uf.find(b)),
            Self::Ushr(a, b) => Self::Ushr(uf.find(a), uf.find(b)),
        }
    }

    fn op_cost(&self) -> u64 {
        match self {
            Self::Param(_) | Self::Const(_) => 0,
            Self::Add(_, _)
            | Self::Sub(_, _)
            | Self::BitXor(_, _)
            | Self::BitAnd(_, _)
            | Self::BitOr(_, _)
            | Self::Shl(_, _)
            | Self::Ushr(_, _) => 1,
            Self::Mul(_, _) => 3,
        }
    }

    fn children(&self) -> [Option<usize>; 2] {
        match *self {
            Self::Param(_) | Self::Const(_) => [None, None],
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::BitXor(a, b)
            | Self::BitAnd(a, b)
            | Self::BitOr(a, b)
            | Self::Shl(a, b)
            | Self::Ushr(a, b) => [Some(a), Some(b)],
        }
    }
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new() -> Self {
        Self { parent: Vec::new() }
    }

    fn make_set(&mut self) -> usize {
        let id = self.parent.len();
        self.parent.push(id);
        id
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            let gp = self.parent[p];
            self.parent[x] = gp;
            x = gp;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) -> (usize, bool) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return (ra, false);
        }
        if ra < rb {
            self.parent[rb] = ra;
            (ra, true)
        } else {
            self.parent[ra] = rb;
            (rb, true)
        }
    }
}

struct EGraph {
    uf: UnionFind,
    classes: BTreeMap<usize, Vec<ENode>>,
    hashcons: BTreeMap<ENode, usize>,
}

impl EGraph {
    fn new() -> Self {
        Self {
            uf: UnionFind::new(),
            classes: BTreeMap::new(),
            hashcons: BTreeMap::new(),
        }
    }

    fn add(&mut self, node: ENode) -> usize {
        let canon = node.canonicalize(&mut self.uf);
        if let Some(&id) = self.hashcons.get(&canon) {
            return self.uf.find(id);
        }
        let id = self.uf.make_set();
        self.hashcons.insert(canon.clone(), id);
        self.classes.insert(id, vec![canon]);
        id
    }

    fn union(&mut self, a: usize, b: usize) -> bool {
        let ra = self.uf.find(a);
        let rb = self.uf.find(b);
        if ra == rb {
            return false;
        }
        let (keep, merged) = self.uf.union(ra, rb);
        if !merged {
            return false;
        }
        let drop_id = if keep == ra { rb } else { ra };
        if let Some(mut dropped) = self.classes.remove(&drop_id) {
            let entry = self.classes.entry(keep).or_default();
            entry.append(&mut dropped);
        }
        true
    }

    fn rebuild(&mut self) -> usize {
        let mut extra_merges = 0usize;
        loop {
            let mut new_hashcons: BTreeMap<ENode, usize> = BTreeMap::new();
            let mut to_merge: Vec<(usize, usize)> = Vec::new();
            let class_ids: Vec<usize> = self.classes.keys().copied().collect();
            for cid in class_ids {
                let root = self.uf.find(cid);
                let nodes = self.classes.remove(&cid).unwrap_or_default();
                let mut dedup: Vec<ENode> = Vec::with_capacity(nodes.len());
                for nd in nodes {
                    let c = nd.canonicalize(&mut self.uf);
                    if let Some(&prev) = new_hashcons.get(&c) {
                        if self.uf.find(prev) != root {
                            to_merge.push((prev, root));
                        }
                    } else {
                        new_hashcons.insert(c.clone(), root);
                    }
                    dedup.push(c);
                }
                dedup.sort();
                dedup.dedup();
                let entry = self.classes.entry(root).or_default();
                entry.extend(dedup);
                entry.sort();
                entry.dedup();
            }
            self.hashcons = new_hashcons;
            if to_merge.is_empty() {
                break;
            }
            for (a, b) in to_merge {
                if self.union(a, b) {
                    extra_merges += 1;
                }
            }
        }
        extra_merges
    }

    fn ematch(&self, pat: &PatExpr, cid: usize, subst: &BTreeMap<usize, usize>) -> Vec<BTreeMap<usize, usize>> {
        match pat {
            PatExpr::Var(v) => {
                if let Some(&bound) = subst.get(v) {
                    if bound == cid {
                        vec![subst.clone()]
                    } else {
                        Vec::new()
                    }
                } else {
                    let mut next = subst.clone();
                    next.insert(*v, cid);
                    vec![next]
                }
            }
            PatExpr::Const(k) => {
                let Some(nodes) = self.classes.get(&cid) else {
                    return Vec::new();
                };
                if nodes.iter().any(|nd| *nd == ENode::Const(*k)) {
                    vec![subst.clone()]
                } else {
                    Vec::new()
                }
            }
            PatExpr::Add(p1, p2) => self.ematch_bin(cid, subst, p1, p2, |nd| match *nd {
                ENode::Add(a, b) => Some((a, b)),
                _ => None,
            }),
            PatExpr::Sub(p1, p2) => self.ematch_bin(cid, subst, p1, p2, |nd| match *nd {
                ENode::Sub(a, b) => Some((a, b)),
                _ => None,
            }),
            PatExpr::Mul(p1, p2) => self.ematch_bin(cid, subst, p1, p2, |nd| match *nd {
                ENode::Mul(a, b) => Some((a, b)),
                _ => None,
            }),
            PatExpr::BitXor(p1, p2) => self.ematch_bin(cid, subst, p1, p2, |nd| match *nd {
                ENode::BitXor(a, b) => Some((a, b)),
                _ => None,
            }),
            PatExpr::BitAnd(p1, p2) => self.ematch_bin(cid, subst, p1, p2, |nd| match *nd {
                ENode::BitAnd(a, b) => Some((a, b)),
                _ => None,
            }),
            PatExpr::BitOr(p1, p2) => self.ematch_bin(cid, subst, p1, p2, |nd| match *nd {
                ENode::BitOr(a, b) => Some((a, b)),
                _ => None,
            }),
        }
    }

    fn ematch_bin<F: Fn(&ENode) -> Option<(usize, usize)>>(
        &self,
        cid: usize,
        subst: &BTreeMap<usize, usize>,
        p1: &PatExpr,
        p2: &PatExpr,
        extract: F,
    ) -> Vec<BTreeMap<usize, usize>> {
        let Some(nodes) = self.classes.get(&cid) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for nd in nodes {
            if let Some((a, b)) = extract(nd) {
                for s1 in self.ematch(p1, a, subst) {
                    out.extend(self.ematch(p2, b, &s1));
                }
            }
        }
        out
    }

    fn instantiate(&mut self, pat: &PatExpr, subst: &BTreeMap<usize, usize>) -> Option<usize> {
        match pat {
            PatExpr::Var(v) => subst.get(v).copied().map(|id| self.uf.find(id)),
            PatExpr::Const(k) => Some(self.add(ENode::Const(*k))),
            PatExpr::Add(a, b) => {
                let ca = self.instantiate(a, subst)?;
                let cb = self.instantiate(b, subst)?;
                Some(self.add(ENode::Add(ca, cb)))
            }
            PatExpr::Sub(a, b) => {
                let ca = self.instantiate(a, subst)?;
                let cb = self.instantiate(b, subst)?;
                Some(self.add(ENode::Sub(ca, cb)))
            }
            PatExpr::Mul(a, b) => {
                let ca = self.instantiate(a, subst)?;
                let cb = self.instantiate(b, subst)?;
                Some(self.add(ENode::Mul(ca, cb)))
            }
            PatExpr::BitXor(a, b) => {
                let ca = self.instantiate(a, subst)?;
                let cb = self.instantiate(b, subst)?;
                Some(self.add(ENode::BitXor(ca, cb)))
            }
            PatExpr::BitAnd(a, b) => {
                let ca = self.instantiate(a, subst)?;
                let cb = self.instantiate(b, subst)?;
                Some(self.add(ENode::BitAnd(ca, cb)))
            }
            PatExpr::BitOr(a, b) => {
                let ca = self.instantiate(a, subst)?;
                let cb = self.instantiate(b, subst)?;
                Some(self.add(ENode::BitOr(ca, cb)))
            }
        }
    }

    fn total_enodes(&self) -> usize {
        self.classes.values().map(Vec::len).sum()
    }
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
                let v = s[st..i].parse::<i64>().ok()?;
                out.push(PatTok::Int(v));
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                let st = i;
                while i < n
                    && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'-')
                {
                    i += 1;
                }
                out.push(PatTok::Ident(s[st..i].to_owned()));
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

fn rvsdg_tree_cost(func: &Function, nid: NodeId) -> u64 {
    match func.nodes[nid].op {
        Op::RegionArg { .. } | Op::ConstInt(_) => 0,
        Op::Add(a, b)
        | Op::Sub(a, b)
        | Op::BitXor(a, b)
        | Op::BitAnd(a, b)
        | Op::BitOr(a, b)
        | Op::Shl(a, b)
        | Op::Ushr(a, b) => 1 + rvsdg_tree_cost(func, a) + rvsdg_tree_cost(func, b),
        Op::Mul(a, b) => 3 + rvsdg_tree_cost(func, a) + rvsdg_tree_cost(func, b),
        _ => 4,
    }
}

fn ingest_rvsdg_node(func: &Function, nid: NodeId, eg: &mut EGraph) -> Result<usize, String> {
    let en = match func.nodes[nid].op {
        Op::RegionArg { index, .. } => ENode::Param(index),
        Op::ConstInt(k) => ENode::Const(k),
        Op::Add(a, b) => ENode::Add(ingest_rvsdg_node(func, a, eg)?, ingest_rvsdg_node(func, b, eg)?),
        Op::Sub(a, b) => ENode::Sub(ingest_rvsdg_node(func, a, eg)?, ingest_rvsdg_node(func, b, eg)?),
        Op::Mul(a, b) => ENode::Mul(ingest_rvsdg_node(func, a, eg)?, ingest_rvsdg_node(func, b, eg)?),
        Op::BitXor(a, b) => {
            ENode::BitXor(ingest_rvsdg_node(func, a, eg)?, ingest_rvsdg_node(func, b, eg)?)
        }
        Op::BitAnd(a, b) => {
            ENode::BitAnd(ingest_rvsdg_node(func, a, eg)?, ingest_rvsdg_node(func, b, eg)?)
        }
        Op::BitOr(a, b) => {
            ENode::BitOr(ingest_rvsdg_node(func, a, eg)?, ingest_rvsdg_node(func, b, eg)?)
        }
        Op::Shl(a, b) => ENode::Shl(ingest_rvsdg_node(func, a, eg)?, ingest_rvsdg_node(func, b, eg)?),
        Op::Ushr(a, b) => {
            ENode::Ushr(ingest_rvsdg_node(func, a, eg)?, ingest_rvsdg_node(func, b, eg)?)
        }
        ref other => {
            return Err(format!(
                "E-Graph saturation supports pure scalar algebra, got {other:?}"
            ));
        }
    };
    Ok(eg.add(en))
}

fn extract_min_cost(eg: &EGraph, root_cid: usize) -> (u64, BTreeMap<usize, (u64, ENode)>) {
    let mut best: BTreeMap<usize, (u64, ENode)> = BTreeMap::new();
    let max_rounds = eg.classes.len().saturating_add(4);
    for _ in 0..max_rounds {
        let mut changed = false;
        for (&cid, nodes) in &eg.classes {
            for nd in nodes {
                let mut total = nd.op_cost();
                let mut ready = true;
                for ch in nd.children().into_iter().flatten() {
                    if let Some((c_cost, _)) = best.get(&ch) {
                        total = total.saturating_add(*c_cost);
                    } else {
                        ready = false;
                        break;
                    }
                }
                if !ready {
                    continue;
                }
                let better = match best.get(&cid) {
                    None => true,
                    Some((old, _)) => total < *old,
                };
                if better {
                    best.insert(cid, (total, nd.clone()));
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    let root_cost = best.get(&root_cid).map_or(u64::MAX, |(c, _)| *c);
    (root_cost, best)
}

fn emit_extracted_rvsdg(
    best: &BTreeMap<usize, (u64, ENode)>,
    cid: usize,
    out_fn: &mut Function,
    params: &[NodeId],
) -> Result<NodeId, String> {
    let (_, nd) = best
        .get(&cid)
        .ok_or_else(|| format!("missing extracted ENode for eclass {cid}"))?;
    let r = out_fn.root_region;
    let op = match *nd {
        ENode::Param(i) => return Ok(params[i]),
        ENode::Const(k) => Op::ConstInt(k),
        ENode::Add(a, b) => Op::Add(
            emit_extracted_rvsdg(best, a, out_fn, params)?,
            emit_extracted_rvsdg(best, b, out_fn, params)?,
        ),
        ENode::Sub(a, b) => Op::Sub(
            emit_extracted_rvsdg(best, a, out_fn, params)?,
            emit_extracted_rvsdg(best, b, out_fn, params)?,
        ),
        ENode::Mul(a, b) => Op::Mul(
            emit_extracted_rvsdg(best, a, out_fn, params)?,
            emit_extracted_rvsdg(best, b, out_fn, params)?,
        ),
        ENode::BitXor(a, b) => Op::BitXor(
            emit_extracted_rvsdg(best, a, out_fn, params)?,
            emit_extracted_rvsdg(best, b, out_fn, params)?,
        ),
        ENode::BitAnd(a, b) => Op::BitAnd(
            emit_extracted_rvsdg(best, a, out_fn, params)?,
            emit_extracted_rvsdg(best, b, out_fn, params)?,
        ),
        ENode::BitOr(a, b) => Op::BitOr(
            emit_extracted_rvsdg(best, a, out_fn, params)?,
            emit_extracted_rvsdg(best, b, out_fn, params)?,
        ),
        ENode::Shl(a, b) => Op::Shl(
            emit_extracted_rvsdg(best, a, out_fn, params)?,
            emit_extracted_rvsdg(best, b, out_fn, params)?,
        ),
        ENode::Ushr(a, b) => Op::Ushr(
            emit_extracted_rvsdg(best, a, out_fn, params)?,
            emit_extracted_rvsdg(best, b, out_fn, params)?,
        ),
    };
    Ok(out_fn.push_node(r, ElemTy::I64, op))
}

/// Saturates `func` inside a cyclic E-Graph using proven Cubical Agda `===` path laws up to
/// Knaster-Tarski fixed point (`max_iters`, node budget `max_enodes`) and extracts the
/// minimum-hardware-cost RVSDG function.
pub fn saturate_rvsdg_with_agda_laws(
    func: &Function,
    laws: &[AgdaPathLaw],
    max_iters: usize,
    max_enodes: usize,
) -> Result<(Function, SaturationReceipt), String> {
    let root_region = func.root_region;
    let res_id = *func.regions[root_region]
        .results
        .first()
        .ok_or("function has no root result")?;
    let cost_before = rvsdg_tree_cost(func, res_id);

    let mut eg = EGraph::new();
    let root_cid = ingest_rvsdg_node(func, res_id, &mut eg)?;
    let _ = eg.rebuild();

    let mut merges_applied = 0usize;
    let mut iterations = 0usize;
    let mut converged = false;
    let mut applied_laws = Vec::new();

    for iter in 0..max_iters.max(1) {
        iterations = iter + 1;
        let classes_before = eg.classes.len();
        let enodes_before = eg.total_enodes();
        let mut pending: Vec<(usize, PatExpr, BTreeMap<usize, usize>, String)> = Vec::new();

        let class_ids: Vec<usize> = eg.classes.keys().copied().collect();
        for law in laws {
            for &cid in &class_ids {
                for s in eg.ematch(&law.lhs, cid, &BTreeMap::new()) {
                    pending.push((cid, law.rhs.clone(), s, law.name.clone()));
                }
                for s in eg.ematch(&law.rhs, cid, &BTreeMap::new()) {
                    pending.push((cid, law.lhs.clone(), s, law.name.clone()));
                }
            }
        }

        let mut iter_merges = 0usize;
        for (cid, rhs_pat, subst, law_name) in pending {
            if eg.total_enodes() >= max_enodes {
                break;
            }
            if let Some(new_cid) = eg.instantiate(&rhs_pat, &subst)
                && eg.union(cid, new_cid)
            {
                iter_merges += 1;
                if !applied_laws.contains(&law_name) {
                    applied_laws.push(law_name);
                }
            }
        }
        iter_merges += eg.rebuild();
        merges_applied += iter_merges;

        if iter_merges == 0
            && eg.classes.len() == classes_before
            && eg.total_enodes() == enodes_before
        {
            converged = true;
            break;
        }
    }

    let final_root = eg.uf.find(root_cid);
    let (cost_after, best) = extract_min_cost(&eg, final_root);

    let mut out_fn = Function::new(&func.name);
    let mut out_params = Vec::with_capacity(func.params.len());
    for p in &func.params {
        out_params.push(out_fn.add_param(&p.name, ElemTy::I64, ValueDomain::top()));
    }
    let out_res = emit_extracted_rvsdg(&best, final_root, &mut out_fn, &out_params)?;
    out_fn.return_tys = vec![ElemTy::I64];
    let r = out_fn.root_region;
    out_fn.set_results(r, vec![out_res]);

    Ok((
        out_fn,
        SaturationReceipt {
            rules_loaded: laws.len(),
            iterations,
            converged,
            eclasses: eg.classes.len(),
            enodes: eg.total_enodes(),
            merges_applied,
            cost_before,
            cost_after,
            applied_laws,
        },
    ))
}
