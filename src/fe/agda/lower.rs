// Copyright 2026 BlindLabs
//! Native Cubical Agda pure-kernel frontend -> `zero::ir::RvsdgModule`.
//!
//! Lowers total, `--cubical --safe --guardedness`-verified scalar functions directly from
//! `.agda` source into `zero::ir::Function` RVSDG for native x86-64 / ARM64 / Apple Metal 4 /
//! Wasm32 compilation with Z3 `QF_BV` translation validation and `ZICF0001` receipts.
//!
//! Supported pure Cubical Agda kernel syntax:
//! - Type signatures: `fname : Nat -> Nat -> Nat` (also `Word64`, `Word32`, `Int`, `I64`, `U64`)
//! - Defining equation: `fname a b = <expr>`
//! - Expressions: integer literals (decimal or `0x...`), variables, parentheses, prefix/infix
//!   binary ops (`+`, `-`, `*`, `add`, `sub`, `mul`, `xor`, `and`, `or`, `shl`, `ushr`,
//!   `bitXor`, `bitAnd`, `bitOr`, `add64`, `sub64`, `mul64`, `xor64`, `and64`, `or64`),
//!   comparisons (`==`, `/=`, `<`, `<=`, `>`, `>=`), `if <cond> then <e1> else <e2>`,
//!   and `let x = <e1> in <e2>` bindings.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RvsdgModule, ValueDomain};
use crate::tv::universal_compiler::eval_rvsdg_scalar_i64;

use super::driver::{check_agda_path, eval_agda_expr};
use super::hygiene::audit_agda_source;
use super::AgdaCheckOptions;

/// Metadata for one executable kernel lowered from a Cubical Agda module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgdaKernelInfo {
    pub name: String,
    pub param_names: Vec<String>,
    pub return_ty: ElemTy,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Tok {
    Ident(String),
    Int(i64),
    LParen,
    RParen,
    Plus,
    Minus,
    Star,
    EqEq,
    NotEq,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    KwIf,
    KwThen,
    KwElse,
    KwLet,
    KwIn,
    KwTrue,
    KwFalse,
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'\''
}

fn lex_expr(src: &str) -> Result<Vec<Tok>, String> {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut toks = Vec::new();

    while i < n {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'(' {
            toks.push(Tok::LParen);
            i += 1;
            continue;
        }
        if b == b')' {
            toks.push(Tok::RParen);
            i += 1;
            continue;
        }
        if b == b'+' {
            toks.push(Tok::Plus);
            i += 1;
            continue;
        }
        if b == b'*' {
            toks.push(Tok::Star);
            i += 1;
            continue;
        }
        if b == b'-' {
            if i + 1 < n && bytes[i + 1] == b'-' {
                break;
            }
            toks.push(Tok::Minus);
            i += 1;
            continue;
        }
        if b == b'=' && i + 1 < n && bytes[i + 1] == b'=' {
            toks.push(Tok::EqEq);
            i += 2;
            continue;
        }
        if b == b'=' {
            toks.push(Tok::Eq);
            i += 1;
            continue;
        }
        if (b == b'/' || b == b'!') && i + 1 < n && bytes[i + 1] == b'=' {
            toks.push(Tok::NotEq);
            i += 2;
            continue;
        }
        if b == b'<' {
            if i + 1 < n && bytes[i + 1] == b'=' {
                toks.push(Tok::Le);
                i += 2;
            } else {
                toks.push(Tok::Lt);
                i += 1;
            }
            continue;
        }
        if b == b'>' {
            if i + 1 < n && bytes[i + 1] == b'=' {
                toks.push(Tok::Ge);
                i += 2;
            } else {
                toks.push(Tok::Gt);
                i += 1;
            }
            continue;
        }
        if b.is_ascii_digit() {
            let start = i;
            if b == b'0' && i + 1 < n && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X') {
                i += 2;
                while i < n && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
                    i += 1;
                }
                let hex = src[start + 2..i].replace('_', "");
                let v = u64::from_str_radix(&hex, 16)
                    .map_err(|e| format!("bad hex literal `{}`: {e}", &src[start..i]))?;
                toks.push(Tok::Int(v as i64));
            } else {
                while i < n && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                    i += 1;
                }
                let dec = src[start..i].replace('_', "");
                let v = dec
                    .parse::<u64>()
                    .map_err(|e| format!("bad int literal `{}`: {e}", &src[start..i]))?;
                toks.push(Tok::Int(v as i64));
            }
            continue;
        }
        if is_ident_start(b) {
            let start = i;
            i += 1;
            while i < n && is_ident_cont(bytes[i]) {
                i += 1;
            }
            let word = &src[start..i];
            let tok = match word {
                "if" => Tok::KwIf,
                "then" => Tok::KwThen,
                "else" => Tok::KwElse,
                "let" => Tok::KwLet,
                "in" => Tok::KwIn,
                "true" => Tok::KwTrue,
                "false" => Tok::KwFalse,
                _ => Tok::Ident(word.to_owned()),
            };
            toks.push(tok);
            continue;
        }
        return Err(format!(
            "unsupported character `{}` in Agda kernel expression `{src}`",
            b as char
        ));
    }
    Ok(toks)
}

#[derive(Clone, Copy)]
enum PrefixBinOp {
    Add,
    Sub,
    Mul,
    BitXor,
    BitAnd,
    BitOr,
    Shl,
    Ushr,
    Cmp(CmpKind),
}

fn classify_prefix_binop(name: &str) -> Option<PrefixBinOp> {
    match name {
        "add" | "add64" | "add32" | "addW" | "addN" | "plus" => Some(PrefixBinOp::Add),
        "sub" | "sub64" | "sub32" | "subW" | "monus" => Some(PrefixBinOp::Sub),
        "mul" | "mul64" | "mul32" | "mulW" | "mulN" => Some(PrefixBinOp::Mul),
        "xor" | "xor64" | "xor32" | "xorW" | "bitXor" => Some(PrefixBinOp::BitXor),
        "and" | "and64" | "and32" | "andW" | "bitAnd" => Some(PrefixBinOp::BitAnd),
        "or" | "or64" | "or32" | "orW" | "bitOr" => Some(PrefixBinOp::BitOr),
        "shl" | "shl64" | "shl32" | "shiftL" => Some(PrefixBinOp::Shl),
        "ushr" | "shr" | "shr64" | "shr32" | "shiftR" => Some(PrefixBinOp::Ushr),
        "eq" | "eq64" | "eqNat" | "eqB" => Some(PrefixBinOp::Cmp(CmpKind::Eq)),
        "ne" | "ne64" => Some(PrefixBinOp::Cmp(CmpKind::Ne)),
        "lt" | "lt64" | "ltNat" => Some(PrefixBinOp::Cmp(CmpKind::Lt)),
        "le" | "le64" | "leNat" => Some(PrefixBinOp::Cmp(CmpKind::Le)),
        "gt" | "gt64" | "gtNat" => Some(PrefixBinOp::Cmp(CmpKind::Gt)),
        "ge" | "ge64" | "geNat" => Some(PrefixBinOp::Cmp(CmpKind::Ge)),
        _ => None,
    }
}

struct ExprLowerer<'a> {
    toks: &'a [Tok],
    pos: usize,
    func: &'a mut Function,
    env: BTreeMap<String, NodeId>,
}

impl<'a> ExprLowerer<'a> {
    fn peek(&self) -> Option<&'a Tok> {
        self.toks.get(self.pos)
    }

    fn bump(&mut self) -> Option<&'a Tok> {
        let t = self.toks.get(self.pos)?;
        self.pos += 1;
        Some(t)
    }

    fn push_i64(&mut self, op: Op) -> NodeId {
        let r = self.func.root_region;
        self.func.push_node(r, ElemTy::I64, op)
    }

    fn push_bool(&mut self, op: Op) -> NodeId {
        let r = self.func.root_region;
        self.func.push_node(r, ElemTy::Bool, op)
    }

    fn parse_expr(&mut self) -> Result<NodeId, String> {
        match self.peek() {
            Some(Tok::KwLet) => {
                self.bump();
                let name = match self.bump() {
                    Some(Tok::Ident(s)) => s.clone(),
                    other => return Err(format!("expected identifier after `let`, got {other:?}")),
                };
                match self.bump() {
                    Some(Tok::Eq) => {}
                    other => return Err(format!("expected `=` in `let {name}`, got {other:?}")),
                }
                let val = self.parse_expr()?;
                match self.bump() {
                    Some(Tok::KwIn) => {}
                    other => return Err(format!("expected `in` after `let {name}`, got {other:?}")),
                }
                let prev = self.env.insert(name.clone(), val);
                let body = self.parse_expr()?;
                match prev {
                    Some(old) => {
                        self.env.insert(name, old);
                    }
                    None => {
                        self.env.remove(&name);
                    }
                }
                Ok(body)
            }
            Some(Tok::KwIf) => {
                self.bump();
                let cond = self.parse_expr()?;
                match self.bump() {
                    Some(Tok::KwThen) => {}
                    other => return Err(format!("expected `then` in `if`, got {other:?}")),
                }
                let then_v = self.parse_expr()?;
                match self.bump() {
                    Some(Tok::KwElse) => {}
                    other => return Err(format!("expected `else` in `if`, got {other:?}")),
                }
                let else_v = self.parse_expr()?;
                let cond_bool = if self.func.nodes[cond].ty == ElemTy::Bool {
                    cond
                } else {
                    let z = self.push_i64(Op::ConstInt(0));
                    self.push_bool(Op::Cmp(CmpKind::Ne, cond, z))
                };
                Ok(self.push_i64(Op::Select {
                    cond: cond_bool,
                    t_val: then_v,
                    f_val: else_v,
                }))
            }
            _ => self.parse_cmp(),
        }
    }

    fn parse_cmp(&mut self) -> Result<NodeId, String> {
        let lhs = self.parse_add()?;
        let kind = match self.peek() {
            Some(Tok::EqEq) => CmpKind::Eq,
            Some(Tok::NotEq) => CmpKind::Ne,
            Some(Tok::Lt) => CmpKind::Lt,
            Some(Tok::Le) => CmpKind::Le,
            Some(Tok::Gt) => CmpKind::Gt,
            Some(Tok::Ge) => CmpKind::Ge,
            _ => return Ok(lhs),
        };
        self.bump();
        let rhs = self.parse_add()?;
        Ok(self.push_bool(Op::Cmp(kind, lhs, rhs)))
    }

    fn parse_add(&mut self) -> Result<NodeId, String> {
        let mut lhs = self.parse_mul()?;
        loop {
            match self.peek() {
                Some(Tok::Plus) => {
                    self.bump();
                    let rhs = self.parse_mul()?;
                    lhs = self.push_i64(Op::Add(lhs, rhs));
                }
                Some(Tok::Minus) => {
                    self.bump();
                    let rhs = self.parse_mul()?;
                    lhs = self.push_i64(Op::Sub(lhs, rhs));
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<NodeId, String> {
        let mut lhs = self.parse_app()?;
        while matches!(self.peek(), Some(Tok::Star)) {
            self.bump();
            let rhs = self.parse_app()?;
            lhs = self.push_i64(Op::Mul(lhs, rhs));
        }
        Ok(lhs)
    }

    fn parse_app(&mut self) -> Result<NodeId, String> {
        if let Some(Tok::Ident(name)) = self.peek() {
            if let Some(op) = classify_prefix_binop(name) {
                self.bump();
                let a = self.parse_atom()?;
                let b = self.parse_atom()?;
                return Ok(match op {
                    PrefixBinOp::Add => self.push_i64(Op::Add(a, b)),
                    PrefixBinOp::Sub => self.push_i64(Op::Sub(a, b)),
                    PrefixBinOp::Mul => self.push_i64(Op::Mul(a, b)),
                    PrefixBinOp::BitXor => self.push_i64(Op::BitXor(a, b)),
                    PrefixBinOp::BitAnd => self.push_i64(Op::BitAnd(a, b)),
                    PrefixBinOp::BitOr => self.push_i64(Op::BitOr(a, b)),
                    PrefixBinOp::Shl => self.push_i64(Op::Shl(a, b)),
                    PrefixBinOp::Ushr => self.push_i64(Op::Ushr(a, b)),
                    PrefixBinOp::Cmp(k) => self.push_bool(Op::Cmp(k, a, b)),
                });
            }
            if name == "suc" {
                self.bump();
                let a = self.parse_atom()?;
                let one = self.push_i64(Op::ConstInt(1));
                return Ok(self.push_i64(Op::Add(a, one)));
            }
        }
        self.parse_atom()
    }

    fn parse_atom(&mut self) -> Result<NodeId, String> {
        match self.bump() {
            Some(Tok::Int(v)) => Ok(self.push_i64(Op::ConstInt(*v))),
            Some(Tok::KwTrue) => Ok(self.push_i64(Op::ConstInt(1))),
            Some(Tok::KwFalse) => Ok(self.push_i64(Op::ConstInt(0))),
            Some(Tok::Ident(name)) => {
                if name == "zero" {
                    return Ok(self.push_i64(Op::ConstInt(0)));
                }
                self.env
                    .get(name)
                    .copied()
                    .ok_or_else(|| format!("unbound identifier `{name}` in Agda kernel"))
            }
            Some(Tok::LParen) => {
                let inner = self.parse_expr()?;
                match self.bump() {
                    Some(Tok::RParen) => Ok(inner),
                    other => Err(format!("expected `)`, got {other:?}")),
                }
            }
            other => Err(format!("unexpected token {other:?} in Agda kernel")),
        }
    }
}

fn is_scalar_agda_ty(tok: &str) -> Option<ElemTy> {
    match tok {
        "Nat" | "Word64" | "Word32" | "Int" | "I64" | "U64" | "I32" | "U32" => Some(ElemTy::I64),
        "Bool" => Some(ElemTy::Bool),
        _ => None,
    }
}

/// Parses a scalar signature like `fname : Nat -> Nat -> Nat`, returning `(name, arity, ret_ty)`.
fn parse_scalar_sig(line: &str) -> Option<(String, usize, ElemTy)> {
    if line.starts_with(' ') || line.starts_with('\t') {
        return None;
    }
    let (lhs, rhs) = line.split_once(" : ")?;
    let name = lhs.trim();
    if name.is_empty() || name.contains(' ') {
        return None;
    }
    let parts: Vec<&str> = rhs.split("->").map(str::trim).collect();
    if parts.len() < 2 {
        return None;
    }
    let mut tys = Vec::with_capacity(parts.len());
    for p in parts {
        tys.push(is_scalar_agda_ty(p)?);
    }
    let ret_ty = *tys.last()?;
    Some((name.to_owned(), tys.len() - 1, ret_ty))
}

/// Lowers all pure executable scalar kernels in Cubical Agda `src` into a validated `RvsdgModule`.
pub fn lower_agda_source_to_rvsdg(
    src: &str,
    fn_filter: Option<&str>,
) -> Result<(RvsdgModule, Vec<AgdaKernelInfo>), String> {
    let mut sigs: BTreeMap<String, (usize, ElemTy)> = BTreeMap::new();
    let mut clause_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut defs: Vec<(String, Vec<String>, String)> = Vec::new();
    let mut lines_iter = src.lines().peekable();

    while let Some(raw_line) = lines_iter.next() {
        let no_comment = raw_line.split("--").next().unwrap_or("").trim_end();
        if no_comment.trim().is_empty() {
            continue;
        }
        if let Some((nm, arity, ret_ty)) = parse_scalar_sig(no_comment) {
            sigs.insert(nm, (arity, ret_ty));
            continue;
        }
        if !no_comment.starts_with(' ') && !no_comment.starts_with('\t') {
            if let Some((lhs, rhs_head)) = no_comment.split_once(" = ") {
                let lhs_toks: Vec<&str> = lhs.split_whitespace().collect();
                if let Some(&nm) = lhs_toks.first() {
                    if let Some(&(arity, _)) = sigs.get(nm) {
                        *clause_counts.entry(nm.to_owned()).or_insert(0) += 1;
                        let params: Vec<String> =
                            lhs_toks[1..].iter().map(|s| (*s).to_owned()).collect();
                        let valid_vars = params.len() == arity
                            && params.iter().all(|p| {
                                !matches!(p.as_str(), "true" | "false" | "zero" | "suc" | "_")
                                    && p.bytes().next().is_some_and(is_ident_start)
                                    && p.bytes().all(is_ident_cont)
                            });
                        if valid_vars {
                            let mut rhs = rhs_head.trim().to_owned();
                            while let Some(&next_line) = lines_iter.peek() {
                                let clean = next_line.split("--").next().unwrap_or("");
                                if clean.starts_with("  ") && !clean.trim().is_empty() {
                                    rhs.push(' ');
                                    rhs.push_str(clean.trim());
                                    lines_iter.next();
                                } else {
                                    break;
                                }
                            }
                            defs.push((nm.to_owned(), params, rhs));
                        }
                    }
                }
            }
        }
    }

    let mut module = RvsdgModule {
        name: "agda_module".to_owned(),
        functions: Vec::new(),
        entry: 0,
    };
    let mut infos = Vec::new();

    for (name, params, rhs) in defs {
        if clause_counts.get(&name).copied().unwrap_or(0) != 1 {
            continue;
        }
        if let Some(want) = fn_filter
            && name != want
        {
            continue;
        }
        let (_, ret_ty) = sigs[&name];
        let toks = match lex_expr(&rhs) {
            Ok(t) => t,
            Err(e) => {
                if fn_filter.is_some() {
                    return Err(format!("lex Agda kernel `{name}`: {e}"));
                }
                continue;
            }
        };
        let mut func = Function::new(&name);
        let mut env = BTreeMap::new();
        for p in &params {
            let pid = func.add_param(p, ElemTy::I64, ValueDomain::top());
            env.insert(p.clone(), pid);
        }
        let res = {
            let mut lowerer = ExprLowerer {
                toks: &toks,
                pos: 0,
                func: &mut func,
                env,
            };
            match lowerer.parse_expr() {
                Ok(id) if lowerer.pos == toks.len() => id,
                Ok(_) => {
                    if fn_filter.is_some() {
                        return Err(format!("trailing tokens in Agda kernel `{name}`"));
                    }
                    continue;
                }
                Err(e) => {
                    if fn_filter.is_some() {
                        return Err(format!("lower Agda kernel `{name}`: {e}"));
                    }
                    continue;
                }
            }
        };
        let final_res = if ret_ty == ElemTy::I64 && func.nodes[res].ty == ElemTy::Bool {
            let one = func.push_node(func.root_region, ElemTy::I64, Op::ConstInt(1));
            let zero = func.push_node(func.root_region, ElemTy::I64, Op::ConstInt(0));
            func.push_node(
                func.root_region,
                ElemTy::I64,
                Op::Select {
                    cond: res,
                    t_val: one,
                    f_val: zero,
                },
            )
        } else {
            res
        };
        func.return_tys = vec![func.nodes[final_res].ty];
        let root = func.root_region;
        func.set_results(root, vec![final_res]);
        module.functions.push(func);
        infos.push(AgdaKernelInfo {
            name,
            param_names: params,
            return_ty: ret_ty,
        });
    }

    if module.functions.is_empty() {
        return Err(match fn_filter {
            Some(want) => format!("no lowerable Agda kernel named `{want}` found"),
            None => "no lowerable pure scalar Agda kernel found in module".to_owned(),
        });
    }
    module
        .validate()
        .map_err(|e| format!("lowered Agda RVSDG validation failed: {e}"))?;
    Ok((module, infos))
}

/// Fail-closed pipeline: verifies `agda_file` under `--cubical --safe --guardedness` first,
/// then lowers its executable kernel(s) into a validated `RvsdgModule`.
pub fn lower_agda_file_to_rvsdg(
    agda_file: &Path,
    fn_filter: Option<&str>,
    opts: &AgdaCheckOptions,
) -> Result<(RvsdgModule, Vec<AgdaKernelInfo>), String> {
    let raw = fs::read(agda_file).map_err(|e| format!("read {}: {e}", agda_file.display()))?;
    let audit = audit_agda_source(
        agda_file.to_path_buf(),
        &raw,
        opts.require_safe_options,
        opts.max_file_bytes,
    );
    if !audit.violations.is_empty() {
        return Err(format!(
            "Agda static soundness gate failed:\n{}",
            audit.violations.join("\n")
        ));
    }
    let _ = check_agda_path(agda_file, opts)?;
    let src = String::from_utf8(raw).map_err(|e| format!("UTF-8 error: {e}"))?;
    lower_agda_source_to_rvsdg(&src, fn_filter)
}

/// Differential Single-Axiom Oracle: evaluates `fn_name(args)` in BOTH Agda's kernel normalizer
/// (`--interaction-json`) AND `zero`'s lowered RVSDG scalar evaluator, asserting exact equality.
pub fn verify_agda_rvsdg_oracle_parity(
    agda_file: &Path,
    func: &Function,
    args: &[u64],
) -> Result<u64, String> {
    let rvsdg_val = eval_rvsdg_scalar_i64(func, args)
        .map_err(|e| format!("RVSDG eval failed for `{}`: {e}", func.name))?;
    let mut expr = func.name.clone();
    for &a in args {
        expr.push(' ');
        expr.push_str(&a.to_string());
    }
    let nf = eval_agda_expr(agda_file, &expr)?;
    let agda_val = nf
        .trim()
        .parse::<u64>()
        .map_err(|e| format!("parse Agda normal form `{nf}` as u64: {e}"))?;
    if agda_val != rvsdg_val {
        return Err(format!(
            "Agda/RVSDG oracle mismatch for `{expr}`: agda={agda_val} != rvsdg={rvsdg_val}"
        ));
    }
    Ok(rvsdg_val)
}
