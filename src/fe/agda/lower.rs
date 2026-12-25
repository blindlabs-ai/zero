// Copyright 2026 BlindLabs
//! Native Cubical Agda pure-kernel frontend -> `zero::ir::RvsdgModule`.
//!
//! Lowers total, `--cubical --safe --guardedness`-verified scalar AND parallel
//! GPU buffer/grid/loop/`f32`/intrinsic functions directly from `.agda` source
//! into `zero::ir::Function` RVSDG for native x86-64 / ARM64 / Apple Metal 4 /
//! Wasm32 compilation with Z3 translation validation and `ZICF0001` receipts.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::ir::{BufAccess, CmpKind, ElemTy, Function, NodeId, Op, RvsdgModule, ValueDomain};
use crate::tv::universal_compiler::eval_rvsdg_scalar_i64;

use super::AgdaCheckOptions;
use super::driver::{check_agda_path, eval_agda_expr};
use super::hygiene::audit_agda_source;
use super::lower_grid::lower_agda_grid_def;

/// Metadata for one executable kernel lowered from a Cubical Agda module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgdaKernelInfo {
    pub name: String,
    pub param_names: Vec<String>,
    pub return_ty: ElemTy,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AgdaParamTy {
    Scalar(ElemTy),
    Buf { access: BufAccess, elem_ty: ElemTy },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AgdaRetTy {
    Scalar(ElemTy),
    UnitOrBuf,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AgdaSig {
    pub params: Vec<AgdaParamTy>,
    pub ret: AgdaRetTy,
}

impl AgdaSig {
    fn is_legacy_nat_bool(&self) -> bool {
        let ret_ok = matches!(self.ret, AgdaRetTy::Scalar(ElemTy::I64 | ElemTy::Bool));
        let params_ok = self
            .params
            .iter()
            .all(|p| matches!(p, AgdaParamTy::Scalar(ElemTy::I64 | ElemTy::Bool)));
        ret_ok && params_ok
    }

    fn info_ret_ty(&self) -> ElemTy {
        match self.ret {
            AgdaRetTy::Scalar(t) => t,
            AgdaRetTy::UnitOrBuf => ElemTy::MemToken,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AgdaDef {
    pub name: String,
    pub sig: AgdaSig,
    pub param_names: Vec<String>,
    pub rhs: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Tok {
    Ident(String),
    Int(i64),
    Float(u32),
    LParen,
    RParen,
    Plus,
    Minus,
    Star,
    Slash,
    Backslash,
    Arrow,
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

pub(crate) fn lex_expr(src: &str) -> Result<Vec<Tok>, String> {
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
        if b == b'\\' {
            toks.push(Tok::Backslash);
            i += 1;
            continue;
        }
        if b == b'-' {
            if i + 1 < n && bytes[i + 1] == b'-' {
                break;
            }
            if i + 1 < n && bytes[i + 1] == b'>' {
                toks.push(Tok::Arrow);
                i += 2;
                continue;
            }
            toks.push(Tok::Minus);
            i += 1;
            continue;
        }
        if b == b'/' {
            if i + 1 < n && bytes[i + 1] == b'=' {
                toks.push(Tok::NotEq);
                i += 2;
            } else {
                toks.push(Tok::Slash);
                i += 1;
            }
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
        if b == b'!' && i + 1 < n && bytes[i + 1] == b'=' {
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
                continue;
            }
            let mut is_float = false;
            while i < n && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                i += 1;
            }
            if i < n && bytes[i] == b'.' && i + 1 < n && bytes[i + 1].is_ascii_digit() {
                is_float = true;
                i += 1;
                while i < n && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                    i += 1;
                }
                if i < n && (bytes[i] == b'e' || bytes[i] == b'E') {
                    i += 1;
                    if i < n && (bytes[i] == b'+' || bytes[i] == b'-') {
                        i += 1;
                    }
                    while i < n && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
            }
            if i + 3 <= n && &src[i..i + 3] == "f32" {
                is_float = true;
                i += 3;
            }
            if is_float {
                let clean = src[start..i].trim_end_matches("f32").replace('_', "");
                let f = clean
                    .parse::<f32>()
                    .map_err(|e| format!("bad float literal `{}`: {e}", &src[start..i]))?;
                toks.push(Tok::Float(f.to_bits()));
            } else {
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
    helpers: &'a BTreeMap<String, AgdaDef>,
    call_stack: Vec<String>,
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
                let mut saved: Vec<(String, Option<NodeId>)> = Vec::new();
                loop {
                    let name = match self.bump() {
                        Some(Tok::Ident(s)) => s.clone(),
                        other => return Err(format!("expected ident after `let`, got {other:?}")),
                    };
                    match self.bump() {
                        Some(Tok::Eq) => {}
                        other => return Err(format!("expected `=` in `let {name}`, got {other:?}")),
                    }
                    let val = self.parse_expr()?;
                    let prev = self.env.insert(name.clone(), val);
                    saved.push((name, prev));
                    if matches!(self.peek(), Some(Tok::KwIn)) {
                        self.bump();
                        break;
                    }
                    if matches!(self.toks.get(self.pos), Some(Tok::Ident(_)))
                        && matches!(self.toks.get(self.pos + 1), Some(Tok::Eq))
                    {
                        continue;
                    }
                    return Err(format!("expected `in` after `let`, got {:?}", self.peek()));
                }
                let body = self.parse_expr()?;
                for (name, prev) in saved.into_iter().rev() {
                    match prev {
                        Some(old) => {
                            self.env.insert(name, old);
                        }
                        None => {
                            self.env.remove(&name);
                        }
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
            let name_owned = name.clone();
            if let Some(op) = classify_prefix_binop(&name_owned) {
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
            if name_owned == "suc" {
                self.bump();
                let a = self.parse_atom()?;
                let one = self.push_i64(Op::ConstInt(1));
                return Ok(self.push_i64(Op::Add(a, one)));
            }
            if let Some(helper) = self.helpers.get(&name_owned).cloned()
                && !self.call_stack.contains(&name_owned)
                && helper.sig.is_legacy_nat_bool()
                && !helper.param_names.is_empty()
                && self.pos + 1 < self.toks.len()
            {
                self.bump();
                let mut arg_ids = Vec::with_capacity(helper.param_names.len());
                for _ in 0..helper.param_names.len() {
                    arg_ids.push(self.parse_atom()?);
                }
                let h_toks = lex_expr(&helper.rhs)?;
                let mut h_env = BTreeMap::new();
                for (pn, aid) in helper.param_names.iter().zip(arg_ids.into_iter()) {
                    h_env.insert(pn.clone(), aid);
                }
                let mut stack = self.call_stack.clone();
                stack.push(name_owned);
                let mut sub = ExprLowerer {
                    toks: &h_toks,
                    pos: 0,
                    func: self.func,
                    env: h_env,
                    helpers: self.helpers,
                    call_stack: stack,
                };
                let rv = sub.parse_expr()?;
                if sub.pos != h_toks.len() {
                    return Err(format!("trailing tokens in helper `{}`", helper.name));
                }
                return Ok(rv);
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

fn parse_scalar_elem_ty(tok: &str) -> Option<ElemTy> {
    match tok {
        "Nat" | "I64" | "Int" => Some(ElemTy::I64),
        "Word64" | "U64" => Some(ElemTy::U64),
        "I32" | "Int32" => Some(ElemTy::I32),
        "U32" | "Word32" => Some(ElemTy::U32),
        "F32" | "Float32" | "Float" => Some(ElemTy::F32),
        "Bool" => Some(ElemTy::Bool),
        _ => None,
    }
}

fn parse_param_ty(raw: &str) -> Option<AgdaParamTy> {
    let trimmed = raw.trim().trim_start_matches('(').trim_end_matches(')').trim();
    if let Some(t) = parse_scalar_elem_ty(trimmed) {
        return Some(AgdaParamTy::Scalar(t));
    }
    let parts: Vec<&str> = trimmed.split_whitespace().collect();
    if parts.len() == 2 {
        let elem_ty = parse_scalar_elem_ty(parts[1])?;
        let access = match parts[0] {
            "BufR" | "Slice" => BufAccess::ReadOnly,
            "BufRW" | "MutBuf" | "MutSlice" => BufAccess::MutNoAlias,
            _ => return None,
        };
        return Some(AgdaParamTy::Buf { access, elem_ty });
    }
    None
}

fn parse_ret_ty(raw: &str) -> Option<AgdaRetTy> {
    let trimmed = raw.trim().trim_start_matches('(').trim_end_matches(')').trim();
    if matches!(trimmed, "Unit" | "") {
        return Some(AgdaRetTy::UnitOrBuf);
    }
    if let Some(t) = parse_scalar_elem_ty(trimmed) {
        return Some(AgdaRetTy::Scalar(t));
    }
    if let Some(AgdaParamTy::Buf { .. }) = parse_param_ty(trimmed) {
        return Some(AgdaRetTy::UnitOrBuf);
    }
    None
}

/// Parses a scalar or GPU buffer/grid signature like `f : BufR F32 -> BufRW F32 -> U32 -> BufRW F32`.
fn parse_agda_sig(line: &str) -> Option<(String, AgdaSig)> {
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
    let mut params = Vec::with_capacity(parts.len() - 1);
    for p in &parts[..parts.len() - 1] {
        params.push(parse_param_ty(p)?);
    }
    let ret = parse_ret_ty(parts[parts.len() - 1])?;
    Some((name.to_owned(), AgdaSig { params, ret }))
}

/// Lowers all pure executable scalar and GPU buffer/grid/loop kernels in Cubical Agda `src`
/// into a validated `RvsdgModule`.
pub fn lower_agda_source_to_rvsdg(
    src: &str,
    fn_filter: Option<&str>,
) -> Result<(RvsdgModule, Vec<AgdaKernelInfo>), String> {
    let mut sigs: BTreeMap<String, AgdaSig> = BTreeMap::new();
    let mut clause_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut defs: Vec<AgdaDef> = Vec::new();
    let mut lines_iter = src.lines().peekable();

    while let Some(raw_line) = lines_iter.next() {
        let no_comment = raw_line.split("--").next().unwrap_or("").trim_end();
        if no_comment.trim().is_empty() {
            continue;
        }
        if let Some((nm, sig)) = parse_agda_sig(no_comment) {
            sigs.insert(nm, sig);
            continue;
        }
        if !no_comment.starts_with(' ') && !no_comment.starts_with('\t') {
            if let Some((lhs, rhs_head)) = no_comment.split_once(" = ") {
                let lhs_toks: Vec<&str> = lhs.split_whitespace().collect();
                if let Some(&nm) = lhs_toks.first() {
                    if let Some(sig) = sigs.get(nm).cloned() {
                        *clause_counts.entry(nm.to_owned()).or_insert(0) += 1;
                        let params: Vec<String> =
                            lhs_toks[1..].iter().map(|s| (*s).to_owned()).collect();
                        let valid_vars = params.len() == sig.params.len()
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
                            defs.push(AgdaDef {
                                name: nm.to_owned(),
                                sig,
                                param_names: params,
                                rhs,
                            });
                        }
                    }
                }
            } else if let Some(nm) = no_comment.trim().strip_suffix(" =") {
                let lhs_toks: Vec<&str> = nm.split_whitespace().collect();
                if let Some(&fname) = lhs_toks.first()
                    && let Some(sig) = sigs.get(fname).cloned()
                {
                    *clause_counts.entry(fname.to_owned()).or_insert(0) += 1;
                    let params: Vec<String> =
                        lhs_toks[1..].iter().map(|s| (*s).to_owned()).collect();
                    let valid_vars = params.len() == sig.params.len()
                        && params.iter().all(|p| {
                            !matches!(p.as_str(), "true" | "false" | "zero" | "suc" | "_")
                                && p.bytes().next().is_some_and(is_ident_start)
                                && p.bytes().all(is_ident_cont)
                        });
                    if valid_vars {
                        let mut rhs = String::new();
                        while let Some(&next_line) = lines_iter.peek() {
                            let clean = next_line.split("--").next().unwrap_or("");
                            if clean.starts_with("  ") && !clean.trim().is_empty() {
                                if !rhs.is_empty() {
                                    rhs.push(' ');
                                }
                                rhs.push_str(clean.trim());
                                lines_iter.next();
                            } else {
                                break;
                            }
                        }
                        if !rhs.is_empty() {
                            defs.push(AgdaDef {
                                name: fname.to_owned(),
                                sig,
                                param_names: params,
                                rhs,
                            });
                        }
                    }
                }
            }
        }
    }

    let mut helpers: BTreeMap<String, AgdaDef> = BTreeMap::new();
    for d in &defs {
        if clause_counts.get(&d.name).copied().unwrap_or(0) == 1 {
            helpers.insert(d.name.clone(), d.clone());
        }
    }

    let mut module = RvsdgModule {
        name: "agda_module".to_owned(),
        functions: Vec::new(),
        entry: 0,
    };
    let mut infos = Vec::new();

    for def in &defs {
        if clause_counts.get(&def.name).copied().unwrap_or(0) != 1 {
            continue;
        }
        if let Some(want) = fn_filter
            && def.name != want
        {
            continue;
        }
        let info_ret = def.sig.info_ret_ty();
        let lowered = if def.sig.is_legacy_nat_bool() {
            match lex_expr(&def.rhs) {
                Ok(toks) => {
                    let mut func = Function::new(&def.name);
                    let mut env = BTreeMap::new();
                    for p in &def.param_names {
                        let pid = func.add_param(p, ElemTy::I64, ValueDomain::top());
                        env.insert(p.clone(), pid);
                    }
                    let res = {
                        let mut lowerer = ExprLowerer {
                            toks: &toks,
                            pos: 0,
                            func: &mut func,
                            env,
                            helpers: &helpers,
                            call_stack: vec![def.name.clone()],
                        };
                        match lowerer.parse_expr() {
                            Ok(id) if lowerer.pos == toks.len() => Ok(id),
                            Ok(_) => Err(format!("trailing tokens in Agda kernel `{}`", def.name)),
                            Err(e) => Err(format!("lower Agda kernel `{}`: {e}", def.name)),
                        }
                    };
                    match res {
                        Ok(id) => {
                            let final_res =
                                if info_ret == ElemTy::I64 && func.nodes[id].ty == ElemTy::Bool {
                                    let one = func.push_node(
                                        func.root_region,
                                        ElemTy::I64,
                                        Op::ConstInt(1),
                                    );
                                    let zero = func.push_node(
                                        func.root_region,
                                        ElemTy::I64,
                                        Op::ConstInt(0),
                                    );
                                    func.push_node(
                                        func.root_region,
                                        ElemTy::I64,
                                        Op::Select {
                                            cond: id,
                                            t_val: one,
                                            f_val: zero,
                                        },
                                    )
                                } else {
                                    id
                                };
                            func.return_tys = vec![func.nodes[final_res].ty];
                            let root = func.root_region;
                            func.set_results(root, vec![final_res]);
                            Ok(func)
                        }
                        Err(_) => lower_agda_grid_def(def, &helpers),
                    }
                }
                Err(e) => Err(format!("lex Agda kernel `{}`: {e}", def.name)),
            }
        } else {
            lower_agda_grid_def(def, &helpers)
        };

        let func = match lowered {
            Ok(f) => f,
            Err(e) => {
                if fn_filter.is_some() {
                    return Err(e);
                }
                continue;
            }
        };
        module.functions.push(func);
        infos.push(AgdaKernelInfo {
            name: def.name.clone(),
            param_names: def.param_names.clone(),
            return_ty: info_ret,
        });
    }

    if module.functions.is_empty() {
        return Err(match fn_filter {
            Some(want) => format!("no lowerable Agda kernel named `{want}` found"),
            None => "no lowerable pure Agda kernel found in module".to_owned(),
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
    Ok(agda_val)
}
