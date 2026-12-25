//! Unified tokenizer, token cursor, and type/pattern helpers for `kernel_fe`.

use crate::fe::flat_abi::{FlatParamKind, FlatStructEnv};
use crate::fe::{FrontendError, parse_i64_lit};
use crate::ir::ElemTy;

use super::shared;

pub(super) const MAX_FE_NESTING_DEPTH: u16 = 64;
pub(super) const MAX_MATCH_ARMS: usize = 64;

pub(super) fn check_fe_depth(depth: u16) -> Result<u16, FrontendError> {
    let next = depth.saturating_add(1);
    if next > MAX_FE_NESTING_DEPTH {
        Err(FrontendError::new(format!(
            "frontend nesting depth exceeded (limit {MAX_FE_NESTING_DEPTH})"
        )))
    } else {
        Ok(next)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Tok {
    Id(String),
    Int(i64, Option<ElemTy>),
    F32(u32),
    F64(u64),
    Str,
    Lifetime,
    Sym(String),
}

impl Tok {
    pub(super) fn sym(s: &str) -> Self {
        Self::Sym(s.to_owned())
    }
    pub(super) fn is_sym(&self, s: &str) -> bool {
        matches!(self, Self::Sym(t) if t == s)
    }
    pub(super) fn is_kw(&self, k: &str) -> bool {
        matches!(self, Self::Id(t) if t == k)
    }
}

#[derive(Clone, Debug)]
pub(super) enum TyAst {
    Scalar(ElemTy),
    RefBuf(bool, ElemTy, Option<usize>),
    Tuple(Vec<ElemTy>),
    Struct(String),
    Unit,
}

#[derive(Clone, Debug)]
pub(super) enum PTy {
    Scalar(ElemTy),
    NonZero(ElemTy),
    Buf(bool, ElemTy, Option<usize>),
    Tuple(Vec<ElemTy>),
    Unit,
    Opaque,
}

pub(super) struct Cur<'a> {
    pub(super) toks: &'a [Tok],
    pub(super) pos: usize,
}

impl<'a> Cur<'a> {
    pub(super) fn new(toks: &'a [Tok]) -> Self {
        Self { toks, pos: 0 }
    }
    pub(super) fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }
    pub(super) fn peek_at(&self, off: usize) -> Option<&Tok> {
        self.toks.get(self.pos + off)
    }
    pub(super) fn err(&self, m: &str) -> FrontendError {
        FrontendError::new(format!("{m} near {:?}", self.peek()))
    }
    pub(super) fn at_s(&self, s: &str) -> bool {
        self.peek().is_some_and(|t| t.is_sym(s))
    }
    pub(super) fn at_k(&self, k: &str) -> bool {
        self.peek().is_some_and(|t| t.is_kw(k))
    }
    pub(super) fn eat_s(&mut self, s: &str) -> bool {
        self.at_s(s) && {
            self.pos += 1;
            true
        }
    }
    pub(super) fn eat_k(&mut self, k: &str) -> bool {
        self.at_k(k) && {
            self.pos += 1;
            true
        }
    }
    pub(super) fn req_s(&mut self, s: &str) -> Result<(), FrontendError> {
        if self.eat_s(s) {
            Ok(())
        } else {
            Err(self.err(s))
        }
    }
    pub(super) fn id(&mut self) -> Result<String, FrontendError> {
        match self.peek() {
            Some(Tok::Id(s)) => {
                let out = s.clone();
                self.pos += 1;
                Ok(out)
            }
            _ => Err(FrontendError::new(format!(
                "expected id near {:?}",
                self.peek()
            ))),
        }
    }
    pub(super) fn skip_bal(&mut self, o: &str, c: &str) {
        let mut d = 1usize;
        while self.pos < self.toks.len() && d > 0 {
            if self.eat_s(o) {
                d += 1;
            } else if self.eat_s(c) {
                d -= 1;
            } else {
                self.pos += 1;
            }
        }
    }
    pub(super) fn collect_balanced(&mut self, o: &str, c: &str) -> Vec<Tok> {
        let s = self.pos;
        self.skip_bal(o, c);
        self.toks[s..self.pos.saturating_sub(1).max(s)].to_vec()
    }
    pub(super) fn skip_angles(&mut self) {
        let (mut ang, mut par, mut brk) = (1isize, 0usize, 0usize);
        while self.pos < self.toks.len() && ang > 0 {
            if let Some(Tok::Sym(s)) = self.peek() {
                match s.as_str() {
                    "(" => par += 1,
                    ")" => par = par.saturating_sub(1),
                    "[" => brk += 1,
                    "]" => brk = brk.saturating_sub(1),
                    "<" if par == 0 && brk == 0 => ang += 1,
                    ">" if par == 0 && brk == 0 => ang -= 1,
                    ">>" if par == 0 && brk == 0 => ang -= 2,
                    _ => {}
                }
            }
            self.pos += 1;
        }
    }
    pub(super) fn skip_attr(&mut self) {
        if self.eat_s("#") {
            let _ = self.eat_s("!");
            if self.eat_s("[") {
                self.skip_bal("[", "]");
            }
        }
    }
    pub(super) fn skip_to_semi(&mut self) {
        self.skip_until_top(true, false);
    }
    pub(super) fn skip_type_or_impl(&mut self) {
        self.skip_until_top(true, true);
    }
    pub(super) fn skip_until_top(&mut self, stop_semi: bool, consume_brace: bool) {
        let (mut par, mut brk) = (0usize, 0usize);
        while self.pos < self.toks.len() {
            if par == 0 && brk == 0 {
                if stop_semi && self.eat_s(";") {
                    return;
                }
                if self.at_s("{") {
                    if consume_brace {
                        self.pos += 1;
                        self.skip_bal("{", "}");
                    }
                    return;
                }
            }
            if self.at_s("(") {
                par += 1;
            } else if self.at_s(")") {
                par = par.saturating_sub(1);
            } else if self.at_s("[") {
                brk += 1;
            } else if self.at_s("]") {
                brk = brk.saturating_sub(1);
            }
            self.pos += 1;
        }
    }
    pub(super) fn block(&mut self) -> Result<Vec<Tok>, FrontendError> {
        let s = self.pos;
        self.req_s("{")?;
        self.skip_bal("{", "}");
        Ok(self.toks[s..self.pos].to_vec())
    }
    pub(super) fn until_brace(&mut self) -> Vec<Tok> {
        let s = self.pos;
        while self.pos < self.toks.len() && !self.at_s("{") {
            self.pos += 1;
        }
        self.toks[s..self.pos].to_vec()
    }
    pub(super) fn until_top_brace(&mut self) -> Vec<Tok> {
        let s = self.pos;
        self.skip_until_top(false, false);
        self.toks[s..self.pos].to_vec()
    }
    pub(super) fn else_if(&mut self, skip_let: bool) -> Result<Vec<Tok>, FrontendError> {
        let s = self.pos;
        loop {
            let _ = self.eat_k("if");
            if skip_let && self.eat_k("let") {
                let _ = self.read_until_top(&["="], &[]);
                let _ = self.eat_s("=");
            }
            self.skip_until_top(false, false);
            let _ = self.block()?;
            if self.eat_k("else") {
                if self.at_k("if") {
                    continue;
                }
                let _ = self.block()?;
            }
            break;
        }
        Ok(self.toks[s..self.pos].to_vec())
    }
    pub(super) fn else_branch(&mut self) -> Result<(bool, Vec<Tok>), FrontendError> {
        if self.eat_k("else") {
            if self.at_k("if") {
                let mut w = vec![Tok::sym("{")];
                w.extend(self.else_if(false)?);
                w.push(Tok::sym("}"));
                Ok((true, w))
            } else {
                Ok((false, self.block()?))
            }
        } else {
            Ok((false, vec![Tok::sym("{"), Tok::sym("}")]))
        }
    }
    pub(super) fn take_rest(&mut self) -> Vec<Tok> {
        let _ = self.eat_s(";");
        let mut w = Vec::with_capacity(1 + self.toks.len() - self.pos);
        w.push(Tok::sym("{"));
        w.extend_from_slice(&self.toks[self.pos..]);
        self.pos = self.toks.len();
        w
    }
    pub(super) fn merge_else_if(else_t: &[Tok], rest: &[Tok]) -> Vec<Tok> {
        let mut merged = Vec::with_capacity(else_t.len() + rest.len());
        merged.push(Tok::sym("{"));
        merged.extend_from_slice(&else_t[1..else_t.len() - 1]);
        merged.extend_from_slice(&rest[1..]);
        merged
    }
    pub(super) fn eat_range_op(&mut self) -> Result<bool, FrontendError> {
        if self.eat_s("..=") {
            Ok(true)
        } else {
            self.req_s("..")?;
            Ok(false)
        }
    }
    pub(super) fn parse_arg_list<T>(
        &mut self,
        mut parse_one: impl FnMut(&mut Self) -> Result<T, FrontendError>,
    ) -> Result<Vec<T>, FrontendError> {
        let mut args = Vec::new();
        while !self.at_s(")") {
            args.push(parse_one(self)?);
            if !self.eat_s(",") {
                break;
            }
        }
        self.req_s(")")?;
        Ok(args)
    }
    pub(super) fn read_until_top(&mut self, syms: &[&str], kws: &[&str]) -> Vec<Tok> {
        let (s, mut d) = (self.pos, 0usize);
        while self.pos < self.toks.len() {
            if d == 0 && (syms.iter().any(|x| self.at_s(x)) || kws.iter().any(|k| self.at_k(k))) {
                break;
            }
            if self.at_s("(") || self.at_s("[") || self.at_s("{") {
                d += 1;
            } else if self.at_s(")") || self.at_s("]") || self.at_s("}") {
                d = d.saturating_sub(1);
            }
            self.pos += 1;
        }
        self.toks[s..self.pos].to_vec()
    }
    pub(super) fn read_type_until_eq_semi(&mut self) -> Vec<Tok> {
        let (s, mut d, mut ang) = (self.pos, 0usize, 0usize);
        while self.pos < self.toks.len() {
            if d == 0 && ang == 0 && (self.at_s("=") || self.at_s(";")) {
                break;
            }
            if self.at_s("(") || self.at_s("[") || self.at_s("{") {
                d += 1;
            } else if self.at_s(")") || self.at_s("]") || self.at_s("}") {
                d = d.saturating_sub(1);
            } else if self.at_s("<") {
                ang += 1;
            } else if self.at_s(">") {
                ang = ang.saturating_sub(1);
            } else if self.at_s(">>") {
                ang = ang.saturating_sub(2);
            }
            self.pos += 1;
        }
        self.toks[s..self.pos].to_vec()
    }
    pub(super) fn read_cast_type(&mut self) -> Vec<Tok> {
        let s = self.pos;
        let _ = self.eat_s("*");
        let _ = self.eat_k("const") || self.eat_k("mut");
        if self.eat_s("&") {
            if matches!(self.peek(), Some(Tok::Lifetime)) {
                self.pos += 1;
            }
            let _ = self.eat_k("mut");
        }
        if self.id().is_ok() {
            while self.eat_s("::") {
                if self.eat_s("<") {
                    self.skip_angles();
                } else if self.id().is_err() {
                    break;
                }
            }
            if self.eat_s("<") {
                self.skip_angles();
            }
        } else if self.eat_s("[") {
            self.skip_bal("[", "]");
        } else if self.eat_s("(") {
            self.skip_bal("(", ")");
        }
        self.toks[s..self.pos].to_vec()
    }
    pub(super) fn scalar_ty(&mut self) -> Option<ElemTy> {
        match self.strict_ty().ok()? {
            TyAst::Scalar(e) => Some(e),
            _ => None,
        }
    }
    pub(super) fn strict_ty(&mut self) -> Result<TyAst, FrontendError> {
        if self.eat_s("&") {
            while matches!(self.peek(), Some(Tok::Lifetime)) {
                self.pos += 1;
            }
            let m = self.eat_k("mut");
            self.req_s("[")?;
            let e = self.scalar_ty().ok_or_else(|| self.err("elem ty"))?;
            let len = if self.eat_s(";") {
                let Some(Tok::Int(v, _)) = self.peek().cloned() else {
                    return Err(self.err("len"));
                };
                self.pos += 1;
                Some(usize::try_from(v).unwrap_or(0))
            } else {
                None
            };
            self.req_s("]")?;
            return Ok(TyAst::RefBuf(m, e, len));
        }
        if self.eat_s("(") {
            if self.eat_s(")") {
                return Ok(TyAst::Unit);
            }
            let mut tys = Vec::new();
            while !self.at_s(")") {
                if let Some(e) = self.scalar_ty() {
                    tys.push(e);
                }
                if !self.eat_s(",") {
                    break;
                }
            }
            self.req_s(")")?;
            return Ok(TyAst::Tuple(tys));
        }
        let id = self.id()?;
        ElemTy::from_rust_name(&id)
            .map(TyAst::Scalar)
            .ok_or_else(|| self.err(&id))
    }
    pub(super) fn eat_assign(&mut self) -> Option<Option<String>> {
        let Some(Tok::Sym(t)) = self.peek() else {
            return None;
        };
        let res = match t.as_str() {
            "=" => Some(None),
            "+=" | "-=" | "*=" | "/=" | "%=" | "&=" | "|=" | "^=" | "<<=" | ">>=" => {
                Some(Some(t.trim_end_matches('=').to_owned()))
            }
            _ => None,
        };
        if res.is_some() {
            self.pos += 1;
        }
        res
    }
    pub(super) fn peek_binop(&self) -> Option<(String, u8, u8)> {
        let Some(Tok::Sym(t)) = self.peek() else {
            return None;
        };
        let (l, r) = binop_bp(t)?;
        Some((t.clone(), l, r))
    }
}

pub(super) fn binop_bp(t: &str) -> Option<(u8, u8)> {
    Some(match t {
        "||" => (1, 2),
        "&&" => (3, 4),
        "==" | "!=" | "<" | "<=" | ">" | ">=" => (5, 6),
        "|" => (7, 8),
        "^" => (9, 10),
        "&" => (11, 12),
        "<<" | ">>" => (13, 14),
        "+" | "-" => (15, 16),
        "*" | "/" | "%" => (17, 18),
        _ => return None,
    })
}

pub(super) fn is_pure_bool_rhs(toks: &[Tok], start: usize, min_bp: u8, perm_mode: bool) -> bool {
    let (mut i, mut pd) = (start, 0usize);
    while i < toks.len() {
        match &toks[i] {
            Tok::Sym(s) => match s.as_str() {
                "(" => {
                    if i > start
                        && let Tok::Id(name) = &toks[i - 1]
                    {
                        let is_m = i >= start + 2 && toks[i - 2].is_sym(".");
                        let ok = if perm_mode {
                            matches!(name.as_str(), "len" | "is_empty")
                        } else {
                            matches!(
                                name.as_str(),
                                "len"
                                    | "wrapping_add"
                                    | "wrapping_sub"
                                    | "wrapping_mul"
                                    | "wrapping_neg"
                                    | "abs"
                                    | "min"
                                    | "max"
                                    | "count_ones"
                                    | "trailing_zeros"
                                    | "leading_zeros"
                            )
                        };
                        if !is_m || !ok {
                            return false;
                        }
                    }
                    pd += 1;
                }
                ")" if pd == 0 => break,
                ")" => pd -= 1,
                "[" | "/" | "%" | "<<" | ">>" | "=" | "+=" | "-=" | "*=" | "/=" | "%=" => {
                    return false;
                }
                "?" if perm_mode => return false,
                ";" | "," | "]" | "{" | "}" if pd == 0 => break,
                x if pd == 0 && binop_bp(x).is_some_and(|(l, _)| l < min_bp) => break,
                _ => {}
            },
            Tok::Id(k) => {
                if pd == 0 && k == "else" {
                    break;
                }
                if matches!(k.as_str(), "if" | "while" | "for" | "return" | "let")
                    || (perm_mode && matches!(k.as_str(), "loop" | "match"))
                {
                    return false;
                }
            }
            _ => {}
        }
        i += 1;
    }
    pd == 0 && i > start
}

pub(super) fn skip_attrs_and_vis(c: &mut Cur<'_>) {
    loop {
        if c.at_s("#") {
            c.skip_attr();
        } else if c.eat_k("pub") {
            if c.eat_s("(") {
                c.skip_bal("(", ")");
            }
        } else {
            break;
        }
    }
}

pub(super) fn parse_param_list(c: &mut Cur<'_>) -> Result<Vec<(Vec<String>, PTy)>, FrontendError> {
    let inner = c.collect_balanced("(", ")");
    let mut out = Vec::new();
    for chunk in split_top_level(&inner, ",") {
        if chunk.is_empty() {
            continue;
        }
        if let Some(colon) = find_top_level_sym(&chunk, ":") {
            let names = extract_pattern_names(&chunk[..colon]);
            let pnames = if names.is_empty() {
                vec!["_param".to_owned()]
            } else {
                names
            };
            out.push((pnames, analyze_type_tokens(&chunk[colon + 1..])));
        } else if chunk.iter().any(|t| t.is_kw("self")) {
            out.push((vec!["self".to_owned()], PTy::Opaque));
        }
    }
    Ok(out)
}

pub(super) fn analyze_type_tokens(toks: &[Tok]) -> PTy {
    analyze_type_tokens_at(toks, 0)
}

fn analyze_type_tokens_at(toks: &[Tok], depth: u16) -> PTy {
    if depth >= MAX_FE_NESTING_DEPTH {
        return PTy::Opaque;
    }
    let s = toks
        .iter()
        .position(|t| !matches!(t, Tok::Lifetime))
        .unwrap_or(toks.len());
    let t = &toks[s..];
    if t.is_empty() {
        return PTy::Opaque;
    }
    if t.len() == 2 && t[0].is_sym("(") && t[1].is_sym(")") {
        return PTy::Unit;
    }
    if t[0].is_sym("&") {
        let mut i = 1 + usize::from(matches!(t.get(1), Some(Tok::Lifetime)));
        let m = t.get(i).is_some_and(|x| x.is_kw("mut"));
        i += usize::from(m);
        let inner = &t[i..];
        if inner.first().is_some_and(|x| x.is_sym("["))
            && inner.last().is_some_and(|x| x.is_sym("]"))
        {
            return parse_slice_or_array(&inner[1..inner.len() - 1], m, depth + 1);
        }
        if let Some(Tok::Id(id)) = inner.first() {
            if id == "Vec" {
                return parse_vec_inner(inner, m, depth + 1);
            }
            if inner.len() == 1
                && let Some(e) = parse_scalar_name(id)
            {
                return PTy::Scalar(e);
            }
        }
        return PTy::Opaque;
    }
    if t[0].is_sym("[") && t.last().is_some_and(|x| x.is_sym("]")) {
        return parse_slice_or_array(&t[1..t.len() - 1], false, depth + 1);
    }
    if t[0].is_sym("(") && t.last().is_some_and(|x| x.is_sym(")")) {
        let elems = split_top_level(&t[1..t.len() - 1], ",")
            .into_iter()
            .filter(|p| !p.is_empty())
            .map(|p| match analyze_type_tokens_at(&p, depth + 1) {
                PTy::Scalar(e) => e,
                _ => ElemTy::I64,
            })
            .collect();
        return PTy::Tuple(elems);
    }
    if t.len() == 1
        && let Tok::Id(id) = &t[0]
    {
        if let Some(nz) = parse_nonzero_name(id) {
            return PTy::NonZero(nz);
        }
        if let Some(e) = parse_scalar_name(id) {
            return PTy::Scalar(e);
        }
    }
    if let Some(nz) = parse_nonzero_tokens(t) {
        return PTy::NonZero(nz);
    }
    if matches!(t.first(), Some(Tok::Id(id)) if id == "Vec") {
        return parse_vec_inner(t, true, depth + 1);
    }
    PTy::Opaque
}

pub(super) fn parse_nonzero_name(id: &str) -> Option<ElemTy> {
    Some(match id {
        "NonZeroU8" => ElemTy::U8,
        "NonZeroU16" => ElemTy::U16,
        "NonZeroU32" => ElemTy::U32,
        "NonZeroU64" | "NonZeroUsize" => ElemTy::U64,
        "NonZeroI8" => ElemTy::I8,
        "NonZeroI16" => ElemTy::I16,
        "NonZeroI32" => ElemTy::I32,
        "NonZeroI64" | "NonZeroIsize" => ElemTy::I64,
        _ => return None,
    })
}

fn parse_nonzero_tokens(t: &[Tok]) -> Option<ElemTy> {
    let p = t.iter().position(
        |x| matches!(x, Tok::Id(id) if id == "NonZero" || parse_nonzero_name(id).is_some()),
    )?;
    if let Tok::Id(id) = &t[p]
        && let Some(e) = parse_nonzero_name(id)
    {
        return Some(e);
    }
    if t.get(p + 1).is_some_and(|x| x.is_sym("<"))
        && let Some(Tok::Id(inner)) = t.get(p + 2)
    {
        return parse_scalar_name(inner);
    }
    None
}

fn parse_scalar_name(id: &str) -> Option<ElemTy> {
    match id {
        "char" => Some(ElemTy::U32),
        _ => ElemTy::from_rust_name(id),
    }
}

fn parse_slice_or_array(inner: &[Tok], m: bool, depth: u16) -> PTy {
    let (ty_s, len) = match find_top_level_sym(inner, ";") {
        Some(semi) => (
            &inner[..semi],
            match inner.get(semi + 1) {
                Some(Tok::Int(v, _)) => usize::try_from(*v).ok(),
                _ => None,
            },
        ),
        None => (inner, None),
    };
    let elem = match analyze_type_tokens_at(ty_s, depth) {
        PTy::Scalar(e) => e,
        _ => ElemTy::I64,
    };
    PTy::Buf(m, elem, len)
}

fn parse_vec_inner(toks: &[Tok], m: bool, depth: u16) -> PTy {
    let elem = toks
        .iter()
        .position(|t| t.is_sym("<"))
        .and_then(|lt| {
            match analyze_type_tokens_at(&toks[lt + 1..toks.len().saturating_sub(1)], depth) {
                PTy::Scalar(e) => Some(e),
                _ => None,
            }
        })
        .unwrap_or(ElemTy::I64);
    PTy::Buf(m, elem, None)
}

pub(super) fn extract_pattern_names(pat: &[Tok]) -> Vec<String> {
    let mut out = Vec::new();
    for (i, tok) in pat.iter().enumerate() {
        if let Tok::Id(id) = tok {
            if matches!(
                id.as_str(),
                "mut" | "ref" | "_" | "Some" | "None" | "Ok" | "Err"
            ) {
                continue;
            }
            if !matches!(pat.get(i + 1), Some(Tok::Sym(s)) if matches!(s.as_str(), "::" | "(" | "{" | ":"))
            {
                out.push(id.clone());
            }
        }
    }
    out
}

pub(super) fn split_top_level(toks: &[Tok], sep: &str) -> Vec<Vec<Tok>> {
    split_top_level_limit(toks, sep, usize::MAX)
}

pub(super) fn split_top_level_limit(toks: &[Tok], sep: &str, max_splits: usize) -> Vec<Vec<Tok>> {
    let (mut res, mut cur, mut d, mut ang) = (Vec::new(), Vec::new(), 0usize, 0usize);
    for t in toks {
        if res.len() < max_splits && d == 0 && ang == 0 && t.is_sym(sep) {
            res.push(std::mem::take(&mut cur));
            continue;
        }
        if let Tok::Sym(s) = t {
            match s.as_str() {
                "(" | "[" | "{" => d += 1,
                ")" | "]" | "}" => d = d.saturating_sub(1),
                "<" if d == 0 => ang += 1,
                ">" if d == 0 => ang = ang.saturating_sub(1),
                ">>" if d == 0 => ang = ang.saturating_sub(2),
                _ => {}
            }
        }
        cur.push(t.clone());
    }
    res.push(cur);
    res
}

pub(super) fn find_top_level_sym(toks: &[Tok], sym: &str) -> Option<usize> {
    let mut d = 0usize;
    for (i, t) in toks.iter().enumerate() {
        if d == 0 && t.is_sym(sym) {
            return Some(i);
        }
        if let Tok::Sym(s) = t {
            if matches!(s.as_str(), "(" | "[" | "{") {
                d += 1;
            } else if matches!(s.as_str(), ")" | "]" | "}") {
                d = d.saturating_sub(1);
            }
        }
    }
    None
}

pub(super) fn find_stmt_assign(toks: &[Tok], start: usize) -> Option<usize> {
    let mut d = 0usize;
    for (i, t) in toks.iter().enumerate().skip(start) {
        if let Tok::Sym(s) = t {
            if d == 0 {
                if s == ";" {
                    return None;
                }
                if matches!(
                    s.as_str(),
                    "=" | "+=" | "-=" | "*=" | "/=" | "%=" | "&=" | "|=" | "^=" | "<<=" | ">>="
                ) {
                    return Some(i);
                }
            }
            if matches!(s.as_str(), "(" | "[" | "{") {
                d += 1;
            } else if matches!(s.as_str(), ")" | "]" | "}") {
                if d == 0 {
                    return None;
                }
                d -= 1;
            }
        }
    }
    None
}

pub(super) fn split_top_level_range(toks: &[Tok]) -> Option<(Vec<Tok>, Vec<Tok>, bool)> {
    let mut d = 0usize;
    for (i, t) in toks.iter().enumerate() {
        if let Tok::Sym(s) = t {
            if d == 0 && (s == ".." || s == "..=") {
                return Some((toks[..i].to_vec(), toks[i + 1..].to_vec(), s == "..="));
            }
            if matches!(s.as_str(), "(" | "[" | "{") {
                d += 1;
            } else if matches!(s.as_str(), ")" | "]" | "}") {
                d = d.saturating_sub(1);
            }
        }
    }
    None
}

pub(super) fn try_parse_int_pat(c: &mut Cur<'_>) -> Option<(i64, Option<i64>, bool)> {
    let lit = |cur: &mut Cur<'_>| -> Option<i64> {
        let neg = cur.eat_s("-");
        match cur.peek().cloned() {
            Some(Tok::Int(v, _)) => {
                cur.pos += 1;
                Some(if neg { v.wrapping_neg() } else { v })
            }
            Some(Tok::Id(id)) if id == "true" || id == "false" => {
                cur.pos += 1;
                Some(i64::from(id == "true"))
            }
            _ => None,
        }
    };
    let lo = lit(c)?;
    if c.eat_s("..=") {
        let hi = lit(c)?;
        return (c.pos == c.toks.len()).then_some((lo, Some(hi), true));
    }
    if c.eat_s("..") {
        let hi = lit(c)?;
        return (c.pos == c.toks.len()).then_some((lo, Some(hi), false));
    }
    (c.pos == c.toks.len()).then_some((lo, None, true))
}

pub(super) fn lex_source(src: &str, strict: bool) -> Result<Vec<Tok>, FrontendError> {
    let (mut toks, b, mut i) = (Vec::new(), src.as_bytes(), 0usize);
    let multi = [
        "<<=", ">>=", "..=", "=>", "->", "::", "..", "==", "!=", "<=", ">=", "&&", "||", "<<",
        ">>", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=",
    ];
    while i < b.len() {
        if b[i].is_ascii_whitespace() {
            i += 1;
        } else if b[i..].starts_with(b"//") {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
        } else if b[i..].starts_with(b"/*") {
            let mut depth = 1usize;
            i += 2;
            while i < b.len() && depth > 0 {
                if !strict && b[i..].starts_with(b"/*") {
                    depth += 1;
                    i += 2;
                } else if b[i..].starts_with(b"*/") {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
        } else if !strict && (b[i] == b'r' || b[i] == b'b') && is_raw_str_start(b, i) {
            i = skip_raw_str(b, i);
            toks.push(Tok::Str);
        } else if !strict && b[i] == b'b' && b.get(i + 1) == Some(&b'"') {
            i = shared::skip_quoted_str(b, i + 2);
            toks.push(Tok::Str);
        } else if !strict && b[i] == b'"' {
            i = shared::skip_quoted_str(b, i + 1);
            toks.push(Tok::Str);
        } else if let Some((next_i, tok)) =
            super::strict_helpers::lex_quote_or_byte_lit(src, b, i, strict)?
        {
            i = next_i;
            toks.push(tok);
        } else if !strict
            && b[i..].starts_with(b"r#")
            && b.get(i + 2)
                .is_some_and(|c| c.is_ascii_alphabetic() || *c == b'_')
        {
            i += 2;
            let s = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            toks.push(Tok::Id(src[s..i].to_owned()));
        } else if b[i].is_ascii_alphabetic() || b[i] == b'_' {
            let s = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            toks.push(Tok::Id(src[s..i].to_owned()));
        } else if b[i].is_ascii_digit() {
            let (next_i, tok) = lex_number(src, b, i, strict)?;
            i = next_i;
            toks.push(tok);
        } else if let Some(m) = multi.iter().find(|&&op| b[i..].starts_with(op.as_bytes())) {
            toks.push(Tok::Sym((*m).to_owned()));
            i += m.len();
        } else {
            let ch = src[i..].chars().next().unwrap();
            toks.push(Tok::Sym(src[i..i + ch.len_utf8()].to_owned()));
            i += ch.len_utf8();
        }
    }
    Ok(toks)
}

fn is_raw_str_start(b: &[u8], mut i: usize) -> bool {
    i += usize::from(b.get(i) == Some(&b'b'));
    if b.get(i) != Some(&b'r') {
        return false;
    }
    i += 1;
    while b.get(i) == Some(&b'#') {
        i += 1;
    }
    b.get(i) == Some(&b'"')
}

fn skip_raw_str(b: &[u8], mut i: usize) -> usize {
    i += usize::from(b.get(i) == Some(&b'b')) + 1;
    let mut hashes = 0usize;
    while b.get(i) == Some(&b'#') {
        hashes += 1;
        i += 1;
    }
    i += usize::from(b.get(i) == Some(&b'"'));
    while i < b.len() {
        if b[i] == b'"' && (0..hashes).all(|h| b.get(i + 1 + h) == Some(&b'#')) {
            return i + 1 + hashes;
        }
        i += 1;
    }
    b.len()
}

fn is_dec_sig(bytes: &[u8]) -> bool {
    !bytes.is_empty() && bytes.iter().all(|c| c.is_ascii_digit() || *c == b'_' || *c == b'.')
}

fn lex_number(
    src: &str,
    b: &[u8],
    mut i: usize,
    strict: bool,
) -> Result<(usize, Tok), FrontendError> {
    let s = i;
    while i < b.len() {
        let ch = b[i];
        if ch.is_ascii_alphanumeric()
            || ch == b'_'
            || (ch == b'.' && b.get(i + 1).is_some_and(u8::is_ascii_digit))
        {
            i += 1;
        } else if (ch == b'+' || ch == b'-')
            && i > s
            && matches!(b[i - 1], b'e' | b'E')
            && is_dec_sig(&b[s..i - 1])
            && b.get(i + 1).is_some_and(|c| c.is_ascii_digit() || *c == b'_')
        {
            i += 1;
        } else {
            break;
        }
    }
    let raw = &src[s..i];
    let is_hex = raw.starts_with("0x") || raw.starts_with("0X");
    let is_f64 = !is_hex && raw.ends_with("f64");
    let is_f32 = !is_hex && raw.ends_with("f32");
    let has_exp = raw
        .find(['e', 'E'])
        .is_some_and(|p| is_dec_sig(&raw.as_bytes()[..p]));
    if raw.contains('.') || is_f32 || is_f64 || has_exp {
        let clean = raw
            .trim_end_matches("f32")
            .trim_end_matches("f64")
            .replace('_', "");
        if is_f64 {
            let f = match clean.parse::<f64>() {
                Ok(v) => v,
                Err(_) if strict => return Err(FrontendError::new("bad f64")),
                Err(_) => 0.0,
            };
            return Ok((i, Tok::F64(f.to_bits())));
        }
        let f = match clean.parse::<f32>() {
            Ok(v) => v,
            Err(_) if strict => return Err(FrontendError::new("bad f32")),
            Err(_) => 0.0,
        };
        return Ok((i, Tok::F32(f.to_bits())));
    }
    for suf in [
        "usize", "isize", "u64", "i64", "u32", "i32", "u16", "i16", "u8", "i8",
    ] {
        if let Some(num) = raw.strip_suffix(suf).filter(|n| !n.is_empty()) {
            let v = match parse_i64_lit(num) {
                Some(v) => v,
                None if strict => return Err(FrontendError::new("bad int")),
                None => 0,
            };
            return Ok((i, Tok::Int(v, ElemTy::from_rust_name(suf))));
        }
    }
    for suf in ["u128", "i128"] {
        if let Some(num) = raw.strip_suffix(suf).filter(|n| !n.is_empty()) {
            if strict {
                return Err(FrontendError::new("unsupported 128-bit int"));
            }
            let clean = num.replace('_', "");
            let v = crate::fe::parse_u128_lit(&clean).map_or(0, |u| u as i64);
            return Ok((i, Tok::Int(v, None)));
        }
    }
    let v = match parse_i64_lit(raw) {
        Some(v) => v,
        None if strict => return Err(FrontendError::new("bad int")),
        None => 0,
    };
    Ok((i, Tok::Int(v, None)))
}

pub(super) fn peek_repr_c(p: &Cur<'_>) -> bool {
    let mut i = p.pos;
    while p.toks.get(i).is_some_and(|t| t.is_sym("#")) {
        i += 1;
        if p.toks.get(i).is_some_and(|t| t.is_sym("[")) {
            let (mut d, mut has_repr, mut has_c) = (0usize, false, false);
            while let Some(tok) = p.toks.get(i) {
                match tok {
                    Tok::Sym(s) if s == "[" => d += 1,
                    Tok::Sym(s) if s == "]" => {
                        d -= 1;
                        i += 1;
                        if d == 0 {
                            break;
                        }
                        continue;
                    }
                    Tok::Id(id) if id == "repr" => has_repr = true,
                    Tok::Id(id) if id == "C" => has_c = true,
                    _ => {}
                }
                i += 1;
            }
            if has_repr && has_c {
                return true;
            }
        }
    }
    false
}

fn tok_to_ty_str(tok: &Tok) -> String {
    match tok {
        Tok::Id(s) | Tok::Sym(s) => s.clone(),
        Tok::Int(v, _) => v.to_string(),
        Tok::F32(_) => "f32".to_owned(),
        Tok::F64(_) => "f64".to_owned(),
        Tok::Str => "\"\"".to_owned(),
        Tok::Lifetime => "'a".to_owned(),
    }
}

pub(super) fn parse_struct_decl(
    p: &mut Cur<'_>,
    is_repr_c: bool,
    flat_env: &mut FlatStructEnv,
) -> Result<(), FrontendError> {
    let _ = p.eat_k("struct");
    let sname = p.id()?;
    let has_generics = p.eat_s("<");
    if has_generics {
        p.skip_angles();
    }
    if !p.at_s("{") {
        p.skip_to_semi();
        flat_env.register_struct(sname, is_repr_c, has_generics, false, &[]);
        return Ok(());
    }
    p.req_s("{")?;
    let mut raw_fields = Vec::new();
    while !p.at_s("}") && p.pos < p.toks.len() {
        skip_attrs_and_vis(p);
        if p.at_s("}") {
            break;
        }
        let fname = p.id()?;
        p.req_s(":")?;
        let mut ty_parts = Vec::new();
        let (mut ang, mut par, mut brk) = (0usize, 0usize, 0usize);
        while let Some(tok) = p.peek() {
            if ang == 0 && par == 0 && brk == 0 && (tok.is_sym(",") || tok.is_sym("}")) {
                break;
            }
            match tok {
                Tok::Sym(s) if s == "<" => ang += 1,
                Tok::Sym(s) if s == ">" => ang = ang.saturating_sub(1),
                Tok::Sym(s) if s == "(" => par += 1,
                Tok::Sym(s) if s == ")" => par = par.saturating_sub(1),
                Tok::Sym(s) if s == "[" => brk += 1,
                Tok::Sym(s) if s == "]" => brk = brk.saturating_sub(1),
                _ => {}
            }
            ty_parts.push(tok_to_ty_str(tok));
            p.pos += 1;
        }
        raw_fields.push((fname, ty_parts));
        if !p.eat_s(",") {
            break;
        }
    }
    p.req_s("}")?;
    flat_env.register_struct(sname, is_repr_c, has_generics, true, &raw_fields);
    Ok(())
}

pub(super) fn parse_strict_ty(
    p: &mut Cur<'_>,
    flat_env: &FlatStructEnv,
) -> Result<TyAst, FrontendError> {
    if let Some(Tok::Id(name)) = p.peek().cloned()
        && ElemTy::from_rust_name(&name).is_none()
    {
        if flat_env.is_rejected(&name) {
            return Err(FrontendError::new(format!(
                "non-flat struct `{name}` rejected"
            )));
        }
        if flat_env.get(&name).is_some() {
            p.pos += 1;
            return Ok(TyAst::Struct(name));
        }
    }
    p.strict_ty()
}

fn eval_strict_const_atom(
    p: &mut Cur<'_>,
    consts: &std::collections::BTreeMap<String, (i64, ElemTy)>,
) -> Result<i64, FrontendError> {
    if p.eat_s("-") {
        return Ok(eval_strict_const_atom(p, consts)?.wrapping_neg());
    }
    if p.eat_s("!") {
        return Ok(!eval_strict_const_atom(p, consts)?);
    }
    if p.eat_s("(") {
        let v = eval_strict_const_expr(p, consts, 0)?;
        p.req_s(")")?;
        return Ok(v);
    }
    match p.peek().cloned() {
        Some(Tok::Int(x, _)) => {
            p.pos += 1;
            Ok(x)
        }
        Some(Tok::Id(id)) => {
            p.pos += 1;
            Ok(consts.get(&id).map_or(0, |c| c.0))
        }
        _ => Err(p.err("expected const int")),
    }
}

fn eval_strict_const_expr(
    p: &mut Cur<'_>,
    consts: &std::collections::BTreeMap<String, (i64, ElemTy)>,
    min_bp: u8,
) -> Result<i64, FrontendError> {
    let mut lhs = eval_strict_const_atom(p, consts)?;
    loop {
        if p.eat_k("as") {
            let _ = p.read_cast_type();
            continue;
        }
        let Some((op, l_bp, r_bp)) = p.peek_binop() else {
            break;
        };
        if l_bp < min_bp {
            break;
        }
        p.pos += 1;
        let rhs = eval_strict_const_expr(p, consts, r_bp)?;
        lhs = match op.as_str() {
            "+" => lhs.wrapping_add(rhs),
            "-" => lhs.wrapping_sub(rhs),
            "*" => lhs.wrapping_mul(rhs),
            "/" => if rhs != 0 { lhs.wrapping_div(rhs) } else { return Err(p.err("const div by zero")); },
            "%" => if rhs != 0 { lhs.wrapping_rem(rhs) } else { return Err(p.err("const rem by zero")); },
            "&" => lhs & rhs,
            "|" => lhs | rhs,
            "^" => lhs ^ rhs,
            "<<" => lhs.wrapping_shl(rhs as u32),
            ">>" => lhs.wrapping_shr(rhs as u32),
            _ => return Err(p.err("unsupported const binop")),
        };
    }
    Ok(lhs)
}

pub(super) fn parse_const_decl(
    p: &mut Cur<'_>,
    consts: &mut std::collections::BTreeMap<String, (i64, ElemTy)>,
) -> Result<(), FrontendError> {
    let cn = p.id()?;
    p.req_s(":")?;
    let ty = p.scalar_ty().unwrap_or(ElemTy::I64);
    p.req_s("=")?;
    let v = eval_strict_const_expr(p, consts, 0)?;
    p.req_s(";")?;
    consts.insert(cn, (v, ty));
    Ok(())
}

pub(super) fn parse_fn_decl(
    p: &mut Cur<'_>,
    flat_env: &FlatStructEnv,
) -> Result<(String, Vec<(String, TyAst)>, TyAst, Vec<Tok>), FrontendError> {
    let fname = p.id()?;
    super::strict_helpers::skip_lifetime_generics(p)?;
    p.req_s("(")?;
    let mut params = Vec::new();
    while !p.at_s(")") {
        let _ = p.eat_k("mut");
        let pn = p.id()?;
        p.req_s(":")?;
        params.push((pn, parse_strict_ty(p, flat_env)?));
        if !p.eat_s(",") {
            break;
        }
    }
    p.req_s(")")?;
    let ret = if p.eat_s("->") {
        parse_strict_ty(p, flat_env)?
    } else {
        TyAst::Unit
    };
    let body = p.block()?;
    Ok((fname, params, ret, body))
}

pub(super) fn check_flat_sysv_caps(
    flat_env: &FlatStructEnv,
    params: &[(String, TyAst)],
    ret: &TyAst,
) -> Result<(), FrontendError> {
    if !params.iter().any(|(_, pt)| matches!(pt, TyAst::Struct(_)))
        && !matches!(ret, TyAst::Struct(_))
    {
        return Ok(());
    }
    let cap_params = params
        .iter()
        .map(|(_, pt)| match pt {
            TyAst::Scalar(ty) => Ok(FlatParamKind::Scalar(*ty)),
            TyAst::RefBuf(_, _, len) => Ok(FlatParamKind::Buf { static_len: *len }),
            TyAst::Struct(sname) => Ok(FlatParamKind::FlatStruct(sname.clone())),
            TyAst::Tuple(_) | TyAst::Unit => Err(FrontendError::new("unsupported param type")),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let _ = flat_env.check_sysv_caps(&cap_params)?;
    Ok(())
}
