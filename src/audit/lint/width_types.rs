//! Bit-width shape types, module-level width tables, and Rust type parser.

use std::collections::BTreeMap;

use crate::audit::scanner::{
    LexTok, ModuleScan, ScannedFn, TokKind, find_top_sym, id_at, is_id, is_sym, lex_rust,
    skip_pair, skip_stmt,
};

/// Inferred bit-width shape of a Rust expression or binding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ExprShape {
    Unknown,
    Scalar(Option<u32>),
    Array(Box<ExprShape>),
    Tuple(Vec<ExprShape>),
    Struct(String),
}

impl ExprShape {
    pub(crate) fn scalar_width(&self) -> Option<u32> {
        match self {
            Self::Scalar(w) => *w,
            Self::Unknown | Self::Array(_) | Self::Tuple(_) | Self::Struct(_) => None,
        }
    }

    pub(crate) fn elem_shape(&self) -> Self {
        match self {
            Self::Array(inner) => (**inner).clone(),
            Self::Scalar(w) => Self::Scalar(*w),
            Self::Unknown | Self::Tuple(_) | Self::Struct(_) => Self::Unknown,
        }
    }

    pub(crate) fn is_concrete(&self) -> bool {
        match self {
            Self::Unknown => false,
            Self::Scalar(w) => w.is_some(),
            Self::Array(inner) => inner.is_concrete(),
            Self::Tuple(elems) => elems.iter().any(Self::is_concrete),
            Self::Struct(_) => true,
        }
    }

    pub(crate) fn merge_prefer_lhs(&self, rhs: &Self) -> Self {
        match (self, rhs) {
            (Self::Tuple(a), Self::Tuple(b)) if a.len() == b.len() => Self::Tuple(
                a.iter()
                    .zip(b.iter())
                    .map(|(x, y)| x.merge_prefer_lhs(y))
                    .collect(),
            ),
            (Self::Array(a), Self::Array(b)) => Self::Array(Box::new(a.merge_prefer_lhs(b))),
            (lhs, rhs) => {
                if lhs.is_concrete() {
                    lhs.clone()
                } else {
                    rhs.clone()
                }
            }
        }
    }

    pub(crate) fn combine_arith(&self, other: &Self) -> Self {
        match (self.scalar_width(), other.scalar_width()) {
            (Some(a), Some(b)) => Self::Scalar(Some(a.max(b))),
            (Some(a), None) | (None, Some(a)) => Self::Scalar(Some(a)),
            (None, None) => Self::Unknown,
        }
    }
}

/// Module-level struct field, constant, and function return bit-width tables.
#[derive(Clone, Debug, Default)]
pub(crate) struct WidthGlobals {
    pub(crate) fields: BTreeMap<String, Option<ExprShape>>,
    pub(crate) struct_fields: BTreeMap<String, BTreeMap<String, ExprShape>>,
    pub(crate) consts: BTreeMap<String, ExprShape>,
    pub(crate) fn_rets: BTreeMap<String, Option<ExprShape>>,
}

impl WidthGlobals {
    /// Builds module-level width tables from a scanned module.
    pub(crate) fn from_scan(scan: &ModuleScan) -> Self {
        let mut globals = Self::default();
        for st in &scan.structs {
            globals.struct_fields.entry(st.name.clone()).or_default();
        }
        let mut parsed_fields = Vec::new();
        for st in &scan.structs {
            for (fname, fty) in &st.fields {
                let ftoks = lex_rust(fty);
                let shape = parse_type_shape(&ftoks, 0, ftoks.len(), &globals);
                if shape.is_concrete() {
                    parsed_fields.push((st.name.clone(), fname.clone(), shape));
                }
            }
        }
        for (sname, fname, shape) in parsed_fields {
            globals
                .struct_fields
                .entry(sname)
                .or_default()
                .insert(fname.clone(), shape.clone());
            insert_agreed(&mut globals.fields, fname, shape);
        }
        for func in &scan.fns {
            let (rs, re) = func.ret_range;
            let s = if rs < re && is_sym(&scan.toks, rs, "->") {
                rs + 1
            } else {
                rs
            };
            let ret_shape = parse_type_shape(&scan.toks, s, re.min(scan.toks.len()), &globals);
            if ret_shape.is_concrete() {
                globals
                    .fn_rets
                    .insert(func.full_name.clone(), Some(ret_shape.clone()));
                insert_agreed(&mut globals.fn_rets, func.short_name.clone(), ret_shape);
            } else {
                globals.fn_rets.insert(func.short_name.clone(), None);
            }
        }
        collect_module_consts(&scan.toks, &scan.fns, &mut globals);
        globals
    }
}

fn insert_agreed(map: &mut BTreeMap<String, Option<ExprShape>>, key: String, shape: ExprShape) {
    map.entry(key)
        .and_modify(|slot| {
            if let Some(prev) = slot
                && *prev != shape
            {
                *slot = None;
            }
        })
        .or_insert(Some(shape));
}

fn collect_module_consts(toks: &[LexTok], fns: &[ScannedFn], globals: &mut WidthGlobals) {
    let mut fn_spans: Vec<(usize, usize)> = fns.iter().map(|f| f.body_range).collect();
    fn_spans.sort_unstable();
    let (mut i, n) = (0usize, toks.len());
    while i < n {
        if let Some((_, be)) = fn_spans.iter().find(|&&(s, e)| i >= s && i < e) {
            i = *be;
            continue;
        }
        if is_id(toks, i, "const") || is_id(toks, i, "static") {
            let mut ni = i + 1;
            if is_id(toks, ni, "mut") {
                ni += 1;
            }
            if let Some(name) = id_at(toks, ni)
                && is_sym(toks, ni + 1, ":")
            {
                let se = skip_stmt(toks, i, n);
                let eq = find_top_sym(toks, ni + 2, se, "=").unwrap_or(se);
                let shape = parse_type_shape(toks, ni + 2, eq, globals);
                if shape.is_concrete() {
                    globals.consts.insert(name.to_owned(), shape);
                }
                i = (se + 1).min(n);
                continue;
            }
        }
        i += 1;
    }
}

/// Maps an integer, atomic, or nonzero primitive type identifier to its bit width.
pub(crate) fn parse_int_ty_width(ty: &str) -> Option<u32> {
    let leaf = ty.rsplit("::").next().unwrap_or(ty);
    match leaf {
        "u128" | "i128" | "NonZeroU128" | "NonZeroI128" | "AtomicU128" | "AtomicI128" => Some(128),
        "u64" | "i64" | "usize" | "isize" | "NonZeroU64" | "NonZeroI64" | "NonZeroUsize"
        | "NonZeroIsize" | "AtomicU64" | "AtomicI64" | "AtomicUsize" | "AtomicIsize" => Some(64),
        "u32" | "i32" | "NonZeroU32" | "NonZeroI32" | "AtomicU32" | "AtomicI32" => Some(32),
        "u16" | "i16" | "NonZeroU16" | "NonZeroI16" | "AtomicU16" | "AtomicI16" => Some(16),
        "u8" | "i8" | "NonZeroU8" | "NonZeroI8" | "AtomicU8" | "AtomicI8" => Some(8),
        "bool" => Some(1),
        _ => None,
    }
}

#[derive(Default)]
pub(crate) struct DelimDepth {
    paren: usize,
    brk: usize,
    brace: usize,
    ang: usize,
}

impl DelimDepth {
    pub(crate) fn is_top(&self) -> bool {
        self.paren == 0 && self.brk == 0 && self.brace == 0 && self.ang == 0
    }

    pub(crate) fn step(&mut self, tok: &LexTok, track_angles: bool) {
        match &tok.kind {
            TokKind::Sym("(") => self.paren += 1,
            TokKind::Sym(")") => self.paren = self.paren.saturating_sub(1),
            TokKind::Sym("[") => self.brk += 1,
            TokKind::Sym("]") => self.brk = self.brk.saturating_sub(1),
            TokKind::Sym("{") => self.brace += 1,
            TokKind::Sym("}") => self.brace = self.brace.saturating_sub(1),
            TokKind::Sym("<") if track_angles => self.ang += 1,
            TokKind::Sym(">") if track_angles => self.ang = self.ang.saturating_sub(1),
            TokKind::Sym(">>") if track_angles => self.ang = self.ang.saturating_sub(2),
            _ => {}
        }
    }
}

pub(crate) fn split_top_level(
    toks: &[LexTok],
    s: usize,
    e: usize,
    sep: &str,
    track_angles: bool,
) -> Vec<(usize, usize)> {
    let mut parts = Vec::new();
    let mut cur = s;
    let mut depth = DelimDepth::default();
    for i in s..e {
        let was_top = depth.is_top();
        depth.step(&toks[i], track_angles);
        if was_top && is_sym(toks, i, sep) {
            parts.push((cur, i));
            cur = i + 1;
        }
    }
    if cur < e {
        parts.push((cur, e));
    }
    parts
}

pub(crate) fn find_matching_angle(toks: &[LexTok], open: usize, e: usize) -> usize {
    let mut depth = 0isize;
    for i in open..e {
        match &toks[i].kind {
            TokKind::Sym("<") => depth += 1,
            TokKind::Sym(">") => {
                depth -= 1;
                if depth <= 0 {
                    return i + 1;
                }
            }
            TokKind::Sym(">>") => {
                depth -= 2;
                if depth <= 0 {
                    return i + 1;
                }
            }
            _ => {}
        }
    }
    e
}

pub(crate) fn parse_type_shape(
    toks: &[LexTok],
    mut s: usize,
    e: usize,
    globals: &WidthGlobals,
) -> ExprShape {
    while s < e {
        if is_sym(toks, s, "&") || is_sym(toks, s, "*") {
            s += 1;
        } else if is_sym(toks, s, "'") {
            s = (s + 2).min(e);
        } else if is_id(toks, s, "mut") || is_id(toks, s, "const") {
            s += 1;
        } else {
            break;
        }
    }
    if s >= e {
        return ExprShape::Unknown;
    }
    if is_sym(toks, s, "(") && skip_pair(toks, s, "(", ")") == e {
        let parts = split_top_level(toks, s + 1, e - 1, ",", true);
        let has_comma = parts.len() > 1 || (s + 1..e - 1).any(|i| is_sym(toks, i, ","));
        if !has_comma {
            return parse_type_shape(toks, s + 1, e - 1, globals);
        }
        return ExprShape::Tuple(
            parts
                .into_iter()
                .map(|(ps, pe)| parse_type_shape(toks, ps, pe, globals))
                .collect(),
        );
    }
    if is_sym(toks, s, "[") && skip_pair(toks, s, "[", "]") == e {
        let elem_end = split_top_level(toks, s + 1, e - 1, ";", true)
            .into_iter()
            .next()
            .map_or(e - 1, |(_, pe)| pe);
        return ExprShape::Array(Box::new(parse_type_shape(toks, s + 1, elem_end, globals)));
    }
    if let Some(id) = id_at(toks, s) {
        if is_sym(toks, s + 1, "<") {
            let ang_end = find_matching_angle(toks, s + 1, e);
            let (is, ie) = (s + 2, ang_end.saturating_sub(1));
            return match id {
                "Vec" => ExprShape::Array(Box::new(parse_type_shape(toks, is, ie, globals))),
                "Box" => match parse_type_shape(toks, is, ie, globals) {
                    arr @ ExprShape::Array(_) => arr,
                    st @ ExprShape::Struct(_) => st,
                    _ => ExprShape::Unknown,
                },
                "Option" | "Wrapping" | "Saturating" | "Cell" | "UnsafeCell" | "NonZero" => {
                    parse_type_shape(toks, is, ie, globals)
                }
                "Result" => {
                    let fe = split_top_level(toks, is, ie, ",", true)
                        .into_iter()
                        .next()
                        .map_or(ie, |(_, pe)| pe);
                    parse_type_shape(toks, is, fe, globals)
                }
                _ if globals.struct_fields.contains_key(id) => ExprShape::Struct(id.to_owned()),
                _ => ExprShape::Unknown,
            };
        }
        if is_sym(toks, s + 1, "::") {
            let (mut cur, mut last) = (s, id);
            while cur + 2 < e && is_sym(toks, cur + 1, "::") {
                if let Some(nxt) = id_at(toks, cur + 2) {
                    last = nxt;
                    cur += 2;
                    if is_sym(toks, cur + 1, "<") {
                        return parse_type_shape(toks, cur, e, globals);
                    }
                } else {
                    break;
                }
            }
            if let Some(w) = parse_int_ty_width(last) {
                return ExprShape::Scalar(Some(w));
            }
            if globals.struct_fields.contains_key(last) {
                return ExprShape::Struct(last.to_owned());
            }
        }
        if let Some(w) = parse_int_ty_width(id) {
            return ExprShape::Scalar(Some(w));
        }
        if globals.struct_fields.contains_key(id) {
            return ExprShape::Struct(id.to_owned());
        }
    }
    ExprShape::Unknown
}
