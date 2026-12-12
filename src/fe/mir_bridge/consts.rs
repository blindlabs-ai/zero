//! Sound module-level `const` scalar extraction and bounded pure evaluation for MIR text.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use super::lower::const_table::{elem_byte_size, encode_le_scalar};
use super::parse::{parse_one_mir_fn_with_consts, record_file_alloc, skip_braced_block};
use super::parse_place::{
    parse_mir_const_with_consts, parse_mir_ty, parse_str_ptr_allocs, parse_trailing_allocs,
};
use super::{MirBinOp, MirFn, MirOperand, MirPlace, MirProj, MirRvalue, MirStmt, MirTerm, MirTy};
use crate::ir::ElemTy;

const MAX_CONST_EVAL_STEPS: usize = 512;
const MAX_CONST_EVAL_DEPTH: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConstKind {
    Scalar(ElemTy),
    Table(ElemTy, Option<usize>),
    RangeInclusive(ElemTy),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum ConstResolved {
    Scalar(i64, ElemTy),
    Table(ElemTy, usize, Vec<u8>),
    RangeInclusive(i128, i128, ElemTy),
}

#[derive(Clone, Debug)]
enum ConstDef {
    Inline(ConstKind, String),
    Block(ConstKind, usize, usize),
}

#[derive(Clone, Debug)]
enum ConstVal {
    Scalar(i128, ElemTy),
    Tuple(Vec<ConstVal>),
    Table(ElemTy, usize, Vec<u8>),
    Unit,
}

pub(super) struct MirConstEnv<'a> {
    lines: Vec<&'a str>,
    defs: BTreeMap<String, Vec<ConstDef>>,
    exact_counts: BTreeMap<String, usize>,
    by_leaf: BTreeMap<String, Vec<String>>,
    leaf_counts: BTreeMap<String, usize>,
    static_allocs: BTreeMap<String, Option<usize>>,
    allocs: BTreeMap<usize, Option<Vec<u8>>>,
    str_ptr_allocs: BTreeMap<usize, Option<(usize, usize)>>,
    fn_names: BTreeSet<String>,
    fn_suffixes: BTreeSet<String>,
    memo: RefCell<BTreeMap<String, Option<ConstResolved>>>,
    visiting: RefCell<BTreeSet<String>>,
}

impl<'a> MirConstEnv<'a> {
    pub(super) fn from_mir_text(text: &'a str) -> Self {
        let lines: Vec<&str> = text.lines().collect();
        let (mut defs, mut exact_counts) =
            (BTreeMap::<String, Vec<ConstDef>>::new(), BTreeMap::new());
        let (mut by_leaf, mut leaf_counts) =
            (BTreeMap::<String, Vec<String>>::new(), BTreeMap::new());
        let (mut static_allocs, mut allocs) =
            (BTreeMap::<String, Option<usize>>::new(), BTreeMap::new());
        let mut str_ptr_allocs = BTreeMap::<usize, Option<(usize, usize)>>::new();
        let (mut fn_names, mut fn_suffixes) = (BTreeSet::new(), BTreeSet::new());
        let (mut i, mut skip_ctfe) = (0usize, false);
        while i < lines.len() {
            let line = lines[i];
            let trimmed = line.trim();
            if trimmed == "// MIR FOR CTFE" {
                skip_ctfe = true;
                i += 1;
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("fn ") {
                if !skip_ctfe && let Some(open) = rest.find('(') {
                    let fname = rest[..open].trim();
                    if !fname.is_empty() {
                        fn_names.insert(fname.to_owned());
                        let suf = fname.rsplit("::").next().unwrap_or(fname);
                        fn_suffixes.insert(suf.to_owned());
                    }
                }
                skip_ctfe = false;
                i += 1;
                continue;
            }
            if line.trim_start().starts_with("alloc") {
                skip_ctfe = false;
                let mut tmp = BTreeMap::new();
                let end = parse_trailing_allocs(&lines, i, &mut tmp).max(i + 1);
                for hdr in &lines[i..end] {
                    if let Some((id_s, meta)) = hdr
                        .trim_start()
                        .strip_prefix("alloc")
                        .and_then(|r| r.split_once('('))
                        && let Ok(aid) = id_s.trim().parse::<usize>()
                        && let Some(sn) = meta
                            .split("static:")
                            .nth(1)
                            .and_then(|s| s.split([',', ')']).next())
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                    {
                        static_allocs
                            .entry(sn.to_owned())
                            .and_modify(|cur| {
                                if *cur != Some(aid) {
                                    *cur = None;
                                }
                            })
                            .or_insert(Some(aid));
                    }
                }
                for (k, bytes) in tmp {
                    record_file_alloc(&mut allocs, k, &bytes);
                }
                parse_str_ptr_allocs(&lines[i..end], &mut str_ptr_allocs);
                i = end;
                continue;
            }
            let Some((lhs, rhs_raw)) = line
                .strip_prefix("const ")
                .and_then(|r| r.split_once(" = "))
            else {
                if !trimmed.is_empty() && !trimmed.starts_with("//") {
                    skip_ctfe = false;
                }
                i += 1;
                continue;
            };
            skip_ctfe = false;
            let rhs = rhs_raw.trim();
            let is_block = rhs == "{";
            let next_i = if is_block {
                skip_braced_block(&lines, i)
            } else {
                i + 1
            };
            if let Some((name_raw, ty_s)) = lhs.rsplit_once(": ") {
                let name = name_raw.trim();
                if is_clean_const_path(name) {
                    let leaf = last_const_segment(name).to_owned();
                    *leaf_counts.entry(leaf.clone()).or_insert(0) += 1;
                    *exact_counts.entry(name.to_owned()).or_insert(0) += 1;
                    if let Some(kind) = parse_const_kind(ty_s.trim()) {
                        let def = if is_block {
                            Some(ConstDef::Block(kind, i, next_i))
                        } else {
                            rhs.strip_suffix(';')
                                .map(|b| ConstDef::Inline(kind, b.trim().to_owned()))
                        };
                        if let Some(def) = def {
                            let list = defs.entry(name.to_owned()).or_default();
                            if list.is_empty() {
                                by_leaf.entry(leaf).or_default().push(name.to_owned());
                            }
                            list.push(def);
                        }
                    }
                }
            }
            i = next_i;
        }
        Self {
            lines,
            defs,
            exact_counts,
            by_leaf,
            leaf_counts,
            static_allocs,
            allocs,
            str_ptr_allocs,
            fn_names,
            fn_suffixes,
            memo: RefCell::new(BTreeMap::new()),
            visiting: RefCell::new(BTreeSet::new()),
        }
    }

    pub(super) fn is_known_fn_item(&self, raw: &str) -> bool {
        let s = raw.trim();
        let base = s
            .split_once("::<")
            .filter(|(_, tail)| tail.ends_with('>'))
            .map_or(s, |(head, _)| head);
        if !is_clean_const_path(base) {
            return false;
        }
        if self.fn_names.contains(base)
            || base
                .rsplit("::")
                .next()
                .is_some_and(|suf| self.fn_suffixes.contains(suf))
        {
            return true;
        }
        let method = base.rsplit("::").next().unwrap_or(base);
        (base.contains("u8>::") || base.contains("char>::"))
            && (method.starts_with("is_ascii")
                || matches!(
                    method,
                    "to_ascii_lowercase" | "to_ascii_uppercase" | "eq_ignore_ascii_case"
                ))
    }

    pub(super) fn static_alloc_id(&self, name: &str) -> Option<usize> {
        self.static_allocs.get(name).copied().flatten()
    }

    pub(super) fn resolve_ascii_str_alloc(
        &self,
        alloc_id: usize,
        is_double_ref: bool,
    ) -> Option<Vec<u8>> {
        let bytes = if is_double_ref {
            if self.allocs.contains_key(&alloc_id) {
                return None;
            }
            let (target_id, len) = self.str_ptr_allocs.get(&alloc_id)?.as_ref().copied()?;
            if len > 64 {
                return None;
            }
            let b = self.allocs.get(&target_id)?.as_ref()?;
            if b.len() != len {
                return None;
            }
            b
        } else {
            if self.str_ptr_allocs.contains_key(&alloc_id) {
                return None;
            }
            let b = self.allocs.get(&alloc_id)?.as_ref()?;
            if b.len() > 64 {
                return None;
            }
            b
        };
        bytes.iter().all(|&b| b <= 0x7F).then(|| bytes.clone())
    }

    pub(super) fn resolve(&self, query: &str) -> Option<ConstResolved> {
        let query = query.trim();
        if !is_clean_const_path(query) {
            return None;
        }
        if let Some(cached) = self.memo.borrow().get(query).cloned() {
            return cached;
        }
        if self.visiting.borrow().len() >= MAX_CONST_EVAL_DEPTH
            || !self.visiting.borrow_mut().insert(query.to_owned())
        {
            return None;
        }
        let res = self.resolve_uncached(query);
        self.visiting.borrow_mut().remove(query);
        self.memo.borrow_mut().insert(query.to_owned(), res.clone());
        res
    }

    fn eval_exact(&self, key: &str) -> Option<ConstResolved> {
        let list = self.defs.get(key)?;
        (!list.is_empty() && self.exact_counts.get(key).copied() == Some(list.len()))
            .then(|| self.eval_all_identical(list))
            .flatten()
    }

    fn resolve_uncached(&self, query: &str) -> Option<ConstResolved> {
        if self.defs.contains_key(query) {
            return self.eval_exact(query);
        }
        if !query.contains("::") || has_external_std_prefix(query) {
            return None;
        }
        let leaf = last_const_segment(query);
        let cands = self.by_leaf.get(leaf)?;
        let mut matched: Option<&String> = None;
        for cand in cands
            .iter()
            .filter(|c| c.contains("::") && has_path_suffix(query, c))
        {
            if matched.replace(cand).is_some() {
                return None;
            }
        }
        if let Some(cand) = matched {
            return self.eval_exact(cand);
        }
        if leaf.starts_with("promoted[")
            && let Some(q_segs) = split_const_path_segments(query)
            && q_segs.len() >= 2
        {
            let mut pmatched: Option<&String> = None;
            for cand in cands {
                let Some(c_segs) = split_const_path_segments(cand) else {
                    continue;
                };
                let Some(impl_idx) = c_segs.iter().position(|s| s.starts_with("<impl at ")) else {
                    continue;
                };
                let tail = &c_segs[impl_idx + 1..];
                if tail.len() >= 2 && q_segs.len() > tail.len() {
                    let q_tail_start = q_segs.len() - tail.len();
                    let q_prefix = &q_segs[..q_tail_start - 1];
                    if &q_segs[q_tail_start..] == tail
                        && c_segs[..impl_idx].ends_with(q_prefix)
                        && pmatched.replace(cand).is_some()
                    {
                        return None;
                    }
                }
            }
            if let Some(cand) = pmatched {
                return self.eval_exact(cand);
            }
        }
        if cands.iter().all(|c| !c.contains("::")) {
            let sum: usize = cands
                .iter()
                .map(|c| self.defs.get(c).map_or(0, Vec::len))
                .sum();
            if sum > 0 && Some(sum) == self.leaf_counts.get(leaf).copied() {
                let all: Vec<_> = cands
                    .iter()
                    .filter_map(|c| self.defs.get(c))
                    .flatten()
                    .cloned()
                    .collect();
                return self.eval_all_identical(&all);
            }
        }
        None
    }

    fn eval_all_identical(&self, list: &[ConstDef]) -> Option<ConstResolved> {
        let mut first: Option<ConstResolved> = None;
        for def in list {
            let val = self.eval_def(def)?;
            if let Some(ref prev) = first
                && *prev != val
            {
                return None;
            }
            first = Some(val);
        }
        first
    }

    fn eval_def(&self, def: &ConstDef) -> Option<ConstResolved> {
        match def {
            ConstDef::Inline(kind, expr) => {
                let op = parse_mir_const_with_consts(
                    expr.strip_prefix("const ").unwrap_or(expr).trim(),
                    false,
                    self,
                )
                .ok()?;
                match (*kind, op) {
                    (ConstKind::Scalar(ty), MirOperand::ConstInt(v, vt)) if vt == ty => {
                        let iv = ty.cast_i128(i128::from(v));
                        let dom = ty.natural_domain();
                        (iv >= dom.lo && iv <= dom.hi)
                            .then_some(ConstResolved::Scalar(pack_const_i64(iv, ty), ty))
                    }
                    (ConstKind::Table(elem, len), MirOperand::ConstTable(oe, ol, bytes))
                        if oe == elem && len.is_none_or(|l| l == ol) =>
                    {
                        Some(ConstResolved::Table(elem, ol, bytes))
                    }
                    (ConstKind::RangeInclusive(ty), MirOperand::ConstTable(oe, ol, bytes))
                        if oe == ty
                            && ol == super::lower::const_table::RANGE_INCLUSIVE_SENTINEL_LEN =>
                    {
                        let lo = super::lower::const_table::decode_le_scalar(&bytes, 0, ty)?;
                        let hi = super::lower::const_table::decode_le_scalar(&bytes, 1, ty)?;
                        Some(ConstResolved::RangeInclusive(
                            ty.cast_i128(i128::from(lo)),
                            ty.cast_i128(i128::from(hi)),
                            ty,
                        ))
                    }
                    (ConstKind::Table(elem, len), MirOperand::ConstAlloc(alloc_id, _)) => {
                        let bytes = self.allocs.get(&alloc_id)?.as_ref()?;
                        let sz = elem_byte_size(elem)?;
                        let actual = (bytes.len() % sz == 0).then_some(bytes.len() / sz)?;
                        len.is_none_or(|l| l == actual)
                            .then(|| ConstResolved::Table(elem, actual, bytes.clone()))
                    }
                    _ => None,
                }
            }
            ConstDef::Block(kind, s, e) if *e > *s + 1 && *e <= self.lines.len() => {
                let ret_s = match kind {
                    ConstKind::Scalar(ty) => elem_ty_rust_name(*ty),
                    ConstKind::Table(..) | ConstKind::RangeInclusive(..) => "()",
                };
                let hdr = format!("fn __const_eval() -> {ret_s} {{");
                let mut synth = vec![hdr.as_str()];
                synth.extend_from_slice(&self.lines[s + 1..*e]);
                let perm = matches!(kind, ConstKind::Table(..));
                let (mf, _) =
                    parse_one_mir_fn_with_consts(&synth, 0, hdr.strip_prefix("fn ")?, perm, self)
                        .ok()??;
                eval_const_mir_fn(&mf, *kind, &self.allocs)
            }
            ConstDef::Block(..) => None,
        }
    }
}

fn parse_range_inclusive_elem_ty(ty_s: &str) -> Option<ElemTy> {
    let tgt = match super::consts_prim::strip_ref_or_raw_ptr(ty_s) {
        Some((false, inner)) => inner,
        Some((true, _)) => return None,
        None => ty_s.trim(),
    };
    let inner = tgt
        .strip_prefix("std::ops::RangeInclusive<")
        .or_else(|| tgt.strip_prefix("core::ops::RangeInclusive<"))
        .and_then(|r| r.strip_suffix('>'))?
        .trim();
    if inner == "char" {
        return Some(ElemTy::U32);
    }
    ElemTy::from_rust_name(inner).filter(|e| e.is_int() && *e != ElemTy::Bool)
}

fn parse_const_kind(ty_s: &str) -> Option<ConstKind> {
    let ty_s = ty_s.trim();
    if ty_s == "char" {
        return Some(ConstKind::Scalar(ElemTy::U32));
    }
    if let Some(ty) = ElemTy::from_rust_name(ty_s).filter(|&t| is_scalar_const_ty(t)) {
        return Some(ConstKind::Scalar(ty));
    }
    if let Some(ty) = parse_range_inclusive_elem_ty(ty_s) {
        return Some(ConstKind::RangeInclusive(ty));
    }
    match parse_mir_ty(ty_s) {
        MirTy::Ref(_, elem, len, _) if elem != ElemTy::F32 && elem_byte_size(elem).is_some() => {
            Some(ConstKind::Table(elem, len))
        }
        MirTy::PtrTo(false, inner) => match inner.as_ref() {
            MirTy::Scalar(e) if is_scalar_const_ty(*e) => Some(ConstKind::Scalar(*e)),
            MirTy::Ref(false, ElemTy::U8, len, true) => Some(ConstKind::Table(ElemTy::U8, *len)),
            _ => None,
        },
        _ => None,
    }
}

fn is_scalar_const_ty(ty: ElemTy) -> bool {
    ty.is_int() || ty == ElemTy::Bool
}

const ELEM_TY_RUST_NAMES: [(ElemTy, &str); 9] = [
    (ElemTy::I8, "i8"),
    (ElemTy::I16, "i16"),
    (ElemTy::I32, "i32"),
    (ElemTy::I64, "i64"),
    (ElemTy::U8, "u8"),
    (ElemTy::U16, "u16"),
    (ElemTy::U32, "u32"),
    (ElemTy::U64, "u64"),
    (ElemTy::Bool, "bool"),
];

fn elem_ty_rust_name(ty: ElemTy) -> &'static str {
    ELEM_TY_RUST_NAMES
        .iter()
        .find(|&&(t, _)| t == ty)
        .map_or("()", |&(_, n)| n)
}

fn split_const_path_segments(s: &str) -> Option<Vec<&str>> {
    if s.is_empty() {
        return None;
    }
    let bytes = s.as_bytes();
    let (mut segs, mut start, mut i, mut ang, mut brc) =
        (Vec::new(), 0usize, 0usize, 0usize, 0usize);
    while i < bytes.len() {
        match bytes[i] {
            b'<' => ang += 1,
            b'>' => ang = ang.saturating_sub(1),
            b'{' => brc += 1,
            b'}' => brc = brc.saturating_sub(1),
            b':' if ang == 0 && brc == 0 && bytes.get(i + 1) == Some(&b':') => {
                segs.push(&s[start..i]);
                i += 2;
                start = i;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    (ang == 0 && brc == 0).then(|| {
        segs.push(&s[start..]);
        segs
    })
}

fn last_const_segment(s: &str) -> &str {
    split_const_path_segments(s)
        .and_then(|v| v.last().copied())
        .unwrap_or_else(|| s.rsplit("::").next().unwrap_or(s))
}

fn is_valid_const_segment(seg: &str) -> bool {
    if seg.is_empty() {
        return false;
    }
    if seg.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return true;
    }
    if (seg.starts_with('<') && seg.ends_with('>')) || (seg.starts_with('{') && seg.ends_with('}'))
    {
        return !seg.contains([';', '=']);
    }
    seg.split_once('[')
        .and_then(|(h, t)| Some((h, t.strip_suffix(']')?)))
        .is_some_and(|(h, idx)| {
            !h.is_empty()
                && h.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                && !idx.is_empty()
                && idx.bytes().all(|b| b.is_ascii_digit())
        })
}

fn is_clean_const_path(s: &str) -> bool {
    split_const_path_segments(s)
        .is_some_and(|v| !v.is_empty() && v.into_iter().all(is_valid_const_segment))
}

fn has_external_std_prefix(s: &str) -> bool {
    ["core::", "std::", "alloc::", "libc::"]
        .iter()
        .any(|p| s.starts_with(p))
}

fn has_path_suffix(full: &str, suffix: &str) -> bool {
    full.len() > suffix.len() + 2
        && full.ends_with(suffix)
        && full.as_bytes()[full.len() - suffix.len() - 2..full.len() - suffix.len()] == *b"::"
}

fn pack_const_i64(val: i128, ty: ElemTy) -> i64 {
    match ty {
        ElemTy::U64 => (val as u64) as i64,
        ElemTy::I64 => val as i64,
        _ => ty.cast_i64(val as i64),
    }
}

fn eval_const_mir_fn(
    mir_fn: &MirFn,
    expected: ConstKind,
    allocs: &BTreeMap<usize, Option<Vec<u8>>>,
) -> Option<ConstResolved> {
    if mir_fn.arg_count != 0 || mir_fn.blocks.is_empty() {
        return None;
    }
    let (mut locals, mut bb_idx, mut steps) = (vec![None; mir_fn.locals.len()], 0usize, 0usize);
    loop {
        let block = mir_fn.blocks.get(bb_idx).filter(|b| !b.is_cleanup)?;
        for stmt in &block.stmts {
            steps += 1;
            if steps > MAX_CONST_EVAL_STEPS {
                return None;
            }
            if let MirStmt::Assign(place, rval) = stmt {
                if !place.projs.is_empty() || place.local >= locals.len() {
                    return None;
                }
                locals[place.local] = Some(eval_const_rvalue(rval, &locals, allocs)?);
            }
        }
        steps += 1;
        if steps > MAX_CONST_EVAL_STEPS {
            return None;
        }
        match &block.term {
            MirTerm::Goto(t) => bb_idx = *t,
            MirTerm::Return => {
                return match (expected, locals.first()?.as_ref()?) {
                    (ConstKind::Scalar(ety), ConstVal::Scalar(v, ty)) if *ty == ety => {
                        let dom = ety.natural_domain();
                        (*v >= dom.lo && *v <= dom.hi)
                            .then_some(ConstResolved::Scalar(pack_const_i64(*v, ety), ety))
                    }
                    (ConstKind::Table(elem, len), ConstVal::Table(te, tl, bytes))
                        if *te == elem && len.is_none_or(|l| l == *tl) =>
                    {
                        Some(ConstResolved::Table(elem, *tl, bytes.clone()))
                    }
                    (ConstKind::Table(elem, len), ConstVal::Tuple(items))
                        if len.is_none_or(|l| l == items.len()) =>
                    {
                        let mut bytes = Vec::with_capacity(items.len() * elem_byte_size(elem)?);
                        for item in items {
                            let ConstVal::Scalar(v, sty) = item else {
                                return None;
                            };
                            if *sty != elem || !encode_le_scalar(*v, elem, &mut bytes) {
                                return None;
                            }
                        }
                        Some(ConstResolved::Table(elem, items.len(), bytes))
                    }
                    (ConstKind::RangeInclusive(ty), ConstVal::Tuple(items)) if items.len() == 2 => {
                        let (ConstVal::Scalar(lo, lt), ConstVal::Scalar(hi, ht)) =
                            (&items[0], &items[1])
                        else {
                            return None;
                        };
                        let dom = ty.natural_domain();
                        (*lt == ty
                            && *ht == ty
                            && *lo >= dom.lo
                            && *lo <= dom.hi
                            && *hi >= dom.lo
                            && *hi <= dom.hi)
                            .then_some(ConstResolved::RangeInclusive(
                                ty.cast_i128(*lo),
                                ty.cast_i128(*hi),
                                ty,
                            ))
                    }
                    _ => None,
                };
            }
            MirTerm::Assert(cond, exp, _, target) => {
                match eval_const_operand(cond, &locals, allocs)? {
                    ConstVal::Scalar(v, ElemTy::Bool) if (v != 0) == *exp => bb_idx = *target,
                    _ => return None,
                }
            }
            MirTerm::SwitchInt(disc, targets, otherwise) => {
                let ConstVal::Scalar(v, ty) = eval_const_operand(disc, &locals, allocs)? else {
                    return None;
                };
                if !is_scalar_const_ty(ty) {
                    return None;
                }
                bb_idx = targets
                    .iter()
                    .find(|&&(arm, _)| ty.cast_i128(i128::from(arm)) == v)
                    .map_or(*otherwise, |&(_, bb)| bb);
            }
            MirTerm::Call(callee, args, dest, target)
                if (callee.contains("RangeInclusive<") || callee.contains("RangeInclusive::"))
                    && callee.rsplit("::").next() == Some("new")
                    && args.len() == 2
                    && dest.projs.is_empty()
                    && dest.local < locals.len() =>
            {
                let lo = eval_const_operand(&args[0], &locals, allocs)?;
                let hi = eval_const_operand(&args[1], &locals, allocs)?;
                locals[dest.local] = Some(ConstVal::Tuple(vec![lo, hi]));
                bb_idx = *target;
            }
            MirTerm::Unreachable
            | MirTerm::Call(_, _, _, _)
            | MirTerm::CallDiverge(_, _, _)
            | MirTerm::Drop(_, _) => {
                return None;
            }
        }
    }
}

fn eval_const_rvalue(
    rval: &MirRvalue,
    locals: &[Option<ConstVal>],
    allocs: &BTreeMap<usize, Option<Vec<u8>>>,
) -> Option<ConstVal> {
    match rval {
        MirRvalue::Use(op) => eval_const_operand(op, locals, allocs),
        MirRvalue::Binary(binop, lhs, rhs) => {
            let ConstVal::Scalar(a, at) = eval_const_operand(lhs, locals, allocs)? else {
                return None;
            };
            let ConstVal::Scalar(b, bt) = eval_const_operand(rhs, locals, allocs)? else {
                return None;
            };
            eval_const_binop(*binop, a, at, b, bt)
        }
        MirRvalue::UnaryNeg(op) => {
            let ConstVal::Scalar(v, ty) = eval_const_operand(op, locals, allocs)? else {
                return None;
            };
            (ty.is_int() && ty.is_signed() && v != ty.natural_domain().lo)
                .then(|| ConstVal::Scalar(-v, ty))
        }
        MirRvalue::UnaryNot(op) => {
            let ConstVal::Scalar(v, ty) = eval_const_operand(op, locals, allocs)? else {
                return None;
            };
            eval_not(v, ty).map(|r| ConstVal::Scalar(r, ty))
        }
        MirRvalue::Cast(op, to) => {
            let ConstVal::Scalar(v, ft) = eval_const_operand(op, locals, allocs)? else {
                return None;
            };
            (is_scalar_const_ty(ft) && is_scalar_const_ty(*to))
                .then(|| ConstVal::Scalar(to.cast_i128(v), *to))
        }
        MirRvalue::Transmute(op, to) => {
            let ConstVal::Scalar(v, ft) = eval_const_operand(op, locals, allocs)? else {
                return None;
            };
            (is_scalar_const_ty(ft)
                && ft != ElemTy::Bool
                && is_scalar_const_ty(*to)
                && *to != ElemTy::Bool
                && ft.bits() == to.bits())
            .then(|| ConstVal::Scalar(to.cast_i128(v), *to))
        }
        MirRvalue::TupleAgg(ops) => ops
            .iter()
            .map(|o| eval_const_operand(o, locals, allocs))
            .collect::<Option<Vec<_>>>()
            .map(ConstVal::Tuple),
        MirRvalue::RepeatAgg(val, count) if *count <= 256 => Some(ConstVal::Tuple(vec![
                eval_const_operand(
                    val, locals, allocs
                )?;
                *count
            ])),
        MirRvalue::Ref(place) => read_const_place(place, locals),
        _ => None,
    }
}

fn eval_const_operand(
    op: &MirOperand,
    locals: &[Option<ConstVal>],
    allocs: &BTreeMap<usize, Option<Vec<u8>>>,
) -> Option<ConstVal> {
    match op {
        MirOperand::Copy(p) | MirOperand::Move(p) => read_const_place(p, locals),
        MirOperand::ConstInt(v, ty) if is_scalar_const_ty(*ty) => {
            Some(ConstVal::Scalar(ty.cast_i128(i128::from(*v)), *ty))
        }
        MirOperand::ConstUnit => Some(ConstVal::Unit),
        MirOperand::ConstTable(elem, len, bytes)
            if *len == super::lower::const_table::RANGE_INCLUSIVE_SENTINEL_LEN =>
        {
            let lo = super::lower::const_table::decode_le_scalar(bytes, 0, *elem)?;
            let hi = super::lower::const_table::decode_le_scalar(bytes, 1, *elem)?;
            Some(ConstVal::Tuple(vec![
                ConstVal::Scalar(elem.cast_i128(i128::from(lo)), *elem),
                ConstVal::Scalar(elem.cast_i128(i128::from(hi)), *elem),
            ]))
        }
        MirOperand::ConstTable(elem, len, bytes) => {
            Some(ConstVal::Table(*elem, *len, bytes.clone()))
        }
        MirOperand::ConstAlloc(alloc_id, MirTy::Ref(_, elem, len, _)) if *elem != ElemTy::F32 => {
            let bytes = allocs.get(alloc_id)?.as_ref()?;
            let sz = elem_byte_size(*elem)?;
            let actual = (bytes.len() % sz == 0).then_some(bytes.len() / sz)?;
            len.is_none_or(|l| l == actual)
                .then(|| ConstVal::Table(*elem, actual, bytes.clone()))
        }
        _ => None,
    }
}

fn read_const_place(place: &MirPlace, locals: &[Option<ConstVal>]) -> Option<ConstVal> {
    let mut cur = locals.get(place.local)?.as_ref()?;
    for proj in &place.projs {
        match proj {
            MirProj::Field(idx) => {
                let ConstVal::Tuple(fields) = cur else {
                    return None;
                };
                cur = fields.get(*idx)?;
            }
            MirProj::Deref if matches!(cur, ConstVal::Table(..) | ConstVal::Tuple(_)) => {}
            _ => return None,
        }
    }
    Some(cur.clone())
}

fn eval_not(v: i128, ty: ElemTy) -> Option<i128> {
    match ty {
        ElemTy::Bool => Some(i128::from(v == 0)),
        ElemTy::U8 | ElemTy::U16 | ElemTy::U32 | ElemTy::U64 => {
            let mask = if ty.bits() == 64 {
                u128::from(u64::MAX)
            } else {
                (1u128 << ty.bits()) - 1
            };
            Some((!(v as u128) & mask) as i128)
        }
        ElemTy::I8 | ElemTy::I16 | ElemTy::I32 | ElemTy::I64 => Some(ty.cast_i128(!v)),
        _ => None,
    }
}

fn eval_const_binop(
    op: MirBinOp,
    a: i128,
    a_ty: ElemTy,
    b: i128,
    b_ty: ElemTy,
) -> Option<ConstVal> {
    if matches!(op, MirBinOp::Shl | MirBinOp::Shr) {
        if !a_ty.is_int() || !b_ty.is_int() || b < 0 || b >= i128::from(a_ty.bits()) {
            return None;
        }
        let sh = b as u32;
        let raw = match (op == MirBinOp::Shl, a_ty.is_signed()) {
            (true, _) => ((a as u64) << sh) as i128,
            (false, true) => a >> sh,
            (false, false) => ((a as u64) >> sh) as i128,
        };
        return Some(ConstVal::Scalar(a_ty.cast_i128(raw), a_ty));
    }
    if a_ty != b_ty || !is_scalar_const_ty(a_ty) {
        return None;
    }
    match op {
        MirBinOp::Eq | MirBinOp::Ne | MirBinOp::Lt | MirBinOp::Le | MirBinOp::Gt | MirBinOp::Ge => {
            let f = match op {
                MirBinOp::Eq => a == b,
                MirBinOp::Ne => a != b,
                MirBinOp::Lt => a < b,
                MirBinOp::Le => a <= b,
                MirBinOp::Gt => a > b,
                _ => a >= b,
            };
            Some(ConstVal::Scalar(i128::from(f), ElemTy::Bool))
        }
        MirBinOp::BitAnd | MirBinOp::BitOr | MirBinOp::BitXor => {
            let res = if a_ty == ElemTy::Bool {
                let (ab, bb) = (a != 0, b != 0);
                i128::from(match op {
                    MirBinOp::BitAnd => ab & bb,
                    MirBinOp::BitOr => ab | bb,
                    _ => ab ^ bb,
                })
            } else {
                a_ty.cast_i128(match op {
                    MirBinOp::BitAnd => a & b,
                    MirBinOp::BitOr => a | b,
                    _ => a ^ b,
                })
            };
            Some(ConstVal::Scalar(res, a_ty))
        }
        MirBinOp::AddOv | MirBinOp::SubOv | MirBinOp::MulOv if a_ty.is_int() => {
            let (w, ov) = eval_overflowing_arith(op, a, b, a_ty)?;
            Some(ConstVal::Tuple(vec![
                ConstVal::Scalar(w, a_ty),
                ConstVal::Scalar(i128::from(ov), ElemTy::Bool),
            ]))
        }
        MirBinOp::Add | MirBinOp::Sub | MirBinOp::Mul if a_ty.is_int() => {
            let ov_op = match op {
                MirBinOp::Add => MirBinOp::AddOv,
                MirBinOp::Sub => MirBinOp::SubOv,
                _ => MirBinOp::MulOv,
            };
            let (val, ov) = eval_overflowing_arith(ov_op, a, b, a_ty)?;
            (!ov).then_some(ConstVal::Scalar(val, a_ty))
        }
        MirBinOp::Div | MirBinOp::Rem if a_ty.is_int() => {
            let dom = a_ty.natural_domain();
            if b == 0 || (a_ty.is_signed() && a == dom.lo && b == -1) {
                return None;
            }
            Some(ConstVal::Scalar(
                a_ty.cast_i128(if op == MirBinOp::Div { a / b } else { a % b }),
                a_ty,
            ))
        }
        _ => None,
    }
}

fn eval_overflowing_arith(op: MirBinOp, a: i128, b: i128, ty: ElemTy) -> Option<(i128, bool)> {
    if ty == ElemTy::U64 {
        let (ua, ub) = (a as u64, b as u64);
        let (res, ov) = match op {
            MirBinOp::AddOv => ua.overflowing_add(ub),
            MirBinOp::SubOv => ua.overflowing_sub(ub),
            MirBinOp::MulOv => ua.overflowing_mul(ub),
            _ => return None,
        };
        return Some((i128::from(res), ov));
    }
    if !ty.is_int() {
        return None;
    }
    let raw = match op {
        MirBinOp::AddOv => a.checked_add(b)?,
        MirBinOp::SubOv => a.checked_sub(b)?,
        MirBinOp::MulOv => a.checked_mul(b)?,
        _ => return None,
    };
    let dom = ty.natural_domain();
    Some((ty.cast_i128(raw), raw < dom.lo || raw > dom.hi))
}
