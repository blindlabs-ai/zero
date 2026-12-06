//! Sound module-level `const` scalar extraction and bounded pure evaluation for MIR text.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use super::lower::const_table::{elem_byte_size, encode_le_scalar};
use super::parse::{parse_one_mir_fn_with_consts, record_file_alloc, skip_braced_block};
use super::parse_place::{parse_mir_const_with_consts, parse_mir_ty, parse_trailing_allocs};
use super::{MirBinOp, MirFn, MirOperand, MirPlace, MirProj, MirRvalue, MirStmt, MirTerm, MirTy};
use crate::ir::ElemTy;

const MAX_CONST_EVAL_STEPS: usize = 512;
const MAX_CONST_EVAL_DEPTH: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConstKind {
    Scalar(ElemTy),
    Table(ElemTy, Option<usize>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum ConstResolved {
    Scalar(i64, ElemTy),
    Table(ElemTy, usize, Vec<u8>),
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
        let mut i = 0usize;
        while i < lines.len() {
            let line = lines[i];
            if line.trim_start().starts_with("alloc") {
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
                i = end;
                continue;
            }
            let Some((lhs, rhs_raw)) = line
                .strip_prefix("const ")
                .and_then(|r| r.split_once(" = "))
            else {
                i += 1;
                continue;
            };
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
            memo: RefCell::new(BTreeMap::new()),
            visiting: RefCell::new(BTreeSet::new()),
        }
    }

    pub(super) fn static_alloc_id(&self, name: &str) -> Option<usize> {
        self.static_allocs.get(name).copied().flatten()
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
                    ConstKind::Table(..) => "()",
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

fn parse_const_kind(ty_s: &str) -> Option<ConstKind> {
    if let Some(ty) = ElemTy::from_rust_name(ty_s).filter(|&t| is_scalar_const_ty(t)) {
        return Some(ConstKind::Scalar(ty));
    }
    match parse_mir_ty(ty_s) {
        MirTy::Ref(_, elem, len, _) if elem != ElemTy::F32 && elem_byte_size(elem).is_some() => {
            Some(ConstKind::Table(elem, len))
        }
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
