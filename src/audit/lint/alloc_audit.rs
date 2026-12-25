//! Static zero-reallocation and `Vec::into_boxed_slice()` capacity-discipline auditor.
//!
//! Rust 1.101.0 guarantees `Vec::into_boxed_slice()` avoids reallocating at runtime
//! only when `len() == capacity()`, but provides no compile-time diagnostic when code
//! constructs `Vec::new()` and calls `.into_boxed_slice()`, or pushes into an
//! un-preallocated `Vec::new()` inside a loop.
//!
//! Reuses `crate::audit::scanner::{collect_rust_files, lex_rust}` so comments, nested
//! block comments, char literals, quoted strings, and raw strings are stripped accurately.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::audit::scanner::{LexTok, TokKind, collect_rust_files, lex_rust};

/// Static allocation-discipline finding category.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AllocAuditKind {
    UnsizedIntoBoxedSlice,
    LoopUnboundedVecPush,
}

impl AllocAuditKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UnsizedIntoBoxedSlice => "unsized_into_boxed_slice",
            Self::LoopUnboundedVecPush => "loop_unbounded_vec_push",
        }
    }
}

/// Single finding emitted by `audit_vec_zero_realloc_source`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AllocAuditFinding {
    pub file: String,
    pub line: usize,
    pub var_name: String,
    pub kind: AllocAuditKind,
    pub detail: String,
}

/// Aggregate result returned by `audit_vec_zero_realloc_dir`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AllocAuditReport {
    pub files_scanned: usize,
    pub findings: Vec<AllocAuditFinding>,
}

impl AllocAuditReport {
    #[must_use]
    pub fn count_by_kind(&self, kind: AllocAuditKind) -> usize {
        self.findings.iter().filter(|f| f.kind == kind).count()
    }

    #[must_use]
    pub fn unsized_into_boxed_slice_count(&self) -> usize {
        self.count_by_kind(AllocAuditKind::UnsizedIntoBoxedSlice)
    }

    #[must_use]
    pub fn loop_unbounded_push_count(&self) -> usize {
        self.count_by_kind(AllocAuditKind::LoopUnboundedVecPush)
    }
}

/// Converts `v` into `Box<[T]>` only when `v.len() == v.capacity()`, enforcing
/// zero hidden shrinking reallocation fail-closed and rejecting slack capacity.
pub fn try_into_boxed_slice_no_realloc<T>(v: Vec<T>) -> Result<Box<[T]>, Vec<T>> {
    if v.len() == v.capacity() {
        Ok(v.into_boxed_slice())
    } else {
        Err(v)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VecCtor {
    UnsizedNew,
    SizedExact,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct VecState {
    is_vec: bool,
    is_unsized_new: bool,
    has_cap_plan: bool,
    has_exact_fit: bool,
    was_mutated: bool,
}

impl VecState {
    const fn from_ctor(ctor: VecCtor) -> Self {
        match ctor {
            VecCtor::UnsizedNew => Self {
                is_vec: true,
                is_unsized_new: true,
                has_cap_plan: false,
                has_exact_fit: false,
                was_mutated: false,
            },
            VecCtor::SizedExact => Self {
                is_vec: true,
                is_unsized_new: false,
                has_cap_plan: true,
                has_exact_fit: true,
                was_mutated: false,
            },
        }
    }
}

struct ScopeFrame {
    is_loop: bool,
    bindings: BTreeMap<String, VecState>,
}

struct DeferredBind {
    depth: (usize, usize, usize),
    name: String,
    state: VecState,
}

#[inline]
fn is_id(toks: &[LexTok], idx: usize, s: &str) -> bool {
    toks.get(idx).is_some_and(|t| t.is_ident(s))
}

#[inline]
fn is_sym(toks: &[LexTok], idx: usize, s: &str) -> bool {
    toks.get(idx).is_some_and(|t| t.is_sym(s))
}

#[inline]
fn id_at(toks: &[LexTok], idx: usize) -> Option<&str> {
    match toks.get(idx).map(|t| &t.kind) {
        Some(TokKind::Ident(s)) => Some(s.as_str()),
        _ => None,
    }
}

fn step_delim(tok: &LexTok, pd: &mut usize, bd: &mut usize, cd: &mut usize) {
    match &tok.kind {
        TokKind::Sym("(") => *pd += 1,
        TokKind::Sym(")") => *pd = pd.saturating_sub(1),
        TokKind::Sym("[") => *bd += 1,
        TokKind::Sym("]") => *bd = bd.saturating_sub(1),
        TokKind::Sym("{") => *cd += 1,
        TokKind::Sym("}") => *cd = cd.saturating_sub(1),
        _ => {}
    }
}

fn find_close(toks: &[LexTok], open: usize, o: &str, c: &str) -> Option<usize> {
    if !is_sym(toks, open, o) {
        return None;
    }
    let mut depth = 0usize;
    for (i, tok) in toks.iter().enumerate().skip(open) {
        if tok.is_sym(o) {
            depth += 1;
        } else if tok.is_sym(c) {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
    }
    None
}

fn skip_angles(toks: &[LexTok], start: usize) -> Option<usize> {
    if !is_sym(toks, start, "<") {
        return None;
    }
    let mut depth = 0isize;
    for (i, tok) in toks.iter().enumerate().skip(start) {
        match &tok.kind {
            TokKind::Sym("<") => depth += 1,
            TokKind::Sym("<<") => depth += 2,
            TokKind::Sym(">") => depth -= 1,
            TokKind::Sym(">>") => depth -= 2,
            TokKind::Sym(";") => return None,
            _ => {}
        }
        if depth <= 0 {
            return Some(i + 1);
        }
    }
    None
}

fn classify_vec_ctor(toks: &[LexTok], start: usize) -> Option<VecCtor> {
    if is_id(toks, start, "vec") && is_sym(toks, start + 1, "!") {
        let open = start + 2;
        let close = find_close(toks, open, "[", "]")
            .or_else(|| find_close(toks, open, "(", ")"))?;
        if close == open + 1 {
            return Some(VecCtor::UnsizedNew);
        }
        let (mut pd, mut bd, mut cd) = (0, 0, 0);
        for tok in &toks[open + 1..close] {
            if tok.is_sym(";") && pd == 0 && bd == 0 && cd == 0 {
                return Some(VecCtor::SizedExact);
            }
            step_delim(tok, &mut pd, &mut bd, &mut cd);
        }
        return None;
    }
    let mut i = start + usize::from(is_sym(toks, start, "::"));
    if (is_id(toks, i, "std") || is_id(toks, i, "alloc"))
        && is_sym(toks, i + 1, "::")
        && is_id(toks, i + 2, "vec")
        && is_sym(toks, i + 3, "::")
    {
        i += 4;
    }
    if !is_id(toks, i, "Vec") {
        return None;
    }
    i += 1;
    if is_sym(toks, i, "::") && is_sym(toks, i + 1, "<") {
        i = skip_angles(toks, i + 1)?;
    }
    if !is_sym(toks, i, "::") {
        return None;
    }
    let method = id_at(toks, i + 1)?;
    let open = i + 2;
    let close = find_close(toks, open, "(", ")")?;
    let next = close + 1;
    let clean_end = next >= toks.len()
        || is_sym(toks, next, ";")
        || is_sym(toks, next, ",")
        || is_sym(toks, next, ")");
    if !clean_end {
        return None;
    }
    match method {
        "new" if close == open + 1 => Some(VecCtor::UnsizedNew),
        "with_capacity" => Some(VecCtor::SizedExact),
        _ => None,
    }
}

fn find_eq_after_type(toks: &[LexTok], start: usize) -> Option<usize> {
    if is_sym(toks, start, "=") {
        return Some(start);
    }
    if !is_sym(toks, start, ":") {
        return None;
    }
    let (mut pd, mut bd, mut cd, mut ad) = (0usize, 0usize, 0usize, 0isize);
    for (i, tok) in toks.iter().enumerate().skip(start + 1) {
        if pd == 0 && bd == 0 && cd == 0 && ad == 0 {
            if tok.is_sym("=") {
                return Some(i);
            }
            if tok.is_sym(";") {
                return None;
            }
        }
        match &tok.kind {
            TokKind::Sym("<") => ad += 1,
            TokKind::Sym("<<") => ad += 2,
            TokKind::Sym(">") => ad = (ad - 1).max(0),
            TokKind::Sym(">>") => ad = (ad - 2).max(0),
            _ => step_delim(tok, &mut pd, &mut bd, &mut cd),
        }
    }
    None
}

fn split_commas(toks: &[LexTok], lo: usize, hi: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let (mut start, mut pd, mut bd, mut cd) = (lo, 0, 0, 0);
    for (off, tok) in toks[lo..hi].iter().enumerate() {
        if tok.is_sym(",") && pd == 0 && bd == 0 && cd == 0 {
            out.push((start, lo + off));
            start = lo + off + 1;
        } else {
            step_delim(tok, &mut pd, &mut bd, &mut cd);
        }
    }
    if start < hi {
        out.push((start, hi));
    }
    out
}

fn pat_name(toks: &[LexTok], lo: usize, hi: usize) -> Option<&str> {
    let p = lo + usize::from(is_id(toks, lo, "mut"));
    let name = id_at(toks, p)?;
    (p + 1 == hi && name != "_").then_some(name)
}

fn parse_let(toks: &[LexTok], let_idx: usize) -> Vec<(String, VecState)> {
    let mut out = Vec::new();
    let p = let_idx + 1;
    if is_sym(toks, p, "(") {
        let Some(lhs_close) = find_close(toks, p, "(", ")") else {
            return out;
        };
        let Some(eq) = find_eq_after_type(toks, lhs_close + 1) else {
            return out;
        };
        let lhs = split_commas(toks, p + 1, lhs_close);
        let rhs = find_close(toks, eq + 1, "(", ")")
            .map(|c| split_commas(toks, eq + 2, c))
            .filter(|r| r.len() == lhs.len());
        for (idx, (llo, lhi)) in lhs.into_iter().enumerate() {
            if let Some(name) = pat_name(toks, llo, lhi) {
                let state = rhs
                    .as_ref()
                    .and_then(|r| classify_vec_ctor(toks, r[idx].0))
                    .map_or_else(VecState::default, VecState::from_ctor);
                out.push((name.to_owned(), state));
            }
        }
        return out;
    }
    let name_idx = p + usize::from(is_id(toks, p, "mut"));
    let Some(name) = id_at(toks, name_idx).filter(|&n| n != "_") else {
        return out;
    };
    let Some(eq) = find_eq_after_type(toks, name_idx + 1) else {
        return out;
    };
    let state = classify_vec_ctor(toks, eq + 1).map_or_else(VecState::default, VecState::from_ctor);
    out.push((name.to_owned(), state));
    out
}

fn lookup_mut<'a>(scopes: &'a mut [ScopeFrame], name: &str) -> Option<&'a mut VecState> {
    scopes
        .iter_mut()
        .rev()
        .find_map(|f| f.bindings.get_mut(name))
}

fn flush_deferred(
    scopes: &mut [ScopeFrame],
    deferred: &mut Vec<DeferredBind>,
    depth: (usize, usize, usize),
) {
    let mut keep = Vec::with_capacity(deferred.len());
    for db in deferred.drain(..) {
        if db.depth == depth {
            if let Some(top) = scopes.last_mut() {
                top.bindings.insert(db.name, db.state);
            }
        } else {
            keep.push(db);
        }
    }
    *deferred = keep;
}

/// Audits a single Rust source string for un-preallocated `Vec::new()` bindings
/// that call `.into_boxed_slice()` without exact capacity planning or are
/// `.push(...)`ed inside a `for`/`while`/`loop` body.
#[must_use]
pub fn audit_vec_zero_realloc_source(file: &str, src: &str) -> Vec<AllocAuditFinding> {
    let toks = lex_rust(src);
    let mut findings = Vec::new();
    let mut scopes = vec![ScopeFrame {
        is_loop: false,
        bindings: BTreeMap::new(),
    }];
    let mut deferred = Vec::new();
    let (mut loop_depth, mut pd, mut bd) = (0usize, 0usize, 0usize);
    let mut pending_loop: Option<(usize, usize)> = None;

    for (i, tok) in toks.iter().enumerate() {
        let depth = (scopes.len().saturating_sub(1), pd, bd);
        match &tok.kind {
            TokKind::Sym("(") => pd += 1,
            TokKind::Sym(")") => {
                pd = pd.saturating_sub(1);
                if pending_loop.is_some_and(|(p, _)| pd < p) {
                    pending_loop = None;
                }
            }
            TokKind::Sym("[") => bd += 1,
            TokKind::Sym("]") => {
                bd = bd.saturating_sub(1);
                if pending_loop.is_some_and(|(_, b)| bd < b) {
                    pending_loop = None;
                }
            }
            TokKind::Sym("{") => {
                let is_loop = pending_loop == Some((pd, bd));
                if is_loop {
                    pending_loop = None;
                    loop_depth += 1;
                }
                scopes.push(ScopeFrame {
                    is_loop,
                    bindings: BTreeMap::new(),
                });
            }
            TokKind::Sym("}") => {
                flush_deferred(&mut scopes, &mut deferred, depth);
                if scopes.len() > 1
                    && let Some(popped) = scopes.pop()
                    && popped.is_loop
                {
                    loop_depth = loop_depth.saturating_sub(1);
                }
            }
            TokKind::Sym(";") => {
                flush_deferred(&mut scopes, &mut deferred, depth);
                if pending_loop == Some((pd, bd)) {
                    pending_loop = None;
                }
            }
            TokKind::Ident(word) => {
                let prev_member = i > 0
                    && (is_sym(&toks, i - 1, ".")
                        || is_sym(&toks, i - 1, "::")
                        || is_sym(&toks, i - 1, "#"));
                if prev_member {
                    continue;
                }
                match word.as_str() {
                    "for" if !is_sym(&toks, i + 1, "<") => pending_loop = Some((pd, bd)),
                    "while" | "loop" => pending_loop = Some((pd, bd)),
                    "let" => {
                        let cond = i > 0 && (is_id(&toks, i - 1, "if") || is_id(&toks, i - 1, "while"));
                        if !cond {
                            for (name, state) in parse_let(&toks, i) {
                                deferred.push(DeferredBind { depth, name, state });
                            }
                        }
                    }
                    name => {
                        let let_lhs = (i > 0 && is_id(&toks, i - 1, "let"))
                            || (i > 1 && is_id(&toks, i - 1, "mut") && is_id(&toks, i - 2, "let"));
                        if !let_lhs
                            && is_sym(&toks, i + 1, "=")
                            && !is_sym(&toks, i + 2, "=")
                            && let Some(ctor) = classify_vec_ctor(&toks, i + 2)
                            && let Some(st) = lookup_mut(&mut scopes, name)
                        {
                            *st = VecState::from_ctor(ctor);
                            continue;
                        }
                        if is_sym(&toks, i + 1, ".")
                            && let Some(method) = id_at(&toks, i + 2)
                            && is_sym(&toks, i + 3, "(")
                            && let Some(st) = lookup_mut(&mut scopes, name)
                            && st.is_vec
                        {
                            match method {
                                "push" => {
                                    st.was_mutated = true;
                                    if loop_depth > 0 && st.is_unsized_new && !st.has_cap_plan {
                                        findings.push(AllocAuditFinding {
                                            file: file.to_owned(),
                                            line: tok.line,
                                            var_name: name.to_owned(),
                                            kind: AllocAuditKind::LoopUnboundedVecPush,
                                            detail: format!(
                                                "`{name}.push(...)` inside loop on un-preallocated Vec::new()"
                                            ),
                                        });
                                    }
                                }
                                "extend" | "extend_from_slice" | "append" | "insert" => {
                                    st.was_mutated = true;
                                }
                                "reserve" => st.has_cap_plan = true,
                                "reserve_exact" | "shrink_to_fit" => {
                                    st.has_cap_plan = true;
                                    st.has_exact_fit = true;
                                }
                                "into_boxed_slice"
                                    if st.is_unsized_new && st.was_mutated && !st.has_exact_fit =>
                                {
                                    findings.push(AllocAuditFinding {
                                        file: file.to_owned(),
                                        line: tok.line,
                                        var_name: name.to_owned(),
                                        kind: AllocAuditKind::UnsizedIntoBoxedSlice,
                                        detail: format!(
                                            "`{name}.into_boxed_slice()` on mutated Vec::new() without exact capacity"
                                        ),
                                    });
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    findings
}

/// Recursively audits all `.rs` and `.rt` files under `dir` (or a single file),
/// skipping symlinks, `target`, `.git`, `bazel-*`, `node_modules`, and `_archive`.
pub fn audit_vec_zero_realloc_dir(dir: &Path) -> Result<AllocAuditReport, String> {
    let files = collect_rust_files(dir, &[], false)?;
    let mut report = AllocAuditReport::default();
    for path in &files {
        let src = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        report.files_scanned += 1;
        report
            .findings
            .extend(audit_vec_zero_realloc_source(&path.display().to_string(), &src));
    }
    Ok(report)
}
