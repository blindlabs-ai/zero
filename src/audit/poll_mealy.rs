//! Unified `async fn` / `.await` / `Future::poll` finite-state transition
//! and cross-`.await` `&mut` / guard verifier (`PollMealyFrame`).

use std::collections::BTreeSet;

use crate::audit::scanner::{LexTok, ScannedFn, TokKind, id_at, is_id, is_sym, scan_module_items};

/// Maximum scalar state registers carried in a single 64-byte L1D cache-line `PollMealyFrame`.
pub const MAX_POLL_MEALY_REGS: usize = 7;

/// L1D cache-line size in bytes for `PollMealyFrame<W>`.
pub const POLL_MEALY_CACHE_LINE_BYTES: usize = 64;

/// Cache-line-aligned pinned coroutine state frame (`8 + 8 * W` bytes; `64 B` at `W = 7`).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PollMealyFrame<const W: usize> {
    pub state_tag: u32,
    pub io_credit: u32,
    pub regs: [u64; W],
}

const _: () = assert!(core::mem::size_of::<PollMealyFrame<MAX_POLL_MEALY_REGS>>() == 64);
const _: () = assert!(core::mem::align_of::<PollMealyFrame<MAX_POLL_MEALY_REGS>>() == 64);

impl<const W: usize> PollMealyFrame<W> {
    /// Construct a cold-start `PollMealyFrame` at `state_tag = 0`.
    #[must_use]
    pub const fn new(io_credit: u32) -> Self {
        Self {
            state_tag: 0,
            io_credit,
            regs: [0u64; W],
        }
    }

    /// True iff `8 + 8 * W <= 64`, guaranteeing single-cache-line residency.
    #[must_use]
    pub const fn fits_single_cache_line() -> bool {
        W <= MAX_POLL_MEALY_REGS
    }
}

/// Deterministic Mealy transition output of a single non-blocking `poll` step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PollStep {
    YieldIo {
        next_tag: u32,
        op_kind: u16,
        buf_len: u16,
    },
    ReadyOk {
        ret_bits: u64,
    },
    ReadyErr {
        err_code: u32,
    },
}

/// Verification finding emitted for an `async fn` or `Future::poll` state machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PollFinding {
    pub file: String,
    pub fn_name: String,
    pub line: usize,
    pub kind: String,
    pub detail: String,
    pub is_error: bool,
}

/// Static cross-yield summary of one `async fn` or `Future::poll` state machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PinnedCoroutineSummary {
    pub fn_name: String,
    pub line: usize,
    pub segment_count: usize,
    pub await_points: usize,
    pub state_scalars: usize,
    pub frame_bytes: usize,
    pub fits_cache_line: bool,
    pub invalidated_across_yield: Vec<String>,
    pub mut_across_await: Vec<String>,
    pub poll_transitions: usize,
}

/// Aggregated report produced by `verify_poll_mealy_source`.
#[derive(Clone, Debug, Default)]
pub struct PollMealyReport {
    pub async_fns_scanned: usize,
    pub poll_fns_scanned: usize,
    pub summaries: Vec<PinnedCoroutineSummary>,
    pub findings: Vec<PollFinding>,
}

impl PollMealyReport {
    #[must_use]
    pub fn error_count(&self) -> usize {
        self.findings.iter().filter(|f| f.is_error).count()
    }

    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.error_count() == 0
    }
}

fn is_poll_fn(toks: &[LexTok], func: &ScannedFn) -> bool {
    if func.short_name != "poll" {
        return false;
    }
    let (ps, pe) = func.params_range;
    let (rs, re) = func.ret_range;
    (ps..pe.min(toks.len())).any(|k| is_id(toks, k, "Context"))
        || (rs..re.min(toks.len())).any(|k| is_id(toks, k, "Poll"))
}

fn collect_await_indices(toks: &[LexTok], bs: usize, be: usize) -> Vec<usize> {
    let mut out = Vec::new();
    let lim = be.min(toks.len());
    let mut i = bs;
    while i + 1 < lim {
        if is_sym(toks, i, ".") && is_id(toks, i + 1, "await") {
            out.push(i);
            i += 2;
        } else {
            i += 1;
        }
    }
    out
}

fn collect_idents_in(toks: &[LexTok], s: usize, e: usize) -> BTreeSet<String> {
    let mut set = BTreeSet::new();
    for k in s..e.min(toks.len()) {
        if let TokKind::Ident(id) = &toks[k].kind {
            if !matches!(
                id.as_str(),
                "let"
                    | "mut"
                    | "if"
                    | "else"
                    | "match"
                    | "for"
                    | "while"
                    | "loop"
                    | "return"
                    | "break"
                    | "continue"
                    | "await"
                    | "true"
                    | "false"
                    | "Some"
                    | "None"
                    | "Ok"
                    | "Err"
                    | "self"
                    | "Self"
            ) {
                set.insert(id.clone());
            }
        }
    }
    set
}

fn collect_local_decls(toks: &[LexTok], s: usize, e: usize) -> Vec<(String, bool, usize)> {
    // Returns (var_name, is_mut_ref_or_lock_guard, line)
    let mut decls = Vec::new();
    let lim = e.min(toks.len());
    let mut i = s;
    while i + 2 < lim {
        if is_id(toks, i, "let") {
            let mut k = i + 1;
            if is_id(toks, k, "mut") {
                k += 1;
            }
            if let Some(vname) = id_at(toks, k) {
                let mut eq_idx = k + 1;
                while eq_idx < lim && !is_sym(toks, eq_idx, "=") && !is_sym(toks, eq_idx, ";") {
                    eq_idx += 1;
                }
                let mut semi = eq_idx;
                while semi < lim && !is_sym(toks, semi, ";") {
                    semi += 1;
                }
                let is_mut_borrow_or_guard = (eq_idx..semi).any(|q| {
                    (is_sym(toks, q, "&") && is_id(toks, q + 1, "mut"))
                        || id_at(toks, q).is_some_and(|m| {
                            matches!(m, "borrow_mut" | "lock" | "write" | "try_lock")
                        })
                });
                decls.push((vname.to_owned(), is_mut_borrow_or_guard, toks[i].line));
            }
        }
        i += 1;
    }
    decls
}

fn segment_mutates_container(toks: &[LexTok], s: usize, e: usize, var: &str) -> bool {
    let lim = e.min(toks.len());
    let mut i = s;
    while i + 2 < lim {
        if is_id(toks, i, var) && is_sym(toks, i + 1, ".") {
            if let Some(m) = id_at(toks, i + 2) {
                if matches!(
                    m,
                    "clear"
                        | "truncate"
                        | "push"
                        | "pop"
                        | "resize"
                        | "drain"
                        | "split_off"
                        | "swap_remove"
                        | "set_len"
                ) {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

fn segment_indexes_container(toks: &[LexTok], s: usize, e: usize, var: &str) -> bool {
    let lim = e.min(toks.len());
    (s..lim.saturating_sub(1)).any(|i| is_id(toks, i, var) && is_sym(toks, i + 1, "["))
}

fn analyze_async_fn(
    file: &str,
    toks: &[LexTok],
    func: &ScannedFn,
    awaits: &[usize],
    findings: &mut Vec<PollFinding>,
) -> PinnedCoroutineSummary {
    let (bs, be) = func.body_range;
    let lim = be.min(toks.len());

    let mut seg_bounds = Vec::with_capacity(awaits.len() + 1);
    let mut cur = bs;
    for &aw in awaits {
        seg_bounds.push((cur, aw));
        cur = (aw + 2).min(lim);
    }
    seg_bounds.push((cur, lim));

    let seg_idents: Vec<BTreeSet<String>> = seg_bounds
        .iter()
        .map(|&(s, e)| collect_idents_in(toks, s, e))
        .collect();

    let mut mut_across_await = Vec::new();
    let mut invalidated_across_yield = Vec::new();
    let mut live_scalars = BTreeSet::new();

    // Collect parameter names (including `&mut` slices/buffers).
    let mut mut_params = BTreeSet::new();
    let (ps, pe) = func.params_range;
    for k in ps..pe.min(toks.len()) {
        if is_sym(toks, k, "&") && is_id(toks, k + 1, "mut") {
            let mut back = k;
            while back > ps && !is_sym(toks, back, ":") {
                back -= 1;
            }
            if let Some(pname) = id_at(toks, back.saturating_sub(1)) {
                mut_params.insert(pname.to_owned());
            }
        }
    }

    for (seg_idx, &(ss, se)) in seg_bounds.iter().enumerate() {
        let decls = collect_local_decls(toks, ss, se);
        for (vname, is_mut_guard, vline) in decls {
            let used_later = seg_idents[seg_idx + 1..].iter().any(|s| s.contains(&vname));
            if used_later {
                live_scalars.insert(vname.clone());
                if is_mut_guard && !mut_across_await.contains(&vname) {
                    mut_across_await.push(vname.clone());
                    findings.push(PollFinding {
                        file: file.to_owned(),
                        fn_name: func.full_name.clone(),
                        line: vline,
                        kind: "MutGuardAcrossAwait".to_owned(),
                        detail: format!(
                            "local `&mut`/lock guard `{vname}` remains live across `.await`"
                        ),
                        is_error: false,
                    });
                }
            }
        }
        for pname in &mut_params {
            if segment_mutates_container(toks, ss, se, pname)
                && seg_idents[seg_idx + 1..].iter().any(|s| s.contains(pname))
                && seg_bounds[seg_idx + 1..]
                    .iter()
                    .any(|&(ns, ne)| segment_indexes_container(toks, ns, ne, pname))
            {
                if !invalidated_across_yield.contains(pname) {
                    invalidated_across_yield.push(pname.clone());
                    findings.push(PollFinding {
                        file: file.to_owned(),
                        fn_name: func.full_name.clone(),
                        line: func.line,
                        kind: "InvalidatedSliceAcrossAwait".to_owned(),
                        detail: format!(
                            "`&mut` container `{pname}` mutated before `.await` and indexed after `.await`"
                        ),
                        is_error: true,
                    });
                }
            }
        }
    }

    let state_scalars = live_scalars.len();
    let frame_bytes = 8usize.saturating_add(state_scalars.saturating_mul(8));
    let fits_cache_line = state_scalars <= MAX_POLL_MEALY_REGS;
    if !fits_cache_line {
        findings.push(PollFinding {
            file: file.to_owned(),
            fn_name: func.full_name.clone(),
            line: func.line,
            kind: "PollMealyFrameSpill".to_owned(),
            detail: format!(
                "{state_scalars} live state scalars across `.await` exceed {MAX_POLL_MEALY_REGS} ({frame_bytes} B > {POLL_MEALY_CACHE_LINE_BYTES} B)"
            ),
            is_error: false,
        });
    }

    PinnedCoroutineSummary {
        fn_name: func.full_name.clone(),
        line: func.line,
        segment_count: seg_bounds.len(),
        await_points: awaits.len(),
        state_scalars,
        frame_bytes,
        fits_cache_line,
        invalidated_across_yield,
        mut_across_await,
        poll_transitions: seg_bounds.len(),
    }
}

fn analyze_poll_fn(
    file: &str,
    toks: &[LexTok],
    func: &ScannedFn,
    findings: &mut Vec<PollFinding>,
) -> PinnedCoroutineSummary {
    let (bs, be) = func.body_range;
    let lim = be.min(toks.len());
    let mut ready_cnt = 0usize;
    let mut pending_cnt = 0usize;
    let mut has_match_or_if = false;
    let mut has_unbounded_loop = false;

    let mut i = bs;
    while i < lim {
        if let Some(id) = id_at(toks, i) {
            match id {
                "Ready" => ready_cnt += 1,
                "Pending" => pending_cnt += 1,
                "match" | "if" => has_match_or_if = true,
                "loop" => has_unbounded_loop = true,
                _ => {}
            }
        }
        i += 1;
    }

    if has_unbounded_loop && pending_cnt == 0 && ready_cnt == 0 {
        findings.push(PollFinding {
            file: file.to_owned(),
            fn_name: func.full_name.clone(),
            line: func.line,
            kind: "NonTerminatingPollLoop".to_owned(),
            detail: "`Future::poll` contains unbounded `loop` without `Poll::Ready`/`Poll::Pending` yield".to_owned(),
            is_error: true,
        });
    }

    let transitions = (ready_cnt + pending_cnt).max(usize::from(has_match_or_if));
    PinnedCoroutineSummary {
        fn_name: func.full_name.clone(),
        line: func.line,
        segment_count: transitions.max(1),
        await_points: 0,
        state_scalars: 0,
        frame_bytes: 8,
        fits_cache_line: true,
        invalidated_across_yield: Vec::new(),
        mut_across_await: Vec::new(),
        poll_transitions: transitions,
    }
}

/// Verifies every `async fn` and `Future::poll` finite-state machine in `src`.
#[must_use]
pub fn verify_poll_mealy_source(file: &str, src: &str, exclude_cfg_test: bool) -> PollMealyReport {
    let scan = scan_module_items(src, exclude_cfg_test);
    let mut report = PollMealyReport::default();

    for func in &scan.fns {
        let awaits = collect_await_indices(&scan.toks, func.body_range.0, func.body_range.1);
        if func.is_async || !awaits.is_empty() {
            report.async_fns_scanned += 1;
            let summary = analyze_async_fn(file, &scan.toks, func, &awaits, &mut report.findings);
            report.summaries.push(summary);
        } else if is_poll_fn(&scan.toks, func) {
            report.poll_fns_scanned += 1;
            let summary = analyze_poll_fn(file, &scan.toks, func, &mut report.findings);
            report.summaries.push(summary);
        }
    }

    report
}
