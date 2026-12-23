//! Zen/Xeon microarchitectural performance linter (`PERF-04`, `PERF-05`).

use std::collections::{BTreeMap, BTreeSet};

use crate::audit::scanner::{
    LexTok, ModuleScan, ScannedFn, TokKind, id_at, is_id, is_sym, line_at, skip_pair,
    skip_to_lbrace,
};
use crate::fe::rattle::lint_nd::{
    RattleNdFinding, RattleNdRule, RattleNdSeverity, lint_rattle_nd_in_fn,
};

/// Microarchitectural performance rule code.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PerfRule {
    Perf04,
    Perf05,
    RattleNdBranchyMod,
    RattleNdSpillHazard,
    RattleNostdEffectLeak,
    RattleNdNoncanonicalIndex,
}

impl PerfRule {
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::Perf04 => "PERF-04",
            Self::Perf05 => "PERF-05",
            Self::RattleNdBranchyMod => "RATTLE_ND_BRANCHY_MOD",
            Self::RattleNdSpillHazard => "RATTLE_ND_SPILL_HAZARD",
            Self::RattleNostdEffectLeak => "RATTLE_NOSTD_EFFECT_LEAK",
            Self::RattleNdNoncanonicalIndex => "RATTLE_ND_NONCANONICAL_INDEX",
        }
    }
}

pub(crate) fn rattle_finding_to_perf(f: RattleNdFinding) -> PerfFinding {
    let rule = match f.rule {
        RattleNdRule::BranchyMod => PerfRule::RattleNdBranchyMod,
        RattleNdRule::SpillHazard => PerfRule::RattleNdSpillHazard,
        RattleNdRule::NostdEffectLeak => PerfRule::RattleNostdEffectLeak,
        RattleNdRule::NoncanonicalIndex => PerfRule::RattleNdNoncanonicalIndex,
    };
    let severity = match f.severity {
        RattleNdSeverity::Medium => PerfSeverity::Medium,
        RattleNdSeverity::High => PerfSeverity::High,
    };
    PerfFinding {
        file: f.file,
        line: f.line,
        end_line: f.end_line,
        fn_name: f.fn_name,
        rule,
        severity,
        penalty_cycles: f.penalty_cycles,
        summary: f.summary,
        suggestion: f.suggestion,
    }
}

/// Performance severity tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PerfSeverity {
    Low,
    Medium,
    High,
}

impl PerfSeverity {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

/// Microarchitectural Zen/Xeon performance finding (`PERF-04` / `PERF-05`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PerfFinding {
    pub file: String,
    pub line: usize,
    pub end_line: usize,
    pub fn_name: String,
    pub rule: PerfRule,
    pub severity: PerfSeverity,
    pub penalty_cycles: u64,
    pub summary: String,
    pub suggestion: String,
}

fn is_pow2_or_const_denom(toks: &[LexTok], idx: usize, consts: &BTreeMap<String, i64>) -> bool {
    let mut p = idx;
    while p < toks.len() && is_sym(toks, p, "(") {
        p += 1;
    }
    match toks.get(p).map(|t| &t.kind) {
        Some(TokKind::Int(v, _)) => *v > 0 && v.is_power_of_two(),
        Some(TokKind::Ident(id)) => {
            if let Some(&c) = consts.get(id) {
                c > 0 && (c as u64).is_power_of_two()
            } else {
                id.bytes()
                    .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
            }
        }
        _ => false,
    }
}

fn is_serial_bit_loop(
    toks: &[LexTok],
    hdr_s: usize,
    hdr_e: usize,
    body_s: usize,
    body_e: usize,
) -> bool {
    let is_8_range = toks[hdr_s..hdr_e.min(toks.len())].windows(3).any(|w| {
        matches!(
            (&w[0].kind, &w[1].kind, &w[2].kind),
            (TokKind::Int(0, _), TokKind::Sym(".."), TokKind::Int(8, _))
                | (TokKind::Int(0, _), TokKind::Sym("..="), TokKind::Int(7, _))
        )
    });
    if !is_8_range {
        return false;
    }
    let slice = &toks[body_s..body_e.min(toks.len())];
    let has_shift = slice.iter().any(|t| t.is_sym("<<") || t.is_sym(">>"));
    let has_bit_mask = slice.windows(2).any(|w| {
        matches!(
            (&w[0].kind, &w[1].kind),
            (TokKind::Sym("&"), TokKind::Int(1, _))
        )
    });
    has_shift && has_bit_mask
}

fn has_data_dependent_recurrence(
    toks: &[LexTok],
    body_s: usize,
    body_e: usize,
) -> Option<(usize, String, String)> {
    let lim = body_e.min(toks.len());
    let has_prefetch =
        (body_s..lim).any(|k| id_at(toks, k).is_some_and(|w| w.contains("prefetch")));
    if has_prefetch {
        return None;
    }
    let mut k = body_s;
    while k + 4 < lim {
        if let Some(lhs) = id_at(toks, k) {
            if is_sym(toks, k + 1, "=") {
                if let Some(arr) = id_at(toks, k + 2) {
                    if is_sym(toks, k + 3, "[") {
                        let end_br = skip_pair(toks, k + 3, "[", "]").min(lim);
                        let self_ref =
                            (k + 4..end_br.saturating_sub(1)).any(|q| is_id(toks, q, lhs));
                        if self_ref {
                            return Some((toks[k].line, arr.to_owned(), lhs.to_owned()));
                        }
                    }
                }
            }
        }
        k += 1;
    }
    None
}

pub(crate) fn scan_perf_in_fn(
    file: &str,
    scan: &ModuleScan,
    func: &ScannedFn,
    is_nostd_mod: bool,
    out: &mut Vec<PerfFinding>,
) {
    let mut rattle_out = Vec::new();
    lint_rattle_nd_in_fn(file, scan, func, is_nostd_mod, &mut rattle_out);
    for rf in rattle_out {
        out.push(rattle_finding_to_perf(rf));
    }
    if func.is_const {
        return;
    }
    let toks = &scan.toks;
    let (bs, be) = func.body_range;
    let lim = be.min(toks.len());
    let mut loop_depth = 0usize;
    let mut brace_stack: Vec<bool> = Vec::new();
    let mut pending_loop = false;
    let mut seen_p4 = BTreeSet::new();
    let mut seen_p5 = BTreeSet::new();

    let mut i = bs;
    while i < lim {
        if let Some(w) = id_at(toks, i) {
            if matches!(w, "for" | "while" | "loop") {
                let hb = skip_to_lbrace(toks, i + 1, lim);
                let b_close = if hb < lim {
                    skip_pair(toks, hb, "{", "}").min(lim)
                } else {
                    lim
                };
                let l_start = toks[i].line;
                let l_end = line_at(toks, b_close.saturating_sub(1), l_start).max(l_start);
                if loop_depth >= 1
                    && is_serial_bit_loop(toks, i + 1, hb, hb + 1, b_close.saturating_sub(1))
                    && seen_p4.insert(l_start)
                {
                    out.push(PerfFinding {
                        file: file.to_owned(),
                        line: l_start,
                        end_line: l_end,
                        fn_name: func.full_name.clone(),
                        rule: PerfRule::Perf04,
                        severity: PerfSeverity::High,
                        penalty_cycles: 180u64.saturating_mul((loop_depth + 1) as u64),
                        summary: format!("{} (nested 8-bit serial bit loop)", func.full_name),
                        suggestion: "Replace serial 8-bit loop with nibble LUT or parallel mask"
                            .to_owned(),
                    });
                }
                if let Some((rline, arr, lhs)) =
                    has_data_dependent_recurrence(toks, hb + 1, b_close.saturating_sub(1))
                {
                    if seen_p5.insert(rline) {
                        out.push(PerfFinding {
                            file: file.to_owned(),
                            line: rline,
                            end_line: l_end,
                            fn_name: func.full_name.clone(),
                            rule: PerfRule::Perf05,
                            severity: PerfSeverity::High,
                            penalty_cycles: 200u64.saturating_mul((loop_depth + 1) as u64),
                            summary: format!(
                                "{} (data-dependent recurrence {lhs} = {arr}[...{lhs}...])",
                                func.full_name
                            ),
                            suggestion: "Bound step in L2-resident table or add prefetcht0"
                                .to_owned(),
                        });
                    }
                }
                pending_loop = true;
                i += 1;
                continue;
            }
        }
        match toks[i].kind {
            TokKind::Sym("{") => {
                brace_stack.push(pending_loop);
                if pending_loop {
                    loop_depth += 1;
                    pending_loop = false;
                }
            }
            TokKind::Sym("}") => {
                if brace_stack.pop().unwrap_or(false) {
                    loop_depth = loop_depth.saturating_sub(1);
                }
            }
            TokKind::Sym("/" | "%" | "/=" | "%=") if loop_depth >= 1 => {
                let prev_val = i > bs
                    && matches!(
                        toks[i - 1].kind,
                        TokKind::Ident(_) | TokKind::Int(..) | TokKind::Sym(")" | "]")
                    );
                let is_shift_pow2 = is_sym(toks, i + 1, "(")
                    && matches!(toks.get(i + 2).map(|t| &t.kind), Some(TokKind::Int(1, _)))
                    && is_sym(toks, i + 3, "<<");
                let lno = toks[i].line;
                if prev_val
                    && !is_shift_pow2
                    && !is_pow2_or_const_denom(toks, i + 1, &scan.consts)
                    && seen_p4.insert(lno)
                {
                    out.push(PerfFinding {
                        file: file.to_owned(),
                        line: lno,
                        end_line: lno,
                        fn_name: func.full_name.clone(),
                        rule: PerfRule::Perf04,
                        severity: if loop_depth == 1 {
                            PerfSeverity::Medium
                        } else {
                            PerfSeverity::High
                        },
                        penalty_cycles: 120u64.saturating_mul(loop_depth as u64),
                        summary: format!(
                            "{} (runtime non-pow2 div/mod inside loop depth {})",
                            func.full_name, loop_depth
                        ),
                        suggestion:
                            "Replace runtime div/mod with Barrett multiply-shift or power-of-2 mask"
                                .to_owned(),
                    });
                }
            }
            _ => {}
        }
        i += 1;
    }
}
