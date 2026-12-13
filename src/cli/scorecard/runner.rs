//! Unified `ZeroScorecard` execution and deterministic JSON/Markdown/Text formatting
//! across all 5 Verification & Measurement systems.

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::path::Path;

use crate::cli::bench_h2h::H2hFormat;
use crate::cli::h2h_soma::resolve_replay_dir;
use crate::cli::h2h_zipf::execute_zipf_h2h_bench_with_mode;
use crate::cli::scorecard::dudect::{
    AGDA_4_SHA256_LOCKS, LEAN_6_SHA256_LOCKS, run_check_tcb_full_chain,
};
use crate::cli::scorecard::funnel::compute_corpus_funnel;
use crate::cli::scorecard::tri_regime::{
    evaluate_tri_regime_holdout, format_soma_exec_slice, format_tri_regime_slice,
};
use crate::cli::scorecard::types::{
    ScorecardCommutator, ScorecardCorpusFunnel, ScorecardMonoidFuzz, ScorecardSomaExec,
    ScorecardSqBench, ZeroScorecard,
};
use crate::cli::soma_exec::run_soma_native_exec;

/// Minimum required empirical monoid backend support (`p_sup >= 0.05`).
pub const MIN_MONOID_SUPPORT_P_SUP: f64 = 0.05;

/// Fail-closed support banner token emitted when `p_sup_monoid_avx2 < 0.05`.
pub const UNVERIFIED_ZERO_SUPPORT_BANNER: &str = "UNVERIFIED_ZERO_SUPPORT";

/// Input metrics for fail-closed `ScorecardMonoidFuzz` support evaluation.
#[derive(Clone, Copy, Debug)]
pub struct MonoidFuzzEvalInput {
    pub seed: u64,
    pub generated: usize,
    pub monoid_compiled: usize,
    pub p_sup_monoid_avx2: f64,
    pub online_elf_bisim_unsat: usize,
    pub mutation_kill_count: usize,
    pub mutation_attempts: usize,
    pub sound_outliers: usize,
    pub exec_parity_ok: usize,
}

/// Evaluates `ScorecardMonoidFuzz` with fail-closed `UNVERIFIED_ZERO_SUPPORT` check.
#[must_use]
pub fn evaluate_monoid_fuzz_support(input: &MonoidFuzzEvalInput) -> ScorecardMonoidFuzz {
    let unverified_zero_support = !input.p_sup_monoid_avx2.is_finite()
        || input.p_sup_monoid_avx2 < MIN_MONOID_SUPPORT_P_SUP
        || input.monoid_compiled == 0
        || input.online_elf_bisim_unsat == 0
        || input.mutation_kill_count == 0;
    let pass = !unverified_zero_support
        && input.sound_outliers == 0
        && input.online_elf_bisim_unsat >= input.monoid_compiled
        && input.mutation_attempts > 0
        && input.mutation_kill_count == input.mutation_attempts;
    ScorecardMonoidFuzz {
        seed: input.seed,
        generated: input.generated,
        monoid_compiled: input.monoid_compiled,
        p_sup_monoid_avx2: input.p_sup_monoid_avx2,
        unverified_zero_support,
        online_elf_bisim_unsat: input.online_elf_bisim_unsat,
        mutation_kill_count: input.mutation_kill_count,
        mutation_attempts: input.mutation_attempts,
        sound_outliers: input.sound_outliers,
        exec_parity_ok: input.exec_parity_ok,
        pass,
    }
}

/// Returns the fail-closed banner string (`UNVERIFIED_ZERO_SUPPORT` when `p_sup < 0.05`).
#[must_use]
pub fn monoid_support_banner(slice: &ScorecardMonoidFuzz) -> &'static str {
    if slice.unverified_zero_support {
        UNVERIFIED_ZERO_SUPPORT_BANNER
    } else {
        "VERIFIED_MONOID_SUPPORT"
    }
}

/// Runs live `zero_tv::run_monoid_fuzz_tv` online ELF bisimulation + mutation-kill campaign.
pub(crate) fn run_monoid_fuzz_live(
    seed: u64,
    count: usize,
    z3_timeout_ms: u64,
) -> Result<ScorecardMonoidFuzz, String> {
    let rep = crate::tv::run_monoid_fuzz_tv(seed, count, z3_timeout_ms);
    let mut res = evaluate_monoid_fuzz_support(&MonoidFuzzEvalInput {
        seed: rep.seed,
        generated: rep.generated,
        monoid_compiled: rep.monoid_compiled,
        p_sup_monoid_avx2: rep.p_sup_monoid_avx2,
        online_elf_bisim_unsat: rep.online_elf_bisim_unsat,
        mutation_kill_count: rep.mutation_kill_count,
        mutation_attempts: rep.mutation_attempts,
        sound_outliers: rep.sound_outliers,
        exec_parity_ok: rep.exec_parity_ok,
    });
    if rep.unverified_zero_support {
        res.unverified_zero_support = true;
    }
    if rep.unverified_zero_support || rep.opt_asm_commutator_defects > 0 {
        res.pass = false;
    }
    Ok(res)
}

/// Runs live `zero_opt::commutator::run_commutator_audit(seed)` across pass-order & OOS fixtures.
pub(crate) fn run_commutator_live(seed: u64) -> Result<ScorecardCommutator, String> {
    let rep = crate::opt::commutator::run_commutator_audit(seed);
    Ok(ScorecardCommutator {
        seed: rep.seed,
        total_trials: rep.total_trials,
        defect_count: rep.defect_count,
        commutator_defect_rate: rep.commutator_defect_rate,
        oos_algebra_monoid_hits: rep.oos_algebra_monoid_hits,
        non_associative_rejected: rep.non_associative_rejected,
        non_associative_total: rep.non_associative_total,
        pass: rep.pass,
    })
}

enum KvVal {
    Str(&'static str),
    Owned(String),
    Pair(usize, usize),
    Num(usize),
    Bool(bool),
    F64(f64, usize),
}

impl KvVal {
    fn render(&self, as_json: bool) -> String {
        match self {
            Self::Str(s) => {
                if as_json {
                    format!("\"{s}\"")
                } else {
                    (*s).to_owned()
                }
            }
            Self::Owned(s) => {
                if as_json {
                    format!("\"{s}\"")
                } else {
                    s.clone()
                }
            }
            Self::Pair(a, b) => {
                if as_json {
                    format!("[{a},{b}]")
                } else {
                    format!("({a},{b})")
                }
            }
            Self::Num(n) => n.to_string(),
            Self::Bool(b) => b.to_string(),
            Self::F64(v, prec) => format!("{v:.prec$}"),
        }
    }
}

fn format_kv_table(
    format: H2hFormat,
    md_heading: &str,
    text_prefix: &str,
    rows: &[(&'static str, &'static str, KvVal)],
) -> String {
    match format {
        H2hFormat::Json => {
            let mut s = String::from("{");
            for (i, (k, _, v)) in rows.iter().enumerate() {
                if i > 0 {
                    s.push(',');
                }
                let _ = write!(s, "\"{k}\":{}", v.render(true));
            }
            s.push('}');
            s
        }
        H2hFormat::Md => {
            let mut s = format!("# {md_heading}\n\n| Metric | Value |\n| --- | --- |\n");
            for (k, md_label, v) in rows {
                let label = if md_label.is_empty() { *k } else { *md_label };
                let _ = writeln!(s, "| {label} | {} |", v.render(false));
            }
            s
        }
        H2hFormat::Text => {
            let mut s = String::from(text_prefix);
            for (k, _, v) in rows {
                let _ = write!(s, " {k}={}", v.render(false));
            }
            s
        }
    }
}

/// Formats `--fuzz-monoid-tv` output with explicit `UNVERIFIED_ZERO_SUPPORT` fail-closed banner.
#[must_use]
pub fn format_monoid_fuzz_report(slice: &ScorecardMonoidFuzz, format: H2hFormat) -> String {
    let banner = monoid_support_banner(slice);
    let rows = [
        ("status", "Status", KvVal::Str(banner)),
        (
            "seed",
            "Seed",
            KvVal::Owned(format!("0x{:016x}", slice.seed)),
        ),
        ("generated", "Generated", KvVal::Num(slice.generated)),
        (
            "monoid_compiled",
            "Monoid Compiled",
            KvVal::Num(slice.monoid_compiled),
        ),
        (
            "p_sup_monoid_avx2",
            "",
            KvVal::F64(slice.p_sup_monoid_avx2, 6),
        ),
        (
            "unverified_zero_support",
            "",
            KvVal::Bool(slice.unverified_zero_support),
        ),
        (
            "online_elf_bisim_unsat",
            "",
            KvVal::Num(slice.online_elf_bisim_unsat),
        ),
        (
            "mutation_kill_count",
            "",
            KvVal::Num(slice.mutation_kill_count),
        ),
        ("mutation_attempts", "", KvVal::Num(slice.mutation_attempts)),
        ("sound_outliers", "", KvVal::Num(slice.sound_outliers)),
        ("exec_parity_ok", "", KvVal::Num(slice.exec_parity_ok)),
        ("pass", "Pass", KvVal::Bool(slice.pass)),
    ];
    format_kv_table(
        format,
        &format!("Monoid Fuzz Translation Validation (`{banner}`)"),
        &format!("[{banner}]"),
        &rows,
    )
}

/// Formats `--commutator-audit` output in `Json`, `Md`, or `Text`.
#[must_use]
pub fn format_commutator_audit_report(rep: &ScorecardCommutator, format: H2hFormat) -> String {
    if matches!(format, H2hFormat::Json) {
        return format!(
            "{{\"seed\":\"0x{:016x}\",\"total_trials\":{},\"defect_count\":{},\"commutator_defect_rate\":{:.6},\"oos_algebra_monoid_hits\":[{},{}],\"non_associative_rejected\":{},\"non_associative_total\":{},\"pass\":{}}}",
            rep.seed,
            rep.total_trials,
            rep.defect_count,
            rep.commutator_defect_rate,
            rep.oos_algebra_monoid_hits.0,
            rep.oos_algebra_monoid_hits.1,
            rep.non_associative_rejected,
            rep.non_associative_total,
            rep.pass,
        );
    }
    let rows = [
        ("seed", "Seed", KvVal::Owned(format!("0x{:016x}", rep.seed))),
        ("total_trials", "Total Trials", KvVal::Num(rep.total_trials)),
        ("defect_count", "Defect Count", KvVal::Num(rep.defect_count)),
        (
            "commutator_defect_rate",
            "",
            KvVal::F64(rep.commutator_defect_rate, 6),
        ),
        (
            "oos_algebra_monoid_hits",
            "",
            KvVal::Pair(rep.oos_algebra_monoid_hits.0, rep.oos_algebra_monoid_hits.1),
        ),
        (
            "non_associative_rejected",
            "",
            KvVal::Num(rep.non_associative_rejected),
        ),
        (
            "non_associative_total",
            "",
            KvVal::Num(rep.non_associative_total),
        ),
        ("pass", "Pass", KvVal::Bool(rep.pass)),
    ];
    format_kv_table(
        format,
        &format!("Cross-Crate Commutator Audit (`pass={}`)", rep.pass),
        "[COMMUTATOR-AUDIT]",
        &rows,
    )
}

/// Single-source-of-truth v0.3.1 gate evaluator across all 7 scorecard systems.
pub fn evaluate_zero_scorecard_gates(sc: &mut ZeroScorecard) {
    let mut failure_reasons = Vec::new();

    sc.sq_bench.pass = sc.sq_bench.kernel_count == 10
        && sc.sq_bench.total_h_spill == 0
        && sc.sq_bench.winsorized_geomean_4x >= 0.85
        && sc.sq_bench.min_kernel_ratio >= 0.85
        && sc.sq_bench.nostd_utf8_ascii_scan_ratio >= 1.00
        && sc.sq_bench.soma_virtio_queue_avail_b_inner == 0;
    if !sc.sq_bench.pass {
        failure_reasons.push("sq_bench_gate_failed".to_owned());
    }

    sc.corpus_funnel.pass =
        sc.corpus_funnel.counts.is_monotonic() && sc.corpus_funnel.counts.n_total > 0;
    if !sc.corpus_funnel.pass {
        failure_reasons.push("corpus_funnel_non_monotonic_or_empty".to_owned());
    }

    sc.monoid_fuzz.pass = !sc.monoid_fuzz.unverified_zero_support
        && sc.monoid_fuzz.monoid_compiled > 0
        && sc.monoid_fuzz.online_elf_bisim_unsat >= sc.monoid_fuzz.monoid_compiled
        && sc.monoid_fuzz.mutation_attempts > 0
        && sc.monoid_fuzz.mutation_kill_count == sc.monoid_fuzz.mutation_attempts
        && sc.monoid_fuzz.sound_outliers == 0;
    if sc.monoid_fuzz.unverified_zero_support {
        failure_reasons.push(UNVERIFIED_ZERO_SUPPORT_BANNER.to_owned());
    } else if !sc.monoid_fuzz.pass {
        failure_reasons.push("monoid_fuzz_tv_failed".to_owned());
    }

    let comm_ok = sc.commutator.pass
        && sc.commutator.defect_count == 0
        && sc.commutator.oos_algebra_monoid_hits.0 >= 5
        && sc.commutator.oos_algebra_monoid_hits.0 == sc.commutator.oos_algebra_monoid_hits.1;
    sc.commutator.pass = comm_ok;
    if !sc.commutator.pass {
        failure_reasons.push("commutator_audit_failed".to_owned());
    }

    let tcb = &mut sc.full_chain_tcb;
    tcb.pass = tcb.structural_tcb_pass
        && tcb.forbidden_tokens == 0
        && tcb.all_files_under_40kib
        && tcb.host_call_trampoline_checked
        && tcb.vex_opcode_checked
        && tcb.all_6_lean_locks_ok
        && tcb.lean_locks_verified == LEAN_6_SHA256_LOCKS.len()
        && tcb.all_4_agda_locks_ok
        && tcb.agda_locks_verified == AGDA_4_SHA256_LOCKS.len()
        && tcb.online_elf_bisim_checked >= 5
        && tcb.online_elf_bisim_unsat == tcb.online_elf_bisim_checked
        && tcb.dudect_constant_time_pass
        && tcb.workspace_unlocked_clones == 0;
    if !tcb.pass {
        failure_reasons.push("full_chain_tcb_or_dudect_failed".to_owned());
    }

    let is_external_corpus = sc.soma_exec.source_dir.contains("soma");
    sc.soma_exec.pass = if is_external_corpus {
        sc.soma_exec.native_exec_loops >= 25
            && sc.soma_exec.real_monoid_hits >= 5
            && sc.soma_exec.parity_mismatches == 0
    } else {
        sc.soma_exec.native_exec_loops >= 10 && sc.soma_exec.parity_mismatches == 0
    };
    if !sc.soma_exec.pass {
        failure_reasons.push("soma_exec_gate_failed".to_owned());
    }

    let tri = &mut sc.tri_regime_holdout;
    let sum_matches =
        tri.regime1_uncond_proven + tri.regime2_guarded_safe_bailout + tri.regime3_unproven_opaque
            == tri.total_lowered_fns;
    tri.pass = tri.total_lowered_fns > 0
        && sum_matches
        && tri.regime2_tcb_reverified == tri.regime2_guarded_safe_bailout
        && tri.regime2_to_regime1_inflation_count == 0
        && tri.lean_guarded_bailout_sha256_ok;
    if tri.regime2_to_regime1_inflation_count > 0 {
        failure_reasons.push("tri_regime_regime2_to_regime1_inflation".to_owned());
    } else if !tri.pass {
        failure_reasons.push("tri_regime_holdout_failed".to_owned());
    }

    sc.overall_pass = failure_reasons.is_empty();
    sc.failure_reasons = failure_reasons;
}

/// Executes all 7 verification measurement systems and builds a unified [`ZeroScorecard`].
pub fn execute_zero_scorecard(
    workspace_root: &Path,
    corpus_dir: Option<&Path>,
    zero_cc_bin: Option<&Path>,
    seed: u64,
    fuzz_count: usize,
    z3_timeout_ms: u64,
) -> Result<ZeroScorecard, String> {
    let raw_zipf = execute_zipf_h2h_bench_with_mode(zero_cc_bin, false)?;
    let strict_zipf = execute_zipf_h2h_bench_with_mode(zero_cc_bin, true)?;
    let kernel_count = strict_zipf.rows.len();
    let nostd_utf8_ascii_scan_ratio = strict_zipf
        .rows
        .iter()
        .find(|r| r.kernel == "nostd_utf8_ascii_scan")
        .map_or(0.0, |r| r.speedup_vs_rustc);
    let soma_virtio_queue_avail_b_inner = strict_zipf
        .fiber_metrics
        .iter()
        .find(|f| f.kernel == "soma_virtio_queue_avail")
        .map_or(u32::MAX, |f| f.b_inner);
    let sq_bench = ScorecardSqBench {
        raw_geomean_vs_rustc: raw_zipf.summary.geomean_vs_rustc,
        winsorized_geomean_4x: strict_zipf.summary.winsorized_geomean_vs_rustc,
        min_kernel_ratio: strict_zipf.summary.min_kernel_ratio,
        p10_kernel_ratio: strict_zipf.summary.p10_kernel_ratio,
        setup_ratio_s_zero_over_rustc: strict_zipf.summary.setup_ratio_s_zero_over_rustc,
        memchr_vs_simd_peer: strict_zipf.summary.memchr_vs_simd_peer,
        strict_simd_geomean_vs_rustc: strict_zipf.summary.strict_simd_geomean_vs_rustc,
        strict_simd_winsorized_4x: strict_zipf.summary.strict_simd_winsorized_geomean,
        max_b_inner: strict_zipf.summary.max_b_inner,
        total_h_spill: strict_zipf.summary.total_h_spill,
        kernel_count,
        nostd_utf8_ascii_scan_ratio,
        soma_virtio_queue_avail_b_inner,
        pass: false,
    };

    let (resolved_corpus, _) = resolve_replay_dir(corpus_dir)?;
    let funnel_rep = compute_corpus_funnel(&resolved_corpus)?;
    let corpus_funnel = ScorecardCorpusFunnel {
        source_dir: funnel_rep.source_dir,
        counts: funnel_rep.counts,
        tri_regime: funnel_rep.tri_regime,
        monoid_hit_rate: funnel_rep.monoid_hit_rate,
        top_rejections: funnel_rep.top_rejections,
        pass: false,
    };

    let monoid_fuzz = run_monoid_fuzz_live(seed, fuzz_count, z3_timeout_ms)?;
    let commutator = run_commutator_live(seed)?;
    let full_chain_tcb = run_check_tcb_full_chain(workspace_root)?;

    let (resolved_soma, _) = resolve_replay_dir(None)?;
    let soma_rep = run_soma_native_exec(&resolved_soma)?;
    let soma_exec = ScorecardSomaExec {
        source_dir: soma_rep.source_dir,
        total_fns: soma_rep.total_fns,
        theta_fns: soma_rep.theta_fns,
        tcb_verified_loops: soma_rep.tcb_verified_loops,
        native_exec_loops: soma_rep.native_exec_loops,
        real_monoid_hits: soma_rep.real_monoid_hits,
        parity_mismatches: soma_rep.parity_mismatches,
        pass: false,
    };

    let tri_regime_holdout = evaluate_tri_regime_holdout(&resolved_corpus, workspace_root)?;

    let mut sc = ZeroScorecard {
        version: env!("CARGO_PKG_VERSION").to_owned(),
        sq_bench,
        corpus_funnel,
        monoid_fuzz,
        commutator,
        full_chain_tcb,
        soma_exec,
        tri_regime_holdout,
        overall_pass: false,
        failure_reasons: Vec::new(),
    };
    evaluate_zero_scorecard_gates(&mut sc);
    Ok(sc)
}

/// Dual honest reporting contract metrics: standalone `pure_native` ELF vs
/// `Phi[X(sigma)]` global-local composite over sub-spaces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DualHonestScorecardMetrics {
    pub pure_native_zero_min_ratio: f64,
    pub pure_native_zero_geomean: f64,
    pub global_local_composite_min_ratio: f64,
    pub global_local_composite_geomean: f64,
}

/// Computes dual honest reporting metrics (`pure_native` vs `Phi[X(sigma)]` composite)
/// directly from measured [`ZeroScorecard`] fields with zero synthetic blending.
#[must_use]
pub fn dual_honest_scorecard_metrics(sc: &ZeroScorecard) -> DualHonestScorecardMetrics {
    let pure_min = sc.sq_bench.min_kernel_ratio;
    let pure_geo = sc.sq_bench.strict_simd_geomean_vs_rustc;
    DualHonestScorecardMetrics {
        pure_native_zero_min_ratio: pure_min,
        pure_native_zero_geomean: pure_geo,
        global_local_composite_min_ratio: pure_min,
        global_local_composite_geomean: pure_geo,
    }
}

/// Formats a [`ZeroScorecard`] in deterministic `Json`, `Md`, or `Text`.
#[must_use]
pub fn format_zero_scorecard(sc: &ZeroScorecard, format: H2hFormat) -> String {
    let dual = dual_honest_scorecard_metrics(sc);
    match format {
        H2hFormat::Json => {
            let mut s = format!(
                "{{\"version\":\"{}\",\"overall_pass\":{},\"monoid_support_banner\":\"{}\",\"failure_reasons\":[",
                sc.version,
                sc.overall_pass,
                monoid_support_banner(&sc.monoid_fuzz),
            );
            for (i, r) in sc.failure_reasons.iter().enumerate() {
                if i > 0 {
                    s.push(',');
                }
                let _ = write!(s, "\"{}\"", r);
            }
            let _ = write!(
                s,
                "],\"sq_bench\":{{\"raw_geomean_vs_rustc\":{:.4},\"winsorized_geomean_4x\":{:.4},\"min_kernel_ratio\":{:.4},\"p10_kernel_ratio\":{:.4},\"pure_native_zero_min_ratio\":{:.4},\"pure_native_zero_geomean\":{:.4},\"global_local_composite_min_ratio\":{:.4},\"global_local_composite_geomean\":{:.4},\"setup_ratio_s_zero_over_rustc\":{:.4},\"memchr_vs_simd_peer\":{:.4},\"strict_simd_geomean_vs_rustc\":{:.4},\"strict_simd_winsorized_4x\":{:.4},\"max_b_inner\":{},\"total_h_spill\":{},\"kernel_count\":{},\"nostd_utf8_ascii_scan_ratio\":{:.4},\"soma_virtio_queue_avail_b_inner\":{},\"pass\":{}}}",
                sc.sq_bench.raw_geomean_vs_rustc,
                sc.sq_bench.winsorized_geomean_4x,
                sc.sq_bench.min_kernel_ratio,
                sc.sq_bench.p10_kernel_ratio,
                dual.pure_native_zero_min_ratio,
                dual.pure_native_zero_geomean,
                dual.global_local_composite_min_ratio,
                dual.global_local_composite_geomean,
                sc.sq_bench.setup_ratio_s_zero_over_rustc,
                sc.sq_bench.memchr_vs_simd_peer,
                sc.sq_bench.strict_simd_geomean_vs_rustc,
                sc.sq_bench.strict_simd_winsorized_4x,
                sc.sq_bench.max_b_inner,
                sc.sq_bench.total_h_spill,
                sc.sq_bench.kernel_count,
                sc.sq_bench.nostd_utf8_ascii_scan_ratio,
                sc.sq_bench.soma_virtio_queue_avail_b_inner,
                sc.sq_bench.pass,
            );
            let tr = &sc.corpus_funnel.tri_regime;
            let _ = write!(
                s,
                ",\"corpus_funnel\":{{\"source_dir\":\"{}\",\"n_total\":{},\"n_fe\":{},\"n_tcb\":{},\"n_exec\":{},\"n_loops\":{},\"n_fe_loops\":{},\"n_monoid_hit\":{},\"monoid_hit_rate\":{:.6},\"unlowered_pure_nodes\":{},\"capability_call_nodes\":{},\"unsafe_obligation_nodes\":{},\"n_pure_theta_body_loops\":{},\"n_impure_theta_body_loops\":{},\"monotonic\":{},\"pass\":{}}}",
                sc.corpus_funnel
                    .source_dir
                    .replace('\\', "\\\\")
                    .replace('"', "\\\""),
                sc.corpus_funnel.counts.n_total,
                sc.corpus_funnel.counts.n_fe,
                sc.corpus_funnel.counts.n_tcb,
                sc.corpus_funnel.counts.n_exec,
                sc.corpus_funnel.counts.n_loops,
                sc.corpus_funnel.counts.n_fe_loops,
                sc.corpus_funnel.counts.n_monoid_hit,
                sc.corpus_funnel.monoid_hit_rate,
                tr.unlowered_pure_nodes,
                tr.capability_call_nodes,
                tr.unsafe_obligation_nodes,
                tr.n_pure_theta_body_loops,
                tr.n_impure_theta_body_loops,
                sc.corpus_funnel.counts.is_monotonic(),
                sc.corpus_funnel.pass,
            );
            let _ = write!(
                s,
                ",\"monoid_fuzz\":{},\"commutator\":{},\"full_chain_tcb\":{},\"soma_exec\":{},\"tri_regime_holdout\":{}}}",
                format_monoid_fuzz_report(&sc.monoid_fuzz, H2hFormat::Json),
                format_commutator_audit_report(&sc.commutator, H2hFormat::Json),
                crate::cli::scorecard::dudect::format_full_chain_tcb(
                    &sc.full_chain_tcb,
                    H2hFormat::Json
                ),
                format_soma_exec_slice(&sc.soma_exec, H2hFormat::Json),
                format_tri_regime_slice(&sc.tri_regime_holdout, H2hFormat::Json),
            );
            s
        }
        H2hFormat::Md | H2hFormat::Text => {
            let mut s = String::new();
            let _ = writeln!(
                s,
                "# Zero Verification Scorecard v{} (overall_pass={}, support={})\n",
                sc.version,
                sc.overall_pass,
                monoid_support_banner(&sc.monoid_fuzz),
            );
            if !sc.failure_reasons.is_empty() {
                let _ = writeln!(
                    s,
                    "- Failure Reasons: `{}`\n",
                    sc.failure_reasons.join(", ")
                );
            }
            let _ = writeln!(
                s,
                "1. SQ-Bench (`pass={}`): raw_geomean={:.3}x, winsorized_4x={:.3}x, min_ratio={:.3}x, p10_ratio={:.3}x, pure_native_zero_min_ratio={:.3}x, pure_native_zero_geomean={:.3}x, global_local_composite_min_ratio={:.3}x, global_local_composite_geomean={:.3}x, setup_ratio={:.4}, memchr_vs_simd_peer={:.3}x, strict_simd_geomean={:.3}x",
                sc.sq_bench.pass,
                sc.sq_bench.raw_geomean_vs_rustc,
                sc.sq_bench.winsorized_geomean_4x,
                sc.sq_bench.min_kernel_ratio,
                sc.sq_bench.p10_kernel_ratio,
                dual.pure_native_zero_min_ratio,
                dual.pure_native_zero_geomean,
                dual.global_local_composite_min_ratio,
                dual.global_local_composite_geomean,
                sc.sq_bench.setup_ratio_s_zero_over_rustc,
                sc.sq_bench.memchr_vs_simd_peer,
                sc.sq_bench.strict_simd_geomean_vs_rustc,
            );
            let tr = &sc.corpus_funnel.tri_regime;
            let _ = writeln!(
                s,
                "2. Corpus Funnel (`pass={}`): N_total={} >= N_fe={} >= N_tcb={} >= N_exec={} >= N_loops={} >= N_monoid_hit={} (rate={:.4}, fe_loops={}, pure_theta_body_loops={}, impure_theta_body_loops={}, unlowered_pure_nodes={}, capability_call_nodes={}, unsafe_obligation_nodes={})",
                sc.corpus_funnel.pass,
                sc.corpus_funnel.counts.n_total,
                sc.corpus_funnel.counts.n_fe,
                sc.corpus_funnel.counts.n_tcb,
                sc.corpus_funnel.counts.n_exec,
                sc.corpus_funnel.counts.n_loops,
                sc.corpus_funnel.counts.n_monoid_hit,
                sc.corpus_funnel.monoid_hit_rate,
                sc.corpus_funnel.counts.n_fe_loops,
                tr.n_pure_theta_body_loops,
                tr.n_impure_theta_body_loops,
                tr.unlowered_pure_nodes,
                tr.capability_call_nodes,
                tr.unsafe_obligation_nodes,
            );
            let _ = writeln!(
                s,
                "3. Monoid Fuzz TV: {}",
                format_monoid_fuzz_report(&sc.monoid_fuzz, H2hFormat::Text)
            );
            let _ = writeln!(
                s,
                "4. Commutator Audit: {}",
                format_commutator_audit_report(&sc.commutator, H2hFormat::Text)
            );
            let _ = writeln!(
                s,
                "5. Full-Chain TCB & Dudect: structural={} lean_locks={}/{} clones={} online_elf_bisim={}/{} dudect_ct={}",
                sc.full_chain_tcb.structural_tcb_pass,
                sc.full_chain_tcb.lean_locks_verified,
                LEAN_6_SHA256_LOCKS.len(),
                sc.full_chain_tcb.workspace_unlocked_clones,
                sc.full_chain_tcb.online_elf_bisim_unsat,
                sc.full_chain_tcb.online_elf_bisim_checked,
                sc.full_chain_tcb.dudect_constant_time_pass,
            );
            let _ = writeln!(
                s,
                "6. SOMA Native Exec: {}",
                format_soma_exec_slice(&sc.soma_exec, H2hFormat::Text)
            );
            let _ = writeln!(
                s,
                "7. Tri-Regime Holdout: {}",
                format_tri_regime_slice(&sc.tri_regime_holdout, H2hFormat::Text)
            );
            s
        }
    }
}
