//! Unified Anti-Goodhart Measurement & Strong-Convergence Scorecard suite.

#![forbid(unsafe_code)]

pub mod cli;
pub mod dudect;
mod dudect_c;
pub mod funnel;
pub mod runner;
pub mod tri_regime;
pub mod types;
pub mod winsor;

pub use cli::{ScorecardCliAction, run_scorecard_cli_action, try_parse_scorecard_cli};
pub use dudect::{
    AGDA_4_SHA256_LOCKS, LEAN_6_SHA256_LOCKS, format_full_chain_tcb, run_check_tcb_full_chain,
    verify_host_call_trampoline_gate, verify_workspace_agda_digests, verify_workspace_lean_digests,
};
pub use funnel::{compute_corpus_funnel, format_corpus_funnel};
pub use runner::{
    DualHonestScorecardMetrics, MIN_MONOID_SUPPORT_P_SUP, MonoidFuzzEvalInput,
    UNVERIFIED_ZERO_SUPPORT_BANNER, dual_honest_scorecard_metrics, evaluate_monoid_fuzz_support,
    evaluate_zero_scorecard_gates, execute_zero_scorecard, format_commutator_audit_report,
    format_monoid_fuzz_report, format_zero_scorecard, monoid_support_banner,
};
pub use tri_regime::{
    classify_tri_regime_functions, evaluate_tri_regime_holdout, format_soma_exec_slice,
    format_tri_regime_slice, function_has_guarded_bailout_tag, verify_function_tcb_unmodified,
    verify_guarded_bailout_lean_digest,
};
pub use types::{
    CorpusFunnelReport, CorpusTriRegimeCounts, DudectProbeResult, FullChainTcbReport,
    FunnelStageCounts, RejectionBucket, ScorecardCommutator, ScorecardCorpusFunnel,
    ScorecardMonoidFuzz, ScorecardSomaExec, ScorecardSqBench, ScorecardTriRegimeHoldout,
    ZeroScorecard,
};
pub use winsor::{
    DEFAULT_WINSOR_CAP, DUDECT_T_THRESHOLD, dudect_trimmed_welch_t, min_and_p10_ratio, raw_geomean,
    weighted_geomean_capped, welch_t_abs, winsorized_geomean,
};
