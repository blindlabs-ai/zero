//! `zero-audit`: Crate-scale static safety, async FSM, supply-chain DAG,
//! and proof-carrying kernel audit driver over `zero-ir`, `zero-fe`,
//! `zero-opt`, `zero-asm`, and `zero-tcb`.

#![forbid(unsafe_code)]

pub mod catalyze;
pub mod dep_graph;
pub mod lint;
pub mod poll_mealy;
pub mod scanner;
pub mod tissue;
pub mod zipf;

pub use crate::ir::EffectClass;
pub use catalyze::{
    AuditEffectSummary, BlockerEntry, BlockerKind, CatalyzeOptions, CatalyzeReport,
    CompiledKernelCert, FrontendTier, catalyze_dir, catalyze_source,
};
pub use dep_graph::{
    DepAuditOptions, DepCrateAuditRow, DepCrateNode, DepGraphReport, DepOrigin, DepStatus,
    LockSha256Status, SupplyChainFinding, audit_dep_graph, dep_graph_exit_code, resolve_dep_graph,
};
pub use lint::{
    LintFinding, LintKind, LintOptions, LintReport, PerfFinding, PerfRule, PerfSeverity, Severity,
    scan_crate_dir_with_opts, scan_rust_source_with_opts,
};
pub use poll_mealy::{
    MAX_POLL_MEALY_REGS, POLL_MEALY_CACHE_LINE_BYTES, PinnedCoroutineSummary, PollFinding,
    PollMealyFrame, PollMealyReport, PollStep, verify_poll_mealy_source,
};
pub use scanner::{
    EnumDecl, LexTok, ModuleScan, ScannedFn, StructDecl, TokKind, collect_rust_files, lex_rust,
    load_crate_sources, mask_rust_source, scan_module_items,
};
pub use tissue::{
    TissueClassification, TissueKind, classify_function, has_disqualifying_kernel_ast,
};
pub use zipf::{
    DEFAULT_TOP_K, FileTailEntry, TAIL_TOP_K, ZipfBucket, ZipfConfig, ZipfProfileReport,
    run_zipf_profile,
};
