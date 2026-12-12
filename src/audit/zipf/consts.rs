//! Constants and canonical blocker rules for the Zipfian narrow-body profiler.

/// Default number of ranked Zipfian blocker buckets to include in reports.
pub const DEFAULT_TOP_K: usize = 20;

/// Default number of spectral-edge tail-latency files to include in reports.
pub const TAIL_TOP_K: usize = 10;

/// Frontend tier prefixes emitted by `catalyze` blocker details.
pub(crate) const STAGE_PREFIXES: &[&str] =
    &["[kernel_fe] ", "[rustc_mir] ", "[permissive_source] "];

/// Pipeline stage rejection prefixes emitted by `catalyze::tiers`.
pub(crate) const REJECT_STAGES: &[&str] = &[
    "zero-opt rejected ",
    "zero-asm select_function rejected ",
    "zero-asm x86_64 emit rejected ",
    "zero-asm aarch64 emit rejected ",
    "zero-asm wasm32 emit rejected ",
    "zero-tcb verify_all rejected ",
];

/// Canonical pattern-to-template rules mapping noisy instance strings to Zipf buckets.
pub(crate) const CANONICAL_RULES: &[(&str, &str)] = &[
    ("duplicate destination PhysReg", "duplicate_dest_parmove"),
    ("conflicting sources", "conflicting_parmove_sources"),
    ("chordal RA spilled", "chordal_ra_hot_spill"),
    ("OOB fault at node", "oob_u64"),
    ("div/rem fault at node", "div_rem_fault"),
    ("shift fault at node", "shift_fault"),
    ("integer overflow at node", "integer_overflow"),
    ("aliasing violation at node", "aliasing_violation"),
    ("use-after-free at node", "use_after_free"),
    ("uninitialized read at node", "uninit_read"),
    ("double-free at node", "double_free"),
    ("hoisted op at node", "hoisted_past_guard"),
    ("off-by-one inclusive", "inclusive_len_loop_index"),
    ("unguarded runtime div/mod", "unguarded_runtime_div_mod"),
    ("unguarded shift amount", "unguarded_shift_amount"),
    (
        "unguarded parameter slice index",
        "unguarded_param_slice_index",
    ),
    ("unsafe block/fn or raw-pointer", "unsafe_or_raw_ptr"),
    ("async/.await or Future::poll", "async_poll_error"),
];
