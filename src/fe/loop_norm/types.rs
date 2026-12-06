//! Public diagnostic and classification types for `zero-fe` counted-loop
//! normalization and `WhyNotFe` corpus funnel analysis.

/// Structured reason explaining why a Rust function was accepted natively or
/// lowered via opaque `Op::HostEffect` barriers by `zero-fe`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FeRejectionReason {
    /// Function lowered cleanly with zero `Op::HostEffect` nodes.
    SupportedNative,
    /// Contains a counted loop with residual unlowered `Op::HostEffect` barriers.
    HasCountedLoop,
    /// Trait dispatch, `impl Trait`, `dyn Trait`, or generic trait bounds.
    UnsupportedTraitDispatch,
    /// Closure literal or higher-order iterator combinator (`map`/`filter`/`fold`).
    UnsupportedClosure,
    /// Non-trivial `enum` / `Option` / `Result` pattern matching or destructuring.
    UnsupportedEnumMatch,
    /// Heap allocation or dynamic collection (`Vec`, `Box`, `String`, `HashMap`).
    UnsupportedHeapAlloc,
    /// `async`, `unsafe`, `extern`, or raw pointer operations.
    UnsupportedAsyncOrUnsafe,
    /// Generic type parameters, custom structs/enums, or unsupported scalar/slice types.
    UnsupportedGenericOrType,
    /// Unstructured or irreducible control flow (`loop`, labeled breaks, recursion).
    UnsupportedControlFlow,
    /// External function, method, or macro call lowered to `Op::HostEffect`.
    UnsupportedForeignCall,
    /// Lexical, syntactic, or structural parse failure in source or MIR.
    ParseOrSyntaxError,
}

const FE_REJECTION_REASON_NAMES: [&str; 11] = [
    "supported_native",
    "has_counted_loop",
    "unsupported_trait_dispatch",
    "unsupported_closure",
    "unsupported_enum_match",
    "unsupported_heap_alloc",
    "unsupported_async_or_unsafe",
    "unsupported_generic_or_type",
    "unsupported_control_flow",
    "unsupported_foreign_call",
    "parse_or_syntax_error",
];

impl FeRejectionReason {
    /// Returns the stable snake_case identifier for this classification variant.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        FE_REJECTION_REASON_NAMES[*self as usize]
    }
}

/// Per-function diagnostic summary emitted by `diagnose_fe_source` and
/// `diagnose_fe_function`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FeFuncDiagnostic {
    pub fn_name: String,
    pub is_native: bool,
    pub host_effect_count: usize,
    pub theta_count: usize,
    pub counted_loop_count: usize,
    pub reason: FeRejectionReason,
    pub detail: String,
}
