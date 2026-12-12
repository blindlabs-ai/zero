//! Structural bounds and capacity constants for canonical RVSDG monoid
//! classification and vectorization planning.

/// Default AVX2 vector width in bytes (`256` bits).
pub const MONOID_VEC_WIDTH_32: u8 = 32;

/// SSE/fallback 128-bit vector width in bytes (`128` bits).
pub const MONOID_VEC_WIDTH_16: u8 = 16;

/// Maximum conjunctive loop-bound predicates unwrapped in `O(1)` per `Theta`.
pub const MAX_BOUND_CONJUNCTS: usize = 8;

/// Maximum distinct slice buffers tracked in a single `CanonMonoidPlan`.
pub const MAX_SLICE_ARGS: usize = 4;

/// Maximum depth when unwrapping casts, bounds checks, and invariant chains.
pub const MAX_UNWRAP_DEPTH: usize = 8;

/// Maximum guard-`Gamma` nesting depth descended around a counted `Theta` loop.
pub const MAX_OUTER_GAMMA_DEPTH: usize = 16;
