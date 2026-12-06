//! Shared constants for general RVSDG region lowering.

/// Maximum recursion depth when probing zero-extended boolean casts.
pub(super) const BOOL_CAST_PROBE_DEPTH: u8 = 3;

/// Default SIMD lane count emitted by `StorePack` for `Op::NarrowPack`.
pub(super) const NARROW_PACK_LANES: u8 = 16;
