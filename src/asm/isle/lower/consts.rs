//! Shared constants for general RVSDG region lowering.

/// Byte displacement from a slice data pointer to its stored length header.
pub(super) const SLICE_LEN_HEADER_DISP: i32 = -8;

/// Byte width of a 64-bit scalar memory access for slice headers.
pub(super) const SCALAR_MEM_BYTES: u8 = 8;

/// Maximum recursion depth when probing zero-extended boolean casts.
pub(super) const BOOL_CAST_PROBE_DEPTH: u8 = 3;

/// Default SIMD lane count emitted by `StorePack` for `Op::NarrowPack`.
pub(super) const NARROW_PACK_LANES: u8 = 16;
