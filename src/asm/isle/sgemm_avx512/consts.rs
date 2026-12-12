//! Tile-geometry and scratch-panel constants for `sgemm_avx512`.

pub(super) const NR: i64 = 32;
pub(super) const NR_BYTES: i64 = NR * 4;

/// Scratch panel byte capacity (`KC * 32 * 4`) for `KC` k-rows of `B_pack`.
#[must_use]
pub(super) const fn panel_bytes(kc: i64) -> i64 {
    kc * NR_BYTES
}

/// Aligned scratch frame size in bytes (panel + 64-byte callee-saved GPR window).
#[must_use]
pub(super) const fn frame_bytes(kc: i64) -> u32 {
    (panel_bytes(kc) as u32) + 64
}
