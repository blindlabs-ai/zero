//! ABI register preference tables and architecture pool constants for chordal RA.

pub(crate) const X86_ABI_ARG_LOGICAL: [u8; 6] = [4, 3, 2, 1, 5, 6];
pub(crate) const X86_ABI_RET_LOGICAL: [u8; 2] = [0, 2];
pub(crate) const X86_SYSV_FRAME_PTR_GPR: u8 = 9;
pub(crate) const X86_HOST_TABLE_GPR: u8 = 13;
pub(crate) const X86_SYSV_MAX_REG_ARGS: usize = 6;

pub(crate) const X86_AVX2_VEC_COUNT: u8 = 16;
pub(crate) const VEC_32_COUNT: u8 = 32;
pub(crate) const AARCH64_LOW_VEC_END: u8 = 8;
pub(crate) const AARCH64_HIGH_VEC_START: u8 = 16;
pub(crate) const AARCH64_CALLEE_VEC_START: u8 = 8;
pub(crate) const AARCH64_CALLEE_VEC_END: u8 = 15;
