//! Constants, LUT payloads, and VEX tag markers for `monoid_avx2`.

/// Maximum safe GPR slots (`PhysReg::gpr(0..14)` maps cleanly onto `X86_GPR_TABLE`).
pub(super) const MAX_SAFE_GPR: u8 = 14;

/// Maximum safe vector registers (`ymm0..ymm13`, leaving `ymm14..ymm15` as scratch).
pub(super) const MAX_SAFE_VEC: u8 = 14;

/// Lowercase ASCII hex LUT bytes `0..8` (`"01234567"`).
pub(super) const HEX_LUT_LO: i64 = 0x3736_3534_3332_3130;

/// Lowercase ASCII hex LUT bytes `8..16` (`"89abcdef"`).
pub(super) const HEX_LUT_HI: i64 = 0x6665_6463_6261_3938;

/// Nibble popcount LUT bytes `0..8`.
pub(super) const POPCNT_LUT_LO: i64 = 0x0302_0201_0201_0100;

/// Nibble popcount LUT bytes `8..16`.
pub(super) const POPCNT_LUT_HI: i64 = 0x0403_0302_0302_0201;

/// Broadcast byte mask `0x0F` packed as 8 bytes in `i64`.
pub(super) const MASK_0F_I64: i64 = 0x0F0F_0F0F_0F0F_0F0F_u64 as i64;

/// Little-endian `u16` ramp `[0, 1, 2, 3]`.
pub(super) const RAMP_U16_0_3: i64 = 0x0003_0002_0001_0000;

/// Little-endian `u16` ramp `[4, 5, 6, 7]`.
pub(super) const RAMP_U16_4_7: i64 = 0x0007_0006_0005_0004;

/// Little-endian `u16` ramp `[8, 9, 10, 11]`.
pub(super) const RAMP_U16_8_11: i64 = 0x000B_000A_0009_0008;

/// Little-endian `u16` ramp `[12, 13, 14, 15]`.
pub(super) const RAMP_U16_12_15: i64 = 0x000F_000E_000D_000C;

/// `LoweredOp::Shuffle` `mask[1]` dispatch tag for `vpunpck*` / `vpsadbw`.
pub(super) const TAG_PACK_OR_SADBW: u8 = 0xA0;

/// `LoweredOp::Shuffle` `mask[1]` dispatch tag for `vpshufb`.
pub(super) const TAG_VPSHUFB: u8 = 0xB0;

/// `LoweredOp::Shuffle` `mask[1]` dispatch tag for `vinserti128`.
pub(super) const TAG_VINSERTI128: u8 = 0xC0;

/// Opcode `vpunpcklbw`.
pub(super) const OPC_VPUNPCKLBW: u8 = 0x60;

/// Opcode `vpunpcklwd`.
pub(super) const OPC_VPUNPCKLWD: u8 = 0x61;

/// Opcode `vpunpckhbw`.
pub(super) const OPC_VPUNPCKHBW: u8 = 0x68;

/// Opcode `vpunpckhwd`.
pub(super) const OPC_VPUNPCKHWD: u8 = 0x69;

/// Opcode `vpunpcklqdq`.
pub(super) const OPC_VPUNPCKLQDQ: u8 = 0x6C;

/// Opcode `vpsadbw`.
pub(super) const OPC_VPSADBW: u8 = 0xF6;
