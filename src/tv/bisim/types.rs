//! Core types and contracts for `QF_BV` symbolic loop-step bisimulation.

use crate::tv::smt2::{SmtBuilder, TvVerdict};

/// How the incoming 64-bit scalar accumulator `acc_0` is seeded into machine state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccInMode {
    /// No loop-carried accumulator (stateless per-chunk map or bitmask scan).
    Zero,
    /// Full 64-bit `acc_0` placed in GPR `reg`.
    Gpr64(u8),
    /// Low 32 bits `acc_0[31:0]` zero-extended into GPR `reg`.
    Gpr32(u8),
    /// Low 32 bits `acc_0[31:0]` placed in lane 0 of YMM `reg` (upper bits zeroed).
    YmmLane0U32(u8),
    /// Full 64-bit `acc_0` placed in lane 0 of YMM `reg` (upper bits zeroed).
    YmmLane0U64(u8),
}

/// Pure `QF_BV` input/preheader layout for one `W`-element vector loop step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepInputLayout {
    /// Input element width in bits (`8`, `16`, `32`, or `64`).
    pub elem_bits: u8,
    /// Number of sequential scalar elements `W` covered by one vector step.
    pub elem_count: usize,
    /// GPR holding the base pointer to the `W`-element symbolic input slice.
    pub in_ptr_reg: u8,
    /// Optional GPR holding the base pointer to the symbolic output byte slice.
    pub out_ptr_reg: Option<u8>,
    /// Number of output bytes written by one step (`0` for accumulator-only steps).
    pub out_bytes_len: usize,
    /// How incoming `acc_0 : (_ BitVec 64)` enters the vector machine state.
    pub acc_in_mode: AccInMode,
    /// Optional extra symbolic scalar input `(gpr, bit_width)` (e.g. `target` byte).
    pub extra_sym: Option<(u8, u16)>,
    /// Optional loop-preheader constant YMM registers `(ymm_idx, 32_bytes_le)`.
    pub preload_ymms: Vec<(u8, [u8; 32])>,
    /// Optional read-only constant byte buffers bound to GPRs `(gpr_idx, bytes)`.
    pub const_bufs: Vec<(u8, Vec<u8>)>,
}

/// Associative / monoid scalar step operator applied `W` times sequentially.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarFoldOp {
    BitOr,
    BitAnd,
    BitXor,
    AddU32,
    AddU64,
    PopcntAddU64,
    HighBitOr,
}

/// Reference `W`-step scalar specification for symbolic bisimulation.
#[derive(Clone, Debug)]
pub enum ScalarStepSpec {
    /// `W` sequential scalar fold steps: `acc_{i+1} = op(acc_i, elem_i)`.
    Fold(ScalarFoldOp),
    /// `W` sequential equality comparisons building a `W`-bit mask in `u64`:
    /// `mask_{i+1} = mask_i | ite(elem_i == extra[elem_bits-1:0], 1 << i, 0)`.
    EqBitmask,
    /// `W` sequential byte-to-2-ASCII-hex-byte conversions (`out[2*i..2*i+2]`).
    HexEncode,
    /// `W` sequential byte-to-popcount-byte conversions (`out[i] = popcnt8(b_i)`).
    PopcntByteMap,
    /// Custom per-element pure `QF_BV` fold step `(builder, acc64, elem, idx, extra) -> next_acc64`.
    CustomFold(fn(&mut SmtBuilder, &str, &str, usize, Option<&str>) -> String),
}

/// Which post-state observation is equated between vector bytes and `W` scalar steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BisimTarget {
    /// Compare full 64-bit value of GPR `reg`.
    Gpr64(u8),
    /// Compare low 32 bits of GPR `reg`.
    Gpr32(u8),
    /// Compare all `out_bytes_len` bytes written to `out_ptr_reg`.
    OutBufBytes,
}

/// Result returned by [`crate::bisim::verify_step_bisim`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BisimReport {
    pub verdict: TvVerdict,
    pub decoded_insns: usize,
    pub chunk_elems: usize,
    pub elem_bits: u8,
    pub z3_ms: u64,
    pub smt2_bytes: usize,
}
