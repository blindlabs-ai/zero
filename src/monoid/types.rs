//! Canonical typed algebraic plan, structural descriptor, and oracle traits
//! shared across `zero::opt::monoid_vec` and `zero::asm::isle::monoid_avx2`.

use std::collections::BTreeMap;

use crate::ir::{ElemTy, NodeId, ProofTier, RegionId, ValueDomain};

/// Optional fixpoint-backed bounds oracle passed by `zero::opt` without pulling
/// `crate::opt` into `crate::monoid`.
pub trait BoundsOracle {
    /// Returns the inferred `ValueDomain` for `nid`, if known.
    fn node_domain(&self, nid: NodeId) -> Option<&ValueDomain>;

    /// Returns `true` iff any region entry DBM proves `a <= b`.
    fn any_entry_dbm_le(&self, a: NodeId, b: NodeId) -> bool;
}

/// Associative reduction monoid operator supported by branchless SIMD folding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MonoidFoldOp {
    BitOr,
    BitAnd,
    BitXor,
    Add,
    Popcnt,
}

/// Scalar post-loop epilogue reduction applied after the vectorized `Theta` loop.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MonoidEpilogueOp {
    Identity = 0,
    HighBitZeroBool = 1,
    Rfc1071Fold16 = 2,
    FirstMatchIndexOrBound = 3,
    None = 4,
}

/// Pure structural classification of an eligible 1D counted `Op::Theta` loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MonoidVecKind {
    AssocFold {
        op: MonoidFoldOp,
        elem_bits: u8,
        acc_bits: u8,
        high_bit_only: bool,
    },
    BytePredScan {
        elem_bits: u8,
    },
    Lut16Map {
        in_elem_bits: u8,
        out_elem_bits: u8,
    },
    MaskedRingStride {
        op: MonoidFoldOp,
        elem_bits: u8,
        acc_bits: u8,
    },
}

/// Semantic per-byte transform applied to a loaded byte before two-buffer comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TwoBufByteTransform {
    Identity,
    AsciiLower,
    AsciiUpper,
}

impl TwoBufByteTransform {
    /// Applies this transform to a single unsigned byte.
    #[must_use]
    pub const fn apply_u8(self, b: u8) -> u8 {
        match self {
            Self::Identity => b,
            Self::AsciiLower => b.to_ascii_lowercase(),
            Self::AsciiUpper => b.to_ascii_uppercase(),
        }
    }
}

/// Canonical finite-basis byte-class predicate over `u8` (`[u64; 4]` truth table).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ByteClassPred {
    /// Dynamic runtime needle comparison (`b == needle` if `!negate`, `b != needle` if `negate`).
    DynamicEq { negate: bool },
    /// Small constant byte set (`len in 1..=4`).
    /// `hit_on_member == true`: early-exit when `b in bytes[..len]`.
    /// `hit_on_member == false`: continue when `b in bytes[..len]` (early-exit otherwise).
    ConstSet {
        bytes: [u8; 4],
        len: u8,
        hit_on_member: bool,
    },
    /// Contiguous unsigned byte range `[lo, hi]` with `0 <= hi - lo <= 254`.
    /// `hit_on_in_range == true`: early-exit when `lo <= b <= hi`.
    /// `hit_on_in_range == false`: continue when `lo <= b <= hi` (early-exit otherwise).
    Range {
        lo: u8,
        hi: u8,
        hit_on_in_range: bool,
    },
    /// Langdale-Lemire 2-nibble `vpshufb` LUT (`<= 8` distinct non-zero row classes).
    /// Byte `b` matches iff `(lo_lut[(b & 0xF) as usize] & hi_lut[(b >> 4) as usize]) != 0`.
    /// `hit_on_nonzero == true`: early-exit on match; `false`: continue on match.
    NibbleLut {
        lo_lut: [u8; 16],
        hi_lut: [u8; 16],
        hit_on_nonzero: bool,
    },
}

/// Buffer/slice argument accessed inside a certified monoid plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MonoidSliceArg {
    pub buf: u8,
    pub elem_ty: ElemTy,
    pub read_only: bool,
}

/// Located `Op::Theta` site plus bounded chain of outer guard `Op::Gamma`s.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThetaLoc {
    pub theta_node: NodeId,
    pub theta_body: RegionId,
    pub theta_inputs: Vec<NodeId>,
    pub outer_gamma: Option<NodeId>,
    pub outer_gamma_chain: Vec<(NodeId, usize)>,
    pub post_exit_gammas: Vec<NodeId>,
}

/// Structural inventory of loads, stores, inner gammas, and mutated slots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BodyInventory {
    pub loads: Vec<(u8, NodeId)>,
    pub stores: Vec<(u8, NodeId, NodeId)>,
    pub inner_gammas: Vec<NodeId>,
    pub mut_slots: Vec<usize>,
}

/// Early-exit `Gamma` continuation flag inside a `Theta` body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EarlyFlagSpec {
    pub gamma_node: NodeId,
    pub cont_br: usize,
    pub early_br: usize,
    pub flag_slot: Option<usize>,
    pub direct_cmp: Option<NodeId>,
}

/// Extracted induction variable and conjunctive upper bounds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IvSpec {
    pub iv_slot: usize,
    pub tb_i: NodeId,
    pub iv_stride: u8,
    pub init_val: i64,
    pub extra_iv_slots: Vec<(usize, NodeId)>,
    pub signed_cmp: bool,
    pub bound_nodes: Vec<NodeId>,
    pub early_flag: Option<EarlyFlagSpec>,
}

/// Canonical 4-drawer structural plan shared between `opt::monoid_vec` and `asm::isle::monoid_avx2`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanonMonoidPlan {
    pub kind: MonoidVecKind,
    pub loc: ThetaLoc,
    pub theta_body: RegionId,
    pub vec_width_bytes: u8,
    pub branchless_inner: bool,
    pub iv_slot: usize,
    pub tb_i: NodeId,
    pub init_iv: i64,
    pub iv_stride: u8,
    pub signed_cmp: bool,
    pub bound_nodes: Vec<NodeId>,
    pub dbm_bound_certified: bool,
    pub slice_args: Vec<MonoidSliceArg>,
    pub acc_slot: Option<usize>,
    pub init_acc: Option<NodeId>,
    pub init_acc_const: Option<i64>,
    pub target_node: Option<NodeId>,
    pub mask_node: Option<NodeId>,
    pub early_flag: Option<EarlyFlagSpec>,
    pub epilogue_op: MonoidEpilogueOp,
}

/// Structural plan for a 0D unrolled 8-byte nibble-to-hex LUT kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZeroDLut8Plan {
    pub in_buf: u8,
    pub out_buf: u8,
}

/// Canonical cross-crate quotient signature shared across `zero-opt`, `zero-asm`,
/// `zero-tv`, and `zero-cli` without modifying `zero-ir`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MonoidPlanSig {
    pub kind_tag: String,
    pub epilogue_tag: String,
    pub iv_stride: u8,
    pub slice_count: usize,
    pub branchless_inner: bool,
}

/// Closed structural rejection reason returned by `diagnose_monoid_eligibility`
/// and `classify_vec_algebra`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WhyNotMonoid {
    InvalidFunction = 0,
    NoCountedTheta = 1,
    UnsupportedMemoryEffect = 2,
    UnsupportedAliasing = 3,
    NonCanonicalInductionVar = 4,
    UnboundedOrUnsafeSlice = 5,
    NonAssociativeOp = 6,
    UnsupportedControlFlow = 7,
    MultiStateRecurrence = 8,
}

impl WhyNotMonoid {
    /// Stable kebab/snake tag string for `--corpus-funnel` histogram aggregation.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        const TAGS: [&str; 9] = [
            "invalid_function",
            "no_counted_theta",
            "unsupported_memory_effect",
            "unsupported_aliasing",
            "non_canonical_induction_var",
            "unbounded_or_unsafe_slice",
            "non_associative_op",
            "unsupported_control_flow",
            "multi_state_recurrence",
        ];
        TAGS[*self as usize]
    }
}

/// Extended associative fold operator supported by compositional `VecAlgebraPlan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AlgebraFoldOp {
    Add,
    Mul,
    BitOr,
    BitAnd,
    BitXor,
    Min,
    Max,
    Popcnt,
}

/// Coupled Adler-32 feed coefficients for `s2 += k_next1 * next1 + k_tb1 * tb1 + c_off`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdlerSpec {
    pub k_next1: i64,
    pub k_tb1: i64,
    pub c_off: i64,
}

/// Canonical compositional `VecAlgebra` combinator variant shared across `opt` and `asm`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CanonVecAlgebraKind {
    BytePredScan(CanonMonoidPlan),
    FusedMapFold {
        op: AlgebraFoldOp,
        elem_ty: ElemTy,
        acc_ty: ElemTy,
        acc_slot: usize,
        rhs: NodeId,
        map_ops: u8,
    },
    PopcountBitmap {
        elem_ty: ElemTy,
        acc_ty: ElemTy,
        acc_slot: usize,
        inner: NodeId,
        slice_count: usize,
    },
    ArgMax {
        elem_ty: ElemTy,
        idx_ty: ElemTy,
        val_slot: usize,
        idx_slot: usize,
        is_min: bool,
        signed: bool,
        strict: bool,
        cand_val: NodeId,
    },
    PrefixScan {
        op: AlgebraFoldOp,
        elem_ty: ElemTy,
        acc_ty: ElemTy,
        acc_slot: usize,
        out_buf: u8,
        inclusive: bool,
        rhs: NodeId,
    },
    TwoAccFold {
        op1: AlgebraFoldOp,
        op2: AlgebraFoldOp,
        elem_ty: ElemTy,
        acc1_ty: ElemTy,
        acc2_ty: ElemTy,
        slot1: usize,
        slot2: usize,
        rhs1: NodeId,
        rhs2: NodeId,
        adler: Option<AdlerSpec>,
    },
}

/// Complete certified plan for an OOS `VecAlgebra` `Theta` loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanonVecAlgebraPlan {
    pub kind: CanonVecAlgebraKind,
    pub loc: ThetaLoc,
    pub iv: IvSpec,
    pub slice_args: Vec<MonoidSliceArg>,
    pub acc_slots: Vec<usize>,
    pub epilogue_op: MonoidEpilogueOp,
    pub delayed_arg_bufs: BTreeMap<NodeId, (u8, ElemTy)>,
}

/// Associative/product two-buffer reduction kernel operator (`PhiFunctor0D` narrow waist).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TwoBufReduceOp {
    WidenMulU8I32,
    SubSqU8I32,
    Cosine3U8I32,
    XorPopcntU64,
    XorPopcntU8,
    F32FmaDot,
    F32L2Sq,
    F64FmaDot,
    F64L2Sq,
    Bf16FmaDot,
    Bf16L2Sq,
    F16FmaDot,
    F16L2Sq,
}

impl TwoBufReduceOp {
    /// Returns `true` iff this variant requires `ZERO_ALLOW_FP_ASSOC=1`.
    #[must_use]
    pub const fn is_fp_assoc(self) -> bool {
        matches!(
            self,
            Self::F32FmaDot
                | Self::F32L2Sq
                | Self::F64FmaDot
                | Self::F64L2Sq
                | Self::Bf16FmaDot
                | Self::Bf16L2Sq
                | Self::F16FmaDot
                | Self::F16L2Sq
        )
    }

    /// Stable tag string for diagnostics and plan signatures.
    #[must_use]
    pub const fn tag(self) -> &'static str {
        const TAGS: [&str; 13] = [
            "widen_mul_u8_i32",
            "sub_sq_u8_i32",
            "cosine3_u8_i32",
            "xor_popcnt_u64",
            "xor_popcnt_u8",
            "f32_fma_dot",
            "f32_l2_sq",
            "f64_fma_dot",
            "f64_l2_sq",
            "bf16_fma_dot",
            "bf16_l2_sq",
            "f16_fma_dot",
            "f16_l2_sq",
        ];
        TAGS[self as usize]
    }
}

/// Optional scalar post-loop epilogue after a two-buffer `Theta` reduction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TwoBufPostEpilogue {
    IdentityI32,
    NegI32,
    I32ToF32,
    NegI32ToF32,
    I32ToF32Neg,
    Cosine3F32 { zero_guard: bool, fused_sqrt: bool },
    IdentityU64,
    IdentityF32,
    NegF32,
    IdentityF64,
    NegF64,
}

impl TwoBufPostEpilogue {
    /// Evaluates the scalar post-loop epilogue for 3-accumulator `Cosine3U8I32` sums.
    #[must_use]
    pub fn eval_cosine3_f32(dot: i32, norm1: i32, norm2: i32) -> f32 {
        let denom = (norm1 as f32).sqrt() * (norm2 as f32).sqrt();
        if denom == 0.0 {
            0.0
        } else {
            (dot as f32) / denom
        }
    }
}

/// Canonical two-buffer RVSDG `Theta` reduction descriptor shared across
/// `zero::monoid`, `zero::opt::monoid_vec`, and `zero::asm::isle::monoid_avx2`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TwoBufReduceSpec {
    pub op: TwoBufReduceOp,
    pub epilogue: TwoBufPostEpilogue,
    pub loc: ThetaLoc,
    pub iv: IvSpec,
    pub slice_args: Vec<MonoidSliceArg>,
    pub buf_a: u8,
    pub buf_b: u8,
    pub acc_slots: Vec<usize>,
    pub out_buf: Option<u8>,
    pub allow_fp_assoc: bool,
    pub proof_tier: ProofTier,
}

impl TwoBufReduceSpec {
    /// Returns `true` iff this spec is directly lowerable by `monoid_avx2`
    /// without an external `f32` scalar post-loop epilogue (`vcvtsi2ss` / `sqrt`).
    #[must_use]
    pub const fn is_directly_lowerable(&self) -> bool {
        match self.op {
            TwoBufReduceOp::WidenMulU8I32 | TwoBufReduceOp::SubSqU8I32 => matches!(
                self.epilogue,
                TwoBufPostEpilogue::IdentityI32 | TwoBufPostEpilogue::NegI32
            ),
            TwoBufReduceOp::Cosine3U8I32 => {
                matches!(self.epilogue, TwoBufPostEpilogue::IdentityI32)
            }
            TwoBufReduceOp::XorPopcntU64 | TwoBufReduceOp::XorPopcntU8 => {
                matches!(self.epilogue, TwoBufPostEpilogue::IdentityU64)
            }
            TwoBufReduceOp::F32FmaDot
            | TwoBufReduceOp::F32L2Sq
            | TwoBufReduceOp::Bf16FmaDot
            | TwoBufReduceOp::Bf16L2Sq
            | TwoBufReduceOp::F16FmaDot
            | TwoBufReduceOp::F16L2Sq => {
                self.allow_fp_assoc
                    && matches!(
                        self.epilogue,
                        TwoBufPostEpilogue::IdentityF32 | TwoBufPostEpilogue::NegF32
                    )
            }
            TwoBufReduceOp::F64FmaDot | TwoBufReduceOp::F64L2Sq => {
                self.allow_fp_assoc
                    && matches!(
                        self.epilogue,
                        TwoBufPostEpilogue::IdentityF64 | TwoBufPostEpilogue::NegF64
                    )
            }
        }
    }
}
