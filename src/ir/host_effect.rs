//! Shared Tri-Regime `Op::HostEffect` classification, MIR sentinel constants,
//! and `tcb_credit` manifest contracts matching `lean/ZeroHostEffectSpec.lean`.

use std::collections::BTreeSet;

use crate::ir::rvsdg::Op;

/// Top-9 `UnloweredPure` MIR-bridge sentinel tags (ranked by empirical SOMA frequency).
pub const MIR_OPAQUE_TOP_ADT: u16 = 0x7092;
pub const MIR_OPAQUE_TOP_SCALAR: u16 = 0x7090;
pub const MIR_SHAPE_FOLD: u16 = 0x54A9;
pub const MIR_OPAQUE_FIELD: u16 = 0xF1ED;
pub const MIR_OPAQUE_CONST: u16 = 0xC090;
pub const MIR_OPAQUE_DOWNCAST: u16 = 0xD0C5;
pub const MIR_OPAQUE_TOP_OPTION: u16 = 0x7091;
pub const MIR_OPAQUE_DEREF: u16 = 0xD3EF;
pub const MIR_OPAQUE_TOP_BORROWED: u16 = 0x7093;

/// Additional MIR-bridge opaque-pure sentinel tags emitted in permissive mode.
pub const MIR_OPAQUE_TOP_RANGE_CUR: u16 = 0x7094;
pub const MIR_OPAQUE_TOP_RANGE_END: u16 = 0x7095;
pub const MIR_OPAQUE_ENUM_FIELD: u16 = 0xEF1D;
pub const MIR_OPAQUE_INDEX: u16 = 0x1ADE;
pub const MIR_OPAQUE_CONST_INDEX: u16 = 0xC1DE;
pub const MIR_OPAQUE_PTR_META: u16 = 0x97A0;
pub const MIR_OPAQUE_DISCRIMINANT: u16 = 0xD15C;
pub const MIR_OPAQUE_OVERFLOW: u16 = 0x0F10;
pub const MIR_OPAQUE_OPERAND: u16 = 0x09AD;
pub const MIR_OPAQUE_MISSING_RET: u16 = 0xFE70;

/// MIR `Drop` terminator / capability barrier tag (never erased as pure).
pub const MIR_DROP: u16 = 0xD20F;

/// Explicit unsafe obligation barrier tag (must be quarantined).
pub const MIR_UNSAFE_OBLIGATION: u16 = 0xBAD0;

/// Canonical table of all MIR-bridge `UnloweredPure` sentinel tags.
pub const UNLOWERED_PURE_SENTINEL_TAGS: [u16; 19] = [
    MIR_OPAQUE_TOP_ADT,
    MIR_OPAQUE_TOP_SCALAR,
    MIR_SHAPE_FOLD,
    MIR_OPAQUE_FIELD,
    MIR_OPAQUE_CONST,
    MIR_OPAQUE_DOWNCAST,
    MIR_OPAQUE_TOP_OPTION,
    MIR_OPAQUE_DEREF,
    MIR_OPAQUE_TOP_BORROWED,
    MIR_OPAQUE_TOP_RANGE_CUR,
    MIR_OPAQUE_TOP_RANGE_END,
    MIR_OPAQUE_ENUM_FIELD,
    MIR_OPAQUE_INDEX,
    MIR_OPAQUE_CONST_INDEX,
    MIR_OPAQUE_PTR_META,
    MIR_OPAQUE_DISCRIMINANT,
    MIR_OPAQUE_OVERFLOW,
    MIR_OPAQUE_OPERAND,
    MIR_OPAQUE_MISSING_RET,
];

/// Tri-regime classification of lowered RVSDG operations matching
/// `ZeroHostEffectSpec.EffectClass` in `lean/ZeroHostEffectSpec.lean`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EffectClass {
    NativePure,
    UnloweredPure,
    CapabilityCall,
    UnsafeObligation,
}

/// Returns `true` if `op_tag` is a known MIR-bridge `UnloweredPure` sentinel.
#[must_use]
pub const fn is_unlowered_pure_tag(op_tag: u16) -> bool {
    let mut i = 0usize;
    while i < UNLOWERED_PURE_SENTINEL_TAGS.len() {
        if UNLOWERED_PURE_SENTINEL_TAGS[i] == op_tag {
            return true;
        }
        i += 1;
    }
    false
}

/// Classifies an `Op::HostEffect` `op_tag` into its Tri-Regime `EffectClass`.
#[must_use]
pub const fn classify_host_effect_tag(op_tag: u16) -> EffectClass {
    if is_unlowered_pure_tag(op_tag) {
        EffectClass::UnloweredPure
    } else if op_tag == MIR_UNSAFE_OBLIGATION {
        EffectClass::UnsafeObligation
    } else {
        EffectClass::CapabilityCall
    }
}

/// Classifies any RVSDG `Op` into its Tri-Regime `EffectClass`.
#[must_use]
pub const fn classify_rvsdg_op(op: &Op) -> EffectClass {
    match op {
        Op::HostEffect { op_tag, .. } => classify_host_effect_tag(*op_tag),
        _ => EffectClass::NativePure,
    }
}

/// Folded 16-bit FNV-1a tag hash used for external host call symbol tags.
#[must_use]
pub const fn fnv1a_u16(name: &str) -> u16 {
    let bytes = name.as_bytes();
    let mut h = 0x811c_9dc5u32;
    let mut i = 0usize;
    while i < bytes.len() {
        h ^= bytes[i] as u32;
        h = h.wrapping_mul(0x0100_0193);
        i += 1;
    }
    ((h >> 16) ^ h) as u16
}

/// Audited host-call manifest mirroring `ZeroHostEffectSpec.AuditedManifest`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AuditedHostManifest {
    pub max_tag: u16,
    pub audited_tags: BTreeSet<u16>,
}

impl AuditedHostManifest {
    /// Creates an empty manifest with table bound `max_tag`.
    #[must_use]
    pub fn new(max_tag: u16) -> Self {
        Self {
            max_tag,
            audited_tags: BTreeSet::new(),
        }
    }

    /// Creates a manifest pre-populated with audited capability tags.
    #[must_use]
    pub fn with_audited_tags<I: IntoIterator<Item = u16>>(max_tag: u16, tags: I) -> Self {
        Self {
            max_tag,
            audited_tags: tags.into_iter().collect(),
        }
    }

    /// Marks `tag` as audited (requires `tag < max_tag` to pass `is_audited`).
    pub fn allow(&mut self, tag: u16) {
        self.audited_tags.insert(tag);
    }

    /// Returns `true` iff `tag < self.max_tag` and `tag` is in `audited_tags`.
    #[must_use]
    pub fn is_audited(&self, tag: u16) -> bool {
        tag < self.max_tag && self.audited_tags.contains(&tag)
    }
}

/// Lowered operation entry audited by `tcb_credit`, matching
/// `ZeroHostEffectSpec.LoweredOpEntry`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LoweredHostOp {
    pub eff: EffectClass,
    pub op_tag: u16,
    pub trampoline_ok: bool,
    pub quarantined: bool,
}

impl LoweredHostOp {
    /// Constructs a `NativePure` entry.
    #[must_use]
    pub const fn native_pure() -> Self {
        Self {
            eff: EffectClass::NativePure,
            op_tag: 0,
            trampoline_ok: false,
            quarantined: false,
        }
    }

    /// Constructs an `UnloweredPure` sentinel entry.
    #[must_use]
    pub const fn unlowered_pure(op_tag: u16) -> Self {
        Self {
            eff: EffectClass::UnloweredPure,
            op_tag,
            trampoline_ok: false,
            quarantined: false,
        }
    }

    /// Constructs a `CapabilityCall` entry with verified trampoline status.
    #[must_use]
    pub const fn capability_call(op_tag: u16, trampoline_ok: bool) -> Self {
        Self {
            eff: EffectClass::CapabilityCall,
            op_tag,
            trampoline_ok,
            quarantined: false,
        }
    }

    /// Constructs an `UnsafeObligation` entry with explicit quarantine status.
    #[must_use]
    pub const fn unsafe_obligation(op_tag: u16, quarantined: bool) -> Self {
        Self {
            eff: EffectClass::UnsafeObligation,
            op_tag,
            trampoline_ok: false,
            quarantined,
        }
    }

    /// Mirrors `ZeroHostEffectSpec.checkOpEntry`.
    #[must_use]
    pub fn check(&self, manifest: &AuditedHostManifest) -> bool {
        match self.eff {
            EffectClass::NativePure => true,
            EffectClass::UnloweredPure => false,
            EffectClass::UnsafeObligation => self.quarantined,
            EffectClass::CapabilityCall => manifest.is_audited(self.op_tag) && self.trampoline_ok,
        }
    }
}

/// Mirrors `ZeroHostEffectSpec.allOpsSafe`.
#[must_use]
pub fn all_ops_safe(manifest: &AuditedHostManifest, ops: &[LoweredHostOp]) -> bool {
    ops.iter().all(|op| op.check(manifest))
}

/// Tri-regime TCB credit gate mirroring `ZeroHostEffectSpec.tcbCredit`:
/// rejects empty streams, any `UnloweredPure` op (even when padded with
/// `NativePure` ops), any unquarantined `UnsafeObligation`, and any unaudited
/// or malformed `CapabilityCall`, while accepting thin wrappers combining
/// `NativePure` ops with audited `CapabilityCall`s.
#[must_use]
pub fn tcb_credit(manifest: &AuditedHostManifest, ops: &[LoweredHostOp]) -> bool {
    !ops.is_empty() && all_ops_safe(manifest, ops)
}

/// Counts `NativePure` operations in `ops`.
#[must_use]
pub fn count_native_pure(ops: &[LoweredHostOp]) -> usize {
    ops.iter()
        .filter(|op| op.eff == EffectClass::NativePure)
        .count()
}

/// Naive 90% purity ratio gate (`ZeroHostEffectSpec.naivePurityRatio90`),
/// contrasting Goodhart-padding vulnerability against `tcb_credit`.
#[must_use]
pub fn naive_purity_ratio_90(ops: &[LoweredHostOp]) -> bool {
    !ops.is_empty() && count_native_pure(ops).saturating_mul(100) >= ops.len().saturating_mul(90)
}

// ============================================================================
// Canonical Apple G14X AGX / Metal Full-GPU Hardware Intrinsic Tags (0xA600..0xA63F)
// Carried via `Op::HostEffect { mem, op_tag, args }` with zero changes to frozen `src/tcb/`.
// ============================================================================

/// `rsqrt(x: f32) -> f32` (`FCVT_FRSQRT32`).
pub const GPU_TAG_FRSQRT32: u16 = 0xA601;
/// `exp(x: f32) -> f32` (`FCVT_FEXP32`).
pub const GPU_TAG_FEXP32: u16 = 0xA602;
/// `log(x: f32) -> f32` (`FCVT_FLOG32`).
pub const GPU_TAG_FLOG32: u16 = 0xA603;
/// `sin(x: f32) -> f32` (`FCVT_FSIN32`).
pub const GPU_TAG_FSIN32: u16 = 0xA604;
/// `cos(x: f32) -> f32` (`FCVT_FCOS32`).
pub const GPU_TAG_FCOS32: u16 = 0xA605;
/// `floor_f32(x: f32) -> f32` (`FCVT_FFLOOR32`).
pub const GPU_TAG_FFLOOR32: u16 = 0xA606;
/// `ldexp_f32(x: f32, exp: i32) -> f32` (`AgxInsn::FLdexp32`).
pub const GPU_TAG_FLDEXP32: u16 = 0xA607;

/// `simd_sum_u32(val: u32) -> u32` (`SIMD_OP_SUM_U32`).
pub const GPU_TAG_SIMD_SUM_U32: u16 = 0xA610;
/// `simd_sum_f32(val: f32) -> f32` (`SIMD_OP_SUM_F32`).
pub const GPU_TAG_SIMD_SUM_F32: u16 = 0xA611;
/// `simd_max_f32(val: f32) -> f32` (`SIMD_OP_MAX_F32`).
pub const GPU_TAG_SIMD_MAX_F32: u16 = 0xA612;
/// `simd_min_f32(val: f32) -> f32` (`SIMD_OP_MIN_F32`).
pub const GPU_TAG_SIMD_MIN_F32: u16 = 0xA613;
/// `simd_broadcast(val, lane: u32) -> T` (`SIMD_OP_BROADCAST`).
pub const GPU_TAG_SIMD_BROADCAST: u16 = 0xA614;
/// `simd_shuffle_xor(val, mask: u32) -> T` (`SIMD_OP_SHUFFLE_XOR`).
pub const GPU_TAG_SIMD_SHUFFLE_XOR: u16 = 0xA615;
/// `simd_prefix_sum_u32(val: u32) -> u32` (`SIMD_OP_PREFIX_SUM_U32`).
pub const GPU_TAG_SIMD_PREFIX_SUM_U32: u16 = 0xA616;
/// `simd_ballot(pred: u32) -> u32` (`SIMD_OP_BALLOT`).
pub const GPU_TAG_SIMD_BALLOT: u16 = 0xA617;
/// `simd_shuffle(val, lane_reg: u32) -> T` (`SIMD_OP_SHUFFLE_DYN`, dynamic lane index mod 32).
pub const GPU_TAG_SIMD_SHUFFLE_DYN: u16 = 0xA618;

/// `tg_barrier()` (`AgxInsn::TgBarrier`).
pub const GPU_TAG_TG_BARRIER: u16 = 0xA620;
/// `tg_load_u32(idx: u32) -> u32` (`AgxInsn::TgLoad`).
pub const GPU_TAG_TG_LOAD_U32: u16 = 0xA621;
/// `tg_load_f32(idx: u32) -> f32` (`AgxInsn::TgLoad`).
pub const GPU_TAG_TG_LOAD_F32: u16 = 0xA622;
/// `tg_store_u32(idx: u32, val: u32)` (`AgxInsn::TgStore`).
pub const GPU_TAG_TG_STORE_U32: u16 = 0xA623;
/// `tg_store_f32(idx: u32, val: f32)` (`AgxInsn::TgStore`).
pub const GPU_TAG_TG_STORE_F32: u16 = 0xA624;

/// Device buffer atomics: `args = [ConstInt(buf_id), idx, val]`.
pub const GPU_TAG_ATOMIC_ADD_U32: u16 = 0xA630;
pub const GPU_TAG_ATOMIC_SUB_U32: u16 = 0xA631;
pub const GPU_TAG_ATOMIC_MAX_U32: u16 = 0xA632;
pub const GPU_TAG_ATOMIC_MIN_U32: u16 = 0xA633;
pub const GPU_TAG_ATOMIC_XCHG_U32: u16 = 0xA634;
pub const GPU_TAG_ATOMIC_ADD_F32: u16 = 0xA635;

/// Threadgroup SRAM atomics: `args = [idx, val]`.
pub const GPU_TAG_TG_ATOMIC_ADD_U32: u16 = 0xA638;
pub const GPU_TAG_TG_ATOMIC_MAX_U32: u16 = 0xA639;
pub const GPU_TAG_TG_ATOMIC_MIN_U32: u16 = 0xA63A;
pub const GPU_TAG_TG_ATOMIC_ADD_F32: u16 = 0xA63B;

/// Returns `true` iff `op_tag` belongs to the canonical `0xA600..=0xA6FF` GPU intrinsic table.
#[must_use]
pub const fn is_gpu_intrinsic_tag(op_tag: u16) -> bool {
    (op_tag & 0xFF00) == 0xA600
}
