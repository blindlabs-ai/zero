//! Tri-Regime RVSDG effect classification summary for `zero-audit`.
//!
//! Composes directly on `zero_ir::host_effect` SSOT (`EffectClass`,
//! `classify_host_effect_tag`, `classify_rvsdg_op`) so `UnloweredPure`
//! sentinels are never concealed inside `tcb_compiled`, `0xD20F` (`mir_drop`)
//! stays `CapabilityCall`, and `0xBAD0` stays `UnsafeObligation`.

use crate::ir::{EffectClass, Function, Op, classify_host_effect_tag, classify_rvsdg_op};

/// Counts of lowered RVSDG operations partitioned across the four Tri-Regime classes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AuditEffectSummary {
    pub native_ops: usize,
    pub unlowered_pure_ops: usize,
    pub capability_call_ops: usize,
    pub unsafe_obligation_ops: usize,
}

impl AuditEffectSummary {
    /// Classifies an `Op::HostEffect` tag using `zero_ir`'s SSOT Tri-Regime classifier.
    #[must_use]
    pub const fn classify_tag(op_tag: u16) -> EffectClass {
        classify_host_effect_tag(op_tag)
    }

    /// Classifies an RVSDG `Op` using `zero_ir`'s SSOT Tri-Regime classifier.
    #[must_use]
    pub const fn classify_op(op: &Op) -> EffectClass {
        classify_rvsdg_op(op)
    }

    /// Summarizes all RVSDG nodes in `func` across the four Tri-Regime classes.
    #[must_use]
    pub fn from_function(func: &Function) -> Self {
        let mut summary = Self::default();
        for node in &func.nodes {
            summary.record_class(Self::classify_op(&node.op));
        }
        summary
    }

    /// Increments the counter corresponding to `cls`.
    pub const fn record_class(&mut self, cls: EffectClass) {
        match cls {
            EffectClass::NativePure => self.native_ops += 1,
            EffectClass::UnloweredPure => self.unlowered_pure_ops += 1,
            EffectClass::CapabilityCall => self.capability_call_ops += 1,
            EffectClass::UnsafeObligation => self.unsafe_obligation_ops += 1,
        }
    }

    /// Accumulates `other` into `self`.
    pub const fn merge(&mut self, other: Self) {
        self.native_ops = self.native_ops.saturating_add(other.native_ops);
        self.unlowered_pure_ops = self
            .unlowered_pure_ops
            .saturating_add(other.unlowered_pure_ops);
        self.capability_call_ops = self
            .capability_call_ops
            .saturating_add(other.capability_call_ops);
        self.unsafe_obligation_ops = self
            .unsafe_obligation_ops
            .saturating_add(other.unsafe_obligation_ops);
    }

    /// Total non-native `Op::HostEffect` nodes (`unlowered_pure + capability_call + unsafe`).
    #[must_use]
    pub const fn host_effect_ops(&self) -> usize {
        self.unlowered_pure_ops
            .saturating_add(self.capability_call_ops)
            .saturating_add(self.unsafe_obligation_ops)
    }

    /// Total nodes accounted for across all four Tri-Regime classes.
    #[must_use]
    pub const fn total_ops(&self) -> usize {
        self.native_ops.saturating_add(self.host_effect_ops())
    }

    /// Returns `true` iff every node is `NativePure` (`host_effect_ops() == 0`).
    #[must_use]
    pub const fn is_pure_native(&self) -> bool {
        self.host_effect_ops() == 0
    }

    /// Returns `true` iff at least one `UnloweredPure` sentinel node remains.
    #[must_use]
    pub const fn has_unlowered_pure(&self) -> bool {
        self.unlowered_pure_ops > 0
    }

    /// Returns `true` iff at least one `CapabilityCall` node is present.
    #[must_use]
    pub const fn has_capability_call(&self) -> bool {
        self.capability_call_ops > 0
    }

    /// Returns `true` iff at least one `UnsafeObligation` node is present.
    #[must_use]
    pub const fn has_unsafe_obligation(&self) -> bool {
        self.unsafe_obligation_ops > 0
    }
}
