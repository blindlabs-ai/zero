//! Concrete x86-64 Wizard/SysV `HostCall` trampoline byte-sequence verifier.
//!
//! Mirrors `lean/ZeroHostEffectSpec.lean` Sections 7-8 (`checkHostCallTrampolineBytes`,
//! `EffectClass`, `AuditedManifest`, `tcbCredit`) by composing on `zero_ir::host_effect`
//! as single source of truth and prepares the narrow-waist ABI validator for
//! `MachineOp::HostBarrier` lowering.

use crate::ir::host_effect::{
    AuditedHostManifest, EffectClass, LoweredHostOp, tcb_credit as ir_tcb_credit,
};
use crate::ir::{DangerSignal, PhysReg};

use super::fail_bin;
use super::scratch_frame::phys_reg_to_hw_gpr;

/// Single-byte x86-64 NOP placeholder rejected at the start of any `HostCall` trampoline.
pub const NOP_0X90: u8 = 0x90;

/// 3-byte AVX `vzeroupper` opcode (`C5 F8 77`) required whenever `used_ymm` is true.
pub const VZEROUPPER: [u8; 3] = [0xC5, 0xF8, 0x77];

/// x86-64 `REX.B` prefix byte used for `r12..r15` push/pop and indirect table calls.
pub const REX_B: u8 = 0x41;

/// x86-64 `FF /2` indirect near-call opcode byte.
pub const INDIRECT_CALL_OPCODE: u8 = 0xFF;

pub use crate::ir::util::{HOST_TABLE_SLOT_BYTES, MAX_HOST_DISP32, checked_host_table_disp32};

/// System V AMD64 callee-saved GPRs permitted in `HostCall` trampoline save/restore prologues.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CalleeSavedReg {
    Rbx,
    Rbp,
    R12,
    R13,
    R14,
    R15,
}

struct CalleeRegEncoding {
    reg: CalleeSavedReg,
    hw_gpr: u8,
    push: &'static [u8],
    pop: &'static [u8],
}

const CALLEE_SAVED_ENCODINGS: [CalleeRegEncoding; 6] = [
    CalleeRegEncoding {
        reg: CalleeSavedReg::Rbx,
        hw_gpr: 3,
        push: &[0x53],
        pop: &[0x5B],
    },
    CalleeRegEncoding {
        reg: CalleeSavedReg::Rbp,
        hw_gpr: 5,
        push: &[0x55],
        pop: &[0x5D],
    },
    CalleeRegEncoding {
        reg: CalleeSavedReg::R12,
        hw_gpr: 12,
        push: &[REX_B, 0x54],
        pop: &[REX_B, 0x5C],
    },
    CalleeRegEncoding {
        reg: CalleeSavedReg::R13,
        hw_gpr: 13,
        push: &[REX_B, 0x55],
        pop: &[REX_B, 0x5D],
    },
    CalleeRegEncoding {
        reg: CalleeSavedReg::R14,
        hw_gpr: 14,
        push: &[REX_B, 0x56],
        pop: &[REX_B, 0x5E],
    },
    CalleeRegEncoding {
        reg: CalleeSavedReg::R15,
        hw_gpr: 15,
        push: &[REX_B, 0x57],
        pop: &[REX_B, 0x5F],
    },
];

impl CalleeSavedReg {
    const fn encoding(self) -> &'static CalleeRegEncoding {
        &CALLEE_SAVED_ENCODINGS[self as usize]
    }

    /// Exact x86-64 `push` byte sequence for this callee-saved register.
    pub const fn push_bytes(self) -> &'static [u8] {
        self.encoding().push
    }

    /// Exact x86-64 `pop` byte sequence for this callee-saved register.
    pub const fn pop_bytes(self) -> &'static [u8] {
        self.encoding().pop
    }

    /// Hardware x86-64 GPR index (`0..15`).
    pub const fn hw_gpr(self) -> u8 {
        self.encoding().hw_gpr
    }

    /// Maps a hardware x86-64 GPR encoding (`3, 5, 12..15`) to `CalleeSavedReg`.
    pub const fn from_hw_gpr(hw: u8) -> Option<Self> {
        let mut i = 0usize;
        while i < CALLEE_SAVED_ENCODINGS.len() {
            if CALLEE_SAVED_ENCODINGS[i].hw_gpr == hw {
                return Some(CALLEE_SAVED_ENCODINGS[i].reg);
            }
            i += 1;
        }
        None
    }

    /// Maps a `zero-ir` physical register to `CalleeSavedReg` if callee-saved on SysV x86-64.
    pub fn from_phys_reg(reg: PhysReg) -> Option<Self> {
        phys_reg_to_hw_gpr(reg).and_then(Self::from_hw_gpr)
    }
}

/// Pinned callee-saved GPR holding the runtime host-call dispatch table pointer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HostTblReg {
    Rbx,
    R14,
    R15,
}

const HOST_TBL_CALL_PREFIXES: [(u8, &[u8]); 3] = [
    (3, &[INDIRECT_CALL_OPCODE, 0x93]),
    (14, &[REX_B, INDIRECT_CALL_OPCODE, 0x96]),
    (15, &[REX_B, INDIRECT_CALL_OPCODE, 0x97]),
];

impl HostTblReg {
    /// Opcode prefix bytes for `call QWORD PTR [r_host_tbl + disp32]` (`FF /2`, `mod=10`).
    pub const fn call_prefix(self) -> &'static [u8] {
        HOST_TBL_CALL_PREFIXES[self as usize].1
    }

    /// Hardware x86-64 GPR index (`3, 14, or 15`) for this table base register.
    pub const fn hw_gpr(self) -> u8 {
        HOST_TBL_CALL_PREFIXES[self as usize].0
    }
}

/// Specification mirrored 1-to-1 with `ZeroHostEffectSpec.HostCallTrampolineSpec`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostCallTrampolineSpec {
    pub op_tag: usize,
    pub host_table_len: usize,
    pub rsp_at_call: usize,
    pub saved_regs: Vec<CalleeSavedReg>,
    pub used_ymm: bool,
    pub tbl_reg: HostTblReg,
}

/// Encodes balanced callee-saved `push` instructions in declaration order.
pub fn encode_prologue(saved_regs: &[CalleeSavedReg]) -> Vec<u8> {
    let mut out = Vec::new();
    for &reg in saved_regs {
        out.extend_from_slice(reg.push_bytes());
    }
    out
}

/// Encodes balanced callee-saved `pop` instructions in exact LIFO reverse order.
pub fn encode_epilogue(saved_regs: &[CalleeSavedReg]) -> Vec<u8> {
    let mut out = Vec::new();
    for &reg in saved_regs.iter().rev() {
        out.extend_from_slice(reg.pop_bytes());
    }
    out
}

/// Encodes exact x86-64 `call QWORD PTR [r_host_tbl + op_tag * 8]` (`FF /2`, `mod=10`).
pub fn encode_indirect_host_table_call(
    tbl_reg: HostTblReg,
    op_tag: usize,
) -> Result<Vec<u8>, DangerSignal> {
    let disp32 = checked_host_table_disp32(op_tag)?;
    let prefix = tbl_reg.call_prefix();
    let mut out = Vec::with_capacity(prefix.len() + 4);
    out.extend_from_slice(prefix);
    out.extend_from_slice(&disp32.to_le_bytes());
    Ok(out)
}

/// Constructs the exact expected trampoline byte sequence for `spec`.
pub fn expected_trampoline_bytes(spec: &HostCallTrampolineSpec) -> Result<Vec<u8>, DangerSignal> {
    let mut out = encode_prologue(&spec.saved_regs);
    if spec.used_ymm {
        out.extend_from_slice(&VZEROUPPER);
    }
    out.extend_from_slice(&encode_indirect_host_table_call(spec.tbl_reg, spec.op_tag)?);
    out.extend_from_slice(&encode_epilogue(&spec.saved_regs));
    Ok(out)
}

/// Returns `true` iff `bytes` contains the 3-byte `VZEROUPPER` subsequence `[0xC5, 0xF8, 0x77]`.
pub fn has_vzeroupper(bytes: &[u8]) -> bool {
    bytes.windows(VZEROUPPER.len()).any(|w| w == VZEROUPPER)
}

/// Returns `true` iff `bytes` is non-empty and does not start with `NOP_0X90` (`0x90`).
pub fn no_leading_nop(bytes: &[u8]) -> bool {
    bytes.first().is_some_and(|&b| b != NOP_0X90)
}

/// Fail-closed byte-level verifier mirroring `ZeroHostEffectSpec.checkHostCallTrampolineBytes`.
pub fn check_host_call_trampoline_bytes(
    spec: &HostCallTrampolineSpec,
    bytes: &[u8],
) -> Result<(), DangerSignal> {
    if !no_leading_nop(bytes) || bytes == [NOP_0X90] {
        return Err(fail_bin(
            "host_call trampoline rejected: empty or 0x90 NOP placeholder",
        ));
    }
    if spec.op_tag >= spec.host_table_len {
        return Err(fail_bin(format!(
            "host_call op_tag {} >= host_table_len {}",
            spec.op_tag, spec.host_table_len
        )));
    }
    let _ = checked_host_table_disp32(spec.op_tag)?;
    if spec.rsp_at_call % 16 != 0 {
        return Err(fail_bin(format!(
            "host_call rsp_at_call {} is not 16-byte aligned",
            spec.rsp_at_call
        )));
    }
    if spec.used_ymm && !has_vzeroupper(bytes) {
        return Err(fail_bin(
            "host_call trampoline missing vzeroupper (0xC5 0xF8 0x77) with used_ymm=true",
        ));
    }
    let expected = expected_trampoline_bytes(spec)?;
    if bytes != expected.as_slice() {
        return Err(fail_bin(format!(
            "host_call trampoline byte mismatch: got {:02x?}, expected {:02x?}",
            bytes, expected
        )));
    }
    Ok(())
}

/// Boolean view matching `ZeroHostEffectSpec.checkHostCallTrampolineBytes` 1-to-1.
pub fn is_valid_host_call_trampoline_bytes(spec: &HostCallTrampolineSpec, bytes: &[u8]) -> bool {
    check_host_call_trampoline_bytes(spec, bytes).is_ok()
}

/// Concrete lowered operation entry binding `zero_ir::host_effect::EffectClass`
/// to an x86-64 `HostCallTrampolineSpec` and emitted machine bytes
/// (`ZeroHostEffectSpec.LoweredOpEntry`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoweredOpEntry {
    pub eff: EffectClass,
    pub op_tag: u16,
    pub trampoline_spec: HostCallTrampolineSpec,
    pub trampoline_bytes: Vec<u8>,
    pub quarantined: bool,
}

impl LoweredOpEntry {
    /// Constructs a `NativePure` entry.
    pub fn native_pure(trampoline_spec: HostCallTrampolineSpec) -> Self {
        Self {
            eff: EffectClass::NativePure,
            op_tag: 0,
            trampoline_spec,
            trampoline_bytes: Vec::new(),
            quarantined: false,
        }
    }

    /// Constructs an `UnloweredPure` entry (always rejected by `tcb_credit`).
    pub fn unlowered_pure(op_tag: u16, trampoline_spec: HostCallTrampolineSpec) -> Self {
        Self {
            eff: EffectClass::UnloweredPure,
            op_tag,
            trampoline_spec,
            trampoline_bytes: Vec::new(),
            quarantined: false,
        }
    }

    /// Constructs a `CapabilityCall` entry carrying its trampoline spec and emitted bytes.
    pub fn capability_call(
        op_tag: u16,
        trampoline_spec: HostCallTrampolineSpec,
        trampoline_bytes: Vec<u8>,
    ) -> Self {
        Self {
            eff: EffectClass::CapabilityCall,
            op_tag,
            trampoline_spec,
            trampoline_bytes,
            quarantined: false,
        }
    }

    /// Constructs an `UnsafeObligation` entry with explicit quarantine flag.
    pub fn unsafe_obligation(
        op_tag: u16,
        trampoline_spec: HostCallTrampolineSpec,
        quarantined: bool,
    ) -> Self {
        Self {
            eff: EffectClass::UnsafeObligation,
            op_tag,
            trampoline_spec,
            trampoline_bytes: Vec::new(),
            quarantined,
        }
    }

    /// Projects `self` to `zero_ir::host_effect::LoweredHostOp` after validating
    /// `trampoline_spec` bindings and `check_host_call_trampoline_bytes`.
    pub fn to_lowered_host_op(&self, manifest: &AuditedHostManifest) -> LoweredHostOp {
        match self.eff {
            EffectClass::NativePure => LoweredHostOp::native_pure(),
            EffectClass::UnloweredPure => LoweredHostOp::unlowered_pure(self.op_tag),
            EffectClass::UnsafeObligation => {
                LoweredHostOp::unsafe_obligation(self.op_tag, self.quarantined)
            }
            EffectClass::CapabilityCall => {
                let trampoline_ok = self.trampoline_spec.op_tag == usize::from(self.op_tag)
                    && self.trampoline_spec.host_table_len == usize::from(manifest.max_tag)
                    && is_valid_host_call_trampoline_bytes(
                        &self.trampoline_spec,
                        &self.trampoline_bytes,
                    );
                LoweredHostOp::capability_call(self.op_tag, trampoline_ok)
            }
        }
    }
}

/// Fail-closed entry check mirroring `ZeroHostEffectSpec.checkOpEntry`.
pub fn check_op_entry(
    manifest: &AuditedHostManifest,
    entry: &LoweredOpEntry,
) -> Result<(), DangerSignal> {
    match entry.eff {
        EffectClass::NativePure => Ok(()),
        EffectClass::UnloweredPure => Err(fail_bin(format!(
            "host_call tcb_credit rejected UnloweredPure sentinel op_tag={:#06x}",
            entry.op_tag
        ))),
        EffectClass::UnsafeObligation => {
            if entry.quarantined {
                Ok(())
            } else {
                Err(fail_bin(format!(
                    "host_call tcb_credit rejected unquarantined UnsafeObligation op_tag={:#06x}",
                    entry.op_tag
                )))
            }
        }
        EffectClass::CapabilityCall => {
            if !manifest.is_audited(entry.op_tag) {
                return Err(fail_bin(format!(
                    "host_call CapabilityCall op_tag={} is unaudited or >= max_tag {}",
                    entry.op_tag, manifest.max_tag
                )));
            }
            if entry.trampoline_spec.op_tag != usize::from(entry.op_tag) {
                return Err(fail_bin(format!(
                    "host_call trampoline_spec.op_tag {} != entry.op_tag {}",
                    entry.trampoline_spec.op_tag, entry.op_tag
                )));
            }
            if entry.trampoline_spec.host_table_len != usize::from(manifest.max_tag) {
                return Err(fail_bin(format!(
                    "host_call trampoline_spec.host_table_len {} != manifest.max_tag {}",
                    entry.trampoline_spec.host_table_len, manifest.max_tag
                )));
            }
            check_host_call_trampoline_bytes(&entry.trampoline_spec, &entry.trampoline_bytes)
        }
    }
}

/// Fail-closed `tcb_credit` check over a function's lowered operations.
pub fn check_tcb_credit(
    manifest: &AuditedHostManifest,
    ops: &[LoweredOpEntry],
) -> Result<(), DangerSignal> {
    if ops.is_empty() {
        return Err(fail_bin("host_call tcb_credit rejected empty op stream"));
    }
    for op in ops {
        check_op_entry(manifest, op)?;
    }
    Ok(())
}

/// Boolean `tcb_credit` gate mirroring `ZeroHostEffectSpec.tcbCredit` via `zero_ir::host_effect`.
pub fn tcb_credit(manifest: &AuditedHostManifest, ops: &[LoweredOpEntry]) -> bool {
    let lowered: Vec<LoweredHostOp> = ops
        .iter()
        .map(|op| op.to_lowered_host_op(manifest))
        .collect();
    ir_tcb_credit(manifest, &lowered)
}
