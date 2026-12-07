mod check;
mod decode;

use zero_ir::{BlockLoweringWitness, EquivWitness, PhysReg, RegClass};

pub(super) const HW_RSP: u8 = 4;
pub(super) const HW_RBP: u8 = 5;
pub(super) const LOGICAL_RBP: u8 = 9;
pub(super) const NUM_LOGICAL_GPRS: usize = 14;

pub(super) use check::check_scratch_frame;
pub(in crate::tcb::check_lowering) use decode::{
    check_prefetch_t0_slice, decode_modrm_sib_disp, decode_prefetch_t0_regs, is_prefetch_t0_bytes,
    is_x86_multibyte_nop, scan_legacy_rex,
};

/// Inverse of `X86_GPR_TABLE` in `zero-asm`: maps hardware x86-64 GPR encoding `0..15`
/// to `PhysReg::gpr(0..14)`, returning `None` for untracked `RSP` (`4`) and `R11` (`11`).
pub(super) const fn hw_gpr_to_phys_reg(hw: u8) -> Option<PhysReg> {
    let idx = match hw {
        0 => 0,  // RAX
        1 => 1,  // RCX
        2 => 2,  // RDX
        3 => 8,  // RBX
        5 => 9,  // RBP
        6 => 3,  // RSI
        7 => 4,  // RDI
        8 => 5,  // R8
        9 => 6,  // R9
        10 => 7, // R10
        12 => 10,
        13 => 11,
        14 => 12,
        15 => 13,
        _ => return None,
    };
    Some(PhysReg::gpr(idx))
}

/// Forward mapping from logical `PhysReg::gpr(0..14)` to hardware x86-64 GPR encoding `0..15`.
pub(super) const fn phys_reg_to_hw_gpr(reg: PhysReg) -> Option<u8> {
    if !matches!(reg.class, RegClass::Gpr) || reg.index >= 14 {
        return None;
    }
    const TABLE: [u8; 14] = [0, 1, 2, 6, 7, 8, 9, 10, 3, 5, 12, 13, 14, 15];
    Some(TABLE[reg.index as usize])
}

/// Returns `true` if any lowered block uses sentinel scratch buffer `u8::MAX`.
pub(super) fn has_scratch_buf_in_blocks(blocks: &[BlockLoweringWitness]) -> bool {
    blocks.iter().any(|blk| {
        blk.instrs.iter().any(|instr| {
            matches!(
                instr.op,
                zero_ir::MachineOp::Load { buf: u8::MAX, .. }
                    | zero_ir::MachineOp::Store { buf: u8::MAX, .. }
            )
        })
    })
}

pub(in crate::tcb::check_lowering) fn instr_slice<'a>(
    equiv: &'a EquivWitness,
    blk: &BlockLoweringWitness,
    in_blk_off: usize,
    byte_len: u8,
) -> Option<&'a [u8]> {
    let start = equiv
        .layout
        .code_offset
        .checked_add(blk.byte_offset)?
        .checked_add(in_blk_off)?;
    let end = start.checked_add(usize::from(byte_len))?;
    equiv.bytes.get(start..end)
}

pub(in crate::tcb::check_lowering) fn collect_block_slices<'a>(
    equiv: &'a EquivWitness,
    blk: &BlockLoweringWitness,
    err: impl Fn(&'static str) -> zero_ir::DangerSignal,
) -> Result<Vec<&'a [u8]>, zero_ir::DangerSignal> {
    let mut slices = Vec::with_capacity(blk.instrs.len());
    let mut off = 0usize;
    for instr in &blk.instrs {
        let s = instr_slice(equiv, blk, off, instr.byte_len)
            .ok_or_else(|| err("instruction slice out of bounds"))?;
        slices.push(s);
        off += usize::from(instr.byte_len);
    }
    Ok(slices)
}
