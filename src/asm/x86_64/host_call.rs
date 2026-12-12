//! System V AMD64 `HostCall` ABI trampoline encoder matching
//! `zero_tcb::check_lowering::host_call::check_host_call_trampoline_bytes`.

use crate::asm::backend_common::mal_bin;
use crate::ir::{DangerSignal, MachineOp, NodeId, PhysReg, RegClass};

use super::encode::{
    R8, R9, R10, R11, R12, R14, R15, RAX, RBP, RBX, RCX, RDI, RDX, RSI, RSP, X86_ABI_ARGS,
    X86Builder, map_gpr,
};
use super::hot_cold::X86HotColdLayout;

const REX_B: u8 = 0x41;
const INDIRECT_CALL_OPCODE: u8 = 0xFF;
const VZEROUPPER_BYTES: [u8; 3] = [0xC5, 0xF8, 0x77];
const CALLER_SAVED_GPRS: [u8; 8] = [RAX, RCX, RDX, RSI, RDI, R8, R9, R10];
const SAVE_ALIGNED_IMM32: u32 = 0;
const RESTORE_ALIGNED_IMM32: u32 = 1;
const SAVE_UNALIGNED_IMM32: u32 = 2;
const RESTORE_UNALIGNED_IMM32: u32 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HostTableReg {
    Rbx,
    R14,
    R15,
}

impl HostTableReg {
    #[must_use]
    pub const fn hw_gpr(self) -> u8 {
        match self {
            Self::Rbx => RBX,
            Self::R14 => R14,
            Self::R15 => R15,
        }
    }

    #[must_use]
    pub const fn call_prefix(self) -> &'static [u8] {
        match self {
            Self::Rbx => &[INDIRECT_CALL_OPCODE, 0x93],
            Self::R14 => &[REX_B, INDIRECT_CALL_OPCODE, 0x96],
            Self::R15 => &[REX_B, INDIRECT_CALL_OPCODE, 0x97],
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostCallSegments {
    pub pushes: Vec<Vec<u8>>,
    pub vzeroupper: Option<[u8; 3]>,
    pub call: Vec<u8>,
    pub pops: Vec<Vec<u8>>,
}

impl HostCallSegments {
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for p in &self.pushes {
            out.extend_from_slice(p);
        }
        if let Some(vz) = &self.vzeroupper {
            out.extend_from_slice(vz);
        }
        out.extend_from_slice(&self.call);
        for p in &self.pops {
            out.extend_from_slice(p);
        }
        out
    }
}

fn encode_callee_stack_op(hw: u8, is_pop: bool) -> Result<Vec<u8>, DangerSignal> {
    let off = if is_pop { 8 } else { 0 };
    match hw {
        RBX => Ok(vec![0x53 + off]),
        RBP => Ok(vec![0x55 + off]),
        R12..=R15 => Ok(vec![REX_B, 0x50 + off + (hw & 7)]),
        _ => Err(mal_bin(format!(
            "host_call saved_regs contains non-callee-saved hw GPR {hw}"
        ))),
    }
}

pub fn build_host_call_segments(
    op_tag: usize,
    host_table_len: usize,
    rsp_at_call: usize,
    saved_regs: &[u8],
    used_ymm: bool,
    tbl_reg: HostTableReg,
) -> Result<HostCallSegments, DangerSignal> {
    if op_tag >= host_table_len {
        return Err(mal_bin(format!(
            "host_call op_tag {op_tag} >= host_table_len {host_table_len}"
        )));
    }
    if !rsp_at_call.is_multiple_of(16) {
        return Err(mal_bin(format!(
            "host_call rsp_at_call {rsp_at_call} is not 16-byte aligned"
        )));
    }
    let disp32 = crate::ir::util::checked_host_table_disp32(op_tag)?;
    let pushes = saved_regs
        .iter()
        .map(|&hw| encode_callee_stack_op(hw, false))
        .collect::<Result<Vec<_>, _>>()?;
    let pops = saved_regs
        .iter()
        .rev()
        .map(|&hw| encode_callee_stack_op(hw, true))
        .collect::<Result<Vec<_>, _>>()?;
    let mut call = tbl_reg.call_prefix().to_vec();
    call.extend_from_slice(&disp32.to_le_bytes());
    Ok(HostCallSegments {
        pushes,
        vzeroupper: used_ymm.then_some(VZEROUPPER_BYTES),
        call,
        pops,
    })
}

pub fn emit_host_call_trampoline(
    op_tag: usize,
    host_table_len: usize,
    rsp_at_call: usize,
    saved_regs: &[u8],
    used_ymm: bool,
    tbl_reg: HostTableReg,
) -> Result<Vec<u8>, DangerSignal> {
    Ok(build_host_call_segments(
        op_tag,
        host_table_len,
        rsp_at_call,
        saved_regs,
        used_ymm,
        tbl_reg,
    )?
    .to_bytes())
}

impl X86Builder {
    fn emit_call_placeholder(&mut self, kind_imm: u32, wop: MachineOp) {
        let b = kind_imm.to_le_bytes();
        self.emit_raw_insn(&[0xE8, b[0], b[1], b[2], b[3]], wop, None);
    }

    fn emit_host_save_restore_pair(&mut self, aligned_16: bool) -> (usize, usize) {
        let wop = MachineOp::HostBarrier {
            op_tag: 0,
            args: Vec::new(),
            dst: None,
        };
        let push_r11 = [REX_B, 0x50 + (R11 & 7)];
        let pop_r11 = [REX_B, 0x58 + (R11 & 7)];

        let save_id = self.blocks.len();
        self.begin_block(save_id, 0, false, false);
        let save_off = self.code.len();
        self.raw(&pop_r11, &wop, None);
        if !aligned_16 {
            self.raw(&[0x48, 0x83, 0xEC, 0x08], &wop, None);
        }
        for &hw in &CALLER_SAVED_GPRS {
            let b: &[u8] = if hw >= 8 {
                &[REX_B, 0x50 + (hw & 7)]
            } else {
                &[0x50 + (hw & 7)]
            };
            self.raw(b, &wop, None);
        }
        self.raw(&push_r11, &wop, None);
        self.raw(&[0xC3], &wop, None);

        let restore_id = self.blocks.len();
        self.begin_block(restore_id, 0, false, false);
        let restore_off = self.code.len();
        self.raw(&pop_r11, &wop, None);
        for &hw in CALLER_SAVED_GPRS.iter().rev() {
            let b: &[u8] = if hw >= 8 {
                &[REX_B, 0x58 + (hw & 7)]
            } else {
                &[0x58 + (hw & 7)]
            };
            self.raw(b, &wop, None);
        }
        if !aligned_16 {
            self.raw(&[0x48, 0x83, 0xC4, 0x08], &wop, None);
        }
        self.raw(&push_r11, &wop, None);
        self.raw(&[0xC3], &wop, None);
        (save_off, restore_off)
    }

    pub(super) fn finalize_host_call_stubs(
        &mut self,
        layout: &mut X86HotColdLayout,
    ) -> Result<(), DangerSignal> {
        let mut patches: Vec<(usize, u32)> = Vec::new();
        let (mut need_aligned, mut need_unaligned) = (false, false);
        for blk in &self.blocks {
            let mut off = blk.byte_offset;
            for instr in &blk.instrs {
                let ilen = usize::from(instr.byte_len);
                if matches!(instr.op, MachineOp::HostBarrier { .. })
                    && ilen == 5
                    && self.code.get(off) == Some(&0xE8)
                {
                    let imm = u32::from_le_bytes([
                        self.code[off + 1],
                        self.code[off + 2],
                        self.code[off + 3],
                        self.code[off + 4],
                    ]);
                    match imm {
                        SAVE_ALIGNED_IMM32 | RESTORE_ALIGNED_IMM32 => need_aligned = true,
                        SAVE_UNALIGNED_IMM32 | RESTORE_UNALIGNED_IMM32 => need_unaligned = true,
                        _ => {}
                    }
                    patches.push((off, imm));
                }
                off += ilen;
            }
        }
        if patches.is_empty() {
            return Ok(());
        }
        let pre_len = self.code.len();
        let aligned_pair = need_aligned.then(|| self.emit_host_save_restore_pair(true));
        let unaligned_pair = need_unaligned.then(|| self.emit_host_save_restore_pair(false));
        for (off, imm) in patches {
            let target = match imm {
                SAVE_ALIGNED_IMM32 => aligned_pair.map(|(s, _)| s),
                RESTORE_ALIGNED_IMM32 => aligned_pair.map(|(_, r)| r),
                SAVE_UNALIGNED_IMM32 => unaligned_pair.map(|(s, _)| s),
                RESTORE_UNALIGNED_IMM32 => unaligned_pair.map(|(_, r)| r),
                _ => None,
            }
            .ok_or_else(|| mal_bin(format!("invalid HostBarrier stub kind {imm}")))?;
            let disp = i32::try_from(target as i64 - (off as i64 + 5))
                .map_err(|_| mal_bin("HostBarrier stub call rel32 overflow"))?;
            self.code[off + 1..off + 5].copy_from_slice(&disp.to_le_bytes());
        }
        let added = self.code.len() - pre_len;
        layout.cold_code_bytes += added;
        layout.total_code_bytes += added;
        Ok(())
    }

    pub(super) fn emit_host_barrier(
        &mut self,
        op_tag: u16,
        args: &[PhysReg],
        dst: Option<PhysReg>,
        rsp_aligned_16: bool,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) -> Result<(), DangerSignal> {
        if args.len() > X86_ABI_ARGS.len() {
            return Err(mal_bin(format!(
                "HostBarrier arg count {} exceeds SysV 6-register limit",
                args.len()
            )));
        }
        let mut arg_moves = Vec::with_capacity(args.len());
        for (idx, &arg) in args.iter().enumerate() {
            if arg.class != RegClass::Gpr {
                return Err(mal_bin(format!(
                    "HostBarrier arg {idx} must be RegClass::Gpr"
                )));
            }
            arg_moves.push((X86_ABI_ARGS[idx], map_gpr(arg)));
        }
        if let Some(dst_pr) = dst
            && dst_pr.class != RegClass::Gpr
        {
            return Err(mal_bin("HostBarrier dst must be RegClass::Gpr"));
        }
        let disp32 = crate::ir::util::checked_host_table_disp32(usize::from(op_tag))?;
        let stub_wop = MachineOp::HostBarrier {
            op_tag,
            args: Vec::new(),
            dst: None,
        };
        let (save_imm, restore_imm) = if rsp_aligned_16 {
            (SAVE_ALIGNED_IMM32, RESTORE_ALIGNED_IMM32)
        } else {
            (SAVE_UNALIGNED_IMM32, RESTORE_UNALIGNED_IMM32)
        };
        self.emit_call_placeholder(save_imm, stub_wop.clone());
        self.emit_parallel_gpr_moves(&arg_moves, wop.clone(), sn);
        if self.used_ymm {
            self.noop(&VZEROUPPER_BYTES);
            self.used_ymm = false;
        }
        let mut call = HostTableReg::R15.call_prefix().to_vec();
        call.extend_from_slice(&disp32.to_le_bytes());
        self.raw(&call, &wop, sn);
        if let Some(dst_pr) = dst {
            let d = map_gpr(dst_pr);
            if let Some(pos) = CALLER_SAVED_GPRS.iter().position(|&r| r == d) {
                let disp = ((CALLER_SAVED_GPRS.len() - 1 - pos) * 8) as i32;
                let store = Self::encode_mem(&[], &[0x89], RAX, RSP, None, disp, true);
                self.emit_raw_insn(&store, wop, sn);
            } else {
                self.emit_mov_rr(d, RAX, wop, sn);
            }
        }
        self.emit_call_placeholder(restore_imm, stub_wop);
        Ok(())
    }
}
