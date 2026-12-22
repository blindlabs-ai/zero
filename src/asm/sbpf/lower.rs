//! Real `LoweredFunction` -> Solana sBPF ISA lowering and `ELF64` emission.
//!
//! Register convention:
//! - `r0`: return value / scratch accumulator
//! - `r1..=r5`: incoming ABI arguments (buffers, dynamic lengths, scalar params)
//! - `r6..=r9`: general mapped registers (callee-saved in Solana sBPF)
//! - `r10`: strictly read-only stack frame pointer (`[-frame_bytes, 0)`, max `512 B`)

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use crate::asm::backend_common::mal_bin;
use crate::asm::isle::{LoweredFunction, LoweredOp, UnaryKind};
use crate::ir::{AluKind, CmpKind, DangerSignal, ElemTy, MachineOperand, PhysReg, RegClass};

use super::disasm::disassemble_sbpf;
use super::elf::{EM_SBPF, emit_sbpf_elf};
use super::isa::{
    BPF_ALU, BPF_ALU64, BPF_K, BPF_X, R10_FP, SBPF_MAX_FRAME_BYTES, SbpfAluOp, SbpfInsn, SbpfJmpOp,
    SbpfMemSize, encode_sbpf_stream,
};
use super::verify::{SbpfVerifyReport, verify_sbpf_elf, verify_sbpf_program};

const SCRATCH_A: u8 = 0;
const SCRATCH_T: u8 = 9;

/// Compiled and verified Solana sBPF shared-object bundle.
#[derive(Clone, Debug)]
pub struct CompiledSbpf {
    pub entrypoint_sym: String,
    pub e_machine: u16,
    pub frame_bytes: u64,
    pub code_bytes: Vec<u8>,
    pub elf_bytes: Vec<u8>,
    pub disassembly: String,
    pub verify_report: SbpfVerifyReport,
}

fn mem_size_for(ty: ElemTy) -> SbpfMemSize {
    match ty {
        ElemTy::U8 | ElemTy::I8 | ElemTy::Bool => SbpfMemSize::B1,
        ElemTy::U16 | ElemTy::I16 => SbpfMemSize::H2,
        ElemTy::U32 | ElemTy::I32 | ElemTy::F32 => SbpfMemSize::W4,
        ElemTy::U64 | ElemTy::I64 | ElemTy::F64 | ElemTy::Ptr | ElemTy::MemToken => SbpfMemSize::DW8,
    }
}

fn alu_op_for(kind: AluKind) -> Result<SbpfAluOp, DangerSignal> {
    match kind {
        AluKind::Add => Ok(SbpfAluOp::Add),
        AluKind::Sub => Ok(SbpfAluOp::Sub),
        AluKind::Mul => Ok(SbpfAluOp::Mul),
        AluKind::Div => Ok(SbpfAluOp::Div),
        AluKind::Rem => Ok(SbpfAluOp::Mod),
        AluKind::And => Ok(SbpfAluOp::And),
        AluKind::Or => Ok(SbpfAluOp::Or),
        AluKind::Xor => Ok(SbpfAluOp::Xor),
        AluKind::Shl => Ok(SbpfAluOp::Lsh),
        AluKind::Ushr => Ok(SbpfAluOp::Rsh),
        AluKind::Shr => Ok(SbpfAluOp::Arsh),
        other => Err(mal_bin(format!(
            "unsupported ALU op {other:?} in integer sBPF lowering"
        ))),
    }
}

fn jmp_op_for(kind: CmpKind) -> SbpfJmpOp {
    match kind {
        CmpKind::Eq => SbpfJmpOp::Jeq,
        CmpKind::Ne => SbpfJmpOp::Jne,
        CmpKind::Lt => SbpfJmpOp::Jslt,
        CmpKind::Le => SbpfJmpOp::Jsle,
        CmpKind::Gt => SbpfJmpOp::Jsgt,
        CmpKind::Ge => SbpfJmpOp::Jsge,
        CmpKind::Ult => SbpfJmpOp::Jlt,
        CmpKind::Ule => SbpfJmpOp::Jle,
        CmpKind::Ugt => SbpfJmpOp::Jgt,
        CmpKind::Uge => SbpfJmpOp::Jge,
    }
}

fn invert_cmp(kind: CmpKind) -> CmpKind {
    match kind {
        CmpKind::Eq => CmpKind::Ne,
        CmpKind::Ne => CmpKind::Eq,
        CmpKind::Lt => CmpKind::Ge,
        CmpKind::Le => CmpKind::Gt,
        CmpKind::Gt => CmpKind::Le,
        CmpKind::Ge => CmpKind::Lt,
        CmpKind::Ult => CmpKind::Uge,
        CmpKind::Ule => CmpKind::Ugt,
        CmpKind::Ugt => CmpKind::Ule,
        CmpKind::Uge => CmpKind::Ult,
    }
}

fn is_64bit(ty: ElemTy) -> bool {
    matches!(ty, ElemTy::I64 | ElemTy::U64 | ElemTy::F64 | ElemTy::Ptr)
}

#[derive(Default)]
struct SbpfBuilder {
    insns: Vec<SbpfInsn>,
    reg_slots: BTreeMap<u8, i16>,
    buf_slots: BTreeMap<u8, i16>,
    spill_slots: BTreeMap<u16, i16>,
    next_frame_off: i16,
    block_starts: BTreeMap<usize, usize>,
    patches: Vec<(usize, usize)>,
}

impl SbpfBuilder {
    fn alloc_slot(&mut self, bytes: i16) -> Result<i16, DangerSignal> {
        let aligned = ((bytes.max(8) + 7) / 8) * 8;
        let new_off = self.next_frame_off.saturating_sub(aligned);
        if (new_off as i32) < -(SBPF_MAX_FRAME_BYTES as i32) {
            return Err(mal_bin(format!(
                "sBPF stack frame exceeds 512 B cap (requested {} B)",
                new_off.unsigned_abs()
            )));
        }
        self.next_frame_off = new_off;
        Ok(new_off)
    }

    fn slot_for_reg(&mut self, reg: PhysReg) -> Result<i16, DangerSignal> {
        if let Some(&off) = self.reg_slots.get(&reg.index) {
            return Ok(off);
        }
        let off = self.alloc_slot(8)?;
        self.reg_slots.insert(reg.index, off);
        Ok(off)
    }

    fn slot_for_buf(&mut self, buf: u8) -> Result<i16, DangerSignal> {
        if let Some(&off) = self.buf_slots.get(&buf) {
            return Ok(off);
        }
        let off = self.alloc_slot(8)?;
        self.buf_slots.insert(buf, off);
        Ok(off)
    }

    fn slot_for_spill(&mut self, slot: u16) -> Result<i16, DangerSignal> {
        if let Some(&off) = self.spill_slots.get(&slot) {
            return Ok(off);
        }
        let off = self.alloc_slot(8)?;
        self.spill_slots.insert(slot, off);
        Ok(off)
    }

    fn load_imm64(&mut self, dst: u8, val: i64) {
        if let Ok(i32_v) = i32::try_from(val) {
            self.insns.push(SbpfInsn::alu64_imm(SbpfAluOp::Mov, dst, i32_v));
        } else {
            let pair = SbpfInsn::lddw_pair(dst, val as u64);
            self.insns.push(pair[0]);
            self.insns.push(pair[1]);
        }
    }

    fn load_reg(&mut self, dst: u8, reg: PhysReg) -> Result<(), DangerSignal> {
        let off = self.slot_for_reg(reg)?;
        self.insns.push(SbpfInsn::ldx(SbpfMemSize::DW8, dst, R10_FP, off));
        Ok(())
    }

    fn store_reg(&mut self, reg: PhysReg, src: u8) -> Result<(), DangerSignal> {
        let off = self.slot_for_reg(reg)?;
        self.insns.push(SbpfInsn::stx(SbpfMemSize::DW8, R10_FP, src, off));
        Ok(())
    }

    fn load_operand(&mut self, dst: u8, op: MachineOperand) -> Result<(), DangerSignal> {
        match op {
            MachineOperand::Reg(r) => self.load_reg(dst, r),
            MachineOperand::Imm(c) => {
                self.load_imm64(dst, c);
                Ok(())
            }
            MachineOperand::Mem {
                buf,
                index,
                disp,
                elem_bytes,
            } => {
                let elem_ty = match elem_bytes {
                    1 => ElemTy::U8,
                    2 => ElemTy::U16,
                    4 => ElemTy::U32,
                    8 => ElemTy::U64,
                    other => {
                        return Err(mal_bin(format!(
                            "unsupported sBPF memory operand width {other} B"
                        )));
                    }
                };
                self.materialize_buf_addr(1, buf, index, disp, elem_ty)?;
                self.insns
                    .push(SbpfInsn::ldx(mem_size_for(elem_ty), dst, 1, 0));
                Ok(())
            }
            MachineOperand::StackSlot(s) => {
                let off = self.slot_for_spill(s)?;
                self.insns.push(SbpfInsn::ldx(SbpfMemSize::DW8, dst, R10_FP, off));
                Ok(())
            }
        }
    }

    fn materialize_buf_addr(
        &mut self,
        dst: u8,
        buf: u8,
        idx: Option<PhysReg>,
        disp: i32,
        elem_ty: ElemTy,
    ) -> Result<(), DangerSignal> {
        let boff = self.slot_for_buf(buf)?;
        self.insns.push(SbpfInsn::ldx(SbpfMemSize::DW8, dst, R10_FP, boff));
        if let Some(ir) = idx {
            self.load_reg(SCRATCH_T, ir)?;
            let sz = mem_size_for(elem_ty).bytes() as i32;
            if sz > 1 {
                self.insns.push(SbpfInsn::alu64_imm(SbpfAluOp::Mul, SCRATCH_T, sz));
            }
            self.insns.push(SbpfInsn::alu64_reg(SbpfAluOp::Add, dst, SCRATCH_T));
        }
        if disp != 0 {
            self.insns.push(SbpfInsn::alu64_imm(SbpfAluOp::Add, dst, disp));
        }
        Ok(())
    }

    fn emit_prologue(&mut self, lf: &LoweredFunction) -> Result<(), DangerSignal> {
        let mut arg_reg = 1u8;
        for b in 0..lf.buf_count {
            if arg_reg > 5 {
                return Err(mal_bin("sBPF ABI exceeds 5 argument registers (r1..=r5)"));
            }
            let boff = self.slot_for_buf(b as u8)?;
            self.insns.push(SbpfInsn::stx(SbpfMemSize::DW8, R10_FP, arg_reg, boff));
            arg_reg += 1;
            if lf.buf_dyn_len.get(b).copied().unwrap_or(false) {
                if arg_reg > 5 {
                    return Err(mal_bin("sBPF ABI exceeds 5 argument registers (r1..=r5)"));
                }
                if let Some(&len_pr) = lf.reg_map.buf_len_regs.get(&(b as u8)) {
                    self.store_reg(len_pr, arg_reg)?;
                }
                arg_reg += 1;
            }
        }
        for &pr in &lf.scalar_param_regs {
            if pr.class == RegClass::Gpr {
                if arg_reg > 5 {
                    return Err(mal_bin("sBPF ABI exceeds 5 argument registers (r1..=r5)"));
                }
                self.store_reg(pr, arg_reg)?;
                arg_reg += 1;
            }
        }
        Ok(())
    }

    fn emit_op(&mut self, op: &LoweredOp) -> Result<(), DangerSignal> {
        match op {
            LoweredOp::Mov { dst, src } => {
                self.load_operand(SCRATCH_A, *src)?;
                self.store_reg(*dst, SCRATCH_A)?;
            }
            LoweredOp::Load {
                dst,
                buf,
                idx,
                disp,
                elem_ty,
                ..
            } => {
                self.materialize_buf_addr(1, *buf, *idx, *disp, *elem_ty)?;
                self.insns.push(SbpfInsn::ldx(mem_size_for(*elem_ty), SCRATCH_A, 1, 0));
                self.store_reg(*dst, SCRATCH_A)?;
            }
            LoweredOp::LoadExtend {
                dst,
                buf,
                idx,
                disp,
                src_ty,
                ..
            } => {
                self.materialize_buf_addr(1, *buf, *idx, *disp, *src_ty)?;
                self.insns.push(SbpfInsn::ldx(mem_size_for(*src_ty), SCRATCH_A, 1, 0));
                self.store_reg(*dst, SCRATCH_A)?;
            }
            LoweredOp::Store {
                buf,
                idx,
                disp,
                src,
                elem_ty,
                ..
            } => {
                self.materialize_buf_addr(1, *buf, *idx, *disp, *elem_ty)?;
                self.load_reg(SCRATCH_A, *src)?;
                self.insns.push(SbpfInsn::stx(mem_size_for(*elem_ty), 1, SCRATCH_A, 0));
            }
            LoweredOp::StorePack {
                buf,
                idx,
                disp,
                lhs,
                dst_ty,
                ..
            } => {
                self.materialize_buf_addr(1, *buf, *idx, *disp, *dst_ty)?;
                self.load_reg(SCRATCH_A, *lhs)?;
                self.insns.push(SbpfInsn::stx(mem_size_for(*dst_ty), 1, SCRATCH_A, 0));
            }
            LoweredOp::SliceLen { dst, buf } => {
                let boff = self.slot_for_buf(*buf)?;
                self.insns.push(SbpfInsn::ldx(SbpfMemSize::DW8, SCRATCH_A, R10_FP, boff));
                self.store_reg(*dst, SCRATCH_A)?;
            }
            LoweredOp::Alu {
                kind,
                dst,
                lhs,
                rhs,
                elem_ty,
            } => {
                let sbpf_op = alu_op_for(*kind)?;
                let cls = if is_64bit(*elem_ty) { BPF_ALU64 } else { BPF_ALU };
                self.load_reg(SCRATCH_A, *lhs)?;
                match *rhs {
                    MachineOperand::Imm(c)
                        if i32::try_from(c).is_ok()
                            && !matches!(sbpf_op, SbpfAluOp::Div | SbpfAluOp::Mod) =>
                    {
                        let ci = c as i32;
                        let shift_ok = !matches!(sbpf_op, SbpfAluOp::Lsh | SbpfAluOp::Rsh | SbpfAluOp::Arsh)
                            || (ci >= 0 && ci < if cls == BPF_ALU64 { 64 } else { 32 });
                        if shift_ok {
                            self.insns.push(SbpfInsn::new(
                                cls | BPF_K | (sbpf_op as u8),
                                SCRATCH_A,
                                0,
                                0,
                                ci,
                            ));
                        } else {
                            self.load_operand(SCRATCH_T, *rhs)?;
                            self.insns.push(SbpfInsn::new(
                                cls | BPF_X | (sbpf_op as u8),
                                SCRATCH_A,
                                SCRATCH_T,
                                0,
                                0,
                            ));
                        }
                    }
                    _ => {
                        self.load_operand(SCRATCH_T, *rhs)?;
                        self.insns.push(SbpfInsn::new(
                            cls | BPF_X | (sbpf_op as u8),
                            SCRATCH_A,
                            SCRATCH_T,
                            0,
                            0,
                        ));
                    }
                }
                self.store_reg(*dst, SCRATCH_A)?;
            }
            LoweredOp::Unary { op, dst, src, elem_ty } => {
                self.load_reg(SCRATCH_A, *src)?;
                let cls = if is_64bit(*elem_ty) { BPF_ALU64 } else { BPF_ALU };
                match op {
                    UnaryKind::Neg => {
                        self.insns.push(SbpfInsn::new(cls | BPF_K | (SbpfAluOp::Neg as u8), SCRATCH_A, 0, 0, 0));
                    }
                    UnaryKind::BitNot => {
                        self.insns.push(SbpfInsn::new(cls | BPF_K | (SbpfAluOp::Xor as u8), SCRATCH_A, 0, 0, -1));
                    }
                    other => {
                        return Err(mal_bin(format!("unsupported sBPF unary op {other:?}")));
                    }
                }
                self.store_reg(*dst, SCRATCH_A)?;
            }
            LoweredOp::Cmp { kind, dst, lhs, rhs, .. } => {
                self.load_reg(1, *lhs)?;
                self.load_operand(SCRATCH_T, *rhs)?;
                self.insns.push(SbpfInsn::alu64_imm(SbpfAluOp::Mov, SCRATCH_A, 1));
                self.insns.push(SbpfInsn::jcc_reg(jmp_op_for(*kind), 1, SCRATCH_T, 1));
                self.insns.push(SbpfInsn::alu64_imm(SbpfAluOp::Mov, SCRATCH_A, 0));
                self.store_reg(*dst, SCRATCH_A)?;
            }
            LoweredOp::Select {
                dst,
                cond,
                t_val,
                f_val,
                ..
            } => {
                self.load_reg(1, *cond)?;
                self.load_reg(SCRATCH_A, *t_val)?;
                self.insns.push(SbpfInsn::jcc_imm(SbpfJmpOp::Jne, 1, 0, 1));
                self.load_reg(SCRATCH_A, *f_val)?;
                self.store_reg(*dst, SCRATCH_A)?;
            }
            LoweredOp::Cast { dst, src, to, .. } => {
                self.load_reg(SCRATCH_A, *src)?;
                if !is_64bit(*to) {
                    let bits = match to {
                        ElemTy::U8 | ElemTy::I8 | ElemTy::Bool => 0xFF,
                        ElemTy::U16 | ElemTy::I16 => 0xFFFF,
                        _ => -1,
                    };
                    if bits == -1 {
                        self.insns.push(SbpfInsn::alu32_imm(SbpfAluOp::Mov, SCRATCH_A, 0));
                    } else {
                        self.insns.push(SbpfInsn::alu64_imm(SbpfAluOp::And, SCRATCH_A, bits));
                    }
                }
                self.store_reg(*dst, SCRATCH_A)?;
            }
            LoweredOp::SpillStore { slot, src, .. } => {
                let off = self.slot_for_spill(*slot)?;
                self.load_reg(SCRATCH_A, *src)?;
                self.insns.push(SbpfInsn::stx(SbpfMemSize::DW8, R10_FP, SCRATCH_A, off));
            }
            LoweredOp::SpillLoad { dst, slot, .. } => {
                let off = self.slot_for_spill(*slot)?;
                self.insns.push(SbpfInsn::ldx(SbpfMemSize::DW8, SCRATCH_A, R10_FP, off));
                self.store_reg(*dst, SCRATCH_A)?;
            }
            LoweredOp::HostBarrier { op_tag, args, dst } => {
                for (i, &ar) in args.iter().take(5).enumerate() {
                    self.load_reg((i as u8) + 1, ar)?;
                }
                self.insns.push(SbpfInsn::call_syscall(i32::from(*op_tag)));
                if let Some(d) = dst {
                    self.store_reg(*d, SCRATCH_A)?;
                }
            }
            LoweredOp::BranchIf {
                cond,
                invert,
                target_block,
            } => {
                self.load_reg(1, *cond)?;
                let op = if *invert { SbpfJmpOp::Jeq } else { SbpfJmpOp::Jne };
                let idx = self.insns.len();
                self.insns.push(SbpfInsn::jcc_imm(op, 1, 0, 0));
                self.patches.push((idx, *target_block));
            }
            LoweredOp::CmpBranch {
                kind,
                lhs,
                rhs,
                invert,
                target_block,
            } => {
                self.load_reg(1, *lhs)?;
                self.load_operand(SCRATCH_T, *rhs)?;
                let op = jmp_op_for(if *invert { invert_cmp(*kind) } else { *kind });
                let idx = self.insns.len();
                self.insns.push(SbpfInsn::jcc_reg(op, 1, SCRATCH_T, 0));
                self.patches.push((idx, *target_block));
            }
            LoweredOp::Jump { target_block } => {
                let idx = self.insns.len();
                self.insns.push(SbpfInsn::ja(0));
                self.patches.push((idx, *target_block));
            }
            LoweredOp::Ret { vals } => {
                if let Some(&rv) = vals.first() {
                    self.load_reg(SCRATCH_A, rv)?;
                } else {
                    self.insns.push(SbpfInsn::alu64_imm(SbpfAluOp::Mov, SCRATCH_A, 0));
                }
                self.insns.push(SbpfInsn::exit());
            }
            LoweredOp::Prefetch { .. } | LoweredOp::VZeroUpper => {}
            other => {
                return Err(mal_bin(format!(
                    "unsupported LoweredOp for sBPF backend: {other:?}"
                )));
            }
        }
        Ok(())
    }

    fn patch_branches(&mut self) -> Result<(), DangerSignal> {
        for &(pc, target_blk) in &self.patches {
            let Some(&tgt_pc) = self.block_starts.get(&target_blk) else {
                return Err(mal_bin(format!("missing sBPF target block {target_blk}")));
            };
            let rel = (tgt_pc as i64) - (pc as i64) - 1;
            let rel_i16 = i16::try_from(rel)
                .map_err(|_| mal_bin(format!("sBPF branch offset {rel} overflows i16")))?;
            self.insns[pc].off = rel_i16;
        }
        Ok(())
    }
}

/// Lowers a `LoweredFunction` to an `EM_SBPF` (`263`) `ELF64` shared object.
pub fn compile_sbpf_object(lf: &LoweredFunction) -> Result<CompiledSbpf, DangerSignal> {
    compile_sbpf_so(lf, EM_SBPF)
}

/// Lowers a `LoweredFunction` to an sBPF `ELF64` shared object (`EM_SBPF = 263` or `EM_BPF = 247`).
pub fn compile_sbpf_so(lf: &LoweredFunction, e_machine: u16) -> Result<CompiledSbpf, DangerSignal> {
    let mut b = SbpfBuilder::default();
    b.emit_prologue(lf)?;
    for block in &lf.blocks {
        b.block_starts.insert(block.id, b.insns.len());
        for instr in &block.instrs {
            b.emit_op(&instr.op)?;
        }
    }
    if b.insns.last().is_none_or(|i| i.opc != super::isa::OPC_EXIT) {
        b.insns.push(SbpfInsn::alu64_imm(SbpfAluOp::Mov, SCRATCH_A, 0));
        b.insns.push(SbpfInsn::exit());
    }
    b.patch_branches()?;

    let frame_bytes = b.next_frame_off.unsigned_abs() as u64;
    if frame_bytes > SBPF_MAX_FRAME_BYTES {
        return Err(mal_bin(format!(
            "sBPF stack frame {frame_bytes} B exceeds 512 B cap"
        )));
    }
    let code_bytes = encode_sbpf_stream(&b.insns);
    let _ = verify_sbpf_program(&code_bytes, frame_bytes)?;
    let entrypoint_sym = "entrypoint".to_owned();
    let kernel_sym = format!("zero_{}", lf.name);
    let elf_bytes = emit_sbpf_elf(
        e_machine,
        &code_bytes,
        lf.name.as_bytes(),
        &entrypoint_sym,
        &[(kernel_sym.as_str(), 0, code_bytes.len() as u64)],
    )?;
    let verify_report = verify_sbpf_elf(&elf_bytes, frame_bytes)?;
    let disassembly = disassemble_sbpf(&code_bytes)?;
    Ok(CompiledSbpf {
        entrypoint_sym,
        e_machine,
        frame_bytes,
        code_bytes,
        elf_bytes,
        disassembly,
        verify_report,
    })
}
