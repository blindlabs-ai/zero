//! Zero-import `WASM32` + `SIMD128` module emitter with structured
//! `Gamma` (`if`/`else`/`end`) and `Theta` (`block`/`loop`/`br_if`/`end`) lowering.

pub mod verify;
pub mod wide_arith;

pub use verify::{WasmSummary, verify_wasm_module};
pub use wide_arith::*;

use crate::asm::backend_common::{begin_witness_block, record_witness_insn};
use crate::asm::isle::{LoweredFunction, LoweredInstr, LoweredOp, SelectedClass, UnaryKind};
use crate::ir::{
    AluKind, BinaryFormat, BinaryLayout, BlockLoweringWitness, CmpKind, DangerSignal, ElemTy,
    EquivWitness, MachineOp, MachineOperand, NodeId, PhysReg, RegClass,
};

use verify::{assemble_wasm_module, push_sleb128, push_uleb128, wasm_valtype};

const WASM_CMP_OPC: [u8; 10] = [0x51, 0x52, 0x53, 0x57, 0x55, 0x59, 0x54, 0x58, 0x56, 0x5A];

const fn cls_idx(c: SelectedClass) -> usize {
    match c {
        SelectedClass::VecU8x32 => 0,
        SelectedClass::VecI16x16 => 1,
        SelectedClass::VecI32x8 => 2,
        _ => 3,
    }
}

#[derive(Clone, Debug)]
pub struct CompiledWasm32 {
    pub kernel_sym: String,
    pub wasm_bytes: Vec<u8>,
    pub witness: EquivWitness,
    pub direct_insns: usize,
}

#[derive(Default)]
struct WasmBuilder {
    code: Vec<u8>,
    blocks: Vec<BlockLoweringWitness>,
    cur_block_idx: Option<usize>,
    insns: usize,
    param_count: usize,
    gamma_depth: usize,
    gamma_in_else: Vec<bool>,
}

fn lget(v: &mut Vec<u8>, idx: usize) {
    v.push(0x20);
    push_uleb128(v, idx);
}

fn lset(v: &mut Vec<u8>, idx: usize) {
    v.push(0x21);
    push_uleb128(v, idx);
}

fn c64(v: &mut Vec<u8>, c: i64) {
    v.push(0x42);
    push_sleb128(v, c);
}

fn c32(v: &mut Vec<u8>, c: i32) {
    v.push(0x41);
    push_sleb128(v, i64::from(c));
}

fn simd(v: &mut Vec<u8>, opc: u32) {
    v.push(0xFD);
    push_uleb128(v, opc as usize);
}

impl WasmBuilder {
    fn new(param_count: usize) -> Self {
        Self {
            param_count,
            ..Self::default()
        }
    }

    fn gpr(&self, r: PhysReg) -> usize {
        self.param_count + usize::from(r.index % 32)
    }

    fn vec(&self, r: PhysReg) -> usize {
        self.param_count + 32 + usize::from(r.index % 32)
    }

    fn slot(&self, s: u16) -> usize {
        self.param_count + 66 + usize::from(s % 64)
    }

    fn emit_bytes(&mut self, bytes: &[u8], op: MachineOp, sn: Option<NodeId>) {
        record_witness_insn(
            &mut self.code,
            &mut self.blocks,
            self.cur_block_idx,
            &mut self.insns,
            bytes,
            op,
            sn,
        );
    }

    fn op_i64(&self, v: &mut Vec<u8>, op: MachineOperand) {
        match op {
            MachineOperand::Reg(s) => lget(v, self.gpr(s)),
            MachineOperand::Imm(c) => c64(v, c),
            MachineOperand::StackSlot(s) => lget(v, self.slot(s)),
            MachineOperand::Mem { .. } => c64(v, 0),
        }
    }

    fn addr(&self, v: &mut Vec<u8>, base: PhysReg, idx: Option<PhysReg>, disp: i32, sh: u8) {
        lget(v, self.gpr(base));
        v.push(0xA7);
        if let Some(ir) = idx {
            lget(v, self.gpr(ir));
            v.push(0xA7);
            if sh > 0 {
                c32(v, i32::from(sh));
                v.push(0x74);
            }
            v.push(0x6A);
        }
        if disp != 0 {
            c32(v, disp);
            v.push(0x6A);
        }
    }

    fn emit_branch_tail(&mut self, v: &mut Vec<u8>, invert: bool, loop_hdr: bool, last_i: bool) {
        if invert {
            v.extend_from_slice(&[0x04, 0x40]);
            self.gamma_depth += 1;
            self.gamma_in_else.push(false);
        } else {
            v.extend_from_slice(&[0x0D, 0x00]);
            if last_i && (loop_hdr || self.gamma_depth == 0) {
                v.extend_from_slice(&[0x0B, 0x0B]);
            }
        }
    }

    fn emit_prologue(&mut self, lf: &LoweredFunction) {
        let (mut pi, noop) = (0usize, MachineOp::NopMarker);
        for b in 0..lf.buf_count {
            if let Some(&pr) = lf.reg_map.buf_regs.get(&(b as u8)) {
                let mut v = Vec::new();
                lget(&mut v, pi);
                v.push(0xAD);
                lset(&mut v, self.gpr(pr));
                self.emit_bytes(&v, noop.clone(), None);
                pi += 1;
            }
            if lf.buf_dyn_len.get(b).copied().unwrap_or(false) {
                if let Some(&len_pr) = lf.reg_map.buf_len_regs.get(&(b as u8)) {
                    let mut v = Vec::new();
                    lget(&mut v, pi);
                    v.push(0xAD);
                    lset(&mut v, self.gpr(len_pr));
                    self.emit_bytes(&v, noop.clone(), None);
                }
                pi += 1;
            }
        }
        for &pr in &lf.scalar_param_regs {
            if pr.class == RegClass::Gpr {
                let mut v = Vec::new();
                lget(&mut v, pi);
                lset(&mut v, self.gpr(pr));
                self.emit_bytes(&v, noop.clone(), None);
                pi += 1;
            }
        }
    }

    fn emit_lowered_op(&mut self, lf: &LoweredFunction, flags: [bool; 4], instr: &LoweredInstr) {
        let [loop_hdr, last_b, last_i, next_loop] = flags;
        let (sn, mut wop, mut v) = (instr.source_node, instr.witness_op.clone(), Vec::new());
        let ci = cls_idx(instr.class);
        match &instr.op {
            LoweredOp::Mov { dst, src } => {
                if dst.class == RegClass::Gpr {
                    self.op_i64(&mut v, *src);
                    lset(&mut v, self.gpr(*dst));
                } else if let MachineOperand::Reg(s) = *src {
                    lget(&mut v, self.vec(s));
                    lset(&mut v, self.vec(*dst));
                }
            }
            LoweredOp::SpillStore { slot, src, .. } => {
                lget(&mut v, self.gpr(*src));
                lset(&mut v, self.slot(*slot));
            }
            LoweredOp::SpillLoad { dst, slot, .. } => {
                lget(&mut v, self.slot(*slot));
                lset(&mut v, self.gpr(*dst));
            }
            LoweredOp::HostBarrier { args, dst, .. } => {
                for &a in args {
                    lget(&mut v, self.gpr(a));
                    v.push(0x1A);
                }
                if let Some(d) = dst {
                    c64(&mut v, 0);
                    lset(&mut v, self.gpr(*d));
                }
                if v.is_empty() {
                    v.push(0x01);
                }
            }
            LoweredOp::VZeroUpper
            | LoweredOp::Prefetch { .. }
            | LoweredOp::SimdHReduceSum { .. }
            | LoweredOp::SimdMulI64Lo32 { .. }
            | LoweredOp::BranchlessLsbXor { .. }
            | LoweredOp::SimdConstMask { .. } => v.push(0x01),
            LoweredOp::SliceLen { dst, buf } => {
                if let Some(lanes) = crate::asm::backend_common::slice_len_imm(lf, *buf, &wop) {
                    c64(&mut v, lanes);
                    lset(&mut v, self.gpr(*dst));
                    wop = MachineOp::Mov {
                        dst: *dst,
                        src: MachineOperand::Imm(lanes),
                    };
                } else if let Some(&len_pr) = lf.reg_map.buf_len_regs.get(buf) {
                    if *dst == len_pr {
                        return;
                    }
                    lget(&mut v, self.gpr(len_pr));
                    lset(&mut v, self.gpr(*dst));
                    wop = MachineOp::Mov {
                        dst: *dst,
                        src: MachineOperand::Reg(len_pr),
                    };
                } else {
                    c64(&mut v, 0);
                    lset(&mut v, self.gpr(*dst));
                }
            }
            LoweredOp::Load {
                dst,
                buf,
                idx,
                disp,
                elem_ty,
                ..
            } => {
                let br = lf
                    .reg_map
                    .buf_regs
                    .get(buf)
                    .copied()
                    .unwrap_or(PhysReg::gpr(*buf));
                self.addr(&mut v, br, *idx, *disp, elem_ty.scale_shift());
                if dst.class == RegClass::Vec {
                    simd(&mut v, 0x00);
                    v.extend_from_slice(&[0x04, 0x00]);
                    lset(&mut v, self.vec(*dst));
                } else {
                    let seq: &[u8] = match elem_ty {
                        ElemTy::U8 | ElemTy::Bool => &[0x2D, 0x00, 0x00, 0xAD],
                        ElemTy::I8 => &[0x2C, 0x00, 0x00, 0xAC],
                        ElemTy::U16 => &[0x2F, 0x01, 0x00, 0xAD],
                        ElemTy::I16 => &[0x2E, 0x01, 0x00, 0xAC],
                        ElemTy::U32 => &[0x28, 0x02, 0x00, 0xAD],
                        ElemTy::I32 => &[0x28, 0x02, 0x00, 0xAC],
                        _ => &[0x29, 0x03, 0x00],
                    };
                    v.extend_from_slice(seq);
                    lset(&mut v, self.gpr(*dst));
                }
            }
            LoweredOp::LoadExtend {
                dst,
                buf,
                idx,
                disp,
                src_ty,
                ..
            } => {
                self.addr(
                    &mut v,
                    PhysReg::gpr(*buf),
                    *idx,
                    *disp,
                    src_ty.scale_shift(),
                );
                simd(&mut v, 0x00);
                v.extend_from_slice(&[0x03, 0x00]);
                simd(&mut v, if *src_ty == ElemTy::I8 { 0x87 } else { 0x89 });
                lset(&mut v, self.vec(*dst));
            }
            LoweredOp::Store {
                buf,
                idx,
                disp,
                src,
                elem_ty,
                ..
            } => {
                let br = lf
                    .reg_map
                    .buf_regs
                    .get(buf)
                    .copied()
                    .unwrap_or(PhysReg::gpr(*buf));
                self.addr(&mut v, br, *idx, *disp, elem_ty.scale_shift());
                if src.class == RegClass::Vec {
                    lget(&mut v, self.vec(*src));
                    simd(&mut v, 0x0B);
                    v.extend_from_slice(&[0x04, 0x00]);
                } else {
                    lget(&mut v, self.gpr(*src));
                    let seq: &[u8] = match elem_ty {
                        ElemTy::U8 | ElemTy::I8 | ElemTy::Bool => &[0xA7, 0x3A, 0x00, 0x00],
                        ElemTy::U16 | ElemTy::I16 => &[0xA7, 0x3B, 0x01, 0x00],
                        ElemTy::U32 | ElemTy::I32 => &[0xA7, 0x36, 0x02, 0x00],
                        _ => &[0x37, 0x03, 0x00],
                    };
                    v.extend_from_slice(seq);
                }
            }
            LoweredOp::StorePack {
                buf,
                idx,
                disp,
                lhs,
                rhs,
                dst_ty,
                ..
            } => {
                self.addr(
                    &mut v,
                    PhysReg::gpr(*buf),
                    *idx,
                    *disp,
                    dst_ty.scale_shift(),
                );
                lget(&mut v, self.vec(*lhs));
                lget(&mut v, self.vec(rhs.unwrap_or(*lhs)));
                simd(&mut v, if *dst_ty == ElemTy::I8 { 0x65 } else { 0x66 });
                simd(&mut v, 0x0B);
                v.extend_from_slice(&[0x03, 0x00]);
            }
            LoweredOp::Alu {
                kind,
                dst,
                lhs,
                rhs,
                ..
            } => {
                if dst.class == RegClass::Vec {
                    lget(&mut v, self.vec(*lhs));
                    if matches!(kind, AluKind::Shl | AluKind::Shr | AluKind::Ushr)
                        && let MachineOperand::Imm(sh) = *rhs
                    {
                        c32(&mut v, sh as i32);
                        let base = match instr.class {
                            SelectedClass::VecI16x16 => 0x8Bu32,
                            SelectedClass::VecI32x8 => 0xAB,
                            SelectedClass::VecI64x4 => 0xCB,
                            _ => 0xCD,
                        };
                        let off = match kind {
                            AluKind::Shl if base != 0xCD => 0,
                            AluKind::Shr if base != 0xCD => 1,
                            _ if base != 0xCD => 2,
                            _ => 0,
                        };
                        simd(&mut v, base + off);
                    } else {
                        let r = match *rhs {
                            MachineOperand::Reg(rr) => rr,
                            _ => *lhs,
                        };
                        lget(&mut v, self.vec(r));
                        let opc = match kind {
                            AluKind::Add => [0x6E, 0x8E, 0xAE, 0xCE][ci],
                            AluKind::Sub => [0x71, 0x91, 0xB1, 0xD1][ci],
                            AluKind::Mul => [0xD5, 0x95, 0xB5, 0xD5][ci],
                            AluKind::And => 0x4E,
                            AluKind::Or => 0x50,
                            AluKind::Xor => 0x51,
                            _ => 0xAE,
                        };
                        simd(&mut v, opc);
                    }
                    lset(&mut v, self.vec(*dst));
                } else {
                    lget(&mut v, self.gpr(*lhs));
                    self.op_i64(&mut v, *rhs);
                    let opc = match kind {
                        AluKind::Sub => 0x7D,
                        AluKind::Mul => 0x7E,
                        AluKind::Div => 0x7F,
                        AluKind::Rem => 0x81,
                        AluKind::And => 0x83,
                        AluKind::Or => 0x84,
                        AluKind::Xor => 0x85,
                        AluKind::Shl => 0x86,
                        AluKind::Shr => 0x87,
                        AluKind::Ushr => 0x88,
                        _ => 0x7C,
                    };
                    v.push(opc);
                    lset(&mut v, self.gpr(*dst));
                }
            }
            LoweredOp::Unary { op, dst, src, .. } => {
                if dst.class == RegClass::Vec {
                    lget(&mut v, self.vec(*src));
                    let opc = match op {
                        UnaryKind::Abs => [0x60, 0x80, 0xA0, 0xC0][ci],
                        UnaryKind::Neg => [0x61, 0x81, 0xA1, 0xC1][ci],
                        _ => 0x4D,
                    };
                    simd(&mut v, opc);
                    lset(&mut v, self.vec(*dst));
                } else {
                    match op {
                        UnaryKind::BitNot => {
                            lget(&mut v, self.gpr(*src));
                            c64(&mut v, -1);
                            v.push(0x85);
                        }
                        UnaryKind::Neg => {
                            c64(&mut v, 0);
                            lget(&mut v, self.gpr(*src));
                            v.push(0x7D);
                        }
                        UnaryKind::Popcnt | UnaryKind::Tzcnt | UnaryKind::Lzcnt => {
                            lget(&mut v, self.gpr(*src));
                            v.push(match op {
                                UnaryKind::Popcnt => 0x7B,
                                UnaryKind::Tzcnt => 0x7A,
                                _ => 0x79,
                            });
                        }
                        _ => lget(&mut v, self.gpr(*src)),
                    }
                    lset(&mut v, self.gpr(*dst));
                }
            }
            LoweredOp::Cmp {
                kind,
                dst,
                lhs,
                rhs,
                ..
            } => {
                if dst.class == RegClass::Vec {
                    lget(&mut v, self.vec(*lhs));
                    let r = match *rhs {
                        MachineOperand::Reg(rr) => rr,
                        _ => *lhs,
                    };
                    lget(&mut v, self.vec(r));
                    let opc = match (instr.class, kind) {
                        (SelectedClass::VecU8x32, CmpKind::Ult) => 0x26,
                        (SelectedClass::VecU8x32, CmpKind::Ugt) => 0x28,
                        (_, CmpKind::Eq) => [0x23, 0x2D, 0x37, 0xD6][ci],
                        (_, CmpKind::Lt) => [0x25, 0x2F, 0x39, 0xD8][ci],
                        _ => [0x27, 0x31, 0x3B, 0xDA][ci],
                    };
                    simd(&mut v, opc);
                    lset(&mut v, self.vec(*dst));
                } else {
                    lget(&mut v, self.gpr(*lhs));
                    self.op_i64(&mut v, *rhs);
                    v.extend_from_slice(&[WASM_CMP_OPC[*kind as usize], 0xAD]);
                    lset(&mut v, self.gpr(*dst));
                }
            }
            LoweredOp::Select {
                dst,
                cond,
                t_val,
                f_val,
                ..
            } => {
                if dst.class == RegClass::Vec {
                    lget(&mut v, self.vec(*t_val));
                    lget(&mut v, self.vec(*f_val));
                    lget(&mut v, self.vec(*cond));
                    simd(&mut v, 0x52);
                    lset(&mut v, self.vec(*dst));
                } else {
                    lget(&mut v, self.gpr(*t_val));
                    lget(&mut v, self.gpr(*f_val));
                    lget(&mut v, self.gpr(*cond));
                    v.extend_from_slice(&[0xA7, 0x1B]);
                    lset(&mut v, self.gpr(*dst));
                }
            }
            LoweredOp::Cast { dst, src, .. } => {
                lget(&mut v, self.gpr(*src));
                lset(&mut v, self.gpr(*dst));
            }
            LoweredOp::Fma { dst, a, b, c } => {
                lget(&mut v, self.vec(*a));
                lget(&mut v, self.vec(*b));
                simd(&mut v, 0xE6);
                lget(&mut v, self.vec(*c));
                simd(&mut v, 0xE4);
                lset(&mut v, self.vec(*dst));
            }
            LoweredOp::BarrettDiv {
                dst,
                src,
                divisor,
                signed,
                ..
            } => {
                lget(&mut v, self.gpr(*src));
                c64(&mut v, *divisor);
                v.push(if *signed { 0x7F } else { 0x80 });
                lset(&mut v, self.gpr(*dst));
            }
            LoweredOp::MersenneRem { dst, src, k } => {
                let mask = if *k >= 63 {
                    i64::MAX
                } else {
                    (1i64 << u32::from(*k)) - 1
                };
                lget(&mut v, self.gpr(*src));
                c64(&mut v, mask);
                v.push(0x83);
                lset(&mut v, self.gpr(*dst));
            }
            LoweredOp::Broadcast {
                dst, src, elem_ty, ..
            } => {
                self.op_i64(&mut v, *src);
                let opc = match elem_ty {
                    ElemTy::U8 | ElemTy::I8 => {
                        v.push(0xA7);
                        0x0F
                    }
                    ElemTy::U16 | ElemTy::I16 => {
                        v.push(0xA7);
                        0x10
                    }
                    ElemTy::U32 | ElemTy::I32 => {
                        v.push(0xA7);
                        0x11
                    }
                    _ => 0x12,
                };
                simd(&mut v, opc);
                lset(&mut v, self.vec(*dst));
            }
            LoweredOp::Shuffle { dst, lhs, rhs, .. } => {
                lget(&mut v, self.vec(*lhs));
                lget(&mut v, self.vec(*rhs));
                simd(&mut v, 0x0D);
                v.extend_from_slice(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
                lset(&mut v, self.vec(*dst));
            }
            LoweredOp::TrapIf { cond_zero, lhs, .. } => {
                lget(&mut v, self.gpr(*lhs));
                v.extend_from_slice(&[
                    if *cond_zero { 0x50 } else { 0xA7 },
                    0x04,
                    0x40,
                    0x00,
                    0x0B,
                ]);
            }
            LoweredOp::BranchIf { cond, invert, .. } => {
                lget(&mut v, self.gpr(*cond));
                v.push(0xA7);
                self.emit_branch_tail(&mut v, *invert, loop_hdr, last_i);
            }
            LoweredOp::CmpBranch {
                kind,
                lhs,
                rhs,
                invert,
                ..
            } => {
                lget(&mut v, self.gpr(*lhs));
                self.op_i64(&mut v, *rhs);
                v.push(WASM_CMP_OPC[*kind as usize]);
                self.emit_branch_tail(&mut v, *invert, loop_hdr, last_i);
            }
            LoweredOp::Jump { .. } => {
                if next_loop {
                    v.extend_from_slice(&[0x02, 0x40, 0x03, 0x40]);
                } else if let Some(in_else) = self.gamma_in_else.last_mut() {
                    if !*in_else && last_i {
                        v.push(0x01);
                        *in_else = true;
                    } else if *in_else {
                        v.push(0x05);
                        self.gamma_in_else.pop();
                    } else {
                        v.push(0x0B);
                        self.gamma_depth = self.gamma_depth.saturating_sub(1);
                    }
                } else {
                    v.extend_from_slice(&[0x0B, 0x0B]);
                }
            }
            LoweredOp::Ret { vals } => {
                for (i, &r) in vals.iter().enumerate() {
                    if r.class == RegClass::Gpr {
                        lget(&mut v, self.gpr(r));
                        if let Some(ty) = lf.return_tys.get(i)
                            && !matches!(ty, ElemTy::I64 | ElemTy::U64)
                        {
                            v.push(0xA7);
                        }
                    }
                }
                v.push(0x0F);
                if last_b && last_i {
                    v.push(0x0B);
                }
            }
        }
        self.emit_bytes(&v, wop, sn);
    }
}

pub fn compile_wasm32(lf: &LoweredFunction) -> Result<CompiledWasm32, DangerSignal> {
    let mut param_tys = Vec::new();
    for b in 0..lf.buf_count {
        param_tys.push(0x7F);
        if lf.buf_dyn_len.get(b).copied().unwrap_or(false) {
            param_tys.push(0x7F);
        }
    }
    for &pr in &lf.scalar_param_regs {
        if pr.class == RegClass::Gpr {
            param_tys.push(0x7E);
        }
    }
    let result_tys: Vec<u8> = lf.return_tys.iter().copied().map(wasm_valtype).collect();
    let mut b = WasmBuilder::new(param_tys.len());
    let nb = lf.blocks.len();
    for (bi, block) in lf.blocks.iter().enumerate() {
        begin_witness_block(
            &mut b.code,
            &mut b.blocks,
            &mut b.cur_block_idx,
            block.id,
            block.region,
            &[],
            0,
        );
        if bi == 0 {
            b.emit_prologue(lf);
        }
        let next_loop = lf.blocks.get(bi + 1).is_some_and(|x| x.is_loop_header);
        let ni = block.instrs.len();
        for (ii, instr) in block.instrs.iter().enumerate() {
            b.emit_lowered_op(
                lf,
                [block.is_loop_header, bi + 1 == nb, ii + 1 == ni, next_loop],
                instr,
            );
        }
    }
    let kernel_sym = format!("zero_{}", lf.name);
    let (wasm_bytes, code_offset) =
        assemble_wasm_module(&kernel_sym, &param_tys, &result_tys, &b.code);
    let witness = EquivWitness {
        profile: lf.profile,
        reg_map: lf.reg_map.clone(),
        blocks: b.blocks,
        layout: BinaryLayout {
            format: BinaryFormat::Wasm32,
            entry_offset: 0,
            code_offset,
            code_len: b.code.len(),
            const_pool_len: 0,
            stack_nx: true,
            wx_enforced: true,
        },
        bytes: wasm_bytes.clone(),
    };
    Ok(CompiledWasm32 {
        kernel_sym,
        wasm_bytes,
        witness,
        direct_insns: b.insns,
    })
}
