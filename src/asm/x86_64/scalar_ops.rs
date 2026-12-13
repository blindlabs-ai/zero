//! Scalar ALU/unary/cmp, packed narrow store, Barrett/Mersenne, and `CmpBranch`
//! emission helpers for `X86Builder`.

use crate::asm::backend_common::mal_bin;
use crate::asm::isle::{LoweredFunction, SelectedClass, UnaryKind, invert_cmp_kind};
use crate::ir::{
    AluKind, CmpKind, DangerSignal, ElemTy, MachineOp, MachineOperand, NodeId, PhysReg, RegClass,
};

use super::encode::{
    R11, RAX, RCX, RDX, RSI, X86Builder, map_gpr, map_vec, modrm, rex_byte, vec_vex_l,
};

const CMP_JCC: [u8; 10] = [0x84, 0x85, 0x8C, 0x8E, 0x8F, 0x8D, 0x82, 0x86, 0x87, 0x83];

const fn cmp_jcc(kind: CmpKind) -> u8 {
    CMP_JCC[kind as usize]
}

impl X86Builder {
    pub(super) fn emit_load_extend(
        &mut self,
        lf: &LoweredFunction,
        dst: PhysReg,
        buf: u8,
        idx: Option<PhysReg>,
        disp: i32,
        src_ty: ElemTy,
        dst_ty: ElemTy,
        lanes: u8,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) -> Result<(), DangerSignal> {
        let br = self.buf_hw_reg(lf, buf)?;
        let idx_sib = idx.map(|ir| (map_gpr(ir), src_ty.scale_shift()));
        if lanes == 1 && src_ty == ElemTy::U16 && dst_ty == ElemTy::F32 {
            let vd = map_vec(dst, self.max_vecs);
            let bytes = Self::encode_mem(&[], &[0x0F, 0xB7], R11, br, idx_sib, disp, false);
            self.emit_raw_insn(&bytes, wop.clone(), sn);
            self.emit_vex_rrr(1, 1, 0, 0, 0x6E, vd, 0, R11, wop.clone(), sn);
            self.emit_vex_rrr(2, 1, 0, 0, 0x13, vd, 0, vd, wop, sn);
            return Ok(());
        }
        let (opc, l) = match (src_ty, dst_ty) {
            (ElemTy::I8, ElemTy::I16 | ElemTy::U16) => (0x20, u8::from(lanes > 8)),
            (ElemTy::U8, ElemTy::I16 | ElemTy::U16) => (0x30, u8::from(lanes > 8)),
            (ElemTy::U16, ElemTy::I32 | ElemTy::U32) => (0x33, u8::from(lanes > 4)),
            (ElemTy::U16, ElemTy::F32) => (0x13, u8::from(lanes > 4)),
            (ElemTy::U32, ElemTy::I64 | ElemTy::U64) => (0x35, u8::from(lanes > 2)),
            _ => {
                return Err(mal_bin(format!(
                    "unsupported LoadExtend {src_ty:?} -> {dst_ty:?}"
                )));
            }
        };
        self.emit_vex_mem(
            [2, 1, l, 0],
            opc,
            map_vec(dst, self.max_vecs),
            (br, idx_sib, disp),
            wop,
            sn,
        );
        Ok(())
    }

    pub(super) fn emit_store_pack(
        &mut self,
        lf: &LoweredFunction,
        mem_ref: (u8, Option<PhysReg>, i32),
        regs: (PhysReg, Option<PhysReg>),
        tys: (ElemTy, ElemTy, bool, u8),
        wop: MachineOp,
        sn: Option<NodeId>,
    ) -> Result<(), DangerSignal> {
        let (buf, idx, disp) = mem_ref;
        let (lhs, rhs) = regs;
        let (src_ty, dst_ty, saturating, lanes) = tys;
        let br = self.buf_hw_reg(lf, buf)?;
        let idx_sib = idx.map(|ir| (map_gpr(ir), dst_ty.scale_shift()));
        let mem = (br, idx_sib, disp);
        let (vl, vr) = (
            map_vec(lhs, self.max_vecs),
            rhs.map_or_else(
                || map_vec(lhs, self.max_vecs),
                |r| map_vec(r, self.max_vecs),
            ),
        );
        let (sc, tmp) = (self.max_vecs - 1, self.max_vecs - 2);
        if src_ty == ElemTy::I32 && matches!(dst_ty, ElemTy::U64 | ElemTy::I64) {
            return Err(mal_bin(format!(
                "StorePack 0x35 vpmovzxdq disallows signed {src_ty:?} -> {dst_ty:?}"
            )));
        }
        if src_ty == ElemTy::U32 && matches!(dst_ty, ElemTy::U64 | ElemTy::I64) {
            let l = u8::from(lanes > 2);
            self.v38(l, 0x35, sc, 0, vl, &wop, sn);
            self.emit_vex_mem([1, 2, l, 0], 0x7F, sc, mem, wop.clone(), sn);
            if lanes > 4 {
                self.vpermq(tmp, vl, 0x4E, &wop, sn);
                self.v38(1, 0x35, sc, 0, tmp, &wop, sn);
                self.emit_vex_mem([1, 2, 1, 0], 0x7F, sc, (br, idx_sib, disp + 32), wop, sn);
            }
        } else if matches!(src_ty, ElemTy::I64 | ElemTy::U64)
            && matches!(dst_ty, ElemTy::U16 | ElemTy::I16)
        {
            self.v38(1, 0x2B, sc, vl, vr, &wop, sn);
            self.vpermq(tmp, sc, 0x4E, &wop, sn);
            self.v38(0, 0x2B, sc, sc, tmp, &wop, sn);
            self.vpshufd(0, sc, sc, 0xD8, &wop, sn);
            let (pp, opc) = if lanes <= 4 { (1, 0xD6) } else { (2, 0x7F) };
            self.emit_vex_mem([1, pp, 0, 0], opc, sc, mem, wop, sn);
        } else if matches!(src_ty, ElemTy::I32 | ElemTy::U32)
            && matches!(dst_ty, ElemTy::U16 | ElemTy::I16)
        {
            if lanes <= 4 {
                self.v38(0, 0x2B, sc, vl, vl, &wop, sn);
                self.emit_vex_mem([1, 1, 0, 0], 0xD6, sc, mem, wop, sn);
            } else if lanes <= 8 {
                self.vpermq(tmp, vl, 0x4E, &wop, sn);
                self.v38(0, 0x2B, sc, vl, tmp, &wop, sn);
                self.emit_vex_mem([1, 2, 0, 0], 0x7F, sc, mem, wop, sn);
            } else {
                self.v38(1, 0x2B, sc, vl, vr, &wop, sn);
                self.vpermq(sc, sc, 0xD8, &wop, sn);
                self.emit_vex_mem([1, 2, 1, 0], 0x7F, sc, mem, wop, sn);
            }
        } else if matches!(src_ty, ElemTy::I64 | ElemTy::U64)
            && matches!(dst_ty, ElemTy::I32 | ElemTy::U32)
        {
            if saturating && dst_ty == ElemTy::I32 {
                self.emit_clamp_i64_to_i32(vl, tmp, sc, &wop, sn);
                if vr != vl {
                    self.emit_clamp_i64_to_i32(vr, tmp, sc, &wop, sn);
                }
            }
            self.vpshufd(1, tmp, vl, 0xD8, &wop, sn);
            self.vpermq(tmp, tmp, 0xD8, &wop, sn);
            self.vpshufd(1, sc, vr, 0xD8, &wop, sn);
            self.vpermq(sc, sc, 0x80, &wop, sn);
            self.emit_vex_rri(3, 1, 1, 0, 0x02, sc, tmp, sc, 0xF0, wop.clone(), sn);
            self.emit_vex_mem([1, 2, 1, 0], 0x7F, sc, mem, wop, sn);
        } else {
            let opc = if saturating && dst_ty == ElemTy::I8 {
                0x63
            } else {
                0x67
            };
            let pack_l = u8::from(lanes > 8);
            self.v66(pack_l, opc, sc, vl, vr, &wop, sn);
            if lanes > 8 {
                self.vpermq(sc, sc, 0xD8, &wop, sn);
            }
            let (pp, l, st_opc) = if lanes <= 8 {
                (1, 0, 0xD6)
            } else {
                (2, u8::from(lanes > 16), 0x7F)
            };
            self.emit_vex_mem([1, pp, l, 0], st_opc, sc, mem, wop, sn);
        }
        Ok(())
    }

    pub(super) fn emit_barrett_div(
        &mut self,
        dst: PhysReg,
        src: PhysReg,
        mul_const: i64,
        shift: u8,
        signed: bool,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) -> Result<(), DangerSignal> {
        if dst.class == RegClass::Vec {
            if signed || (mul_const as u64) > u64::from(u32::MAX) || shift >= 64 {
                return Err(mal_bin(format!(
                    "Vec BarrettDiv requires unsigned 32-bit mul_const and shift < 64 (signed={signed}, mul_const={mul_const}, shift={shift})"
                )));
            }
            let (vd, vs, sc) = (
                map_vec(dst, self.max_vecs),
                map_vec(src, self.max_vecs),
                self.max_vecs - 1,
            );
            self.emit_mov_imm64(R11, mul_const, wop.clone(), sn);
            self.emit_vex_rrr(1, 1, 0, 1, 0x6E, sc, 0, R11, wop.clone(), sn);
            self.v38(1, 0x59, sc, 0, sc, &wop, sn);
            self.v66(1, 0xF4, vd, vs, sc, &wop, sn);
            self.vsh(1, 0x73, 2, vd, vd, shift, &wop, sn);
            return Ok(());
        }
        let (d, s) = (map_gpr(dst), map_gpr(src));
        let (save_rax, save_rdx) = (d != RAX, d != RDX);
        if save_rax {
            self.emit_push(RAX);
        }
        if save_rdx {
            self.emit_push(RDX);
        }
        if signed {
            let m = if d != RCX { RCX } else { RSI };
            self.emit_push(m);
            self.emit_mov_rr(RAX, s, wop.clone(), sn);
            self.emit_mov_rr(m, RAX, wop.clone(), sn);
            self.shift64_ri(7, m, 63, &wop, sn);
            self.op_rr(true, 0x31, m, RAX, &wop, sn);
            self.op_rr(true, 0x29, m, RAX, &wop, sn);
            self.emit_mov_imm64(R11, mul_const, wop.clone(), sn);
            self.op_rr(true, 0xF7, 4, R11, &wop, sn);
            if shift >= 64 {
                self.emit_mov_rr(RAX, RDX, wop.clone(), sn);
                if (1..64).contains(&(shift - 64)) {
                    self.shift64_ri(5, RAX, shift - 64, &wop, sn);
                }
            } else if shift > 0 {
                self.shift64_ri(5, RAX, shift, &wop, sn);
                self.shift64_ri(4, RDX, 64 - shift, &wop, sn);
                self.op_rr(true, 0x09, RDX, RAX, &wop, sn);
            }
            self.op_rr(true, 0x31, m, RAX, &wop, sn);
            self.op_rr(true, 0x29, m, RAX, &wop, sn);
            self.emit_mov_rr(d, RAX, wop, sn);
            self.emit_pop(m);
        } else {
            self.emit_mov_rr(RAX, s, wop.clone(), sn);
            self.emit_mov_imm64(R11, mul_const, wop.clone(), sn);
            self.op_rr(true, 0xF7, 4, R11, &wop, sn);
            if shift >= 64 {
                self.emit_mov_rr(d, RDX, wop.clone(), sn);
                if (1..64).contains(&(shift - 64)) {
                    self.shift64_ri(5, d, shift - 64, &wop, sn);
                }
            } else {
                if shift > 0 {
                    self.shift64_ri(5, RAX, shift, &wop, sn);
                    self.shift64_ri(4, RDX, 64 - shift, &wop, sn);
                    self.op_rr(true, 0x09, RDX, RAX, &wop, sn);
                }
                self.emit_mov_rr(d, RAX, wop, sn);
            }
        }
        if save_rdx {
            self.emit_pop(RDX);
        }
        if save_rax {
            self.emit_pop(RAX);
        }
        Ok(())
    }

    pub(super) fn emit_mersenne_rem(
        &mut self,
        lf: &LoweredFunction,
        class: SelectedClass,
        dst: PhysReg,
        src: PhysReg,
        k: u8,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) {
        let mask = if k >= 63 {
            i64::MAX
        } else {
            (1i64 << u32::from(k)) - 1
        };
        if dst.class == RegClass::Vec {
            let (vd, vs, sc, tmp) = (
                map_vec(dst, self.max_vecs),
                map_vec(src, self.max_vecs),
                self.max_vecs - 1,
                self.max_vecs - 2,
            );
            let l = vec_vex_l(lf, class);
            self.emit_mov_imm64(R11, mask, wop.clone(), sn);
            self.emit_vex_rrr(1, 1, 0, 1, 0x6E, sc, 0, R11, wop.clone(), sn);
            self.v38(l, 0x59, sc, 0, sc, &wop, sn);
            self.vsh(l, 0x73, 2, tmp, vs, k, &wop, sn);
            self.v66(l, 0xDB, vd, vs, sc, &wop, sn);
            self.v66(l, 0xD4, vd, vd, tmp, &wop, sn);
            self.v38(l, 0x29, tmp, tmp, tmp, &wop, sn);
            self.vsh(l, 0x73, 2, tmp, tmp, 63, &wop, sn);
            self.v66(l, 0xD4, tmp, vd, tmp, &wop, sn);
            self.vsh(l, 0x73, 2, tmp, tmp, k, &wop, sn);
            self.v66(l, 0xD4, vd, vd, tmp, &wop, sn);
            self.v66(l, 0xDB, vd, vd, sc, &wop, sn);
            return;
        }
        let (d, s) = (map_gpr(dst), map_gpr(src));
        self.emit_mov_rr(R11, s, wop.clone(), sn);
        self.shift64_ri(5, R11, k, &wop, sn);
        if d != s {
            self.emit_mov_rr(d, s, wop.clone(), sn);
        }
        if (1..64).contains(&k) {
            self.shift64_ri(4, d, 64 - k, &wop, sn);
            self.shift64_ri(5, d, 64 - k, &wop, sn);
        } else if k == 0 {
            self.emit_mov_imm64(d, 0, wop.clone(), sn);
        }
        self.op_rr(true, 0x01, R11, d, &wop, sn);
        self.emit_mov_rr(R11, d, wop.clone(), sn);
        self.raw(
            &[rex_byte(true, 0, 0, R11), 0x83, modrm(3, 0, R11), 1],
            &wop,
            sn,
        );
        self.shift64_ri(5, R11, k, &wop, sn);
        self.op_rr(true, 0x01, R11, d, &wop, sn);
        if (1..64).contains(&k) {
            self.shift64_ri(4, d, 64 - k, &wop, sn);
            self.shift64_ri(5, d, 64 - k, &wop, sn);
        }
    }

    pub(super) fn emit_cmp_branch(
        &mut self,
        kind: CmpKind,
        lhs: PhysReg,
        rhs: MachineOperand,
        invert: bool,
        target_block: usize,
        sn: Option<NodeId>,
    ) {
        let eff_kind = if invert { invert_cmp_kind(kind) } else { kind };
        let cmp_wop = MachineOp::CmpBranch {
            kind: eff_kind,
            lhs,
            rhs,
            target_block,
        };
        let l = map_gpr(lhs);
        match rhs {
            MachineOperand::Reg(r) => self.op_rr(true, 0x39, map_gpr(r), l, &cmp_wop, sn),
            MachineOperand::Imm(c) => {
                if let Ok(imm8) = i8::try_from(c) {
                    self.raw(
                        &[rex_byte(true, 0, 0, l), 0x83, modrm(3, 7, l), imm8 as u8],
                        &cmp_wop,
                        sn,
                    );
                } else if let Ok(imm32) = i32::try_from(c) {
                    let b = imm32.to_le_bytes();
                    self.raw(
                        &[
                            rex_byte(true, 0, 0, l),
                            0x81,
                            modrm(3, 7, l),
                            b[0],
                            b[1],
                            b[2],
                            b[3],
                        ],
                        &cmp_wop,
                        sn,
                    );
                } else {
                    self.emit_mov_imm64(R11, c, cmp_wop.clone(), sn);
                    self.op_rr(true, 0x39, R11, l, &cmp_wop, sn);
                }
            }
            MachineOperand::Mem { .. } | MachineOperand::StackSlot(_) => {}
        }
        self.emit_jcc_rel32(cmp_jcc(eff_kind), target_block, cmp_wop, sn);
    }

    pub(super) fn emit_normalize_elem_ty(
        &mut self,
        hw_reg: u8,
        elem_ty: ElemTy,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) {
        match elem_ty {
            ElemTy::I8 => self.op_rr2(true, 0x0F, 0xBE, hw_reg, hw_reg, &wop, sn),
            ElemTy::U8 => self.op_rr2(false, 0x0F, 0xB6, hw_reg, hw_reg, &wop, sn),
            ElemTy::I16 => self.op_rr2(true, 0x0F, 0xBF, hw_reg, hw_reg, &wop, sn),
            ElemTy::U16 => self.op_rr2(false, 0x0F, 0xB7, hw_reg, hw_reg, &wop, sn),
            ElemTy::I32 => self.op_rr(true, 0x63, hw_reg, hw_reg, &wop, sn),
            ElemTy::U32 | ElemTy::F32 => self.op_rr(false, 0x89, hw_reg, hw_reg, &wop, sn),
            ElemTy::Bool => {
                self.op_rr(true, 0x85, hw_reg, hw_reg, &wop, sn);
                if hw_reg >= 4 {
                    self.raw(
                        &[
                            rex_byte(false, 0, 0, hw_reg),
                            0x0F,
                            0x95,
                            modrm(3, 0, hw_reg),
                        ],
                        &wop,
                        sn,
                    );
                } else {
                    self.raw(&[0x0F, 0x95, modrm(3, 0, hw_reg)], &wop, sn);
                }
                self.op_rr2(true, 0x0F, 0xB6, hw_reg, hw_reg, &wop, sn);
            }
            ElemTy::I64 | ElemTy::U64 | ElemTy::F64 | ElemTy::Ptr | ElemTy::MemToken => {}
        }
    }

    pub(super) fn emit_scalar_alu(
        &mut self,
        kind: AluKind,
        dst: PhysReg,
        lhs: PhysReg,
        rhs: MachineOperand,
        elem_ty: ElemTy,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) {
        let (d, l) = (map_gpr(dst), map_gpr(lhs));
        if matches!(kind, AluKind::Div | AluKind::Rem) {
            let r_val = match rhs {
                MachineOperand::Reg(r) => map_gpr(r),
                MachineOperand::Imm(c) => {
                    self.emit_mov_imm64(R11, c, wop.clone(), sn);
                    R11
                }
                MachineOperand::Mem { .. } | MachineOperand::StackSlot(_) => R11,
            };
            self.emit_mov_rr(R11, r_val, wop.clone(), sn);
            let (save_rax, save_rdx) = (d != RAX, d != RDX);
            if save_rax {
                self.emit_push(RAX);
            }
            if save_rdx {
                self.emit_push(RDX);
            }
            self.emit_mov_rr(RAX, l, wop.clone(), sn);
            if elem_ty.bits() < 64 {
                self.emit_normalize_elem_ty(RAX, elem_ty, wop.clone(), sn);
                self.emit_normalize_elem_ty(R11, elem_ty, wop.clone(), sn);
            }
            if elem_ty.is_unsigned() {
                self.raw(&[0x31, 0xD2], &wop, sn);
                self.op_rr(true, 0xF7, 6, R11, &wop, sn);
            } else {
                self.raw(&[0x48, 0x99], &wop, sn);
                self.op_rr(true, 0xF7, 7, R11, &wop, sn);
            }
            self.emit_mov_rr(
                d,
                if kind == AluKind::Rem { RDX } else { RAX },
                wop.clone(),
                sn,
            );
            if save_rdx {
                self.emit_pop(RDX);
            }
            if save_rax {
                self.emit_pop(RAX);
            }
            self.emit_normalize_elem_ty(d, elem_ty, wop, sn);
            return;
        }
        let (is_u32, w64) = (elem_ty == ElemTy::U32, elem_ty != ElemTy::U32);
        if matches!(kind, AluKind::Shl | AluKind::Shr | AluKind::Ushr)
            && let MachineOperand::Reg(r) = rhs
            && map_gpr(r) == d
            && d != l
        {
            let sub = match kind {
                AluKind::Shl => 4,
                AluKind::Shr => 7,
                _ => 5,
            };
            let (src_l, shift_dst) = if d == RCX {
                (l, R11)
            } else {
                self.emit_mov_rr(R11, RCX, wop.clone(), sn);
                self.emit_mov_rr(RCX, d, wop.clone(), sn);
                (if l == RCX { R11 } else { l }, d)
            };
            if is_u32 {
                self.opt_rr(false, 0x89, src_l, shift_dst, &wop, sn);
            } else {
                self.emit_mov_rr(shift_dst, src_l, wop.clone(), sn);
            }
            self.opt_rr(w64, 0xD3, sub, shift_dst, &wop, sn);
            self.emit_mov_rr(RCX, R11, wop.clone(), sn);
            if !is_u32 {
                self.emit_normalize_elem_ty(d, elem_ty, wop, sn);
            }
            return;
        }
        enum RhsHw {
            Reg(u8),
            Imm(i64),
            None,
        }
        let comm = matches!(
            kind,
            AluKind::Add | AluKind::Mul | AluKind::And | AluKind::Or | AluKind::Xor
        );
        let (l, rhs_hw) = match rhs {
            MachineOperand::Reg(r) => {
                let rr = map_gpr(r);
                if rr == d && d != l {
                    if comm {
                        (d, RhsHw::Reg(l))
                    } else {
                        self.emit_mov_rr(R11, rr, wop.clone(), sn);
                        (l, RhsHw::Reg(R11))
                    }
                } else {
                    (l, RhsHw::Reg(rr))
                }
            }
            MachineOperand::Imm(c) => (l, RhsHw::Imm(c)),
            MachineOperand::Mem { .. } | MachineOperand::StackSlot(_) => (l, RhsHw::None),
        };
        let push_rex = |v: &mut Vec<u8>, w: bool, reg: u8, base: u8| {
            if w || reg >= 8 || base >= 8 {
                v.push(rex_byte(w, reg, 0, base));
            }
        };
        if d != l {
            if is_u32 {
                self.opt_rr(false, 0x89, l, d, &wop, sn);
            } else {
                self.emit_mov_rr(d, l, wop.clone(), sn);
            }
        }
        match kind {
            AluKind::Add | AluKind::Sub | AluKind::And | AluKind::Or | AluKind::Xor => {
                let (rr_opc, subop) = match kind {
                    AluKind::Add => (0x01, 0),
                    AluKind::Sub => (0x29, 5),
                    AluKind::And => (0x21, 4),
                    AluKind::Or => (0x09, 1),
                    _ => (0x31, 6),
                };
                match rhs_hw {
                    RhsHw::Reg(rr) => self.opt_rr(w64, rr_opc, rr, d, &wop, sn),
                    RhsHw::Imm(c) => {
                        let eff_c = if is_u32 {
                            i64::from(c as u32 as i32)
                        } else {
                            c
                        };
                        if let Ok(imm8) = i8::try_from(eff_c) {
                            let mut v = Vec::with_capacity(4);
                            push_rex(&mut v, w64, 0, d);
                            v.extend_from_slice(&[0x83, modrm(3, subop, d), imm8 as u8]);
                            self.raw(&v, &wop, sn);
                        } else if let Ok(imm32) = i32::try_from(eff_c) {
                            let mut v = Vec::with_capacity(7);
                            push_rex(&mut v, w64, 0, d);
                            v.extend_from_slice(&[0x81, modrm(3, subop, d)]);
                            v.extend_from_slice(&imm32.to_le_bytes());
                            self.raw(&v, &wop, sn);
                        } else {
                            self.emit_mov_imm64(R11, c, wop.clone(), sn);
                            self.op_rr(true, rr_opc, R11, d, &wop, sn);
                        }
                    }
                    RhsHw::None => {}
                }
            }
            AluKind::Mul => match rhs_hw {
                RhsHw::Reg(rr) => {
                    let mut v = Vec::with_capacity(4);
                    push_rex(&mut v, w64, d, rr);
                    v.extend_from_slice(&[0x0F, 0xAF, modrm(3, d, rr)]);
                    self.raw(&v, &wop, sn);
                }
                RhsHw::Imm(c) => {
                    let eff_c = if is_u32 {
                        i64::from(c as u32 as i32)
                    } else {
                        c
                    };
                    if let Ok(imm32) = i32::try_from(eff_c) {
                        let mut v = Vec::with_capacity(7);
                        push_rex(&mut v, w64, d, d);
                        v.extend_from_slice(&[0x69, modrm(3, d, d)]);
                        v.extend_from_slice(&imm32.to_le_bytes());
                        self.raw(&v, &wop, sn);
                    } else {
                        self.emit_mov_imm64(R11, c, wop.clone(), sn);
                        self.op_rr2(true, 0x0F, 0xAF, d, R11, &wop, sn);
                    }
                }
                RhsHw::None => {}
            },
            AluKind::Shl | AluKind::Shr | AluKind::Ushr => {
                let sub = match kind {
                    AluKind::Shl => 4,
                    AluKind::Shr => 7,
                    _ => 5,
                };
                match rhs_hw {
                    RhsHw::Imm(c) => {
                        let sh = (c as u8) & if is_u32 { 31 } else { 63 };
                        let mut v = Vec::with_capacity(4);
                        push_rex(&mut v, w64, 0, d);
                        if sh == 1 {
                            v.extend_from_slice(&[0xD1, modrm(3, sub, d)]);
                        } else {
                            v.extend_from_slice(&[0xC1, modrm(3, sub, d), sh]);
                        }
                        self.raw(&v, &wop, sn);
                    }
                    RhsHw::Reg(rr) => {
                        let swap = rr != RCX;
                        if swap {
                            self.emit_mov_rr(R11, RCX, wop.clone(), sn);
                            self.emit_mov_rr(RCX, rr, wop.clone(), sn);
                        }
                        let tgt = if swap && d == RCX { R11 } else { d };
                        self.opt_rr(w64, 0xD3, sub, tgt, &wop, sn);
                        if swap {
                            self.emit_mov_rr(RCX, R11, wop.clone(), sn);
                        }
                    }
                    RhsHw::None => {}
                }
            }
            AluKind::Min | AluKind::Max => {
                let rr = match rhs_hw {
                    RhsHw::Reg(rr) if elem_ty.bits() < 64 && rr != d => {
                        if rr != R11 {
                            self.emit_mov_rr(R11, rr, wop.clone(), sn);
                        }
                        self.emit_normalize_elem_ty(R11, elem_ty, wop.clone(), sn);
                        R11
                    }
                    RhsHw::Reg(rr) => rr,
                    RhsHw::Imm(c) => {
                        self.emit_mov_imm64(R11, elem_ty.cast_i64(c), wop.clone(), sn);
                        R11
                    }
                    RhsHw::None => R11,
                };
                if elem_ty.bits() < 64 {
                    self.emit_normalize_elem_ty(d, elem_ty, wop.clone(), sn);
                }
                self.op_rr(true, 0x39, rr, d, &wop, sn);
                let cc = match (kind, elem_ty.is_unsigned()) {
                    (AluKind::Min, false) => 0x4F,
                    (AluKind::Min, true) => 0x47,
                    (AluKind::Max, false) => 0x4C,
                    _ => 0x42,
                };
                self.op_rr2(true, 0x0F, cc, d, rr, &wop, sn);
            }
            _ => {}
        }
        if !is_u32 || matches!(kind, AluKind::Min | AluKind::Max) {
            self.emit_normalize_elem_ty(d, elem_ty, wop, sn);
        }
    }

    pub(super) fn emit_scalar_unary(
        &mut self,
        op: UnaryKind,
        dst: PhysReg,
        src: PhysReg,
        elem_ty: ElemTy,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) {
        let (d, s, is_u32) = (map_gpr(dst), map_gpr(src), elem_ty == ElemTy::U32);
        match op {
            UnaryKind::BitNot | UnaryKind::Neg => {
                if d != s {
                    if is_u32 {
                        self.opt_rr(false, 0x89, s, d, &wop, sn);
                    } else {
                        self.emit_mov_rr(d, s, wop.clone(), sn);
                    }
                }
                let sub = if op == UnaryKind::BitNot { 2 } else { 3 };
                self.opt_rr(!is_u32, 0xF7, sub, d, &wop, sn);
                if is_u32 {
                    return;
                }
            }
            UnaryKind::Abs => {
                if d != s {
                    self.emit_mov_rr(d, s, wop.clone(), sn);
                }
                self.emit_mov_rr(R11, d, wop.clone(), sn);
                self.op_rr(true, 0xF7, 3, R11, &wop, sn);
                self.op_rr(true, 0x85, d, d, &wop, sn);
                self.op_rr2(true, 0x0F, 0x48, d, R11, &wop, sn);
            }
            UnaryKind::Popcnt => self.raw(
                &[0xF3, rex_byte(true, d, 0, s), 0x0F, 0xB8, modrm(3, d, s)],
                &wop,
                sn,
            ),
            UnaryKind::Tzcnt => self.raw(
                &[0xF3, rex_byte(true, d, 0, s), 0x0F, 0xBC, modrm(3, d, s)],
                &wop,
                sn,
            ),
            UnaryKind::Lzcnt => self.raw(
                &[0xF3, rex_byte(true, d, 0, s), 0x0F, 0xBD, modrm(3, d, s)],
                &wop,
                sn,
            ),
            UnaryKind::FSqrt => {}
        }
        self.emit_normalize_elem_ty(d, elem_ty, wop, sn);
    }

    pub(super) fn emit_scalar_cmp(
        &mut self,
        kind: CmpKind,
        dst: PhysReg,
        lhs: PhysReg,
        rhs: MachineOperand,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) {
        let (d, l) = (map_gpr(dst), map_gpr(lhs));
        match rhs {
            MachineOperand::Reg(r) => self.op_rr(true, 0x39, map_gpr(r), l, &wop, sn),
            MachineOperand::Imm(c) => {
                if let Ok(imm32) = i32::try_from(c) {
                    let b = imm32.to_le_bytes();
                    self.raw(
                        &[
                            rex_byte(true, 0, 0, l),
                            0x81,
                            modrm(3, 7, l),
                            b[0],
                            b[1],
                            b[2],
                            b[3],
                        ],
                        &wop,
                        sn,
                    );
                } else {
                    self.emit_mov_imm64(R11, c, wop.clone(), sn);
                    self.op_rr(true, 0x39, R11, l, &wop, sn);
                }
            }
            MachineOperand::Mem { .. } | MachineOperand::StackSlot(_) => {}
        }
        let setcc = cmp_jcc(kind) + 0x10;
        if d >= 4 {
            self.raw(
                &[rex_byte(false, 0, 0, d), 0x0F, setcc, modrm(3, 0, d)],
                &wop,
                sn,
            );
        } else {
            self.raw(&[0x0F, setcc, modrm(3, 0, d)], &wop, sn);
        }
        self.op_rr2(true, 0x0F, 0xB6, d, d, &wop, sn);
    }

    fn emit_clamp_i64_to_i32(
        &mut self,
        v: u8,
        tmp: u8,
        sc: u8,
        wop: &MachineOp,
        sn: Option<NodeId>,
    ) {
        for (bound, a, b) in [(i64::from(i32::MAX), v, tmp), (i64::from(i32::MIN), tmp, v)] {
            self.emit_mov_imm64(R11, bound, wop.clone(), sn);
            self.emit_vex_rrr(1, 1, 0, 1, 0x6E, tmp, 0, R11, wop.clone(), sn);
            self.v38(1, 0x59, tmp, 0, tmp, wop, sn);
            self.v38(1, 0x37, sc, a, b, wop, sn);
            self.vpblendvb(1, v, v, tmp, sc, wop, sn);
        }
    }
}

pub(super) fn scalar_param_only_used_in_32bit_broadcast(
    lf: &crate::asm::isle::LoweredFunction,
    pr: PhysReg,
) -> bool {
    use crate::asm::isle::LoweredOp;
    let mut bcast_uses = 0usize;
    let op_reads = |op: &MachineOperand| matches!(op, MachineOperand::Reg(r) | MachineOperand::Mem { index: Some(r), .. } if *r == pr);
    for blk in &lf.blocks {
        for instr in &blk.instrs {
            let ok = match &instr.op {
                LoweredOp::Broadcast { src, elem_ty, .. } if matches!(src, MachineOperand::Reg(s) if *s == pr) =>
                {
                    bcast_uses += 1;
                    matches!(elem_ty, ElemTy::I32 | ElemTy::U32 | ElemTy::F32)
                }
                LoweredOp::Broadcast { src, .. } | LoweredOp::Mov { src, .. } => !op_reads(src),
                LoweredOp::Load { idx, .. }
                | LoweredOp::LoadExtend { idx, .. }
                | LoweredOp::Prefetch { idx, .. } => *idx != Some(pr),
                LoweredOp::Store { idx, src, .. } => *idx != Some(pr) && *src != pr,
                LoweredOp::StorePack { idx, lhs, rhs, .. } => {
                    *idx != Some(pr) && *lhs != pr && *rhs != Some(pr)
                }
                LoweredOp::SliceLen { .. }
                | LoweredOp::Jump { .. }
                | LoweredOp::SpillLoad { .. }
                | LoweredOp::VZeroUpper => true,
                LoweredOp::Alu { lhs, rhs, .. } | LoweredOp::Cmp { lhs, rhs, .. } => {
                    *lhs != pr && !op_reads(rhs)
                }
                LoweredOp::Unary { src, .. }
                | LoweredOp::Cast { src, .. }
                | LoweredOp::BarrettDiv { src, .. }
                | LoweredOp::MersenneRem { src, .. }
                | LoweredOp::SpillStore { src, .. }
                | LoweredOp::BranchlessLsbXor { src, .. }
                | LoweredOp::SimdHReduceSum { src, .. } => *src != pr,
                LoweredOp::Select {
                    cond, t_val, f_val, ..
                } => *cond != pr && *t_val != pr && *f_val != pr,
                LoweredOp::Fma { a, b, c, .. } => *a != pr && *b != pr && *c != pr,
                LoweredOp::Shuffle { lhs, rhs, .. } => *lhs != pr && *rhs != pr,
                LoweredOp::TrapIf { lhs, rhs, .. } | LoweredOp::CmpBranch { lhs, rhs, .. } => {
                    *lhs != pr && !op_reads(rhs)
                }
                LoweredOp::BranchIf { cond, .. } => *cond != pr,
                LoweredOp::Ret { vals } | LoweredOp::HostBarrier { args: vals, .. } => {
                    !vals.contains(&pr)
                }
                LoweredOp::SimdMulI64Lo32 { lhs, rhs, .. } => *lhs != pr && !op_reads(rhs),
                LoweredOp::SimdConstMask { lhs, .. } => *lhs != pr,
            };
            if !ok {
                return false;
            }
        }
    }
    bcast_uses > 0
}
