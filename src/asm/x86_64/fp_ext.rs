//! Extended `f64`, `F16C`, and scalar/vector FP conversion emitters for `X86Builder`.

use crate::asm::backend_common::mal_bin;
use crate::asm::isle::{LoweredFunction, SelectedClass, UnaryKind};
use crate::ir::{
    AluKind, ArchProfile, CmpKind, DangerSignal, ElemTy, MachineOp, MachineOperand, NodeId,
    PhysReg, RegClass,
};

use super::encode::{R11, X86Builder, map_gpr, map_vec, modrm, rex_byte};

impl X86Builder {
    pub(super) fn emit_fp_vec_mem(
        &mut self,
        opc: u8,
        vreg: u8,
        mem: (u8, Option<(u8, u8)>, i32),
        spec: (SelectedClass, ArchProfile, ElemTy, usize),
        wop: MachineOp,
        sn: Option<NodeId>,
    ) {
        let (class, profile, elem_ty, total_bytes) = spec;
        let is_f64 = elem_ty == ElemTy::F64;
        let is_evex = matches!(class, SelectedClass::VecF32x16)
            || vreg >= 16
            || (!is_f64 && profile == ArchProfile::X86_64Avx512);
        let (pp, ll) = if matches!(class, SelectedClass::VecF32x16) {
            (0, 2)
        } else if is_f64 {
            match total_bytes {
                32 => (1, 1),
                16 => (1, 0),
                _ => (3, 0),
            }
        } else if total_bytes == 32 {
            (0, 1)
        } else if total_bytes == 16 {
            (0, 0)
        } else {
            (2, 0)
        };
        if is_evex {
            self.emit_evex_mem([1, pp, ll, 0], opc, vreg, mem, wop, sn);
        } else {
            self.emit_vex_mem([1, pp, ll, 0], opc, vreg, mem, wop, sn);
        }
    }

    pub(super) fn emit_fp_fma_op(
        &mut self,
        lf: &LoweredFunction,
        class: SelectedClass,
        dst: PhysReg,
        a: PhysReg,
        b: PhysReg,
        c: PhysReg,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) {
        let (vd, va, vb, vc) = (
            map_vec(dst, self.max_vecs),
            map_vec(a, self.max_vecs),
            map_vec(b, self.max_vecs),
            map_vec(c, self.max_vecs),
        );
        let is_f64 = matches!(class, SelectedClass::Scalar64 | SelectedClass::VecF64x4);
        let is_scalar = matches!(class, SelectedClass::Scalar32 | SelectedClass::Scalar64);
        let is_evex = matches!(class, SelectedClass::VecF32x16)
            || (!is_f64 && lf.profile == ArchProfile::X86_64Avx512);
        let l = u8::from(!is_scalar);
        let w = u8::from(is_f64);
        let mov_pp = if is_f64 {
            if is_scalar { 3 } else { 1 }
        } else {
            0
        };
        let (eff_a, eff_b) = if vd != vc && (vd == va || vd == vb) {
            let sc = self.max_vecs - 1;
            if is_evex {
                self.emit_evex_rrr(1, 0, 0, 0x10, sc, 0, vd, wop.clone(), sn);
            } else {
                self.emit_vex_rrr(1, mov_pp, l, 0, 0x10, sc, 0, vd, wop.clone(), sn);
            }
            (
                if vd == va { sc } else { va },
                if vd == vb { sc } else { vb },
            )
        } else {
            (va, vb)
        };
        if is_evex {
            if vd != vc {
                self.emit_evex_rrr(1, 0, 0, 0x28, vd, 0, vc, wop.clone(), sn);
            }
            self.emit_evex_rrr(2, 1, 0, 0xB8, vd, eff_a, eff_b, wop, sn);
        } else {
            if vd != vc {
                self.emit_vex_rrr(1, mov_pp, l, 0, 0x10, vd, 0, vc, wop.clone(), sn);
            }
            let opc = if is_scalar { 0xB9 } else { 0xB8 };
            self.emit_vex_rrr(2, 1, l, w, opc, vd, eff_a, eff_b, wop, sn);
        }
    }

    pub(super) fn emit_f64_vec_alu(
        &mut self,
        class: SelectedClass,
        l: u8,
        kind: AluKind,
        vd: u8,
        vl: u8,
        vr: u8,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) -> Result<(), DangerSignal> {
        let opc = match kind {
            AluKind::FAdd | AluKind::Add => 0x58,
            AluKind::FMul | AluKind::Mul => 0x59,
            AluKind::FSub | AluKind::Sub => 0x5C,
            AluKind::Min => 0x5D,
            AluKind::FDiv | AluKind::Div => 0x5E,
            AluKind::Max => 0x5F,
            _ => {
                return Err(mal_bin(format!("unsupported f64 VEX ALU ({kind:?}, {class:?})")));
            }
        };
        let (pp, eff_l) = if class == SelectedClass::VecF64x4 {
            (1, l)
        } else {
            (3, 0)
        };
        self.emit_vex_rrr(1, pp, eff_l, 0, opc, vd, vl, vr, wop, sn);
        Ok(())
    }

    pub(super) fn emit_f64_vec_unary(
        &mut self,
        class: SelectedClass,
        l: u8,
        op: UnaryKind,
        vd: u8,
        vs: u8,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) {
        let sc = self.max_vecs - 1;
        match op {
            UnaryKind::Abs => {
                self.emit_mov_imm64(R11, 0x7FFF_FFFF_FFFF_FFFFu64 as i64, wop.clone(), sn);
                self.emit_vex_rrr(1, 1, 0, 1, 0x6E, sc, 0, R11, wop.clone(), sn);
                let eff_l = if class == SelectedClass::VecF64x4 {
                    self.v38(l, 0x19, sc, 0, sc, &wop, sn);
                    l
                } else {
                    0
                };
                self.emit_vex_rrr(1, 1, eff_l, 0, 0x54, vd, vs, sc, wop, sn);
            }
            UnaryKind::Neg => {
                self.emit_mov_imm64(R11, 0x8000_0000_0000_0000u64 as i64, wop.clone(), sn);
                self.emit_vex_rrr(1, 1, 0, 1, 0x6E, sc, 0, R11, wop.clone(), sn);
                let eff_l = if class == SelectedClass::VecF64x4 {
                    self.v38(l, 0x19, sc, 0, sc, &wop, sn);
                    l
                } else {
                    0
                };
                self.emit_vex_rrr(1, 1, eff_l, 0, 0x57, vd, vs, sc, wop, sn);
            }
            UnaryKind::FSqrt => {
                if class == SelectedClass::VecF64x4 {
                    self.emit_vex_rrr(1, 1, l, 0, 0x51, vd, 0, vs, wop, sn);
                } else {
                    self.emit_vex_rrr(1, 3, 0, 0, 0x51, vd, vs, vs, wop, sn);
                }
            }
            _ => {}
        }
    }

    pub(super) fn emit_f64_hreduce_sum(
        &mut self,
        dst: PhysReg,
        src: PhysReg,
        tmp: PhysReg,
        tmp2: PhysReg,
        sn: Option<NodeId>,
    ) {
        let (vs, vt, vt2) = (
            map_vec(src, self.max_vecs),
            map_vec(tmp, self.max_vecs),
            map_vec(tmp2, self.max_vecs),
        );
        let shuf = |d, s| MachineOp::SimdShuffle {
            dst: d,
            lhs: s,
            rhs: s,
            lanes: 4,
        };
        let add_w = |l, r| MachineOp::Alu {
            kind: AluKind::FAdd,
            dst: tmp,
            lhs: l,
            rhs: MachineOperand::Reg(r),
            width_bits: 64,
        };
        self.emit_vex_rri(3, 1, 1, 0, 0x19, vs, 0, vt, 1, shuf(tmp, src), sn);
        self.emit_vex_rrr(1, 1, 0, 0, 0x58, vt, vs, vt, add_w(src, tmp), sn);
        self.emit_vex_rrr(1, 1, 0, 0, 0x15, vt2, vt, vt, shuf(tmp2, tmp), sn);
        self.emit_vex_rrr(1, 3, 0, 0, 0x58, vt, vt, vt2, add_w(tmp, tmp2), sn);
        let mov_w = MachineOp::Mov {
            dst,
            src: MachineOperand::Reg(tmp),
        };
        if dst.class == RegClass::Gpr {
            let gd = map_gpr(dst);
            self.emit_vex_rrr(1, 1, 0, 1, 0x7E, vt, 0, gd, mov_w, sn);
        } else {
            let vd = map_vec(dst, self.max_vecs);
            if vd != vt {
                self.emit_vex_rrr(1, 0, 0, 0, 0x10, vd, 0, vt, mov_w, sn);
            }
        }
    }

    pub(super) fn emit_scalar_fp_cmp(
        &mut self,
        elem_ty: ElemTy,
        kind: CmpKind,
        dst: PhysReg,
        lhs: PhysReg,
        rhs: MachineOperand,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) {
        let is_f64 = elem_ty == ElemTy::F64;
        let (d, vl, sc) = (map_gpr(dst), map_vec(lhs, self.max_vecs), self.max_vecs - 1);
        let vr = match rhs {
            MachineOperand::Reg(r) => map_vec(r, self.max_vecs),
            MachineOperand::Imm(0) => {
                self.v66(0, 0xEF, sc, sc, sc, &wop, sn);
                sc
            }
            MachineOperand::Imm(c) => {
                self.emit_mov_imm64(R11, c, wop.clone(), sn);
                self.emit_vex_rrr(1, 1, 0, u8::from(is_f64), 0x6E, sc, 0, R11, wop.clone(), sn);
                sc
            }
            _ => sc,
        };
        let (va, vb) = match kind {
            CmpKind::Lt | CmpKind::Le | CmpKind::Ult | CmpKind::Ule => (vr, vl),
            _ => (vl, vr),
        };
        self.emit_vex_rrr(1, u8::from(is_f64), 0, 0, 0x2E, va, 0, vb, wop.clone(), sn);
        let setcc_movzx = |s: &mut Self, cc: u8, reg: u8| {
            if reg >= 4 {
                s.raw(
                    &[rex_byte(false, 0, 0, reg), 0x0F, cc, modrm(3, 0, reg)],
                    &wop,
                    sn,
                );
            } else {
                s.raw(&[0x0F, cc, modrm(3, 0, reg)], &wop, sn);
            }
            s.op_rr2(true, 0x0F, 0xB6, reg, reg, &wop, sn);
        };
        match kind {
            CmpKind::Lt | CmpKind::Gt | CmpKind::Ult | CmpKind::Ugt => setcc_movzx(self, 0x97, d),
            CmpKind::Le | CmpKind::Ge | CmpKind::Ule | CmpKind::Uge => setcc_movzx(self, 0x93, d),
            CmpKind::Eq => {
                setcc_movzx(self, 0x94, d);
                setcc_movzx(self, 0x9B, R11);
                self.op_rr(true, 0x21, R11, d, &wop, sn);
            }
            CmpKind::Ne => {
                setcc_movzx(self, 0x95, d);
                setcc_movzx(self, 0x9A, R11);
                self.op_rr(true, 0x09, R11, d, &wop, sn);
            }
        }
    }

    pub(super) fn emit_fp_cast(
        &mut self,
        dst: PhysReg,
        src: PhysReg,
        from: ElemTy,
        to: ElemTy,
        signed: bool,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) -> Result<(), DangerSignal> {
        if src.class == RegClass::Vec && dst.class == RegClass::Gpr {
            let w = u8::from(matches!(to, ElemTy::I64 | ElemTy::U64));
            self.emit_vex_rrr(
                1,
                1,
                0,
                w,
                0x7E,
                map_vec(src, self.max_vecs),
                0,
                map_gpr(dst),
                wop,
                sn,
            );
            return Ok(());
        }
        if dst.class == RegClass::Vec && src.class == RegClass::Gpr {
            let vd = map_vec(dst, self.max_vecs);
            let gs = map_gpr(src);
            if from == ElemTy::U32 && to == ElemTy::F32 && !signed {
                self.emit_vex_rrr(1, 1, 0, 0, 0x6E, vd, 0, gs, wop, sn);
                return Ok(());
            }
            if from == ElemTy::U64 && to == ElemTy::F64 && !signed {
                self.emit_vex_rrr(1, 1, 0, 1, 0x6E, vd, 0, gs, wop, sn);
                return Ok(());
            }
            let pp = if to == ElemTy::F64 {
                3
            } else if to == ElemTy::F32 {
                2
            } else {
                return Err(mal_bin(format!("unsupported Vec Cast {from:?}->{to:?}")));
            };
            match (from, signed) {
                (ElemTy::I32, true) => self.emit_vex_rrr(1, pp, 0, 0, 0x2A, vd, vd, gs, wop, sn),
                (ElemTy::I64, true) => self.emit_vex_rrr(1, pp, 0, 1, 0x2A, vd, vd, gs, wop, sn),
                (ElemTy::U8, _) => {
                    self.op_rr2(false, 0x0F, 0xB6, R11, gs, &wop, sn);
                    self.emit_vex_rrr(1, pp, 0, 1, 0x2A, vd, vd, R11, wop, sn);
                }
                (ElemTy::U16, _) => {
                    self.op_rr2(false, 0x0F, 0xB7, R11, gs, &wop, sn);
                    self.emit_vex_rrr(1, pp, 0, 1, 0x2A, vd, vd, R11, wop, sn);
                }
                (ElemTy::U32, _) => {
                    self.op_rr(false, 0x89, gs, R11, &wop, sn);
                    self.emit_vex_rrr(1, pp, 0, 1, 0x2A, vd, vd, R11, wop, sn);
                }
                (ElemTy::I64 | ElemTy::U64, false) => {
                    // Exact IEEE-754 unsigned u64 -> f32/f64 using only R11 scratch:
                    // if gs >= 0 (MSB == 0): vcvtsi2ss/sd vd, vd, gs
                    // else: r11 = (gs >> 1) | (gs & 1); vcvtsi2ss/sd vd, vd, r11; vaddss/sd vd, vd, vd
                    self.op_rr(true, 0x85, gs, gs, &wop, sn);
                    let jns_pos = self.code.len();
                    self.raw(&[0x79, 0x00], &wop, sn);
                    self.emit_mov_rr(R11, gs, wop.clone(), sn);
                    self.raw(&[0x49, 0xD1, 0xEB], &wop, sn); // shr r11, 1 (CF = bit 0)
                    self.raw(&[0x73, 0x04], &wop, sn); // jnc +4
                    self.raw(&[0x49, 0x83, 0xCB, 0x01], &wop, sn); // or r11, 1
                    self.emit_vex_rrr(1, pp, 0, 1, 0x2A, vd, vd, R11, wop.clone(), sn);
                    let fadd_wop = MachineOp::Alu {
                        kind: AluKind::FAdd,
                        dst,
                        lhs: dst,
                        rhs: MachineOperand::Reg(dst),
                        width_bits: if to == ElemTy::F64 { 64 } else { 32 },
                    };
                    self.emit_vex_rrr(1, pp, 0, 0, 0x58, vd, vd, vd, fadd_wop, sn);
                    let jmp_pos = self.code.len();
                    self.raw(&[0xEB, 0x00], &wop, sn);
                    let pos_lbl = self.code.len();
                    self.code[jns_pos + 1] = (pos_lbl - (jns_pos + 2)) as u8;
                    self.emit_vex_rrr(1, pp, 0, 1, 0x2A, vd, vd, gs, wop, sn);
                    let end_lbl = self.code.len();
                    self.code[jmp_pos + 1] = (end_lbl - (jmp_pos + 2)) as u8;
                }
                (ElemTy::I8, true) => {
                    self.op_rr2(true, 0x0F, 0xBE, R11, gs, &wop, sn);
                    self.emit_vex_rrr(1, pp, 0, 0, 0x2A, vd, vd, R11, wop, sn);
                }
                (ElemTy::I16, true) => {
                    self.op_rr2(true, 0x0F, 0xBF, R11, gs, &wop, sn);
                    self.emit_vex_rrr(1, pp, 0, 0, 0x2A, vd, vd, R11, wop, sn);
                }
                _ => {
                    return Err(mal_bin(format!(
                        "unsupported Gpr->Vec Cast {from:?}->{to:?} signed={signed}"
                    )));
                }
            }
            return Ok(());
        }
        if dst.class == RegClass::Vec && src.class == RegClass::Vec {
            let (vd, vs) = (map_vec(dst, self.max_vecs), map_vec(src, self.max_vecs));
            match (from, to) {
                (ElemTy::F32, ElemTy::F64) => {
                    self.emit_vex_rrr(1, 2, 0, 0, 0x5A, vd, vd, vs, wop, sn);
                }
                (ElemTy::F64, ElemTy::F32) => {
                    self.emit_vex_rrr(1, 3, 0, 0, 0x5A, vd, vd, vs, wop, sn);
                }
                _ if from == to => {
                    if vd != vs {
                        self.emit_vex_rrr(1, 0, 0, 0, 0x10, vd, 0, vs, wop, sn);
                    }
                }
                _ => {
                    return Err(mal_bin(format!(
                        "unsupported Vec->Vec Cast {from:?}->{to:?}"
                    )));
                }
            }
            return Ok(());
        }
        Err(mal_bin(format!(
            "unsupported FP Cast {from:?}->{to:?}"
        )))
    }
}
