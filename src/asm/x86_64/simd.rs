//! AVX2 and AVX-512 vector ALU, unary, and comparison emitters for `X86Builder`.

use crate::asm::backend_common::mal_bin;
use crate::asm::isle::{LoweredFunction, SelectedClass, UnaryKind};
use crate::ir::{
    AluKind, CmpKind, DangerSignal, ElemTy, MachineOp, MachineOperand, NodeId, PhysReg,
};

use super::encode::{R11, X86Builder, emit_vex_alu_mem_scaled, map_gpr, map_vec, modrm, rex_byte};

/// Enables `VecI64x4` `Add` (`0xD4`) / `Sub` (`0xFB`) VEX memory-operand folding, backed by TCB `vex_mem` `{4, 8}` width-aware checks.
pub const ENABLE_VEC_I64X4_MEM_FOLD: bool = true;

const fn cls_idx(c: SelectedClass) -> usize {
    match c {
        SelectedClass::VecU8x32 => 0,
        SelectedClass::VecI16x16 => 1,
        SelectedClass::VecI32x8 => 2,
        _ => 3,
    }
}

impl X86Builder {
    fn pick_vec_tmp(&self, a: u8, b: u8, c: u8) -> u8 {
        let sc = self.max_vecs - 1;
        (0..sc)
            .rev()
            .find(|&r| r != a && r != b && r != c)
            .unwrap_or(sc.saturating_sub(1))
    }

    fn emit_vec_broadcast_imm(
        &mut self,
        class: SelectedClass,
        l: u8,
        dst: u8,
        imm: i64,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) {
        if imm == 0 {
            let eff_l = if matches!(class, SelectedClass::Scalar32 | SelectedClass::Scalar64) {
                0
            } else {
                l
            };
            self.v66(eff_l, 0xEF, dst, dst, dst, &wop, sn);
            return;
        }
        if matches!(class, SelectedClass::Scalar32 | SelectedClass::Scalar64) {
            self.emit_mov_imm64(R11, imm, wop.clone(), sn);
            let w = u8::from(class == SelectedClass::Scalar64);
            self.emit_vex_rrr(1, 1, 0, w, 0x6E, dst, 0, R11, wop, sn);
            return;
        }
        let hwop_opt = match &wop {
            MachineOp::Alu { dst: wd, lhs, .. } | MachineOp::Cmp { dst: wd, lhs, .. } => {
                Some((*wd, *lhs))
            }
            MachineOp::BarrettMulShift { dst: wd, src, .. }
            | MachineOp::MersenneFold { dst: wd, src, .. } => Some((*wd, *src)),
            _ => None,
        }
        .map(|(wd, lhs)| MachineOp::Cmp {
            kind: CmpKind::Eq,
            dst: wd,
            lhs,
            rhs: MachineOperand::Imm(0),
        });
        if let Some(hwop) = hwop_opt {
            if class == SelectedClass::VecU8x32 && (imm as u8) == 0xFF {
                self.v66(l, 0x76, dst, dst, dst, &hwop, sn);
                return;
            }
            let lane_shift = match class {
                SelectedClass::VecI16x16 => Some((16u32, 0xFFFFu64, 0x71u8)),
                SelectedClass::VecI32x8 => Some((32u32, 0xFFFF_FFFFu64, 0x72u8)),
                SelectedClass::VecI64x4 => Some((64u32, u64::MAX, 0x73u8)),
                _ => None,
            };
            if let Some((bits, mask, sh_opc)) = lane_shift {
                let uval = (imm as u64) & mask;
                if uval == 0 {
                    self.v66(l, 0xEF, dst, dst, dst, &wop, sn);
                    return;
                }
                if uval == mask {
                    self.v66(l, 0x76, dst, dst, dst, &hwop, sn);
                    return;
                }
                if (uval & uval.wrapping_add(1)) == 0 {
                    let sh = (bits - uval.trailing_ones()) as u8;
                    self.v66(l, 0x76, dst, dst, dst, &hwop, sn);
                    self.vsh(l, sh_opc, 2, dst, dst, sh, &hwop, sn);
                    return;
                }
                let inv = (!uval) & mask;
                if inv != 0 && (inv & inv.wrapping_add(1)) == 0 {
                    let sh = inv.trailing_ones() as u8;
                    self.v66(l, 0x76, dst, dst, dst, &hwop, sn);
                    self.vsh(l, sh_opc, 6, dst, dst, sh, &hwop, sn);
                    return;
                }
                if uval.is_power_of_two() {
                    let tz = uval.trailing_zeros() as u8;
                    self.v66(l, 0x76, dst, dst, dst, &hwop, sn);
                    self.vsh(l, sh_opc, 2, dst, dst, (bits - 1) as u8, &hwop, sn);
                    self.vsh(l, sh_opc, 6, dst, dst, tz, &hwop, sn);
                    return;
                }
            }
        }
        self.emit_mov_imm64(R11, imm, wop.clone(), sn);
        let w = u8::from(matches!(
            class,
            SelectedClass::VecI64x4 | SelectedClass::VecF64x4
        ));
        self.emit_vex_rrr(1, 1, 0, w, 0x6E, dst, 0, R11, wop.clone(), sn);
        let opc = if class == SelectedClass::VecF32x8 {
            0x18
        } else if class == SelectedClass::VecF64x4 {
            0x19
        } else {
            [0x78, 0x79, 0x58, 0x59][cls_idx(class)]
        };
        if l == 1 || class != SelectedClass::VecF64x4 {
            self.v38(l, opc, dst, 0, dst, &wop, sn);
        }
    }

    fn emit_vec_sign_mask64(
        &mut self,
        l: u8,
        dst: u8,
        src: u8,
        wop: &MachineOp,
        sn: Option<NodeId>,
    ) {
        self.vsh(l, 0x72, 4, dst, src, 31, wop, sn);
        self.vpshufd(l, dst, dst, 0xF5, wop, sn);
    }

    fn emit_vex_alu_mem_op(
        &mut self,
        lf: &LoweredFunction,
        l: u8,
        pp: u8,
        opc: u8,
        vd: u8,
        vl: u8,
        rhs: MachineOperand,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) -> Result<(), DangerSignal> {
        let MachineOperand::Mem {
            buf,
            index,
            disp,
            elem_bytes,
        } = rhs
        else {
            return Err(mal_bin("emit_vex_alu_mem_op requires MachineOperand::Mem"));
        };
        if buf == u8::MAX {
            return Err(mal_bin(
                "fused VEX Mem ALU forbids sentinel scratch buf u8::MAX",
            ));
        }
        let br = self.buf_hw_reg(lf, buf)?;
        let sc = match elem_bytes {
            1 => 0,
            2 => 1,
            4 => 2,
            8 => 3,
            _ => {
                return Err(mal_bin(format!(
                    "invalid Mem elem_bytes={elem_bytes} in VEX ALU"
                )));
            }
        };
        if l == 1 {
            self.used_ymm = true;
        }
        let ix = index.map(|ir| (map_gpr(ir), sc));
        if pp == 1 {
            let mut bytes = Vec::with_capacity(10);
            emit_vex_alu_mem_scaled(&mut bytes, opc, vd, vl, br, ix, disp, l != 0);
            self.emit_raw_insn(&bytes, wop, sn);
        } else if br < 8 && ix.is_none_or(|(i, _)| i < 8) {
            let b1 = ((!(vd >> 3) & 1) << 7) | ((!vl & 0x0F) << 3) | ((l & 1) << 2) | (pp & 3);
            let insn = Self::encode_mem(&[0xC5, b1], &[opc], vd, br, ix, disp, false);
            self.emit_raw_insn(&insn, wop, sn);
        } else {
            self.emit_vex_mem_rri([1, pp, l, 0], opc, vd, vl, (br, ix, disp), None, wop, sn);
        }
        Ok(())
    }

    pub(super) fn emit_vec_alu(
        &mut self,
        lf: &LoweredFunction,
        class: SelectedClass,
        l: u8,
        kind: AluKind,
        dst: PhysReg,
        lhs: PhysReg,
        rhs: MachineOperand,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) -> Result<(), DangerSignal> {
        let (vd, vl) = (map_vec(dst, self.max_vecs), map_vec(lhs, self.max_vecs));
        if class == SelectedClass::VecF32x8
            && let MachineOp::SimdBroadcast { src, .. } = &wop
        {
            let vs = map_vec(*src, self.max_vecs);
            self.emit_vex_rrr(2, 1, l, 0, 0x18, vd, 0, vs, wop, sn);
            return Ok(());
        }
        if matches!(rhs, MachineOperand::Mem { .. }) {
            let (pp, opc) = match (kind, class) {
                (AluKind::Or, _) => (1, 0xEB),
                (AluKind::Xor, _) => (1, 0xEF),
                (AluKind::And, _) => (1, 0xDB),
                (AluKind::Add, SelectedClass::VecI32x8) => (1, 0xFE),
                (AluKind::Sub, SelectedClass::VecI32x8) => (1, 0xFA),
                (AluKind::Add, SelectedClass::VecI64x4) if ENABLE_VEC_I64X4_MEM_FOLD => (1, 0xD4),
                (AluKind::Sub, SelectedClass::VecI64x4) if ENABLE_VEC_I64X4_MEM_FOLD => (1, 0xFB),
                (AluKind::FSub, SelectedClass::VecF32x8) if l == 1 => (0, 0x5C),
                (AluKind::FSub, SelectedClass::VecF64x4) if l == 1 => (1, 0x5C),
                _ => {
                    return Err(mal_bin(format!(
                        "unsupported fused VEX Mem ALU ({kind:?}, {class:?})"
                    )));
                }
            };
            return self.emit_vex_alu_mem_op(lf, l, pp, opc, vd, vl, rhs, wop, sn);
        }
        if matches!(kind, AluKind::Shl | AluKind::Shr | AluKind::Ushr)
            && let MachineOperand::Imm(sh) = rhs
        {
            let sh8 = (sh as u8) & 63;
            if class == SelectedClass::VecI64x4 && kind == AluKind::Shr {
                if sh8 == 0 {
                    if vd != vl {
                        self.v66(l, 0xEB, vd, vl, vl, &wop, sn);
                    }
                } else {
                    let sc = self.max_vecs - 1;
                    self.emit_vec_sign_mask64(l, sc, vl, &wop, sn);
                    self.vsh(l, 0x73, 6, sc, sc, 64 - sh8, &wop, sn);
                    self.vsh(l, 0x73, 2, vd, vl, sh8, &wop, sn);
                    self.v66(l, 0xEB, vd, vd, sc, &wop, sn);
                }
                return Ok(());
            }
            let (opc, sub) = match (class, kind) {
                (SelectedClass::VecI16x16, k) => (
                    0x71,
                    if k == AluKind::Shl {
                        6
                    } else if k == AluKind::Shr {
                        4
                    } else {
                        2
                    },
                ),
                (SelectedClass::VecI32x8, k) => (
                    0x72,
                    if k == AluKind::Shl {
                        6
                    } else if k == AluKind::Shr {
                        4
                    } else {
                        2
                    },
                ),
                (SelectedClass::VecI64x4, AluKind::Shl) => (0x73, 6),
                (_, AluKind::Ushr) => (0x73, 2),
                _ => (0x72, 4),
            };
            self.vsh(l, opc, sub, vd, vl, sh8, &wop, sn);
            return Ok(());
        }
        if kind == AluKind::And
            && !matches!(
                class,
                SelectedClass::VecF32x8 | SelectedClass::VecF32x16 | SelectedClass::VecF64x4
            )
            && let MachineOperand::Imm(c) = rhs
            && let MachineOp::Alu {
                kind: AluKind::And,
                rhs: MachineOperand::Imm(w_imm),
                width_bits,
                ..
            } = &wop
            && *w_imm == c
        {
            let lane_mask = if class == SelectedClass::VecI64x4 {
                u64::MAX
            } else {
                (1u64 << class.lane_bits()) - 1
            };
            let uval = (c as u64) & lane_mask;
            if uval != 0 && uval != lane_mask {
                let total_bytes = if l == 0 { 16 } else { 32 };
                let elem_bytes: usize = match *width_bits {
                    8 => 1,
                    16 => 2,
                    64 => 8,
                    _ => 4,
                };
                let raw = c.to_le_bytes();
                let mut splat = Vec::with_capacity(total_bytes);
                while splat.len() < total_bytes {
                    splat.extend_from_slice(&raw[..elem_bytes]);
                }
                splat.truncate(total_bytes);
                self.emit_vex_rip_mem([1, 1, l, 0], 0xDB, vd, vl, total_bytes, splat, wop, sn);
                return Ok(());
            }
        }
        let vr = match rhs {
            MachineOperand::Reg(r) => map_vec(r, self.max_vecs),
            MachineOperand::Imm(c) => {
                let sc = self.max_vecs - 1;
                self.emit_vec_broadcast_imm(class, l, sc, c, wop.clone(), sn);
                sc
            }
            _ => return Err(mal_bin("unexpected StackSlot/Mem in register emit_vec_alu")),
        };
        if matches!(class, SelectedClass::VecF32x16) {
            let opc = match kind {
                AluKind::FAdd | AluKind::Add => 0x58,
                AluKind::FSub | AluKind::Sub => 0x5C,
                AluKind::FMul | AluKind::Mul => 0x59,
                AluKind::FDiv | AluKind::Div => 0x5E,
                AluKind::Min => 0x5D,
                AluKind::Max => 0x5F,
                _ => {
                    return Err(mal_bin(format!("unsupported VecF32x16 EVEX ALU {kind:?}")));
                }
            };
            self.emit_evex_rrr(1, 0, 0, opc, vd, vl, vr, wop, sn);
            return Ok(());
        }
        if class == SelectedClass::VecF32x8 {
            let opc = match kind {
                AluKind::FAdd | AluKind::Add => 0x58,
                AluKind::FMul | AluKind::Mul => 0x59,
                AluKind::FSub | AluKind::Sub => 0x5C,
                AluKind::Min => 0x5D,
                AluKind::FDiv | AluKind::Div => 0x5E,
                AluKind::Max => 0x5F,
                _ => {
                    return Err(mal_bin(format!("unsupported VecF32x8 VEX ALU {kind:?}")));
                }
            };
            self.emit_vex_rrr(1, 0, l, 0, opc, vd, vl, vr, wop, sn);
            return Ok(());
        }
        if class == SelectedClass::Scalar32 {
            let opc = match kind {
                AluKind::FAdd | AluKind::Add => 0x58,
                AluKind::FMul | AluKind::Mul => 0x59,
                AluKind::FSub | AluKind::Sub => 0x5C,
                AluKind::Min => 0x5D,
                AluKind::FDiv | AluKind::Div => 0x5E,
                AluKind::Max => 0x5F,
                _ => {
                    return Err(mal_bin(format!("unsupported Scalar32 VEX ALU {kind:?}")));
                }
            };
            self.emit_vex_rrr(1, 2, 0, 0, opc, vd, vl, vr, wop, sn);
            return Ok(());
        }
        if matches!(class, SelectedClass::VecF64x4 | SelectedClass::Scalar64) {
            return self.emit_f64_vec_alu(class, l, kind, vd, vl, vr, wop, sn);
        }
        if matches!(kind, AluKind::Min | AluKind::Max) && class == SelectedClass::VecI64x4 {
            let mask = self.pick_vec_tmp(vd, vl, vr);
            self.v38(l, 0x37, mask, vl, vr, &wop, sn);
            let (t_r, f_r) = if kind == AluKind::Max {
                (vl, vr)
            } else {
                (vr, vl)
            };
            self.vpblendvb(l, vd, f_r, t_r, mask, &wop, sn);
            return Ok(());
        }
        if kind == AluKind::Mul && class == SelectedClass::VecI64x4 {
            if let MachineOperand::Imm(c) = rhs
                && (0..=i64::from(u32::MAX)).contains(&c)
            {
                self.emit_vec_mul_i64_lo32(l, dst, lhs, rhs, false, wop, sn);
                return Ok(());
            }
            let (sc, tmp) = (self.max_vecs - 1, self.pick_vec_tmp(vd, vl, vr));
            let vr_s = if vr == sc {
                self.v66(l, 0xEB, tmp, sc, sc, &wop, sn);
                tmp
            } else {
                vr
            };
            let cross = self.pick_vec_tmp(vd, vl, vr_s);
            self.vsh(l, 0x73, 2, sc, vl, 32, &wop, sn);
            self.v66(l, 0xF4, sc, sc, vr_s, &wop, sn);
            self.vsh(l, 0x73, 2, cross, vr_s, 32, &wop, sn);
            self.v66(l, 0xF4, cross, vl, cross, &wop, sn);
            self.v66(l, 0xD4, sc, sc, cross, &wop, sn);
            self.vsh(l, 0x73, 6, sc, sc, 32, &wop, sn);
            self.v66(l, 0xF4, vd, vl, vr_s, &wop, sn);
            self.v66(l, 0xD4, vd, vd, sc, &wop, sn);
            return Ok(());
        }
        let (map, opc) = match (kind, class) {
            (AluKind::Add, SelectedClass::VecU8x32) => (1, 0xFC),
            (AluKind::Add, SelectedClass::VecI16x16) => (1, 0xFD),
            (AluKind::Add, SelectedClass::VecI32x8) => (1, 0xFE),
            (AluKind::Add, SelectedClass::VecI64x4) => (1, 0xD4),
            (AluKind::Sub, SelectedClass::VecU8x32) => (1, 0xF8),
            (AluKind::Sub, SelectedClass::VecI16x16) => (1, 0xF9),
            (AluKind::Sub, SelectedClass::VecI32x8) => (1, 0xFA),
            (AluKind::Sub, SelectedClass::VecI64x4) => (1, 0xFB),
            (AluKind::Mul, SelectedClass::VecI16x16) => {
                if matches!(wop, MachineOp::Alu { width_bits: 32, .. }) {
                    (1, 0xF5)
                } else {
                    (1, 0xD5)
                }
            }
            (AluKind::Mul, SelectedClass::VecI32x8) => (2, 0x40),
            (
                AluKind::And,
                SelectedClass::VecU8x32
                | SelectedClass::VecI16x16
                | SelectedClass::VecI32x8
                | SelectedClass::VecI64x4,
            ) => (1, 0xDB),
            (
                AluKind::Or,
                SelectedClass::VecU8x32
                | SelectedClass::VecI16x16
                | SelectedClass::VecI32x8
                | SelectedClass::VecI64x4,
            ) => (1, 0xEB),
            (
                AluKind::Xor,
                SelectedClass::VecU8x32
                | SelectedClass::VecI16x16
                | SelectedClass::VecI32x8
                | SelectedClass::VecI64x4,
            ) => (1, 0xEF),
            (AluKind::Min, SelectedClass::VecU8x32) => (1, 0xDA),
            (AluKind::Min, SelectedClass::VecI16x16) => (1, 0xEA),
            (AluKind::Min, SelectedClass::VecI32x8) => (2, 0x39),
            (AluKind::Max, SelectedClass::VecU8x32) => (1, 0xDE),
            (AluKind::Max, SelectedClass::VecI16x16) => (1, 0xEE),
            (AluKind::Max, SelectedClass::VecI32x8) => (2, 0x3D),
            _ => {
                return Err(mal_bin(format!(
                    "unsupported VEX ALU ({kind:?}, {class:?})"
                )));
            }
        };
        self.emit_vex_rrr(map, 1, l, 0, opc, vd, vl, vr, wop, sn);
        Ok(())
    }

    pub(super) fn emit_vec_unary(
        &mut self,
        class: SelectedClass,
        l: u8,
        op: UnaryKind,
        dst: PhysReg,
        src: PhysReg,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) {
        let (vd, vs, sc) = (
            map_vec(dst, self.max_vecs),
            map_vec(src, self.max_vecs),
            self.max_vecs - 1,
        );
        if matches!(class, SelectedClass::VecF64x4 | SelectedClass::Scalar64) {
            self.emit_f64_vec_unary(class, l, op, vd, vs, wop, sn);
            return;
        }
        match op {
            UnaryKind::Abs
                if matches!(class, SelectedClass::Scalar32 | SelectedClass::VecF32x8) =>
            {
                self.emit_mov_imm64(R11, 0x7FFF_FFFF, wop.clone(), sn);
                self.emit_vex_rrr(1, 1, 0, 0, 0x6E, sc, 0, R11, wop.clone(), sn);
                let eff_l = if class == SelectedClass::VecF32x8 {
                    self.v38(l, 0x18, sc, 0, sc, &wop, sn);
                    l
                } else {
                    0
                };
                self.emit_vex_rrr(1, 0, eff_l, 0, 0x54, vd, vs, sc, wop, sn);
            }
            UnaryKind::Abs if class == SelectedClass::VecI64x4 => {
                self.emit_vec_sign_mask64(l, sc, vs, &wop, sn);
                self.v66(l, 0xEF, vd, vs, sc, &wop, sn);
                self.v66(l, 0xFB, vd, vd, sc, &wop, sn);
            }
            UnaryKind::Abs => {
                let opc = [0x1C, 0x1D, 0x1E, 0x1E][cls_idx(class)];
                self.v38(l, opc, vd, 0, vs, &wop, sn);
            }
            UnaryKind::Neg
                if matches!(class, SelectedClass::Scalar32 | SelectedClass::VecF32x8) =>
            {
                self.emit_mov_imm64(R11, i64::from(0x8000_0000u32), wop.clone(), sn);
                self.emit_vex_rrr(1, 1, 0, 0, 0x6E, sc, 0, R11, wop.clone(), sn);
                let eff_l = if class == SelectedClass::VecF32x8 {
                    self.v38(l, 0x18, sc, 0, sc, &wop, sn);
                    l
                } else {
                    0
                };
                self.emit_vex_rrr(1, 0, eff_l, 0, 0x57, vd, vs, sc, wop, sn);
            }
            UnaryKind::Neg => {
                let sub = [0xF8, 0xF9, 0xFA, 0xFB][cls_idx(class)];
                self.v66(l, 0xEF, sc, sc, sc, &wop, sn);
                self.v66(l, sub, vd, sc, vs, &wop, sn);
            }
            UnaryKind::BitNot => {
                self.v66(l, 0x76, sc, sc, sc, &wop, sn);
                self.v66(l, 0xEF, vd, vs, sc, &wop, sn);
            }
            UnaryKind::FSqrt => match class {
                SelectedClass::Scalar32 => self.emit_vex_rrr(1, 2, 0, 0, 0x51, vd, vs, vs, wop, sn),
                SelectedClass::VecF32x8 => self.emit_vex_rrr(1, 0, l, 0, 0x51, vd, 0, vs, wop, sn),
                _ => self.emit_evex_rrr(1, 0, 0, 0x51, vd, 0, vs, wop, sn),
            },
            _ => {}
        }
    }

    pub(super) fn emit_vec_cmp(
        &mut self,
        lf: &LoweredFunction,
        class: SelectedClass,
        l: u8,
        kind: CmpKind,
        dst: PhysReg,
        lhs: PhysReg,
        rhs: MachineOperand,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) -> Result<(), DangerSignal> {
        let (vd, vl, sc) = (
            map_vec(dst, self.max_vecs),
            map_vec(lhs, self.max_vecs),
            self.max_vecs - 1,
        );
        if matches!(rhs, MachineOperand::Mem { .. }) {
            if kind == CmpKind::Eq && class == SelectedClass::VecU8x32 {
                return self.emit_vex_alu_mem_op(lf, l, 1, 0x74, vd, vl, rhs, wop, sn);
            }
            return Err(mal_bin(format!(
                "unsupported fused VEX Mem Cmp ({kind:?}, {class:?})"
            )));
        }
        let vr = match rhs {
            MachineOperand::Reg(r) => map_vec(r, self.max_vecs),
            MachineOperand::Imm(c) => {
                let ir = self.pick_vec_tmp(vd, vl, sc);
                self.emit_vec_broadcast_imm(class, l, ir, c, wop.clone(), sn);
                ir
            }
            _ => return Err(mal_bin("unexpected StackSlot/Mem in register emit_vec_cmp")),
        };
        let (em, eo, gm, go) = [
            (1, 0x74, 1, 0x64),
            (1, 0x75, 1, 0x65),
            (1, 0x76, 1, 0x66),
            (2, 0x29, 2, 0x37),
        ][cls_idx(class)];
        let inv_vd = |b: &mut Self| {
            b.emit_vex_rrr(em, 1, l, 0, eo, sc, sc, sc, wop.clone(), sn);
            b.v66(l, 0xEF, vd, vd, sc, &wop, sn);
        };
        match kind {
            CmpKind::Eq if vl == vr => self.v66(l, 0x76, vd, vd, vd, &wop, sn),
            CmpKind::Eq => self.emit_vex_rrr(em, 1, l, 0, eo, vd, vl, vr, wop, sn),
            CmpKind::Ne => {
                self.emit_vex_rrr(em, 1, l, 0, eo, vd, vl, vr, wop.clone(), sn);
                inv_vd(self);
            }
            CmpKind::Gt => self.emit_vex_rrr(gm, 1, l, 0, go, vd, vl, vr, wop, sn),
            CmpKind::Lt => self.emit_vex_rrr(gm, 1, l, 0, go, vd, vr, vl, wop, sn),
            CmpKind::Le => {
                self.emit_vex_rrr(gm, 1, l, 0, go, vd, vl, vr, wop.clone(), sn);
                inv_vd(self);
            }
            CmpKind::Ge => {
                self.emit_vex_rrr(gm, 1, l, 0, go, vd, vr, vl, wop.clone(), sn);
                inv_vd(self);
            }
            CmpKind::Ugt | CmpKind::Ult | CmpKind::Ule | CmpKind::Uge => {
                let tmp = self.pick_vec_tmp(vd, vl, vr);
                if class == SelectedClass::VecU8x32 {
                    self.emit_mov_imm64(R11, 0x8080_8080_u32 as i64, wop.clone(), sn);
                    self.v66(0, 0x6E, tmp, 0, R11, &wop, sn);
                    self.v38(l, 0x58, tmp, 0, tmp, &wop, sn);
                } else {
                    let (sh_o, sh_b) =
                        [(0x71, 15), (0x71, 15), (0x72, 31), (0x73, 63)][cls_idx(class)];
                    self.emit_vex_rrr(em, 1, l, 0, eo, tmp, tmp, tmp, wop.clone(), sn);
                    self.vsh(l, sh_o, 6, tmp, tmp, sh_b, &wop, sn);
                }
                self.v66(l, 0xEF, sc, vl, tmp, &wop, sn);
                self.v66(l, 0xEF, tmp, vr, tmp, &wop, sn);
                let (a, b_op) = if matches!(kind, CmpKind::Ugt | CmpKind::Ule) {
                    (sc, tmp)
                } else {
                    (tmp, sc)
                };
                self.emit_vex_rrr(gm, 1, l, 0, go, vd, a, b_op, wop.clone(), sn);
                if matches!(kind, CmpKind::Ule | CmpKind::Uge) {
                    inv_vd(self);
                }
            }
        }
        Ok(())
    }

    pub(super) fn emit_vec_hreduce_sum(
        &mut self,
        dst: PhysReg,
        src: PhysReg,
        tmp: PhysReg,
        tmp2: PhysReg,
        elem_ty: ElemTy,
        sn: Option<NodeId>,
    ) {
        if elem_ty == ElemTy::F64 {
            self.emit_f64_hreduce_sum(dst, src, tmp, tmp2, sn);
            return;
        }
        let (vs, vt, vt2, gd) = (
            map_vec(src, self.max_vecs),
            map_vec(tmp, self.max_vecs),
            map_vec(tmp2, self.max_vecs),
            map_gpr(dst),
        );
        let is_64 = matches!(elem_ty, ElemTy::I64 | ElemTy::U64);
        let (lanes, add_opc) = if is_64 { (4, 0xD4) } else { (8, 0xFE) };
        let shuf = |d, s| MachineOp::SimdShuffle {
            dst: d,
            lhs: s,
            rhs: s,
            lanes,
        };
        let add_w = |l, r| MachineOp::Alu {
            kind: AluKind::Add,
            dst: tmp,
            lhs: l,
            rhs: MachineOperand::Reg(r),
            width_bits: 128,
        };
        self.emit_vex_rri(3, 1, 1, 0, 0x39, vs, 0, vt, 1, shuf(tmp, src), sn);
        self.emit_vex_rrr(1, 1, 0, 0, add_opc, vt, vs, vt, add_w(src, tmp), sn);
        self.emit_vex_shift_imm(1, 0, 0x73, 3, vt2, vt, 8, shuf(tmp2, tmp), sn);
        self.emit_vex_rrr(1, 1, 0, 0, add_opc, vt, vt, vt2, add_w(tmp, tmp2), sn);
        if !is_64 {
            self.emit_vex_shift_imm(1, 0, 0x73, 3, vt2, vt, 4, shuf(tmp2, tmp), sn);
            self.emit_vex_rrr(1, 1, 0, 0, 0xFE, vt, vt, vt2, add_w(tmp, tmp2), sn);
        }
        let mov_w = MachineOp::Mov {
            dst,
            src: MachineOperand::Reg(tmp),
        };
        self.emit_vex_rrr(1, 1, 0, u8::from(is_64), 0x7E, vt, 0, gd, mov_w, sn);
        if elem_ty == ElemTy::I32 {
            let sx = [rex_byte(true, gd, 0, gd), 0x63, modrm(3, gd, gd)];
            self.emit_raw_insn(
                &sx,
                MachineOp::Mov {
                    dst,
                    src: MachineOperand::Reg(dst),
                },
                sn,
            );
        }
    }

    pub(super) fn emit_vec_mul_i64_lo32(
        &mut self,
        l: u8,
        dst: PhysReg,
        lhs: PhysReg,
        rhs: MachineOperand,
        both_u32: bool,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) {
        let (vd, vl, sc) = (
            map_vec(dst, self.max_vecs),
            map_vec(lhs, self.max_vecs),
            self.max_vecs - 1,
        );
        let vr = match rhs {
            MachineOperand::Reg(r) => map_vec(r, self.max_vecs),
            MachineOperand::Imm(c) => {
                self.emit_vec_broadcast_imm(SelectedClass::VecI64x4, l, sc, c, wop.clone(), sn);
                sc
            }
            _ => vl,
        };
        if both_u32 {
            self.v66(l, 0xF4, vd, vl, vr, &wop, sn);
            return;
        }
        let vr_s = if vr == sc {
            let tmp = self.pick_vec_tmp(vd, vl, vr);
            self.v66(l, 0xEB, tmp, sc, sc, &wop, sn);
            tmp
        } else {
            vr
        };
        self.vsh(l, 0x73, 2, sc, vl, 32, &wop, sn);
        self.v66(l, 0xF4, sc, sc, vr_s, &wop, sn);
        self.vsh(l, 0x73, 6, sc, sc, 32, &wop, sn);
        self.v66(l, 0xF4, vd, vl, vr_s, &wop, sn);
        self.v66(l, 0xD4, vd, vd, sc, &wop, sn);
    }

    /// Emits RIP-relative `vmovdqu ymm/xmm, [rip+disp32]` (`map=1, pp=2, w=0, opc=0x6F`).
    pub(crate) fn emit_vec_const_load(
        &mut self,
        dst: PhysReg,
        bytes: &[u8],
        wop: MachineOp,
        sn: Option<NodeId>,
    ) -> Result<(), DangerSignal> {
        if !matches!(bytes.len(), 16 | 32) {
            return Err(mal_bin("emit_vec_const_load requires 16 or 32 bytes"));
        }
        let l = u8::from(bytes.len() == 32);
        let vd = map_vec(dst, self.max_vecs);
        self.emit_vex_rip_mem(
            [1, 2, l, 0],
            0x6F,
            vd,
            0,
            bytes.len(),
            bytes.to_vec(),
            wop,
            sn,
        );
        Ok(())
    }

    pub(super) fn emit_vec_const_mask(
        &mut self,
        kind: AluKind,
        dst: PhysReg,
        lhs: PhysReg,
        mask: &[u8; 32],
        lanes: u8,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) -> Result<(), DangerSignal> {
        if !matches!(kind, AluKind::And | AluKind::Or) || !matches!(lanes, 16 | 32) {
            return Err(mal_bin("SimdConstMask requires And/Or and lanes 16|32"));
        }
        let total = usize::from(lanes);
        const POPCNT_LUT: [u8; 16] = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4];
        if kind == AluKind::Or
            && lhs != dst
            && mask[..total].chunks_exact(16).all(|c| c == POPCNT_LUT)
        {
            return self.emit_vec_const_load(dst, &mask[..total], wop, sn);
        }
        let l = if lanes == 16 { 0 } else { 1 };
        let opc = if kind == AluKind::And { 0xDB } else { 0xEB };
        let vd = map_vec(dst, self.max_vecs);
        let vl = map_vec(lhs, self.max_vecs);
        self.emit_vex_rip_mem(
            [1, 1, l, 0],
            opc,
            vd,
            vl,
            total,
            mask[..total].to_vec(),
            wop,
            sn,
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asm::compile_x86_64_object;
    use crate::asm::isle::{LoweredBlock, LoweredFunction, LoweredInstr, LoweredOp};
    use crate::ir::{ArchProfile, BufAccess, BufDecl, ElemTy, Function, Op, RegMap, ValueDomain};

    #[test]
    fn vec_i64x4_mem_fold_emits_exact_0xd4_0xfb_vex_bytes() {
        let mut add_bytes = Vec::new();
        emit_vex_alu_mem_scaled(&mut add_bytes, 0xD4, 2, 1, 7, None, 32, true);
        assert_eq!(add_bytes, vec![0xC5, 0xF5, 0xD4, 0x57, 0x20]);

        let mut sub_bytes = Vec::new();
        emit_vex_alu_mem_scaled(&mut sub_bytes, 0xFB, 3, 2, 6, None, 0, true);
        assert_eq!(sub_bytes, vec![0xC5, 0xED, 0xFB, 0x1E]);
    }

    #[test]
    fn vec_const_load_vmovdqu_emits_l0_and_l1_and_passes_tcb() {
        const LUT: [u8; 16] = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4];
        for lanes in [16u8, 32u8] {
            let mut f = Function::new("popcnt_lut_const_load");
            let r = f.root_region;
            f.add_buf(BufDecl {
                id: 0,
                name: "a".to_owned(),
                access: BufAccess::ReadOnly,
                elem_ty: ElemTy::U8,
                lanes: 0,
                static_len: None,
                domain: ValueDomain::top(),
                pre_init: true,
                alias_group: 0,
            });
            let p_ptr = f.add_param("a", ElemTy::Ptr, ValueDomain::top());
            f.params[p_ptr].buf = Some(0);
            let p_mem = f.add_param("mem", ElemTy::MemToken, ValueDomain::top());
            let idx = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
            let b0 = f.push_node(
                r,
                ElemTy::U8,
                Op::Load {
                    buf: 0,
                    idx,
                    mem: p_mem,
                },
            );
            let _pop = f.push_node(r, ElemTy::U8, Op::Popcnt(b0));
            f.set_results(r, vec![]);
            f.return_tys = Vec::new();

            let mut rm = RegMap {
                profile: ArchProfile::X86_64Avx2,
                ..RegMap::default()
            };
            rm.buf_regs.insert(0, PhysReg::gpr(7));
            let (vz, vlut) = (PhysReg::vec(0), PhysReg::vec(1));
            let mut mask = [0u8; 32];
            mask[..16].copy_from_slice(&LUT);
            if lanes == 32 {
                mask[16..].copy_from_slice(&LUT);
            }
            let low = LoweredFunction {
                name: f.name.clone(),
                profile: ArchProfile::X86_64Avx2,
                primary_class: SelectedClass::VecU8x32,
                reg_map: rm,
                blocks: vec![LoweredBlock {
                    id: 0,
                    region: r,
                    instrs: vec![
                        LoweredInstr::from_op(
                            LoweredOp::Broadcast {
                                dst: vz,
                                src: MachineOperand::Imm(0),
                                elem_ty: ElemTy::U8,
                                lanes,
                            },
                            SelectedClass::VecU8x32,
                            None,
                        ),
                        LoweredInstr::from_op(
                            LoweredOp::SimdConstMask {
                                kind: AluKind::Or,
                                dst: vlut,
                                lhs: vz,
                                mask,
                                lanes,
                            },
                            SelectedClass::VecU8x32,
                            None,
                        ),
                        LoweredInstr::from_op(LoweredOp::VZeroUpper, SelectedClass::VecU8x32, None),
                        LoweredInstr::from_op(
                            LoweredOp::Ret { vals: vec![] },
                            SelectedClass::VecU8x32,
                            None,
                        ),
                    ],
                    align16: false,
                    is_loop_header: false,
                }],
                scalar_param_regs: Vec::new(),
                scalar_param_tys: Vec::new(),
                buf_count: 1,
                buf_elems: vec![ElemTy::U8],
                buf_lanes: vec![0],
                buf_block_bytes: vec![1],
                buf_readonly: vec![true],
                buf_dyn_len: vec![false],
                return_tys: Vec::new(),
                packed_info: None,
                has_theta: false,
            };
            let obj = compile_x86_64_object(&low).expect("compile_x86_64_object");
            let w = &obj.witness;
            crate::tcb::check_lowering(&crate::ir::RvsdgModule::single(f), w)
                .expect("check_lowering must accept vmovdqu [rip+disp32]");
            let mut off = w.blocks[0].byte_offset;
            for ins in &w.blocks[0].instrs {
                if matches!(ins.op, MachineOp::SimdConstMask { .. }) {
                    break;
                }
                off += usize::from(ins.byte_len);
            }
            let insn = &w.bytes[w.layout.code_offset + off..w.layout.code_offset + off + 9];
            assert_eq!(insn[0], 0xC4);
            assert_eq!(insn[2] & 0x7B, 0x7A);
            assert_eq!((insn[2] & 0x04) != 0, lanes == 32);
            assert_eq!(insn[3], 0x6F);
            assert_eq!(insn[4], 0x0D);
        }
    }
}
