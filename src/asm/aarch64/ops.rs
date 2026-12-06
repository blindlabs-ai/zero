//! Instruction lowering dispatch for `AArch64` (`A64` scalar + `NEON`).

use crate::asm::isle::{
    LoweredFunction, LoweredInstr, LoweredOp, SelectedClass, UnaryKind, invert_cmp_kind,
};
use crate::ir::{AluKind, CmpKind, DangerSignal, ElemTy, MachineOp, MachineOperand, RegClass};

use super::{Aarch64Builder, X16, X17, XZR, map_gpr, map_vec, r3};

const AARCH64_COND: [u32; 10] = [0x0, 0x1, 0xB, 0xD, 0xC, 0xA, 0x3, 0x9, 0x8, 0x2];

const fn aarch64_cond(kind: CmpKind) -> u32 {
    AARCH64_COND[kind as usize]
}

const fn neon_size_bits(class: SelectedClass) -> u32 {
    class.lane_bits().trailing_zeros().saturating_sub(3)
}

const fn elem_size_bits(ty: ElemTy) -> u32 {
    match ty.bytes() {
        1 => 0,
        2 => 1,
        4 => 2,
        _ => 3,
    }
}

impl Aarch64Builder {
    fn emit_barrett_core(
        &mut self,
        d: u8,
        s: u8,
        mul_c: i64,
        sh: u8,
        save_x17: bool,
        wop: &MachineOp,
        sn: Option<crate::ir::NodeId>,
    ) {
        if sh >= 64 {
            self.emit_mov_imm64(X16, mul_c, wop, sn);
            self.w(r3(0x9BC0_7C00, d, s, X16), wop, sn);
            if sh > 64 {
                let tmp = if save_x17 { X16 } else { X17 };
                self.emit_mov_imm64(tmp, i64::from(sh - 64), wop, sn);
                self.w(r3(0x9AC0_2400, d, d, tmp), wop, sn);
            }
            return;
        }
        if save_x17 {
            self.w(0xF81F_0FF1, wop, sn);
        }
        self.emit_mov_imm64(X16, mul_c, wop, sn);
        self.w(r3(0x9B00_7C00, X17, s, X16), wop, sn);
        if sh == 0 {
            self.w(r3(0xAA00_03E0, d, 0, X17), wop, sn);
        } else {
            self.w(r3(0x9BC0_7C00, X16, s, X16), wop, sn);
            self.w(
                r3(0x93C0_0000 | (u32::from(sh) << 10), d, X16, X17),
                wop,
                sn,
            );
        }
        if save_x17 {
            self.w(0xF841_07F1, wop, sn);
        }
    }

    fn emit_spill(
        &mut self,
        load: bool,
        reg: u8,
        slot: u16,
        wop: &MachineOp,
        sn: Option<crate::ir::NodeId>,
    ) {
        let base = if load { 0xF940_0000 } else { 0xF900_0000 };
        if slot < 4096 {
            self.w(
                (base | 0x03E0) | (u32::from(slot) << 10) | u32::from(reg & 31),
                wop,
                sn,
            );
        } else {
            self.emit_mov_imm64(X17, i64::from(slot) * 8, wop, sn);
            self.w(
                0x8B20_63E0 | (u32::from(X17) << 16) | u32::from(X17),
                wop,
                sn,
            );
            self.w(r3(base, reg, X17, 0), wop, sn);
        }
    }

    pub(super) fn emit_lowered_op(
        &mut self,
        lf: &LoweredFunction,
        instr: &LoweredInstr,
        cs_pairs: &[(u8, u8)],
    ) -> Result<(), DangerSignal> {
        let (sn, wop) = (instr.source_node, &instr.witness_op);
        match &instr.op {
            LoweredOp::Mov { dst, src } => {
                if dst.class == RegClass::Gpr {
                    let d = map_gpr(*dst);
                    match *src {
                        MachineOperand::Reg(s) => self.emit_mov_rr(d, map_gpr(s), wop, sn),
                        MachineOperand::Imm(c) => self.emit_mov_imm64(d, c, wop, sn),
                        _ => {}
                    }
                } else if let MachineOperand::Reg(s) = *src {
                    let (vd, vs) = (map_vec(*dst), map_vec(s));
                    if vd != vs {
                        self.w(r3(0x4EA0_1C00, vd, vs, vs), wop, sn);
                    }
                }
            }
            LoweredOp::SliceLen { dst, buf } => {
                let d = map_gpr(*dst);
                if let Some(lanes) = crate::asm::backend_common::slice_len_imm(lf, *buf, wop) {
                    let imm_wop = MachineOp::Mov {
                        dst: *dst,
                        src: MachineOperand::Imm(lanes),
                    };
                    self.emit_mov_imm64(d, lanes, &imm_wop, sn);
                } else if let Some(&len_reg) = lf.reg_map.buf_len_regs.get(buf) {
                    let lr = map_gpr(len_reg);
                    if d != lr {
                        let mov_wop = MachineOp::Mov {
                            dst: *dst,
                            src: MachineOperand::Reg(len_reg),
                        };
                        self.emit_mov_rr(d, lr, &mov_wop, sn);
                    }
                } else {
                    return Err(crate::asm::backend_common::mal_bin(format!(
                        "missing RegMap::buf_len_regs entry for dynamic SliceLen buf {buf}"
                    )));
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
                let (br, ix) = (
                    self.buf_hw_reg(lf, *buf)?,
                    idx.map(|r| (map_gpr(r), elem_ty.scale_shift())),
                );
                if dst.class == RegClass::Vec {
                    self.emit_mem(
                        (false, true, 3, false),
                        map_vec(*dst),
                        br,
                        ix,
                        *disp,
                        wop,
                        sn,
                    );
                } else {
                    let fl = (false, false, elem_size_bits(*elem_ty), elem_ty.is_signed());
                    self.emit_mem(fl, map_gpr(*dst), br, ix, *disp, wop, sn);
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
                let (br, ix) = (
                    self.buf_hw_reg(lf, *buf)?,
                    idx.map(|r| (map_gpr(r), src_ty.scale_shift())),
                );
                self.emit_mem(
                    (false, true, 3, false),
                    map_vec(*dst),
                    br,
                    ix,
                    *disp,
                    wop,
                    sn,
                );
            }
            LoweredOp::Store {
                buf,
                idx,
                disp,
                src,
                elem_ty,
                ..
            } => {
                let (br, ix) = (
                    self.buf_hw_reg(lf, *buf)?,
                    idx.map(|r| (map_gpr(r), elem_ty.scale_shift())),
                );
                if src.class == RegClass::Vec {
                    self.emit_mem(
                        (true, true, 3, false),
                        map_vec(*src),
                        br,
                        ix,
                        *disp,
                        wop,
                        sn,
                    );
                } else {
                    self.emit_mem(
                        (true, false, elem_size_bits(*elem_ty), false),
                        map_gpr(*src),
                        br,
                        ix,
                        *disp,
                        wop,
                        sn,
                    );
                }
            }
            LoweredOp::StorePack {
                buf,
                idx,
                disp,
                lhs,
                dst_ty,
                saturating,
                ..
            } => {
                let vl = map_vec(*lhs);
                let opc = match (*saturating, *dst_ty == ElemTy::I8) {
                    (true, true) => 0x0E21_4800,
                    (true, false) => 0x2E21_4800,
                    (false, _) => 0x0E21_2800,
                };
                self.w(r3(opc, vl, vl, 0), wop, sn);
                let (br, ix) = (
                    self.buf_hw_reg(lf, *buf)?,
                    idx.map(|r| (map_gpr(r), dst_ty.scale_shift())),
                );
                self.emit_mem((true, true, 3, false), vl, br, ix, *disp, wop, sn);
            }
            LoweredOp::Alu {
                kind,
                dst,
                lhs,
                rhs,
                elem_ty,
            } => {
                if dst.class == RegClass::Vec {
                    let (vd, vl) = (map_vec(*dst), map_vec(*lhs));
                    let vr = match *rhs {
                        MachineOperand::Reg(r) => map_vec(r),
                        _ => vl,
                    };
                    let sz = neon_size_bits(instr.class) << 22;
                    let base = match kind {
                        AluKind::Sub => 0x6E20_8400 | sz,
                        AluKind::Mul => 0x4E20_9C00 | sz,
                        AluKind::And => 0x4E20_1C00,
                        AluKind::Or => 0x4EA0_1C00,
                        AluKind::Xor => 0x6E20_1C00,
                        _ => 0x4E20_8400 | sz,
                    };
                    self.w(r3(base, vd, vl, vr), wop, sn);
                } else {
                    let (d, l, r) = (map_gpr(*dst), map_gpr(*lhs), self.rhs_gpr(*rhs, wop, sn));
                    match kind {
                        AluKind::Add => self.w(r3(0x8B00_0000, d, l, r), wop, sn),
                        AluKind::Sub => self.w(r3(0xCB00_0000, d, l, r), wop, sn),
                        AluKind::And => self.w(r3(0x8A00_0000, d, l, r), wop, sn),
                        AluKind::Or => self.w(r3(0xAA00_0000, d, l, r), wop, sn),
                        AluKind::Xor => self.w(r3(0xCA00_0000, d, l, r), wop, sn),
                        AluKind::Mul => self.w(r3(0x9B00_7C00, d, l, r), wop, sn),
                        AluKind::Div => self.w(r3(0x9AC0_0C00, d, l, r), wop, sn),
                        AluKind::Rem => {
                            self.w(r3(0x9AC0_0C00, X17, l, r), wop, sn);
                            self.w(r3(0x9B00_8000 | (u32::from(l) << 10), d, X17, r), wop, sn);
                        }
                        AluKind::Shl => self.w(r3(0x9AC0_2000, d, l, r), wop, sn),
                        AluKind::Shr => self.w(r3(0x9AC0_2800, d, l, r), wop, sn),
                        AluKind::Ushr => self.w(r3(0x9AC0_2400, d, l, r), wop, sn),
                        AluKind::Min | AluKind::Max => {
                            self.w(r3(0xEB00_001F, 0, l, r), wop, sn);
                            let cond = match (*kind, elem_ty.is_unsigned()) {
                                (AluKind::Min, false) => 0xB,
                                (AluKind::Min, true) => 0x3,
                                (AluKind::Max, false) => 0xC,
                                _ => 0x8,
                            };
                            self.w(r3(0x9A80_0000 | (cond << 12), d, l, r), wop, sn);
                        }
                        _ => {}
                    }
                }
            }
            LoweredOp::Unary { op, dst, src, .. } => {
                if dst.class == RegClass::Vec {
                    let (vd, vs, sz) = (
                        map_vec(*dst),
                        map_vec(*src),
                        neon_size_bits(instr.class) << 22,
                    );
                    let base = match op {
                        UnaryKind::Abs => 0x4E20_B800 | sz,
                        UnaryKind::Neg => 0x6E20_B800 | sz,
                        _ => 0x6E20_5800,
                    };
                    self.w(r3(base, vd, vs, 0), wop, sn);
                } else {
                    let (d, s) = (map_gpr(*dst), map_gpr(*src));
                    match op {
                        UnaryKind::BitNot => self.w(r3(0xAA20_03E0, d, 0, s), wop, sn),
                        UnaryKind::Neg => self.w(r3(0xCB00_03E0, d, 0, s), wop, sn),
                        UnaryKind::Abs => {
                            self.w(r3(0xEB00_03FF, 0, 0, s), wop, sn);
                            self.w(r3(0xCB00_03E0, X16, 0, s), wop, sn);
                            self.w(r3(0x9A80_A000, d, s, X16), wop, sn);
                        }
                        UnaryKind::Lzcnt => self.w(r3(0xDAC0_1000, d, s, 0), wop, sn),
                        _ => self.emit_mov_rr(d, s, wop, sn),
                    }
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
                    let (vd, vl) = (map_vec(*dst), map_vec(*lhs));
                    let vr = match *rhs {
                        MachineOperand::Reg(r) => map_vec(r),
                        _ => vl,
                    };
                    let sz = neon_size_bits(instr.class) << 22;
                    let (base, n, m) = match kind {
                        CmpKind::Eq => (0x6E20_8C00 | sz, vl, vr),
                        CmpKind::Ugt => (0x6E20_3400 | sz, vl, vr),
                        CmpKind::Ult => (0x6E20_3400 | sz, vr, vl),
                        CmpKind::Lt => (0x4E20_3400 | sz, vr, vl),
                        _ => (0x4E20_3400 | sz, vl, vr),
                    };
                    self.w(r3(base, vd, n, m), wop, sn);
                } else {
                    let (d, l, r) = (map_gpr(*dst), map_gpr(*lhs), self.rhs_gpr(*rhs, wop, sn));
                    self.w(r3(0xEB00_001F, 0, l, r), wop, sn);
                    self.w(
                        0x9A9F_07E0 | ((aarch64_cond(*kind) ^ 1) << 12) | u32::from(d),
                        wop,
                        sn,
                    );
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
                    let (vd, vc, vt, vf) = (
                        map_vec(*dst),
                        map_vec(*cond),
                        map_vec(*t_val),
                        map_vec(*f_val),
                    );
                    if vd != vc {
                        self.w(r3(0x4EA0_1C00, vd, vc, vc), wop, sn);
                    }
                    self.w(r3(0x6E60_1C00, vd, vt, vf), wop, sn);
                } else {
                    let (d, c, t, f) = (
                        map_gpr(*dst),
                        map_gpr(*cond),
                        map_gpr(*t_val),
                        map_gpr(*f_val),
                    );
                    self.w(r3(0xEB00_001F, 0, c, XZR), wop, sn);
                    self.w(r3(0x9A80_1000, d, t, f), wop, sn);
                }
            }
            LoweredOp::Cast { dst, src, .. } => {
                self.emit_mov_rr(map_gpr(*dst), map_gpr(*src), wop, sn)
            }
            LoweredOp::Fma { dst, a, b, c } => {
                let (vd, va, vb, vc) = (map_vec(*dst), map_vec(*a), map_vec(*b), map_vec(*c));
                if vd != vc {
                    self.w(r3(0x4EA0_1C00, vd, vc, vc), wop, sn);
                }
                self.w(r3(0x4E20_CC00, vd, va, vb), wop, sn);
            }
            LoweredOp::BarrettDiv {
                dst,
                src,
                mul_const,
                shift,
                signed,
                ..
            } => {
                let (d, s) = (map_gpr(*dst), map_gpr(*src));
                if *signed {
                    self.w(r3(0x937F_FC00, X17, s, 0), wop, sn);
                    self.w(r3(0xCA00_0000, d, s, X17), wop, sn);
                    self.w(r3(0xCB00_0000, d, d, X17), wop, sn);
                    self.emit_barrett_core(d, d, *mul_const, *shift, true, wop, sn);
                    self.w(r3(0xCA00_0000, d, d, X17), wop, sn);
                    self.w(r3(0xCB00_0000, d, d, X17), wop, sn);
                } else {
                    self.emit_barrett_core(d, s, *mul_const, *shift, false, wop, sn);
                }
            }
            LoweredOp::MersenneRem { dst, src, k } => {
                let (d, s) = (map_gpr(*dst), map_gpr(*src));
                let mask = if *k >= 63 {
                    i64::MAX
                } else {
                    (1i64 << u32::from(*k)) - 1
                };
                self.emit_mov_imm64(X16, i64::from(*k), wop, sn);
                self.w(r3(0x9AC0_2400, X17, s, X16), wop, sn);
                self.emit_mov_imm64(X16, mask, wop, sn);
                self.w(r3(0x8A00_0000, d, s, X16), wop, sn);
                self.w(r3(0x8B00_0000, d, d, X17), wop, sn);
                self.w(r3(0x8A00_0000, d, d, X16), wop, sn);
            }
            LoweredOp::Broadcast { dst, src, .. } => {
                let r = self.rhs_gpr(*src, wop, sn);
                self.w(r3(0x4E04_0C00, map_vec(*dst), r, 0), wop, sn);
            }
            LoweredOp::Shuffle { dst, lhs, .. } => {
                self.w(r3(0x4EA0_0800, map_vec(*dst), map_vec(*lhs), 0), wop, sn);
            }
            LoweredOp::BranchIf {
                cond,
                invert,
                target_block,
            } => {
                let off = self.code.len();
                let base = if *invert { 0xB400_0000 } else { 0xB500_0000 };
                self.w(base | u32::from(map_gpr(*cond)), wop, sn);
                self.branch_patches.push((off, true, *target_block));
            }
            LoweredOp::CmpBranch {
                kind,
                lhs,
                rhs,
                invert,
                target_block,
            } => {
                let eff = if *invert {
                    invert_cmp_kind(*kind)
                } else {
                    *kind
                };
                let cw = MachineOp::CmpBranch {
                    kind: eff,
                    lhs: *lhs,
                    rhs: *rhs,
                    target_block: *target_block,
                };
                let (l, r) = (map_gpr(*lhs), self.rhs_gpr(*rhs, &cw, sn));
                self.w(r3(0xEB00_001F, 0, l, r), &cw, sn);
                let off = self.code.len();
                self.w(0x5400_0000 | aarch64_cond(eff), &cw, sn);
                self.branch_patches.push((off, true, *target_block));
            }
            LoweredOp::Jump { target_block } => {
                let off = self.code.len();
                self.w(0x1400_0000, wop, sn);
                self.branch_patches.push((off, false, *target_block));
            }
            LoweredOp::Ret { vals } => {
                let noop = MachineOp::NopMarker;
                for (i, &v) in vals.iter().take(2).enumerate() {
                    if v.class == RegClass::Gpr {
                        self.emit_mov_rr(i as u8, map_gpr(v), &noop, None);
                    }
                }
                if lf.reg_map.frame_bytes > 0 {
                    self.emit_sp_adj(true, lf.reg_map.frame_bytes);
                }
                for &(r1, r2) in cs_pairs.iter().rev() {
                    self.emit_sp_pair(0xA8C1_0000, r1, r2);
                }
                self.w(0xD65F_03C0, wop, sn);
            }
            LoweredOp::SpillStore { slot, src, .. } => {
                self.emit_spill(false, map_gpr(*src), *slot, wop, sn)
            }
            LoweredOp::SpillLoad { dst, slot, .. } => {
                self.emit_spill(true, map_gpr(*dst), *slot, wop, sn)
            }
            LoweredOp::Prefetch { .. }
            | LoweredOp::TrapIf { .. }
            | LoweredOp::HostBarrier { .. }
            | LoweredOp::SimdHReduceSum { .. }
            | LoweredOp::SimdMulI64Lo32 { .. }
            | LoweredOp::BranchlessLsbXor { .. }
            | LoweredOp::SimdConstMask { .. }
            | LoweredOp::VZeroUpper => self.w(0xD503_201F, wop, sn),
        }
        Ok(())
    }
}
