use crate::ir::{AluKind, MachineOperand, PhysReg, RegClass};

use super::vex::{
    VexInsn, VexKind, check_vec_reg_op, is_evex_fp, is_imm_broadcast_helper, is_packed_f32x8_vex,
    is_packed_f64x4_vex, is_scalar_f32_vex, is_scalar_f64_vex, is_vmovd_r11, is_vmovq_r11,
};

fn vex_int(v: VexInsn, map: u8) -> bool {
    v.kind != VexKind::Evex && v.map == map && v.pp == 1 && v.w == 0
}

fn is_mul_primary(v: VexInsn) -> bool {
    (vex_int(v, 1) && matches!(v.opc, 0xD5 | 0xF4 | 0xF5)) || (vex_int(v, 2) && v.opc == 0x40)
}

fn fp_opc(kind: AluKind) -> Option<u8> {
    match kind {
        AluKind::Add | AluKind::FAdd => Some(0x58),
        AluKind::Mul | AluKind::FMul => Some(0x59),
        AluKind::Sub | AluKind::FSub => Some(0x5C),
        AluKind::Min => Some(0x5D),
        AluKind::Div | AluKind::FDiv => Some(0x5E),
        AluKind::Max => Some(0x5F),
        _ => None,
    }
}

fn err_vex_alu(kind: AluKind, v: VexInsn) -> String {
    format!(
        "Alu::{kind:?} disallowed (kind={:?}, map={}, pp={}, l={}, w={}, opc={:#04x}, /{}, vvvv={}, rm={})",
        v.kind, v.map, v.pp, v.l, v.w, v.opc, v.reg3, v.vvvv, v.rm
    )
}

fn is_fp_alu_match(kind: AluKind, v: VexInsn) -> bool {
    let Some(opc) = fp_opc(kind) else {
        return false;
    };
    let allow_scalar = matches!(
        kind,
        AluKind::FAdd | AluKind::FSub | AluKind::FMul | AluKind::FDiv | AluKind::Min | AluKind::Max
    );
    is_evex_fp(v, opc)
        || is_packed_f32x8_vex(v, opc)
        || is_packed_f64x4_vex(v, opc)
        || (allow_scalar && (is_scalar_f32_vex(v, opc) || is_scalar_f64_vex(v, opc)))
}

fn is_fp_bitop(v: VexInsn, opc: u8) -> bool {
    v.kind != VexKind::Evex
        && v.map == 1
        && matches!(v.pp, 0 | 1)
        && matches!(v.l, 0 | 1)
        && v.w == 0
        && v.opc == opc
}

fn is_unary_xor_helper(v: VexInsn, vd: Option<u8>, vl: Option<u8>) -> bool {
    let reg_ok = vd.is_none_or(|d| v.reg == d);
    let op_ok = vl.is_none_or(|l| v.vvvv == 0 && v.rm == l);
    (vex_int(v, 1)
        && ((v.opc == 0x76 && (vd.is_some() || v.reg == v.vvvv && v.vvvv == v.rm))
            || (matches!(v.opc, 0xF8..=0xFB) && reg_ok)
            || (vd.is_none() && (v.opc == 0x70 || (v.opc == 0x72 && v.reg3 == 4)))))
        || (vex_int(v, 2) && matches!(v.opc, 0x1C..=0x1E) && reg_ok && op_ok)
        || ((is_evex_fp(v, 0x51) || is_packed_f32x8_vex(v, 0x51) || is_packed_f64x4_vex(v, 0x51))
            && reg_ok
            && op_ok)
        || ((is_scalar_f32_vex(v, 0x51) || is_scalar_f64_vex(v, 0x51))
            && reg_ok
            && vl.is_none_or(|l| v.vvvv == l && v.rm == l))
}

pub(super) fn matches_alu_group_primary(
    kind: AluKind,
    v: VexInsn,
    vd: u8,
    lhs: PhysReg,
    rhs: &MachineOperand,
    decoded: &[VexInsn],
) -> bool {
    let has_imm_setup = |rm: u8| {
        decoded.iter().any(|m| {
            m.reg == rm
                && (is_vmovd_r11(*m)
                    || is_vmovq_r11(*m)
                    || (vex_int(*m, 2) && matches!(m.opc, 0x18 | 0x19 | 0x58) && m.vvvv == 0)
                    || (m.kind != VexKind::Evex
                        && m.map == 1
                        && m.pp == 1
                        && m.opc == 0x6E
                        && m.vvvv == 0))
        })
    };
    if is_fp_alu_match(kind, v) && v.reg == vd {
        return true;
    }
    match kind {
        AluKind::Add => vex_int(v, 1) && matches!(v.opc, 0xFC | 0xFD | 0xFE | 0xD4) && v.reg == vd,
        AluKind::Sub => vex_int(v, 1) && matches!(v.opc, 0xF8..=0xFB) && v.reg == vd,
        AluKind::Mul => is_mul_primary(v) && v.reg == vd,
        AluKind::And => vex_int(v, 1) && v.opc == 0xDB && v.reg == vd,
        AluKind::Or => vex_int(v, 1) && v.opc == 0xEB && v.reg == vd,
        AluKind::Xor => {
            let unary_slot = *rhs == MachineOperand::Reg(lhs);
            let fp_neg = *rhs == MachineOperand::Imm(i64::from(0x8000_0000u32))
                || *rhs == MachineOperand::Imm(0x8000_0000_0000_0000u64 as i64);
            (vex_int(v, 1) && v.opc == 0xEF && v.reg == vd)
                || (fp_neg && is_fp_bitop(v, 0x57) && v.reg == vd && has_imm_setup(v.rm))
                || (unary_slot && is_unary_xor_helper(v, Some(vd), None))
        }
        AluKind::Shl => vex_int(v, 1) && matches!(v.opc, 0x71..=0x73) && v.reg3 == 6,
        AluKind::Shr => {
            vex_int(v, 1)
                && ((matches!(v.opc, 0x71 | 0x72) && v.reg3 == 4) || (v.opc == 0x73 && v.reg3 == 2))
        }
        AluKind::Ushr => vex_int(v, 1) && matches!(v.opc, 0x71..=0x73) && v.reg3 == 2,
        AluKind::Abs => {
            v.reg == vd
                && ((vex_int(v, 2) && matches!(v.opc, 0x1C..=0x1E))
                    || (vex_int(v, 1) && v.opc == 0xFB)
                    || (is_fp_bitop(v, 0x54) && has_imm_setup(v.rm)))
        }
        AluKind::Min => {
            v.reg == vd
                && ((vex_int(v, 1) && matches!(v.opc, 0xDA | 0xEA))
                    || (vex_int(v, 2) && v.opc == 0x39)
                    || (vex_int(v, 3) && v.opc == 0x4C))
        }
        AluKind::Max => {
            v.reg == vd
                && ((vex_int(v, 1) && matches!(v.opc, 0xDE | 0xEE))
                    || (vex_int(v, 2) && v.opc == 0x3D)
                    || (vex_int(v, 3) && v.opc == 0x4C))
        }
        AluKind::FAdd | AluKind::FSub | AluKind::FMul | AluKind::FDiv | AluKind::Div => false,
        AluKind::Rem => false,
    }
}

pub(super) fn check_alu_vex(
    kind: AluKind,
    dst: PhysReg,
    lhs: PhysReg,
    rhs: &MachineOperand,
    _width_bits: u8,
    v: VexInsn,
) -> Result<(), String> {
    if kind == AluKind::Rem {
        return Err("VEX/EVEX disallowed on Alu::Rem".to_owned());
    }
    let vd = check_vec_reg_op(dst, "SIMD Alu dst")?;
    let vl = check_vec_reg_op(lhs, "SIMD Alu lhs")?;
    if v.md != 3 {
        return Err("SIMD Alu VEX/EVEX requires md=3 register encoding".to_owned());
    }
    if (matches!(rhs, MachineOperand::Imm(_)) || kind == AluKind::Abs) && is_imm_broadcast_helper(v)
    {
        return Ok(());
    }
    let reg_rhs = match rhs {
        MachineOperand::Reg(r) => Some(check_vec_reg_op(*r, "SIMD Alu rhs")?),
        _ => None,
    };
    let check_bin_regs = |v: VexInsn| -> Result<(), String> {
        if v.reg != vd || v.vvvv != vl {
            return Err(format!(
                "SIMD Alu {kind:?} reg/vvvv ({}, {}) != (dst={vd}, lhs={vl})",
                v.reg, v.vvvv
            ));
        }
        if let Some(vr) = reg_rhs
            && v.rm != vr
        {
            return Err(format!("SIMD Alu {kind:?} rm {} != rhs {vr}", v.rm));
        }
        Ok(())
    };
    if is_fp_alu_match(kind, v) {
        return check_bin_regs(v);
    }

    match kind {
        AluKind::Add => {
            if vex_int(v, 1) && matches!(v.opc, 0xFC | 0xFD | 0xFE | 0xD4) {
                check_bin_regs(v)
            } else {
                Err(err_vex_alu(kind, v))
            }
        }
        AluKind::Sub => {
            if matches!(rhs, MachineOperand::Imm(0))
                && vex_int(v, 1)
                && v.opc == 0xEF
                && v.reg == v.vvvv
                && v.vvvv == v.rm
            {
                return Ok(());
            }
            if !(vex_int(v, 1) && matches!(v.opc, 0xF8..=0xFB)) {
                return Err(err_vex_alu(kind, v));
            }
            if v.reg != vd {
                return Err(format!("Alu::Sub reg {} != dst {vd}", v.reg));
            }
            if matches!(rhs, MachineOperand::Imm(0)) {
                if !((v.vvvv == vl) || (v.rm == vl && v.vvvv != vd)) {
                    return Err(format!(
                        "Alu::Sub neg operands (vvvv={}, rm={}) mismatch lhs={vl}",
                        v.vvvv, v.rm
                    ));
                }
                return Ok(());
            }
            check_bin_regs(v)
        }
        AluKind::Mul => {
            let primary = is_mul_primary(v);
            let i64_helper = vex_int(v, 1)
                && (matches!(v.opc, 0xD4 | 0xEB) || (v.opc == 0x73 && matches!(v.reg3, 2 | 6)));
            if !primary && !i64_helper {
                return Err(err_vex_alu(kind, v));
            }
            if v.opc != 0xF4 && !i64_helper {
                check_bin_regs(v)?;
            }
            Ok(())
        }
        AluKind::And if vex_int(v, 1) && v.opc == 0xDB => check_bin_regs(v),
        AluKind::Or if vex_int(v, 1) && v.opc == 0xEB => check_bin_regs(v),
        AluKind::Xor => {
            let unary_slot = reg_rhs == Some(vl);
            if vex_int(v, 1) && v.opc == 0xEF {
                if v.reg != vd || v.vvvv != vl {
                    return Err(format!(
                        "Alu::Xor vpxor reg/vvvv ({}, {}) != (dst={vd}, lhs={vl})",
                        v.reg, v.vvvv
                    ));
                }
                if let Some(vr) = reg_rhs
                    && !unary_slot
                    && v.rm != vr
                {
                    return Err(format!("Alu::Xor vpxor rm {} != rhs {vr}", v.rm));
                }
                return Ok(());
            }
            if *rhs == MachineOperand::Imm(i64::from(0x8000_0000u32))
                && (is_vmovd_r11(v)
                    || (is_fp_bitop(v, 0x57)
                        && v.pp == 0
                        && v.reg == vd
                        && v.vvvv == vl
                        && v.rm != vd))
            {
                return Ok(());
            }
            if *rhs == MachineOperand::Imm(0x8000_0000_0000_0000u64 as i64)
                && (is_vmovq_r11(v)
                    || (is_fp_bitop(v, 0x57)
                        && v.pp == 1
                        && v.reg == vd
                        && v.vvvv == vl
                        && v.rm != vd))
            {
                return Ok(());
            }
            if unary_slot && is_unary_xor_helper(v, Some(vd), Some(vl)) {
                return Ok(());
            }
            Err(err_vex_alu(kind, v))
        }
        AluKind::Shl | AluKind::Ushr => {
            let want_reg3 = if kind == AluKind::Shl { 6 } else { 2 };
            if vex_int(v, 1)
                && matches!(v.opc, 0x71..=0x73)
                && v.reg3 == want_reg3
                && v.vvvv == vd
                && v.rm == vl
            {
                Ok(())
            } else {
                Err(err_vex_alu(kind, v))
            }
        }
        AluKind::Shr => {
            let direct = vex_int(v, 1)
                && matches!(v.opc, 0x71 | 0x72)
                && v.reg3 == 4
                && v.vvvv == vd
                && v.rm == vl;
            let i64_emul = vex_int(v, 1)
                && (matches!(v.opc, 0x70 | 0xEB)
                    || (v.opc == 0x72 && v.reg3 == 4)
                    || (v.opc == 0x73 && matches!(v.reg3, 2 | 6)));
            if direct || i64_emul {
                Ok(())
            } else {
                Err(err_vex_alu(kind, v))
            }
        }
        AluKind::Abs => {
            let direct = vex_int(v, 2)
                && matches!(v.opc, 0x1C..=0x1E)
                && v.reg == vd
                && v.vvvv == 0
                && v.rm == vl;
            let i64_emul = vex_int(v, 1)
                && (matches!(v.opc, 0x70 | 0xEF | 0xFB) || (v.opc == 0x72 && v.reg3 == 4));
            let vandps = is_fp_bitop(v, 0x54) && v.reg == vd && v.vvvv == vl && v.rm != vd;
            if direct || i64_emul || is_vmovd_r11(v) || is_vmovq_r11(v) || vandps {
                Ok(())
            } else {
                Err(err_vex_alu(kind, v))
            }
        }
        AluKind::Min => {
            let ok = (vex_int(v, 1) && matches!(v.opc, 0xDA | 0xEA))
                || (vex_int(v, 2) && matches!(v.opc, 0x37 | 0x39))
                || (vex_int(v, 3) && v.opc == 0x4C);
            if ok {
                Ok(())
            } else {
                Err(err_vex_alu(kind, v))
            }
        }
        AluKind::Max => {
            let ok = (vex_int(v, 1) && matches!(v.opc, 0xDE | 0xEE))
                || (vex_int(v, 2) && matches!(v.opc, 0x37 | 0x3D))
                || (vex_int(v, 3) && v.opc == 0x4C);
            if ok {
                Ok(())
            } else {
                Err(err_vex_alu(kind, v))
            }
        }
        _ => Err(err_vex_alu(kind, v)),
    }
}

pub(super) fn check_simd_shuffle_vex(
    dst: PhysReg,
    lhs: PhysReg,
    rhs: PhysReg,
    v: VexInsn,
    slice: &[u8],
) -> Result<(), String> {
    if v.map == 3 && v.pp == 1 && v.w == 0 && v.opc == 0x0E {
        return super::vex_mem::check_vpblendw_insn(dst, lhs, rhs, v, slice);
    }
    let vd = check_vec_reg_op(dst, "SimdShuffle dst")?;
    let is_vpshufb = v.map == 2
        && v.pp == 1
        && v.w == 0
        && v.opc == 0x00
        && v.reg == vd
        && lhs.class == RegClass::Vec
        && rhs.class == RegClass::Vec
        && v.vvvv == lhs.index
        && v.rm == rhs.index;
    let ok = v.md == 3
        && (is_vpshufb
            || (v.map == 3 && v.pp == 1 && v.w == 1 && v.opc == 0x00 && v.vvvv == 0)
            || (v.map == 1 && v.pp == 1 && v.w == 0 && v.opc == 0x70 && v.vvvv == 0)
            || (v.map == 1 && v.pp == 1 && v.l == 0 && v.w == 0 && v.opc == 0x15 && v.reg == vd)
            || (v.map == 3 && v.pp == 1 && v.l == 1 && v.w == 0 && v.opc == 0x19 && v.vvvv == 0)
            || (v.map == 3 && v.pp == 1 && v.w == 0 && matches!(v.opc, 0x02 | 0x39))
            || (v.map == 3 && v.pp == 1 && v.w == 0 && v.opc == 0x38 && v.reg == vd)
            || (v.map == 1 && v.pp == 1 && v.w == 0 && v.opc == 0x73 && v.reg3 == 3));
    if !ok {
        return Err(format!(
            "disallowed SimdShuffle (map={}, pp={}, w={}, opc={:#04x})",
            v.map, v.pp, v.w, v.opc
        ));
    }
    Ok(())
}

pub(super) fn check_simd_pack_vex(
    dst: PhysReg,
    lhs: PhysReg,
    rhs: PhysReg,
    v: VexInsn,
) -> Result<(), String> {
    let is_monoid_pack = v.md == 3
        && v.map == 1
        && v.pp == 1
        && v.w == 0
        && matches!(v.opc, 0x60 | 0x61 | 0x68 | 0x69 | 0x6C | 0xF6)
        && dst.class == RegClass::Vec
        && lhs.class == RegClass::Vec
        && rhs.class == RegClass::Vec
        && v.reg == dst.index
        && v.vvvv == lhs.index
        && v.rm == rhs.index;
    let ok = is_monoid_pack
        || (v.md == 3
            && ((v.map == 1 && v.pp == 1 && v.w == 0 && matches!(v.opc, 0x63 | 0x67 | 0x70))
                || (v.map == 1 && v.pp == 1 && v.opc == 0x6E && v.vvvv == 0 && v.rm == 11)
                || (v.map == 2 && v.pp == 1 && v.w == 0 && matches!(v.opc, 0x2B | 0x37 | 0x59))
                || (v.map == 2
                    && v.pp == 1
                    && v.w == 0
                    && v.vvvv == 0
                    && matches!(v.opc, 0x33 | 0x35))
                || (v.map == 3 && v.pp == 1 && matches!(v.opc, 0x00 | 0x02 | 0x4C))))
        || (v.md != 3
            && v.vvvv == 0
            && ((v.map == 1 && v.pp == 1 && v.w == 0 && v.opc == 0xD6)
                || (v.map == 1 && v.pp == 2 && v.w == 0 && v.opc == 0x7F)));
    if !ok {
        return Err(format!(
            "disallowed SimdPack (map={}, pp={}, opc={:#04x}, md={})",
            v.map, v.pp, v.opc, v.md
        ));
    }
    Ok(())
}

pub(super) fn check_barrett_mul_shift_vex(dst: PhysReg, v: VexInsn) -> Result<(), String> {
    let _ = check_vec_reg_op(dst, "VEX BarrettMulShift dst")?;
    let ok = is_imm_broadcast_helper(v)
        || (v.md == 3
            && v.map == 1
            && v.pp == 1
            && v.w == 0
            && (v.opc == 0xF4 || (v.opc == 0x73 && v.reg3 == 2)));
    if !ok {
        return Err(format!(
            "disallowed VEX BarrettMulShift (map={}, pp={}, opc={:#04x})",
            v.map, v.pp, v.opc
        ));
    }
    Ok(())
}

pub(super) fn check_mersenne_fold_vex(dst: PhysReg, v: VexInsn) -> Result<(), String> {
    let _ = check_vec_reg_op(dst, "VEX MersenneFold dst")?;
    let ok = is_imm_broadcast_helper(v)
        || (v.md == 3
            && ((v.map == 1
                && v.pp == 1
                && v.w == 0
                && (matches!(v.opc, 0xD4 | 0xDB) || (v.opc == 0x73 && v.reg3 == 2)))
                || (v.map == 2 && v.pp == 1 && v.w == 0 && v.opc == 0x29)));
    if !ok {
        return Err(format!(
            "disallowed VEX MersenneFold (map={}, pp={}, opc={:#04x})",
            v.map, v.pp, v.opc
        ));
    }
    Ok(())
}
