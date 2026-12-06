use crate::ir::{AluKind, MachineOperand, PhysReg};

use super::vex::{VexInsn, VexKind, check_vec_reg_op, is_imm_broadcast_helper};

pub(super) fn check_alu_vex(
    kind: AluKind,
    dst: PhysReg,
    lhs: PhysReg,
    rhs: &MachineOperand,
    _width_bits: u8,
    v: VexInsn,
) -> Result<(), String> {
    let vd = check_vec_reg_op(dst, "SIMD Alu dst")?;
    let vl = check_vec_reg_op(lhs, "SIMD Alu lhs")?;
    if v.md != 3 {
        return Err("SIMD Alu VEX/EVEX requires md=3 register encoding".to_owned());
    }
    if matches!(rhs, MachineOperand::Imm(_)) && is_imm_broadcast_helper(v) {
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
    let is_evex_fp =
        |opc: u8| v.kind == VexKind::Evex && v.map == 1 && v.pp == 0 && v.w == 0 && v.opc == opc;
    let is_scalar_f32_vex = |opc: u8| {
        v.kind != VexKind::Evex && v.map == 1 && v.pp == 2 && v.l == 0 && v.w == 0 && v.opc == opc
    };
    let is_vmovd_r11 = v.kind != VexKind::Evex
        && v.map == 1
        && v.pp == 1
        && v.l == 0
        && v.w == 0
        && v.opc == 0x6E
        && v.vvvv == 0
        && v.rm == 11;

    match kind {
        AluKind::Add => {
            let is_vpadd = v.kind != VexKind::Evex
                && v.map == 1
                && v.pp == 1
                && v.w == 0
                && matches!(v.opc, 0xFC | 0xFD | 0xFE | 0xD4);
            if !is_vpadd && !is_evex_fp(0x58) {
                return Err(format!(
                    "Alu::Add disallowed opcode (kind={:?}, map={}, pp={}, l={}, w={}, opc={:#04x})",
                    v.kind, v.map, v.pp, v.l, v.w, v.opc
                ));
            }
            check_bin_regs(v)
        }
        AluKind::FAdd => {
            if !is_scalar_f32_vex(0x58) && !is_evex_fp(0x58) {
                return Err(format!(
                    "Alu::FAdd disallowed opcode (kind={:?}, map={}, pp={}, l={}, w={}, opc={:#04x})",
                    v.kind, v.map, v.pp, v.l, v.w, v.opc
                ));
            }
            check_bin_regs(v)
        }
        AluKind::Sub => {
            if matches!(rhs, MachineOperand::Imm(0))
                && v.kind != VexKind::Evex
                && v.map == 1
                && v.pp == 1
                && v.w == 0
                && v.opc == 0xEF
                && v.reg == v.vvvv
                && v.vvvv == v.rm
            {
                return Ok(());
            }
            let is_vpsub = v.kind != VexKind::Evex
                && v.map == 1
                && v.pp == 1
                && v.w == 0
                && matches!(v.opc, 0xF8..=0xFB);
            if !is_vpsub && !is_evex_fp(0x5C) {
                return Err(format!(
                    "Alu::Sub disallowed opcode (kind={:?}, map={}, pp={}, l={}, w={}, opc={:#04x})",
                    v.kind, v.map, v.pp, v.l, v.w, v.opc
                ));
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
        AluKind::FSub => {
            if !is_scalar_f32_vex(0x5C) && !is_evex_fp(0x5C) {
                return Err(format!(
                    "Alu::FSub disallowed opcode (kind={:?}, map={}, pp={}, l={}, w={}, opc={:#04x})",
                    v.kind, v.map, v.pp, v.l, v.w, v.opc
                ));
            }
            check_bin_regs(v)
        }
        AluKind::Mul => {
            let is_mul_primary = (v.kind != VexKind::Evex
                && ((v.map == 1 && v.pp == 1 && v.w == 0 && matches!(v.opc, 0xD5 | 0xF4))
                    || (v.map == 2 && v.pp == 1 && v.w == 0 && v.opc == 0x40)))
                || is_evex_fp(0x59);
            let is_i64_helper = v.kind != VexKind::Evex
                && v.map == 1
                && v.pp == 1
                && v.w == 0
                && (matches!(v.opc, 0xD4 | 0xEB) || (v.opc == 0x73 && matches!(v.reg3, 2 | 6)));
            if !is_mul_primary && !is_i64_helper {
                return Err(format!(
                    "Alu::Mul disallowed opcode (kind={:?}, map={}, pp={}, l={}, w={}, opc={:#04x})",
                    v.kind, v.map, v.pp, v.l, v.w, v.opc
                ));
            }
            if v.opc != 0xF4 && !is_i64_helper {
                check_bin_regs(v)?;
            }
            Ok(())
        }
        AluKind::FMul => {
            if !is_scalar_f32_vex(0x59) && !is_evex_fp(0x59) {
                return Err(format!(
                    "Alu::FMul disallowed opcode (kind={:?}, map={}, pp={}, l={}, w={}, opc={:#04x})",
                    v.kind, v.map, v.pp, v.l, v.w, v.opc
                ));
            }
            check_bin_regs(v)
        }
        AluKind::Div => {
            if is_evex_fp(0x5E) {
                check_bin_regs(v)
            } else {
                Err(format!(
                    "Alu::{kind:?} disallowed opcode (kind={:?}, map={}, pp={}, opc={:#04x})",
                    v.kind, v.map, v.pp, v.opc
                ))
            }
        }
        AluKind::FDiv => {
            if is_scalar_f32_vex(0x5E) || is_evex_fp(0x5E) {
                check_bin_regs(v)
            } else {
                Err(format!(
                    "Alu::{kind:?} disallowed opcode (kind={:?}, map={}, pp={}, l={}, w={}, opc={:#04x})",
                    v.kind, v.map, v.pp, v.l, v.w, v.opc
                ))
            }
        }
        AluKind::And => {
            if v.kind != VexKind::Evex && v.map == 1 && v.pp == 1 && v.w == 0 && v.opc == 0xDB {
                check_bin_regs(v)
            } else {
                Err(format!("Alu::And disallowed opc={:#04x}", v.opc))
            }
        }
        AluKind::Or => {
            if v.kind != VexKind::Evex && v.map == 1 && v.pp == 1 && v.w == 0 && v.opc == 0xEB {
                check_bin_regs(v)
            } else {
                Err(format!("Alu::Or disallowed opc={:#04x}", v.opc))
            }
        }
        AluKind::Xor => {
            let unary_slot = reg_rhs == Some(vl);
            if v.kind != VexKind::Evex && v.map == 1 && v.pp == 1 && v.w == 0 && v.opc == 0xEF {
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
            if *rhs == MachineOperand::Imm(i64::from(0x8000_0000u32)) {
                let is_vxorps = v.kind != VexKind::Evex
                    && v.map == 1
                    && v.pp == 0
                    && v.l == 0
                    && v.w == 0
                    && v.opc == 0x57
                    && v.reg == vd
                    && v.vvvv == vl
                    && v.rm != vd;
                if is_vmovd_r11 || is_vxorps {
                    return Ok(());
                }
            }
            if unary_slot {
                let is_unary_helper = (v.kind != VexKind::Evex
                    && v.map == 1
                    && v.pp == 1
                    && v.w == 0
                    && ((v.opc == 0x76 && v.reg == v.vvvv && v.vvvv == v.rm)
                        || matches!(v.opc, 0xF8..=0xFB | 0x70)
                        || (v.opc == 0x72 && v.reg3 == 4)))
                    || (v.kind != VexKind::Evex
                        && v.map == 2
                        && v.pp == 1
                        && v.w == 0
                        && matches!(v.opc, 0x1C..=0x1E)
                        && v.reg == vd
                        && v.vvvv == 0
                        && v.rm == vl)
                    || (is_evex_fp(0x51) && v.reg == vd && v.vvvv == 0 && v.rm == vl);
                if is_unary_helper {
                    return Ok(());
                }
            }
            Err(format!(
                "Alu::Xor disallowed opcode (map={}, pp={}, l={}, opc={:#04x})",
                v.map, v.pp, v.l, v.opc
            ))
        }
        AluKind::Shl => {
            if v.kind != VexKind::Evex
                && v.map == 1
                && v.pp == 1
                && v.w == 0
                && matches!(v.opc, 0x71..=0x73)
                && v.reg3 == 6
                && v.vvvv == vd
                && v.rm == vl
            {
                Ok(())
            } else {
                Err(format!(
                    "Alu::Shl disallowed (opc={:#04x}, /{}, vvvv={}, rm={})",
                    v.opc, v.reg3, v.vvvv, v.rm
                ))
            }
        }
        AluKind::Shr => {
            let direct = v.kind != VexKind::Evex
                && v.map == 1
                && v.pp == 1
                && v.w == 0
                && matches!(v.opc, 0x71 | 0x72)
                && v.reg3 == 4
                && v.vvvv == vd
                && v.rm == vl;
            let i64_emul = v.kind != VexKind::Evex
                && v.map == 1
                && v.pp == 1
                && v.w == 0
                && (matches!(v.opc, 0x70 | 0xEB)
                    || (v.opc == 0x72 && v.reg3 == 4)
                    || (v.opc == 0x73 && matches!(v.reg3, 2 | 6)));
            if direct || i64_emul {
                Ok(())
            } else {
                Err(format!(
                    "Alu::Shr disallowed (opc={:#04x}, /{})",
                    v.opc, v.reg3
                ))
            }
        }
        AluKind::Ushr => {
            if v.kind != VexKind::Evex
                && v.map == 1
                && v.pp == 1
                && v.w == 0
                && matches!(v.opc, 0x71..=0x73)
                && v.reg3 == 2
                && v.vvvv == vd
                && v.rm == vl
            {
                Ok(())
            } else {
                Err(format!(
                    "Alu::Ushr disallowed (opc={:#04x}, /{}, vvvv={}, rm={})",
                    v.opc, v.reg3, v.vvvv, v.rm
                ))
            }
        }
        AluKind::Abs => {
            let direct = v.kind != VexKind::Evex
                && v.map == 2
                && v.pp == 1
                && v.w == 0
                && matches!(v.opc, 0x1C..=0x1E)
                && v.reg == vd
                && v.vvvv == 0
                && v.rm == vl;
            let i64_emul = v.kind != VexKind::Evex
                && v.map == 1
                && v.pp == 1
                && v.w == 0
                && (matches!(v.opc, 0x70 | 0xEF | 0xFB) || (v.opc == 0x72 && v.reg3 == 4));
            let is_vandps = v.kind != VexKind::Evex
                && v.map == 1
                && v.pp == 0
                && v.l == 0
                && v.w == 0
                && v.opc == 0x54
                && v.reg == vd
                && v.vvvv == vl
                && v.rm != vd;
            if direct || i64_emul || is_vmovd_r11 || is_vandps {
                Ok(())
            } else {
                Err(format!(
                    "Alu::Abs disallowed (map={}, pp={}, l={}, w={}, opc={:#04x})",
                    v.map, v.pp, v.l, v.w, v.opc
                ))
            }
        }
        AluKind::Min => {
            if is_scalar_f32_vex(0x5D) || is_evex_fp(0x5D) {
                return check_bin_regs(v);
            }
            let ok = v.kind != VexKind::Evex
                && ((v.map == 1 && v.pp == 1 && v.w == 0 && matches!(v.opc, 0xDA | 0xEA))
                    || (v.map == 2 && v.pp == 1 && v.w == 0 && matches!(v.opc, 0x37 | 0x39))
                    || (v.map == 3 && v.pp == 1 && v.w == 0 && v.opc == 0x4C));
            if ok {
                Ok(())
            } else {
                Err(format!(
                    "Alu::Min disallowed (map={}, pp={}, l={}, w={}, opc={:#04x})",
                    v.map, v.pp, v.l, v.w, v.opc
                ))
            }
        }
        AluKind::Max => {
            if is_scalar_f32_vex(0x5F) || is_evex_fp(0x5F) {
                return check_bin_regs(v);
            }
            let ok = v.kind != VexKind::Evex
                && ((v.map == 1 && v.pp == 1 && v.w == 0 && matches!(v.opc, 0xDE | 0xEE))
                    || (v.map == 2 && v.pp == 1 && v.w == 0 && matches!(v.opc, 0x37 | 0x3D))
                    || (v.map == 3 && v.pp == 1 && v.w == 0 && v.opc == 0x4C));
            if ok {
                Ok(())
            } else {
                Err(format!(
                    "Alu::Max disallowed (map={}, pp={}, l={}, w={}, opc={:#04x})",
                    v.map, v.pp, v.l, v.w, v.opc
                ))
            }
        }
        AluKind::Rem => Err("VEX/EVEX disallowed on Alu::Rem".to_owned()),
    }
}
