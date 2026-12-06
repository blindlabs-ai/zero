use crate::ir::{AluKind, ElemTy, MachineOp, MachineOperand, RegClass};

use super::vex::{VexInsn, VexKind, check_vec_reg_op, decode_vex_evex, is_scalar_f32_fma_insn};

pub(super) fn check_vex_group(op: &MachineOp, group: &[&[u8]]) -> Result<(), String> {
    let mut decoded = Vec::with_capacity(group.len());
    for &s in group {
        if matches!(s.first(), Some(0xC5 | 0xC4 | 0x62)) {
            decoded.push(decode_vex_evex(s)?);
        }
    }
    if decoded.is_empty() {
        return Ok(());
    }
    match op {
        MachineOp::SimdFma {
            dst,
            elem_ty,
            lanes,
            ..
        } => {
            let vd = check_vec_reg_op(*dst, "SimdFma dst")?;
            let is_scalar_f32 = *elem_ty == ElemTy::F32 && *lanes == 1;
            if is_scalar_f32 {
                if decoded
                    .iter()
                    .any(|v| v.kind != VexKind::Evex && v.opc == 0xB8)
                {
                    return Err(
                        "scalar f32 VEX SimdFma forbids packed vfmadd231ps (0xB8)".to_owned()
                    );
                }
                let fma = decoded
                    .iter()
                    .find(|v| {
                        v.reg == vd
                            && (is_scalar_f32_fma_insn(**v)
                                || (v.kind == VexKind::Evex
                                    && v.map == 2
                                    && v.pp == 1
                                    && v.w == 0
                                    && (v.l == 0 || v.l == 2)
                                    && v.opc == 0xB8))
                    })
                    .ok_or_else(|| {
                        "x86_64 scalar f32 SimdFma group missing vfmadd*ss or EVEX vfmadd231ps"
                            .to_owned()
                    })?;
                for v in &decoded {
                    if matches!(v.opc, 0x10 | 0x28) {
                        let valid_l = if v.kind == VexKind::Evex {
                            v.l == 0 || v.l == 2
                        } else {
                            v.l == 0
                        };
                        if !valid_l {
                            return Err("scalar f32 SimdFma mov invalid vector length".to_owned());
                        }
                        if v.reg != vd && v.rm == vd && v.reg != fma.vvvv && v.reg != fma.rm {
                            return Err(
                                "scalar f32 SimdFma scratch mov target unused by fma".to_owned()
                            );
                        }
                    }
                }
            } else {
                let fma = decoded
                    .iter()
                    .find(|v| v.map == 2 && v.pp == 1 && v.w == 0 && v.opc == 0xB8 && v.reg == vd)
                    .ok_or_else(|| {
                        "x86_64 SimdFma group missing vfmadd231ps (map=2, pp=1, W=0, 0xB8)"
                            .to_owned()
                    })?;
                // Scratch-save check: any non-dst vmovups/vmovaps target must match dst or scratch.
                for v in &decoded {
                    if v.opc == 0x10
                        && v.reg != vd
                        && v.rm == vd
                        && v.reg != fma.vvvv
                        && v.reg != fma.rm
                    {
                        return Err(
                            "SimdFma scratch vmovups target unused by vfmadd231ps".to_owned()
                        );
                    }
                }
            }
        }
        MachineOp::Alu {
            kind,
            dst,
            lhs,
            rhs,
            ..
        } if dst.class == RegClass::Vec => {
            let vd = check_vec_reg_op(*dst, "Alu dst")?;
            let is_evex_fp = |v: &VexInsn, opc: u8| {
                v.kind == VexKind::Evex
                    && v.map == 1
                    && v.pp == 0
                    && v.w == 0
                    && v.opc == opc
                    && v.reg == vd
            };
            let is_scalar_f32_vex = |v: &VexInsn, opc: u8| {
                v.kind != VexKind::Evex
                    && v.map == 1
                    && v.pp == 2
                    && v.l == 0
                    && v.w == 0
                    && v.opc == opc
                    && v.reg == vd
            };
            let is_vmovd_setup = |rm: u8| {
                decoded.iter().any(|m| {
                    m.kind != VexKind::Evex
                        && m.map == 1
                        && m.pp == 1
                        && m.l == 0
                        && m.w == 0
                        && m.opc == 0x6E
                        && m.reg == rm
                        && m.vvvv == 0
                        && m.rm == 11
                })
            };
            let has_primary = match kind {
                AluKind::Add => decoded.iter().any(|v| {
                    (v.kind != VexKind::Evex
                        && v.map == 1
                        && v.pp == 1
                        && v.w == 0
                        && matches!(v.opc, 0xFC | 0xFD | 0xFE | 0xD4)
                        && v.reg == vd)
                        || is_evex_fp(v, 0x58)
                }),
                AluKind::FAdd => decoded
                    .iter()
                    .any(|v| is_scalar_f32_vex(v, 0x58) || is_evex_fp(v, 0x58)),
                AluKind::Sub => decoded.iter().any(|v| {
                    (v.kind != VexKind::Evex
                        && v.map == 1
                        && v.pp == 1
                        && v.w == 0
                        && matches!(v.opc, 0xF8..=0xFB)
                        && v.reg == vd)
                        || is_evex_fp(v, 0x5C)
                }),
                AluKind::FSub => decoded
                    .iter()
                    .any(|v| is_scalar_f32_vex(v, 0x5C) || is_evex_fp(v, 0x5C)),
                AluKind::Mul => decoded.iter().any(|v| {
                    (v.kind != VexKind::Evex
                        && ((v.map == 1 && v.pp == 1 && v.w == 0 && matches!(v.opc, 0xD5 | 0xF4))
                            || (v.map == 2 && v.pp == 1 && v.w == 0 && v.opc == 0x40))
                        && v.reg == vd)
                        || is_evex_fp(v, 0x59)
                }),
                AluKind::FMul => decoded
                    .iter()
                    .any(|v| is_scalar_f32_vex(v, 0x59) || is_evex_fp(v, 0x59)),
                AluKind::Div => decoded.iter().any(|v| is_evex_fp(v, 0x5E)),
                AluKind::FDiv => decoded
                    .iter()
                    .any(|v| is_scalar_f32_vex(v, 0x5E) || is_evex_fp(v, 0x5E)),
                AluKind::And => decoded.iter().any(|v| {
                    v.kind != VexKind::Evex
                        && v.map == 1
                        && v.pp == 1
                        && v.w == 0
                        && v.opc == 0xDB
                        && v.reg == vd
                }),
                AluKind::Or => decoded.iter().any(|v| {
                    v.kind != VexKind::Evex
                        && v.map == 1
                        && v.pp == 1
                        && v.w == 0
                        && v.opc == 0xEB
                        && v.reg == vd
                }),
                AluKind::Xor => {
                    let unary_slot = *rhs == MachineOperand::Reg(*lhs);
                    let f32_neg = *rhs == MachineOperand::Imm(i64::from(0x8000_0000u32));
                    decoded.iter().any(|v| {
                        (v.kind != VexKind::Evex
                            && v.map == 1
                            && v.pp == 1
                            && v.w == 0
                            && v.opc == 0xEF
                            && v.reg == vd)
                            || (f32_neg
                                && v.kind != VexKind::Evex
                                && v.map == 1
                                && v.pp == 0
                                && v.l == 0
                                && v.w == 0
                                && v.opc == 0x57
                                && v.reg == vd
                                && is_vmovd_setup(v.rm))
                            || (unary_slot
                                && ((v.kind != VexKind::Evex
                                    && v.map == 1
                                    && v.pp == 1
                                    && v.w == 0
                                    && matches!(v.opc, 0xF8..=0xFB)
                                    && v.reg == vd)
                                    || (v.kind != VexKind::Evex
                                        && v.map == 2
                                        && v.pp == 1
                                        && v.w == 0
                                        && matches!(v.opc, 0x1C..=0x1E)
                                        && v.reg == vd)
                                    || is_evex_fp(v, 0x51)))
                    })
                }
                AluKind::Shl => decoded.iter().any(|v| {
                    v.kind != VexKind::Evex
                        && v.map == 1
                        && v.pp == 1
                        && v.w == 0
                        && matches!(v.opc, 0x71..=0x73)
                        && v.reg3 == 6
                }),
                AluKind::Shr => decoded.iter().any(|v| {
                    v.kind != VexKind::Evex
                        && v.map == 1
                        && v.pp == 1
                        && v.w == 0
                        && ((matches!(v.opc, 0x71 | 0x72) && v.reg3 == 4)
                            || (v.opc == 0x73 && v.reg3 == 2))
                }),
                AluKind::Ushr => decoded.iter().any(|v| {
                    v.kind != VexKind::Evex
                        && v.map == 1
                        && v.pp == 1
                        && v.w == 0
                        && matches!(v.opc, 0x71..=0x73)
                        && v.reg3 == 2
                }),
                AluKind::Abs => decoded.iter().any(|v| {
                    v.reg == vd
                        && ((v.kind != VexKind::Evex
                            && v.map == 2
                            && v.pp == 1
                            && v.w == 0
                            && matches!(v.opc, 0x1C..=0x1E))
                            || (v.kind != VexKind::Evex
                                && v.map == 1
                                && v.pp == 1
                                && v.w == 0
                                && v.opc == 0xFB)
                            || (v.kind != VexKind::Evex
                                && v.map == 1
                                && v.pp == 0
                                && v.l == 0
                                && v.w == 0
                                && v.opc == 0x54
                                && is_vmovd_setup(v.rm)))
                }),
                AluKind::Min => decoded.iter().any(|v| {
                    (v.kind != VexKind::Evex
                        && ((v.map == 1 && v.pp == 1 && v.w == 0 && matches!(v.opc, 0xDA | 0xEA))
                            || (v.map == 2 && v.pp == 1 && v.w == 0 && v.opc == 0x39)
                            || (v.map == 3 && v.pp == 1 && v.w == 0 && v.opc == 0x4C))
                        && v.reg == vd)
                        || is_scalar_f32_vex(v, 0x5D)
                        || is_evex_fp(v, 0x5D)
                }),
                AluKind::Max => decoded.iter().any(|v| {
                    (v.kind != VexKind::Evex
                        && ((v.map == 1 && v.pp == 1 && v.w == 0 && matches!(v.opc, 0xDE | 0xEE))
                            || (v.map == 2 && v.pp == 1 && v.w == 0 && v.opc == 0x3D)
                            || (v.map == 3 && v.pp == 1 && v.w == 0 && v.opc == 0x4C))
                        && v.reg == vd)
                        || is_scalar_f32_vex(v, 0x5F)
                        || is_evex_fp(v, 0x5F)
                }),
                AluKind::Rem => false,
            };
            if !has_primary {
                return Err(format!(
                    "x86_64 Alu::{kind:?} group missing primary semantic VEX/EVEX instruction"
                ));
            }
            if *kind == AluKind::Xor
                && *rhs == MachineOperand::Reg(*lhs)
                && decoded.iter().any(|v| v.opc == 0xEF && v.reg == vd)
                && !decoded.iter().any(|v| v.opc == 0xFB)
            {
                let vpx = decoded
                    .iter()
                    .find(|v| v.opc == 0xEF && v.reg == vd)
                    .expect("checked above");
                if vpx.rm != lhs.index {
                    let has_mask = decoded.iter().any(|v| {
                        v.opc == 0x76 && v.reg == vpx.rm && v.vvvv == vpx.rm && v.rm == vpx.rm
                    });
                    if !has_mask {
                        return Err("Alu::Xor BitNot group missing vpcmpeqd mask setup".to_owned());
                    }
                }
            }
        }
        MachineOp::Cmp { dst, lhs, .. }
            if dst.class == RegClass::Gpr && lhs.class == RegClass::Vec =>
        {
            if !decoded.iter().any(|v| {
                v.kind != VexKind::Evex
                    && v.map == 1
                    && v.pp == 0
                    && v.l == 0
                    && v.w == 0
                    && v.md == 3
                    && v.vvvv == 0
                    && matches!(v.opc, 0x2E | 0x2F)
            }) {
                return Err("x86_64 scalar f32 Cmp group missing vucomiss/vcomiss".to_owned());
            }
        }
        MachineOp::Select {
            dst,
            cond,
            t_val,
            f_val,
        } if dst.class == RegClass::Vec => {
            if cond.class == RegClass::Gpr {
                if !decoded.iter().any(|v| {
                    v.kind != VexKind::Evex
                        && v.map == 1
                        && v.pp == 0
                        && v.l == 0
                        && v.w == 0
                        && v.md == 3
                        && matches!(v.opc, 0x10 | 0x28)
                        && v.reg == dst.index
                        && v.vvvv == 0
                        && (v.rm == t_val.index || v.rm == f_val.index)
                }) {
                    return Err("x86_64 scalar f32 Select group missing vmovups/vmovaps".to_owned());
                }
            } else {
                super::vex_mem::check_vex_select_group(
                    *dst, *cond, *t_val, *f_val, &decoded, group,
                )?;
            }
        }
        MachineOp::SimdBroadcast { dst, .. } => {
            let vd = check_vec_reg_op(*dst, "SimdBroadcast dst")?;
            if !decoded.iter().any(|v| {
                v.map == 2 && matches!(v.opc, 0x18 | 0x58 | 0x59 | 0x78 | 0x79) && v.reg == vd
            }) {
                return Err("x86_64 SimdBroadcast group missing broadcast opcode".to_owned());
            }
        }
        MachineOp::SimdBroadcastConst { dst, .. } => {
            let vd = check_vec_reg_op(*dst, "SimdBroadcastConst dst")?;
            if !decoded.iter().any(|v| {
                v.reg == vd && matches!(v.opc, 0xEF | 0x57 | 0x18 | 0x58 | 0x59 | 0x78 | 0x79)
            }) {
                return Err(
                    "x86_64 SimdBroadcastConst group missing broadcast/zero opcode".to_owned(),
                );
            }
        }
        MachineOp::BarrettMulShift { dst, .. } if dst.class == RegClass::Vec => {
            let vd = dst.index;
            if !decoded.iter().any(|v| v.opc == 0xF4 && v.reg == vd) {
                return Err("x86_64 vec BarrettMulShift group missing vpmuludq (0xF4)".to_owned());
            }
        }
        MachineOp::MersenneFold { dst, .. } if dst.class == RegClass::Vec => {
            if !decoded.iter().any(|v| v.opc == 0xD4) || !decoded.iter().any(|v| v.opc == 0xDB) {
                return Err("x86_64 vec MersenneFold group missing vpaddq/vpand".to_owned());
            }
        }
        MachineOp::SimdConstMask { kind, dst, .. } => {
            super::vex_mem::check_vex_const_mask_group(*kind, *dst, &decoded)?;
        }
        _ => {}
    }
    Ok(())
}
