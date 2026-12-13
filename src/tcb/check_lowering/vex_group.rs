use crate::ir::{AluKind, ElemTy, MachineOp, MachineOperand, RegClass};

use super::vex::{
    VexInsn, VexKind, check_vec_reg_op, decode_vex_evex, is_packed_f32x8_fma_insn,
    is_packed_f64x4_fma_insn, is_scalar_f32_fma_insn, is_scalar_f64_fma_insn,
};
use super::vex_alu::matches_alu_group_primary;

fn check_fma_scratch_movs<'a>(
    decoded: impl IntoIterator<Item = &'a VexInsn>,
    vd: u8,
    fma: &VexInsn,
    scalar: bool,
) -> Result<(), String> {
    for v in decoded {
        if (scalar && matches!(v.opc, 0x10 | 0x28)) || (!scalar && v.opc == 0x10) {
            if scalar {
                let valid_l = if v.kind == VexKind::Evex {
                    v.l == 0 || v.l == 2
                } else {
                    v.l == 0
                };
                if !valid_l {
                    return Err("scalar f32 SimdFma mov invalid vector length".to_owned());
                }
            }
            if v.reg != vd && v.rm == vd && v.reg != fma.vvvv && v.reg != fma.rm {
                return Err("SimdFma scratch mov target unused by fma".to_owned());
            }
        }
    }
    Ok(())
}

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
            if *elem_ty == ElemTy::F64 && *lanes == 1 {
                if decoded
                    .iter()
                    .any(|v| v.kind != VexKind::Evex && v.opc == 0xB8)
                {
                    return Err(
                        "scalar f64 VEX SimdFma forbids packed vfmadd231pd (0xB8)".to_owned()
                    );
                }
                let fma = decoded
                    .iter()
                    .find(|v| v.reg == vd && is_scalar_f64_fma_insn(**v))
                    .ok_or_else(|| {
                        "x86_64 scalar f64 SimdFma group missing vfmadd*sd".to_owned()
                    })?;
                check_fma_scratch_movs(&decoded, vd, fma, true)?;
            } else if *elem_ty == ElemTy::F64 && *lanes == 4 {
                if decoded.iter().any(|v| is_scalar_f64_fma_insn(*v)) {
                    return Err("packed f64x4 SimdFma forbids scalar vfmadd*sd".to_owned());
                }
                let fma = decoded
                    .iter()
                    .find(|v| v.reg == vd && is_packed_f64x4_fma_insn(**v))
                    .ok_or_else(|| {
                        "x86_64 packed f64x4 SimdFma group missing VEX3 l=1 w=1 vfmadd*pd"
                            .to_owned()
                    })?;
                check_fma_scratch_movs(&decoded, vd, fma, false)?;
            } else if *elem_ty == ElemTy::F32 && *lanes == 1 {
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
                check_fma_scratch_movs(&decoded, vd, fma, true)?;
            } else if *elem_ty == ElemTy::F32 && *lanes == 8 {
                if decoded.iter().any(|v| is_scalar_f32_fma_insn(*v)) {
                    return Err("packed f32x8 SimdFma forbids scalar vfmadd*ss".to_owned());
                }
                let fma = decoded
                    .iter()
                    .find(|v| v.reg == vd && is_packed_f32x8_fma_insn(**v))
                    .ok_or_else(|| {
                        "x86_64 packed f32x8 SimdFma group missing VEX3 l=1 vfmadd*ps".to_owned()
                    })?;
                check_fma_scratch_movs(&decoded, vd, fma, false)?;
            } else {
                let fma = decoded
                    .iter()
                    .find(|v| v.map == 2 && v.pp == 1 && v.w == 0 && v.opc == 0xB8 && v.reg == vd)
                    .ok_or_else(|| {
                        "x86_64 SimdFma group missing vfmadd231ps (map=2, pp=1, W=0, 0xB8)"
                            .to_owned()
                    })?;
                check_fma_scratch_movs(&decoded, vd, fma, false)?;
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
            if !decoded
                .iter()
                .any(|v| matches_alu_group_primary(*kind, *v, vd, *lhs, rhs, &decoded))
            {
                return Err(format!(
                    "x86_64 Alu::{kind:?} group missing primary semantic VEX/EVEX instruction"
                ));
            }
            if *kind == AluKind::Xor
                && *rhs == MachineOperand::Reg(*lhs)
                && let Some(vpx) = decoded.iter().find(|v| v.opc == 0xEF && v.reg == vd)
                && !decoded.iter().any(|v| v.opc == 0xFB)
                && vpx.rm != lhs.index
                && !decoded
                    .iter()
                    .any(|v| v.opc == 0x76 && v.reg == vpx.rm && v.vvvv == vpx.rm && v.rm == vpx.rm)
            {
                return Err("Alu::Xor BitNot group missing vpcmpeqd mask setup".to_owned());
            }
        }
        MachineOp::Cmp { dst, lhs, .. }
            if dst.class == RegClass::Gpr && lhs.class == RegClass::Vec =>
        {
            if !decoded.iter().any(|v| {
                v.kind != VexKind::Evex
                    && v.map == 1
                    && matches!(v.pp, 0 | 1)
                    && v.l == 0
                    && v.w == 0
                    && v.md == 3
                    && v.vvvv == 0
                    && matches!(v.opc, 0x2E | 0x2F)
            }) {
                return Err("x86_64 scalar fp Cmp group missing vucomiss/vucomisd".to_owned());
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
                v.reg == vd
                    && ((v.map == 2 && matches!(v.opc, 0x18 | 0x19 | 0x58 | 0x59 | 0x78 | 0x79))
                        || (v.map == 1
                            && ((v.pp == 1 && v.opc == 0x6E)
                                || (v.pp == 3 && v.l == 0 && v.w == 0 && v.opc == 0x10))))
            }) {
                return Err("x86_64 SimdBroadcast group missing broadcast opcode".to_owned());
            }
        }
        MachineOp::SimdBroadcastConst { dst, .. } => {
            let vd = check_vec_reg_op(*dst, "SimdBroadcastConst dst")?;
            if !decoded.iter().any(|v| {
                v.reg == vd
                    && (matches!(v.opc, 0xEF | 0x57 | 0x18 | 0x19 | 0x58 | 0x59 | 0x78 | 0x79)
                        || (v.map == 1
                            && ((v.pp == 1 && v.opc == 0x6E)
                                || (v.pp == 3 && v.l == 0 && v.w == 0 && v.opc == 0x10))))
            }) {
                return Err(
                    "x86_64 SimdBroadcastConst group missing broadcast/zero opcode".to_owned(),
                );
            }
        }
        MachineOp::BarrettMulShift { dst, .. } if dst.class == RegClass::Vec => {
            if !decoded.iter().any(|v| v.opc == 0xF4 && v.reg == dst.index) {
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
