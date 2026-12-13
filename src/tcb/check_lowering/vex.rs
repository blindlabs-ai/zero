use crate::ir::{ElemTy, MachineOp, MachineOperand, PhysReg, RegClass};

use super::vex_alu::check_alu_vex;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum VexKind {
    Vex2,
    Vex3,
    Evex,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct VexInsn {
    pub kind: VexKind,
    pub map: u8,
    pub pp: u8,
    pub w: u8,
    pub l: u8,
    pub opc: u8,
    pub md: u8,
    pub reg: u8,
    pub vvvv: u8,
    pub rm: u8,
    pub reg3: u8,
    pub x: u8,
    pub b: u8,
    pub evex_b: u8,
    pub modrm_off: u8,
}

pub(super) fn modrm_tail_len(rest: &[u8]) -> Result<usize, String> {
    let modrm = *rest
        .first()
        .ok_or_else(|| "missing ModRM byte".to_owned())?;
    let md = modrm >> 6;
    let rm = modrm & 7;
    if md == 3 {
        return Ok(1);
    }
    let has_sib = rm == 4;
    let mut pos = 1usize;
    let mut rip_or_sib_disp32 = md == 0 && rm == 5;
    if has_sib {
        let sib = *rest.get(pos).ok_or_else(|| "missing SIB byte".to_owned())?;
        pos += 1;
        if md == 0 && (sib & 7) == 5 {
            rip_or_sib_disp32 = true;
        }
    }
    let disp_len = if rip_or_sib_disp32 || md == 2 {
        4
    } else if md == 1 {
        1
    } else {
        0
    };
    Ok(pos + disp_len)
}

pub(super) fn decode_vex_evex(slice: &[u8]) -> Result<VexInsn, String> {
    if slice.is_empty() {
        return Err("empty VEX/EVEX instruction".to_owned());
    }
    match slice[0] {
        0xC5 => {
            let b1 = *slice.get(1).ok_or_else(|| "truncated VEX2".to_owned())?;
            let opc = *slice
                .get(2)
                .ok_or_else(|| "truncated VEX2 opc".to_owned())?;
            let r = (!b1 >> 7) & 1;
            let vvvv = (!b1 >> 3) & 0x0F;
            let l = (b1 >> 2) & 1;
            let pp = b1 & 3;
            if opc == 0x77 {
                if slice.len() != 3 || vvvv != 0 {
                    return Err("invalid VEX2 vzeroupper/vzeroall encoding".to_owned());
                }
                return Ok(VexInsn {
                    kind: VexKind::Vex2,
                    map: 1,
                    pp,
                    w: 0,
                    l,
                    opc,
                    md: 3,
                    reg: 0,
                    vvvv,
                    rm: 0,
                    reg3: 0,
                    x: 0,
                    b: 0,
                    evex_b: 0,
                    modrm_off: 3,
                });
            }
            let modrm = *slice
                .get(3)
                .ok_or_else(|| "truncated VEX2 ModRM".to_owned())?;
            let tail = modrm_tail_len(&slice[3..])?;
            let imm = usize::from(matches!(opc, 0x70..=0x73) || (pp == 0 && opc == 0xC2));
            let decoded = 3 + tail + imm;
            if decoded != slice.len() {
                return Err(format!(
                    "VEX2 length mismatch: decoded {decoded} != {}",
                    slice.len()
                ));
            }
            let reg3 = (modrm >> 3) & 7;
            Ok(VexInsn {
                kind: VexKind::Vex2,
                map: 1,
                pp,
                w: 0,
                l,
                opc,
                md: modrm >> 6,
                reg: (r << 3) | reg3,
                vvvv,
                rm: modrm & 7,
                reg3,
                x: 0,
                b: 0,
                evex_b: 0,
                modrm_off: 3,
            })
        }
        0xC4 => {
            let b1 = *slice.get(1).ok_or_else(|| "truncated VEX3 b1".to_owned())?;
            let b2 = *slice.get(2).ok_or_else(|| "truncated VEX3 b2".to_owned())?;
            let opc = *slice
                .get(3)
                .ok_or_else(|| "truncated VEX3 opc".to_owned())?;
            let map = b1 & 0x1F;
            if !matches!(map, 1 | 2 | 3) {
                return Err(format!("invalid VEX3 map={map}"));
            }
            let r = (!b1 >> 7) & 1;
            let x = (!b1 >> 6) & 1;
            let b = (!b1 >> 5) & 1;
            let w = (b2 >> 7) & 1;
            let vvvv = (!b2 >> 3) & 0x0F;
            let l = (b2 >> 2) & 1;
            let pp = b2 & 3;
            let modrm = *slice
                .get(4)
                .ok_or_else(|| "truncated VEX3 ModRM".to_owned())?;
            let tail = modrm_tail_len(&slice[4..])?;
            let imm = usize::from(
                map == 3 || matches!(opc, 0x70..=0x73) || (map == 1 && pp == 0 && opc == 0xC2),
            );
            let decoded = 4 + tail + imm;
            if decoded != slice.len() {
                return Err(format!(
                    "VEX3 length mismatch: decoded {decoded} != {}",
                    slice.len()
                ));
            }
            let reg3 = (modrm >> 3) & 7;
            Ok(VexInsn {
                kind: VexKind::Vex3,
                map,
                pp,
                w,
                l,
                opc,
                md: modrm >> 6,
                reg: (r << 3) | reg3,
                vvvv,
                rm: (b << 3) | (modrm & 7),
                reg3,
                x,
                b,
                evex_b: 0,
                modrm_off: 4,
            })
        }
        0x62 => {
            let p0 = *slice.get(1).ok_or_else(|| "truncated EVEX p0".to_owned())?;
            let p1 = *slice.get(2).ok_or_else(|| "truncated EVEX p1".to_owned())?;
            let p2 = *slice.get(3).ok_or_else(|| "truncated EVEX p2".to_owned())?;
            let opc = *slice
                .get(4)
                .ok_or_else(|| "truncated EVEX opc".to_owned())?;
            if (p0 & 0x0C) != 0 || (p1 & 0x04) == 0 || (p2 & 0x07) != 0 {
                return Err("invalid EVEX fixed header bits or mask/rounding".to_owned());
            }
            let map = p0 & 3;
            if !matches!(map, 1 | 2 | 3) {
                return Err(format!("invalid EVEX map={map}"));
            }
            let r = (!p0 >> 7) & 1;
            let x = (!p0 >> 6) & 1;
            let b = (!p0 >> 5) & 1;
            let r2 = (!p0 >> 4) & 1;
            let w = (p1 >> 7) & 1;
            let vvvv4 = (!p1 >> 3) & 0x0F;
            let pp = p1 & 3;
            let l = (p2 >> 5) & 3;
            let evex_b = (p2 >> 4) & 1;
            let v2 = (!p2 >> 3) & 1;
            let modrm = *slice
                .get(5)
                .ok_or_else(|| "truncated EVEX ModRM".to_owned())?;
            let tail = modrm_tail_len(&slice[5..])?;
            let decoded = 5 + tail;
            if decoded != slice.len() {
                return Err(format!(
                    "EVEX length mismatch: decoded {decoded} != {}",
                    slice.len()
                ));
            }
            let md = modrm >> 6;
            let reg3 = (modrm >> 3) & 7;
            let reg = (r2 << 4) | (r << 3) | reg3;
            let vvvv = (v2 << 4) | vvvv4;
            let rm = if md == 3 {
                (x << 4) | (b << 3) | (modrm & 7)
            } else {
                (b << 3) | (modrm & 7)
            };
            Ok(VexInsn {
                kind: VexKind::Evex,
                map,
                pp,
                w,
                l,
                opc,
                md,
                reg,
                vvvv,
                rm,
                reg3,
                x,
                b,
                evex_b,
                modrm_off: 5,
            })
        }
        other => Err(format!("expected VEX/EVEX prefix, got {other:#04x}")),
    }
}

pub(super) fn is_packed_vfmadd231ps(slice: &[u8]) -> bool {
    matches!(
        decode_vex_evex(slice),
        Ok(v) if v.map == 2 && v.pp == 1 && v.w == 0 && v.opc == 0xB8 && v.md == 3
    )
}

fn check_fma_231_regs(
    v: VexInsn,
    vd: u8,
    va: u8,
    vb: u8,
    vc: u8,
    label: &str,
) -> Result<(), String> {
    if v.reg != vd {
        return Err(format!("{label} reg {} != dst {vd}", v.reg));
    }
    let needs_scratch = vd != vc && (vd == va || vd == vb);
    if !needs_scratch {
        if v.vvvv != va || v.rm != vb {
            return Err(format!(
                "{label} operands (vvvv={}, rm={}) != (a={va}, b={vb})",
                v.vvvv, v.rm
            ));
        }
    } else {
        let a_ok = if vd == va { v.vvvv != vd } else { v.vvvv == va };
        let b_ok = if vd == vb { v.rm != vd } else { v.rm == vb };
        if !a_ok || !b_ok {
            return Err(format!(
                "{label} scratch-clobber operand mismatch (vvvv={}, rm={}, a={va}, b={vb}, dst={vd})",
                v.vvvv, v.rm
            ));
        }
    }
    Ok(())
}

pub(super) fn is_evex_fp(v: VexInsn, opc: u8) -> bool {
    v.kind == VexKind::Evex && v.map == 1 && v.pp == 0 && v.w == 0 && v.opc == opc
}

pub(super) fn is_scalar_f32_vex(v: VexInsn, opc: u8) -> bool {
    v.kind != VexKind::Evex && v.map == 1 && v.pp == 2 && v.l == 0 && v.w == 0 && v.opc == opc
}

pub(super) fn is_packed_f32x8_vex(v: VexInsn, opc: u8) -> bool {
    v.kind != VexKind::Evex && v.map == 1 && v.pp == 0 && v.l == 1 && v.w == 0 && v.opc == opc
}

pub(super) fn is_scalar_f64_vex(v: VexInsn, opc: u8) -> bool {
    v.kind != VexKind::Evex && v.map == 1 && v.pp == 3 && v.l == 0 && v.w == 0 && v.opc == opc
}

pub(super) fn is_packed_f64x4_vex(v: VexInsn, opc: u8) -> bool {
    v.kind != VexKind::Evex && v.map == 1 && v.pp == 1 && v.l == 1 && v.w == 0 && v.opc == opc
}

pub(super) fn is_vmovd_r11(v: VexInsn) -> bool {
    v.kind != VexKind::Evex
        && v.map == 1
        && v.pp == 1
        && v.l == 0
        && v.w == 0
        && v.opc == 0x6E
        && v.vvvv == 0
        && v.rm == 11
}

pub(super) fn is_vmovq_r11(v: VexInsn) -> bool {
    v.kind != VexKind::Evex
        && v.map == 1
        && v.pp == 1
        && v.l == 0
        && v.w == 1
        && v.opc == 0x6E
        && v.vvvv == 0
        && v.rm == 11
}

pub(super) fn is_packed_f32x8_fma_insn(v: VexInsn) -> bool {
    v.map == 2
        && v.pp == 1
        && v.w == 0
        && v.md == 3
        && ((v.kind == VexKind::Vex3 && v.l == 1 && matches!(v.opc, 0x98 | 0xA8 | 0xB8))
            || (v.kind == VexKind::Evex && v.opc == 0xB8))
}

pub(super) fn is_scalar_f32_fma_insn(v: VexInsn) -> bool {
    v.kind != VexKind::Evex
        && v.map == 2
        && v.pp == 1
        && v.l == 0
        && v.w == 0
        && v.md == 3
        && matches!(v.opc, 0x99 | 0xA9 | 0xB9)
}

pub(super) fn is_scalar_f32_fma(slice: &[u8]) -> bool {
    matches!(decode_vex_evex(slice), Ok(v) if is_scalar_f32_fma_insn(v))
}

pub(super) fn is_packed_f64x4_fma_insn(v: VexInsn) -> bool {
    v.kind == VexKind::Vex3
        && v.map == 2
        && v.pp == 1
        && v.l == 1
        && v.w == 1
        && v.md == 3
        && matches!(v.opc, 0x98 | 0xA8 | 0xB8)
}

pub(super) fn is_scalar_f64_fma_insn(v: VexInsn) -> bool {
    v.kind != VexKind::Evex
        && v.map == 2
        && v.pp == 1
        && v.l == 0
        && v.w == 1
        && v.md == 3
        && matches!(v.opc, 0x99 | 0xA9 | 0xB9)
}

pub(super) fn is_scalar_f64_fma(slice: &[u8]) -> bool {
    matches!(decode_vex_evex(slice), Ok(v) if is_scalar_f64_fma_insn(v))
}

pub(super) fn is_imm_broadcast_helper(v: VexInsn) -> bool {
    v.md == 3
        && ((v.map == 1
            && v.pp == 1
            && v.w == 0
            && v.opc == 0xEF
            && v.reg == v.vvvv
            && v.vvvv == v.rm)
            || (v.map == 1 && v.pp == 1 && v.opc == 0x6E && v.vvvv == 0 && v.rm == 11)
            || (v.map == 2
                && v.pp == 1
                && v.w == 0
                && matches!(v.opc, 0x78 | 0x79 | 0x58 | 0x59 | 0x18 | 0x19)
                && v.vvvv == 0
                && v.reg == v.rm))
}

pub(super) fn check_vec_reg_op(reg: PhysReg, label: &str) -> Result<u8, String> {
    if reg.class != RegClass::Vec {
        return Err(format!("{label} must be RegClass::Vec"));
    }
    Ok(reg.index)
}

pub(super) fn check_vex_insn(op: &MachineOp, slice: &[u8]) -> Result<(), String> {
    let v = decode_vex_evex(slice)?;
    match op {
        MachineOp::NopMarker => {
            if v.kind == VexKind::Vex2 && v.opc == 0x77 {
                Ok(())
            } else {
                Err(format!(
                    "disallowed VEX/EVEX opc={:#04x} in NopMarker",
                    v.opc
                ))
            }
        }
        MachineOp::Ret { vals } => {
            let is_vz = v.kind == VexKind::Vex2 && v.opc == 0x77;
            let is_ret_f32 = vals.len() == 1
                && vals[0].class == RegClass::Vec
                && v.kind != VexKind::Evex
                && v.map == 1
                && v.pp == 0
                && v.l == 0
                && v.w == 0
                && v.md == 3
                && matches!(v.opc, 0x10 | 0x28)
                && v.reg == 0
                && v.vvvv == 0
                && v.rm == vals[0].index;
            let is_ret_f32x2 = vals.len() >= 2
                && vals[0].class == RegClass::Vec
                && vals[1].class == RegClass::Vec
                && v.kind != VexKind::Evex
                && v.map == 1
                && matches!(v.pp, 0 | 1)
                && v.l == 0
                && v.w == 0
                && v.md == 3
                && v.opc == 0x14
                && v.reg == 0
                && v.vvvv == vals[0].index
                && v.rm == vals[1].index;
            if is_vz || is_ret_f32 || is_ret_f32x2 {
                Ok(())
            } else {
                Err(format!(
                    "disallowed VEX/EVEX (map={}, pp={}, l={}, opc={:#04x}) in Ret",
                    v.map, v.pp, v.l, v.opc
                ))
            }
        }
        MachineOp::Mov { dst, src } => {
            if dst.class == RegClass::Vec {
                let ok = v.kind != VexKind::Evex
                    && v.md == 3
                    && v.reg == dst.index
                    && match src {
                        MachineOperand::Imm(0) => {
                            v.map == 1
                                && v.pp == 1
                                && matches!(v.l, 0 | 1)
                                && v.w == 0
                                && v.opc == 0xEF
                                && v.vvvv == dst.index
                                && v.rm == dst.index
                        }
                        MachineOperand::Imm(_) => {
                            v.l == 0
                                && v.map == 1
                                && v.pp == 1
                                && matches!(v.w, 0 | 1)
                                && v.opc == 0x6E
                                && v.vvvv == 0
                                && v.rm == 11
                        }
                        MachineOperand::Reg(sreg) if sreg.class == RegClass::Vec => {
                            v.map == 1
                                && v.w == 0
                                && v.rm == sreg.index
                                && ((v.pp == 0
                                    && v.vvvv == 0
                                    && ((v.opc == 0x10 && matches!(v.l, 0 | 1))
                                        || (v.opc == 0x28 && v.l == 0)))
                                    || (matches!(v.pp, 2 | 3)
                                        && v.l == 0
                                        && v.opc == 0x5A
                                        && v.vvvv == dst.index))
                        }
                        MachineOperand::Reg(sreg) if sreg.class == RegClass::Gpr => {
                            let gpr_ok =
                                super::scratch_frame::phys_reg_to_hw_gpr(*sreg) == Some(v.rm);
                            v.l == 0
                                && v.map == 1
                                && ((v.pp == 1 && v.opc == 0x6E && v.vvvv == 0 && gpr_ok)
                                    || (matches!(v.pp, 2 | 3)
                                        && matches!(v.w, 0 | 1)
                                        && v.opc == 0x2A
                                        && v.vvvv == dst.index
                                        && (gpr_ok || v.rm == 11)))
                        }
                        _ => false,
                    };
                if ok {
                    return Ok(());
                }
                return Err(format!(
                    "disallowed Vec Mov (map={}, pp={}, l={}, w={}, opc={:#04x}, reg={}, vvvv={}, rm={})",
                    v.map, v.pp, v.l, v.w, v.opc, v.reg, v.vvvv, v.rm
                ));
            }
            let MachineOperand::Reg(sreg) = src else {
                return Err("VEX Mov requires register source".to_owned());
            };
            let is_vmovd_q = v.opc == 0x7E && v.reg == sreg.index;
            let is_vpmovmskb = v.w == 0
                && v.opc == 0xD7
                && super::scratch_frame::phys_reg_to_hw_gpr(*dst) == Some(v.reg)
                && v.rm == sreg.index;
            if dst.class == RegClass::Gpr
                && sreg.class == RegClass::Vec
                && v.map == 1
                && v.pp == 1
                && v.md == 3
                && v.vvvv == 0
                && (is_vmovd_q || is_vpmovmskb)
            {
                Ok(())
            } else {
                Err(format!(
                    "disallowed VEX Mov (map={}, pp={}, opc={:#04x}, reg={}, vvvv={}, rm={})",
                    v.map, v.pp, v.opc, v.reg, v.vvvv, v.rm
                ))
            }
        }
        MachineOp::Load { dst, .. } => {
            let vd = check_vec_reg_op(*dst, "VEX Load dst")?;
            let ok = v.vvvv == 0
                && v.reg == vd
                && v.w == 0
                && ((v.md != 3
                    && ((v.map == 1 && matches!(v.pp, 0..=3) && v.opc == 0x10)
                        || (v.map == 1 && v.pp == 2 && matches!(v.opc, 0x6F | 0x7E))
                        || (v.map == 2
                            && v.pp == 1
                            && matches!(
                                v.opc,
                                0x13 | 0x18 | 0x20 | 0x30 | 0x33 | 0x35 | 0x58 | 0x59 | 0x78 | 0x79
                            ))))
                    || (v.md == 3
                        && v.l == 0
                        && ((v.map == 1 && v.pp == 1 && v.opc == 0x6E && v.rm == 11)
                            || (v.map == 2 && v.pp == 1 && v.opc == 0x13 && v.rm == vd))));
            if !ok {
                return Err(format!(
                    "disallowed VEX Load (map={}, pp={}, w={}, opc={:#04x}, md={}, reg={}, vvvv={})",
                    v.map, v.pp, v.w, v.opc, v.md, v.reg, v.vvvv
                ));
            }
            Ok(())
        }
        MachineOp::Store { src, .. } => {
            let vs = check_vec_reg_op(*src, "VEX Store src")?;
            let ok = v.md != 3
                && v.vvvv == 0
                && v.reg == vs
                && ((v.map == 1 && matches!(v.pp, 0..=3) && v.w == 0 && v.opc == 0x11)
                    || (v.map == 1 && v.pp == 1 && v.w == 0 && v.opc == 0xD6)
                    || (v.map == 1 && v.pp == 2 && v.w == 0 && v.opc == 0x7F));
            if !ok {
                return Err(format!(
                    "disallowed VEX Store (map={}, pp={}, w={}, opc={:#04x}, md={}, reg={}, vvvv={})",
                    v.map, v.pp, v.w, v.opc, v.md, v.reg, v.vvvv
                ));
            }
            Ok(())
        }
        MachineOp::SimdFma {
            dst,
            a,
            b,
            c,
            elem_ty,
            lanes,
        } => {
            let vd = check_vec_reg_op(*dst, "SimdFma dst")?;
            let va = check_vec_reg_op(*a, "SimdFma a")?;
            let vb = check_vec_reg_op(*b, "SimdFma b")?;
            let vc = check_vec_reg_op(*c, "SimdFma c")?;
            if v.md != 3 {
                return Err("SimdFma requires register-to-register ModRM (md=3)".to_owned());
            }
            if *elem_ty == ElemTy::F64 && *lanes == 1 {
                if is_scalar_f64_fma_insn(v) {
                    if v.opc == 0xB9 {
                        check_fma_231_regs(v, vd, va, vb, vc, "scalar f64 SimdFma vfmadd231sd")?;
                    } else if v.reg != vd {
                        return Err(format!("scalar f64 SimdFma reg {} != dst {vd}", v.reg));
                    }
                    return Ok(());
                }
                let is_scalar_f64_mov = v.kind != VexKind::Evex
                    && v.map == 1
                    && v.pp == 3
                    && v.l == 0
                    && v.w == 0
                    && v.opc == 0x10
                    && v.vvvv == 0;
                if is_scalar_f64_mov && ((v.reg == vd && v.rm == vc) || (v.rm == vd && v.reg != vd))
                {
                    return Ok(());
                }
                return Err(format!(
                    "scalar f64 SimdFma disallowed VEX (kind={:?}, map={}, pp={}, l={}, w={}, opc={:#04x})",
                    v.kind, v.map, v.pp, v.l, v.w, v.opc
                ));
            }
            if *elem_ty == ElemTy::F64 && *lanes == 4 {
                if is_packed_f64x4_fma_insn(v) {
                    if v.opc == 0xB8 {
                        check_fma_231_regs(v, vd, va, vb, vc, "packed f64x4 SimdFma vfmadd231pd")?;
                    } else if v.reg != vd {
                        return Err(format!("packed f64x4 SimdFma reg {} != dst {vd}", v.reg));
                    }
                    return Ok(());
                }
                let is_ymm_f64_mov = v.kind != VexKind::Evex
                    && v.map == 1
                    && v.pp == 1
                    && v.l == 1
                    && v.w == 0
                    && v.opc == 0x10
                    && v.vvvv == 0;
                if is_ymm_f64_mov && ((v.reg == vd && v.rm == vc) || (v.rm == vd && v.reg != vd)) {
                    return Ok(());
                }
                return Err(format!(
                    "packed f64x4 SimdFma disallowed VEX (kind={:?}, map={}, pp={}, l={}, w={}, opc={:#04x})",
                    v.kind, v.map, v.pp, v.l, v.w, v.opc
                ));
            }
            if *elem_ty == ElemTy::F32 && *lanes == 1 {
                if v.kind == VexKind::Evex {
                    if v.map == 2
                        && v.pp == 1
                        && v.w == 0
                        && (v.l == 0 || v.l == 2)
                        && (v.opc == 0xB8 || matches!(v.opc, 0x99 | 0xA9 | 0xB9))
                    {
                        if matches!(v.opc, 0xB8 | 0xB9) {
                            check_fma_231_regs(v, vd, va, vb, vc, "scalar f32 EVEX SimdFma")?;
                        } else if v.reg != vd {
                            return Err(format!(
                                "scalar f32 EVEX SimdFma reg {} != dst {vd}",
                                v.reg
                            ));
                        }
                        return Ok(());
                    }
                    let is_scalar_evex_mov = v.map == 1
                        && v.pp == 0
                        && v.w == 0
                        && (v.l == 0 || v.l == 2)
                        && matches!(v.opc, 0x10 | 0x28)
                        && v.vvvv == 0;
                    if is_scalar_evex_mov
                        && ((v.reg == vd && v.rm == vc) || (v.rm == vd && v.reg != vd))
                    {
                        return Ok(());
                    }
                    return Err(format!(
                        "scalar f32 SimdFma disallowed EVEX (map={}, pp={}, l={}, w={}, opc={:#04x})",
                        v.map, v.pp, v.l, v.w, v.opc
                    ));
                }
                if is_scalar_f32_fma_insn(v) {
                    if v.opc == 0xB9 {
                        check_fma_231_regs(v, vd, va, vb, vc, "scalar f32 SimdFma vfmadd231ss")?;
                    } else if v.reg != vd {
                        return Err(format!("scalar f32 SimdFma reg {} != dst {vd}", v.reg));
                    }
                    return Ok(());
                }
                let is_scalar_vex_mov = v.map == 1
                    && v.pp == 0
                    && v.l == 0
                    && v.w == 0
                    && matches!(v.opc, 0x10 | 0x28)
                    && v.vvvv == 0;
                if is_scalar_vex_mov && ((v.reg == vd && v.rm == vc) || (v.rm == vd && v.reg != vd))
                {
                    return Ok(());
                }
                return Err(format!(
                    "scalar f32 SimdFma disallowed VEX/EVEX (kind={:?}, map={}, pp={}, l={}, w={}, opc={:#04x})",
                    v.kind, v.map, v.pp, v.l, v.w, v.opc
                ));
            }
            if *elem_ty == ElemTy::F32 && *lanes == 8 {
                if is_packed_f32x8_fma_insn(v) {
                    if v.opc == 0xB8 {
                        check_fma_231_regs(v, vd, va, vb, vc, "packed f32x8 SimdFma vfmadd231ps")?;
                    } else if v.reg != vd {
                        return Err(format!("packed f32x8 SimdFma reg {} != dst {vd}", v.reg));
                    }
                    return Ok(());
                }
                let is_ymm_mov = v.kind != VexKind::Evex
                    && v.map == 1
                    && v.pp == 0
                    && v.l == 1
                    && v.w == 0
                    && v.opc == 0x10
                    && v.vvvv == 0;
                if is_ymm_mov && ((v.reg == vd && v.rm == vc) || (v.rm == vd && v.reg != vd)) {
                    return Ok(());
                }
                return Err(format!(
                    "packed f32x8 SimdFma disallowed VEX (kind={:?}, map={}, pp={}, l={}, w={}, opc={:#04x})",
                    v.kind, v.map, v.pp, v.l, v.w, v.opc
                ));
            }
            if v.map == 2 && v.pp == 1 && v.w == 0 && v.opc == 0xB8 {
                check_fma_231_regs(v, vd, va, vb, vc, "SimdFma vfmadd231ps")?;
                return Ok(());
            }
            let is_vex_mov = v.map == 1 && v.pp == 0 && v.w == 0 && v.opc == 0x10 && v.vvvv == 0;
            let is_evex_mov = v.kind == VexKind::Evex
                && v.map == 1
                && v.pp == 0
                && v.w == 0
                && v.opc == 0x28
                && v.vvvv == 0;
            if is_vex_mov && ((v.reg == vd && v.rm == vc) || (v.rm == vd && v.reg != vd)) {
                return Ok(());
            }
            if is_evex_mov && v.reg == vd && v.rm == vc {
                return Ok(());
            }
            Err(format!(
                "SimdFma disallowed VEX/EVEX (map={}, pp={}, w={}, opc={:#04x}, reg={}, vvvv={}, rm={})",
                v.map, v.pp, v.w, v.opc, v.reg, v.vvvv, v.rm
            ))
        }
        MachineOp::Alu {
            kind,
            dst,
            lhs,
            rhs,
            width_bits,
        } => {
            if matches!(rhs, MachineOperand::Mem { .. }) {
                return super::vex_mem::check_vex_alu_mem_header(op, v, slice).map(|_| ());
            }
            if v.md != 3 {
                return super::vex_mem::check_vex_const_pool_insn(op, v, slice);
            }
            check_alu_vex(*kind, *dst, *lhs, rhs, *width_bits, v)
        }
        MachineOp::Cmp { dst, lhs, rhs, .. } => {
            if dst.class == RegClass::Gpr && lhs.class == RegClass::Vec {
                let is_scalar_imm_helper = matches!(rhs, MachineOperand::Imm(_))
                    && v.kind != VexKind::Evex
                    && v.md == 3
                    && v.l == 0
                    && ((v.map == 1
                        && v.pp == 1
                        && v.w == 0
                        && v.opc == 0xEF
                        && v.reg == v.vvvv
                        && v.vvvv == v.rm)
                        || (v.map == 1
                            && v.pp == 1
                            && matches!(v.w, 0 | 1)
                            && v.opc == 0x6E
                            && v.vvvv == 0
                            && v.rm == 11));
                let is_vucomis = v.kind != VexKind::Evex
                    && v.map == 1
                    && matches!(v.pp, 0 | 1)
                    && v.l == 0
                    && v.w == 0
                    && v.md == 3
                    && v.vvvv == 0
                    && matches!(v.opc, 0x2E | 0x2F)
                    && match rhs {
                        MachineOperand::Reg(r) if r.class == RegClass::Vec => {
                            (v.reg == lhs.index && v.rm == r.index)
                                || (v.rm == lhs.index && v.reg == r.index)
                        }
                        MachineOperand::Imm(_) => v.reg == lhs.index || v.rm == lhs.index,
                        _ => false,
                    };
                if is_scalar_imm_helper || is_vucomis {
                    return Ok(());
                }
                return Err(format!(
                    "disallowed scalar fp VEX Cmp (map={}, pp={}, l={}, w={}, opc={:#04x})",
                    v.map, v.pp, v.l, v.w, v.opc
                ));
            }
            if matches!(rhs, MachineOperand::Mem { .. }) {
                return super::vex_mem::check_vex_alu_mem_header(op, v, slice).map(|_| ());
            }
            if v.md != 3 {
                return super::vex_mem::check_vex_const_pool_insn(op, v, slice);
            }
            let _ = check_vec_reg_op(*dst, "VEX Cmp dst")?;
            let ok = is_imm_broadcast_helper(v)
                || (v.md == 3
                    && ((v.map == 1
                        && v.pp == 1
                        && v.w == 0
                        && matches!(v.opc, 0x64..=0x66 | 0x71..=0x76 | 0xEF))
                        || (v.kind != VexKind::Evex
                            && v.map == 1
                            && v.pp == 0
                            && v.l == 1
                            && v.w == 0
                            && v.opc == 0xC2)
                        || (v.map == 2 && v.pp == 1 && v.w == 0 && matches!(v.opc, 0x29 | 0x37))));
            if !ok {
                return Err(format!(
                    "disallowed VEX Cmp (map={}, pp={}, w={}, opc={:#04x})",
                    v.map, v.pp, v.w, v.opc
                ));
            }
            Ok(())
        }
        MachineOp::Select {
            dst,
            cond,
            t_val,
            f_val,
        } => {
            if dst.class == RegClass::Vec && cond.class == RegClass::Gpr {
                let ok = t_val.class == RegClass::Vec
                    && f_val.class == RegClass::Vec
                    && v.kind != VexKind::Evex
                    && v.map == 1
                    && v.pp == 0
                    && v.l == 0
                    && v.w == 0
                    && v.md == 3
                    && matches!(v.opc, 0x10 | 0x28)
                    && v.reg == dst.index
                    && v.vvvv == 0
                    && (v.rm == t_val.index || v.rm == f_val.index);
                if ok {
                    return Ok(());
                }
                return Err(format!(
                    "disallowed scalar f32 Select VEX mov (map={}, pp={}, l={}, opc={:#04x}, reg={}, rm={})",
                    v.map, v.pp, v.l, v.opc, v.reg, v.rm
                ));
            }
            super::vex_mem::check_vex_select_insn(*dst, *cond, *t_val, *f_val, v, slice)
        }
        MachineOp::SimdConstMask { .. } => super::vex_mem::check_vex_const_pool_insn(op, v, slice),
        MachineOp::SimdBroadcastConst { dst, .. } => {
            if v.md == 0 && (v.rm & 7) == 5 {
                return super::vex_mem::check_vex_const_pool_insn(op, v, slice);
            }
            let vd = check_vec_reg_op(*dst, "SimdBroadcastConst dst")?;
            let ok = (v.md == 3
                && v.reg == vd
                && ((v.map == 1
                    && v.pp == 1
                    && v.w == 0
                    && v.opc == 0xEF
                    && v.vvvv == vd
                    && v.rm == vd)
                    || (v.map == 1
                        && v.pp == 0
                        && v.w == 0
                        && v.opc == 0x57
                        && v.vvvv == vd
                        && v.rm == vd)
                    || (v.map == 1 && v.pp == 1 && v.opc == 0x6E && v.vvvv == 0 && v.rm == 11)
                    || (v.map == 2
                        && v.pp == 1
                        && v.w == 0
                        && matches!(v.opc, 0x18 | 0x19 | 0x58 | 0x59 | 0x78 | 0x79)
                        && v.vvvv == 0
                        && v.rm == vd)))
                || (v.md != 3
                    && v.vvvv == 0
                    && v.reg == vd
                    && ((v.map == 2
                        && v.pp == 1
                        && v.w == 0
                        && matches!(v.opc, 0x18 | 0x19 | 0x58 | 0x59 | 0x78 | 0x79))
                        || (v.map == 1 && v.pp == 3 && v.l == 0 && v.w == 0 && v.opc == 0x10)));
            if !ok {
                return Err(format!(
                    "disallowed SimdBroadcastConst (map={}, pp={}, opc={:#04x}, reg={}, vvvv={}, rm={})",
                    v.map, v.pp, v.opc, v.reg, v.vvvv, v.rm
                ));
            }
            Ok(())
        }
        MachineOp::SimdBroadcast { dst, src, .. } => {
            let vd = check_vec_reg_op(*dst, "SimdBroadcast dst")?;
            let ok = (v.md == 3
                && v.reg == vd
                && v.vvvv == 0
                && ((v.map == 1 && v.pp == 1 && v.opc == 0x6E)
                    || (v.map == 2
                        && v.pp == 1
                        && v.w == 0
                        && matches!(v.opc, 0x18 | 0x19 | 0x58 | 0x59 | 0x78 | 0x79)
                        && (v.rm == vd || (src.class == RegClass::Vec && v.rm == src.index)))))
                || (v.md != 3
                    && v.reg == vd
                    && v.vvvv == 0
                    && ((v.map == 2
                        && v.pp == 1
                        && v.w == 0
                        && matches!(v.opc, 0x18 | 0x19 | 0x58 | 0x59 | 0x78 | 0x79))
                        || (v.map == 1 && v.pp == 3 && v.l == 0 && v.w == 0 && v.opc == 0x10)));
            if !ok {
                return Err(format!(
                    "disallowed SimdBroadcast (map={}, pp={}, opc={:#04x}, reg={}, vvvv={}, rm={})",
                    v.map, v.pp, v.opc, v.reg, v.vvvv, v.rm
                ));
            }
            Ok(())
        }
        MachineOp::SimdShuffle { dst, lhs, rhs, .. } => {
            if v.map == 3 && v.pp == 1 && v.w == 0 && v.opc == 0x0E {
                return super::vex_mem::check_vpblendw_insn(*dst, *lhs, *rhs, v, slice);
            }
            let vd = check_vec_reg_op(*dst, "SimdShuffle dst")?;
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
                    || (v.map == 1
                        && v.pp == 1
                        && v.l == 0
                        && v.w == 0
                        && v.opc == 0x15
                        && v.reg == vd)
                    || (v.map == 3
                        && v.pp == 1
                        && v.l == 1
                        && v.w == 0
                        && v.opc == 0x19
                        && v.vvvv == 0)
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
        MachineOp::SimdPack { dst, lhs, rhs, .. } => {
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
                    && ((v.map == 1
                        && v.pp == 1
                        && v.w == 0
                        && matches!(v.opc, 0x63 | 0x67 | 0x70))
                        || (v.map == 1
                            && v.pp == 1
                            && v.opc == 0x6E
                            && v.vvvv == 0
                            && v.rm == 11)
                        || (v.map == 2
                            && v.pp == 1
                            && v.w == 0
                            && matches!(v.opc, 0x2B | 0x37 | 0x59))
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
        MachineOp::BarrettMulShift { dst, .. } => {
            let _ = check_vec_reg_op(*dst, "VEX BarrettMulShift dst")?;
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
        MachineOp::MersenneFold { dst, .. } => {
            let _ = check_vec_reg_op(*dst, "VEX MersenneFold dst")?;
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
        _ => Err("VEX/EVEX prefix disallowed on non-SIMD MachineOp".to_owned()),
    }
}

pub(super) use super::vex_group::check_vex_group;
