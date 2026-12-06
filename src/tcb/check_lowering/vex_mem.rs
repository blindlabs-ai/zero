use crate::ir::{
    AluKind, ArchProfile, CmpKind, DangerSignal, EquivWitness, Function, MachineInstr, MachineOp,
    MachineOperand, Op, PhysReg, RegClass,
};

use super::reg_alloc::instr_dst;
use super::scratch_bounds::{step_gpr_bounds, verify_bound_op_bytes};
use super::scratch_frame::{NUM_LOGICAL_GPRS, instr_slice, phys_reg_to_hw_gpr};
use super::vex::{VexInsn, VexKind, check_vec_reg_op, decode_vex_evex};
use super::{fail_bin, fail_ref};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct VexMemOp {
    pub hw_base: u8,
    pub hw_index: Option<u8>,
    pub scale_shift: u8,
    pub disp: i32,
}

fn decode_vex_mem_inner(slice: &[u8], v: VexInsn, has_imm8: bool) -> Result<VexMemOp, String> {
    if v.md == 3 {
        return Err("VEX memory operand cannot have mod == 3".to_owned());
    }
    let (modrm_off, x, b) = match v.kind {
        VexKind::Vex2 => (3usize, 0u8, 0u8),
        VexKind::Vex3 => {
            let b1 = *slice
                .get(1)
                .ok_or_else(|| "truncated VEX3 header".to_owned())?;
            (4usize, (!b1 >> 6) & 1, (!b1 >> 5) & 1)
        }
        VexKind::Evex => {
            return Err("EVEX encoding disallowed for VEX memory ALU/CMP".to_owned());
        }
    };
    let modrm = *slice
        .get(modrm_off)
        .ok_or_else(|| "missing ModRM byte for VEX memory operand".to_owned())?;
    let md = modrm >> 6;
    let rm = modrm & 7;
    if md == 3 {
        return Err("VEX memory operand cannot use mod == 3".to_owned());
    }
    let (hw_base, hw_index, scale_shift, pos) = if rm == 4 {
        let sib = *slice
            .get(modrm_off + 1)
            .ok_or_else(|| "missing SIB byte for VEX memory operand".to_owned())?;
        if md == 0 && (sib & 7) == 5 {
            return Err("VEX SIB disp32-without-base disallowed".to_owned());
        }
        let sc = (sib >> 6) & 3;
        let idx_raw = (x << 3) | ((sib >> 3) & 7);
        let hw_base = (b << 3) | (sib & 7);
        let hw_index = if idx_raw == 4 { None } else { Some(idx_raw) };
        if hw_index.is_none() && sc != 0 {
            return Err("VEX SIB scale must be 0 when no index register is encoded".to_owned());
        }
        (hw_base, hw_index, sc, modrm_off + 2)
    } else {
        if md == 0 && rm == 5 {
            return Err("RIP-relative addressing disallowed for VEX memory operand".to_owned());
        }
        ((b << 3) | rm, None, 0, modrm_off + 1)
    };
    let (disp, end_pos) = match md {
        0 => (0i32, pos),
        1 => {
            let d = *slice
                .get(pos)
                .ok_or_else(|| "missing disp8 for VEX memory operand".to_owned())?;
            (i32::from(d as i8), pos + 1)
        }
        2 => {
            let raw = slice
                .get(pos..pos + 4)
                .ok_or_else(|| "missing disp32 for VEX memory operand".to_owned())?;
            (
                i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
                pos + 4,
            )
        }
        _ => return Err("invalid ModRM mod bits for VEX memory operand".to_owned()),
    };
    let expected_len = end_pos + usize::from(has_imm8);
    if expected_len != slice.len() {
        return Err(format!(
            "VEX memory operand length mismatch: decoded {expected_len} != {}",
            slice.len()
        ));
    }
    Ok(VexMemOp {
        hw_base,
        hw_index,
        scale_shift,
        disp,
    })
}

/// Decodes ModRM + optional SIB + disp8/disp32 for a memory-operand VEX2/VEX3 instruction.
pub(super) fn decode_vex_mem_op(slice: &[u8], v: VexInsn) -> Result<VexMemOp, String> {
    decode_vex_mem_inner(slice, v, false)
}

/// Verifies VEX2/VEX3 header, opcode bijection, vector register fields, and ModRM/SIB/disp
/// well-formedness for a fused memory-operand VEX ALU or `vpcmpeqb` instruction.
pub(super) fn check_vex_alu_mem_header(
    op: &MachineOp,
    v: VexInsn,
    slice: &[u8],
) -> Result<(u64, VexMemOp), String> {
    if v.kind == VexKind::Evex || v.map != 1 || v.pp != 1 || v.w != 0 || v.md == 3 {
        return Err(format!(
            "disallowed VEX memory ALU/CMP header (kind={:?}, map={}, pp={}, w={}, md={})",
            v.kind, v.map, v.pp, v.w, v.md
        ));
    }
    let (expected_opc, dst, lhs) = match op {
        MachineOp::Alu {
            kind,
            dst,
            lhs,
            rhs: MachineOperand::Mem { .. },
            ..
        } => {
            let opc = match kind {
                AluKind::Or => 0xEB,
                AluKind::Xor => 0xEF,
                AluKind::And => 0xDB,
                AluKind::Add => 0xFE,
                _ => {
                    return Err(format!("Alu::{kind:?} disallowed with VEX memory operand"));
                }
            };
            (opc, *dst, *lhs)
        }
        MachineOp::Cmp {
            kind: CmpKind::Eq,
            dst,
            lhs,
            rhs: MachineOperand::Mem { .. },
        } => (0x74, *dst, *lhs),
        _ => return Err("disallowed MachineOp for VEX memory ALU/CMP".to_owned()),
    };
    if v.opc != expected_opc {
        return Err(format!(
            "VEX memory ALU/CMP opcode {:#04x} != expected {expected_opc:#04x}",
            v.opc
        ));
    }
    let vd = check_vec_reg_op(dst, "VEX memory op dst")?;
    let vl = check_vec_reg_op(lhs, "VEX memory op lhs")?;
    if v.reg != vd || v.vvvv != vl {
        return Err(format!(
            "VEX memory op reg/vvvv ({}, {}) != (dst={vd}, lhs={vl})",
            v.reg, v.vvvv
        ));
    }
    let mem = decode_vex_mem_op(slice, v)?;
    if mem.hw_base == 4 || mem.hw_base == 5 {
        return Err("VEX memory ALU/CMP forbids RSP/RBP base register".to_owned());
    }
    let width = if v.l == 0 { 16u64 } else { 32u64 };
    Ok((width, mem))
}

/// Certifies a single fused memory-operand VEX ALU/CMP instruction against `func.bufs`,
/// `equiv.reg_map.buf_regs`, SIB/disp witnesses, and static/local bounds.
pub(super) fn verify_vex_alu_mem(
    func: &Function,
    equiv: &EquivWitness,
    instr: &MachineInstr,
    slice: &[u8],
    local_bounds: &[Option<u64>; NUM_LOGICAL_GPRS],
) -> Result<(), DangerSignal> {
    let nid = instr.source_node.unwrap_or(0);
    let (buf, index, disp, elem_bytes) = match &instr.op {
        MachineOp::Alu {
            rhs:
                MachineOperand::Mem {
                    buf,
                    index,
                    disp,
                    elem_bytes,
                },
            ..
        }
        | MachineOp::Cmp {
            rhs:
                MachineOperand::Mem {
                    buf,
                    index,
                    disp,
                    elem_bytes,
                },
            ..
        } => (*buf, *index, *disp, *elem_bytes),
        _ => return Ok(()),
    };
    if buf == u8::MAX {
        return Err(fail_ref(
            nid,
            "VEX memory ALU/CMP cannot target sentinel scratch buf u8::MAX",
        ));
    }
    let buf_decl = func
        .bufs
        .get(usize::from(buf))
        .ok_or_else(|| fail_ref(nid, format!("unknown buffer {buf} in VEX memory op")))?;
    let base_pr = equiv
        .reg_map
        .buf_regs
        .get(&buf)
        .copied()
        .ok_or_else(|| fail_ref(nid, format!("buffer {buf} missing verified base reg")))?;
    let expected_hw_base = phys_reg_to_hw_gpr(base_pr)
        .ok_or_else(|| fail_ref(nid, format!("invalid buffer base reg {base_pr:?}")))?;

    let v = decode_vex_evex(slice).map_err(fail_bin)?;
    let (width, mem) = check_vex_alu_mem_header(&instr.op, v, slice).map_err(fail_bin)?;
    if mem.hw_base != expected_hw_base {
        return Err(fail_ref(
            nid,
            format!(
                "VEX memory base hw={} != verified buf_reg hw={expected_hw_base}",
                mem.hw_base
            ),
        ));
    }
    if mem.disp != disp || mem.disp < 0 {
        return Err(fail_ref(
            nid,
            format!(
                "VEX memory disp {} invalid or disagrees with witness disp {disp}",
                mem.disp
            ),
        ));
    }
    if !matches!(elem_bytes, 1 | 2 | 4 | 8) {
        return Err(fail_ref(
            nid,
            format!("invalid elem_bytes {elem_bytes} in VEX memory operand"),
        ));
    }
    match (index, mem.hw_index) {
        (None, None) => {
            if mem.scale_shift != 0 {
                return Err(fail_ref(nid, "non-zero SIB scale without index register"));
            }
        }
        (Some(idx_reg), Some(hw_idx)) => {
            if phys_reg_to_hw_gpr(idx_reg) != Some(hw_idx) {
                return Err(fail_ref(
                    nid,
                    format!("VEX memory index {idx_reg:?} disagrees with SIB hw={hw_idx}"),
                ));
            }
            if (1u8 << mem.scale_shift) != elem_bytes {
                return Err(fail_ref(
                    nid,
                    format!(
                        "VEX SIB scale {} disagrees with elem_bytes {elem_bytes}",
                        1u8 << mem.scale_shift
                    ),
                ));
            }
        }
        _ => {
            return Err(fail_ref(
                nid,
                "VEX memory index operand disagrees with encoded SIB index",
            ));
        }
    }
    if let Some(static_len) = buf_decl.static_len {
        let byte_len = (static_len as u64)
            .checked_mul(u64::from(buf_decl.elem_ty.bytes()))
            .ok_or_else(|| fail_ref(nid, "buffer static byte length overflow"))?;
        let const_end = (mem.disp as u64)
            .checked_add(width)
            .ok_or_else(|| fail_ref(nid, "VEX memory offset + width overflow"))?;
        if const_end > byte_len {
            return Err(fail_ref(
                nid,
                format!("VEX memory access end {const_end} exceeds buffer len {byte_len}"),
            ));
        }
        if let Some(idx_reg) = index
            && let Some(idx_hi) = local_bounds[usize::from(idx_reg.index)]
        {
            let scaled_hi = idx_hi
                .checked_shl(u32::from(mem.scale_shift))
                .ok_or_else(|| fail_ref(nid, "VEX memory index scale overflow"))?;
            let end = scaled_hi
                .checked_add(const_end)
                .ok_or_else(|| fail_ref(nid, "VEX memory total end offset overflow"))?;
            if end > byte_len {
                return Err(fail_ref(
                    nid,
                    format!("VEX memory access max end {end} exceeds buffer len {byte_len}"),
                ));
            }
        }
    }
    Ok(())
}

/// Verifies `vblendvps (0x4A)` or `vpblendvb (0x4C)` and helper `vpcmp*`/`vpxor` on `Select`.
pub(super) fn check_vex_select_insn(
    dst: PhysReg,
    _cond: PhysReg,
    _t_val: PhysReg,
    _f_val: PhysReg,
    v: VexInsn,
    slice: &[u8],
) -> Result<(), String> {
    let vd = check_vec_reg_op(dst, "VEX Select dst")?;
    let is_blend = v.kind == VexKind::Vex3
        && v.map == 3
        && v.pp == 1
        && v.w == 0
        && matches!(v.opc, 0x4A | 0x4C)
        && v.reg == vd;
    let is_cmp_helper =
        (v.map == 1 && v.pp == 1 && v.w == 0 && matches!(v.opc, 0xEF | 0x74 | 0x75 | 0x76))
            || (v.map == 2 && v.pp == 1 && v.w == 0 && v.opc == 0x29);
    if v.md != 3 || (!is_blend && !is_cmp_helper) {
        return Err(format!(
            "disallowed VEX Select (map={}, pp={}, w={}, opc={:#04x}, reg={}, md={})",
            v.map, v.pp, v.w, v.opc, v.reg, v.md
        ));
    }
    if is_blend {
        let imm8 = *slice
            .last()
            .ok_or_else(|| "missing blend imm8 byte".to_owned())?;
        if (imm8 & 0x0F) != 0 {
            return Err(format!("VEX blend imm8[3:0] must be 0, got {imm8:#04x}"));
        }
    }
    Ok(())
}

/// Group-level check for `MachineOp::Select` (`vpblendvb 0x4C` or `vblendvps 0x4A` + `imm8[7:4]`).
pub(super) fn check_vex_select_group(
    dst: PhysReg,
    cond: PhysReg,
    t_val: PhysReg,
    f_val: PhysReg,
    decoded: &[VexInsn],
    group: &[&[u8]],
) -> Result<(), String> {
    let vd = dst.index;
    let Some(idx) = decoded
        .iter()
        .position(|v| v.map == 3 && matches!(v.opc, 0x4A | 0x4C) && v.reg == vd)
    else {
        return Err(
            "x86_64 vec Select group missing vpblendvb (0x4C) / vblendvps (0x4A)".to_owned(),
        );
    };
    let bv = decoded[idx];
    if bv.opc == 0x4A {
        if cond.class != RegClass::Vec
            || t_val.class != RegClass::Vec
            || f_val.class != RegClass::Vec
        {
            return Err("vblendvps Select requires RegClass::Vec cond/t_val/f_val".to_owned());
        }
        let imm8 = group
            .get(idx)
            .and_then(|s| s.last().copied())
            .ok_or_else(|| "vblendvps missing imm8".to_owned())?;
        if (imm8 & 0x0F) != 0 {
            return Err(format!("vblendvps imm8[3:0] != 0 ({imm8:#04x})"));
        }
        let mask_reg = imm8 >> 4;
        let direct_ok = mask_reg == cond.index && bv.vvvv == f_val.index && bv.rm == t_val.index;
        let group_cmp_ok = decoded[..idx].iter().any(|cv| {
            let is_cmp = (cv.map == 1 && cv.pp == 1 && matches!(cv.opc, 0x74 | 0x75 | 0x76))
                || (cv.map == 2 && cv.pp == 1 && cv.opc == 0x29);
            is_cmp && cv.reg == mask_reg && (cv.vvvv == cond.index || cv.rm == cond.index)
        }) && bv.vvvv == t_val.index
            && bv.rm == f_val.index;
        if !direct_ok && !group_cmp_ok {
            return Err(format!(
                "vblendvps mask/operands mismatch (imm8={imm8:#04x}, cond={}, vvvv={}, rm={}, t={}, f={})",
                cond.index, bv.vvvv, bv.rm, t_val.index, f_val.index
            ));
        }
    }
    Ok(())
}

/// Structural header/operand check for `vpblendw` (`map=3, pp=1, w=0, opc=0x0E`).
pub(super) fn check_vpblendw_insn(
    dst: PhysReg,
    lhs: PhysReg,
    rhs: PhysReg,
    v: VexInsn,
    slice: &[u8],
) -> Result<(), String> {
    let vd = check_vec_reg_op(dst, "vpblendw dst")?;
    let vl = check_vec_reg_op(lhs, "vpblendw lhs")?;
    if v.kind != VexKind::Vex3 || v.map != 3 || v.pp != 1 || v.w != 0 || v.opc != 0x0E {
        return Err(format!(
            "disallowed vpblendw header (kind={:?}, map={}, pp={}, w={}, opc={:#04x})",
            v.kind, v.map, v.pp, v.w, v.opc
        ));
    }
    if v.reg != vd || v.vvvv != vl {
        return Err(format!(
            "vpblendw reg/vvvv ({}, {}) != (dst={vd}, lhs={vl})",
            v.reg, v.vvvv
        ));
    }
    if v.md == 3 {
        let vr = check_vec_reg_op(rhs, "vpblendw reg rhs")?;
        if v.rm != vr {
            return Err(format!("vpblendw rm {} != rhs {vr}", v.rm));
        }
        return Ok(());
    }
    if rhs.class != RegClass::Gpr {
        return Err("vpblendw memory operand requires RegClass::Gpr base witness".to_owned());
    }
    let mem = decode_vex_mem_inner(slice, v, true)?;
    if mem.hw_base == 4 || mem.hw_base == 5 {
        return Err("vpblendw forbids RSP/RBP base register".to_owned());
    }
    Ok(())
}

fn check_buf_bounds_for_mem(
    nid: usize,
    buf: u8,
    func: &Function,
    mem: VexMemOp,
    width: u64,
    local_bounds: &[Option<u64>; NUM_LOGICAL_GPRS],
    index_reg: Option<PhysReg>,
) -> Result<(), DangerSignal> {
    let buf_decl = func
        .bufs
        .get(usize::from(buf))
        .ok_or_else(|| fail_ref(nid, format!("unknown buffer {buf} in VEX memory op")))?;
    if let Some(static_len) = buf_decl.static_len {
        let byte_len = (static_len as u64)
            .checked_mul(u64::from(buf_decl.elem_ty.bytes()))
            .ok_or_else(|| fail_ref(nid, "buffer static byte length overflow"))?;
        let const_end = (mem.disp as u64)
            .checked_add(width)
            .ok_or_else(|| fail_ref(nid, "VEX memory offset + width overflow"))?;
        if const_end > byte_len {
            return Err(fail_ref(
                nid,
                format!("VEX memory access end {const_end} exceeds buffer len {byte_len}"),
            ));
        }
        let idx_hi = if let Some(idx_r) = index_reg {
            local_bounds[usize::from(idx_r.index)]
        } else if let Some(hw_idx) = mem.hw_index {
            let idx_r = super::scratch_frame::hw_gpr_to_phys_reg(hw_idx)
                .ok_or_else(|| fail_ref(nid, format!("invalid SIB index hw={hw_idx}")))?;
            local_bounds[usize::from(idx_r.index)]
        } else {
            None
        };
        if let Some(hi) = idx_hi {
            let scaled_hi = hi
                .checked_shl(u32::from(mem.scale_shift))
                .ok_or_else(|| fail_ref(nid, "VEX memory index scale overflow"))?;
            let end = scaled_hi
                .checked_add(const_end)
                .ok_or_else(|| fail_ref(nid, "VEX memory total end offset overflow"))?;
            if end > byte_len {
                return Err(fail_ref(
                    nid,
                    format!("VEX memory access max end {end} exceeds buffer len {byte_len}"),
                ));
            }
        }
    }
    Ok(())
}

fn verify_vpblendw(
    func: &Function,
    equiv: &EquivWitness,
    instr: &MachineInstr,
    v: VexInsn,
    slice: &[u8],
    local_bounds: &[Option<u64>; NUM_LOGICAL_GPRS],
) -> Result<(), DangerSignal> {
    let nid = instr.source_node.unwrap_or(0);
    let MachineOp::SimdShuffle {
        dst,
        lhs,
        rhs,
        lanes,
    } = instr.op
    else {
        return Ok(());
    };
    check_vpblendw_insn(dst, lhs, rhs, v, slice).map_err(fail_bin)?;
    let imm8 = *slice
        .last()
        .ok_or_else(|| fail_bin("vpblendw missing imm8"))?;
    let expected_imm8 = match instr.source_node.and_then(|id| func.nodes.get(id)) {
        Some(n) => match &n.op {
            Op::Shuffle { mask, .. } => mask[0],
            _ => lanes,
        },
        None => lanes,
    };
    if imm8 != expected_imm8 {
        return Err(fail_ref(
            nid,
            format!("vpblendw imm8 {imm8:#04x} != witness {expected_imm8:#04x}"),
        ));
    }
    if v.md != 3 {
        let (&buf, _) = equiv
            .reg_map
            .buf_regs
            .iter()
            .find(|&(_, &br)| br == rhs)
            .ok_or_else(|| {
                fail_ref(
                    nid,
                    format!("vpblendw base {rhs:?} is not a verified buf_reg"),
                )
            })?;
        let expected_hw_base = phys_reg_to_hw_gpr(rhs)
            .ok_or_else(|| fail_ref(nid, format!("invalid vpblendw base reg {rhs:?}")))?;
        let mem = decode_vex_mem_inner(slice, v, true).map_err(fail_bin)?;
        if mem.hw_base != expected_hw_base || mem.disp < 0 {
            return Err(fail_ref(
                nid,
                format!(
                    "vpblendw mem base/disp invalid (hw_base={}, expected={expected_hw_base}, disp={})",
                    mem.hw_base, mem.disp
                ),
            ));
        }
        let width = if v.l == 0 { 16u64 } else { 32u64 };
        check_buf_bounds_for_mem(nid, buf, func, mem, width, local_bounds, None)?;
    }
    Ok(())
}

fn decode_vex_rip_disp(slice: &[u8], v: VexInsn) -> Result<i32, String> {
    if v.kind == VexKind::Evex || v.md != 0 || (v.rm & 7) != 5 {
        return Err("expected non-EVEX RIP-relative ModRM (md=0, rm=5)".to_owned());
    }
    if v.rm != 5 {
        return Err("RIP-relative VEX constant load forbids VEX.B=1".to_owned());
    }
    let disp_off = match v.kind {
        VexKind::Vex2 => 4usize,
        VexKind::Vex3 => 5usize,
        VexKind::Evex => unreachable!(),
    };
    let end_pos = disp_off + 4;
    if end_pos != slice.len() {
        return Err(format!(
            "RIP-relative VEX insn length mismatch: expected {end_pos}, got {}",
            slice.len()
        ));
    }
    let raw = slice
        .get(disp_off..end_pos)
        .ok_or_else(|| "truncated RIP-relative disp32".to_owned())?;
    Ok(i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
}

fn resolve_broadcast_imm32(func: &Function, sn: Option<usize>) -> Result<u32, String> {
    let nid = sn.ok_or_else(|| "SimdBroadcastConst RIP-rel requires source_node".to_owned())?;
    let node = func
        .nodes
        .get(nid)
        .ok_or_else(|| format!("unknown source_node {nid} for SimdBroadcastConst"))?;
    match &node.op {
        Op::ConstInt(c) => Ok(*c as u32),
        Op::ConstF32(b) => Ok(*b),
        Op::Broadcast { val, .. } => {
            let vn = func
                .nodes
                .get(*val)
                .ok_or_else(|| format!("unknown Broadcast val node {val}"))?;
            match &vn.op {
                Op::ConstInt(c) => Ok(*c as u32),
                Op::ConstF32(b) => Ok(*b),
                _ => Err(
                    "SimdBroadcastConst RIP-rel Broadcast val must be ConstInt/ConstF32".to_owned(),
                ),
            }
        }
        _ => Err(
            "SimdBroadcastConst RIP-rel source_node must be ConstInt/ConstF32/Broadcast".to_owned(),
        ),
    }
}

fn splat_imm_bytes(imm: i64, width_bits: u8, total_bytes: usize) -> Vec<u8> {
    let elem_bytes: usize = match width_bits {
        8 => 1,
        16 => 2,
        64 => 8,
        _ => 4,
    };
    let raw = imm.to_le_bytes();
    let mut out = Vec::with_capacity(total_bytes);
    while out.len() < total_bytes {
        out.extend_from_slice(&raw[..elem_bytes]);
    }
    out.truncate(total_bytes);
    out
}

fn const_mask_bytes_grounded(
    func: &Function,
    kind: AluKind,
    mask: &[u8; 32],
    w: usize,
) -> Result<(), String> {
    let neutral = match kind {
        AluKind::And => 0xFFu8,
        AluKind::Or => 0x00u8,
        _ => return Err(format!("SimdConstMask disallowed kind {kind:?}")),
    };
    if !mask[w..].iter().all(|&b| b == neutral) {
        return Err("SimdConstMask upper padding bytes must equal neutral".to_owned());
    }
    if !mask[..w].iter().any(|&b| b != neutral) {
        return Err("SimdConstMask requires at least one non-neutral byte".to_owned());
    }
    let mut grounded = [false; 256];
    let mut rec = |nid: usize| {
        if let Some(node) = func.nodes.get(nid)
            && let Op::ConstInt(c) = node.op
        {
            grounded[(c & 0xFF) as usize] = true;
        }
    };
    for node in &func.nodes {
        match node.op {
            Op::BitAnd(a, b) if kind == AluKind::And => {
                rec(a);
                rec(b);
            }
            Op::BitOr(a, b) if kind == AluKind::Or => {
                rec(a);
                rec(b);
            }
            _ => {}
        }
    }
    for (idx, &b) in mask[..w].iter().enumerate() {
        if b != neutral && !grounded[usize::from(b)] {
            return Err(format!(
                "SimdConstMask byte[{idx}]={b:#04x} ungrounded in {kind:?}"
            ));
        }
    }
    Ok(())
}

pub(super) fn check_vex_const_mask_group(
    kind: AluKind,
    dst: PhysReg,
    decoded: &[VexInsn],
) -> Result<(), String> {
    let vd = check_vec_reg_op(dst, "SimdConstMask dst")?;
    let opc = if kind == AluKind::And { 0xDB } else { 0xEB };
    if !decoded.iter().any(|v| v.opc == opc && v.reg == vd) {
        return Err("x86_64 SimdConstMask group missing vpand/vpor".to_owned());
    }
    Ok(())
}

/// Checks opcode/header validity for `[rip+disp32]` VEX constant-pool instructions.
pub(super) fn check_vex_const_pool_insn(
    op: &MachineOp,
    v: VexInsn,
    slice: &[u8],
) -> Result<(), String> {
    let _ = decode_vex_rip_disp(slice, v)?;
    let is_vpbroadcastd = v.kind == VexKind::Vex3
        && v.map == 2
        && v.pp == 1
        && v.w == 0
        && v.opc == 0x58
        && v.vvvv == 0;
    let is_vpand = v.kind != VexKind::Evex && v.map == 1 && v.pp == 1 && v.w == 0 && v.opc == 0xDB;
    let is_vpor = v.kind != VexKind::Evex && v.map == 1 && v.pp == 1 && v.w == 0 && v.opc == 0xEB;
    match op {
        MachineOp::SimdConstMask {
            kind,
            dst,
            lhs,
            lanes,
            ..
        } => {
            let vd = check_vec_reg_op(*dst, "SimdConstMask dst")?;
            let vl = check_vec_reg_op(*lhs, "SimdConstMask lhs")?;
            let w = if v.l == 0 { 16u8 } else { 32u8 };
            let ok_op = (*kind == AluKind::And && is_vpand) || (*kind == AluKind::Or && is_vpor);
            if !ok_op || *lanes != w || v.reg != vd || v.vvvv != vl {
                return Err(format!(
                    "SimdConstMask VEX mismatch (kind={kind:?}, lanes={lanes}, l={}, opc={:#04x})",
                    v.l, v.opc
                ));
            }
            Ok(())
        }
        MachineOp::SimdBroadcastConst { dst, .. } => {
            let vd = check_vec_reg_op(*dst, "SimdBroadcastConst dst")?;
            if !is_vpbroadcastd || v.reg != vd {
                return Err(format!(
                    "RIP-rel SimdBroadcastConst requires vpbroadcastd (0x58) to dst {vd}, got map={}, pp={}, opc={:#04x}, reg={}",
                    v.map, v.pp, v.opc, v.reg
                ));
            }
            Ok(())
        }
        MachineOp::Alu {
            kind,
            dst,
            lhs,
            rhs: MachineOperand::Imm(_),
            width_bits,
        } if dst.class == RegClass::Vec => {
            let vd = check_vec_reg_op(*dst, "RIP-rel Alu dst")?;
            let vl = check_vec_reg_op(*lhs, "RIP-rel Alu lhs")?;
            if *kind == AluKind::And && is_vpand && v.reg == vd && v.vvvv == vl {
                return Ok(());
            }
            if is_vpbroadcastd && *width_bits == 32 {
                return Ok(());
            }
            Err(format!(
                "disallowed RIP-rel VEX Alu::{kind:?} (map={}, pp={}, opc={:#04x})",
                v.map, v.pp, v.opc
            ))
        }
        MachineOp::Cmp {
            dst,
            rhs: MachineOperand::Imm(_),
            ..
        } if dst.class == RegClass::Vec => {
            if is_vpbroadcastd {
                Ok(())
            } else {
                Err(format!(
                    "disallowed RIP-rel VEX Cmp (map={}, pp={}, opc={:#04x})",
                    v.map, v.pp, v.opc
                ))
            }
        }
        _ => Err("RIP-relative addressing disallowed for this MachineOp/opcode".to_owned()),
    }
}

fn verify_rip_const_load(
    func: &Function,
    equiv: &EquivWitness,
    instr: &MachineInstr,
    v: VexInsn,
    slice: &[u8],
    instr_end_rel: usize,
    covered: &mut [bool],
) -> Result<(), DangerSignal> {
    let nid = instr.source_node.unwrap_or(0);
    check_vex_const_pool_insn(&instr.op, v, slice).map_err(fail_bin)?;
    let disp = decode_vex_rip_disp(slice, v).map_err(fail_bin)?;
    let (width, align, expected): (usize, usize, Vec<u8>) = match &instr.op {
        MachineOp::SimdConstMask {
            kind, mask, lanes, ..
        } => {
            let w = usize::from(*lanes);
            const_mask_bytes_grounded(func, *kind, mask, w).map_err(|e| fail_ref(nid, e))?;
            (w, w, mask[..w].to_vec())
        }
        MachineOp::SimdBroadcastConst { .. } => {
            let imm32 =
                resolve_broadcast_imm32(func, instr.source_node).map_err(|e| fail_ref(nid, e))?;
            (4, 4, imm32.to_le_bytes().to_vec())
        }
        MachineOp::Alu {
            kind: AluKind::And,
            rhs: MachineOperand::Imm(imm),
            width_bits,
            ..
        } if v.opc == 0xDB => {
            let w = if v.l == 0 { 16 } else { 32 };
            (w, w, splat_imm_bytes(*imm, *width_bits, w))
        }
        MachineOp::Alu {
            rhs: MachineOperand::Imm(imm),
            ..
        }
        | MachineOp::Cmp {
            rhs: MachineOperand::Imm(imm),
            ..
        } => (4, 4, (*imm as u32).to_le_bytes().to_vec()),
        _ => return Err(fail_bin("RIP-rel constant load on unsupported op")),
    };
    let const_pool_len = equiv.layout.const_pool_len;
    if const_pool_len == 0 {
        return Err(fail_bin(
            "RIP-relative constant load requires const_pool_len > 0",
        ));
    }
    let code_len = equiv.layout.code_len;
    let target_isize = isize::try_from(instr_end_rel)
        .ok()
        .and_then(|end| end.checked_add(disp as isize))
        .ok_or_else(|| fail_bin("RIP-relative target_rel overflow"))?;
    if target_isize < 0 {
        return Err(fail_bin("RIP-relative target_rel negative"));
    }
    let target_rel = target_isize as usize;
    let target_end = target_rel
        .checked_add(width)
        .ok_or_else(|| fail_bin("RIP-relative target_end overflow"))?;
    let pool_end = code_len
        .checked_add(const_pool_len)
        .ok_or_else(|| fail_bin("code_len + const_pool_len overflow"))?;
    if target_rel < code_len || target_end > pool_end {
        return Err(fail_bin(format!(
            "RIP-relative target [{target_rel}..{target_end}) outside const pool [{code_len}..{pool_end})"
        )));
    }
    if target_rel % align != 0 {
        return Err(fail_bin(format!(
            "RIP-relative target {target_rel} misaligned for align={align}"
        )));
    }
    let abs_start = equiv
        .layout
        .code_offset
        .checked_add(target_rel)
        .ok_or_else(|| fail_bin("const pool file offset overflow"))?;
    let actual = equiv
        .bytes
        .get(abs_start..abs_start + width)
        .ok_or_else(|| fail_bin("const pool slice out of bounds"))?;
    if actual != expected.as_slice() {
        return Err(fail_ref(
            nid,
            format!(
                "RIP-relative constant mismatch at rel={target_rel}: actual {actual:02x?} != expected {expected:02x?}"
            ),
        ));
    }
    covered[target_rel - code_len..target_end - code_len].fill(true);
    Ok(())
}

/// Unconditionally verifies VEX memory operands, `vpblendw (0x0E)`, and trailing `[rip+disp32]`
/// constant pools across all blocks.
pub(super) fn verify_vex_mem_and_const_pool(
    func: &Function,
    equiv: &EquivWitness,
) -> Result<(), DangerSignal> {
    let const_pool_len = equiv.layout.const_pool_len;
    let is_x86 = matches!(
        equiv.profile,
        ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512
    );
    if const_pool_len > 0 {
        if !is_x86 {
            return Err(fail_bin(
                "trailing const_pool_len requires x86_64 VEX profile",
            ));
        }
        let last_instr = equiv
            .blocks
            .last()
            .and_then(|b| b.instrs.last())
            .ok_or_else(|| fail_bin("const_pool_len > 0 requires non-empty final block"))?;
        let last_blk = equiv.blocks.last().expect("checked above");
        let last_off = last_blk
            .byte_len
            .saturating_sub(usize::from(last_instr.byte_len));
        let last_slice = instr_slice(equiv, last_blk, last_off, last_instr.byte_len)
            .ok_or_else(|| fail_bin("final terminator slice out of bounds"))?;
        let is_uncond_term = match last_instr.op {
            MachineOp::Ret { .. } => true,
            MachineOp::Jump { .. } => matches!(last_slice.first(), Some(0xE9 | 0xEB)),
            _ => false,
        };
        if !is_uncond_term {
            return Err(fail_bin(
                "const_pool_len > 0 requires unconditional Ret or Jump (0xE9/0xEB) before pool",
            ));
        }
    }
    let mut covered = vec![false; const_pool_len];
    for blk in &equiv.blocks {
        let mut local_bounds = [None; NUM_LOGICAL_GPRS];
        let mut off = 0usize;
        for instr in &blk.instrs {
            let slice = instr_slice(equiv, blk, off, instr.byte_len)
                .ok_or_else(|| fail_bin("instruction slice out of bounds"))?;
            let instr_end_rel = blk.byte_offset + off + usize::from(instr.byte_len);
            off += usize::from(instr.byte_len);

            let is_const_mask = matches!(instr.op, MachineOp::SimdConstMask { .. });
            if is_x86 && matches!(slice.first(), Some(0xC5 | 0xC4 | 0x62)) {
                let v = decode_vex_evex(slice).map_err(fail_bin)?;
                if v.md == 0 && (v.rm & 7) == 5 {
                    verify_rip_const_load(
                        func,
                        equiv,
                        instr,
                        v,
                        slice,
                        instr_end_rel,
                        &mut covered,
                    )?;
                } else if is_const_mask {
                    return Err(fail_bin(
                        "SimdConstMask requires RIP-relative ModRM (md=0, rm=5)",
                    ));
                } else if matches!(
                    instr.op,
                    MachineOp::Alu {
                        rhs: MachineOperand::Mem { .. },
                        ..
                    } | MachineOp::Cmp {
                        rhs: MachineOperand::Mem { .. },
                        ..
                    }
                ) {
                    verify_vex_alu_mem(func, equiv, instr, slice, &local_bounds)?;
                } else if matches!(instr.op, MachineOp::SimdShuffle { .. })
                    && v.map == 3
                    && v.pp == 1
                    && v.w == 0
                    && v.opc == 0x0E
                {
                    verify_vpblendw(func, equiv, instr, v, slice, &local_bounds)?;
                } else if v.md != 3 {
                    let modrm_off = match v.kind {
                        VexKind::Vex2 => 3usize,
                        VexKind::Vex3 => 4usize,
                        VexKind::Evex => 5usize,
                    };
                    if let Some(&modrm) = slice.get(modrm_off)
                        && (modrm >> 6) == 0
                        && (modrm & 7) == 4
                        && slice.get(modrm_off + 1).is_some_and(|&s| (s & 7) == 5)
                    {
                        return Err(fail_bin("VEX SIB disp32-without-base disallowed"));
                    }
                }
            } else if is_const_mask {
                return Err(fail_bin(
                    "SimdConstMask requires x86_64 VEX RIP-relative instruction",
                ));
            } else if matches!(
                instr.op,
                MachineOp::Alu {
                    rhs: MachineOperand::Mem { .. },
                    ..
                } | MachineOp::Cmp {
                    rhs: MachineOperand::Mem { .. },
                    ..
                }
            ) {
                return Err(fail_bin(
                    "MachineOperand::Mem in Alu/Cmp requires x86_64 VEX profile",
                ));
            }

            if verify_bound_op_bytes(&instr.op, slice).is_ok() {
                step_gpr_bounds(&instr.op, &mut local_bounds);
            } else if let Some(dst) = instr_dst(&instr.op)
                && dst.class == RegClass::Gpr
                && usize::from(dst.index) < NUM_LOGICAL_GPRS
            {
                local_bounds[usize::from(dst.index)] = None;
            }
        }
    }
    let pool_start = equiv.layout.code_offset + equiv.layout.code_len;
    for (idx, &is_cov) in covered.iter().enumerate() {
        if !is_cov && equiv.bytes[pool_start + idx] != 0xCC {
            return Err(fail_bin(format!(
                "uncovered const_pool byte at +{} is {:#04x}, expected 0xCC",
                idx,
                equiv.bytes[pool_start + idx]
            )));
        }
    }
    Ok(())
}
