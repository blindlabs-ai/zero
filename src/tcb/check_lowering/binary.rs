use crate::ir::util::{
    ELF_CLASS_64, ELF_DATA_LSB, ELF_MAGIC, EM_AARCH64, EM_X86_64, ET_EXEC, ET_REL, PF_W, PF_X,
    PT_GNU_STACK, PT_LOAD, SHF_EXECINSTR, SHF_WRITE, SHT_PROGBITS, WASM_MAGIC, WASM_VERSION,
    read_u16_le, read_u32_le, read_u64_le, read_uleb128,
};
use crate::ir::{
    AluKind, ArchProfile, BlockLoweringWitness, DangerSignal, ElemTy, EquivWitness, MachineInstr,
    MachineOp, RegClass,
};

use super::fail_bin;
use super::scratch_frame::{decode_modrm_sib_disp, scan_legacy_rex};
use super::vex::{
    check_vex_group, check_vex_insn, decode_vex_evex, is_packed_f32x8_fma_insn,
    is_packed_f64x4_fma_insn, is_packed_vfmadd231ps, is_scalar_f32_fma, is_scalar_f64_fma,
    modrm_tail_len,
};

fn check_x86_64_insn(op: &MachineOp, slice: &[u8]) -> Result<(), String> {
    if slice.is_empty() {
        return Err("empty instruction".to_owned());
    }
    if matches!(op, MachineOp::NopMarker) && super::scratch_frame::is_x86_multibyte_nop(slice) {
        return Ok(());
    }
    if matches!(slice[0], 0xC5 | 0xC4 | 0x62) {
        return check_vex_insn(op, slice);
    }

    let (mut pos, has_legacy_prefix, _, rex) = scan_legacy_rex(slice);
    let opc = *slice
        .get(pos)
        .ok_or_else(|| "missing x86_64 opcode".to_owned())?;
    pos += 1;

    let decoded = match opc {
        0x90 | 0xC3 | 0xC9 | 0x99 | 0x50..=0x5F => pos,
        0x70..=0x7F | 0xEB => pos + 1,
        0xE8 | 0xE9 => pos + 4,
        0xB8..=0xBF => {
            let is_w = rex.is_some_and(|r| (r & 0x08) != 0);
            pos + if is_w { 8 } else { 4 }
        }
        0x0F => {
            let op2 = *slice
                .get(pos)
                .ok_or_else(|| "truncated 0x0F opcode".to_owned())?;
            pos += 1;
            match op2 {
                0x05 => pos,
                0x80..=0x8F => pos + 4,
                0x18 => {
                    if has_legacy_prefix {
                        return Err(
                            "prefetcht0 0x0F 0x18 forbids legacy 0x66/0xF2/0xF3 prefix".to_owned()
                        );
                    }
                    super::scratch_frame::check_prefetch_t0_slice(slice)?;
                    slice.len()
                }
                0x1F | 0x40..=0x4F | 0x90..=0x9F | 0xAD | 0xAF | 0xB6..=0xB8 | 0xBC..=0xBF => {
                    pos + modrm_tail_len(&slice[pos..])?
                }
                0xAC => pos + modrm_tail_len(&slice[pos..])? + 1,
                0xAE => {
                    let modrm = *slice
                        .get(pos)
                        .ok_or_else(|| "missing ModRM for 0x0F 0xAE".to_owned())?;
                    if (modrm >> 6) != 3 || !(5..=7).contains(&((modrm >> 3) & 7)) {
                        return Err("disallowed x86_64 0x0F 0xAE non-fence opcode".to_owned());
                    }
                    pos + 1
                }
                _ => return Err(format!("disallowed x86_64 0x0F {op2:#04x} opcode")),
            }
        }
        0x01 | 0x09 | 0x21 | 0x29 | 0x2B | 0x31 | 0x33 | 0x39 | 0x63 | 0x85 | 0x88 | 0x89
        | 0x8B | 0xD3 => pos + modrm_tail_len(&slice[pos..])?,
        0xD1 => {
            let modrm = *slice
                .get(pos)
                .ok_or_else(|| "missing ModRM for 0xD1".to_owned())?;
            let subop = (modrm >> 3) & 7;
            if !matches!(subop, 4 | 5 | 7) {
                return Err(format!("disallowed x86_64 0xD1 /{subop} shift opcode"));
            }
            pos + modrm_tail_len(&slice[pos..])?
        }
        0x83 | 0xC1 => pos + modrm_tail_len(&slice[pos..])? + 1,
        0x69 | 0x81 | 0xC7 => pos + modrm_tail_len(&slice[pos..])? + 4,
        0xF7 => {
            let modrm = *slice
                .get(pos)
                .ok_or_else(|| "missing ModRM for 0xF7".to_owned())?;
            let subop = (modrm >> 3) & 7;
            let allow_hw_div = matches!(
                op,
                MachineOp::Alu {
                    kind: AluKind::Div | AluKind::Rem,
                    ..
                }
            );
            if subop == 1 || (matches!(subop, 6 | 7) && !allow_hw_div) {
                return Err(format!("disallowed x86_64 0xF7 /{subop} opcode"));
            }
            let imm = if subop == 0 { 4 } else { 0 };
            pos + modrm_tail_len(&slice[pos..])? + imm
        }
        0xFF => {
            let modrm = *slice
                .get(pos)
                .ok_or_else(|| "missing ModRM for 0xFF".to_owned())?;
            if ((modrm >> 3) & 7) != 2 {
                return Err("disallowed x86_64 0xFF non-call opcode".to_owned());
            }
            pos + modrm_tail_len(&slice[pos..])?
        }
        _ => return Err(format!("disallowed x86_64 opcode {opc:#04x}")),
    };

    if decoded != slice.len() {
        return Err(format!(
            "x86_64 instruction length mismatch: decoded {decoded} != {}",
            slice.len()
        ));
    }
    Ok(())
}

fn x86_has_jcc(slice: &[u8]) -> bool {
    (slice.len() == 2 && (0x70..=0x7F).contains(&slice[0]))
        || (slice.len() == 6 && slice[0] == 0x0F && (0x80..=0x8F).contains(&slice[1]))
}

fn x86_has_simd_prefix(slice: &[u8]) -> bool {
    matches!(slice.first(), Some(0xC4 | 0xC5 | 0x62 | 0x66 | 0xF2 | 0xF3))
}

fn decode_rsp_disp_bytes(slice: &[u8], expected_opcode: &[u8]) -> Result<i32, String> {
    let (mut pos, _, _, rex_opt) = scan_legacy_rex(slice);
    let opc = *slice
        .get(pos)
        .ok_or_else(|| "missing stack spill opcode".to_owned())?;
    if !expected_opcode.contains(&opc) {
        return Err(format!("unexpected stack spill opcode {opc:#04x}"));
    }
    pos += 1;
    let rex = rex_opt.unwrap_or(0);
    let (hw_base, hw_index, _, disp, consumed) =
        decode_modrm_sib_disp(&slice[pos..], (rex >> 1) & 1, rex & 1, false)?;
    if pos + consumed != slice.len() || hw_base != 4 || hw_index.is_some() {
        return Err("stack spill must address [rsp + disp] via SIB with no index".to_owned());
    }
    Ok(disp)
}

fn decode_f7_subop(slice: &[u8]) -> Option<u8> {
    let (pos, _, _, _) = scan_legacy_rex(slice);
    if *slice.get(pos)? != 0xF7 {
        return None;
    }
    let modrm = *slice.get(pos + 1)?;
    Some((modrm >> 3) & 7)
}

fn decode_stack_arg_rbp_disp(slice: &[u8]) -> Result<i32, String> {
    let rex = *slice
        .first()
        .ok_or_else(|| "missing REX prefix for StackArgLoad".to_owned())?;
    if !(0x40..=0x4F).contains(&rex) || (rex & 0x08) == 0 {
        return Err("StackArgLoad requires 64-bit REX.W prefix".to_owned());
    }
    if *slice
        .get(1)
        .ok_or_else(|| "missing StackArgLoad opcode".to_owned())?
        != 0x8B
    {
        return Err("StackArgLoad must encode 0x8B mov".to_owned());
    }
    let modrm = *slice
        .get(2)
        .ok_or_else(|| "missing StackArgLoad ModRM".to_owned())?;
    let md = modrm >> 6;
    let reg3 = (modrm >> 3) & 7;
    let rm = modrm & 7;
    let rex_r = (rex & 0x04) != 0;
    if !matches!(md, 1 | 2) || rm != 5 {
        return Err("StackArgLoad must address [rbp + disp8/disp32] without SIB".to_owned());
    }
    if !rex_r && matches!(reg3, 4 | 5) {
        return Err("StackArgLoad destination cannot be RSP or RBP".to_owned());
    }
    let disp = if md == 1 {
        let d = *slice
            .get(3)
            .ok_or_else(|| "missing StackArgLoad disp8".to_owned())?;
        if slice.len() != 4 {
            return Err("StackArgLoad disp8 unexpected trailing bytes".to_owned());
        }
        i32::from(d as i8)
    } else {
        let raw = slice
            .get(3..7)
            .ok_or_else(|| "missing StackArgLoad disp32".to_owned())?;
        if slice.len() != 7 {
            return Err("StackArgLoad disp32 unexpected trailing bytes".to_owned());
        }
        i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])
    };
    Ok(disp)
}

pub(super) fn check_stack_arg_prologue(equiv: &EquivWitness) -> Result<(), DangerSignal> {
    if !matches!(
        equiv.profile,
        ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512
    ) {
        return Ok(());
    }
    let has_stack_arg = equiv.blocks.iter().any(|blk| {
        blk.instrs
            .iter()
            .any(|instr| matches!(instr.op, MachineOp::StackArgLoad { .. }))
    });
    if !has_stack_arg {
        return Ok(());
    }
    let Some(blk0) = equiv.blocks.first() else {
        return Err(fail_bin("StackArgLoad requires entry block"));
    };
    if blk0.byte_len < 4 {
        return Err(fail_bin(
            "StackArgLoad entry block too short for push rbp; mov rbp, rsp prologue",
        ));
    }
    let start = equiv
        .layout
        .code_offset
        .checked_add(blk0.byte_offset)
        .ok_or_else(|| fail_bin("entry prologue offset overflow"))?;
    let head = equiv
        .bytes
        .get(start..start + 4)
        .ok_or_else(|| fail_bin("entry prologue out of bounds"))?;
    if !matches!(head, [0x55, 0x48, 0x89, 0xE5] | [0x55, 0x48, 0x8B, 0xEC]) {
        return Err(fail_bin(
            "StackArgLoad requires blocks[0] to start with push rbp; mov rbp, rsp",
        ));
    }
    Ok(())
}

pub(super) fn check_machine_bytes(
    profile: ArchProfile,
    instr: &MachineInstr,
    slice: &[u8],
) -> Result<(), DangerSignal> {
    if slice.is_empty() {
        return Err(fail_bin("zero-length machine instruction"));
    }
    match profile {
        ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512 => {
            check_x86_64_insn(&instr.op, slice).map_err(fail_bin)?;
            if matches!(instr.op, MachineOp::Jump { .. }) && !matches!(slice[0], 0xE8 | 0xE9 | 0xEB)
            {
                return Err(fail_bin(
                    "x86_64 Jump must encode call/jmp rel32 (0xE8/0xE9) or rel8 (0xEB)",
                ));
            }
            if let MachineOp::SpillStore { slot, .. } = &instr.op {
                let disp = decode_rsp_disp_bytes(slice, &[0x88, 0x89]).map_err(fail_bin)?;
                let expected = i32::from(*slot) * 8;
                if disp != expected {
                    return Err(fail_bin(format!(
                        "SpillStore [rsp + {disp}] != expected [rsp + {expected}] for slot {slot}"
                    )));
                }
            }
            if let MachineOp::SpillLoad { slot, .. } = &instr.op {
                let disp = decode_rsp_disp_bytes(slice, &[0x8B]).map_err(fail_bin)?;
                let expected = i32::from(*slot) * 8;
                if disp != expected {
                    return Err(fail_bin(format!(
                        "SpillLoad [rsp + {disp}] != expected [rsp + {expected}] for slot {slot}"
                    )));
                }
            }
            if let MachineOp::Alu { width_bits, .. } = &instr.op {
                if *width_bits >= 128 && !x86_has_simd_prefix(slice) {
                    return Err(fail_bin(
                        "wide SIMD ALU instruction missing VEX/EVEX prefix",
                    ));
                }
            }
            if let MachineOp::BarrettMulShift {
                dst,
                mul_const,
                shift,
                signed,
                ..
            } = &instr.op
            {
                if dst.class == RegClass::Vec
                    && (*signed || (*mul_const as u64) > u64::from(u32::MAX) || *shift >= 64)
                {
                    return Err(fail_bin(
                        "Vec BarrettMulShift requires !signed, mul_const <= u32::MAX, shift < 64",
                    ));
                }
                if *signed && decode_f7_subop(slice) == Some(5) {
                    return Err(fail_bin(
                        "BarrettMulShift { signed: true } forbids 0xF7 /5 imul; must use 0xF7 /4 mul",
                    ));
                }
            }
            if let MachineOp::SimdFma { dst, a, b, c, .. } = &instr.op {
                if dst.class != RegClass::Vec
                    || a.class != RegClass::Vec
                    || b.class != RegClass::Vec
                    || c.class != RegClass::Vec
                {
                    return Err(fail_bin("SimdFma requires RegClass::Vec operands"));
                }
                check_vex_insn(&instr.op, slice).map_err(fail_bin)?;
            }
            if let MachineOp::StackArgLoad { dst, arg_index } = &instr.op {
                if dst.class != RegClass::Gpr {
                    return Err(fail_bin("StackArgLoad dst must be RegClass::Gpr"));
                }
                if *arg_index < 6 {
                    return Err(fail_bin(format!("StackArgLoad arg_index {arg_index} < 6")));
                }
                let disp = decode_stack_arg_rbp_disp(slice).map_err(fail_bin)?;
                let expected = 16i32 + 8 * (i32::from(*arg_index) - 6);
                if disp != expected {
                    return Err(fail_bin(format!(
                        "StackArgLoad [rbp + {disp}] != expected [rbp + {expected}] for arg_index {arg_index}"
                    )));
                }
            }
        }
        ArchProfile::Aarch64Neon => {
            if slice.len() % 4 != 0 {
                return Err(fail_bin("AArch64 instruction byte_len not a multiple of 4"));
            }
            for chunk in slice.chunks_exact(4) {
                let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if word == 0 || ((word >> 25) & 0x7) == 0 {
                    return Err(fail_bin(format!(
                        "invalid AArch64 instruction word {word:#010x}"
                    )));
                }
            }
        }
        ArchProfile::Wasm32Simd128 => {
            let op0 = slice[0];
            let valid_wasm = matches!(
                op0,
                0x01..=0x11 | 0x1A..=0x1C | 0x20..=0x44 | 0x45..=0xC4 | 0xFC | 0xFD
            );
            if !valid_wasm {
                return Err(fail_bin(format!("disallowed WASM32 opcode {op0:#04x}")));
            }
        }
    }
    Ok(())
}

pub(super) fn check_block_control_flow(
    profile: ArchProfile,
    blk: &BlockLoweringWitness,
    slices: &[&[u8]],
) -> Result<(), DangerSignal> {
    let mut i = 0usize;
    while i < blk.instrs.len() {
        let op = &blk.instrs[i].op;
        let sn = blk.instrs[i].source_node;
        let mut end = i + 1;
        while end < blk.instrs.len()
            && std::mem::discriminant(&blk.instrs[end].op) == std::mem::discriminant(op)
            && blk.instrs[end].source_node == sn
        {
            end += 1;
        }
        let group = &slices[i..end];
        match (profile, op) {
            (ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512, MachineOp::Ret { .. }) => {
                if *group.last().and_then(|s| s.last()).unwrap_or(&0) != 0xC3 {
                    return Err(fail_bin("x86_64 Ret sequence does not end with 0xC3"));
                }
            }
            (
                ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512,
                MachineOp::BranchIf { .. } | MachineOp::CmpBranch { .. },
            ) => {
                if !group.iter().any(|s| x86_has_jcc(s)) {
                    return Err(fail_bin(
                        "x86_64 BranchIf/CmpBranch sequence missing conditional jump",
                    ));
                }
            }
            (
                ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512,
                MachineOp::SimdPack { .. }
                | MachineOp::SimdBroadcast { .. }
                | MachineOp::SimdBroadcastConst { .. }
                | MachineOp::SimdShuffle { .. },
            ) => {
                if !group.iter().any(|s| x86_has_simd_prefix(s)) {
                    return Err(fail_bin(
                        "x86_64 SIMD sequence missing VEX/EVEX/SIMD prefix",
                    ));
                }
            }
            (
                ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512,
                MachineOp::SimdFma { elem_ty, lanes, .. },
            ) => {
                if *elem_ty == ElemTy::F64 && *lanes == 1 {
                    if !group.iter().any(|s| is_scalar_f64_fma(s)) {
                        return Err(fail_bin(
                            "x86_64 scalar f64 SimdFma group missing vfmadd*sd (map=2, pp=1, l=0, w=1, 0x99|0xA9|0xB9)",
                        ));
                    }
                } else if *elem_ty == ElemTy::F64 && *lanes == 4 {
                    if !group
                        .iter()
                        .any(|s| matches!(decode_vex_evex(s), Ok(v) if is_packed_f64x4_fma_insn(v)))
                    {
                        return Err(fail_bin(
                            "x86_64 packed f64x4 SimdFma group missing VEX3 l=1 w=1 vfmadd*pd",
                        ));
                    }
                } else if *elem_ty == ElemTy::F32 && *lanes == 1 {
                    let ok = if profile == ArchProfile::X86_64Avx512 {
                        group.iter().any(|s| {
                            is_scalar_f32_fma(s)
                                || (s.first() == Some(&0x62) && is_packed_vfmadd231ps(s))
                        })
                    } else {
                        group.iter().any(|s| is_scalar_f32_fma(s))
                    };
                    if !ok {
                        return Err(fail_bin(
                            "x86_64 scalar f32 SimdFma group missing vfmadd*ss (map=2, pp=1, l=0, w=0, 0x99|0xA9|0xB9)",
                        ));
                    }
                } else if *elem_ty == ElemTy::F32 && *lanes == 8 {
                    if !group
                        .iter()
                        .any(|s| matches!(decode_vex_evex(s), Ok(v) if is_packed_f32x8_fma_insn(v)))
                    {
                        return Err(fail_bin(
                            "x86_64 packed f32x8 SimdFma group missing VEX3 l=1 vfmadd*ps",
                        ));
                    }
                } else if !group.iter().any(|s| is_packed_vfmadd231ps(s)) {
                    return Err(fail_bin(
                        "x86_64 SimdFma group missing VEX/EVEX vfmadd231ps (map=2, pp=1, W=0, 0xB8)",
                    ));
                }
            }
            (
                ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512,
                MachineOp::SimdConstMask { .. },
            ) => {
                if !group.iter().any(|s| x86_has_simd_prefix(s)) {
                    return Err(fail_bin("x86_64 SimdConstMask missing VEX prefix"));
                }
            }
            (
                ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512,
                MachineOp::BarrettMulShift {
                    dst, signed: true, ..
                },
            ) => {
                if dst.class == RegClass::Gpr
                    && !group.iter().any(|s| decode_f7_subop(s) == Some(4))
                {
                    return Err(fail_bin(
                        "x86_64 signed BarrettMulShift group missing unsigned 0xF7 /4 mul",
                    ));
                }
            }
            (ArchProfile::Aarch64Neon, MachineOp::Ret { .. }) => {
                let last = group.last().copied().unwrap_or(&[]);
                if last.len() < 4 || last[last.len() - 4..] != [0xC0, 0x03, 0x5F, 0xD6] {
                    return Err(fail_bin("AArch64 Ret does not end with RET (0xD65F03C0)"));
                }
            }
            (ArchProfile::Wasm32Simd128, MachineOp::Ret { .. }) => {
                let last_b = group.last().and_then(|s| s.last().copied());
                if !matches!(last_b, Some(0x0F | 0x0B)) {
                    return Err(fail_bin("WASM32 Ret missing return (0x0F) or end (0x0B)"));
                }
            }
            (
                ArchProfile::Wasm32Simd128,
                MachineOp::SimdPack { .. }
                | MachineOp::SimdBroadcast { .. }
                | MachineOp::SimdBroadcastConst { .. }
                | MachineOp::SimdShuffle { .. }
                | MachineOp::SimdFma { .. },
            ) => {
                if !group.iter().any(|s| s.contains(&0xFD)) {
                    return Err(fail_bin("WASM32 SIMD sequence missing 0xFD prefix"));
                }
            }
            _ => {}
        }
        i = end;
    }
    if matches!(profile, ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512) {
        let mut vi = 0usize;
        while vi < blk.instrs.len() {
            let op = &blk.instrs[vi].op;
            let sn = blk.instrs[vi].source_node;
            let mut vend = vi + 1;
            while vend < blk.instrs.len()
                && blk.instrs[vend].op == *op
                && blk.instrs[vend].source_node == sn
            {
                vend += 1;
            }
            check_vex_group(op, &slices[vi..vend]).map_err(fail_bin)?;
            vi = vend;
        }
    }
    Ok(())
}

pub(super) fn check_elf64_exec(equiv: &EquivWitness) -> Result<(), DangerSignal> {
    let bytes = &equiv.bytes;
    if bytes.len() < 64
        || bytes[0..4] != ELF_MAGIC
        || bytes[4] != ELF_CLASS_64
        || bytes[5] != ELF_DATA_LSB
    {
        return Err(fail_bin("invalid 64-bit little-endian ELF header"));
    }
    let e_type = read_u16_le(bytes, 16)?;
    if e_type != ET_EXEC {
        return Err(fail_bin(format!(
            "expected ET_EXEC ({ET_EXEC}), got e_type={e_type}"
        )));
    }
    let expected_machine = match equiv.profile {
        ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512 => EM_X86_64,
        ArchProfile::Aarch64Neon => EM_AARCH64,
        ArchProfile::Wasm32Simd128 => return Err(fail_bin("Wasm32 cannot emit ELF64")),
    };
    let e_machine = read_u16_le(bytes, 18)?;
    if e_machine != expected_machine {
        return Err(fail_bin(format!(
            "ELF e_machine {e_machine:#x} != expected {expected_machine:#x}"
        )));
    }
    let e_entry = read_u64_le(bytes, 24)?;
    let e_phoff = read_u64_le(bytes, 32)? as usize;
    let e_phentsize = read_u16_le(bytes, 54)? as usize;
    let e_phnum = read_u16_le(bytes, 56)? as usize;
    if e_phoff < 64 || e_phentsize != 56 || e_phnum == 0 {
        return Err(fail_bin("invalid ELF64 program header geometry"));
    }
    let ph_end = e_phoff
        .checked_add(e_phnum * e_phentsize)
        .ok_or_else(|| fail_bin("ELF64 program header table overflow"))?;
    if ph_end > bytes.len() {
        return Err(fail_bin("ELF64 program headers extend past EOF"));
    }

    let code_start = equiv.layout.code_offset;
    let code_end = code_start
        .checked_add(equiv.layout.code_len)
        .and_then(|end| end.checked_add(equiv.layout.const_pool_len))
        .ok_or_else(|| fail_bin("code_offset + code_len + const_pool_len overflow"))?;
    let entry_file_off = code_start
        .checked_add(equiv.layout.entry_offset)
        .ok_or_else(|| fail_bin("code_offset + entry_offset overflow"))?;
    let mut found_rx_covering_code = false;
    let mut found_entry_in_rx = false;
    let mut found_nx_stack = false;

    for i in 0..e_phnum {
        let off = e_phoff + i * e_phentsize;
        let p_type = read_u32_le(bytes, off)?;
        let p_flags = read_u32_le(bytes, off + 4)?;
        let p_offset = read_u64_le(bytes, off + 8)? as usize;
        let p_vaddr = read_u64_le(bytes, off + 16)?;
        let p_filesz = read_u64_le(bytes, off + 32)? as usize;
        let p_memsz = read_u64_le(bytes, off + 40)? as usize;

        if p_type == PT_LOAD {
            let is_w = (p_flags & PF_W) != 0;
            let is_x = (p_flags & PF_X) != 0;
            if is_w && is_x {
                return Err(fail_bin(format!(
                    "W^X violation on PT_LOAD[{i}]: p_flags={p_flags:#x} is both writable and executable"
                )));
            }
            let seg_end = p_offset
                .checked_add(p_filesz)
                .ok_or_else(|| fail_bin("PT_LOAD file span overflow"))?;
            if seg_end > bytes.len() || p_filesz > p_memsz {
                return Err(fail_bin(format!("PT_LOAD[{i}] invalid bounds")));
            }
            if is_x {
                if p_offset <= code_start && code_end <= seg_end {
                    found_rx_covering_code = true;
                }
                if p_offset <= entry_file_off
                    && entry_file_off < seg_end
                    && e_entry == p_vaddr.saturating_add((entry_file_off - p_offset) as u64)
                {
                    found_entry_in_rx = true;
                }
            }
        } else if p_type == PT_GNU_STACK {
            if (p_flags & PF_X) != 0 {
                return Err(fail_bin("PT_GNU_STACK must not be executable (PF_X set)"));
            }
            found_nx_stack = true;
        }
    }

    if !found_rx_covering_code {
        return Err(fail_bin("no RX PT_LOAD covers verified code region"));
    }
    if !found_entry_in_rx {
        return Err(fail_bin(
            "ELF e_entry / layout.entry_offset does not match an RX PT_LOAD segment",
        ));
    }
    if !found_nx_stack {
        return Err(fail_bin("missing non-executable PT_GNU_STACK"));
    }
    Ok(())
}

pub(super) fn check_elf64_rel(equiv: &EquivWitness) -> Result<(), DangerSignal> {
    let bytes = &equiv.bytes;
    if bytes.len() < 64
        || bytes[0..4] != ELF_MAGIC
        || bytes[4] != ELF_CLASS_64
        || bytes[5] != ELF_DATA_LSB
    {
        return Err(fail_bin("invalid ELF64 ET_REL header"));
    }
    if read_u16_le(bytes, 16)? != ET_REL {
        return Err(fail_bin("expected ET_REL (1)"));
    }
    if equiv.layout.entry_offset >= equiv.layout.code_len {
        return Err(fail_bin("ET_REL layout.entry_offset >= layout.code_len"));
    }
    let e_shoff = read_u64_le(bytes, 40)? as usize;
    let e_shentsize = read_u16_le(bytes, 58)? as usize;
    let e_shnum = read_u16_le(bytes, 60)? as usize;
    if e_shoff < 64 || e_shentsize != 64 || e_shnum == 0 {
        return Err(fail_bin("invalid ELF64 section header table"));
    }
    let sh_end = e_shoff
        .checked_add(e_shnum * e_shentsize)
        .ok_or_else(|| fail_bin("ELF64 section header overflow"))?;
    if sh_end > bytes.len() {
        return Err(fail_bin("ELF64 section headers extend past EOF"));
    }
    let code_start = equiv.layout.code_offset;
    let code_end = code_start
        .checked_add(equiv.layout.code_len)
        .and_then(|end| end.checked_add(equiv.layout.const_pool_len))
        .ok_or_else(|| fail_bin("code_offset + code_len + const_pool_len overflow"))?;
    let mut found_exec_text = false;
    for i in 0..e_shnum {
        let off = e_shoff + i * e_shentsize;
        let sh_type = read_u32_le(bytes, off + 4)?;
        let sh_flags = read_u64_le(bytes, off + 8)?;
        let sh_offset = read_u64_le(bytes, off + 24)? as usize;
        let sh_size = read_u64_le(bytes, off + 32)? as usize;
        if sh_type == SHT_PROGBITS && (sh_flags & SHF_EXECINSTR) != 0 {
            if (sh_flags & SHF_WRITE) != 0 {
                return Err(fail_bin(
                    "executable ELF64 section must not be writable (W^X)",
                ));
            }
            if sh_offset <= code_start && code_end <= sh_offset.saturating_add(sh_size) {
                found_exec_text = true;
            }
        }
    }
    if !found_exec_text {
        return Err(fail_bin(
            "no executable non-writable .text section covers code",
        ));
    }
    Ok(())
}

pub(super) fn check_wasm32(equiv: &EquivWitness) -> Result<(), DangerSignal> {
    if equiv.layout.const_pool_len != 0 {
        return Err(fail_bin("WASM32 forbids trailing const_pool_len"));
    }
    let bytes = &equiv.bytes;
    if bytes.len() < 8 || bytes[0..4] != WASM_MAGIC || bytes[4..8] != WASM_VERSION {
        return Err(fail_bin("invalid WASM32 magic or version header"));
    }
    if equiv.layout.entry_offset >= equiv.layout.code_len {
        return Err(fail_bin("WASM32 layout.entry_offset >= layout.code_len"));
    }
    let mut pos = 8usize;
    let mut found_code = false;
    let code_start = equiv.layout.code_offset;
    let code_end = code_start
        .checked_add(equiv.layout.code_len)
        .and_then(|end| end.checked_add(equiv.layout.const_pool_len))
        .ok_or_else(|| fail_bin("code_offset + code_len + const_pool_len overflow"))?;
    while pos < bytes.len() {
        let sec_id = bytes[pos];
        pos += 1;
        let sec_len = read_uleb128(bytes, &mut pos)?;
        let sec_end = pos
            .checked_add(sec_len)
            .ok_or_else(|| fail_bin("WASM32 section length overflow"))?;
        if sec_end > bytes.len() {
            return Err(fail_bin("WASM32 section truncated past EOF"));
        }
        if sec_id == 10 && pos <= code_start && code_end <= sec_end {
            found_code = true;
        }
        pos = sec_end;
    }
    if !found_code {
        return Err(fail_bin("WASM32 code section does not cover verified code"));
    }
    Ok(())
}
