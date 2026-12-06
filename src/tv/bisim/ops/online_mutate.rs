//! ELF64 `.text` slicing, `X86_GPR_TABLE` register mapping, witness span
//! validation, and Lock #1 1-byte VEX counterfactual mutation helpers.

use crate::asm::{CompiledX86, ELF_EXEC_TEXT_OFF, verify_elf64_object};
use crate::ir::{BlockLoweringWitness, EquivWitness, MachineOp, PhysReg, RegClass};

use crate::tv::smt2::TvError;
use crate::tv::x86_decode::decode::decode_insn;
use crate::tv::x86_decode::{RmOperand, X86Op};

/// Physical x86-64 GPR encoding table matching `zero-asm`'s `X86_GPR_TABLE`.
const X86_GPR_TABLE: [u8; 14] = [0, 1, 2, 6, 7, 8, 9, 10, 3, 5, 12, 13, 14, 15];

/// Decoded computational VEX opcode byte inside `vec_blk` / `fast_vec_blk`
/// eligible for a valid-instruction 1-byte counterfactual mutation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VecMutationSite {
    pub text_offset: usize,
    pub orig_opcode: u8,
    pub mutated_opcode: u8,
    pub mnemonic: &'static str,
}

#[derive(Clone, Copy)]
pub(crate) struct DecodedSpan {
    pub(crate) off: usize,
    pub(crate) len: usize,
    pub(crate) op: X86Op,
}

/// Maps a logical `PhysReg::gpr(i)` to its x86-64 hardware register index.
pub fn phys_to_hw_gpr(reg: PhysReg) -> Option<u8> {
    if reg.class != RegClass::Gpr {
        return None;
    }
    Some(X86_GPR_TABLE[usize::from(reg.index) % X86_GPR_TABLE.len()])
}

fn read_le_bytes<const N: usize>(
    bytes: &[u8],
    off: usize,
    label: &str,
) -> Result<[u8; N], TvError> {
    let s = bytes
        .get(off..off + N)
        .ok_or_else(|| TvError::LoweringStructure(format!("truncated ELF {label} at {off}")))?;
    s.try_into()
        .map_err(|_| TvError::LoweringStructure(format!("truncated ELF {label} at {off}")))
}

pub(crate) fn locate_rel_text_span(elf_bytes: &[u8]) -> Result<(usize, usize), TvError> {
    verify_elf64_object(elf_bytes)
        .map_err(|e| TvError::LoweringStructure(format!("verify_elf64_object failed: {e}")))?;
    let e_shoff = usize::try_from(u64::from_le_bytes(read_le_bytes(elf_bytes, 40, "u64")?))
        .map_err(|_| TvError::LoweringStructure("ELF shoff overflow".to_owned()))?;
    let e_shentsize = usize::from(u16::from_le_bytes(read_le_bytes(elf_bytes, 58, "u16")?));
    let e_shnum = usize::from(u16::from_le_bytes(read_le_bytes(elf_bytes, 60, "u16")?));
    let e_shstrndx = usize::from(u16::from_le_bytes(read_le_bytes(elf_bytes, 62, "u16")?));
    if e_shentsize != 64 || e_shstrndx >= e_shnum {
        return Err(TvError::LoweringStructure(
            "invalid ELF64 section header table".to_owned(),
        ));
    }
    let shstr_hdr = e_shoff + e_shstrndx * 64;
    let shstr_off = usize::try_from(u64::from_le_bytes(read_le_bytes(
        elf_bytes,
        shstr_hdr + 24,
        "u64",
    )?))
    .map_err(|_| TvError::LoweringStructure("ELF shstr offset overflow".to_owned()))?;
    let shstr_sz = usize::try_from(u64::from_le_bytes(read_le_bytes(
        elf_bytes,
        shstr_hdr + 32,
        "u64",
    )?))
    .map_err(|_| TvError::LoweringStructure("ELF shstr size overflow".to_owned()))?;
    let shstr = elf_bytes
        .get(shstr_off..shstr_off.saturating_add(shstr_sz))
        .ok_or_else(|| TvError::LoweringStructure("ELF shstr out of bounds".to_owned()))?;

    for idx in 0..e_shnum {
        let hdr = e_shoff + idx * 64;
        let name_off =
            usize::try_from(u32::from_le_bytes(read_le_bytes(elf_bytes, hdr, "u32")?))
                .map_err(|_| TvError::LoweringStructure("ELF section name offset".to_owned()))?;
        let tail = shstr
            .get(name_off..)
            .ok_or_else(|| TvError::LoweringStructure("ELF section name OOB".to_owned()))?;
        let nul = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
        if &tail[..nul] == b".text" {
            let off = usize::try_from(u64::from_le_bytes(read_le_bytes(
                elf_bytes,
                hdr + 24,
                "u64",
            )?))
            .map_err(|_| TvError::LoweringStructure("ELF .text offset overflow".to_owned()))?;
            let sz = usize::try_from(u64::from_le_bytes(read_le_bytes(
                elf_bytes,
                hdr + 32,
                "u64",
            )?))
            .map_err(|_| TvError::LoweringStructure("ELF .text size overflow".to_owned()))?;
            if off.checked_add(sz).is_none_or(|end| end > elf_bytes.len()) {
                return Err(TvError::LoweringStructure(
                    "ELF .text out of bounds".to_owned(),
                ));
            }
            return Ok((off, sz));
        }
    }
    Err(TvError::LoweringStructure(
        "ELF missing .text section".to_owned(),
    ))
}

pub(crate) fn validate_witness_blocks(text: &[u8], witness: &EquivWitness) -> Result<(), TvError> {
    for blk in &witness.blocks {
        let end = blk
            .byte_offset
            .checked_add(blk.byte_len)
            .ok_or_else(|| TvError::LoweringStructure("block span overflow".to_owned()))?;
        if end > text.len() {
            return Err(TvError::LoweringStructure(format!(
                "block {} span [{}, {end}) exceeds .text {} B",
                blk.block_id,
                blk.byte_offset,
                text.len()
            )));
        }
        let sum: usize = blk.instrs.iter().map(|i| usize::from(i.byte_len)).sum();
        if sum != blk.byte_len {
            return Err(TvError::LoweringStructure(format!(
                "block {} instr byte_len sum {sum} != block byte_len {}",
                blk.block_id, blk.byte_len
            )));
        }
    }
    Ok(())
}

pub(crate) fn decode_block_spans(
    text: &[u8],
    blk: &BlockLoweringWitness,
) -> Result<Vec<DecodedSpan>, TvError> {
    let mut out = Vec::with_capacity(blk.instrs.len());
    let mut pc = blk.byte_offset;
    let end = blk.byte_offset + blk.byte_len;
    while pc < end {
        let insn = decode_insn(text, pc)?;
        if insn.next_pc > end {
            return Err(TvError::LoweringStructure(format!(
                "decoded insn at {pc} crosses block {} end {end}",
                blk.block_id
            )));
        }
        out.push(DecodedSpan {
            off: pc,
            len: insn.next_pc - pc,
            op: insn.op,
        });
        pc = insn.next_pc;
    }
    Ok(out)
}

fn is_setup_mach_op(op: &MachineOp) -> bool {
    matches!(
        op,
        MachineOp::SimdBroadcast { .. }
            | MachineOp::SimdBroadcastConst { .. }
            | MachineOp::SimdPack { .. }
            | MachineOp::SimdShuffle { .. }
    )
}

pub(crate) fn slice_setup_bytes(
    text: &[u8],
    blocks: &[BlockLoweringWitness],
) -> Result<(usize, Vec<DecodedSpan>, Vec<u8>), TvError> {
    for (idx, blk) in blocks.iter().enumerate() {
        if !blk.instrs.iter().any(|mi| is_setup_mach_op(&mi.op)) {
            continue;
        }
        let mut cursor = blk.byte_offset;
        let mut first_off: Option<usize> = None;
        let mut last_end: Option<usize> = None;
        for mi in &blk.instrs {
            let ilen = usize::from(mi.byte_len);
            if is_setup_mach_op(&mi.op) {
                if first_off.is_none() {
                    first_off = Some(cursor);
                }
                last_end = Some(cursor + ilen);
            }
            cursor += ilen;
        }
        let (Some(start), Some(end)) = (first_off, last_end) else {
            continue;
        };
        let mut spans = Vec::new();
        let mut pc = start;
        while pc < end {
            let d = decode_insn(text, pc)?;
            if matches!(d.op, X86Op::Jmp { .. } | X86Op::Jcc { .. }) {
                return Err(TvError::LoweringStructure(
                    "unexpected branch inside setup vector slice".to_owned(),
                ));
            }
            spans.push(DecodedSpan {
                off: pc,
                len: d.next_pc - pc,
                op: d.op,
            });
            pc = d.next_pc;
        }
        if spans.iter().any(|s| {
            matches!(
                s.op,
                X86Op::VexMovGprToXmm { .. }
                    | X86Op::VexBroadcast { .. }
                    | X86Op::VexVecAlu { .. }
                    | X86Op::VexUnpack { .. }
                    | X86Op::VexInsertI128 { .. }
                    | X86Op::VexLoad { .. }
            )
        }) {
            return Ok((idx, spans, text[start..end].to_vec()));
        }
    }
    Err(TvError::LoweringStructure(
        "no vector setup block found in witness".to_owned(),
    ))
}

pub(crate) fn find_matching_block_slice<F>(
    text: &[u8],
    blocks: &[BlockLoweringWitness],
    start_after: usize,
    mut pred: F,
    err_msg: &str,
) -> Result<(usize, Vec<DecodedSpan>, Vec<u8>), TvError>
where
    F: FnMut(&[DecodedSpan]) -> bool,
{
    for (idx, blk) in blocks.iter().enumerate().skip(start_after) {
        let spans = decode_block_spans(text, blk)?;
        if !pred(&spans) {
            continue;
        }
        let mut step_bytes = Vec::new();
        let mut kept_spans = Vec::new();
        for s in spans {
            if matches!(s.op, X86Op::Jmp { .. } | X86Op::Jcc { .. }) {
                break;
            }
            if !matches!(s.op, X86Op::Nop) {
                step_bytes.extend_from_slice(&text[s.off..s.off + s.len]);
                kept_spans.push(s);
            }
        }
        return Ok((idx, kept_spans, step_bytes));
    }
    Err(TvError::LoweringStructure(err_msg.to_owned()))
}

pub(crate) fn find_vec_block(
    text: &[u8],
    blocks: &[BlockLoweringWitness],
    start_after: usize,
) -> Result<(usize, Vec<DecodedSpan>, Vec<u8>), TvError> {
    find_matching_block_slice(
        text,
        blocks,
        start_after,
        |spans| {
            spans.iter().any(|s| {
                matches!(
                    s.op,
                    X86Op::VexLoad {
                        rm: RmOperand::Mem(_),
                        ..
                    } | X86Op::VexExtend {
                        rm: RmOperand::Mem(_),
                        ..
                    } | X86Op::VexVecAlu {
                        rm: RmOperand::Mem(_),
                        ..
                    }
                )
            })
        },
        "no vector loop body block found in witness",
    )
}

fn vex_computational_mutation(
    text: &[u8],
    insn_off: usize,
) -> Option<(usize, u8, u8, &'static str)> {
    let first = *text.get(insn_off)?;
    let (map, pp, opc_off) = match first {
        0xC5 => {
            let b1 = *text.get(insn_off + 1)?;
            (1u8, b1 & 3, insn_off + 2)
        }
        0xC4 => {
            let b1 = *text.get(insn_off + 1)?;
            let b2 = *text.get(insn_off + 2)?;
            (b1 & 0x1F, b2 & 3, insn_off + 3)
        }
        _ => return None,
    };
    if pp != 1 {
        return None;
    }
    let opc = *text.get(opc_off)?;
    if map == 1 && matches!(opc, 0x71..=0x73) {
        let modrm_off = opc_off + 1;
        let modrm = *text.get(modrm_off)?;
        let sub = (modrm >> 3) & 7;
        return match sub {
            2 => Some((modrm_off, modrm, modrm ^ 0x20, "vpsrl->vpsll")),
            6 => Some((modrm_off, modrm, modrm ^ 0x20, "vpsll->vpsrl")),
            4 if opc != 0x73 => Some((modrm_off, modrm, modrm ^ 0x30, "vpsra->vpsrl")),
            3 if opc == 0x73 => Some((modrm_off, modrm, modrm ^ 0x20, "vpsrldq->vpslldq")),
            7 if opc == 0x73 => Some((modrm_off, modrm, modrm ^ 0x20, "vpslldq->vpsrldq")),
            _ => None,
        };
    }
    let (mut_opc, mnem) = match (map, opc) {
        (1, 0xEB) => (0xEF, "vpor->vpxor"),
        (1, 0xEF) => (0xEB, "vpxor->vpor"),
        (1, 0xDB) => (0xEF, "vpand->vpxor"),
        (1, 0xDF) => (0xDB, "vpandn->vpand"),
        (1, 0xFE) => (0xFA, "vpaddd->vpsubd"),
        (1, 0xD4) => (0xFB, "vpaddq->vpsubq"),
        (1, 0xFC) => (0xF8, "vpaddb->vpsubb"),
        (1, 0xFD) => (0xF9, "vpaddw->vpsubw"),
        (1, 0xFA) => (0xFE, "vpsubd->vpaddd"),
        (1, 0xFB) => (0xD4, "vpsubq->vpaddq"),
        (1, 0xF8) => (0xFC, "vpsubb->vpaddb"),
        (1, 0xF9) => (0xFD, "vpsubw->vpaddw"),
        (1, 0x74) => (0x64, "vpcmpeqb->vpcmpgtb"),
        (1, 0x75) => (0x65, "vpcmpeqw->vpcmpgtw"),
        (1, 0x76) => (0x66, "vpcmpeqd->vpcmpgtd"),
        (1, 0x64) => (0x74, "vpcmpgtb->vpcmpeqb"),
        (1, 0x65) => (0x75, "vpcmpgtw->vpcmpeqw"),
        (1, 0x66) => (0x76, "vpcmpgtd->vpcmpeqd"),
        (1, 0xDA) => (0xDE, "vpminub->vpmaxub"),
        (1, 0xDE) => (0xDA, "vpmaxub->vpminub"),
        (1, 0xEA) => (0xEE, "vpminsw->vpmaxsw"),
        (1, 0xEE) => (0xEA, "vpmaxsw->vpminsw"),
        (1, 0xD5) => (0xF9, "vpmullw->vpsubw"),
        (1, 0xF4) => (0xD4, "vpmuludq->vpaddq"),
        (1, 0xF6) => (0xF8, "vpsadbw->vpsubb"),
        (2, 0x29) => (0x37, "vpcmpeqq->vpcmpgtq"),
        (2, 0x37) => (0x29, "vpcmpgtq->vpcmpeqq"),
        (2, 0x39) => (0x3D, "vpminsd->vpmaxsd"),
        (2, 0x3D) => (0x39, "vpmaxsd->vpminsd"),
        (2, 0x3B) => (0x3F, "vpminud->vpmaxud"),
        (2, 0x3F) => (0x3B, "vpmaxud->vpminud"),
        (2, 0x40) => (0x39, "vpmulld->vpminsd"),
        (2, 0x45) => (0x47, "vpsrlv->vpsllv"),
        (2, 0x46) => (0x45, "vpsrav->vpsrlv"),
        (2, 0x47) => (0x45, "vpsllv->vpsrlv"),
        _ => return None,
    };
    Some((opc_off, opc, mut_opc, mnem))
}

/// Locates the first valid computational VEX opcode byte inside `vec_blk` /
/// `fast_vec_blk` (falling back across trailing loop blocks) for Lock #1
/// executable 1-byte counterfactual mutation.
pub fn find_live_vec_mutation_site(
    compiled: &CompiledX86,
) -> Result<Option<VecMutationSite>, TvError> {
    let (text_off, text_sz) = locate_rel_text_span(&compiled.elf_bytes)?;
    let text = &compiled.elf_bytes[text_off..text_off + text_sz];
    validate_witness_blocks(text, &compiled.witness)?;
    let (setup_idx, _, _) = slice_setup_bytes(text, &compiled.witness.blocks)?;
    let (vec_idx, vec_spans, _) = find_vec_block(text, &compiled.witness.blocks, setup_idx + 1)?;

    // Prefer the last `vpaddd`/`vpaddq`/`vpor`/`vpcmpeqb`/`vpcmpeqd`/`vpand` in
    // `vec_spans` (avoiding round-0 `0 OP x` identities in unrolled accumulators
    // and targeting final reduction ops like `vpaddq` in multi-stage `Popcnt` kernels).
    let mut fallback = None;
    for s in vec_spans.iter().rev() {
        if let Some((opc_off, orig, mutated, mnemonic)) = vex_computational_mutation(text, s.off) {
            let site = VecMutationSite {
                text_offset: opc_off,
                orig_opcode: orig,
                mutated_opcode: mutated,
                mnemonic,
            };
            if matches!(orig, 0xFE | 0xD4 | 0xEB | 0x74 | 0x76 | 0xDB | 0x39 | 0x3D) {
                return Ok(Some(site));
            }
            if fallback.is_none() {
                fallback = Some(site);
            }
        }
    }
    if fallback.is_some() {
        return Ok(fallback);
    }
    for blk in compiled.witness.blocks.iter().skip(vec_idx + 1) {
        for s in decode_block_spans(text, blk)?.into_iter().rev() {
            if let Some((opc_off, orig, mutated, mnemonic)) =
                vex_computational_mutation(text, s.off)
            {
                return Ok(Some(VecMutationSite {
                    text_offset: opc_off,
                    orig_opcode: orig,
                    mutated_opcode: mutated,
                    mnemonic,
                }));
            }
        }
    }
    Ok(None)
}

/// Patches a single `.text` byte inside an `ET_REL` ELF64 artifact and
/// verifies `verify_elf64_object` on the patched binary.
pub fn patch_elf64_rel_text_byte(
    elf_bytes: &[u8],
    text_offset: usize,
    expected_orig: u8,
    new_byte: u8,
) -> Result<Vec<u8>, TvError> {
    let (off, sz) = locate_rel_text_span(elf_bytes)?;
    if text_offset >= sz {
        return Err(TvError::LoweringStructure(
            "ET_REL mutation offset out of .text bounds".to_owned(),
        ));
    }
    let abs = off + text_offset;
    if elf_bytes[abs] != expected_orig {
        return Err(TvError::LoweringStructure(format!(
            "ET_REL opcode mismatch at +{text_offset}: got {:#04x}, expected {expected_orig:#04x}",
            elf_bytes[abs]
        )));
    }
    let mut patched = elf_bytes.to_vec();
    patched[abs] = new_byte;
    verify_elf64_object(&patched)
        .map_err(|e| TvError::LoweringStructure(format!("patched ET_REL invalid: {e}")))?;
    Ok(patched)
}

/// Patches a single `.text` byte inside a standalone `ET_EXEC` ELF64 binary at
/// `ELF_EXEC_TEXT_OFF + text_offset`.
pub fn patch_elf64_exec_text_byte(
    elf_bytes: &[u8],
    text_offset: usize,
    expected_orig: u8,
    new_byte: u8,
) -> Result<Vec<u8>, TvError> {
    let abs = (ELF_EXEC_TEXT_OFF as usize) + text_offset;
    let got = elf_bytes
        .get(abs)
        .copied()
        .ok_or_else(|| TvError::LoweringStructure("ET_EXEC mutation offset OOB".to_owned()))?;
    if got != expected_orig {
        return Err(TvError::LoweringStructure(format!(
            "ET_EXEC opcode mismatch at +{text_offset}: got {got:#04x}, expected {expected_orig:#04x}"
        )));
    }
    let mut patched = elf_bytes.to_vec();
    patched[abs] = new_byte;
    Ok(patched)
}
