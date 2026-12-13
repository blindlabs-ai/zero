//! Shared code-buffer witness tracking and ELF64 object assembly helpers.

use crate::ir::{
    BinaryFormat, BinaryLayout, BlockLoweringWitness, DangerSignal, EquivWitness, MachineInstr,
    MachineOp, MachineOperand, NodeId, PhysReg,
};

use crate::asm::elf64::{ElfSymbol, emit_elf64_object, find_text_offset_in_elf};
use crate::asm::isle::LoweredFunction;

pub(crate) fn mal_bin(detail: impl Into<String>) -> DangerSignal {
    DangerSignal::MalformedBinary {
        detail: detail.into(),
    }
}

/// Returns the compile-time immediate length for a static `SliceLen(buf)` when known.
pub(crate) fn slice_len_imm(lf: &LoweredFunction, buf: u8, wop: &MachineOp) -> Option<i64> {
    let idx = usize::from(buf);
    if let Some(&lanes) = lf.buf_lanes.get(idx)
        && lanes > 0
    {
        return Some(i64::from(lanes));
    }
    if !lf.buf_dyn_len.get(idx).copied().unwrap_or(true)
        && let MachineOp::Mov {
            src: MachineOperand::Imm(imm),
            ..
        } = *wop
    {
        return Some(imm);
    }
    None
}

pub(crate) fn x86_multibyte_nop(len: usize) -> &'static [u8] {
    match len {
        1 => &[0x90],
        3 => &[0x0F, 0x1F, 0x00],
        4 => &[0x0F, 0x1F, 0x40, 0x00],
        5 => &[0x0F, 0x1F, 0x44, 0x00, 0x00],
        7 => &[0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00],
        _ => &[0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
    }
}

pub(crate) fn begin_witness_block_x86(
    code: &mut Vec<u8>,
    blocks: &mut Vec<BlockLoweringWitness>,
    cur_block_idx: &mut Option<usize>,
    block_id: usize,
    region: usize,
    align_bytes: usize,
) {
    if align_bytes > 1 && !code.len().is_multiple_of(align_bytes) {
        let mut rem = align_bytes - (code.len() % align_bytes);
        let pad_start = code.len();
        let added = rem;
        let mut pad_instrs = Vec::with_capacity(rem.div_ceil(8) + 1);
        while rem > 0 {
            let chunk = match rem {
                1 | 2 => 1,
                3 => 3,
                4 => 4,
                5 => 5,
                6 => 3,
                7 => 7,
                9 => 5,
                10 => 7,
                _ => 8,
            };
            let nop = x86_multibyte_nop(chunk);
            code.extend_from_slice(nop);
            pad_instrs.push(MachineInstr {
                op: MachineOp::NopMarker,
                source_node: None,
                byte_len: nop.len() as u8,
            });
            rem -= nop.len();
        }
        if let Some(prev) = blocks.last_mut() {
            prev.byte_len += added;
            prev.instrs.extend(pad_instrs);
        } else {
            blocks.push(BlockLoweringWitness {
                block_id: 9000 + blocks.len(),
                region,
                byte_offset: pad_start,
                byte_len: added,
                instrs: pad_instrs,
            });
        }
    }
    blocks.push(BlockLoweringWitness {
        block_id,
        region,
        byte_offset: code.len(),
        byte_len: 0,
        instrs: Vec::new(),
    });
    *cur_block_idx = Some(blocks.len() - 1);
}

pub(crate) fn begin_witness_block(
    code: &mut Vec<u8>,
    blocks: &mut Vec<BlockLoweringWitness>,
    cur_block_idx: &mut Option<usize>,
    block_id: usize,
    region: usize,
    pad_bytes: &[u8],
    pad_byte_len: u8,
) {
    if !pad_bytes.is_empty() && !code.len().is_multiple_of(16) {
        let count = (16 - code.len() % 16) / pad_bytes.len();
        let pad_start = code.len();
        let mut pad_instrs = Vec::with_capacity(count);
        for _ in 0..count {
            code.extend_from_slice(pad_bytes);
            pad_instrs.push(MachineInstr {
                op: MachineOp::NopMarker,
                source_node: None,
                byte_len: pad_byte_len,
            });
        }
        let added = count * pad_bytes.len();
        if let Some(prev) = blocks.last_mut() {
            prev.byte_len += added;
            prev.instrs.extend(pad_instrs);
        } else {
            blocks.push(BlockLoweringWitness {
                block_id: 9000 + blocks.len(),
                region,
                byte_offset: pad_start,
                byte_len: added,
                instrs: pad_instrs,
            });
        }
    }
    blocks.push(BlockLoweringWitness {
        block_id,
        region,
        byte_offset: code.len(),
        byte_len: 0,
        instrs: Vec::new(),
    });
    *cur_block_idx = Some(blocks.len() - 1);
}

pub(crate) fn record_witness_insn(
    code: &mut Vec<u8>,
    blocks: &mut [BlockLoweringWitness],
    cur_block_idx: Option<usize>,
    insns: &mut usize,
    bytes: &[u8],
    op: MachineOp,
    source_node: Option<NodeId>,
) {
    code.extend_from_slice(bytes);
    *insns += 1;
    if let Some(bi) = cur_block_idx {
        let b = &mut blocks[bi];
        b.byte_len += bytes.len();
        b.instrs.push(MachineInstr {
            op,
            source_node,
            byte_len: bytes.len() as u8,
        });
    }
}

pub(crate) fn buf_hw_reg_common(
    lf: &LoweredFunction,
    buf: u8,
    map_fn: fn(PhysReg) -> u8,
    arch: &str,
) -> Result<u8, DangerSignal> {
    lf.reg_map
        .buf_regs
        .get(&buf)
        .map(|&r| map_fn(r))
        .ok_or_else(|| mal_bin(format!("missing {arch} buf_reg for buf {buf}")))
}

pub(crate) struct BuiltElfObject {
    pub(crate) kernel_sym: String,
    pub(crate) code_bytes: Vec<u8>,
    pub(crate) elf_bytes: Vec<u8>,
    pub(crate) witness: EquivWitness,
}

type LowerObjectFn<T> =
    fn(&LoweredFunction) -> Result<(Vec<u8>, Vec<BlockLoweringWitness>, T), DangerSignal>;

type LowerObjectWithPoolFn<T> =
    fn(&LoweredFunction) -> Result<(Vec<u8>, Vec<BlockLoweringWitness>, usize, T), DangerSignal>;

fn kernel_symbol_name(raw_name: &str) -> String {
    if (raw_name.starts_with("__zero_kernel_") || raw_name.starts_with("__zero_wrap_"))
        && raw_name.len() <= 128
        && raw_name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        raw_name.to_owned()
    } else {
        format!("zero_{raw_name}")
    }
}

fn assemble_elf_object<T>(
    lf: &LoweredFunction,
    e_machine: u16,
    code_bytes: Vec<u8>,
    blocks: Vec<BlockLoweringWitness>,
    const_pool_len: usize,
    extra: T,
) -> Result<(BuiltElfObject, T), DangerSignal> {
    let code_len = code_bytes
        .len()
        .checked_sub(const_pool_len)
        .ok_or_else(|| mal_bin("const_pool_len exceeds code_bytes length"))?;
    let kernel_sym = kernel_symbol_name(&lf.name);
    let syms = [ElfSymbol {
        name: kernel_sym.clone(),
        offset: 0,
        size: code_len as u64,
    }];
    let elf_bytes = emit_elf64_object(e_machine, &code_bytes, &syms, &[])?;
    let code_offset = find_text_offset_in_elf(&elf_bytes)?;
    let witness = EquivWitness {
        profile: lf.profile,
        reg_map: lf.reg_map.clone(),
        blocks,
        layout: BinaryLayout {
            format: BinaryFormat::Elf64Rel,
            entry_offset: 0,
            code_offset,
            code_len,
            const_pool_len,
            stack_nx: true,
            wx_enforced: true,
        },
        bytes: elf_bytes.clone(),
    };
    Ok((
        BuiltElfObject {
            kernel_sym,
            code_bytes,
            elf_bytes,
            witness,
        },
        extra,
    ))
}

pub(crate) fn compile_elf_object<T>(
    lf: &LoweredFunction,
    e_machine: u16,
    lower: LowerObjectFn<T>,
) -> Result<(BuiltElfObject, T), DangerSignal> {
    let (code_bytes, blocks, extra) = lower(lf)?;
    assemble_elf_object(lf, e_machine, code_bytes, blocks, 0, extra)
}

pub(crate) fn compile_elf_object_with_pool<T>(
    lf: &LoweredFunction,
    e_machine: u16,
    lower: LowerObjectWithPoolFn<T>,
) -> Result<(BuiltElfObject, T), DangerSignal> {
    let (code_bytes, blocks, const_pool_len, extra) = lower(lf)?;
    assemble_elf_object(lf, e_machine, code_bytes, blocks, const_pool_len, extra)
}
