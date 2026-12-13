mod binary;
mod def_init;
pub mod host_call;
mod reg_alloc;
mod scratch_bounds;
mod scratch_frame {
    include!("scratch_frame.rs");
    use crate::ir as zero_ir;
}
mod vex;
pub use vex::check_vex_basis_probe;
mod vex_alu;
mod vex_basis_gen;
mod vex_group;
mod vex_mem;

use crate::ir::{ArchProfile, BinaryFormat, DangerSignal, EquivWitness, NodeId, RvsdgModule};

use binary::{
    check_block_control_flow, check_elf64_exec, check_elf64_rel, check_machine_bytes,
    check_stack_arg_prologue, check_wasm32,
};
use def_init::verify_def_init;
use reg_alloc::check_reg_map;

pub(self) fn fail_bin(detail: impl Into<String>) -> DangerSignal {
    DangerSignal::MalformedBinary {
        detail: detail.into(),
    }
}

pub(self) fn fail_ref(node: NodeId, detail: impl Into<String>) -> DangerSignal {
    DangerSignal::TcbRefinementFailure {
        node,
        detail: detail.into(),
    }
}

/// Verifies `EquivWitness` (`RegMap`, contiguous relative block/entry spans,
/// instruction byte signatures, and `W^X` ELF64 / WASM32 container invariants)
/// against `opt_ir`.
pub fn check_lowering(
    opt_ir: &RvsdgModule,
    equiv: &EquivWitness,
) -> Result<(usize, usize), DangerSignal> {
    opt_ir.validate()?;
    let func = opt_ir
        .functions
        .get(opt_ir.entry)
        .ok_or_else(|| fail_bin("missing entry function in opt_ir"))?;

    if equiv.blocks.is_empty() {
        return Err(fail_bin("EquivWitness contains zero lowered basic blocks"));
    }
    if (equiv.profile == ArchProfile::Wasm32Simd128)
        != (equiv.layout.format == BinaryFormat::Wasm32)
    {
        return Err(fail_bin(format!(
            "profile {:?} incompatible with binary format {:?}",
            equiv.profile, equiv.layout.format
        )));
    }
    let code_start = equiv.layout.code_offset;
    let code_end = code_start
        .checked_add(equiv.layout.code_len)
        .ok_or_else(|| fail_bin("code_offset + code_len overflow"))?;
    let total_end = code_end
        .checked_add(equiv.layout.const_pool_len)
        .ok_or_else(|| fail_bin("code_end + const_pool_len overflow"))?;
    if total_end > equiv.bytes.len() || equiv.layout.code_len == 0 {
        return Err(fail_bin("EquivWitness code span invalid or out of bounds"));
    }

    check_reg_map(func, equiv.profile, &equiv.reg_map, &equiv.blocks)?;
    verify_def_init(func, equiv)?;
    check_stack_arg_prologue(equiv)?;
    scratch_frame::check_scratch_frame(func, equiv)?;
    vex_mem::verify_vex_mem_and_const_pool(func, equiv)?;

    let mut rel_offset = 0usize;
    for blk in &equiv.blocks {
        if blk.byte_offset != rel_offset {
            return Err(fail_bin(format!(
                "block {} relative byte_offset {} != expected {rel_offset}",
                blk.block_id, blk.byte_offset
            )));
        }
        let mut blk_sum = 0usize;
        let mut slices = Vec::with_capacity(blk.instrs.len());
        for instr in &blk.instrs {
            let ilen = usize::from(instr.byte_len);
            let abs_off = code_start
                .checked_add(rel_offset)
                .ok_or_else(|| fail_bin("instruction file offset overflow"))?;
            let abs_end = abs_off
                .checked_add(ilen)
                .ok_or_else(|| fail_bin("instruction file end overflow"))?;
            let slice = equiv
                .bytes
                .get(abs_off..abs_end)
                .ok_or_else(|| fail_bin("instruction bytes extend past buffer"))?;
            check_machine_bytes(equiv.profile, instr, slice)?;
            slices.push(slice);
            rel_offset += ilen;
            blk_sum += ilen;
        }
        check_block_control_flow(equiv.profile, blk, &slices)?;
        if blk_sum != blk.byte_len {
            return Err(fail_bin(format!(
                "block {} byte_len {} != instruction sum {blk_sum}",
                blk.block_id, blk.byte_len
            )));
        }
    }
    if rel_offset != equiv.layout.code_len {
        return Err(fail_bin(format!(
            "unverified trailing bytes in code segment: ended at relative {rel_offset}, expected {}",
            equiv.layout.code_len
        )));
    }

    match equiv.layout.format {
        BinaryFormat::Elf64Exec => check_elf64_exec(equiv)?,
        BinaryFormat::Elf64Rel => check_elf64_rel(equiv)?,
        BinaryFormat::Wasm32 => check_wasm32(equiv)?,
    }

    Ok((equiv.blocks.len(), equiv.layout.code_len))
}
