//! `ELF64` `ET_REL` object emitter for 512-bit EVEX AVX-512 lowered functions.

use crate::asm::backend_common::{compile_elf_object, mal_bin};
use crate::asm::isle::{LoweredFunction, LoweredInstr, LoweredOp, SelectedClass};
use crate::ir::{
    BlockLoweringWitness, DangerSignal, ElemTy, MachineOp, MachineOperand, NodeId, PhysReg,
    RegClass,
};

use super::super::EM_X86_64;
use super::super::encode::{RAX, RDX, X86Builder, collect_callee_saved, map_gpr, map_vec};
use super::super::exec::CompiledX86;
use super::super::hot_cold::partition_hot_cold_blocks;
use super::encode::{
    EvexMem, encode_evex_mem_op, encode_evex_vfmadd231ps, encode_evex_vmovups_rr,
    encode_evex_vxorps, encode_vzeroupper,
};

const fn lanes_to_ll(lanes: u8) -> u8 {
    if lanes >= 16 {
        2
    } else if lanes >= 8 {
        1
    } else {
        0
    }
}

fn emit_evex_mem_access(
    b: &mut X86Builder,
    lf: &LoweredFunction,
    vreg: PhysReg,
    mem_ref: (u8, Option<PhysReg>, i32, ElemTy),
    spec: [u8; 4],
    wop: MachineOp,
    sn: Option<NodeId>,
) -> Result<(), DangerSignal> {
    let (buf, idx, disp, elem_ty) = mem_ref;
    let (base, sc) = b.resolve_buf_base_and_scale(lf, buf, elem_ty)?;
    let mem = EvexMem {
        base,
        index: idx.map(|ir| (map_gpr(ir), sc)),
        disp,
    };
    b.used_avx512 = true;
    b.emit_raw_insn(
        &encode_evex_mem_op(map_vec(vreg, 32), mem, spec, true),
        wop,
        sn,
    );
    Ok(())
}

fn emit_evex_instr(
    b: &mut X86Builder,
    lf: &LoweredFunction,
    instr: &LoweredInstr,
    callee_used: &[u8],
) -> Result<(), DangerSignal> {
    let (sn, wop) = (instr.source_node, instr.witness_op.clone());
    match &instr.op {
        LoweredOp::Mov { dst, src } if dst.class == RegClass::Gpr => match *src {
            MachineOperand::Reg(s) => b.emit_mov_rr(map_gpr(*dst), map_gpr(s), wop, sn),
            MachineOperand::Imm(c) => b.emit_mov_imm64(map_gpr(*dst), c, wop, sn),
            MachineOperand::Mem { .. } | MachineOperand::StackSlot(_) => {}
        },
        LoweredOp::Alu {
            kind,
            dst,
            lhs,
            rhs,
            elem_ty,
        } if dst.class == RegClass::Gpr => {
            b.emit_scalar_alu(*kind, *dst, *lhs, *rhs, *elem_ty, wop, sn);
        }
        LoweredOp::CmpBranch {
            kind,
            lhs,
            rhs,
            invert,
            target_block,
        } => {
            b.emit_cmp_branch(*kind, *lhs, *rhs, *invert, *target_block, sn);
        }
        LoweredOp::Jump { target_block } => b.emit_jmp_rel32(*target_block, wop, sn),
        LoweredOp::Prefetch {
            buf,
            idx,
            disp,
            elem_ty,
        } => {
            b.emit_prefetch(lf, *buf, *idx, *disp, *elem_ty, wop, sn)?;
        }
        LoweredOp::Load {
            dst,
            buf,
            idx,
            disp,
            elem_ty,
            vec_lanes,
        } if dst.class == RegClass::Vec => {
            let spec = if *vec_lanes <= 1 {
                [1, 2, 0x10, 0]
            } else {
                [1, 0, 0x10, lanes_to_ll(*vec_lanes)]
            };
            emit_evex_mem_access(b, lf, *dst, (*buf, *idx, *disp, *elem_ty), spec, wop, sn)?;
        }
        LoweredOp::Store {
            buf,
            idx,
            disp,
            src,
            elem_ty,
            vec_lanes,
        } if src.class == RegClass::Vec => {
            let spec = if *vec_lanes <= 1 {
                [1, 2, 0x11, 0]
            } else {
                [1, 0, 0x11, lanes_to_ll(*vec_lanes)]
            };
            emit_evex_mem_access(b, lf, *src, (*buf, *idx, *disp, *elem_ty), spec, wop, sn)?;
        }
        LoweredOp::Broadcast {
            dst, src, lanes, ..
        } => {
            let ll = lanes_to_ll(*lanes);
            match *src {
                MachineOperand::Imm(0) => {
                    let vd = map_vec(*dst, 32);
                    b.used_avx512 = true;
                    b.emit_raw_insn(&encode_evex_vxorps(vd, vd, vd, ll), wop, sn);
                }
                MachineOperand::Mem {
                    buf, index, disp, ..
                } => {
                    emit_evex_mem_access(
                        b,
                        lf,
                        *dst,
                        (buf, index, disp, ElemTy::F32),
                        [2, 1, 0x18, ll],
                        wop,
                        sn,
                    )?;
                }
                _ => return Err(mal_bin("unsupported EVEX broadcast operand")),
            }
        }
        LoweredOp::Fma {
            dst,
            a,
            b: b_reg,
            c,
        } => {
            let (vd, va, vb, vc) = (
                map_vec(*dst, 32),
                map_vec(*a, 32),
                map_vec(*b_reg, 32),
                map_vec(*c, 32),
            );
            let ll = match instr.class {
                SelectedClass::VecF32x16 => 2,
                SelectedClass::VecI32x8 => 1,
                _ => 0,
            };
            b.used_avx512 = true;
            if vd != vc {
                b.raw(&encode_evex_vmovups_rr(vd, vc, ll), &wop, sn);
            }
            b.emit_raw_insn(&encode_evex_vfmadd231ps(vd, va, vb, ll), wop, sn);
        }
        LoweredOp::VZeroUpper => {
            b.emit_raw_insn(&encode_vzeroupper(), wop, sn);
            b.used_ymm = false;
        }
        LoweredOp::Ret { vals } => {
            if vals.len() >= 2 {
                b.emit_mov_rr(RAX, map_gpr(vals[0]), MachineOp::NopMarker, None);
                b.emit_mov_rr(RDX, map_gpr(vals[1]), MachineOp::NopMarker, None);
            } else if let Some(&v0) = vals.first()
                && v0.class == RegClass::Gpr
            {
                b.emit_mov_rr(RAX, map_gpr(v0), MachineOp::NopMarker, None);
            }
            if b.used_avx512 {
                b.used_ymm = true;
            }
            if X86Builder::uses_aligned_scratch_frame(lf) {
                b.emit_aligned_scratch_epilogue(lf, callee_used);
            } else {
                if b.used_ymm {
                    b.noop(&encode_vzeroupper());
                }
                for &cs in callee_used.iter().rev() {
                    b.emit_pop(cs);
                }
            }
            b.emit_raw_insn(&[0xC3], wop, sn);
        }
        other => {
            return Err(mal_bin(format!(
                "unsupported LoweredOp in EVEX kernel emitter: {other:?}"
            )));
        }
    }
    Ok(())
}

fn lower_evex_body(
    lf: &LoweredFunction,
) -> Result<(Vec<u8>, Vec<BlockLoweringWitness>, (usize, bool)), DangerSignal> {
    let mut b = X86Builder::new(32);
    let has_stack_args = lf.reg_map.buf_regs.len() + lf.scalar_param_regs.len() > 6;
    let callee_used = collect_callee_saved(lf, has_stack_args);
    if lf.blocks.iter().any(|blk| {
        blk.instrs.iter().any(|i| match &i.op {
            LoweredOp::Load { dst, .. } => dst.class == RegClass::Vec,
            LoweredOp::Store { src, .. } => src.class == RegClass::Vec,
            LoweredOp::Broadcast { .. } | LoweredOp::Fma { .. } => true,
            _ => false,
        })
    }) {
        b.used_avx512 = true;
        b.used_ymm = true;
    }
    let seg = partition_hot_cold_blocks(lf);
    let max_blk_id = seg.blocks.iter().map(|b| b.id).max().unwrap_or(0);
    let mut block_offsets = vec![None; max_blk_id + 1];
    b.blocks.reserve(seg.blocks.len());
    for (idx, block) in seg.blocks.iter().enumerate() {
        let suppress_align = X86Builder::uses_aligned_scratch_frame(lf)
            && b.blocks.last().is_some_and(|prev| {
                prev.instrs
                    .iter()
                    .any(|i| matches!(i.op, MachineOp::CmpBranch { .. }))
            });
        b.begin_block(
            block.id,
            block.region,
            block.align16 && !suppress_align,
            block.is_loop_header && !suppress_align,
        );
        block_offsets[block.id] = Some(b.code.len());
        if idx == 0 {
            if X86Builder::uses_aligned_scratch_frame(lf) {
                b.emit_aligned_scratch_prologue(lf, &callee_used)?;
            } else {
                for &cs in &callee_used {
                    b.emit_push(cs);
                }
            }
            b.emit_abi_arg_setup(lf);
        }
        for (ii, instr) in block.instrs.iter().enumerate() {
            if idx + 1 < seg.blocks.len()
                && ii + 1 == block.instrs.len()
                && matches!(instr.op, LoweredOp::Jump { target_block } if seg.blocks[idx + 1].id == target_block)
            {
                continue;
            }
            emit_evex_instr(&mut b, lf, instr, &callee_used)?;
        }
    }
    b.patch_branches(&block_offsets)?;
    Ok((b.code, b.blocks, (b.insns, b.used_avx512)))
}

pub fn compile_evex_object(lf: &LoweredFunction) -> Result<CompiledX86, DangerSignal> {
    let (obj, (direct_insns, uses_avx512)) = compile_elf_object(lf, EM_X86_64, lower_evex_body)?;
    Ok(CompiledX86::from_built(obj, direct_insns, uses_avx512))
}
