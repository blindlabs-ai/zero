//! Scalar GPR lowering, System V ABI setup, and instruction dispatch for `X86Builder`.

use crate::asm::isle::{
    LoweredBlock, LoweredFunction, LoweredInstr, LoweredOp, SelectedClass, UnaryKind,
};
use crate::ir::{
    AluKind, ArchProfile, DangerSignal, ElemTy, MachineOp, MachineOperand, NodeId, RegClass,
};

use super::encode::{
    EncodedInsn, R11, RBP, RSP, X86Builder, collect_callee_saved, count_abi_args, map_gpr, map_vec,
    modrm, rex_byte, vec_vex_l,
};
use super::hot_cold::{X86HotColdLayout, partition_hot_cold_blocks};

pub fn block_is_xmm16_only(blk: &LoweredBlock) -> bool {
    let mut has_u8_16 = false;
    for instr in &blk.instrs {
        match &instr.op {
            LoweredOp::Load {
                vec_lanes, elem_ty, ..
            } => {
                if *vec_lanes == 16
                    && matches!(elem_ty, ElemTy::U8 | ElemTy::I8)
                    && instr.class == SelectedClass::VecU8x32
                {
                    has_u8_16 = true;
                } else if *vec_lanes > 16
                    || usize::from(*vec_lanes) * usize::from(elem_ty.bytes()) > 16
                {
                    return false;
                }
            }
            LoweredOp::Store {
                vec_lanes, elem_ty, ..
            } => {
                if *vec_lanes > 16 || usize::from(*vec_lanes) * usize::from(elem_ty.bytes()) > 16 {
                    return false;
                }
            }
            LoweredOp::Broadcast { lanes, elem_ty, .. } => {
                if *lanes > 16 || usize::from(*lanes) * usize::from(elem_ty.bits()) > 128 {
                    return false;
                }
            }
            LoweredOp::Shuffle { mask, .. } => {
                if !matches!(mask[1], 0x0E | 0xA0 | 0xB0)
                    || (matches!(mask[1], 0xA0 | 0xB0) && (mask[2] & 1) == 1)
                {
                    return false;
                }
            }
            LoweredOp::SimdConstMask { lanes, .. } => {
                if *lanes > 16 {
                    return false;
                }
            }
            LoweredOp::Alu {
                kind: AluKind::Ushr,
                elem_ty: ElemTy::U16,
                ..
            } if instr.class == SelectedClass::VecI16x16 => {}
            LoweredOp::Alu { .. }
            | LoweredOp::Unary { .. }
            | LoweredOp::Cmp { .. }
            | LoweredOp::Select { .. }
            | LoweredOp::Mov { .. }
                if matches!(
                    instr.class,
                    SelectedClass::Scalar32 | SelectedClass::Scalar64 | SelectedClass::VecU8x32
                ) => {}
            LoweredOp::SliceLen { .. }
            | LoweredOp::Cast { .. }
            | LoweredOp::Prefetch { .. }
            | LoweredOp::TrapIf { .. }
            | LoweredOp::BranchIf { .. }
            | LoweredOp::CmpBranch { .. }
            | LoweredOp::Jump { .. }
            | LoweredOp::Ret { .. } => {}
            _ => return false,
        }
    }
    has_u8_16
}

fn fn_has_vex3_insn(lf: &LoweredFunction) -> bool {
    lf.blocks.iter().any(|b| {
        b.instrs.iter().any(|ins| match &ins.op {
            LoweredOp::Select { dst, .. }
            | LoweredOp::Unary {
                op: UnaryKind::Abs,
                dst,
                ..
            } if dst.class == RegClass::Vec => true,
            LoweredOp::LoadExtend { .. }
            | LoweredOp::SimdHReduceSum { .. }
            | LoweredOp::SimdMulI64Lo32 { .. }
            | LoweredOp::Fma { .. } => true,
            LoweredOp::Shuffle { mask, lanes, .. } => {
                matches!(mask[1], 0x0E | 0xB0 | 0xC0 | 0xD0 | 0xF0 | 0xF1)
                    || (!matches!(mask[1], 0xA0 | 0xE0) && *lanes <= 4)
            }
            LoweredOp::Broadcast { src, .. } => !matches!(src, MachineOperand::Imm(0)),
            LoweredOp::Mov {
                dst,
                src: MachineOperand::Reg(s),
            } => {
                dst.class == RegClass::Gpr
                    && s.class == RegClass::Vec
                    && !matches!(
                        ins.class,
                        SelectedClass::VecI32x8
                            | SelectedClass::Scalar32
                            | SelectedClass::VecI64x4
                            | SelectedClass::Scalar64
                    )
            }
            LoweredOp::Alu { kind, dst, rhs, .. } if dst.class == RegClass::Vec => {
                (matches!(kind, AluKind::And | AluKind::Or | AluKind::Xor)
                    && matches!(rhs, MachineOperand::Imm(c) if *c != 0 && *c != -1))
                    || (*kind == AluKind::Mul && ins.class == SelectedClass::VecI32x8)
                    || (matches!(kind, AluKind::Min | AluKind::Max)
                        && matches!(ins.class, SelectedClass::VecI32x8 | SelectedClass::VecI64x4))
            }
            _ => false,
        })
    })
}

fn update_u8_gprs(u8_gprs: &mut [bool; 16], op: &LoweredOp) {
    match op {
        LoweredOp::Mov { dst, src } if dst.class == RegClass::Gpr => {
            let d = usize::from(map_gpr(*dst));
            u8_gprs[d] = match *src {
                MachineOperand::Reg(s) if s.class == RegClass::Gpr => {
                    u8_gprs[usize::from(map_gpr(s))]
                }
                MachineOperand::Imm(c) => (0..=255).contains(&c),
                _ => false,
            };
        }
        LoweredOp::Load { dst, elem_ty, .. } if dst.class == RegClass::Gpr => {
            u8_gprs[usize::from(map_gpr(*dst))] = *elem_ty == ElemTy::U8;
        }
        LoweredOp::Alu { dst, elem_ty, .. } if dst.class == RegClass::Gpr => {
            u8_gprs[usize::from(map_gpr(*dst))] = *elem_ty == ElemTy::U8;
            u8_gprs[usize::from(R11)] = false;
        }
        LoweredOp::Cast { dst, to, .. } if dst.class == RegClass::Gpr => {
            u8_gprs[usize::from(map_gpr(*dst))] = *to == ElemTy::U8;
        }
        LoweredOp::SliceLen { dst, .. }
        | LoweredOp::Unary { dst, .. }
        | LoweredOp::Cmp { dst, .. }
        | LoweredOp::Select { dst, .. }
        | LoweredOp::BarrettDiv { dst, .. }
        | LoweredOp::MersenneRem { dst, .. }
        | LoweredOp::SpillLoad { dst, .. }
        | LoweredOp::SimdHReduceSum { dst, .. }
        | LoweredOp::BranchlessLsbXor { dst, .. }
            if dst.class == RegClass::Gpr =>
        {
            u8_gprs[usize::from(map_gpr(*dst))] = false;
            u8_gprs[usize::from(R11)] = false;
        }
        LoweredOp::HostBarrier { .. } => *u8_gprs = [false; 16],
        LoweredOp::TrapIf { .. } | LoweredOp::Ret { .. } => {
            u8_gprs[usize::from(R11)] = false;
        }
        _ => {}
    }
}

impl X86Builder {
    pub(super) fn lower_function_body_with_layout(
        &mut self,
        lf: &LoweredFunction,
        emit_prologue_epilogue: bool,
    ) -> Result<X86HotColdLayout, DangerSignal> {
        let has_stack_args = count_abi_args(lf) > 6;
        let callee_used = collect_callee_saved(lf, has_stack_args);
        self.allow_vex2_mem = lf.profile != ArchProfile::X86_64Avx512 && fn_has_vex3_insn(lf);
        let seg = partition_hot_cold_blocks(lf);
        let max_blk_id = seg.blocks.iter().map(|b| b.id).max().unwrap_or(0);
        let mut block_offsets = vec![None; max_blk_id + 1];
        self.blocks.reserve(seg.blocks.len());
        self.jcc_patches.reserve(seg.blocks.len());
        self.code.reserve(seg.blocks.len() * 16);
        let mut hot_code_bytes = None;
        for (idx, block) in seg.blocks.iter().enumerate() {
            if seg.first_cold_idx == Some(idx) {
                hot_code_bytes = Some(self.code.len());
            }
            let suppress_align = Self::uses_aligned_scratch_frame(lf)
                && self.blocks.last().is_some_and(|prev| {
                    prev.instrs
                        .iter()
                        .any(|i| matches!(i.op, MachineOp::CmpBranch { .. }))
                });
            self.begin_block(
                block.id,
                block.region,
                block.align16 && !suppress_align,
                block.is_loop_header && !suppress_align,
            );
            block_offsets[block.id] = Some(self.code.len());
            if idx == 0 && emit_prologue_epilogue {
                if Self::uses_aligned_scratch_frame(lf) {
                    self.emit_aligned_scratch_prologue(lf, &callee_used)?;
                } else {
                    if has_stack_args {
                        self.emit_push(RBP);
                        self.emit_mov_rr(RBP, RSP, MachineOp::NopMarker, None);
                    }
                    for &cs in &callee_used {
                        self.emit_push(cs);
                    }
                    self.alu_rsp(true, lf.reg_map.frame_bytes);
                }
                self.emit_abi_arg_setup(lf);
            }
            let force_l0 = block_is_xmm16_only(block);
            let mut u8_gprs = [false; 16];
            for (ii, instr) in block.instrs.iter().enumerate() {
                if idx + 1 < seg.blocks.len()
                    && ii + 1 == block.instrs.len()
                    && matches!(instr.op, LoweredOp::Jump { target_block } if seg.blocks[idx + 1].id == target_block)
                {
                    continue;
                }
                self.emit_lowered_op(
                    lf,
                    instr,
                    force_l0,
                    &callee_used,
                    emit_prologue_epilogue,
                    has_stack_args,
                    &mut u8_gprs,
                )?;
            }
        }
        self.patch_branches(&block_offsets)?;
        let total_code_bytes = self.code.len();
        let hot_bytes = hot_code_bytes.unwrap_or(total_code_bytes);
        let first_cold_offset = seg
            .first_cold_idx
            .and_then(|pos| self.blocks.get(pos).map(|b| b.byte_offset))
            .unwrap_or(total_code_bytes);
        debug_assert_eq!(first_cold_offset, hot_bytes);
        Ok(X86HotColdLayout {
            hot_code_bytes: hot_bytes,
            cold_code_bytes: total_code_bytes - hot_bytes,
            total_code_bytes,
            first_cold_offset,
        })
    }

    pub(super) fn buf_hw_reg(&self, lf: &LoweredFunction, buf: u8) -> Result<u8, DangerSignal> {
        crate::asm::backend_common::buf_hw_reg_common(lf, buf, map_gpr, "x86_64")
    }

    fn emit_spill_slot(
        &mut self,
        opc: u8,
        reg: u8,
        slot: u16,
        wop: &MachineOp,
        sn: Option<NodeId>,
    ) {
        let disp = i32::from(slot) * 8;
        let rex = rex_byte(true, reg, 0, RSP);
        if disp <= 127 {
            self.raw(&[rex, opc, modrm(1, reg, RSP), 0x24, disp as u8], wop, sn);
        } else {
            let b = disp.to_le_bytes();
            self.raw(
                &[rex, opc, modrm(2, reg, RSP), 0x24, b[0], b[1], b[2], b[3]],
                wop,
                sn,
            );
        }
    }

    fn emit_lowered_op(
        &mut self,
        lf: &LoweredFunction,
        instr: &LoweredInstr,
        force_l0: bool,
        callee_used: &[u8],
        emit_epilogue: bool,
        has_stack_args: bool,
        u8_gprs: &mut [bool; 16],
    ) -> Result<(), DangerSignal> {
        let (sn, wop) = (instr.source_node, instr.witness_op.clone());
        let vex_l = |cls| if force_l0 { 0 } else { vec_vex_l(lf, cls) };
        match &instr.op {
            LoweredOp::Mov { dst, src } if dst.class == RegClass::Gpr => {
                let d = map_gpr(*dst);
                match *src {
                    MachineOperand::Reg(s) if s.class == RegClass::Vec => {
                        let vs = map_vec(s, self.max_vecs);
                        match instr.class {
                            SelectedClass::VecI32x8 | SelectedClass::Scalar32 => {
                                self.emit_vex_rrr(1, 1, 0, 0, 0x7E, vs, 0, d, wop, sn);
                            }
                            SelectedClass::VecI64x4 | SelectedClass::Scalar64 => {
                                self.emit_vex_rrr(1, 1, 0, 1, 0x7E, vs, 0, d, wop, sn);
                            }
                            _ => self.emit_vpmovmskb(vex_l(instr.class), d, vs, wop, sn),
                        }
                    }
                    MachineOperand::Reg(s) => self.emit_mov_rr(d, map_gpr(s), wop, sn),
                    MachineOperand::Imm(c) => self.emit_mov_imm64(d, c, wop, sn),
                    _ => {}
                }
            }
            LoweredOp::Mov { dst, src } if dst.class == RegClass::Vec => {
                self.emit_vec_mov(instr.class, *dst, *src, wop, sn);
            }
            LoweredOp::Mov { .. } => {}
            LoweredOp::SliceLen { dst, buf } => {
                let d = map_gpr(*dst);
                if let Some(lanes) = crate::asm::backend_common::slice_len_imm(lf, *buf, &wop) {
                    let imm_wop = MachineOp::Mov {
                        dst: *dst,
                        src: MachineOperand::Imm(lanes),
                    };
                    self.emit_mov_imm64(d, lanes, imm_wop, sn);
                } else if let Some(&len_reg) = lf.reg_map.buf_len_regs.get(buf) {
                    let lr = map_gpr(len_reg);
                    if d != lr {
                        let mov_wop = MachineOp::Mov {
                            dst: *dst,
                            src: MachineOperand::Reg(len_reg),
                        };
                        self.emit_mov_rr(d, lr, mov_wop, sn);
                    }
                } else {
                    return Err(crate::asm::backend_common::mal_bin(format!(
                        "missing RegMap::buf_len_regs entry for dynamic SliceLen buf {buf}"
                    )));
                }
            }
            LoweredOp::Load {
                dst,
                buf,
                idx,
                disp,
                elem_ty,
                vec_lanes,
            } => {
                let (br, sc) = self.resolve_buf_base_and_scale(lf, *buf, *elem_ty)?;
                let mem = (br, idx.map(|ir| (map_gpr(ir), sc)), *disp);
                if dst.class == RegClass::Vec {
                    let vd = map_vec(*dst, self.max_vecs);
                    let total = usize::from(*vec_lanes) * usize::from(elem_ty.bytes());
                    if matches!(instr.class, SelectedClass::VecF32x16)
                        || (*elem_ty == ElemTy::F32 && matches!(total, 4 | 16 | 32))
                        || (*elem_ty == ElemTy::F64 && matches!(total, 8 | 16 | 32))
                        || total == 4
                    {
                        self.emit_fp_vec_mem(
                            0x10,
                            vd,
                            mem,
                            (instr.class, lf.profile, *elem_ty, total),
                            wop,
                            sn,
                        );
                    } else {
                        let (l, opc) = match total {
                            8 => (0, 0x7E),
                            16 => (0, 0x6F),
                            _ => (1, 0x6F),
                        };
                        self.emit_vex_mem([1, 2, l, 0], opc, vd, mem, wop, sn);
                    }
                } else {
                    let (opc, w): (&[u8], bool) = match elem_ty {
                        ElemTy::U8 => (&[0x0F, 0xB6], false),
                        ElemTy::I8 => (&[0x0F, 0xBE], true),
                        ElemTy::U16 => (&[0x0F, 0xB7], false),
                        ElemTy::I16 => (&[0x0F, 0xBF], true),
                        ElemTy::U32 => (&[0x8B], false),
                        ElemTy::I32 => (&[0x63], true),
                        _ => (&[0x8B], true),
                    };
                    let bytes = Self::encode_mem(&[], opc, map_gpr(*dst), mem.0, mem.1, mem.2, w);
                    self.emit_raw_insn(&bytes, wop, sn);
                }
            }
            LoweredOp::LoadExtend {
                dst,
                buf,
                idx,
                disp,
                src_ty,
                dst_ty,
                lanes,
            } => {
                self.emit_load_extend(
                    lf, *dst, *buf, *idx, *disp, *src_ty, *dst_ty, *lanes, wop, sn,
                )?;
            }
            LoweredOp::Store {
                buf,
                idx,
                disp,
                src,
                elem_ty,
                vec_lanes,
            } => {
                let (br, sc) = self.resolve_buf_base_and_scale(lf, *buf, *elem_ty)?;
                let mem = (br, idx.map(|ir| (map_gpr(ir), sc)), *disp);
                if src.class == RegClass::Vec {
                    let vs = map_vec(*src, self.max_vecs);
                    let total = usize::from(*vec_lanes) * usize::from(elem_ty.bytes());
                    if matches!(instr.class, SelectedClass::VecF32x16)
                        || (*elem_ty == ElemTy::F32 && matches!(total, 4 | 16 | 32))
                        || (*elem_ty == ElemTy::F64 && matches!(total, 8 | 16 | 32))
                        || total == 4
                    {
                        self.emit_fp_vec_mem(
                            0x11,
                            vs,
                            mem,
                            (instr.class, lf.profile, *elem_ty, total),
                            wop,
                            sn,
                        );
                    } else {
                        let (pp, l, opc) = match total {
                            8 => (1, 0, 0xD6),
                            16 => (2, 0, 0x7F),
                            _ => (2, 1, 0x7F),
                        };
                        self.emit_vex_mem([1, pp, l, 0], opc, vs, mem, wop, sn);
                    }
                } else {
                    let s = map_gpr(*src);
                    let bytes = match elem_ty {
                        ElemTy::U8 | ElemTy::I8 | ElemTy::Bool => {
                            let mut out = EncodedInsn::new();
                            if s >= 8 || br >= 8 || mem.1.is_some_and(|(i, _)| i >= 8) {
                                out.push(rex_byte(false, s, mem.1.map_or(0, |(i, _)| i), br));
                            } else if s >= 4 {
                                out.push(0x40);
                            }
                            let rest = Self::encode_mem(&[], &[0x88], s, br, mem.1, *disp, false);
                            let skip = usize::from(!out.is_empty() && rest[0] & 0xF0 == 0x40);
                            out.extend(&rest[skip..]);
                            out
                        }
                        ElemTy::U16 | ElemTy::I16 => {
                            let mut out = EncodedInsn::new();
                            out.push(0x66);
                            out.extend(&Self::encode_mem(&[], &[0x89], s, br, mem.1, *disp, false));
                            out
                        }
                        ElemTy::U32 | ElemTy::I32 | ElemTy::F32 => {
                            Self::encode_mem(&[], &[0x89], s, br, mem.1, *disp, false)
                        }
                        _ => Self::encode_mem(&[], &[0x89], s, br, mem.1, *disp, true),
                    };
                    self.emit_raw_insn(&bytes, wop, sn);
                }
            }
            LoweredOp::StorePack {
                buf,
                idx,
                disp,
                lhs,
                rhs,
                src_ty,
                dst_ty,
                saturating,
                lanes,
            } => {
                let tys = (*src_ty, *dst_ty, *saturating, *lanes);
                self.emit_store_pack(lf, (*buf, *idx, *disp), (*lhs, *rhs), tys, wop, sn)?;
            }
            LoweredOp::Alu {
                kind,
                dst,
                lhs,
                rhs,
                elem_ty,
            } => {
                if dst.class == RegClass::Vec {
                    self.emit_vec_alu(
                        lf,
                        instr.class,
                        vex_l(instr.class),
                        *kind,
                        *dst,
                        *lhs,
                        *rhs,
                        wop,
                        sn,
                    )?;
                } else {
                    let l_hw = usize::from(map_gpr(*lhs));
                    let elide_u8 = *elem_ty == ElemTy::U8
                        && (matches!(
                            (*kind, *rhs),
                            (AluKind::And, MachineOperand::Imm(c)) if (0..=127).contains(&c)
                        ) || (u8_gprs[l_hw]
                            && (matches!(
                                (*kind, *rhs),
                                (AluKind::Ushr, MachineOperand::Imm(c)) if (0..32).contains(&c)
                            ) || matches!(
                                (*kind, *rhs),
                                (AluKind::And, MachineOperand::Imm(c)) if (0..=255).contains(&c)
                            ) || matches!(
                                (*kind, *rhs),
                                (AluKind::Or, MachineOperand::Imm(c)) if (0..=127).contains(&c)
                            ))));
                    let eff_ty = if elide_u8 { ElemTy::U32 } else { *elem_ty };
                    self.emit_scalar_alu(*kind, *dst, *lhs, *rhs, eff_ty, wop, sn);
                }
            }
            LoweredOp::Unary {
                op,
                dst,
                src,
                elem_ty,
            } => {
                if dst.class == RegClass::Vec {
                    self.emit_vec_unary(instr.class, vex_l(instr.class), *op, *dst, *src, wop, sn);
                } else {
                    self.emit_scalar_unary(*op, *dst, *src, *elem_ty, wop, sn);
                }
            }
            LoweredOp::Cmp {
                kind,
                dst,
                lhs,
                rhs,
                elem_ty,
                ..
            } => {
                if dst.class == RegClass::Vec {
                    self.emit_vec_cmp(
                        lf,
                        instr.class,
                        vex_l(instr.class),
                        *kind,
                        *dst,
                        *lhs,
                        *rhs,
                        wop,
                        sn,
                    )?;
                } else if lhs.class == RegClass::Vec {
                    self.emit_scalar_fp_cmp(*elem_ty, *kind, *dst, *lhs, *rhs, wop, sn);
                } else {
                    self.emit_scalar_cmp(*kind, *dst, *lhs, *rhs, wop, sn);
                }
            }
            LoweredOp::Select {
                dst,
                cond,
                t_val,
                f_val,
                cond_is_mask,
                ..
            } => {
                if dst.class == RegClass::Vec && cond.class == RegClass::Gpr {
                    self.emit_vec_gpr_select(*dst, *cond, *t_val, *f_val, wop, sn);
                } else if dst.class == RegClass::Vec {
                    let l = vex_l(instr.class);
                    let (vd, vc, vt, vf) = (
                        map_vec(*dst, self.max_vecs),
                        map_vec(*cond, self.max_vecs),
                        map_vec(*t_val, self.max_vecs),
                        map_vec(*f_val, self.max_vecs),
                    );
                    let use_blendvps = instr.class == SelectedClass::VecI32x8;
                    if *cond_is_mask {
                        if use_blendvps {
                            self.vblendvps(l, vd, vf, vt, vc, &wop, sn);
                        } else {
                            self.vpblendvb(l, vd, vf, vt, vc, &wop, sn);
                        }
                    } else {
                        let sc = self.max_vecs - 1;
                        self.v66(l, 0xEF, sc, sc, sc, &wop, sn);
                        let (em, eo) = match instr.class {
                            SelectedClass::VecU8x32 => (1, 0x74),
                            SelectedClass::VecI16x16 => (1, 0x75),
                            SelectedClass::VecI32x8 => (1, 0x76),
                            _ => (2, 0x29),
                        };
                        self.emit_vex_rrr(em, 1, l, 0, eo, sc, vc, sc, wop.clone(), sn);
                        if use_blendvps {
                            self.vblendvps(l, vd, vt, vf, sc, &wop, sn);
                        } else {
                            self.vpblendvb(l, vd, vt, vf, sc, &wop, sn);
                        }
                    }
                } else {
                    let (d, c, mut t, f) = (
                        map_gpr(*dst),
                        map_gpr(*cond),
                        map_gpr(*t_val),
                        map_gpr(*f_val),
                    );
                    if d == t && d != f {
                        self.emit_mov_rr(R11, t, wop.clone(), sn);
                        t = R11;
                    }
                    self.op_rr(true, 0x85, c, c, &wop, sn);
                    if d != f {
                        self.emit_mov_rr(d, f, wop.clone(), sn);
                    }
                    self.op_rr2(true, 0x0F, 0x45, d, t, &wop, sn);
                }
            }
            LoweredOp::Cast {
                dst,
                src,
                from,
                to,
                signed,
            } if src.class == RegClass::Vec || dst.class == RegClass::Vec => {
                self.emit_fp_cast(*dst, *src, *from, *to, *signed, wop, sn)?;
            }
            LoweredOp::Cast {
                dst,
                src,
                from,
                to,
                signed,
            } => {
                let is_raw_fp_bitcast = matches!(
                    (from, to, signed),
                    (ElemTy::U32, ElemTy::F32, false)
                        | (ElemTy::U64, ElemTy::F64, false)
                        | (ElemTy::F32, ElemTy::U32, false)
                        | (ElemTy::F64, ElemTy::U64, false)
                ) || from == to;
                if (from.is_float() || to.is_float()) && !is_raw_fp_bitcast {
                    return Err(crate::asm::backend_common::mal_bin(format!(
                        "numeric float Cast {from:?}->{to:?} (signed={signed}) reached GPR emitter"
                    )));
                }
                let (d, s) = (map_gpr(*dst), map_gpr(*src));
                match to {
                    ElemTy::U8 => self.op_rr2(false, 0x0F, 0xB6, d, s, &wop, sn),
                    ElemTy::I8 => self.op_rr2(true, 0x0F, 0xBE, d, s, &wop, sn),
                    ElemTy::U16 => self.op_rr2(false, 0x0F, 0xB7, d, s, &wop, sn),
                    ElemTy::I16 => self.op_rr2(true, 0x0F, 0xBF, d, s, &wop, sn),
                    ElemTy::I32 => self.op_rr(true, 0x63, d, s, &wop, sn),
                    ElemTy::U32 | ElemTy::F32 => self.op_rr(false, 0x89, s, d, &wop, sn),
                    ElemTy::Bool => {
                        self.emit_mov_rr(d, s, wop.clone(), sn);
                        self.emit_normalize_elem_ty(d, *from, wop.clone(), sn);
                        self.emit_normalize_elem_ty(d, ElemTy::Bool, wop, sn);
                    }
                    _ => {
                        self.emit_mov_rr(d, s, wop.clone(), sn);
                        self.emit_normalize_elem_ty(d, *from, wop, sn);
                    }
                }
            }
            LoweredOp::Fma { dst, a, b, c } => {
                self.emit_fp_fma_op(lf, instr.class, *dst, *a, *b, *c, wop, sn);
            }
            LoweredOp::BarrettDiv {
                dst,
                src,
                mul_const,
                shift,
                signed,
                ..
            } => {
                self.emit_barrett_div(*dst, *src, *mul_const, *shift, *signed, wop, sn)?;
            }
            LoweredOp::MersenneRem { dst, src, k } => {
                self.emit_mersenne_rem(lf, instr.class, *dst, *src, *k, wop, sn);
            }
            LoweredOp::Broadcast {
                dst,
                src,
                elem_ty,
                lanes,
            } => {
                let vd = map_vec(*dst, self.max_vecs);
                let l = if instr.class.is_vec() {
                    vex_l(instr.class)
                } else {
                    u8::from(!force_l0 && usize::from(*lanes) * usize::from(elem_ty.bits()) > 128)
                };
                let b_opc = match elem_ty {
                    ElemTy::I8 | ElemTy::U8 => 0x78,
                    ElemTy::I16 | ElemTy::U16 => 0x79,
                    ElemTy::I64 | ElemTy::U64 => 0x59,
                    ElemTy::F32 => 0x18,
                    ElemTy::F64 => 0x19,
                    _ => 0x58,
                };
                let w = u8::from(matches!(elem_ty, ElemTy::I64 | ElemTy::U64 | ElemTy::F64));
                match *src {
                    MachineOperand::Imm(0) => self.v66(l, 0xEF, vd, vd, vd, &wop, sn),
                    MachineOperand::Imm(c) => {
                        self.emit_mov_imm64(R11, c, wop.clone(), sn);
                        self.emit_vex_rrr(1, 1, 0, w, 0x6E, vd, 0, R11, wop.clone(), sn);
                        if l == 1 || *elem_ty != ElemTy::F64 {
                            self.v38(l, b_opc, vd, 0, vd, &wop, sn);
                        }
                    }
                    MachineOperand::Mem {
                        buf, index, disp, ..
                    } => {
                        let (br, sc) = self.resolve_buf_base_and_scale(lf, buf, *elem_ty)?;
                        let mem = (br, index.map(|ir| (map_gpr(ir), sc)), disp);
                        if l == 0 && *elem_ty == ElemTy::F64 {
                            self.emit_vex_mem([1, 3, 0, 0], 0x10, vd, mem, wop, sn);
                        } else {
                            self.emit_vex_mem([2, 1, l, 0], b_opc, vd, mem, wop, sn);
                        }
                    }
                    MachineOperand::Reg(s) => {
                        self.emit_vex_rrr(1, 1, 0, w, 0x6E, vd, 0, map_gpr(s), wop.clone(), sn);
                        if l == 1 || *elem_ty != ElemTy::F64 {
                            self.v38(l, b_opc, vd, 0, vd, &wop, sn);
                        }
                    }
                    MachineOperand::StackSlot(slot) => {
                        self.emit_spill_slot(0x8B, R11, slot, &wop, sn);
                        self.emit_vex_rrr(1, 1, 0, w, 0x6E, vd, 0, R11, wop.clone(), sn);
                        if l == 1 || *elem_ty != ElemTy::F64 {
                            self.v38(l, b_opc, vd, 0, vd, &wop, sn);
                        }
                    }
                }
            }
            LoweredOp::Shuffle {
                dst,
                lhs,
                rhs,
                mask,
                lanes,
            } => {
                let (vd, vl) = (map_vec(*dst, self.max_vecs), map_vec(*lhs, self.max_vecs));
                let is_shuf = matches!(wop, MachineOp::SimdShuffle { .. });
                if is_shuf && mask[1] == 0x0E {
                    let l = vex_l(instr.class);
                    let imm8 = *lanes;
                    if rhs.class == RegClass::Gpr {
                        let br = map_gpr(*rhs);
                        if br == super::encode::RSP || br == super::encode::RBP {
                            return Err(crate::asm::backend_common::mal_bin(
                                "vpblendw forbids RSP/RBP base register",
                            ));
                        }
                        self.emit_vpblendw_mem(l, vd, vl, br, imm8, wop, sn);
                    } else {
                        let vr = map_vec(*rhs, self.max_vecs);
                        self.emit_vex_rri(3, 1, l, 0, 0x0E, vd, vl, vr, imm8, wop, sn);
                    }
                    return Ok(());
                }
                let vr = map_vec(*rhs, self.max_vecs);
                if matches!(wop, MachineOp::SimdPack { .. }) && mask[1] == 0xA0 {
                    self.emit_vpunpck_or_psadbw(mask[2] & 1, mask[0], vd, vl, vr, wop, sn);
                } else if is_shuf && mask[1] == 0xB0 {
                    self.emit_vpshufb(mask[2] & 1, vd, vl, vr, wop, sn);
                } else if is_shuf && mask[1] == 0xC0 {
                    self.emit_vinserti128(vd, vl, vr, mask[0], wop, sn);
                } else if is_shuf && mask[1] == 0xD0 {
                    self.vpermq(vd, vl, mask[0], &wop, sn);
                } else if is_shuf && mask[1] == 0xE0 {
                    self.vpshufd(1, vd, vl, mask[0], &wop, sn);
                } else if is_shuf && mask[1] == 0xF0 {
                    self.emit_vex_rri(3, 1, 1, 0, 0x39, vl, 0, vd, mask[0], wop, sn);
                } else if is_shuf && mask[1] == 0xF1 {
                    self.emit_vex_rri(3, 1, 1, 0, 0x02, vd, vl, vr, mask[0], wop, sn);
                } else if *lanes <= 4 {
                    self.vpermq(vd, vl, 0x1B, &wop, sn);
                } else {
                    self.vpshufd(1, vd, vl, 0x1B, &wop, sn);
                }
            }
            LoweredOp::Prefetch {
                buf,
                idx,
                disp,
                elem_ty,
            } => {
                self.emit_prefetch(lf, *buf, *idx, *disp, *elem_ty, wop, sn)?;
            }
            LoweredOp::TrapIf {
                cond_zero,
                lhs,
                rhs,
                ..
            } => {
                let l = map_gpr(*lhs);
                if *cond_zero {
                    self.op_rr(true, 0x85, l, l, &wop, sn);
                    self.raw(&[0x75, 0x06], &wop, sn);
                } else {
                    match *rhs {
                        MachineOperand::Reg(r) => self.op_rr(true, 0x39, map_gpr(r), l, &wop, sn),
                        MachineOperand::Imm(c) => {
                            self.emit_mov_imm64(R11, c, wop.clone(), sn);
                            self.op_rr(true, 0x39, R11, l, &wop, sn);
                        }
                        _ => {}
                    }
                    self.raw(&[0x72, 0x06], &wop, sn);
                }
                self.raw(&[0x4D, 0x31, 0xDB], &wop, sn);
                self.raw(&[0x41, 0x8B, 0x03], &wop, sn);
            }
            LoweredOp::BranchIf {
                cond,
                invert,
                target_block,
            } => {
                let c = map_gpr(*cond);
                self.op_rr(true, 0x85, c, c, &wop, sn);
                self.emit_jcc_rel32(if *invert { 0x84 } else { 0x85 }, *target_block, wop, sn);
            }
            LoweredOp::CmpBranch {
                kind,
                lhs,
                rhs,
                invert,
                target_block,
            } => {
                if instr.class == SelectedClass::Scalar32
                    && matches!(*kind, crate::ir::CmpKind::Eq | crate::ir::CmpKind::Ne)
                    && let MachineOperand::Reg(r) = *rhs
                {
                    let eff_kind = if *invert { kind.negate() } else { *kind };
                    let cmp_wop = MachineOp::CmpBranch {
                        kind: eff_kind,
                        lhs: *lhs,
                        rhs: *rhs,
                        target_block: *target_block,
                    };
                    self.op_rr(true, 0x85, map_gpr(r), map_gpr(*lhs), &cmp_wop, sn);
                    let jcc = if eff_kind == crate::ir::CmpKind::Eq {
                        0x84
                    } else {
                        0x85
                    };
                    self.emit_jcc_rel32(jcc, *target_block, cmp_wop, sn);
                } else {
                    self.emit_cmp_branch(*kind, *lhs, *rhs, *invert, *target_block, sn);
                }
            }
            LoweredOp::Jump { target_block } => self.emit_jmp_rel32(*target_block, wop, sn),
            LoweredOp::Ret { vals } => {
                self.emit_ret_vals(vals, lf.return_tys.first() == Some(&ElemTy::F64), &wop);
                if emit_epilogue && Self::uses_aligned_scratch_frame(lf) {
                    self.emit_aligned_scratch_epilogue(lf, callee_used);
                } else {
                    if self.used_ymm {
                        self.noop(&[0xC5, 0xF8, 0x77]);
                    }
                    if emit_epilogue {
                        self.alu_rsp(false, lf.reg_map.frame_bytes);
                        for &cs in callee_used.iter().rev() {
                            self.emit_pop(cs);
                        }
                        if has_stack_args {
                            self.emit_pop(RBP);
                        }
                    }
                }
                self.emit_raw_insn(&[0xC3], wop, sn);
            }
            LoweredOp::SpillStore { slot, src, .. } => {
                self.emit_spill_slot(0x89, map_gpr(*src), *slot, &wop, sn)
            }
            LoweredOp::SpillLoad { dst, slot, .. } => {
                self.emit_spill_slot(0x8B, map_gpr(*dst), *slot, &wop, sn)
            }
            LoweredOp::HostBarrier { op_tag, args, dst } => {
                let rsp_aligned_16 = if !emit_epilogue {
                    false
                } else if Self::uses_aligned_scratch_frame(lf) {
                    true
                } else {
                    let pb = 8 * usize::from(has_stack_args)
                        + 8 * callee_used.len()
                        + (lf.reg_map.frame_bytes as usize);
                    (8 + pb).is_multiple_of(16)
                };
                self.emit_host_barrier(*op_tag, args, *dst, rsp_aligned_16, wop, sn)?;
            }
            LoweredOp::SimdHReduceSum {
                dst,
                src,
                tmp,
                tmp2,
                elem_ty,
            } => {
                self.emit_vec_hreduce_sum(*dst, *src, *tmp, *tmp2, *elem_ty, sn);
            }
            LoweredOp::SimdMulI64Lo32 {
                dst,
                lhs,
                rhs,
                both_u32,
            } => {
                self.emit_vec_mul_i64_lo32(
                    vex_l(instr.class),
                    *dst,
                    *lhs,
                    *rhs,
                    *both_u32,
                    wop,
                    sn,
                );
            }
            LoweredOp::BranchlessLsbXor {
                dst,
                src,
                poly,
                elem_ty,
            } => {
                self.emit_branchless_lsb_xor(*dst, *src, *poly, *elem_ty, wop, sn);
            }
            LoweredOp::SimdConstMask {
                kind,
                dst,
                lhs,
                mask,
                lanes,
            } => {
                self.emit_vec_const_mask(*kind, *dst, *lhs, mask, *lanes, wop, sn)?;
            }
            LoweredOp::VZeroUpper => {
                self.emit_raw_insn(&[0xC5, 0xF8, 0x77], wop, sn);
                self.used_ymm = false;
            }
        }
        update_u8_gprs(u8_gprs, &instr.op);
        Ok(())
    }
}
