//! Region-level RVSDG lowering dispatch (`GeneralLowerCtx::lower_region`).

use std::collections::BTreeMap;

use crate::ir::{DangerSignal, ElemTy, MachineOp, NodeId, Op, PhysReg, RegionId};

use super::super::super::lower_regions::ThetaCont;
use super::super::super::patterns::{LoweredInstr, LoweredOp, SelectedClass, UnaryKind, op_to_alu};
use super::super::consts::NARROW_PACK_LANES;
use super::super::types::{FusedBoolBranch, GeneralLowerCtx, class_for_elem};

struct GammaThenCont {
    gamma_node: NodeId,
    then_br: RegionId,
    else_br: RegionId,
    guard_blocks: Vec<usize>,
    proj_regs: Vec<Option<PhysReg>>,
    pred_restores: Vec<(PhysReg, u16)>,
}

struct GammaElseCont {
    gamma_node: NodeId,
    else_br: RegionId,
    proj_regs: Vec<Option<PhysReg>>,
    then_exit: usize,
    pred_restores: Vec<(PhysReg, u16)>,
}

enum RegionCont {
    Return,
    GammaThen(GammaThenCont),
    GammaElse(GammaElseCont),
    ThetaBody(ThetaCont),
}

struct RegionFrame {
    region_id: RegionId,
    node_idx: usize,
    cur_block: usize,
    gamma_fused: BTreeMap<NodeId, FusedBoolBranch>,
    select_fused: BTreeMap<NodeId, (PhysReg, FusedBoolBranch)>,
    lsb_fused: BTreeMap<NodeId, (PhysReg, u32)>,
    cont: RegionCont,
}

impl<'a> GeneralLowerCtx<'a> {
    fn emit_gamma_entry_moves(
        &mut self,
        br: RegionId,
        entry_blk: usize,
        inputs: &[NodeId],
    ) -> Result<(), DangerSignal> {
        let in_pairs = self.collect_arg_pairs(&self.func.regions[br].arguments, inputs, false)?;
        let entry_mask = self.region_live_masks[br].0;
        self.emit_parallel_arg_moves(entry_blk, entry_mask, &in_pairs)
    }

    fn emit_gamma_exit_moves(
        &mut self,
        br: RegionId,
        exit_blk: usize,
        output_tys: &[ElemTy],
        proj_regs: &[Option<PhysReg>],
        gamma_node: NodeId,
    ) -> Result<(), DangerSignal> {
        let exit_mask = self.region_live_masks[br].1;
        let mut out_pairs = Vec::new();
        for (i, &res_id) in self.func.regions[br].results.iter().enumerate() {
            if !output_tys[i].is_mem_token()
                && let Some(dst) = proj_regs[i]
            {
                out_pairs.push((dst, res_id, output_tys[i], Some(gamma_node)));
            }
        }
        self.emit_parallel_arg_moves(exit_blk, exit_mask, &out_pairs)
    }

    fn start_gamma(
        &mut self,
        entry_block: usize,
        gamma_node: NodeId,
        pred: NodeId,
        inputs: &[NodeId],
        branches: &[RegionId],
        output_tys: &[ElemTy],
        fused_branch: Option<FusedBoolBranch>,
    ) -> Result<(usize, GammaThenCont), DangerSignal> {
        let proj_regs = self.find_project_regs(gamma_node, output_tys.len());
        let region_id = self.func.nodes[gamma_node].region;
        let then_br = branches.get(1).copied().unwrap_or(branches[0]);
        let else_br = branches[0];
        let sn = Some(gamma_node);

        let mut guard_blocks = vec![entry_block];
        match fused_branch {
            Some(FusedBoolBranch::Single((kind, lhs, rhs))) => {
                let then_entry = self.new_block(then_br, false, false);
                self.push_ins(
                    entry_block,
                    LoweredInstr::cbr(kind, lhs, rhs, true, usize::MAX, sn),
                );
                self.push_ins(entry_block, LoweredInstr::jmp(then_entry, sn));
            }
            Some(FusedBoolBranch::Dual((k1, l1, r1), (k2, l2, r2))) => {
                let mid = self.new_block(region_id, false, false);
                let then_entry = self.new_block(then_br, false, false);
                guard_blocks.push(mid);
                self.push_ins(
                    entry_block,
                    LoweredInstr::cbr(k1, l1, r1, true, usize::MAX, sn),
                );
                self.push_ins(entry_block, LoweredInstr::jmp(mid, sn));
                self.push_ins(mid, LoweredInstr::cbr(k2, l2, r2, true, usize::MAX, sn));
                self.push_ins(mid, LoweredInstr::jmp(then_entry, sn));
            }
            None => {
                let p_reg = self.ensure_operand_reg(entry_block, pred)?;
                let then_entry = self.new_block(then_br, false, false);
                self.push_ins(
                    entry_block,
                    LoweredInstr::br_if(p_reg, true, usize::MAX, sn),
                );
                self.push_ins(entry_block, LoweredInstr::jmp(then_entry, sn));
            }
        }
        let then_entry = match self.blocks[*guard_blocks.last().expect("guard")]
            .instrs
            .last()
        {
            Some(ins) => match ins.op {
                LoweredOp::Jump { target_block } => target_block,
                _ => unreachable!(),
            },
            None => unreachable!(),
        };
        let pred_restores = std::mem::take(&mut self.pending_stack_restores);
        self.current_op_forbidden_gprs = 0;
        for &(reg, slot) in pred_restores.iter().rev() {
            self.emit_spill_load_opt(then_entry, reg, slot, ElemTy::I64, None);
        }
        self.emit_gamma_entry_moves(then_br, then_entry, inputs)?;
        Ok((
            then_entry,
            GammaThenCont {
                gamma_node,
                then_br,
                else_br,
                guard_blocks,
                proj_regs,
                pred_restores,
            },
        ))
    }

    fn finish_gamma_then(
        &mut self,
        cont: GammaThenCont,
        then_exit: usize,
    ) -> Result<(usize, GammaElseCont), DangerSignal> {
        let func = self.func;
        let Op::Gamma {
            inputs, output_tys, ..
        } = &func.nodes[cont.gamma_node].op
        else {
            unreachable!("GammaThenCont expects Op::Gamma");
        };
        self.emit_gamma_exit_moves(
            cont.then_br,
            then_exit,
            output_tys,
            &cont.proj_regs,
            cont.gamma_node,
        )?;
        let else_entry = self.new_block(cont.else_br, false, false);
        for gb in cont.guard_blocks {
            for ins in &mut self.blocks[gb].instrs {
                let new_op = match ins.op {
                    LoweredOp::CmpBranch {
                        kind,
                        lhs,
                        rhs,
                        invert,
                        target_block: usize::MAX,
                    } => Some(LoweredOp::CmpBranch {
                        kind,
                        lhs,
                        rhs,
                        invert,
                        target_block: else_entry,
                    }),
                    LoweredOp::BranchIf {
                        cond,
                        invert,
                        target_block: usize::MAX,
                    } => Some(LoweredOp::BranchIf {
                        cond,
                        invert,
                        target_block: else_entry,
                    }),
                    _ => None,
                };
                if let Some(op) = new_op {
                    *ins = LoweredInstr::from_op(op, ins.class, ins.source_node);
                }
            }
        }
        for &(reg, slot) in cont.pred_restores.iter().rev() {
            self.emit_spill_load_opt(else_entry, reg, slot, ElemTy::I64, None);
        }
        self.emit_gamma_entry_moves(cont.else_br, else_entry, inputs)?;
        Ok((
            else_entry,
            GammaElseCont {
                gamma_node: cont.gamma_node,
                else_br: cont.else_br,
                proj_regs: cont.proj_regs,
                then_exit,
                pred_restores: cont.pred_restores,
            },
        ))
    }

    fn finish_gamma_else(
        &mut self,
        cont: GammaElseCont,
        else_exit: usize,
    ) -> Result<usize, DangerSignal> {
        let func = self.func;
        let Op::Gamma { output_tys, .. } = &func.nodes[cont.gamma_node].op else {
            unreachable!("GammaElseCont expects Op::Gamma");
        };
        self.emit_gamma_exit_moves(
            cont.else_br,
            else_exit,
            output_tys,
            &cont.proj_regs,
            cont.gamma_node,
        )?;
        let _ = &cont.pred_restores;
        let region_id = func.nodes[cont.gamma_node].region;
        let sn = Some(cont.gamma_node);
        let join_block = self.new_block(region_id, false, false);
        self.push_ins(cont.then_exit, LoweredInstr::jmp(join_block, sn));
        self.push_ins(else_exit, LoweredInstr::jmp(join_block, sn));
        Ok(join_block)
    }
    fn build_region_frame(
        &mut self,
        region_id: RegionId,
        cur_block: usize,
        cont: RegionCont,
    ) -> RegionFrame {
        let region_nodes = self.func.regions[region_id].nodes.clone();
        let (gamma_fused, select_fused) =
            self.collect_fused_gamma_and_select_cmps(region_id, &region_nodes);
        let lsb_fused = self.collect_fused_lsb_xors(region_id, &region_nodes);
        RegionFrame {
            region_id,
            node_idx: 0,
            cur_block,
            gamma_fused,
            select_fused,
            lsb_fused,
            cont,
        }
    }

    pub(in super::super::super) fn lower_region(
        &mut self,
        root_region: RegionId,
        entry_block: usize,
    ) -> Result<usize, DangerSignal> {
        let mut stack = vec![self.build_region_frame(root_region, entry_block, RegionCont::Return)];
        while let Some(mut frame) = stack.pop() {
            let region_id = frame.region_id;
            let len = self.func.regions[region_id].nodes.len();
            if frame.node_idx < len {
                let nid = self.func.regions[region_id].nodes[frame.node_idx];
                frame.node_idx += 1;
                let func = self.func;
                match &func.nodes[nid].op {
                    Op::Gamma {
                        pred,
                        inputs,
                        branches,
                        output_tys,
                    } => {
                        let fused = frame.gamma_fused.get(&nid).copied();
                        let (then_entry, cont) = self.start_gamma(
                            frame.cur_block,
                            nid,
                            *pred,
                            inputs,
                            branches,
                            output_tys,
                            fused,
                        )?;
                        let then_br = branches.get(1).copied().unwrap_or(branches[0]);
                        stack.push(frame);
                        stack.push(self.build_region_frame(
                            then_br,
                            then_entry,
                            RegionCont::GammaThen(cont),
                        ));
                        continue;
                    }
                    Op::Theta { inputs, body, .. } => {
                        let (header_blk, cont) =
                            self.start_theta(frame.cur_block, nid, inputs, *body)?;
                        stack.push(frame);
                        stack.push(self.build_region_frame(
                            *body,
                            header_blk,
                            RegionCont::ThetaBody(cont),
                        ));
                        continue;
                    }
                    _ => {
                        frame.cur_block = self.lower_region_node(
                            region_id,
                            frame.cur_block,
                            nid,
                            &frame.select_fused,
                            &frame.lsb_fused,
                        )?;
                        stack.push(frame);
                        continue;
                    }
                }
            }
            match frame.cont {
                RegionCont::Return => return Ok(frame.cur_block),
                RegionCont::GammaThen(cont) => {
                    let else_br = cont.else_br;
                    let (else_entry, else_cont) = self.finish_gamma_then(cont, frame.cur_block)?;
                    stack.push(self.build_region_frame(
                        else_br,
                        else_entry,
                        RegionCont::GammaElse(else_cont),
                    ));
                }
                RegionCont::GammaElse(cont) => {
                    let join_block = self.finish_gamma_else(cont, frame.cur_block)?;
                    if let Some(parent) = stack.last_mut() {
                        parent.cur_block = join_block;
                    }
                }
                RegionCont::ThetaBody(cont) => {
                    let exit_block = self.finish_theta(cont, frame.cur_block)?;
                    if let Some(parent) = stack.last_mut() {
                        parent.cur_block = exit_block;
                    }
                }
            }
        }
        unreachable!("RegionCont::Return always exits")
    }

    fn lower_region_node(
        &mut self,
        region_id: RegionId,
        mut cur_block: usize,
        nid: NodeId,
        select_fused: &BTreeMap<NodeId, (PhysReg, FusedBoolBranch)>,
        lsb_fused: &BTreeMap<NodeId, (PhysReg, u32)>,
    ) -> Result<usize, DangerSignal> {
        {
            let node = &self.func.nodes[nid];
            let mut class = class_for_elem(node.ty);
            if self.map.peak_vecs > 0
                && !node.ty.is_float()
                && !self.is_spilled(nid)
                && self
                    .map
                    .assignments
                    .get(&nid)
                    .or_else(|| self.project_vals.get(&nid))
                    .is_some_and(|r| r.class == crate::ir::RegClass::Vec)
            {
                class = match node.ty {
                    ElemTy::U32 | ElemTy::I32 => SelectedClass::VecI32x8,
                    ElemTy::U64 | ElemTy::I64 => SelectedClass::VecI64x4,
                    _ => class,
                };
            }
            let is_folded_const = self.const_vals.get(nid).copied().flatten().is_some()
                && !self.map.assignments.contains_key(&nid)
                && !self.is_spilled(nid)
                && (matches!(
                    node.op,
                    Op::SliceLen(_)
                        | Op::Cast { .. }
                        | Op::Cmp(..)
                        | Op::Select { .. }
                        | Op::BitNot(_)
                        | Op::Neg(_)
                        | Op::Popcnt(_)
                        | Op::Tzcnt(_)
                        | Op::Lzcnt(_)
                        | Op::Abs(_)
                ) || op_to_alu(&node.op).is_some());
            if is_folded_const {
                return Ok(cur_block);
            }
            match &node.op {
                Op::RegionArg { .. }
                | Op::ConstInt(_)
                | Op::ConstF32(_)
                | Op::ConstF64(_)
                | Op::MemInit
                | Op::BufPtr(_)
                | Op::Alloc { .. }
                | Op::Free { .. }
                | Op::Init { .. }
                | Op::CheckGen { .. } => {}
                Op::HostEffect { op_tag, args, .. } => {
                    self.lower_host_effect(cur_block, nid, *op_tag, args)?;
                }
                Op::SliceLen(buf) => self.lower_slice_len(cur_block, nid, *buf)?,
                Op::Load { buf, idx, .. } => self.lower_load(cur_block, nid, *buf, *idx, class)?,
                Op::Store { buf, idx, val, .. } => {
                    self.lower_store(cur_block, nid, *buf, *idx, *val)?
                }
                Op::BoundsCheck { idx, len } => {
                    self.lower_bounds_check(cur_block, region_id, nid, *idx, *len)?;
                }
                Op::SafetyAssert { cond, .. } => {
                    self.lower_safety_assert(cur_block, region_id, nid, *cond)?;
                }
                op if op_to_alu(op).is_some() => {
                    self.lower_alu(cur_block, nid, class, lsb_fused.get(&nid).copied())?;
                }
                Op::BitNot(a)
                | Op::Neg(a)
                | Op::Popcnt(a)
                | Op::Tzcnt(a)
                | Op::Lzcnt(a)
                | Op::Abs(a)
                | Op::FSqrt(a) => {
                    let uk = match node.op {
                        Op::BitNot(_) => UnaryKind::BitNot,
                        Op::Neg(_) => UnaryKind::Neg,
                        Op::Popcnt(_) => UnaryKind::Popcnt,
                        Op::Tzcnt(_) => UnaryKind::Tzcnt,
                        Op::Lzcnt(_) => UnaryKind::Lzcnt,
                        Op::Abs(_) => UnaryKind::Abs,
                        _ => UnaryKind::FSqrt,
                    };
                    self.lower_unary(cur_block, nid, *a, uk, class)?;
                }
                Op::Cmp(ck, a, b) => self.lower_cmp(cur_block, nid, *ck, *a, *b, class)?,
                Op::Select { cond, t_val, f_val } => {
                    cur_block = self.lower_select(
                        cur_block,
                        region_id,
                        nid,
                        *cond,
                        *t_val,
                        *f_val,
                        class,
                        select_fused.get(&nid).copied(),
                    )?;
                }
                Op::Cast { val, to, signed } => {
                    self.lower_cast(cur_block, nid, *val, *to, *signed, class)?;
                }
                Op::Fma(a, b, c) => self.lower_fma(cur_block, nid, *a, *b, *c, class)?,
                Op::BarrettDiv {
                    val,
                    divisor: d,
                    mul_const: m,
                    shift: sh,
                    signed: sg,
                } => {
                    let (d, m, sh, sg) = (*d, *m, *sh, *sg);
                    self.lower_fast_div_rem(cur_block, nid, *val, class, |dst, src| {
                        (
                            LoweredOp::BarrettDiv {
                                dst,
                                src,
                                divisor: d,
                                mul_const: m,
                                shift: sh,
                                signed: sg,
                            },
                            MachineOp::BarrettMulShift {
                                dst,
                                src,
                                mul_const: m,
                                shift: sh,
                                signed: sg,
                            },
                        )
                    })?;
                }
                Op::MersenneRem { val, k } => {
                    let k = *k;
                    self.lower_fast_div_rem(cur_block, nid, *val, class, |dst, src| {
                        (
                            LoweredOp::MersenneRem { dst, src, k },
                            MachineOp::MersenneFold { dst, src, k },
                        )
                    })?;
                }
                Op::Broadcast { val, lanes } => {
                    self.lower_broadcast(cur_block, nid, *val, *lanes)?
                }
                Op::Shuffle {
                    lhs,
                    rhs,
                    mask,
                    lanes,
                } => {
                    let (mask, lanes) = (*mask, *lanes);
                    self.lower_binary_vec(
                        cur_block,
                        nid,
                        *lhs,
                        *rhs,
                        SelectedClass::VecU8x32,
                        |dst, lhs, rhs| {
                            (
                                LoweredOp::Shuffle {
                                    dst,
                                    lhs,
                                    rhs,
                                    mask,
                                    lanes,
                                },
                                MachineOp::SimdShuffle {
                                    dst,
                                    lhs,
                                    rhs,
                                    lanes,
                                },
                            )
                        },
                    )?;
                }
                Op::NarrowPack {
                    lhs,
                    rhs,
                    src_ty,
                    dst_ty,
                    saturating,
                } => {
                    let (src_ty, dst_ty, saturating) = (*src_ty, *dst_ty, *saturating);
                    self.lower_binary_vec(
                        cur_block,
                        nid,
                        *lhs,
                        *rhs,
                        SelectedClass::VecI16x16,
                        |dst, vl, vr| {
                            (
                                LoweredOp::StorePack {
                                    buf: 0,
                                    idx: None,
                                    disp: 0,
                                    lhs: vl,
                                    rhs: Some(vr),
                                    src_ty,
                                    dst_ty,
                                    saturating,
                                    lanes: NARROW_PACK_LANES,
                                },
                                MachineOp::SimdPack {
                                    dst,
                                    lhs: vl,
                                    rhs: vr,
                                    src_ty,
                                    dst_ty,
                                    saturating,
                                },
                            )
                        },
                    )?;
                }
                Op::Project { .. } => {
                    if !node.ty.is_mem_token()
                        && !self.is_spilled(nid)
                        && let Some(&r) = self
                            .project_vals
                            .get(&nid)
                            .or_else(|| self.map.assignments.get(&nid))
                    {
                        self.project_vals.insert(nid, r);
                    }
                }
                _ => {}
            }
        }
        self.flush_stack_restores(cur_block);
        Ok(cur_block)
    }
}
