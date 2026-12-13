//! Shared bound materialization, strip-mine loop scaffold, epilogues, and
//! `RegMap` synchronization for `monoid_avx2`.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    AluKind, ArchProfile, CmpKind, ElemTy, Function, MachineOperand, NodeId, Op, PhysReg, RegMap,
};
use crate::opt::monoid_vec::WriteOnceLatchPlan;

use super::super::types::{LowerCtx, MonoidEpilogueOp, MonoidLoopPlan, ThetaLoc};
use super::ctx::CtxStep::{Alu, CmpBr, Jmp, Unary};
use super::guard_epilogue::{
    OuterGuardState, eval_outer_and_root_results, finalize_with_guards, finalize_with_guards_opt,
    live_scalar_param_gprs,
};
use crate::asm::isle::batch_0d1d_scalar::build_synced_function_with_peaks;
use crate::asm::isle::{LoweredFunction, SelectedClass, UnaryKind};

use AluKind as A;
use ElemTy as E;
use MachineOperand::{Imm, Reg};
use SelectedClass as S;

/// Emits overflow-safe vector precheck (`r_lim - r_i >= width`) and `r_vec_end = r_lim - width`.
pub(super) fn emit_vec_precheck(
    ctx: &mut LowerCtx,
    pre_blk: usize,
    r_i: PhysReg,
    r_lim: PhysReg,
    r_vec_end: PhysReg,
    init_iv: i64,
    width: i64,
    skip_blk: usize,
) {
    if init_iv == 0 {
        ctx.emit_steps(
            pre_blk,
            &[
                CmpBr(CmpKind::Ult, r_lim, Imm(width), skip_blk),
                Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Imm(width), E::U64),
            ],
        );
    } else {
        ctx.emit_steps(
            pre_blk,
            &[
                CmpBr(CmpKind::Ule, r_lim, Reg(r_i), skip_blk),
                Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Reg(r_i), E::U64),
                CmpBr(CmpKind::Ult, r_vec_end, Imm(width), skip_blk),
                Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Imm(width), E::U64),
            ],
        );
    }
}

/// Evaluates all conjunctive `bound_nodes` in `pre_blk` and returns their
/// non-negative minimum `r_lim` (clamping negative signed bounds to `0`).
pub(super) fn materialize_bound_nodes(
    ctx: &mut LowerCtx,
    func: &Function,
    bound_nodes: &[NodeId],
    signed_cmp: bool,
    pre_blk: usize,
    map: &RegMap,
    cache: &mut BTreeMap<NodeId, PhysReg>,
    aliases: &BTreeMap<NodeId, NodeId>,
) -> Option<PhysReg> {
    let mut r_lim: Option<PhysReg> = None;
    let r_zero = if signed_cmp {
        let z = ctx.alloc_gpr()?;
        ctx.mov_imm(pre_blk, z, 0);
        Some(z)
    } else {
        None
    };
    let r_cond = if signed_cmp {
        Some(ctx.alloc_gpr()?)
    } else {
        None
    };

    for &bn in bound_nodes {
        let r_b = ctx.eval_expr_in_env(func, bn, pre_blk, map, cache, aliases, None)?;
        if let Some(prev) = r_lim {
            if let Some(rz) = r_zero {
                let rc = r_cond?;
                ctx.cmp(
                    pre_blk,
                    S::Scalar64,
                    CmpKind::Lt,
                    rc,
                    r_b,
                    Imm(0),
                    E::I64,
                    false,
                );
                let c = ctx.alloc_gpr()?;
                ctx.select(pre_blk, c, rc, rz, r_b, E::I64);
                ctx.alu(pre_blk, S::Scalar64, A::Min, prev, prev, Reg(c), E::U64);
                ctx.free_gpr(c);
            } else {
                ctx.alu(pre_blk, S::Scalar64, A::Min, prev, prev, Reg(r_b), E::U64);
            }
        } else if bound_nodes.len() == 1 && !signed_cmp && ctx.is_reg_pinned_or_param(r_b) {
            r_lim = Some(r_b);
        } else {
            let acc = ctx.alloc_gpr()?;
            if let Some(rz) = r_zero {
                let rc = r_cond?;
                ctx.cmp(
                    pre_blk,
                    S::Scalar64,
                    CmpKind::Lt,
                    rc,
                    r_b,
                    Imm(0),
                    E::I64,
                    false,
                );
                ctx.select(pre_blk, acc, rc, rz, r_b, E::I64);
            } else {
                ctx.mov_rr(pre_blk, acc, r_b);
            }
            r_lim = Some(acc);
        }
    }
    let out = r_lim?;
    if let Some(rz) = r_zero {
        ctx.free_gpr(rz);
    }
    if let Some(rc) = r_cond {
        ctx.free_gpr(rc);
    }
    Some(out)
}

/// Evaluates all conjunctive `bound_nodes` from a [`MonoidLoopPlan`] in `pre_blk`.
pub(super) fn materialize_loop_bound(
    ctx: &mut LowerCtx,
    func: &Function,
    plan: &MonoidLoopPlan,
    pre_blk: usize,
    map: &RegMap,
    cache: &mut BTreeMap<NodeId, PhysReg>,
) -> Option<PhysReg> {
    let empty_aliases = BTreeMap::new();
    materialize_bound_nodes(
        ctx,
        func,
        &plan.bound_nodes,
        plan.signed_cmp,
        pre_blk,
        map,
        cache,
        &empty_aliases,
    )
}

/// Evaluates an optional initial accumulator node (defaulting to `0`).
pub(super) fn materialize_init_acc(
    ctx: &mut LowerCtx,
    func: &Function,
    init_acc: Option<NodeId>,
    pre_blk: usize,
    map: &RegMap,
    cache: &mut BTreeMap<NodeId, PhysReg>,
) -> Option<PhysReg> {
    let r_acc = ctx.alloc_gpr()?;
    match init_acc {
        Some(nid) => {
            if let crate::ir::Op::ConstInt(c) = func.nodes[nid].op {
                ctx.mov_imm(pre_blk, r_acc, c);
            } else {
                let src = ctx.eval_root_expr(func, nid, pre_blk, map, cache)?;
                ctx.mov_rr(pre_blk, r_acc, src);
            }
        }
        None => ctx.mov_imm(pre_blk, r_acc, 0),
    }
    Some(r_acc)
}

/// Shared strip-mined block/register scaffold for counted AVX2 loops.
pub(super) struct StripScaffold {
    pub(super) ctx: LowerCtx,
    pub(super) guard_state: OuterGuardState,
    pub(super) pre_blk: usize,
    pub(super) vec_blk: usize,
    pub(super) mid_blks: Vec<usize>,
    pub(super) tail_hdr_blk: usize,
    pub(super) tail_blk: usize,
    pub(super) exit_blk: usize,
    pub(super) r_lim: PhysReg,
    pub(super) r_acc: Option<PhysReg>,
    pub(super) r_target: Option<PhysReg>,
    pub(super) r_i: PhysReg,
    pub(super) r_vec_end: PhysReg,
}

impl StripScaffold {
    pub(super) fn new(
        func: &Function,
        map: &RegMap,
        plan: &MonoidLoopPlan,
        mid_count: usize,
        need_acc: bool,
        mask_lim_u64_8: bool,
    ) -> Option<Self> {
        let (root_id, body_id) = (func.root_region, plan.theta_body);
        let mut ctx = LowerCtx::new(func, map);
        let mut guard_state =
            OuterGuardState::emit_entry_guards_for_strip(&mut ctx, func, plan, map)?;
        let pre_blk = guard_state.loop_pre_blk;
        let vec_blk = ctx.new_block(body_id, true, true);
        let mid_blks: Vec<_> = (0..mid_count)
            .map(|i| {
                let is_loop = mid_count >= 3 && i == 1;
                ctx.new_block(if is_loop { body_id } else { root_id }, is_loop, is_loop)
            })
            .collect();
        let tail_hdr_blk = ctx.new_block(root_id, false, false);
        let tail_blk = ctx.new_block(body_id, true, true);
        let exit_blk = ctx.new_block(root_id, false, false);

        let r_lim =
            materialize_loop_bound(&mut ctx, func, plan, pre_blk, map, &mut guard_state.cache)?;
        let r_acc = if need_acc {
            Some(materialize_init_acc(
                &mut ctx,
                func,
                plan.init_acc,
                pre_blk,
                map,
                &mut guard_state.cache,
            )?)
        } else {
            None
        };
        let r_target = match plan.target_node {
            Some(nid) => {
                let raw = ctx.eval_expr_in_env(
                    func,
                    nid,
                    pre_blk,
                    map,
                    &mut guard_state.cache,
                    &guard_state.aliases,
                    None,
                )?;
                let copy = ctx.alloc_gpr()?;
                ctx.mov_rr(pre_blk, copy, raw);
                Some(copy)
            }
            None => None,
        };
        let (mut keep, mut n_keep) = ([r_lim; 3], 1usize);
        for r in [r_acc, r_target].into_iter().flatten() {
            keep[n_keep] = r;
            n_keep += 1;
        }
        guard_state.release_pre_cache(&mut ctx, &keep[..n_keep]);
        ctx.release_scalar_params_except(&live_scalar_param_gprs(func, &plan.loc, map));
        if mask_lim_u64_8 {
            ctx.alu(
                pre_blk,
                S::Scalar64,
                A::And,
                r_lim,
                r_lim,
                Imm(!7i64),
                E::U64,
            );
        }
        let (r_i, r_vec_end) = (ctx.alloc_gpr()?, ctx.alloc_gpr()?);
        ctx.mov_imm(pre_blk, r_i, plan.init_iv);
        Some(Self {
            ctx,
            guard_state,
            pre_blk,
            vec_blk,
            mid_blks,
            tail_hdr_blk,
            tail_blk,
            exit_blk,
            r_lim,
            r_acc,
            r_target,
            r_i,
            r_vec_end,
        })
    }

    pub(super) fn finish(
        mut self,
        func: &Function,
        map: &RegMap,
        profile: ArchProfile,
        plan: &MonoidLoopPlan,
        class: SelectedClass,
        skip_blk: usize,
        width: i64,
        ret_regs: Vec<PhysReg>,
    ) -> Option<LoweredFunction> {
        let (r_i, r_lim, r_vec_end) = (self.r_i, self.r_lim, self.r_vec_end);
        emit_vec_precheck(
            &mut self.ctx,
            self.pre_blk,
            r_i,
            r_lim,
            r_vec_end,
            plan.init_iv,
            width,
            skip_blk,
        );
        self.ctx.emit_steps(
            self.vec_blk,
            &[
                Alu(S::Scalar64, A::Add, r_i, r_i, Imm(width), E::U64),
                CmpBr(CmpKind::Ule, r_i, Reg(r_vec_end), self.vec_blk),
            ],
        );
        if skip_blk == self.tail_hdr_blk && !self.mid_blks.is_empty() {
            self.ctx.emit_steps(self.vec_blk, &[Jmp(self.tail_hdr_blk)]);
        }
        self.ctx.emit_steps(
            self.tail_hdr_blk,
            &[CmpBr(CmpKind::Uge, r_i, Reg(r_lim), self.exit_blk)],
        );
        self.ctx.emit_steps(
            self.tail_blk,
            &[
                Alu(S::Scalar64, A::Add, r_i, r_i, Imm(1), E::U64),
                CmpBr(CmpKind::Ult, r_i, Reg(r_lim), self.tail_blk),
            ],
        );
        self.ctx.free_gpr(r_i);
        self.ctx.free_gpr(r_lim);
        self.ctx.free_gpr(r_vec_end);
        let mut final_rets = ret_regs;
        let has_fold = if let Some(r_acc) = self.r_acc
            && matches!(
                plan.epilogue_op,
                MonoidEpilogueOp::HighBitZeroBool | MonoidEpilogueOp::Rfc1071Fold16
            ) {
            emit_fold_epilogue(&mut self.ctx, self.exit_blk, plan.epilogue_op, r_acc)?;
            true
        } else {
            false
        };
        let mut end_blk = self.exit_blk;
        if !has_fold
            && (!plan.loc.outer_gamma_chain.is_empty()
                || !plan.loc.post_exit_gammas.is_empty()
                || func.return_tys.len() != final_rets.len())
        {
            let slot_regs: Vec<(usize, PhysReg)> =
                match (plan.acc_slot, final_rets.first().copied()) {
                    (Some(slot), Some(r)) if final_rets.len() == 1 => vec![(slot, r)],
                    _ => Vec::new(),
                };
            let (eb, rets) = eval_outer_and_root_results(
                &mut self.ctx,
                func,
                &plan.loc,
                self.exit_blk,
                map,
                &slot_regs,
                &self.guard_state.aliases,
            )?;
            (end_blk, final_rets) = (eb, rets);
        }
        finalize_with_guards(
            self.ctx,
            func,
            &plan.loc,
            map,
            profile,
            class,
            end_blk,
            final_rets,
            Some(&self.guard_state),
        )
    }
}

/// Applies `HighBitZeroBool` or `Rfc1071Fold16` scalar epilogue into `r_acc`.
pub(super) fn emit_fold_epilogue(
    ctx: &mut LowerCtx,
    blk: usize,
    epilogue: MonoidEpilogueOp,
    r_acc: PhysReg,
) -> Option<()> {
    match epilogue {
        MonoidEpilogueOp::Identity | MonoidEpilogueOp::None => {}
        MonoidEpilogueOp::HighBitZeroBool => {
            ctx.alu_seq(
                blk,
                S::Scalar32,
                E::U32,
                &[
                    (A::Ushr, r_acc, r_acc, Imm(7)),
                    (A::And, r_acc, r_acc, Imm(1)),
                    (A::Xor, r_acc, r_acc, Imm(1)),
                ],
            );
        }
        MonoidEpilogueOp::Rfc1071Fold16 => {
            let r_hi = ctx.alloc_gpr()?;
            ctx.alu(blk, S::Scalar32, A::Ushr, r_hi, r_acc, Imm(16), E::U32);
            ctx.alu_seq(
                blk,
                S::Scalar32,
                E::U32,
                &[
                    (A::And, r_acc, r_acc, Imm(0xFFFF)),
                    (A::Add, r_acc, r_acc, Reg(r_hi)),
                    (A::Ushr, r_hi, r_acc, Imm(16)),
                    (A::And, r_acc, r_acc, Imm(0xFFFF)),
                    (A::Add, r_acc, r_acc, Reg(r_hi)),
                    (A::Xor, r_acc, r_acc, Imm(0xFFFF)),
                ],
            );
            ctx.free_gpr(r_hi);
        }
        MonoidEpilogueOp::FirstMatchIndexOrBound => return None,
    }
    Some(())
}

/// Builds the synced `LoweredFunction` from a populated `LowerCtx`.
pub(super) fn build_synced_function_pub(
    ctx: LowerCtx,
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    class: SelectedClass,
    is_counted_loop: bool,
) -> LoweredFunction {
    let packed_info = super::packed_info::infer_monoid_packed_info(
        &ctx.blocks,
        func,
        class,
        ctx.peak_v,
        is_counted_loop,
    );
    build_synced_function_with_peaks(
        func,
        map,
        profile,
        class,
        ctx.blocks,
        packed_info,
        is_counted_loop,
        ctx.peak_g,
        ctx.peak_v,
        true,
    )
}

/// Emits `vzeroupper` + `ret` in `exit_blk` and builds the synced `LoweredFunction`.
pub(super) fn finalize_lowered_function(
    mut ctx: LowerCtx,
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    class: SelectedClass,
    exit_blk: usize,
    ret_regs: Vec<PhysReg>,
    is_counted_loop: bool,
) -> Option<LoweredFunction> {
    ctx.vzeroupper(exit_blk);
    ctx.ret(exit_blk, ret_regs);
    Some(build_synced_function_pub(
        ctx,
        func,
        map,
        profile,
        class,
        is_counted_loop,
    ))
}

/// Pre-release builder for [`EarlyScanScaffold`] that defers loop GPR
/// allocation until after `r_lim`, optional `init_acc`, and scan operands release
/// outer-guard cache and dead scalar parameters.
pub(super) struct EarlyScanPre {
    pub(super) ctx: LowerCtx,
    pub(super) gs: OuterGuardState,
    pub(super) pre_blk: usize,
    pub(super) vec_blk: usize,
    pub(super) vec_post: usize,
    pub(super) tail_hdr: usize,
    pub(super) tail_blk: usize,
    pub(super) clean_exit: usize,
    pub(super) found_vec: usize,
    pub(super) hit_exit: usize,
    pub(super) r_lim: PhysReg,
}

impl EarlyScanPre {
    pub(super) fn new(
        func: &Function,
        map: &RegMap,
        loc: &ThetaLoc,
        body: crate::ir::RegionId,
        bound_nodes: &[NodeId],
        signed_cmp: bool,
    ) -> Option<Self> {
        let root = func.root_region;
        let mut ctx = LowerCtx::new(func, map);
        let mut gs = OuterGuardState::emit_entry_guards(&mut ctx, func, loc, map)?;
        let pre_blk = gs.loop_pre_blk;
        let vec_blk = ctx.new_block(body, true, true);
        let vec_post = ctx.new_block(root, false, false);
        let tail_hdr = ctx.new_block(root, false, false);
        let tail_blk = ctx.new_block(body, true, true);
        let clean_exit = ctx.new_block(root, false, false);
        let found_vec = ctx.new_block(root, false, false);
        let hit_exit = ctx.new_block(root, false, false);

        let r_lim = materialize_bound_nodes(
            &mut ctx,
            func,
            bound_nodes,
            signed_cmp,
            pre_blk,
            map,
            &mut gs.cache,
            &gs.aliases,
        )?;
        Some(Self {
            ctx,
            gs,
            pre_blk,
            vec_blk,
            vec_post,
            tail_hdr,
            tail_blk,
            clean_exit,
            found_vec,
            hit_exit,
            r_lim,
        })
    }

    pub(super) fn release_and_alloc(
        mut self,
        func: &Function,
        loc: &ThetaLoc,
        map: &RegMap,
        keep: &[PhysReg],
        init_iv: i64,
    ) -> Option<EarlyScanScaffold> {
        self.gs.release_pre_cache(&mut self.ctx, keep);
        let mut param_keep = live_scalar_param_gprs(func, loc, map);
        for &r in keep {
            if !param_keep.contains(&r) {
                param_keep.push(r);
            }
        }
        self.ctx.release_scalar_params_except(&param_keep);
        let (r_b, r_i, r_vend, r_mask) = (
            self.ctx.alloc_gpr()?,
            self.ctx.alloc_gpr()?,
            self.ctx.alloc_gpr()?,
            self.ctx.alloc_gpr()?,
        );
        self.ctx.mov_imm(self.pre_blk, r_i, init_iv);
        Some(EarlyScanScaffold {
            ctx: self.ctx,
            gs: self.gs,
            pre_blk: self.pre_blk,
            vec_blk: self.vec_blk,
            vec_post: self.vec_post,
            tail_hdr: self.tail_hdr,
            tail_blk: self.tail_blk,
            tail_step: self.tail_blk,
            clean_exit: self.clean_exit,
            found_vec: self.found_vec,
            hit_exit: self.hit_exit,
            r_lim: self.r_lim,
            r_i,
            r_vend,
            r_mask,
            r_b,
        })
    }
}

/// Shared early-exit 32-byte SIMD scan scaffold for 1-buffer and 2-buffer byte scans.
pub(super) struct EarlyScanScaffold {
    pub(super) ctx: LowerCtx,
    pub(super) gs: OuterGuardState,
    pub(super) pre_blk: usize,
    pub(super) vec_blk: usize,
    pub(super) vec_post: usize,
    pub(super) tail_hdr: usize,
    pub(super) tail_blk: usize,
    pub(super) tail_step: usize,
    pub(super) clean_exit: usize,
    pub(super) found_vec: usize,
    pub(super) hit_exit: usize,
    pub(super) r_lim: PhysReg,
    pub(super) r_i: PhysReg,
    pub(super) r_vend: PhysReg,
    pub(super) r_mask: PhysReg,
    pub(super) r_b: PhysReg,
}

impl EarlyScanScaffold {
    fn set_blk(&mut self, idx: usize, reg: crate::ir::RegionId, align16: bool, header: bool) {
        let blk = &mut self.ctx.blocks[idx];
        debug_assert!(blk.instrs.is_empty());
        blk.region = reg;
        blk.align16 = align16;
        blk.is_loop_header = header;
    }

    pub(super) fn insert_vec_entry_block(
        &mut self,
        root: crate::ir::RegionId,
        theta_body: crate::ir::RegionId,
    ) -> usize {
        let vec_entry = self.vec_blk;
        self.ctx.new_block(root, false, false);
        for f in [
            &mut self.vec_blk,
            &mut self.vec_post,
            &mut self.tail_hdr,
            &mut self.tail_blk,
            &mut self.tail_step,
            &mut self.clean_exit,
            &mut self.found_vec,
            &mut self.hit_exit,
        ] {
            *f += 1;
        }
        for (idx, reg, a16, hdr) in [
            (vec_entry, root, false, false),
            (self.vec_blk, theta_body, true, true),
            (self.vec_post, root, false, false),
            (self.tail_hdr, root, false, false),
            (self.tail_blk, theta_body, true, true),
            (self.clean_exit, root, false, false),
            (self.found_vec, root, false, false),
            (self.hit_exit, root, false, false),
        ] {
            self.set_blk(idx, reg, a16, hdr);
        }
        vec_entry
    }

    pub(super) fn emit_scan_cfg_edges(&mut self, init_iv: i64, extra_step_regs: &[PhysReg]) {
        self.emit_scan_cfg_edges_with_step(init_iv, extra_step_regs, 32);
    }

    pub(super) fn emit_scan_cfg_edges_with_step(
        &mut self,
        init_iv: i64,
        extra_step_regs: &[PhysReg],
        vec_step: i64,
    ) {
        emit_vec_precheck(
            &mut self.ctx,
            self.pre_blk,
            self.r_i,
            self.r_lim,
            self.r_vend,
            init_iv,
            32,
            self.tail_hdr,
        );
        self.ctx
            .cbr_i(self.vec_blk, CmpKind::Ne, self.r_mask, 0, self.found_vec);
        for (blk, step) in [(self.vec_blk, vec_step), (self.tail_step, 1i64)] {
            self.ctx
                .alu_i(blk, S::Scalar64, A::Add, [self.r_i, self.r_i], step, E::U64);
            for &r_extra in extra_step_regs {
                self.ctx
                    .alu_i(blk, S::Scalar64, A::Add, [r_extra, r_extra], step, E::U64);
            }
        }
        self.ctx.cbr_r(
            self.vec_blk,
            CmpKind::Ule,
            self.r_i,
            self.r_vend,
            self.vec_blk,
        );
        self.ctx.vzeroupper(self.vec_post);
        self.ctx.cbr_r(
            self.tail_hdr,
            CmpKind::Uge,
            self.r_i,
            self.r_lim,
            self.clean_exit,
        );
        self.ctx.cbr_r(
            self.tail_step,
            CmpKind::Ult,
            self.r_i,
            self.r_lim,
            self.tail_blk,
        );
        self.ctx.vzeroupper(self.found_vec);
        self.ctx.emit_steps(
            self.found_vec,
            &[Unary(UnaryKind::Tzcnt, self.r_b, self.r_mask, E::U32)],
        );
        self.ctx.alu_r(
            self.found_vec,
            S::Scalar64,
            A::Add,
            [self.r_i, self.r_i, self.r_b],
            E::U64,
        );
        self.ctx.free_gpr(self.r_vend);
        self.ctx.free_gpr(self.r_mask);
        self.ctx.free_gpr(self.r_b);
    }

    pub(super) fn finalize_dual_exit(
        mut self,
        func: &Function,
        loc: &ThetaLoc,
        map: &RegMap,
        profile: ArchProfile,
        clean_end: usize,
        clean_rets: Vec<PhysReg>,
        hit_end: usize,
        hit_rets: Vec<PhysReg>,
    ) -> Option<LoweredFunction> {
        self.ctx.ret(clean_end, clean_rets);
        finalize_with_guards_opt(
            self.ctx,
            func,
            loc,
            map,
            profile,
            S::VecU8x32,
            hit_end,
            hit_rets,
            Some(&self.gs),
            false,
        )
    }
}

/// Returns `true` when `nid` is already zero-extended to at most `max_bits` in its 64-bit GPR.
pub(super) fn is_zero_ext_u64_in(
    func: &Function,
    nid: NodeId,
    aliases: &BTreeMap<NodeId, NodeId>,
    max_bits: u8,
    depth: u8,
    zero_ext_nodes: &BTreeSet<NodeId>,
) -> bool {
    if depth == 0 {
        return false;
    }
    let cur = super::write_once_latch_expr::resolve_alias_node(nid, aliases);
    let Some(node) = func.nodes.get(cur) else {
        return false;
    };
    if zero_ext_nodes.contains(&cur) {
        return node.ty.is_unsigned() && node.ty.bits() <= max_bits;
    }
    let sub_u_norm = node.ty.is_unsigned() && node.ty.bits() <= max_bits && node.ty.bits() < 64;
    match node.op {
        Op::BoundsCheck { idx, .. } => {
            is_zero_ext_u64_in(func, idx, aliases, max_bits, depth - 1, zero_ext_nodes)
        }
        Op::Load { buf, .. } => {
            let et = func.bufs[usize::from(buf)].elem_ty;
            et.is_unsigned() && et.bits() <= max_bits
        }
        Op::Cast {
            to, signed: false, ..
        } => matches!(to, E::U8 | E::U16 | E::U32 | E::U64) && to.bits() <= max_bits,
        Op::ConstInt(c) => c >= 0 && (max_bits >= 64 || (c as u64) < (1u64 << max_bits)),
        Op::BitAnd(x, y) => {
            is_zero_ext_u64_in(func, x, aliases, max_bits, depth - 1, zero_ext_nodes)
                || is_zero_ext_u64_in(func, y, aliases, max_bits, depth - 1, zero_ext_nodes)
        }
        Op::BitOr(x, y) | Op::BitXor(x, y) => {
            sub_u_norm
                || (is_zero_ext_u64_in(func, x, aliases, max_bits, depth - 1, zero_ext_nodes)
                    && is_zero_ext_u64_in(func, y, aliases, max_bits, depth - 1, zero_ext_nodes))
        }
        Op::Add(..) | Op::Sub(..) | Op::Mul(..) => sub_u_norm,
        Op::RegionArg { region, .. } if region == func.root_region => {
            node.ty.is_unsigned() && node.ty.bits() <= max_bits
        }
        _ => false,
    }
}

fn slot_update_is_zero_ext(
    func: &Function,
    nid: NodeId,
    arg: NodeId,
    max_bits: u8,
    aliases: &BTreeMap<NodeId, NodeId>,
    depth: u8,
) -> bool {
    if depth == 0 {
        return false;
    }
    let cur = super::write_once_latch_expr::resolve_alias_node(nid, aliases);
    if cur == arg {
        return true;
    }
    let Some(node) = func.nodes.get(cur) else {
        return false;
    };
    match &node.op {
        Op::Project { owner, index } => {
            let Op::Gamma {
                inputs, branches, ..
            } = &func.nodes[*owner].op
            else {
                return false;
            };
            branches.iter().all(|&br| {
                let reg = &func.regions[br];
                let mut br_al = aliases.clone();
                for (i, &inp) in inputs.iter().enumerate() {
                    if !func.nodes[inp].ty.is_mem_token()
                        && let Some(&ba) = reg.arguments.get(i)
                    {
                        br_al.insert(
                            ba,
                            super::write_once_latch_expr::resolve_alias_node(inp, aliases),
                        );
                    }
                }
                reg.results.get(*index).is_some_and(|&r| {
                    slot_update_is_zero_ext(func, r, arg, max_bits, &br_al, depth - 1)
                })
            })
        }
        Op::Select { t_val, f_val, .. } => [*t_val, *f_val]
            .into_iter()
            .all(|v| slot_update_is_zero_ext(func, v, arg, max_bits, aliases, depth - 1)),
        _ => is_zero_ext_u64_in(func, cur, aliases, max_bits, 4, &BTreeSet::new()),
    }
}

pub(super) fn compute_zero_ext_slots(
    func: &Function,
    plan: &WriteOnceLatchPlan,
    init_aliases: &BTreeMap<NodeId, NodeId>,
    body_aliases: &BTreeMap<NodeId, NodeId>,
) -> BTreeSet<NodeId> {
    let mut out = BTreeSet::new();
    let breg = &func.regions[plan.theta_body];
    let empty = BTreeSet::new();
    for &slot in &plan.mut_slots {
        let arg = breg.arguments[slot];
        let ty = func.nodes[arg].ty;
        if ty.is_unsigned() && ty.bits() < 64 {
            let bits = ty.bits() as u8;
            if is_zero_ext_u64_in(
                func,
                plan.loc.theta_inputs[slot],
                init_aliases,
                bits,
                4,
                &empty,
            ) && slot_update_is_zero_ext(
                func,
                breg.results[slot + 1],
                arg,
                bits,
                body_aliases,
                8,
            ) {
                out.insert(arg);
            }
        }
    }
    out
}

pub(super) fn hoist_latch_slice_lens(
    ctx: &mut LowerCtx,
    func: &Function,
    plan: &WriteOnceLatchPlan,
    pre_blk: usize,
    map: &RegMap,
) -> BTreeMap<u8, PhysReg> {
    let mut out = BTreeMap::new();
    let mut seen = BTreeSet::new();
    let breg = &func.regions[plan.theta_body];
    let mut stack: Vec<NodeId> = plan
        .mut_slots
        .iter()
        .map(|&s| breg.results[s + 1])
        .chain(std::iter::once(breg.results[plan.latch_slot + 1]))
        .collect();
    let mut bufs = Vec::new();
    let mut ops = Vec::new();
    while let Some(nid) = stack.pop() {
        if !seen.insert(nid) {
            continue;
        }
        let Some(node) = func.nodes.get(nid) else {
            continue;
        };
        match &node.op {
            Op::SliceLen(buf) if !bufs.contains(buf) => bufs.push(*buf),
            Op::Gamma {
                inputs, branches, ..
            } => {
                stack.extend(inputs.iter().copied());
                for &br in branches {
                    stack.extend(func.regions[br].results.iter().copied());
                }
            }
            Op::RegionArg { region, .. } if *region == func.root_region => {}
            _ => {
                ops.clear();
                node.op.operands(&mut ops);
                stack.extend(ops.iter().copied());
            }
        }
    }
    for buf in bufs {
        if map.buf_regs.contains_key(&buf)
            && ctx.used_gprs.iter().filter(|&&u| !u).count() >= 4
            && let Some(r) = ctx.alloc_gpr()
        {
            ctx.slice_len(pre_blk, r, buf);
            out.insert(buf, r);
        }
    }
    out
}

fn dag_reads_outside(
    func: &Function,
    root: NodeId,
    target: NodeId,
    skip: Option<NodeId>,
    aliases: &BTreeMap<NodeId, NodeId>,
) -> bool {
    let cur = super::write_once_latch_expr::resolve_alias_node(root, aliases);
    if cur == target {
        return true;
    }
    if skip == Some(cur) {
        return false;
    }
    let Some(node) = func.nodes.get(cur) else {
        return false;
    };
    let mut ops = Vec::new();
    node.op.operands(&mut ops);
    ops.into_iter()
        .any(|op| dag_reads_outside(func, op, target, skip, aliases))
}

fn spine_uses_only_lhs(
    func: &Function,
    mut nid: NodeId,
    old_nid: NodeId,
    cache: &BTreeMap<NodeId, PhysReg>,
    aliases: &BTreeMap<NodeId, NodeId>,
) -> bool {
    for _ in 0..16 {
        nid = super::write_once_latch_expr::resolve_alias_node(nid, aliases);
        if nid == old_nid {
            return true;
        }
        if cache.contains_key(&nid) {
            return false;
        }
        match func.nodes[nid].op {
            Op::BoundsCheck { idx, .. } => nid = idx,
            Op::Add(a, b)
            | Op::Sub(a, b)
            | Op::Mul(a, b)
            | Op::Shl(a, b)
            | Op::Shr(a, b)
            | Op::Ushr(a, b)
            | Op::BitAnd(a, b)
            | Op::BitOr(a, b)
            | Op::BitXor(a, b)
            | Op::Min(a, b)
            | Op::Max(a, b) => {
                if dag_reads_outside(func, b, old_nid, None, aliases) {
                    return false;
                }
                nid = a;
            }
            _ => return false,
        }
    }
    false
}

pub(super) fn can_eval_inplace_to_dst(
    func: &Function,
    res: NodeId,
    dst: PhysReg,
    cache: &BTreeMap<NodeId, PhysReg>,
    other_roots: &[NodeId],
    res_is_multi: bool,
    aliases: &BTreeMap<NodeId, NodeId>,
) -> Option<Vec<NodeId>> {
    let hits: Vec<NodeId> = cache
        .iter()
        .filter_map(|(&k, &r)| (r == dst).then_some(k))
        .collect();
    if hits.is_empty() {
        return None;
    }
    let skip = res_is_multi.then_some(res);
    if hits.iter().any(|&k| {
        other_roots
            .iter()
            .any(|&r| dag_reads_outside(func, r, k, skip, aliases))
    }) {
        return None;
    }
    let mut used = hits
        .iter()
        .copied()
        .filter(|&k| dag_reads_outside(func, res, k, None, aliases));
    let old_nid = used.next()?;
    if used.next().is_some() {
        return None;
    }
    spine_uses_only_lhs(func, res, old_nid, cache, aliases).then_some(hits)
}

pub(super) fn collect_gamma_proj_map(
    func: &Function,
    gamma_id: NodeId,
    later_nodes: &[NodeId],
    need: &BTreeSet<NodeId>,
) -> Vec<(usize, NodeId)> {
    later_nodes
        .iter()
        .filter_map(|&ln| match func.nodes[ln].op {
            Op::Project { owner, index }
                if owner == gamma_id && !func.nodes[ln].ty.is_mem_token() && need.contains(&ln) =>
            {
                Some((index, ln))
            }
            _ => None,
        })
        .collect()
}

pub(super) fn collect_needed_nodes(
    func: &Function,
    root: NodeId,
    out: &mut std::collections::BTreeSet<NodeId>,
) {
    if !out.insert(root) {
        return;
    }
    if let Some(node) = func.nodes.get(root) {
        let mut ops = Vec::new();
        node.op.operands(&mut ops);
        for op in ops {
            collect_needed_nodes(func, op, out);
        }
    }
}

pub(super) fn compute_multi_use_nodes(func: &Function) -> BTreeSet<NodeId> {
    let mut counts: BTreeMap<NodeId, usize> = BTreeMap::new();
    let mut ops = Vec::new();
    for node in &func.nodes {
        ops.clear();
        if let Op::BoundsCheck { idx, .. } = node.op {
            *counts.entry(idx).or_insert(0) += 1;
        } else {
            node.op.operands(&mut ops);
            for &op in &ops {
                *counts.entry(op).or_insert(0) += 1;
            }
        }
    }
    for reg in &func.regions {
        for &res in &reg.results {
            *counts.entry(res).or_insert(0) += 2;
        }
    }
    counts
        .into_iter()
        .filter_map(|(nid, c)| (c > 1).then_some(nid))
        .collect()
}

pub(super) fn is_pure_tb_i_latch(
    func: &Function,
    mut nid: NodeId,
    tb_i: NodeId,
    tb_latch: NodeId,
    aliases: &BTreeMap<NodeId, NodeId>,
) -> bool {
    let mut cur_aliases = aliases.clone();
    for _ in 0..16 {
        nid = super::write_once_latch_expr::resolve_alias_node(nid, &cur_aliases);
        if nid == tb_latch || nid == tb_i {
            return true;
        }
        match &func.nodes[nid].op {
            Op::Select { t_val, f_val, .. } => {
                let tv = super::write_once_latch_expr::resolve_alias_node(*t_val, &cur_aliases);
                let fv = super::write_once_latch_expr::resolve_alias_node(*f_val, &cur_aliases);
                if fv == tb_latch {
                    nid = tv;
                    continue;
                }
                if tv == tb_latch {
                    nid = fv;
                    continue;
                }
                return false;
            }
            Op::Project { owner, index } => {
                let Op::Gamma {
                    inputs, branches, ..
                } = &func.nodes[*owner].op
                else {
                    return false;
                };
                if branches.len() != 2 {
                    return false;
                }
                let br0 = &func.regions[branches[0]];
                let br1 = &func.regions[branches[1]];
                let mut al0 = cur_aliases.clone();
                let mut al1 = cur_aliases.clone();
                for (i, &inp) in inputs.iter().enumerate() {
                    if !func.nodes[inp].ty.is_mem_token() {
                        let resolved =
                            super::write_once_latch_expr::resolve_alias_node(inp, &cur_aliases);
                        if let Some(&a0) = br0.arguments.get(i) {
                            al0.insert(a0, resolved);
                        }
                        if let Some(&a1) = br1.arguments.get(i) {
                            al1.insert(a1, resolved);
                        }
                    }
                }
                let r0 =
                    super::write_once_latch_expr::resolve_alias_node(br0.results[*index], &al0);
                let r1 =
                    super::write_once_latch_expr::resolve_alias_node(br1.results[*index], &al1);
                if r0 == tb_latch {
                    cur_aliases = al1;
                    nid = r1;
                    continue;
                }
                if r1 == tb_latch {
                    cur_aliases = al0;
                    nid = r0;
                    continue;
                }
                return false;
            }
            _ => return false,
        }
    }
    false
}

pub(super) fn normalize_root_param_regs(
    ctx: &mut LowerCtx,
    func: &Function,
    map: &RegMap,
    pre_blk: usize,
    init_latch: NodeId,
    init_latch_param_reg: Option<PhysReg>,
    invariant_regs: &mut BTreeMap<NodeId, PhysReg>,
) {
    for &arg_id in &func.regions[func.root_region].arguments {
        let ty = func.nodes[arg_id].ty;
        if ty.is_mem_token()
            || ty.bits() >= 64
            || invariant_regs.contains_key(&arg_id)
            || (init_latch_param_reg.is_some() && init_latch == arg_id)
        {
            continue;
        }
        if let Some(&pr) = map.assignments.get(&arg_id) {
            ctx.emit(
                pre_blk,
                crate::asm::isle::LoweredOp::Cast {
                    dst: pr,
                    src: pr,
                    from: E::U64,
                    to: ty,
                    signed: !ty.is_unsigned(),
                },
                S::Scalar64,
            );
            invariant_regs.insert(arg_id, pr);
        }
    }
}

pub(super) fn finish_latch_lowering(
    mut ctx: LowerCtx,
    func: &Function,
    plan: &WriteOnceLatchPlan,
    map: &RegMap,
    profile: ArchProfile,
    gs: &OuterGuardState,
    clean_end: usize,
    clean_rets: Vec<PhysReg>,
    hit_end: usize,
    hit_rets: Vec<PhysReg>,
) -> Option<LoweredFunction> {
    if gs.fail_sites.is_empty() && clean_rets.len() == 1 && hit_rets.len() == 1 {
        let ret_blk = ctx.new_block(func.root_region, false, false);
        let r_ret = hit_rets[0];
        ctx.mov_rr(clean_end, r_ret, clean_rets[0]);
        ctx.jmp(clean_end, ret_blk);
        ctx.jmp(hit_end, ret_blk);
        ctx.ret(ret_blk, vec![r_ret]);
    } else {
        ctx.ret(clean_end, clean_rets);
        ctx.ret(hit_end, hit_rets);
        gs.emit_fail_blocks(&mut ctx, func, &plan.loc, map)?;
    }
    Some(build_synced_function_pub(
        ctx,
        func,
        map,
        profile,
        S::Scalar64,
        true,
    ))
}

pub(super) fn nodes_read_node(
    func: &Function,
    nodes: &[NodeId],
    target: NodeId,
    aliases: &BTreeMap<NodeId, NodeId>,
) -> bool {
    let mut ops = Vec::new();
    for &nid in nodes {
        ops.clear();
        func.nodes[nid].op.operands(&mut ops);
        if ops
            .iter()
            .any(|&op| super::write_once_latch_expr::resolve_alias_node(op, aliases) == target)
        {
            return true;
        }
        if let crate::ir::Op::Gamma { branches, .. } = &func.nodes[nid].op {
            for &br in branches {
                if nodes_read_node(func, &func.regions[br].nodes, target, aliases) {
                    return true;
                }
            }
        }
    }
    false
}

pub(super) fn eval_pre_into(
    ctx: &mut LowerCtx,
    func: &Function,
    nid: NodeId,
    pre_blk: usize,
    map: &RegMap,
    gs: &mut OuterGuardState,
    keep: &[PhysReg],
    dst: PhysReg,
) -> Option<()> {
    let mut local_allocs = Vec::new();
    let v = ctx.eval_expr_in_env(
        func,
        nid,
        pre_blk,
        map,
        &mut gs.cache,
        &gs.aliases,
        Some(&mut local_allocs),
    )?;
    ctx.mov_rr(pre_blk, dst, v);
    for tmp in local_allocs {
        if !keep.contains(&tmp) {
            gs.cache.retain(|_, &mut cr| cr != tmp);
            ctx.free_gpr(tmp);
        }
    }
    Some(())
}
