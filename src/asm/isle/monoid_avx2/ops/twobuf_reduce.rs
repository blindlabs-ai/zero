//! Unified AVX2 + scalar-popcnt lowering for [`TwoBufReduceSpec`]:
//! - `WidenMulU8I32`, `SubSqU8I32`, `Cosine3U8I32`: `vpmovzxbw` + `vpunpcklwd`/`vpunpckhwd`
//!   + `vpsubd`/`vpmulld`/`vpaddd` + `SimdHReduceSum(I32)`, 0 YMM on `len < 16` short path.
//! - `XorPopcntU64`, `XorPopcntU8` and `F32FmaDot`, `F32L2Sq`: see `twobuf_reduce_aux.rs`.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    AluKind, ArchProfile, CmpKind, ElemTy, Function, MachineOperand, NodeId, Op, PhysReg, RegMap,
};
use crate::monoid::{
    TwoBufPostEpilogue, TwoBufReduceOp, TwoBufReduceSpec, collect_min_bound_leaves, const_eval_i64,
    resolve_to_root,
};

use super::super::consts::{OPC_VPUNPCKHWD, OPC_VPUNPCKLWD};
use super::super::types::LowerCtx;
use super::ctx::CtxStep::{Alu, CmpBr, HReduce, Load, LoadExtend, Pack, Store, Unary};
use super::guard_epilogue::{
    OuterGuardState, eval_outer_and_root_results, finalize_with_guards_opt, live_scalar_param_gprs,
};
use super::tail::{emit_vec_precheck, materialize_bound_nodes, materialize_init_acc};
use super::twobuf_reduce_aux::{lower_f32_reduce, lower_xor_popcnt};
use crate::asm::isle::{LoweredFunction, LoweredOp, SelectedClass, UnaryKind};

use AluKind as A;
use ElemTy as E;
use MachineOperand::{Imm, Reg};
use SelectedClass as S;

/// Lowers a certified [`TwoBufReduceSpec`] to AVX2 or scalar-popcnt machine IR.
pub(in super::super) fn lower_twobuf_reduce(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    spec: &TwoBufReduceSpec,
) -> Option<LoweredFunction> {
    match spec.op {
        TwoBufReduceOp::WidenMulU8I32 | TwoBufReduceOp::SubSqU8I32 => {
            if !matches!(
                spec.epilogue,
                TwoBufPostEpilogue::IdentityI32 | TwoBufPostEpilogue::NegI32
            ) {
                return None;
            }
            lower_u8_i32_reduce(func, map, profile, spec)
        }
        TwoBufReduceOp::Cosine3U8I32 => {
            if spec.epilogue != TwoBufPostEpilogue::IdentityI32 {
                return None;
            }
            lower_cosine3_u8_i32(func, map, profile, spec)
        }
        TwoBufReduceOp::XorPopcntU64 | TwoBufReduceOp::XorPopcntU8 => {
            lower_xor_popcnt(func, map, profile, spec)
        }
        TwoBufReduceOp::F32FmaDot | TwoBufReduceOp::F32L2Sq => {
            if !spec.allow_fp_assoc {
                return None;
            }
            lower_f32_reduce(func, map, profile, spec)
        }
    }
}

pub(super) fn eval_init_acc_opt(
    func: &Function,
    spec: &TwoBufReduceSpec,
    slot: usize,
) -> Option<NodeId> {
    let init = *spec.loc.theta_inputs.get(slot)?;
    resolve_to_root(func, &spec.loc, init).or(Some(init))
}

fn flip_cmp(ck: CmpKind) -> CmpKind {
    use CmpKind::*;
    match ck {
        Eq => Ne,
        Ne => Eq,
        Lt => Ge,
        Le => Gt,
        Gt => Le,
        Ge => Lt,
        Ult => Uge,
        Ule => Ugt,
        Ugt => Ule,
        Uge => Ult,
    }
}

fn collect_zero_trip_bounds(
    func: &Function,
    spec: &TwoBufReduceSpec,
    nid: NodeId,
    want_true: bool,
    out: &mut BTreeSet<NodeId>,
    depth: usize,
) -> bool {
    if depth > 12 {
        return false;
    }
    let node = &func.nodes[nid];
    match node.op {
        Op::BitNot(x) if node.ty == E::Bool => {
            collect_zero_trip_bounds(func, spec, x, !want_true, out, depth + 1)
        }
        Op::BitAnd(a, b) if node.ty == E::Bool && want_true => {
            collect_zero_trip_bounds(func, spec, a, true, out, depth + 1)
                && collect_zero_trip_bounds(func, spec, b, true, out, depth + 1)
        }
        Op::BitOr(a, b) if node.ty == E::Bool && !want_true => {
            collect_zero_trip_bounds(func, spec, a, false, out, depth + 1)
                && collect_zero_trip_bounds(func, spec, b, false, out, depth + 1)
        }
        Op::Cmp(raw_ck, l, r) => {
            let ck = if want_true { raw_ck } else { flip_cmp(raw_ck) };
            let rl = resolve_to_root(func, &spec.loc, l).unwrap_or(l);
            let rr = resolve_to_root(func, &spec.loc, r).unwrap_or(r);
            let (cl, cr) = (const_eval_i64(func, rl), const_eval_i64(func, rr));
            let (init_val, signed) = (spec.iv.init_val, spec.iv.signed_cmp);
            let succ = if signed {
                init_val.checked_add(1)
            } else {
                ((init_val as u64) < u64::MAX).then(|| init_val.wrapping_add(1))
            };
            let bound = match ck {
                CmpKind::Ult if !signed && cl == Some(init_val) => Some(rr),
                CmpKind::Ugt if !signed && cr == Some(init_val) => Some(rl),
                CmpKind::Ne if !signed && init_val == 0 && cl == Some(0) => Some(rr),
                CmpKind::Ne if !signed && init_val == 0 && cr == Some(0) => Some(rl),
                CmpKind::Ule if !signed && succ.is_some() && cl == succ => Some(rr),
                CmpKind::Uge if !signed && succ.is_some() && cr == succ => Some(rl),
                CmpKind::Lt if signed && cl == Some(init_val) => Some(rr),
                CmpKind::Gt if signed && cr == Some(init_val) => Some(rl),
                CmpKind::Le if signed && succ.is_some() && cl == succ => Some(rr),
                CmpKind::Ge if signed && succ.is_some() && cr == succ => Some(rl),
                _ => None,
            };
            bound.is_some_and(|b| {
                let mut leaves = Vec::new();
                collect_min_bound_leaves(func, b, &mut leaves);
                out.extend(leaves);
                true
            })
        }
        _ => false,
    }
}

fn is_pure_zero_trip_guard(
    func: &Function,
    spec: &TwoBufReduceSpec,
    pred: NodeId,
    cont_br: usize,
) -> bool {
    let mut pred_bounds = BTreeSet::new();
    if !collect_zero_trip_bounds(func, spec, pred, cont_br == 1, &mut pred_bounds, 0)
        || pred_bounds.is_empty()
    {
        return false;
    }
    let mut spec_bounds = BTreeSet::new();
    let mut leaves = Vec::new();
    for &bn in &spec.iv.bound_nodes {
        let r = resolve_to_root(func, &spec.loc, bn).unwrap_or(bn);
        leaves.clear();
        collect_min_bound_leaves(func, r, &mut leaves);
        spec_bounds.extend(leaves.iter().copied());
    }
    pred_bounds == spec_bounds
}

fn region_has_effect(
    func: &Function,
    reg_id: crate::ir::RegionId,
    allow_out_buf: Option<u8>,
) -> bool {
    func.regions[reg_id]
        .nodes
        .iter()
        .any(|&n| match func.nodes[n].op {
            Op::Store { buf, .. } => allow_out_buf != Some(buf),
            Op::HostEffect { .. } | Op::Alloc { .. } | Op::Free { .. } => true,
            _ => false,
        })
}

pub(super) fn emit_twobuf_entry_guards(
    ctx: &mut LowerCtx,
    func: &Function,
    spec: &TwoBufReduceSpec,
    map: &RegMap,
) -> Option<OuterGuardState> {
    let is_cos3_out = spec.op == TwoBufReduceOp::Cosine3U8I32
        && spec.out_buf.is_some()
        && spec.acc_slots.len() == 3;
    let elide_eligible =
        (spec.op.is_fp_assoc() || spec.epilogue == TwoBufPostEpilogue::NegI32 || is_cos3_out)
            && spec.loc.outer_gamma_chain.len() == 1
            && spec.loc.post_exit_gammas.is_empty()
            && (spec.out_buf.is_none() || is_cos3_out)
            && !spec.acc_slots.is_empty();
    if elide_eligible
        && let Some((gamma_id, cont_br)) = spec.loc.outer_gamma_chain.first().copied()
        && let Op::Gamma {
            pred,
            inputs,
            branches,
            ..
        } = &func.nodes[gamma_id].op
        && let Some(&early_reg_id) = branches.get(1 - cont_br)
        && let Some(&cont_reg_id) = branches.get(cont_br)
        && !region_has_effect(func, func.root_region, spec.out_buf)
        && !region_has_effect(func, cont_reg_id, None)
        && func.regions[early_reg_id]
            .nodes
            .iter()
            .all(|&n| matches!(func.nodes[n].op, Op::ConstInt(_) | Op::ConstF32(_)))
        && is_pure_zero_trip_guard(func, spec, *pred, cont_br)
    {
        let all_slots_match = spec.acc_slots.iter().all(|&acc_slot| {
            let Some(out_idx) = func.regions[cont_reg_id].results.iter().position(|&r| {
                matches!(
                    func.nodes[r].op,
                    Op::Project { owner, index }
                        if owner == spec.loc.theta_node && index == acc_slot
                )
            }) else {
                return false;
            };
            let Some(&early_res) = func.regions[early_reg_id].results.get(out_idx) else {
                return false;
            };
            let Some(init_acc) = eval_init_acc_opt(func, spec, acc_slot) else {
                return false;
            };
            let early_acc = if let Op::RegionArg { region, index } = func.nodes[early_res].op
                && region == early_reg_id
            {
                let Some(&inp) = inputs.get(index) else {
                    return false;
                };
                inp
            } else {
                early_res
            };
            match (&func.nodes[early_acc].op, &func.nodes[init_acc].op) {
                (Op::ConstInt(a), Op::ConstInt(b)) => a == b,
                (Op::ConstF32(a), Op::ConstF32(b)) => a == b,
                _ => false,
            }
        });
        if all_slots_match {
            let entry_blk = ctx.new_block(func.root_region, false, false);
            let mut aliases = BTreeMap::new();
            let cont_reg = &func.regions[cont_reg_id];
            for (i, &inp) in inputs.iter().enumerate() {
                if !func.nodes[inp].ty.is_mem_token() {
                    aliases.insert(cont_reg.arguments[i], inp);
                }
            }
            return Some(OuterGuardState {
                aliases,
                cache: BTreeMap::new(),
                entry_allocs: Vec::new(),
                fail_sites: Vec::new(),
                fail_cache_gprs: Vec::new(),
                loop_pre_blk: entry_blk,
            });
        }
    }
    if (spec.op.is_fp_assoc() || spec.epilogue == TwoBufPostEpilogue::NegI32)
        && !spec.loc.outer_gamma_chain.is_empty()
    {
        return None;
    }
    OuterGuardState::emit_entry_guards(ctx, func, &spec.loc, map)
}

pub(super) struct TwoBufVecScaffold {
    pub(super) ctx: LowerCtx,
    pub(super) guard_state: OuterGuardState,
    pub(super) pre_blk: usize,
    pub(super) vec_pre_blk: usize,
    pub(super) vec_main_blk: usize,
    pub(super) v1_hdr: usize,
    pub(super) v1_blk: usize,
    pub(super) hred_blk: usize,
    pub(super) tail_hdr_blk: usize,
    pub(super) tail_blk: usize,
    pub(super) exit_blk: usize,
    pub(super) r_lim: PhysReg,
    pub(super) r_i: PhysReg,
    pub(super) r_vec_end: PhysReg,
}

pub(super) fn init_twobuf_vec_scaffold(
    func: &Function,
    map: &RegMap,
    spec: &TwoBufReduceSpec,
    small_step: i64,
    init_i32_slot: Option<usize>,
) -> Option<(TwoBufVecScaffold, Option<PhysReg>)> {
    let (root_id, body_id) = (func.root_region, spec.loc.theta_body);
    let mut ctx = LowerCtx::new(func, map);
    let mut guard_state = emit_twobuf_entry_guards(&mut ctx, func, spec, map)?;
    let pre_blk = guard_state.loop_pre_blk;
    let vec_pre_blk = ctx.new_block(root_id, false, false);
    let vec_main_blk = ctx.new_block(body_id, true, true);
    let v1_hdr = ctx.new_block(root_id, false, false);
    let v1_blk = ctx.new_block(body_id, true, true);
    let hred_blk = ctx.new_block(root_id, false, false);
    let tail_hdr_blk = ctx.new_block(root_id, false, false);
    let tail_blk = ctx.new_block(body_id, true, true);
    let exit_blk = ctx.new_block(root_id, false, false);

    let r_lim = materialize_bound_nodes(
        &mut ctx,
        func,
        &spec.iv.bound_nodes,
        spec.iv.signed_cmp,
        pre_blk,
        map,
        &mut guard_state.cache,
        &guard_state.aliases,
    )?;
    let r_acc = if let Some(slot) = init_i32_slot {
        let acc = materialize_init_acc(
            &mut ctx,
            func,
            eval_init_acc_opt(func, spec, slot),
            pre_blk,
            map,
            &mut guard_state.cache,
        )?;
        guard_state.release_pre_cache(&mut ctx, &[r_lim, acc]);
        Some(acc)
    } else {
        guard_state.release_pre_cache(&mut ctx, &[r_lim]);
        None
    };
    ctx.release_scalar_params_except(&live_scalar_param_gprs(func, &spec.loc, map));

    let (r_i, r_vec_end) = (ctx.alloc_gpr()?, ctx.alloc_gpr()?);
    if spec.iv.signed_cmp {
        ctx.emit_steps(pre_blk, &[CmpBr(CmpKind::Lt, r_lim, Imm(0), exit_blk)]);
    }
    ctx.mov_imm(pre_blk, r_i, spec.iv.init_val);
    emit_vec_precheck(
        &mut ctx,
        pre_blk,
        r_i,
        r_lim,
        r_vec_end,
        spec.iv.init_val,
        small_step,
        tail_hdr_blk,
    );
    let scaffold = TwoBufVecScaffold {
        ctx,
        guard_state,
        pre_blk,
        vec_pre_blk,
        vec_main_blk,
        v1_hdr,
        v1_blk,
        hred_blk,
        tail_hdr_blk,
        tail_blk,
        exit_blk,
        r_lim,
        r_i,
        r_vec_end,
    };
    Some((scaffold, r_acc))
}

pub(super) fn emit_twobuf_vec_loops(
    sc: &mut TwoBufVecScaffold,
    big_step: i64,
    small_step: i64,
    emit_big: impl FnOnce(&mut LowerCtx, usize, PhysReg),
    emit_small: impl FnOnce(&mut LowerCtx, usize, PhysReg),
) {
    let (r_i, r_lim, r_vec_end) = (sc.r_i, sc.r_lim, sc.r_vec_end);
    sc.ctx.emit_steps(
        sc.vec_pre_blk,
        &[
            Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Reg(r_i), E::U64),
            CmpBr(CmpKind::Ult, r_vec_end, Imm(big_step), sc.v1_hdr),
            Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Imm(big_step), E::U64),
        ],
    );
    emit_big(&mut sc.ctx, sc.vec_main_blk, r_i);
    sc.ctx.emit_steps(
        sc.vec_main_blk,
        &[
            Alu(S::Scalar64, A::Add, r_i, r_i, Imm(big_step), E::U64),
            CmpBr(CmpKind::Ule, r_i, Reg(r_vec_end), sc.vec_main_blk),
        ],
    );
    sc.ctx.emit_steps(
        sc.v1_hdr,
        &[
            Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Reg(r_i), E::U64),
            CmpBr(CmpKind::Ult, r_vec_end, Imm(small_step), sc.hred_blk),
            Alu(
                S::Scalar64,
                A::Sub,
                r_vec_end,
                r_lim,
                Imm(small_step),
                E::U64,
            ),
        ],
    );
    emit_small(&mut sc.ctx, sc.v1_blk, r_i);
    sc.ctx.emit_steps(
        sc.v1_blk,
        &[
            Alu(S::Scalar64, A::Add, r_i, r_i, Imm(small_step), E::U64),
            CmpBr(CmpKind::Ule, r_i, Reg(r_vec_end), sc.v1_blk),
        ],
    );
    sc.ctx.free_gpr(r_vec_end);
    sc.ctx.emit_steps(
        sc.tail_hdr_blk,
        &[CmpBr(CmpKind::Uge, r_i, Reg(r_lim), sc.exit_blk)],
    );
}

fn emit_u8_i32_chunk(
    ctx: &mut LowerCtx,
    blk: usize,
    spec: &TwoBufReduceSpec,
    r_i: PhysReg,
    disp: i32,
    v_zero: PhysReg,
    v_acc: PhysReg,
    v_tmp: [PhysReg; 6],
) {
    let [v_a16, v_b16, v_la, v_lb, v_ha, v_hb] = v_tmp;
    ctx.emit_steps(
        blk,
        &[
            LoadExtend(
                S::VecI16x16,
                v_a16,
                spec.buf_a,
                Some(r_i),
                disp,
                E::U8,
                E::U16,
                16,
            ),
            LoadExtend(
                S::VecI16x16,
                v_b16,
                spec.buf_b,
                Some(r_i),
                disp,
                E::U8,
                E::U16,
                16,
            ),
            Pack(
                S::VecI32x8,
                OPC_VPUNPCKLWD,
                1,
                v_la,
                v_a16,
                v_zero,
                E::U16,
                E::I32,
            ),
            Pack(
                S::VecI32x8,
                OPC_VPUNPCKLWD,
                1,
                v_lb,
                v_b16,
                v_zero,
                E::U16,
                E::I32,
            ),
            Pack(
                S::VecI32x8,
                OPC_VPUNPCKHWD,
                1,
                v_ha,
                v_a16,
                v_zero,
                E::U16,
                E::I32,
            ),
            Pack(
                S::VecI32x8,
                OPC_VPUNPCKHWD,
                1,
                v_hb,
                v_b16,
                v_zero,
                E::U16,
                E::I32,
            ),
        ],
    );
    if spec.op == TwoBufReduceOp::SubSqU8I32 {
        ctx.emit_steps(
            blk,
            &[
                Alu(S::VecI32x8, A::Sub, v_la, v_la, Reg(v_lb), E::I32),
                Alu(S::VecI32x8, A::Sub, v_ha, v_ha, Reg(v_hb), E::I32),
                Alu(S::VecI32x8, A::Mul, v_la, v_la, Reg(v_la), E::I32),
                Alu(S::VecI32x8, A::Mul, v_ha, v_ha, Reg(v_ha), E::I32),
            ],
        );
    } else {
        ctx.emit_steps(
            blk,
            &[
                Alu(S::VecI32x8, A::Mul, v_la, v_la, Reg(v_lb), E::I32),
                Alu(S::VecI32x8, A::Mul, v_ha, v_ha, Reg(v_hb), E::I32),
            ],
        );
    }
    ctx.emit_steps(
        blk,
        &[
            Alu(S::VecI32x8, A::Add, v_acc, v_acc, Reg(v_la), E::I32),
            Alu(S::VecI32x8, A::Add, v_acc, v_acc, Reg(v_ha), E::I32),
        ],
    );
}

fn lower_u8_i32_reduce(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    spec: &TwoBufReduceSpec,
) -> Option<LoweredFunction> {
    let acc_slot = *spec.acc_slots.first()?;
    let (mut sc, r_acc_opt) = init_twobuf_vec_scaffold(func, map, spec, 16, Some(acc_slot))?;
    let r_acc = r_acc_opt?;

    let (v_zero, v_acc0, v_acc1) = (
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
    );
    let v_tmp = [
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
    ];
    sc.ctx.bcast_seq(
        sc.vec_pre_blk,
        S::VecI32x8,
        E::I32,
        8,
        &[(v_zero, Imm(0)), (v_acc0, Imm(0)), (v_acc1, Imm(0))],
    );
    emit_twobuf_vec_loops(
        &mut sc,
        32,
        16,
        |ctx, blk, r_i| {
            emit_u8_i32_chunk(ctx, blk, spec, r_i, 0, v_zero, v_acc0, v_tmp);
            emit_u8_i32_chunk(ctx, blk, spec, r_i, 16, v_zero, v_acc1, v_tmp);
        },
        |ctx, blk, r_i| emit_u8_i32_chunk(ctx, blk, spec, r_i, 0, v_zero, v_acc0, v_tmp),
    );

    let r_tmp = sc.ctx.alloc_gpr()?;
    sc.ctx.emit_steps(
        sc.hred_blk,
        &[
            Alu(S::VecI32x8, A::Add, v_acc0, v_acc0, Reg(v_acc1), E::I32),
            HReduce(S::VecI32x8, r_tmp, v_acc0, v_tmp[0], v_tmp[1], E::I32),
            Alu(S::Scalar32, A::Add, r_acc, r_acc, Reg(r_tmp), E::I32),
        ],
    );
    sc.ctx.vzeroupper(sc.hred_blk);
    sc.ctx.free_gpr(r_tmp);

    let (r_i, r_lim, tail_blk, exit_blk) = (sc.r_i, sc.r_lim, sc.tail_blk, sc.exit_blk);
    let (r_t0, r_t1) = (sc.ctx.alloc_gpr()?, sc.ctx.alloc_gpr()?);
    sc.ctx.emit_steps(
        tail_blk,
        &[
            Load(S::Scalar64, r_t0, spec.buf_a, Some(r_i), 0, E::U8, 1),
            Load(S::Scalar64, r_t1, spec.buf_b, Some(r_i), 0, E::U8, 1),
        ],
    );
    if spec.op == TwoBufReduceOp::SubSqU8I32 {
        sc.ctx.emit_steps(
            tail_blk,
            &[
                Alu(S::Scalar32, A::Sub, r_t0, r_t0, Reg(r_t1), E::I32),
                Alu(S::Scalar32, A::Mul, r_t0, r_t0, Reg(r_t0), E::I32),
            ],
        );
    } else {
        sc.ctx.emit_steps(
            tail_blk,
            &[Alu(S::Scalar32, A::Mul, r_t0, r_t0, Reg(r_t1), E::I32)],
        );
    }
    sc.ctx.emit_steps(
        tail_blk,
        &[
            Alu(S::Scalar32, A::Add, r_acc, r_acc, Reg(r_t0), E::I32),
            Alu(S::Scalar64, A::Add, r_i, r_i, Imm(1), E::U64),
            CmpBr(CmpKind::Ult, r_i, Reg(r_lim), tail_blk),
        ],
    );
    sc.ctx.free_gpr(r_t0);
    sc.ctx.free_gpr(r_t1);
    sc.ctx.free_gpr(r_i);
    sc.ctx.free_gpr(r_lim);

    let mut end_blk = exit_blk;
    let mut final_rets = vec![r_acc];
    let non_mem_rets = func.return_tys.iter().filter(|t| !t.is_mem_token()).count();
    let needs_outer = !spec.loc.post_exit_gammas.is_empty()
        || (!spec.loc.outer_gamma_chain.is_empty()
            && spec.epilogue == TwoBufPostEpilogue::IdentityI32)
        || non_mem_rets != final_rets.len();
    if needs_outer {
        if spec.epilogue != TwoBufPostEpilogue::IdentityI32 {
            return None;
        }
        let slot_regs = vec![(acc_slot, r_acc)];
        (end_blk, final_rets) = eval_outer_and_root_results(
            &mut sc.ctx,
            func,
            &spec.loc,
            exit_blk,
            map,
            &slot_regs,
            &sc.guard_state.aliases,
        )?;
        if final_rets.len() == 1 && func.return_tys == [E::I32] {
            let r_ret = final_rets[0];
            let sx = LoweredOp::Cast {
                dst: r_ret,
                src: r_ret,
                from: E::I32,
                to: E::I32,
                signed: true,
            };
            sc.ctx.emit(end_blk, sx, S::Scalar64);
        }
    } else {
        if spec.epilogue == TwoBufPostEpilogue::NegI32 {
            sc.ctx
                .emit_steps(exit_blk, &[Unary(UnaryKind::Neg, r_acc, r_acc, E::I32)]);
        }
        let sx = LoweredOp::Cast {
            dst: r_acc,
            src: r_acc,
            from: E::I32,
            to: E::I32,
            signed: true,
        };
        sc.ctx.emit(exit_blk, sx, S::Scalar64);
    }

    finalize_with_guards_opt(
        sc.ctx,
        func,
        &spec.loc,
        map,
        profile,
        S::VecI32x8,
        end_blk,
        final_rets,
        Some(&sc.guard_state),
        false,
    )
}

fn lower_cosine3_u8_i32(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    spec: &TwoBufReduceSpec,
) -> Option<LoweredFunction> {
    if spec.acc_slots.len() != 3 {
        return None;
    }
    let (s_dot, s_n1, s_n2) = (spec.acc_slots[0], spec.acc_slots[1], spec.acc_slots[2]);
    let (root_id, body_id) = (func.root_region, spec.loc.theta_body);
    let mut ctx = LowerCtx::new(func, map);
    let mut guard_state = emit_twobuf_entry_guards(&mut ctx, func, spec, map)?;
    let pre_blk = guard_state.loop_pre_blk;
    let vec_pre_blk = ctx.new_block(root_id, false, false);
    let vec_blk = ctx.new_block(body_id, true, true);
    let hred_blk = ctx.new_block(root_id, false, false);
    let tail_hdr_blk = ctx.new_block(root_id, false, false);
    let tail_blk = ctx.new_block(body_id, true, true);
    let exit_blk = ctx.new_block(root_id, false, false);

    let r_lim = materialize_bound_nodes(
        &mut ctx,
        func,
        &spec.iv.bound_nodes,
        spec.iv.signed_cmp,
        pre_blk,
        map,
        &mut guard_state.cache,
        &guard_state.aliases,
    )?;
    let r_dot = materialize_init_acc(
        &mut ctx,
        func,
        eval_init_acc_opt(func, spec, s_dot),
        pre_blk,
        map,
        &mut guard_state.cache,
    )?;
    let r_n1 = materialize_init_acc(
        &mut ctx,
        func,
        eval_init_acc_opt(func, spec, s_n1),
        pre_blk,
        map,
        &mut guard_state.cache,
    )?;
    let r_n2 = materialize_init_acc(
        &mut ctx,
        func,
        eval_init_acc_opt(func, spec, s_n2),
        pre_blk,
        map,
        &mut guard_state.cache,
    )?;
    guard_state.release_pre_cache(&mut ctx, &[r_lim, r_dot, r_n1, r_n2]);
    ctx.release_scalar_params_except(&live_scalar_param_gprs(func, &spec.loc, map));

    let (r_i, r_vec_end) = (ctx.alloc_gpr()?, ctx.alloc_gpr()?);
    if spec.iv.signed_cmp {
        ctx.emit_steps(pre_blk, &[CmpBr(CmpKind::Lt, r_lim, Imm(0), exit_blk)]);
    }
    ctx.mov_imm(pre_blk, r_i, spec.iv.init_val);
    emit_vec_precheck(
        &mut ctx,
        pre_blk,
        r_i,
        r_lim,
        r_vec_end,
        spec.iv.init_val,
        16,
        tail_hdr_blk,
    );

    let (v_zero, v_dot, v_n1, v_n2) = (
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
    );
    let (v_a16, v_b16, v_la, v_lb, v_ha, v_hb) = (
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
    );
    ctx.bcast_seq(
        vec_pre_blk,
        S::VecI32x8,
        E::I32,
        8,
        &[
            (v_zero, Imm(0)),
            (v_dot, Imm(0)),
            (v_n1, Imm(0)),
            (v_n2, Imm(0)),
        ],
    );
    ctx.emit_steps(
        vec_blk,
        &[
            LoadExtend(
                S::VecI16x16,
                v_a16,
                spec.buf_a,
                Some(r_i),
                0,
                E::U8,
                E::U16,
                16,
            ),
            LoadExtend(
                S::VecI16x16,
                v_b16,
                spec.buf_b,
                Some(r_i),
                0,
                E::U8,
                E::U16,
                16,
            ),
            Pack(
                S::VecI32x8,
                OPC_VPUNPCKLWD,
                1,
                v_la,
                v_a16,
                v_zero,
                E::U16,
                E::I32,
            ),
            Pack(
                S::VecI32x8,
                OPC_VPUNPCKLWD,
                1,
                v_lb,
                v_b16,
                v_zero,
                E::U16,
                E::I32,
            ),
            Pack(
                S::VecI32x8,
                OPC_VPUNPCKHWD,
                1,
                v_ha,
                v_a16,
                v_zero,
                E::U16,
                E::I32,
            ),
            Pack(
                S::VecI32x8,
                OPC_VPUNPCKHWD,
                1,
                v_hb,
                v_b16,
                v_zero,
                E::U16,
                E::I32,
            ),
            Alu(S::VecI32x8, A::Mul, v_a16, v_la, Reg(v_lb), E::I32),
            Alu(S::VecI32x8, A::Mul, v_b16, v_ha, Reg(v_hb), E::I32),
            Alu(S::VecI32x8, A::Add, v_dot, v_dot, Reg(v_a16), E::I32),
            Alu(S::VecI32x8, A::Add, v_dot, v_dot, Reg(v_b16), E::I32),
            Alu(S::VecI32x8, A::Mul, v_la, v_la, Reg(v_la), E::I32),
            Alu(S::VecI32x8, A::Mul, v_ha, v_ha, Reg(v_ha), E::I32),
            Alu(S::VecI32x8, A::Add, v_n1, v_n1, Reg(v_la), E::I32),
            Alu(S::VecI32x8, A::Add, v_n1, v_n1, Reg(v_ha), E::I32),
            Alu(S::VecI32x8, A::Mul, v_lb, v_lb, Reg(v_lb), E::I32),
            Alu(S::VecI32x8, A::Mul, v_hb, v_hb, Reg(v_hb), E::I32),
            Alu(S::VecI32x8, A::Add, v_n2, v_n2, Reg(v_lb), E::I32),
            Alu(S::VecI32x8, A::Add, v_n2, v_n2, Reg(v_hb), E::I32),
            Alu(S::Scalar64, A::Add, r_i, r_i, Imm(16), E::U64),
            CmpBr(CmpKind::Ule, r_i, Reg(r_vec_end), vec_blk),
        ],
    );

    ctx.free_gpr(r_vec_end);
    let r_tmp = ctx.alloc_gpr()?;
    for (v_acc, r_acc) in [(v_dot, r_dot), (v_n1, r_n1), (v_n2, r_n2)] {
        ctx.emit_steps(
            hred_blk,
            &[
                HReduce(S::VecI32x8, r_tmp, v_acc, v_la, v_lb, E::I32),
                Alu(S::Scalar32, A::Add, r_acc, r_acc, Reg(r_tmp), E::I32),
            ],
        );
    }
    ctx.vzeroupper(hred_blk);
    ctx.free_gpr(r_tmp);

    ctx.emit_steps(
        tail_hdr_blk,
        &[CmpBr(CmpKind::Uge, r_i, Reg(r_lim), exit_blk)],
    );
    let (r_t0, r_t1) = (ctx.alloc_gpr()?, ctx.alloc_gpr()?);
    ctx.emit_steps(
        tail_blk,
        &[
            Load(S::Scalar64, r_t0, spec.buf_a, Some(r_i), 0, E::U8, 1),
            Load(S::Scalar64, r_t1, spec.buf_b, Some(r_i), 0, E::U8, 1),
            Alu(S::Scalar32, A::Mul, r_t0, r_t0, Reg(r_t1), E::I32),
            Alu(S::Scalar32, A::Add, r_dot, r_dot, Reg(r_t0), E::I32),
            Alu(S::Scalar32, A::Mul, r_t1, r_t1, Reg(r_t1), E::I32),
            Alu(S::Scalar32, A::Add, r_n2, r_n2, Reg(r_t1), E::I32),
            Load(S::Scalar64, r_t0, spec.buf_a, Some(r_i), 0, E::U8, 1),
            Alu(S::Scalar32, A::Mul, r_t0, r_t0, Reg(r_t0), E::I32),
            Alu(S::Scalar32, A::Add, r_n1, r_n1, Reg(r_t0), E::I32),
            Alu(S::Scalar64, A::Add, r_i, r_i, Imm(1), E::U64),
            CmpBr(CmpKind::Ult, r_i, Reg(r_lim), tail_blk),
        ],
    );
    ctx.free_gpr(r_t0);
    ctx.free_gpr(r_t1);
    ctx.free_gpr(r_i);
    ctx.free_gpr(r_lim);

    let rets = if let Some(ob) = spec.out_buf {
        ctx.emit_steps(
            exit_blk,
            &[
                Store(S::Scalar32, ob, None, 0, r_dot, E::I32, 1),
                Store(S::Scalar32, ob, None, 4, r_n1, E::I32, 1),
                Store(S::Scalar32, ob, None, 8, r_n2, E::I32, 1),
            ],
        );
        Vec::new()
    } else {
        let zx_dot = LoweredOp::Cast {
            dst: r_dot,
            src: r_dot,
            from: E::I32,
            to: E::U32,
            signed: false,
        };
        let zx_n1 = LoweredOp::Cast {
            dst: r_n1,
            src: r_n1,
            from: E::I32,
            to: E::U32,
            signed: false,
        };
        let sx_n2 = LoweredOp::Cast {
            dst: r_n2,
            src: r_n2,
            from: E::I32,
            to: E::I32,
            signed: true,
        };
        ctx.emit(exit_blk, zx_dot, S::Scalar64);
        ctx.emit(exit_blk, zx_n1, S::Scalar64);
        ctx.emit(exit_blk, sx_n2, S::Scalar64);
        ctx.emit_steps(
            exit_blk,
            &[
                Alu(S::Scalar64, A::Shl, r_n1, r_n1, Imm(32), E::U64),
                Alu(S::Scalar64, A::Or, r_dot, r_dot, Reg(r_n1), E::U64),
            ],
        );
        vec![r_dot, r_n2]
    };

    finalize_with_guards_opt(
        ctx,
        func,
        &spec.loc,
        map,
        profile,
        S::VecI32x8,
        exit_blk,
        rets,
        Some(&guard_state),
        false,
    )
}
