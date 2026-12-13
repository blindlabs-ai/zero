//! Lean-locked Tri-Regime `GuardedSafeBailout` synthesis (`lean/ZeroGuardedBailoutSpec.lean`).

mod build;
mod collect;
mod local_split;
mod materialize;
mod split;

use std::collections::BTreeMap;
use std::rc::Rc;

use crate::ir::{DangerSignal, ElemTy, Function, NodeId, Op, RegionId, RegionKind, RvsdgModule};
use crate::opt::fixpoint::audit_fast::FastLiveness;
use crate::opt::fixpoint::{self, FunctionFixpoint};
use crate::opt::ir_util::remap_op_ids;

pub(super) const MAX_POST_SPLIT_NODES: usize = 4096;

/// Exact SHA-256 hex digest of `lean/ZeroGuardedBailoutSpec.lean`
/// verified by Lean 4.36.0 + `lean4checker`.
pub const LEAN_GUARDED_BAILOUT_SHA256: &str =
    "edd256954c16a39af501f259e89616d1a1784e8229fcbcb523edd1bd3263a34c";

/// Dedicated deterministic `Op::HostEffect` tag emitted in `fail_closed_bailout`.
pub const GUARDED_BAILOUT_HOST_TAG: u16 = 0xBA11;

/// Disjoint Tri-Regime safety classification matching `ZeroGuardedBailoutSpec.Regime`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VerificationRegime {
    UncondProven,
    GuardedSafeBailout,
    UnprovenOpaque,
}

/// Synthesis outcome and certified guarded function returned by `synthesize_guarded_bailout`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuardedBailoutReport {
    pub regime: VerificationRegime,
    pub guard_count: usize,
    pub guarded_fn: Option<Function>,
    pub residual_obligations: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum LenTarget {
    Static(usize),
    BufSlice(u8),
    Node(NodeId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum PrecondAtom {
    BoolExpr {
        orig_cond: NodeId,
        needs_arg_passthrough: bool,
    },
    Bounds {
        idx: NodeId,
        len: LenTarget,
    },
    UpperBound {
        max_idx: i64,
        len: LenTarget,
    },
    Divisor {
        num: Option<NodeId>,
        den: NodeId,
        ty: ElemTy,
    },
    DivisorPositive {
        den: NodeId,
        ty: ElemTy,
    },
    Shift {
        shift: NodeId,
        width: u8,
    },
    NoAddSubOverflow {
        a: NodeId,
        b: NodeId,
        ty: ElemTy,
        is_sub: bool,
    },
    NoMulOverflow {
        a: NodeId,
        b: NodeId,
        ty: ElemTy,
    },
    NotMin {
        val: NodeId,
        ty: ElemTy,
    },
}

fn verify_with_tcb_fix_prevalidated(
    func: &Function,
    lv: Option<Rc<FastLiveness>>,
) -> Result<FunctionFixpoint, DangerSignal> {
    let fix = match lv {
        Some(l) => fixpoint::analyze_function_prevalidated_with_lv(func, l)?,
        None => fixpoint::analyze_function_prevalidated(func)?,
    };
    let module = RvsdgModule {
        name: func.name.clone(),
        functions: vec![func.clone()],
        entry: 0,
    };
    let _ = crate::tcb::check_safety(&module, &fix.witness)?;
    Ok(fix)
}

fn verify_guarded_fn(func: &Function, run_tcb: bool) -> Result<FunctionFixpoint, DangerSignal> {
    func.validate()?;
    if run_tcb {
        verify_with_tcb_fix_prevalidated(func, None)
    } else {
        fixpoint::analyze_function_prevalidated(func)
    }
}

fn opaque_report(residual: usize) -> GuardedBailoutReport {
    GuardedBailoutReport {
        regime: VerificationRegime::UnprovenOpaque,
        guard_count: 0,
        guarded_fn: None,
        residual_obligations: residual.max(1),
    }
}

fn synthesize_guarded_bailout_core(
    func: &Function,
    skip_precheck: bool,
) -> (GuardedBailoutReport, Option<FunctionFixpoint>) {
    if !skip_precheck && func.validate().is_err() {
        return (opaque_report(1), None);
    }
    if skip_precheck && func.nodes.len() > MAX_POST_SPLIT_NODES {
        return (opaque_report(count_safety_sites(func)), None);
    }
    let lv = Rc::new(FastLiveness::compute(func));
    if !skip_precheck && let Ok(fix) = verify_with_tcb_fix_prevalidated(func, Some(Rc::clone(&lv)))
    {
        return (
            GuardedBailoutReport {
                regime: VerificationRegime::UncondProven,
                guard_count: 0,
                guarded_fn: None,
                residual_obligations: 0,
            },
            Some(fix),
        );
    }
    if func.nodes.len() > MAX_POST_SPLIT_NODES {
        return (opaque_report(count_safety_sites(func)), None);
    }
    let run_tcb = !skip_precheck;
    if let Ok(atoms) = collect::collect_precond_atoms(func, &lv)
        && !atoms.is_empty()
        && let Ok((guarded_fn, guard_count)) = build::build_guarded_function(func, &atoms, &lv)
        && let Ok(fix) = verify_guarded_fn(&guarded_fn, run_tcb)
    {
        return (
            GuardedBailoutReport {
                regime: VerificationRegime::GuardedSafeBailout,
                guard_count,
                guarded_fn: Some(guarded_fn),
                residual_obligations: 0,
            },
            Some(fix),
        );
    }
    if let Some((local_fn, local_splits, local_lv)) =
        local_split::try_local_post_host_bailout_split(func, true)
    {
        let local_ok = if run_tcb {
            verify_with_tcb_fix_prevalidated(&local_fn, Some(Rc::clone(&local_lv)))
        } else {
            fixpoint::analyze_function_prevalidated_with_lv(&local_fn, Rc::clone(&local_lv))
        };
        if let Ok(fix) = local_ok {
            return (
                GuardedBailoutReport {
                    regime: VerificationRegime::GuardedSafeBailout,
                    guard_count: local_splits,
                    guarded_fn: Some(local_fn),
                    residual_obligations: 0,
                },
                Some(fix),
            );
        }
        if let Ok(atoms) = collect::collect_precond_atoms(&local_fn, &local_lv)
            && !atoms.is_empty()
            && let Ok((guarded_fn, entry_guards)) =
                build::build_guarded_function(&local_fn, &atoms, &local_lv)
            && let Ok(fix) = verify_guarded_fn(&guarded_fn, run_tcb)
        {
            return (
                GuardedBailoutReport {
                    regime: VerificationRegime::GuardedSafeBailout,
                    guard_count: local_splits + entry_guards,
                    guarded_fn: Some(guarded_fn),
                    residual_obligations: 0,
                },
                Some(fix),
            );
        }
    }
    (opaque_report(count_safety_sites(func)), None)
}

/// Synthesizes a Lean-locked `GuardedSafeBailout` wrapper when `func` fails
/// unconditional `zero_tcb::check_safety` due to guardable entry preconditions.
pub fn synthesize_guarded_bailout(func: &Function) -> GuardedBailoutReport {
    synthesize_guarded_bailout_core(func, false).0
}

/// Synthesizes a `GuardedSafeBailout` wrapper after `fixpoint::analyze_function(func)`
/// already failed, skipping the redundant pre-check and returning the certified
/// `FunctionFixpoint` of `guarded_fn` for direct pipeline reuse.
pub(crate) fn synthesize_guarded_bailout_after_fail(
    func: &Function,
) -> (GuardedBailoutReport, Option<FunctionFixpoint>) {
    synthesize_guarded_bailout_core(func, true)
}

fn count_safety_sites(func: &Function) -> usize {
    func.regions
        .iter()
        .flat_map(|r| r.nodes.iter())
        .filter(|&&nid| {
            let n = &func.nodes[nid];
            matches!(
                n.op,
                Op::SafetyAssert { .. }
                    | Op::Load { .. }
                    | Op::Store { .. }
                    | Op::Init { .. }
                    | Op::BoundsCheck { .. }
                    | Op::Div(..)
                    | Op::Rem(..)
                    | Op::Shl(..)
                    | Op::Shr(..)
                    | Op::Ushr(..)
            ) || (n.checked_overflow && n.ty.is_int())
        })
        .count()
        .max(1)
}

pub(super) fn and_fold_balanced(dst: &mut Function, region: RegionId, nodes: &[NodeId]) -> NodeId {
    if nodes.len() == 1 {
        return nodes[0];
    }
    let mid = nodes.len() / 2;
    let lhs = and_fold_balanced(dst, region, &nodes[..mid]);
    let rhs = and_fold_balanced(dst, region, &nodes[mid..]);
    dst.push_node(region, ElemTy::Bool, Op::BitAnd(lhs, rhs))
}

pub(super) fn push_bailout_body(
    dst: &mut Function,
    region: RegionId,
    mem_arg: NodeId,
    return_tys: &[ElemTy],
) {
    let host = dst.push_node(
        region,
        ElemTy::I64,
        Op::HostEffect {
            mem: mem_arg,
            op_tag: GUARDED_BAILOUT_HOST_TAG,
            args: Vec::new(),
        },
    );
    let results = return_tys
        .iter()
        .map(|&ty| match ty {
            ElemTy::I64 => host,
            ElemTy::I8
            | ElemTy::I16
            | ElemTy::I32
            | ElemTy::U8
            | ElemTy::U16
            | ElemTy::U32
            | ElemTy::U64 => dst.push_node(
                region,
                ty,
                Op::Cast {
                    val: host,
                    to: ty,
                    signed: ty.is_signed(),
                },
            ),
            ElemTy::Bool | ElemTy::Ptr => dst.push_node(region, ty, Op::ConstInt(0)),
            ElemTy::F32 => dst.push_node(region, ElemTy::F32, Op::ConstF32(0)),
            ElemTy::F64 => dst.push_node(region, ElemTy::F64, Op::ConstF64(0)),
            ElemTy::MemToken => mem_arg,
        })
        .collect();
    dst.set_results(region, results);
}

fn clone_subregion(
    src: &Function,
    src_reg: RegionId,
    dst: &mut Function,
    dst_parent: RegionId,
    kind: RegionKind,
    map: &mut [Option<NodeId>],
) -> RegionId {
    let dst_sub = dst.new_region(dst_parent, kind);
    for &src_arg in &src.regions[src_reg].arguments {
        let an = &src.nodes[src_arg];
        if let Some(slot) = map.get_mut(src_arg) {
            *slot = Some(dst.add_region_arg(dst_sub, an.ty, an.domain_hint));
        }
    }
    clone_region_into_slice(src, src_reg, dst, dst_sub, map);
    dst_sub
}

pub(super) fn clone_region_into(
    src: &Function,
    src_reg: RegionId,
    dst: &mut Function,
    dst_reg: RegionId,
    outer_map: &BTreeMap<NodeId, NodeId>,
) {
    let mut map = vec![None; src.nodes.len()];
    for (&k, &v) in outer_map {
        if let Some(slot) = map.get_mut(k) {
            *slot = Some(v);
        }
    }
    clone_region_into_slice(src, src_reg, dst, dst_reg, &mut map);
}

fn clone_region_into_slice(
    src: &Function,
    src_reg: RegionId,
    dst: &mut Function,
    dst_reg: RegionId,
    map: &mut [Option<NodeId>],
) {
    for &nid in &src.regions[src_reg].nodes {
        if map.get(nid).copied().flatten().is_some() {
            continue;
        }
        let node = &src.nodes[nid];
        let new_id = match &node.op {
            Op::Gamma {
                pred,
                inputs,
                branches,
                output_tys,
            } => {
                let new_inputs = inputs.iter().map(|id| map[*id].expect("mapped")).collect();
                let pred_mapped = map[*pred].expect("mapped");
                let new_branches = branches
                    .iter()
                    .enumerate()
                    .map(|(branch_idx, &br)| {
                        clone_subregion(
                            src,
                            br,
                            dst,
                            dst_reg,
                            RegionKind::GammaBranch {
                                gamma_node: 0,
                                branch_idx,
                            },
                            map,
                        )
                    })
                    .collect();
                dst.push_node(
                    dst_reg,
                    node.ty,
                    Op::Gamma {
                        pred: pred_mapped,
                        inputs: new_inputs,
                        branches: new_branches,
                        output_tys: output_tys.clone(),
                    },
                )
            }
            Op::Theta {
                inputs,
                body,
                output_tys,
            } => {
                let new_inputs = inputs.iter().map(|id| map[*id].expect("mapped")).collect();
                let dst_body = clone_subregion(
                    src,
                    *body,
                    dst,
                    dst_reg,
                    RegionKind::ThetaBody { theta_node: 0 },
                    map,
                );
                dst.push_node(
                    dst_reg,
                    node.ty,
                    Op::Theta {
                        inputs: new_inputs,
                        body: dst_body,
                        output_tys: output_tys.clone(),
                    },
                )
            }
            _ => {
                let mut new_op = node.op.clone();
                let _ = remap_op_ids(&mut new_op, |id| map[id].expect("mapped"));
                let id = dst.push_node_checked(dst_reg, node.ty, new_op, node.checked_overflow);
                dst.nodes[id].domain_hint = node.domain_hint;
                id
            }
        };
        if let Some(slot) = map.get_mut(nid) {
            *slot = Some(new_id);
        }
    }
    for (&op_id, &g_id) in &src.regions[src_reg].proof_guards {
        if let (Some(no), Some(ng)) = (
            map.get(op_id).copied().flatten(),
            map.get(g_id).copied().flatten(),
        ) {
            dst.bind_proof_guard(dst_reg, no, ng);
        }
    }
    dst.set_results(
        dst_reg,
        src.regions[src_reg]
            .results
            .iter()
            .map(|r| map[*r].expect("mapped"))
            .collect(),
    );
}
