//! Hot-Path / Cold-Exit `Op::Theta` splitting (`[HotPureLoopPath, ColdLoopExitHost] = 0`)
//! mirroring `lean/ZeroHotPathLoopSpec.lean`.

mod cascade;
mod classify;
mod rewrite;

use std::collections::BTreeMap;

use crate::ir::{DangerSignal, Function, NodeId, Op, RewriteTrace};
use crate::opt::aegraph::dce_compact;

pub use classify::classify_theta_hot_path;

#[derive(Clone, Debug)]
pub(super) struct ColdGammaPlan {
    pub gamma_node: NodeId,
    pub arms: Vec<ArmAction>,
}

#[derive(Clone, Debug)]
pub(super) enum ArmAction {
    PureHot,
    ColdLeafExit,
    Nested(Box<NestedColdCascade>),
}

#[derive(Clone, Debug)]
pub(super) struct NestedColdCascade {
    pub gamma_pos: usize,
    pub inner: ColdGammaPlan,
}

pub(super) enum HotPathPlan {
    PureWhole,
    Split(ColdGammaPlan),
    ImpureHotPath,
}

impl HotPathPlan {
    pub(super) fn to_public_class(&self) -> ThetaHotPathClass {
        match self {
            Self::PureWhole => ThetaHotPathClass::PureWhole,
            Self::ImpureHotPath => ThetaHotPathClass::ImpureHotPath,
            Self::Split(plan) => ThetaHotPathClass::PureHotPathColdExit {
                cold_exit_gamma: plan.gamma_node,
                cold_arm: plan
                    .arms
                    .iter()
                    .position(|a| !matches!(a, ArmAction::PureHot))
                    .unwrap_or(0),
                hot_arm: plan
                    .arms
                    .iter()
                    .position(|a| matches!(a, ArmAction::PureHot))
                    .unwrap_or(0),
            },
        }
    }
}

/// Structural classification of an `Op::Theta` loop with respect to `Op::HostEffect`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThetaHotPathClass {
    PureWhole,
    PureHotPathColdExit {
        cold_exit_gamma: NodeId,
        cold_arm: usize,
        hot_arm: usize,
    },
    ImpureHotPath,
}

/// Summary counts produced by [`split_pure_hot_path_cold_exit_thetas`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HotPathSplitReport {
    pub pure_whole: usize,
    pub split_hot_cold: usize,
    pub impure_hot_path: usize,
}

/// Rewrites every `PureHotPathColdExit` `Op::Theta` in `func` into a pure hot
/// inner `Theta` plus an outer post-loop `Op::Gamma` executing `cold_arm` once.
pub fn split_pure_hot_path_cold_exit_thetas(func: &mut Function) -> HotPathSplitReport {
    let mut report = HotPathSplitReport::default();
    if func.validate().is_err() {
        return report;
    }
    let root = func.root_region;
    let _ = rewrite::split_region_thetas(func, root, &mut report, None);
    if report.split_hot_cold > 0 {
        let mut trace = RewriteTrace::default();
        let _ = dce_compact(func, &mut trace);
    }
    report
}

pub(crate) fn try_split_for_opt_prevalidated(
    func: &Function,
) -> Result<Option<(Function, BTreeMap<NodeId, NodeId>)>, DangerSignal> {
    let has_cand = func.nodes.iter().any(|n| {
        matches!(n.op, Op::Theta { .. })
            && matches!(
                classify_theta_hot_path(func, n.id),
                ThetaHotPathClass::PureHotPathColdExit { .. }
            )
    });
    if !has_cand {
        return Ok(None);
    }
    let mut out = func.clone();
    let mut report = HotPathSplitReport::default();
    let mut dirty = vec![false; func.nodes.len()];
    let root = out.root_region;
    rewrite::split_region_thetas(&mut out, root, &mut report, Some(&mut dirty))?;
    if report.split_hot_cold == 0 {
        return Ok(None);
    }
    let mut trace = RewriteTrace::default();
    let remap = dce_compact(&mut out, &mut trace);
    out.validate()?;
    let mut out_to_in = BTreeMap::new();
    for (orig_id, &is_dirty) in dirty.iter().enumerate() {
        if !is_dirty
            && let Some(new_id) = remap.get(orig_id).and_then(|x| *x)
            && out.nodes.get(new_id).map(|n| n.region) == func.nodes.get(orig_id).map(|n| n.region)
        {
            out_to_in.insert(new_id, orig_id);
        }
    }
    Ok(Some((out, out_to_in)))
}
