//! Structural classifier for hot-path / cold-exit `Op::Theta` loops.

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId};

use super::{ArmAction, ColdGammaPlan, HotPathPlan, NestedColdCascade, ThetaHotPathClass};

const MAX_REGION_DEPTH: usize = 32;
const MAX_PRED_DEPTH: usize = 16;
const MAX_CASCADE_DEPTH: usize = 10;
const MAX_SEQ_GAMMAS: usize = 8;

/// Classifies `theta_id` inside `func` for hot-path / cold-exit splitting.
#[must_use]
pub fn classify_theta_hot_path(func: &Function, theta_id: NodeId) -> ThetaHotPathClass {
    classify_theta_hot_path_plan(func, theta_id).to_public_class()
}

pub(super) fn classify_theta_hot_path_plan(func: &Function, theta_id: NodeId) -> HotPathPlan {
    let Some(node) = func.nodes.get(theta_id) else {
        return HotPathPlan::ImpureHotPath;
    };
    let Op::Theta { inputs, body, .. } = &node.op else {
        return HotPathPlan::ImpureHotPath;
    };
    let Some(body_reg) = func.regions.get(*body) else {
        return HotPathPlan::ImpureHotPath;
    };
    if body_reg.arguments.len() != inputs.len() || body_reg.results.len() != inputs.len() + 1 {
        return HotPathPlan::ImpureHotPath;
    }
    match region_has_host_effect(func, *body, 0) {
        Some(false) => return HotPathPlan::PureWhole,
        Some(true) => {}
        None => return HotPathPlan::ImpureHotPath,
    }
    let Some(gammas) = find_impure_gammas(func, *body, 0) else {
        return HotPathPlan::ImpureHotPath;
    };
    let Some(cont_pred) = body_reg.results.first().copied() else {
        return HotPathPlan::ImpureHotPath;
    };
    let mut path = Vec::new();
    let mut first_plan = None;
    for &(_, gamma_nid) in &gammas {
        let Some(plan) = classify_gamma_plan(func, *body, gamma_nid, cont_pred, 0, &mut path)
        else {
            return HotPathPlan::ImpureHotPath;
        };
        if first_plan.is_none() {
            first_plan = Some(plan);
        }
    }
    match first_plan {
        Some(plan) => HotPathPlan::Split(plan),
        None => HotPathPlan::ImpureHotPath,
    }
}

fn gamma_is_guard_clean(func: &Function, reg_id: RegionId, gamma_nid: NodeId) -> bool {
    func.regions.get(reg_id).is_some_and(|r| {
        !r.proof_guards.contains_key(&gamma_nid)
            && !r.proof_guards.values().any(|&g| g == gamma_nid)
    })
}

fn classify_gamma_plan(
    func: &Function,
    enclosing: RegionId,
    gamma_nid: NodeId,
    cont_pred: NodeId,
    depth: usize,
    path: &mut Vec<GammaFrame>,
) -> Option<ColdGammaPlan> {
    if depth >= MAX_CASCADE_DEPTH || !gamma_is_guard_clean(func, enclosing, gamma_nid) {
        return None;
    }
    let Op::Gamma {
        pred,
        inputs,
        branches,
        ..
    } = &func.nodes.get(gamma_nid)?.op
    else {
        return None;
    };
    if branches.len() < 2 {
        return None;
    }
    let (mut arms, mut has_pure, mut has_cold) = (Vec::with_capacity(branches.len()), false, false);
    for (b_idx, &br_id) in branches.iter().enumerate() {
        if !region_has_host_effect(func, br_id, depth + 1)? {
            has_pure = true;
            arms.push(ArmAction::PureHot);
            continue;
        }
        path.push(GammaFrame(
            gamma_nid,
            *pred,
            inputs.clone(),
            br_id,
            b_idx,
            branches.len(),
        ));
        if ColdPredCtx(func, path).eval_node(cont_pred, 0) == Some(0) {
            path.pop();
            has_cold = true;
            arms.push(ArmAction::ColdLeafExit);
            continue;
        }
        let Some(inner_gammas) = find_impure_gammas(func, br_id, depth + 1) else {
            path.pop();
            return None;
        };
        let mut first_inner = None;
        for &(gamma_pos, inner_g) in &inner_gammas {
            let inner = classify_gamma_plan(func, br_id, inner_g, cont_pred, depth + 1, path);
            let Some(inner) = inner else {
                path.pop();
                return None;
            };
            if first_inner.is_none() {
                first_inner = Some((gamma_pos, inner));
            }
        }
        path.pop();
        let (gamma_pos, inner) = first_inner?;
        (has_pure, has_cold) = (true, true);
        arms.push(ArmAction::Nested(Box::new(NestedColdCascade {
            gamma_pos,
            inner,
        })));
    }
    (has_pure && has_cold).then_some(ColdGammaPlan {
        gamma_node: gamma_nid,
        arms,
    })
}

fn find_impure_gammas(
    func: &Function,
    reg_id: RegionId,
    depth: usize,
) -> Option<Vec<(usize, NodeId)>> {
    let reg = func.regions.get(reg_id)?;
    let mut found = Vec::new();
    for (pos, &nid) in reg.nodes.iter().enumerate() {
        match &func.nodes.get(nid)?.op {
            Op::HostEffect { .. } => return None,
            Op::Theta { body, .. }
                if region_has_host_effect(func, *body, depth + 1) != Some(false) =>
            {
                return None;
            }
            Op::Gamma { branches, .. } if branches_have_host_effect(func, branches, depth + 1)? => {
                if branches.len() < 2 || found.len() >= MAX_SEQ_GAMMAS {
                    return None;
                }
                found.push((pos, nid));
            }
            _ => {}
        }
    }
    (!found.is_empty()).then_some(found)
}

fn branches_have_host_effect(func: &Function, branches: &[RegionId], depth: usize) -> Option<bool> {
    for &br in branches {
        if region_has_host_effect(func, br, depth)? {
            return Some(true);
        }
    }
    Some(false)
}

fn region_has_host_effect(func: &Function, region_id: RegionId, depth: usize) -> Option<bool> {
    if depth >= MAX_REGION_DEPTH {
        return None;
    }
    for &nid in &func.regions.get(region_id)?.nodes {
        match &func.nodes.get(nid)?.op {
            Op::HostEffect { .. } => return Some(true),
            Op::Gamma { branches, .. } if branches_have_host_effect(func, branches, depth + 1)? => {
                return Some(true);
            }
            Op::Theta { body, .. } if region_has_host_effect(func, *body, depth + 1)? => {
                return Some(true);
            }
            _ => {}
        }
    }
    Some(false)
}

pub(super) fn is_guaranteed_bool_01(func: &Function, mut cur: NodeId) -> bool {
    for _ in 0..MAX_PRED_DEPTH {
        let Some(node) = func.nodes.get(cur) else {
            return false;
        };
        match node.op {
            Op::Cmp(..)
            | Op::ConstInt(0 | 1)
            | Op::Cast {
                to: ElemTy::Bool, ..
            } => return true,
            Op::BitAnd(a, b) | Op::BitOr(a, b) if node.ty == ElemTy::Bool => {
                return is_guaranteed_bool_01(func, a) && is_guaranteed_bool_01(func, b);
            }
            Op::BitNot(a) if node.ty == ElemTy::Bool => cur = a,
            _ => return false,
        }
    }
    false
}

#[derive(Clone)]
struct GammaFrame(NodeId, NodeId, Vec<NodeId>, RegionId, usize, usize);

struct ColdPredCtx<'a>(&'a Function, &'a [GammaFrame]);

impl ColdPredCtx<'_> {
    fn known_pred_exact(&self, f: &GammaFrame) -> Option<i64> {
        if f.4 > 0 && f.4 + 1 < f.5 {
            return i64::try_from(f.4).ok();
        }
        if is_guaranteed_bool_01(self.0, f.1) {
            if f.4 == 0 {
                return Some(0);
            }
            if f.5 == 2 && f.4 == 1 {
                return Some(1);
            }
        }
        None
    }

    fn eval_node(&self, nid: NodeId, depth: usize) -> Option<i64> {
        if depth >= MAX_PRED_DEPTH {
            return None;
        }
        let node = self.0.nodes.get(nid)?;
        if let Some(f) = self.1.iter().find(|f| f.1 == nid)
            && let Some(exact) = self.known_pred_exact(f)
        {
            return Some(exact);
        }
        if let Op::RegionArg { region, index } = node.op
            && let Some(f) = self.1.iter().find(|f| f.3 == region)
        {
            return self.eval_node(*f.2.get(index)?, depth + 1);
        }
        match &node.op {
            Op::ConstInt(v) => Some(node.ty.cast_i64(*v)),
            Op::Project { owner, index } => {
                if let Some(f) = self.1.iter().find(|f| f.0 == *owner) {
                    let res = *self.0.regions.get(f.3)?.results.get(*index)?;
                    return self.eval_node(res, depth + 1);
                }
                if let Op::Gamma {
                    pred,
                    inputs,
                    branches,
                    ..
                } = &self.0.nodes.get(*owner)?.op
                {
                    return self.eval_local_gamma(*pred, inputs, branches, *index, depth + 1);
                }
                None
            }
            Op::Cast { val, to, .. } => self.eval_node(*val, depth + 1).map(|v| to.cast_i64(v)),
            Op::BitAnd(a, b) if !node.ty.is_float() => {
                let (va, vb) = (self.eval_node(*a, depth + 1), self.eval_node(*b, depth + 1));
                if va == Some(0) || vb == Some(0) {
                    Some(0)
                } else {
                    Some(node.ty.cast_i64(va? & vb?))
                }
            }
            Op::Mul(a, b) if !node.ty.is_float() && !node.checked_overflow => {
                let (va, vb) = (self.eval_node(*a, depth + 1), self.eval_node(*b, depth + 1));
                if va == Some(0) || vb == Some(0) {
                    Some(0)
                } else {
                    Some(node.ty.cast_i64(va?.wrapping_mul(vb?)))
                }
            }
            Op::BitOr(a, b) if !node.ty.is_float() => Some(
                node.ty
                    .cast_i64(self.eval_node(*a, depth + 1)? | self.eval_node(*b, depth + 1)?),
            ),
            Op::BitXor(a, b) if !node.ty.is_float() => Some(
                node.ty
                    .cast_i64(self.eval_node(*a, depth + 1)? ^ self.eval_node(*b, depth + 1)?),
            ),
            Op::BitNot(a) if !node.ty.is_float() => {
                self.eval_node(*a, depth + 1).map(|v| node.ty.cast_i64(!v))
            }
            Op::Cmp(ck, a, b) => {
                if let Some(f) = self.1.iter().find(|f| f.1 == *a)
                    && let Some(rc) = self.eval_node(*b, depth + 1)
                    && let Some(res) = eval_pred_cmp(f, *ck, rc)
                {
                    return Some(res);
                }
                if let Some(f) = self.1.iter().find(|f| f.1 == *b)
                    && let Some(lc) = self.eval_node(*a, depth + 1)
                    && let Some(res) = eval_pred_cmp(f, ck.flip(), lc)
                {
                    return Some(res);
                }
                Some(i64::from(ck.eval(
                    self.eval_node(*a, depth + 1)?,
                    self.eval_node(*b, depth + 1)?,
                )))
            }
            Op::Select { cond, t_val, f_val } => {
                if let Some(f) = self.1.iter().find(|f| f.1 == *cond) {
                    if f.4 > 0 {
                        return self.eval_node(*t_val, depth + 1);
                    }
                    if is_guaranteed_bool_01(self.0, *cond) {
                        return self.eval_node(*f_val, depth + 1);
                    }
                }
                if let Some(c) = self.eval_node(*cond, depth + 1) {
                    return self.eval_node(if c != 0 { *t_val } else { *f_val }, depth + 1);
                }
                let (vt, vf) = (
                    self.eval_node(*t_val, depth + 1)?,
                    self.eval_node(*f_val, depth + 1)?,
                );
                (vt == vf).then_some(vt)
            }
            _ => None,
        }
    }

    fn eval_gamma_arm(
        &self,
        pred: NodeId,
        inputs: &[NodeId],
        br: (RegionId, usize, usize),
        index: usize,
        depth: usize,
    ) -> Option<i64> {
        let res = *self.0.regions.get(br.0)?.results.get(index)?;
        let mut ext = self.1.to_vec();
        ext.push(GammaFrame(
            usize::MAX,
            pred,
            inputs.to_vec(),
            br.0,
            br.1,
            br.2,
        ));
        ColdPredCtx(self.0, &ext).eval_node(res, depth + 1)
    }

    fn eval_local_gamma(
        &self,
        pred: NodeId,
        inputs: &[NodeId],
        branches: &[RegionId],
        index: usize,
        depth: usize,
    ) -> Option<i64> {
        if branches.is_empty() {
            return None;
        }
        if let Some(p) = self.eval_node(pred, depth) {
            let b = if p <= 0 {
                0
            } else {
                usize::try_from(p)
                    .unwrap_or(branches.len() - 1)
                    .min(branches.len() - 1)
            };
            return self.eval_gamma_arm(
                pred,
                inputs,
                (branches[b], b, branches.len()),
                index,
                depth,
            );
        }
        let mut agreed = None;
        for (b, &br_id) in branches.iter().enumerate() {
            let v = self.eval_gamma_arm(pred, inputs, (br_id, b, branches.len()), index, depth)?;
            if agreed.is_some_and(|prev| prev != v) {
                return None;
            }
            agreed = Some(v);
        }
        agreed
    }
}

fn eval_pred_cmp(f: &GammaFrame, ck: CmpKind, rhs: i64) -> Option<i64> {
    if f.4 > 0 && f.4 + 1 < f.5 {
        return Some(i64::from(ck.eval(i64::try_from(f.4).ok()?, rhs)));
    }
    if f.4 == 0 {
        return (rhs == 0).then(|| match ck {
            CmpKind::Gt => Some(0),
            CmpKind::Le => Some(1),
            _ => None,
        })?;
    }
    let min_val = i64::try_from(f.5 - 1).ok()?;
    if (0..min_val).contains(&rhs) {
        return Some(match ck {
            CmpKind::Eq | CmpKind::Lt | CmpKind::Le | CmpKind::Ult | CmpKind::Ule => 0,
            CmpKind::Ne | CmpKind::Gt | CmpKind::Ge | CmpKind::Ugt | CmpKind::Uge => 1,
        });
    }
    None
}
