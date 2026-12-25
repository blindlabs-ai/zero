#![forbid(unsafe_code)]

//! Live RVSDG color-waist rewriter.
//!
//! Bridges the 8-color symplectic room model to real fail-closed RVSDG
//! rewrites driven exclusively by [`isa_hw_spec`]:
//! 1. ISA-parametric room moves ([`ExecMoveKind::BranchlessSelect`],
//!    [`ExecMoveKind::TreeReduce`], and [`ExecMoveKind::BarrierPrune`]).
//! 2. Single-use float `Add(Mul(a, b), c)` / `Add(c, Mul(a, b))` fusion into
//!    `Op::Fma(a, b, c)` gated by `allow_fp_fma && spec.has_native_fma`.
//! 3. Transitive backward liveness pruning of dead pure nodes (including unused
//!    `Op::SliceLen` and orphaned `Op::Mul` nodes left behind by FMA fusion)
//!    from each `region.nodes` list.
//! 4. Safe `effect_relax::split_alias_mem_chains` when the function sits in a
//!    zero-defect or high-isotropic (`max_isotropic_dim >= 4`) room.
//! 5. Live-register-pressure-bounded tile width via [`choose_safe_tile_width`].

use std::collections::BTreeMap;

use crate::ir::AliasZoneMap;
use crate::ir::lattice::{ArchProfile, NodeId};
use crate::ir::rvsdg::{ElemTy, Function, Node, Op};
use crate::opt::effect_relax::split_alias_mem_chains;
use crate::opt::symplectic_color::agx_tile::{choose_safe_tile_width, isa_hw_spec};
use crate::opt::symplectic_color::color_type::{ColorVec, color_type_function};
use crate::opt::symplectic_color::isa_words::IsaId;
use crate::opt::symplectic_color::room_exec::{ExecMoveKind, apply_exec_moves};
use crate::opt::symplectic_color::symplectic_room::build_fractal_room_tower_with_fn;
use crate::opt::symplectic_color::vacuum_search::run_vacuum_simd_search;

/// Exhaustive mapping from [`ArchProfile`] to its matching color-waist [`IsaId`].
#[must_use]
pub const fn isa_for_arch_profile(profile: ArchProfile) -> IsaId {
    match profile {
        ArchProfile::X86_64Avx2 => IsaId::X86_64Avx2,
        ArchProfile::X86_64Avx512 => IsaId::X86_64Avx512,
        ArchProfile::Aarch64Neon => IsaId::Arm64Neon,
        ArchProfile::Wasm32Simd128 => IsaId::Wasm32Simd128,
    }
}

/// Receipt produced by running the live color-waist optimization pass over a
/// single RVSDG [`Function`] for one target [`IsaId`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColorWaistPlan {
    pub isa: IsaId,
    pub opt_func: Function,
    pub before_color: ColorVec,
    pub after_color: ColorVec,
    pub fma_fusions: usize,
    pub dce_pruned: usize,
    pub effect_reorders: usize,
    pub moves_applied: usize,
    pub gammas_flattened: usize,
    pub trees_balanced: usize,
    pub barriers_pruned: usize,
    pub chosen_tile_width: u8,
    pub comm_defect_before: u64,
    pub comm_defect_after: u64,
}

impl ColorWaistPlan {
    /// Returns `true` when at least one live rewrite mutated the RVSDG.
    #[must_use]
    pub const fn any_rewrite_applied(&self) -> bool {
        self.fma_fusions > 0
            || self.dce_pruned > 0
            || self.effect_reorders > 0
            || self.moves_applied > 0
    }

    /// Composes `node_map` via [`compose_cw_node_map`] when executable moves ran.
    pub fn remap_if_moved(
        &self,
        orig: &Function,
        node_map: &mut Option<BTreeMap<NodeId, NodeId>>,
    ) {
        if self.moves_applied > 0 {
            *node_map = Some(compose_cw_node_map(orig, &self.opt_func, node_map.as_ref()));
        }
    }
}

/// Builds a fail-closed provenance map from post-color-waist `NodeId`s back
/// to original input `NodeId`s, composing with `prev` when a prior split ran.
///
/// Only nodes present in both `orig` and `opt` with identical `region`, `ty`,
/// and `op` are retained; freshly allocated, tombstoned, moved, or rewritten
/// nodes are omitted so downstream `RewriteTrace` provenance cannot forge links.
#[must_use]
pub fn compose_cw_node_map(
    orig: &Function,
    opt: &Function,
    prev: Option<&BTreeMap<NodeId, NodeId>>,
) -> BTreeMap<NodeId, NodeId> {
    let mut out = BTreeMap::new();
    let shared = orig.nodes.len().min(opt.nodes.len());
    for id in 0..shared {
        let on = &orig.nodes[id];
        let nn = &opt.nodes[id];
        if on.region == nn.region && on.ty == nn.ty && on.op == nn.op {
            let mapped = match prev {
                Some(pm) => pm.get(&id).copied(),
                None => Some(id),
            };
            if let Some(in_id) = mapped {
                out.insert(id, in_id);
            }
        }
    }
    out
}

fn is_float_ty(ty: ElemTy) -> bool {
    matches!(ty, ElemTy::F32 | ElemTy::F64)
}

fn is_fusable_mul(
    func: &Function,
    nid: NodeId,
    expected_ty: ElemTy,
    region_id: usize,
    use_count: &[usize],
    pinned: &[bool],
) -> Option<(NodeId, NodeId)> {
    let n = func.nodes.get(nid)?;
    if n.region != region_id || n.ty != expected_ty {
        return None;
    }
    if pinned.get(nid).copied().unwrap_or(true) {
        return None;
    }
    if use_count.get(nid).copied().unwrap_or(0) != 1 {
        return None;
    }
    match n.op {
        Op::Mul(a, b) => Some((a, b)),
        _ => None,
    }
}

/// Fuses single-use same-region float `Op::Mul(a, b)` feeding `Op::Add` into
/// `Op::Fma(a, b, other)` in-place.
///
/// The orphaned `Op::Mul` node is left in `region.nodes` for
/// [`prune_dead_pure_nodes`] to remove safely without shifting `NodeId` slots.
pub fn fuse_mul_add_to_fma(func: &mut Function) -> usize {
    let n = func.nodes.len();
    let mut use_count = vec![0usize; n];
    let mut pinned = vec![false; n];
    let mut guard_pinned = vec![false; n];
    let mut ops = Vec::with_capacity(8);

    for reg in &func.regions {
        for &nid in &reg.nodes {
            if let Some(node) = func.nodes.get(nid) {
                ops.clear();
                node.op.operands(&mut ops);
                for &op_id in &ops {
                    if let Some(slot) = use_count.get_mut(op_id) {
                        *slot = slot.saturating_add(1);
                    }
                }
            }
        }
        for &res_id in &reg.results {
            if let Some(slot) = use_count.get_mut(res_id) {
                *slot = slot.saturating_add(1);
            }
            if let Some(flag) = pinned.get_mut(res_id) {
                *flag = true;
            }
        }
        for (&op_id, &guard_id) in &reg.proof_guards {
            if let Some(slot) = use_count.get_mut(op_id) {
                *slot = slot.saturating_add(1);
            }
            if let Some(flag) = pinned.get_mut(op_id) {
                *flag = true;
            }
            if let Some(flag) = guard_pinned.get_mut(op_id) {
                *flag = true;
            }
            if let Some(slot) = use_count.get_mut(guard_id) {
                *slot = slot.saturating_add(1);
            }
            if let Some(flag) = pinned.get_mut(guard_id) {
                *flag = true;
            }
            if let Some(flag) = guard_pinned.get_mut(guard_id) {
                *flag = true;
            }
        }
    }

    let mut rewrites: Vec<(NodeId, NodeId, NodeId, NodeId)> = Vec::new();
    for reg in &func.regions {
        let rid = reg.id;
        for &nid in &reg.nodes {
            if guard_pinned.get(nid).copied().unwrap_or(true) {
                continue;
            }
            let Some(node) = func.nodes.get(nid) else {
                continue;
            };
            if node.region != rid || !is_float_ty(node.ty) {
                continue;
            }
            let Op::Add(lhs, rhs) = node.op else {
                continue;
            };
            if let Some((a, b)) = is_fusable_mul(func, lhs, node.ty, rid, &use_count, &pinned) {
                rewrites.push((nid, a, b, rhs));
            } else if let Some((a, b)) =
                is_fusable_mul(func, rhs, node.ty, rid, &use_count, &pinned)
            {
                rewrites.push((nid, a, b, lhs));
            }
        }
    }

    let mut fused = 0usize;
    for (add_nid, a, b, other) in rewrites {
        if let Some(node) = func.nodes.get_mut(add_nid) {
            node.op = Op::Fma(a, b, other);
            fused = fused.saturating_add(1);
        }
    }
    fused
}

fn is_prunable_pure_node(node: &Node) -> bool {
    if matches!(node.op, Op::SliceLen(_)) {
        return true;
    }
    if node.ty == ElemTy::MemToken || node.checked_overflow {
        return false;
    }
    matches!(
        node.op,
        Op::ConstInt(_)
            | Op::ConstF32(_)
            | Op::ConstF64(_)
            | Op::Add(..)
            | Op::Sub(..)
            | Op::Mul(..)
            | Op::Shl(..)
            | Op::Shr(..)
            | Op::Ushr(..)
            | Op::BitAnd(..)
            | Op::BitOr(..)
            | Op::BitXor(..)
            | Op::BitNot(..)
            | Op::Neg(..)
            | Op::Popcnt(..)
            | Op::Tzcnt(..)
            | Op::Lzcnt(..)
            | Op::Cmp(..)
            | Op::Select { .. }
            | Op::Cast { .. }
            | Op::Fma(..)
            | Op::Abs(..)
            | Op::Min(..)
            | Op::Max(..)
            | Op::FSqrt(..)
            | Op::Broadcast { .. }
            | Op::Shuffle { .. }
            | Op::BarrettDiv { .. }
            | Op::MersenneRem { .. }
            | Op::NarrowPack { .. }
    )
}

fn mark_live(nid: NodeId, live: &mut [bool], worklist: &mut Vec<NodeId>) {
    if let Some(slot) = live.get_mut(nid) {
        if !*slot {
            *slot = true;
            worklist.push(nid);
        }
    }
}

/// Removes unreachable pure nodes from every `region.nodes` list without
/// mutating `Function::nodes` indices.
///
/// Preserves all region results, proof guards, `RegionArg` slots, `MemInit`,
/// `BufPtr`, `Load`, `Store`, `HostEffect`, `BoundsCheck`, `SafetyAssert`,
/// `Alloc`, `Free`, `Init`, `CheckGen`, `Gamma`, `Theta`, `Project`, trapping
/// `Div`/`Rem`, and `checked_overflow` nodes as liveness roots.
pub fn prune_dead_pure_nodes(func: &mut Function) -> usize {
    let n = func.nodes.len();
    let mut live = vec![false; n];
    let mut worklist = Vec::with_capacity(n);

    for reg in &func.regions {
        for &arg_id in &reg.arguments {
            mark_live(arg_id, &mut live, &mut worklist);
        }
        for &res_id in &reg.results {
            mark_live(res_id, &mut live, &mut worklist);
        }
        for (&op_id, &guard_id) in &reg.proof_guards {
            mark_live(op_id, &mut live, &mut worklist);
            mark_live(guard_id, &mut live, &mut worklist);
        }
        for &nid in &reg.nodes {
            if let Some(node) = func.nodes.get(nid) {
                if !is_prunable_pure_node(node) {
                    mark_live(nid, &mut live, &mut worklist);
                }
            } else {
                mark_live(nid, &mut live, &mut worklist);
            }
        }
    }

    let mut ops = Vec::with_capacity(8);
    while let Some(nid) = worklist.pop() {
        if let Some(node) = func.nodes.get(nid) {
            ops.clear();
            node.op.operands(&mut ops);
            for &op_id in &ops {
                mark_live(op_id, &mut live, &mut worklist);
            }
        }
    }

    let mut pruned = 0usize;
    for reg in &mut func.regions {
        let before = reg.nodes.len();
        reg.nodes.retain(|&nid| {
            let is_live = live.get(nid).copied().unwrap_or(true);
            let prunable = func.nodes.get(nid).is_some_and(is_prunable_pure_node);
            is_live || !prunable
        });
        pruned = pruned.saturating_add(before.saturating_sub(reg.nodes.len()));
    }
    pruned
}

/// Runs color-typing, fractal-room defect scoring, vacuum Pareto tile search,
/// ISA-parametric room moves, gated FMA fusion, dead pure node pruning, safe
/// effect relaxation, and live-pressure-bounded tile selection.
///
/// Validates both input and output RVSDG functions fail-closed.
pub fn optimize_function_via_color_waist(
    func: &Function,
    isa: IsaId,
    allow_fp_fma: bool,
) -> Result<ColorWaistPlan, String> {
    func.validate()
        .map_err(|e| format!("color-waist input invalid: {e:?}"))?;

    let spec = isa_hw_spec(isa);
    let before_cf = color_type_function(func, isa);
    let before_tower = build_fractal_room_tower_with_fn(func, &before_cf);
    let before_color = before_cf.total_color;
    let comm_defect_before = before_tower.total_seam_defect;

    let report = run_vacuum_simd_search(func, isa, false)?;

    let mut exec_moves = Vec::with_capacity(3);
    if spec.branch_divergence_cost > 0 {
        exec_moves.push(ExecMoveKind::BranchlessSelect);
    }
    exec_moves.push(ExecMoveKind::TreeReduce);
    if spec.has_tg_barriers {
        exec_moves.push(ExecMoveKind::BarrierPrune);
    }

    let mut opt_func = func.clone();
    let stats = apply_exec_moves(&mut opt_func, &exec_moves, allow_fp_fma);
    let moves_applied = stats.total();
    let gammas_flattened = stats.gammas_flattened;
    let trees_balanced = stats.trees_balanced;
    let barriers_pruned = stats.barriers_pruned;

    let fma_fusions = if allow_fp_fma && spec.has_native_fma {
        fuse_mul_add_to_fma(&mut opt_func)
    } else {
        0
    };
    let dce_pruned = prune_dead_pure_nodes(&mut opt_func);

    let mut effect_reorders = 0usize;
    if comm_defect_before == 0 || before_tower.eq8.max_isotropic_dim >= 4 {
        let snapshot = opt_func.clone();
        let zones = AliasZoneMap::from_function(&opt_func);
        match split_alias_mem_chains(&mut opt_func, &zones) {
            Ok(trace) if !trace.steps.is_empty() && opt_func.validate().is_ok() => {
                effect_reorders = trace.steps.len();
            }
            _ => {
                opt_func = snapshot;
            }
        }
    }

    opt_func
        .validate()
        .map_err(|e| format!("color-waist output invalid: {e:?}"))?;

    let safe_tile = choose_safe_tile_width(&opt_func, isa);
    let report_tile = report.frontier.first().map_or(1, |s| s.tile_width).max(1);
    let chosen_tile_width = if report_tile > 1 {
        safe_tile.min(report_tile).max(1)
    } else {
        safe_tile
    };

    let after_cf = color_type_function(&opt_func, isa);
    let after_tower = build_fractal_room_tower_with_fn(&opt_func, &after_cf);
    let after_color = after_cf.total_color;
    let comm_defect_after = after_tower.total_seam_defect;

    Ok(ColorWaistPlan {
        isa,
        opt_func,
        before_color,
        after_color,
        fma_fusions,
        dce_pruned,
        effect_reorders,
        moves_applied,
        gammas_flattened,
        trees_balanced,
        barriers_pruned,
        chosen_tile_width,
        comm_defect_before,
        comm_defect_after,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::lattice::ValueDomain;
    use crate::ir::rvsdg::{BufAccess, BufDecl, RegionKind};

    fn make_buf(name: &str, alias_group: u16) -> BufDecl {
        BufDecl {
            id: 0,
            name: name.to_owned(),
            access: BufAccess::ReadOnly,
            elem_ty: ElemTy::F32,
            lanes: 1,
            static_len: Some(16),
            domain: ValueDomain::top(),
            pre_init: true,
            alias_group,
        }
    }

    fn build_fma_and_dead_slicelen_fn(buf_count: u8) -> Function {
        let mut f = Function::new("waist_fma_dce");
        let r = f.root_region;
        let a = f.add_param("a", ElemTy::F32, ValueDomain::top());
        let b = f.add_param("b", ElemTy::F32, ValueDomain::top());
        let c = f.add_param("c", ElemTy::F32, ValueDomain::top());
        f.return_tys = vec![ElemTy::F32];
        for i in 0..buf_count {
            let id = f.add_buf(make_buf(&format!("b{i}"), u16::from(i)));
            f.push_node(r, ElemTy::U64, Op::SliceLen(id));
        }
        let prod = f.push_node(r, ElemTy::F32, Op::Mul(a, b));
        let sum = f.push_node(r, ElemTy::F32, Op::Add(prod, c));
        f.regions[r].results.push(sum);
        f
    }

    #[test]
    fn fma_fusion_and_dead_slicelen_pruning_lower_color_l1() {
        let func = build_fma_and_dead_slicelen_fn(7);
        let plan =
            optimize_function_via_color_waist(&func, IsaId::X86_64Avx2, true).expect("plan ok");
        assert!(plan.opt_func.validate().is_ok());
        assert_eq!(plan.fma_fusions, 1);
        assert_eq!(plan.dce_pruned, 8);
        assert_ne!(plan.after_color.scalar_l1(), plan.before_color.scalar_l1());
        assert!(plan.after_color.scalar_l1() < plan.before_color.scalar_l1());
        let rem_len = plan.opt_func.regions[plan.opt_func.root_region]
            .nodes
            .iter()
            .filter(|&&id| matches!(plan.opt_func.nodes[id].op, Op::SliceLen(_)))
            .count();
        assert_eq!(rem_len, 0);
        let fma_count = plan.opt_func.regions[plan.opt_func.root_region]
            .nodes
            .iter()
            .filter(|&&id| matches!(plan.opt_func.nodes[id].op, Op::Fma(..)))
            .count();
        assert_eq!(fma_count, 1);
    }

    #[test]
    fn strict_fp_disables_fma_while_still_pruning_dead_slicelen() {
        let func = build_fma_and_dead_slicelen_fn(7);
        let strict =
            optimize_function_via_color_waist(&func, IsaId::X86_64Avx2, false).expect("strict ok");
        let fast =
            optimize_function_via_color_waist(&func, IsaId::X86_64Avx2, true).expect("fast ok");
        assert!(strict.opt_func.validate().is_ok());
        assert_eq!(strict.fma_fusions, 0);
        assert_eq!(strict.dce_pruned, 7);
        assert_ne!(strict.fma_fusions, fast.fma_fusions);
        assert_ne!(strict.dce_pruned, fast.dce_pruned);
        let has_mul = strict.opt_func.regions[strict.opt_func.root_region]
            .nodes
            .iter()
            .any(|&id| matches!(strict.opt_func.nodes[id].op, Op::Mul(..)));
        assert!(has_mul);
    }

    #[test]
    fn multi_use_mul_and_rhs_mul_fusion_contract() {
        let mut f = Function::new("waist_rhs_and_multi");
        let r = f.root_region;
        let a = f.add_param("a", ElemTy::F32, ValueDomain::top());
        let b = f.add_param("b", ElemTy::F32, ValueDomain::top());
        let c = f.add_param("c", ElemTy::F32, ValueDomain::top());
        f.return_tys = vec![ElemTy::F32];
        let m_rhs = f.push_node(r, ElemTy::F32, Op::Mul(a, b));
        let sum_rhs = f.push_node(r, ElemTy::F32, Op::Add(c, m_rhs));
        let m_shared = f.push_node(r, ElemTy::F32, Op::Mul(a, c));
        let sum_shared = f.push_node(r, ElemTy::F32, Op::Add(m_shared, m_shared));
        let out = f.push_node(r, ElemTy::F32, Op::Add(sum_rhs, sum_shared));
        f.regions[r].results.push(out);

        let fused = fuse_mul_add_to_fma(&mut f);
        let pruned = prune_dead_pure_nodes(&mut f);
        assert_eq!(fused, 1);
        assert_eq!(pruned, 1);
        assert!(f.validate().is_ok());
        assert_eq!(f.nodes[sum_rhs].op, Op::Fma(a, b, c));
        assert!(matches!(f.nodes[sum_shared].op, Op::Add(..)));
    }

    #[test]
    fn gamma_and_theta_liveness_preserve_captured_values() {
        let mut f = Function::new("waist_regions");
        let r = f.root_region;
        let pred = f.add_param("pred", ElemTy::Bool, ValueDomain::top());
        let x = f.add_param("x", ElemTy::U64, ValueDomain::top());
        f.return_tys = vec![ElemTy::U64];
        let dead_k = f.push_node(r, ElemTy::U64, Op::ConstInt(999));
        let g_cap = f.push_node(r, ElemTy::U64, Op::Add(x, x));
        let t_cap = f.push_node(r, ElemTy::U64, Op::Mul(x, g_cap));
        let zero = f.push_node(r, ElemTy::Bool, Op::ConstInt(0));

        let b0 = f.new_region(
            r,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 0,
            },
        );
        let b1 = f.new_region(
            r,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 1,
            },
        );
        let b0_arg = f.add_region_arg(b0, ElemTy::U64, None);
        let b1_arg = f.add_region_arg(b1, ElemTy::U64, None);
        f.regions[b0].results.push(b0_arg);
        f.regions[b1].results.push(b1_arg);
        let gamma = f.push_node(
            r,
            ElemTy::U64,
            Op::Gamma {
                pred,
                inputs: vec![g_cap],
                branches: vec![b0, b1],
                output_tys: vec![ElemTy::U64],
            },
        );
        let g_out = f.push_node(r, ElemTy::U64, Op::Project { owner: gamma, index: 0 });

        let tb = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
        let tb_in = f.add_region_arg(tb, ElemTy::U64, None);
        let tb_cap = f.add_region_arg(tb, ElemTy::U64, None);
        let tb_zero = f.add_region_arg(tb, ElemTy::Bool, None);
        let tb_next = f.push_node(tb, ElemTy::U64, Op::Add(tb_in, tb_cap));
        f.regions[tb].results.push(tb_zero);
        f.regions[tb].results.push(tb_next);
        f.regions[tb].results.push(tb_cap);
        f.regions[tb].results.push(tb_zero);
        let theta = f.push_node(
            r,
            ElemTy::U64,
            Op::Theta {
                inputs: vec![g_out, t_cap, zero],
                body: tb,
                output_tys: vec![ElemTy::U64, ElemTy::U64, ElemTy::Bool],
            },
        );
        let t_out = f.push_node(r, ElemTy::U64, Op::Project { owner: theta, index: 0 });
        f.regions[r].results.push(t_out);
        assert!(f.validate().is_ok());

        let pruned = prune_dead_pure_nodes(&mut f);
        assert_eq!(pruned, 1);
        assert!(f.validate().is_ok());
        assert!(!f.regions[r].nodes.contains(&dead_k));
        assert!(f.regions[r].nodes.contains(&g_cap));
        assert!(f.regions[r].nodes.contains(&t_cap));
        assert!(f.regions[r].nodes.contains(&zero));
    }

    #[test]
    fn no_fma_isa_skips_fusion_even_when_allowed() {
        let func = build_fma_and_dead_slicelen_fn(3);
        let plan =
            optimize_function_via_color_waist(&func, IsaId::Wasm32Simd128, true).expect("wasm ok");
        assert!(plan.opt_func.validate().is_ok());
        assert_eq!(plan.fma_fusions, 0);
        assert_eq!(plan.dce_pruned, 3);
        assert!(!IsaId::Wasm32Simd128.has_native_fma());
    }

    #[test]
    fn proof_guard_pinned_add_is_not_mutated_to_fma() {
        let mut unguarded = build_fma_and_dead_slicelen_fn(0);
        let r = unguarded.root_region;
        let sum_nid = unguarded.regions[r].results[0];
        let mut guarded = unguarded.clone();
        let guard_tok = guarded.push_node(r, ElemTy::Bool, Op::ConstInt(1));
        guarded.regions[r].proof_guards.insert(sum_nid, guard_tok);

        let fused_unguarded = fuse_mul_add_to_fma(&mut unguarded);
        let fused_guarded = fuse_mul_add_to_fma(&mut guarded);
        assert_eq!(fused_unguarded, 1);
        assert_eq!(fused_guarded, 0);
        assert_ne!(fused_unguarded, fused_guarded);
        assert!(matches!(unguarded.nodes[sum_nid].op, Op::Fma(..)));
        assert!(matches!(guarded.nodes[sum_nid].op, Op::Add(..)));
    }

    #[test]
    fn prove_and_optimize_lifts_all_callers_via_color_waist() {
        let live_only = build_fma_and_dead_slicelen_fn(0);
        let with_dead = build_fma_and_dead_slicelen_fn(7);
        let out_live = crate::opt::prove_and_optimize(&live_only, ArchProfile::X86_64Avx2)
            .expect("live prove_and_optimize ok");
        let out_dead = crate::opt::prove_and_optimize(&with_dead, ArchProfile::X86_64Avx2)
            .expect("dead prove_and_optimize ok");

        let count_slicelen = |f: &Function| {
            f.regions[f.root_region]
                .nodes
                .iter()
                .filter(|&&id| matches!(f.nodes[id].op, Op::SliceLen(_)))
                .count()
        };
        let in_dead_len = count_slicelen(&with_dead);
        let out_dead_len = count_slicelen(&out_dead.optimized.func);
        assert_eq!(in_dead_len, 7);
        assert_eq!(out_dead_len, 0);
        assert_ne!(in_dead_len, out_dead_len);
        assert_eq!(
            out_dead.optimized.func.regions[out_dead.optimized.func.root_region]
                .nodes
                .len(),
            out_live.optimized.func.regions[out_live.optimized.func.root_region]
                .nodes
                .len()
        );
        assert!(out_dead.optimized.func.validate().is_ok());
    }

    fn build_gamma_plus_unbalanced_sum_fn() -> Function {
        let mut f = Function::new("waist_gamma_tree");
        let r = f.root_region;
        let pred = f.add_param("pred", ElemTy::Bool, ValueDomain::top());
        let p0 = f.add_param("p0", ElemTy::U64, ValueDomain::top());
        let p1 = f.add_param("p1", ElemTy::U64, ValueDomain::top());
        let p2 = f.add_param("p2", ElemTy::U64, ValueDomain::top());
        let p3 = f.add_param("p3", ElemTy::U64, ValueDomain::top());
        let p4 = f.add_param("p4", ElemTy::U64, ValueDomain::top());
        let p5 = f.add_param("p5", ElemTy::U64, ValueDomain::top());
        f.return_tys = vec![ElemTy::U64];

        let b0 = f.new_region(
            r,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 0,
            },
        );
        let b1 = f.new_region(
            r,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 1,
            },
        );
        let b0_a = f.add_region_arg(b0, ElemTy::U64, None);
        let b0_b = f.add_region_arg(b0, ElemTy::U64, None);
        let b1_a = f.add_region_arg(b1, ElemTy::U64, None);
        let b1_b = f.add_region_arg(b1, ElemTy::U64, None);
        let b0_sum = f.push_node(b0, ElemTy::U64, Op::Add(b0_a, b0_b));
        let b1_xor = f.push_node(b1, ElemTy::U64, Op::BitXor(b1_a, b1_b));
        f.regions[b0].results.push(b0_sum);
        f.regions[b1].results.push(b1_xor);

        let g = f.push_node(
            r,
            ElemTy::U64,
            Op::Gamma {
                pred,
                inputs: vec![p0, p1],
                branches: vec![b0, b1],
                output_tys: vec![ElemTy::U64],
            },
        );
        let gp = f.push_node(r, ElemTy::U64, Op::Project { owner: g, index: 0 });
        let s1 = f.push_node(r, ElemTy::U64, Op::Add(gp, p2));
        let s2 = f.push_node(r, ElemTy::U64, Op::Add(s1, p3));
        let s3 = f.push_node(r, ElemTy::U64, Op::Add(s2, p4));
        let s4 = f.push_node(r, ElemTy::U64, Op::Add(s3, p5));
        f.regions[r].results.push(s4);
        f
    }

    #[test]
    fn isa_hw_spec_drives_moves_provenance_and_z3_tv() {
        use crate::cli::{CompileTarget, compile_and_verify_function};
        use crate::opt::symplectic_color::agx_tile::estimated_tiled_live;
        use crate::opt::symplectic_color::agx_tile::peak_live_non_mem_values;
        use crate::tv::{TvVerdict, validate_ir_refinement};

        let func = build_gamma_plus_unbalanced_sum_fn();
        let agx_plan =
            optimize_function_via_color_waist(&func, IsaId::AppleAgxG14x, false)
                .expect("agx color-waist ok");
        assert!(agx_plan.any_rewrite_applied());
        assert!(agx_plan.gammas_flattened >= 1);
        assert!(agx_plan.trees_balanced >= 1);
        assert!(agx_plan.moves_applied >= 2);
        assert!(agx_plan.after_color.scalar_l1() < agx_plan.before_color.scalar_l1());
        assert!(
            estimated_tiled_live(
                peak_live_non_mem_values(&agx_plan.opt_func),
                agx_plan.chosen_tile_width,
            ) <= u64::from(isa_hw_spec(IsaId::AppleAgxG14x).max_live_gprs)
        );

        let x86_plan =
            optimize_function_via_color_waist(&func, IsaId::X86_64Avx2, false)
                .expect("x86 color-waist ok");
        assert!(x86_plan.any_rewrite_applied());
        assert_eq!(x86_plan.gammas_flattened, 0);
        assert_eq!(x86_plan.barriers_pruned, 0);
        assert!(x86_plan.trees_balanced >= 1);
        assert!(x86_plan.moves_applied >= 1);
        assert_ne!(agx_plan.gammas_flattened, x86_plan.gammas_flattened);
        assert_ne!(agx_plan.moves_applied, x86_plan.moves_applied);

        let cw_map = compose_cw_node_map(&func, &agx_plan.opt_func, None);
        assert!(agx_plan.opt_func.nodes.len() > func.nodes.len());
        for new_id in func.nodes.len()..agx_plan.opt_func.nodes.len() {
            assert!(!cw_map.contains_key(&new_id));
        }
        let gamma_id = func
            .nodes
            .iter()
            .find(|n| matches!(n.op, Op::Gamma { .. }))
            .expect("gamma present")
            .id;
        assert!(!cw_map.contains_key(&gamma_id));
        assert_eq!(cw_map.get(&0).copied(), Some(0));

        let mut prev = BTreeMap::new();
        prev.insert(0usize, 42usize);
        let composed = compose_cw_node_map(&func, &agx_plan.opt_func, Some(&prev));
        assert_eq!(composed.get(&0).copied(), Some(42));
        assert!(!composed.contains_key(&1));

        let opt = crate::opt::prove_and_optimize(&func, ArchProfile::X86_64Avx2)
            .expect("prove_and_optimize ok");
        assert!(opt.optimized.func.validate().is_ok());
        let bundle = compile_and_verify_function(
            &func,
            ArchProfile::X86_64Avx2,
            &CompileTarget::X86Object,
        )
        .expect("x86 compile_and_verify_function ok");
        assert!(bundle.proof.blocks_checked >= 1);
        match validate_ir_refinement(&func, &opt.optimized.func) {
            Ok(verdict) => assert_eq!(verdict, TvVerdict::ProvenEquivalent),
            Err(crate::tv::TvError::Z3Unavailable(_)) => {}
            Err(e) => panic!("Z3-TV failed unexpectedly: {e}"),
        }
        match validate_ir_refinement(&func, &agx_plan.opt_func) {
            Ok(verdict) => assert_eq!(verdict, TvVerdict::ProvenEquivalent),
            Err(crate::tv::TvError::Z3Unavailable(_)) => {}
            Err(e) => panic!("Z3-TV failed on agx_plan: {e}"),
        }
    }

    #[test]
    fn barrier_prune_executes_only_when_hw_has_tg_barriers() {
        use crate::ir::host_effect::GPU_TAG_TG_BARRIER;
        let mut f = Function::new("waist_bar");
        let r = f.root_region;
        let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
        let bar = f.push_node(
            r,
            ElemTy::MemToken,
            Op::HostEffect {
                mem: mem0,
                op_tag: GPU_TAG_TG_BARRIER,
                args: vec![],
            },
        );
        let x = f.add_param("x", ElemTy::U32, ValueDomain::top());
        f.regions[r].results.push(bar);
        f.regions[r].results.push(x);
        f.return_tys = vec![ElemTy::MemToken, ElemTy::U32];

        let agx_plan = optimize_function_via_color_waist(&f, IsaId::AppleAgxG14x, false)
            .expect("agx bar ok");
        let x86_plan = optimize_function_via_color_waist(&f, IsaId::X86_64Avx2, false)
            .expect("x86 bar ok");
        assert!(agx_plan.barriers_pruned >= 1);
        assert_eq!(x86_plan.barriers_pruned, 0);
        assert_ne!(agx_plan.barriers_pruned, x86_plan.barriers_pruned);
    }
}
