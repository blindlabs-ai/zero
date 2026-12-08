//! Target ABI preference tables, buffer register reservation, and node classification.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    ArchProfile, DangerSignal, ElemTy, Function, NodeId, Op, PhysReg, RegClass, RegMap, RegionKind,
};

use super::super::consts::{
    AARCH64_CALLEE_VEC_END, AARCH64_CALLEE_VEC_START, AARCH64_HIGH_VEC_START, AARCH64_LOW_VEC_END,
    VEC_32_COUNT, X86_ABI_ARG_LOGICAL, X86_ABI_RET_LOGICAL, X86_AVX2_VEC_COUNT, X86_HOST_TABLE_GPR,
    X86_SYSV_FRAME_PTR_GPR, X86_SYSV_MAX_REG_ARGS,
};
use super::super::types::AbiSetup;

pub(crate) fn gpr_preference_order(profile: ArchProfile) -> Vec<PhysReg> {
    (0..profile.budget().max_gprs as u8)
        .map(PhysReg::gpr)
        .collect()
}

pub(crate) fn vec_preference_order(profile: ArchProfile) -> Vec<PhysReg> {
    match profile {
        ArchProfile::X86_64Avx2 => (0u8..X86_AVX2_VEC_COUNT).map(PhysReg::vec).collect(),
        ArchProfile::X86_64Avx512 | ArchProfile::Wasm32Simd128 => {
            (0u8..VEC_32_COUNT).map(PhysReg::vec).collect()
        }
        ArchProfile::Aarch64Neon => (0u8..AARCH64_LOW_VEC_END)
            .chain(AARCH64_HIGH_VEC_START..VEC_32_COUNT)
            .chain(AARCH64_CALLEE_VEC_START..=AARCH64_CALLEE_VEC_END)
            .map(PhysReg::vec)
            .collect(),
    }
}

pub(crate) fn pick_scratch_gpr(profile: ArchProfile, available: &[PhysReg]) -> PhysReg {
    available
        .iter()
        .copied()
        .rev()
        .find(|&r| !profile.is_callee_saved(r))
        .unwrap_or_else(|| available[available.len() - 1])
}

pub(crate) fn node_reg_class(func: &Function, nid: NodeId) -> Option<RegClass> {
    node_reg_class_depth(func, nid, 0)
}

fn node_reg_class_depth(func: &Function, nid: NodeId, depth: u8) -> Option<RegClass> {
    let node = func.nodes.get(nid)?;
    if node.ty.is_mem_token() {
        return None;
    }
    if node.ty == ElemTy::F32
        || matches!(
            node.op,
            Op::Broadcast { .. } | Op::Shuffle { .. } | Op::NarrowPack { .. }
        )
    {
        return Some(RegClass::Vec);
    }
    if depth >= 4 {
        return Some(RegClass::Gpr);
    }
    match &node.op {
        Op::RegionArg { region, index } => {
            let in_id = match func.regions.get(*region)?.kind {
                RegionKind::ThetaBody { theta_node } => {
                    if let Op::Theta { inputs, .. } = &func.nodes.get(theta_node)?.op {
                        inputs.get(*index).copied()
                    } else {
                        None
                    }
                }
                RegionKind::GammaBranch { gamma_node, .. } => {
                    if let Op::Gamma { inputs, .. } = &func.nodes.get(gamma_node)?.op {
                        inputs.get(*index).copied()
                    } else {
                        None
                    }
                }
                RegionKind::Root => None,
            };
            match in_id {
                Some(src) => node_reg_class_depth(func, src, depth + 1),
                None => Some(RegClass::Gpr),
            }
        }
        Op::Project { owner, index } => match &func.nodes.get(*owner)?.op {
            Op::Theta { inputs, .. } => match inputs.get(*index).copied() {
                Some(src) => node_reg_class_depth(func, src, depth + 1),
                None => Some(RegClass::Gpr),
            },
            Op::Gamma { branches, .. }
                if !branches.is_empty()
                    && branches.len() <= 4
                    && branches.iter().all(|&br| {
                        func.regions
                            .get(br)
                            .and_then(|r| r.results.get(*index))
                            .is_some_and(|&rid| {
                                node_reg_class_depth(func, rid, depth + 1) == Some(RegClass::Vec)
                            })
                    }) =>
            {
                Some(RegClass::Vec)
            }
            _ => Some(RegClass::Gpr),
        },
        _ => Some(RegClass::Gpr),
    }
}

pub(crate) fn is_register_allocated_def_static(func: &Function, nid: NodeId) -> bool {
    let node = &func.nodes[nid];
    if node.ty.is_mem_token() {
        return false;
    }
    if node.region == func.root_region
        && let Op::RegionArg { index, .. } = node.op
        && func.params.get(index).and_then(|p| p.buf).is_some()
    {
        return false;
    }
    if let Op::SliceLen(buf) = node.op
        && func
            .bufs
            .get(usize::from(buf))
            .is_some_and(|b| b.known_len().is_none() && b.lanes == 0)
    {
        return false;
    }
    !matches!(
        node.op,
        Op::MemInit
            | Op::BufPtr(_)
            | Op::Alloc { .. }
            | Op::Free { .. }
            | Op::Init { .. }
            | Op::Store { .. }
            | Op::SafetyAssert { .. }
            | Op::CheckGen { .. }
            | Op::Gamma { .. }
            | Op::Theta { .. }
    )
}

/// Partitions buffer IDs referenced by `Op::SliceLen(b)` into `(immortal_bufs, root_only_bufs)`.
pub fn classify_buf_len_liveness(func: &Function) -> (BTreeSet<u8>, BTreeSet<u8>) {
    if !func
        .bufs
        .iter()
        .any(|b| b.known_len().is_none() && b.lanes == 0)
        || !func.nodes.iter().any(|n| matches!(n.op, Op::SliceLen(_)))
    {
        return (BTreeSet::new(), BTreeSet::new());
    }
    let root_id = func.root_region;
    let mut is_root_res = vec![false; func.nodes.len()];
    for &r in &func.regions[root_id].results {
        is_root_res[r] = true;
    }
    let mut non_root_refs = vec![false; func.nodes.len()];
    let mut ops = Vec::new();
    for reg in &func.regions {
        if reg.id == root_id {
            continue;
        }
        for &nid in &reg.nodes {
            ops.clear();
            func.nodes[nid].op.operands(&mut ops);
            for &op_id in &ops {
                non_root_refs[op_id] = true;
            }
        }
        for &res_id in &reg.results {
            non_root_refs[res_id] = true;
        }
    }
    let mut all_bufs = BTreeSet::new();
    let mut immortal = BTreeSet::new();
    for node in &func.nodes {
        if let Op::SliceLen(b) = node.op {
            all_bufs.insert(b);
            if node.region != root_id || non_root_refs[node.id] || is_root_res[node.id] {
                immortal.insert(b);
            }
        }
    }
    let root_only: BTreeSet<u8> = all_bufs.difference(&immortal).copied().collect();
    (immortal, root_only)
}

/// Maps each `RootOnly(b)` dynamic buffer to a canonical `Op::SliceLen(b)` node
/// and maps every `RootOnly(b)` `Op::SliceLen(b)` node to that representative.
pub(crate) fn root_slice_len_reps(
    func: &Function,
    root_only: &BTreeSet<u8>,
) -> (BTreeMap<u8, NodeId>, Vec<Option<NodeId>>) {
    if root_only.is_empty() {
        return (BTreeMap::new(), Vec::new());
    }
    let mut rep_by_buf = BTreeMap::new();
    let mut node_to_rep = vec![None; func.nodes.len()];
    for node in &func.nodes {
        if let Op::SliceLen(b) = node.op
            && root_only.contains(&b)
            && func
                .bufs
                .get(usize::from(b))
                .is_some_and(|bf| bf.known_len().is_none() && bf.lanes == 0)
        {
            let rep = *rep_by_buf.entry(b).or_insert(node.id);
            node_to_rep[node.id] = Some(rep);
        }
    }
    (rep_by_buf, node_to_rep)
}

/// Computes `static_active` in O(V + E), additionally excluding dead
/// `Op::Project` nodes (`uses == 0`) since `zero-asm` skips them in `find_project_regs`,
/// while activating one representative per `RootOnly(b)` dynamic `Op::SliceLen(b)`.
pub(crate) fn compute_static_active(func: &Function) -> Vec<bool> {
    let n = func.nodes.len();
    let (_, root_only) = classify_buf_len_liveness(func);
    let (_, node_to_rep) = root_slice_len_reps(func, &root_only);
    let mut has_use = vec![false; n];
    let mut ops = Vec::new();
    for node in &func.nodes {
        ops.clear();
        node.op.operands(&mut ops);
        for &op_id in &ops {
            if let Some(slot) = has_use.get_mut(op_id) {
                *slot = true;
            }
        }
    }
    for region in &func.regions {
        for &res_id in &region.results {
            if let Some(slot) = has_use.get_mut(res_id) {
                *slot = true;
            }
        }
    }
    (0..n)
        .map(|nid| {
            node_to_rep.get(nid).copied().flatten() == Some(nid)
                || (is_register_allocated_def_static(func, nid)
                    && !(matches!(func.nodes[nid].op, Op::Project { .. }) && !has_use[nid]))
        })
        .collect()
}

fn max_host_effect_non_reg_operands(func: &Function) -> usize {
    let remat_costs = crate::opt::cold_spill::precompute_remat_costs(func);
    let mut max_needed = 0usize;
    let mut seen = Vec::new();
    for node in &func.nodes {
        if let Op::HostEffect { args, .. } = &node.op {
            seen.clear();
            for &arg_id in args {
                if remat_costs[arg_id].is_some()
                    && !matches!(func.nodes[arg_id].op, Op::BufPtr(_))
                    && !seen.contains(&arg_id)
                {
                    seen.push(arg_id);
                }
            }
            max_needed = max_needed.max(seen.len());
        }
    }
    max_needed
}

fn reserve_buf_gpr(
    profile: ArchProfile,
    is_x86_sysv: bool,
    abi_idx: usize,
    gpr_pool_full: &[PhysReg],
    used_for_bufs: &mut BTreeSet<PhysReg>,
    buf_count: usize,
) -> Result<PhysReg, DangerSignal> {
    let preferred = if is_x86_sysv {
        X86_ABI_ARG_LOGICAL.get(abi_idx).copied().map(PhysReg::gpr)
    } else {
        None
    };
    let reg = match preferred {
        Some(r) if !used_for_bufs.contains(&r) && gpr_pool_full.contains(&r) => r,
        _ => match gpr_pool_full
            .iter()
            .copied()
            .find(|r| !used_for_bufs.contains(r))
        {
            Some(r) => r,
            None => {
                return Err(DangerSignal::RegisterSpill {
                    profile,
                    peak_gprs: used_for_bufs.len() + 1,
                    max_gprs: profile.budget().max_gprs,
                    peak_vecs: 0,
                    max_vecs: profile.budget().max_vecs,
                });
            }
        },
    };
    let _ = buf_count;
    used_for_bufs.insert(reg);
    Ok(reg)
}

/// Reserves dedicated buffer registers, records ABI preferences, and partitions scratch registers.
pub(crate) fn setup_abi_and_pools(
    func: &Function,
    profile: ArchProfile,
    reg_map: &mut RegMap,
) -> Result<AbiSetup, DangerSignal> {
    let mut gpr_pool_full = gpr_preference_order(profile);
    let vec_pool_full = vec_preference_order(profile);

    let is_x86_sysv = matches!(profile, ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512);
    let mut total_abi_args = 0usize;
    for buf in &func.bufs {
        total_abi_args += 1;
        if buf.known_len().is_none() && buf.lanes == 0 {
            total_abi_args += 1;
        }
    }
    for &arg_id in &func.regions[func.root_region].arguments {
        if let Op::RegionArg { index, .. } = func.nodes[arg_id].op
            && func.params.get(index).and_then(|p| p.buf).is_none()
            && !func.nodes[arg_id].ty.is_mem_token()
        {
            total_abi_args += 1;
        }
    }
    if is_x86_sysv && total_abi_args > X86_SYSV_MAX_REG_ARGS {
        // Reserve RBP (logical GPR 9) as the System V stack-argument frame pointer.
        gpr_pool_full.retain(|&r| r != PhysReg::gpr(X86_SYSV_FRAME_PTR_GPR));
    }
    let has_host_effect = func.regions.iter().any(|reg| {
        reg.nodes
            .iter()
            .any(|&nid| matches!(func.nodes[nid].op, Op::HostEffect { .. }))
    });
    if is_x86_sysv && has_host_effect {
        // Reserve R15 (logical GPR 13) for HostTableReg::R15 when Op::HostEffect is present.
        gpr_pool_full.retain(|&r| r != PhysReg::gpr(X86_HOST_TABLE_GPR));
    }

    // Reserve dedicated registers for declared buffers and immortal dynamic slice lengths.
    // Root-only dynamic slice lengths are entry-live over [0, max_last_use + 1) and
    // reclaimable inside Theta/Gamma and after last use in root_region.
    let (immortal_bufs, root_only_bufs) = classify_buf_len_liveness(func);
    let (root_only_reps, _) = root_slice_len_reps(func, &root_only_bufs);
    let mut root_len_abi_idx: Vec<(u8, usize)> = Vec::new();
    let mut used_for_bufs = BTreeSet::new();
    let mut abi_idx = 0usize;
    for buf in &func.bufs {
        let reg = reserve_buf_gpr(
            profile,
            is_x86_sysv,
            abi_idx,
            &gpr_pool_full,
            &mut used_for_bufs,
            func.bufs.len(),
        )?;
        reg_map.buf_regs.insert(buf.id, reg);
        abi_idx += 1;
        if buf.known_len().is_none() && buf.lanes == 0 {
            if immortal_bufs.contains(&buf.id) {
                let len_reg = reserve_buf_gpr(
                    profile,
                    is_x86_sysv,
                    abi_idx,
                    &gpr_pool_full,
                    &mut used_for_bufs,
                    func.bufs.len(),
                )?;
                reg_map.buf_len_regs.insert(buf.id, len_reg);
            } else if root_only_bufs.contains(&buf.id) {
                root_len_abi_idx.push((buf.id, abi_idx));
            }
            abi_idx += 1;
        }
    }

    let num_nodes = func.nodes.len();
    let mut abi_prefs: Vec<Vec<PhysReg>> = vec![Vec::new(); num_nodes];
    if is_x86_sysv {
        for (buf_id, len_abi_idx) in root_len_abi_idx {
            if let Some(&rep) = root_only_reps.get(&buf_id)
                && let Some(&logical) = X86_ABI_ARG_LOGICAL.get(len_abi_idx)
            {
                abi_prefs[rep].push(PhysReg::gpr(logical));
            }
        }
        let mut xmm_idx = 0usize;
        for &arg_id in &func.regions[func.root_region].arguments {
            if let Op::RegionArg { index, .. } = func.nodes[arg_id].op
                && func.params.get(index).and_then(|p| p.buf).is_none()
            {
                match node_reg_class(func, arg_id) {
                    Some(RegClass::Gpr) => {
                        if let Some(&logical) = X86_ABI_ARG_LOGICAL.get(abi_idx) {
                            abi_prefs[arg_id].push(PhysReg::gpr(logical));
                        }
                        abi_idx += 1;
                    }
                    Some(RegClass::Vec) => {
                        if xmm_idx < 8 {
                            abi_prefs[arg_id].push(PhysReg::vec(xmm_idx as u8));
                        }
                        xmm_idx += 1;
                    }
                    None => {}
                }
            }
        }
        let (mut ret_idx, mut vec_ret_idx) = (0usize, 0usize);
        for &res_id in &func.regions[func.root_region].results {
            if !func.nodes[res_id].ty.is_mem_token() {
                match node_reg_class(func, res_id) {
                    Some(RegClass::Gpr) => {
                        if let Some(&logical) = X86_ABI_RET_LOGICAL.get(ret_idx) {
                            abi_prefs[res_id].push(PhysReg::gpr(logical));
                        }
                        ret_idx += 1;
                    }
                    Some(RegClass::Vec) => {
                        if vec_ret_idx < 8 {
                            abi_prefs[res_id].push(PhysReg::vec(vec_ret_idx as u8));
                        }
                        vec_ret_idx += 1;
                    }
                    None => {}
                }
            }
        }
    }

    let mut gpr_pool: Vec<PhysReg> = gpr_pool_full
        .iter()
        .copied()
        .filter(|r| !used_for_bufs.contains(r))
        .collect();
    let mut vec_pool: Vec<PhysReg> = vec_pool_full;

    let has_theta_region = func
        .regions
        .iter()
        .any(|r| matches!(r.kind, RegionKind::ThetaBody { .. }));
    let has_alloc = func.nodes.iter().any(|n| matches!(n.op, Op::Alloc { .. }));
    let required_host_scratches = if has_host_effect {
        max_host_effect_non_reg_operands(func).min(2)
    } else {
        0
    };
    let need_s0 = has_theta_region || has_alloc || required_host_scratches >= 1;

    // Reserve scratch GPRs up front only when HostEffect requires them; Theta/Gamma
    // cycle-breaking reclaims unused GPRs or uses 3-tier Windmill / StackScratch / XorSwap.
    let mut popped_scratch_gpr = false;
    let scratch_gpr = if need_s0 && gpr_pool.len() > 1 {
        let sg = pick_scratch_gpr(profile, &gpr_pool);
        gpr_pool.retain(|r| *r != sg);
        popped_scratch_gpr = true;
        Some(sg)
    } else if required_host_scratches >= 1 {
        None
    } else {
        gpr_pool.last().copied()
    };
    let spill_scratch_1 = if required_host_scratches >= 2 && gpr_pool.len() > 1 {
        let s1 = pick_scratch_gpr(profile, &gpr_pool);
        gpr_pool.retain(|r| *r != s1);
        Some(s1)
    } else {
        None
    };
    let needs_vec_scratch = func.regions.iter().any(|r| {
        matches!(
            r.kind,
            RegionKind::ThetaBody { .. } | RegionKind::GammaBranch { .. }
        )
    });
    let scratch_vec = if needs_vec_scratch && vec_pool.len() > 1 {
        vec_pool.pop()
    } else {
        vec_pool.last().copied()
    };
    reg_map.scratch_gpr = scratch_gpr;
    reg_map.scratch_vec = scratch_vec;

    Ok(AbiSetup {
        used_for_bufs,
        root_only_reps,
        abi_prefs,
        gpr_pool,
        vec_pool,
        popped_scratch_gpr,
        scratch_gpr,
        scratch_vec,
        spill_scratch_1,
        required_host_scratches,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::ValueDomain;

    #[test]
    fn abi_invariant_i1_popped_scratch_gpr_gamma_only_vs_theta_alloc_host() {
        let prof = ArchProfile::X86_64Avx2;
        let mut f_gamma = Function::new("gamma_only");
        f_gamma.return_tys = vec![ElemTy::I64];
        let r = f_gamma.root_region;
        let p = f_gamma.add_param("p", ElemTy::I64, ValueDomain::top());
        let c0 = f_gamma.push_node(r, ElemTy::I64, Op::ConstInt(0));
        let cond = f_gamma.push_node(r, ElemTy::Bool, Op::Cmp(crate::ir::CmpKind::Gt, p, c0));
        let b0 = f_gamma.new_region(r, RegionKind::Root);
        let a0 = f_gamma.add_region_arg(b0, ElemTy::I64, None);
        f_gamma.set_results(b0, vec![a0]);
        let b1 = f_gamma.new_region(r, RegionKind::Root);
        let a1 = f_gamma.add_region_arg(b1, ElemTy::I64, None);
        let k1 = f_gamma.push_node(b1, ElemTy::I64, Op::ConstInt(1));
        let add1 = f_gamma.push_node(b1, ElemTy::I64, Op::Add(a1, k1));
        f_gamma.set_results(b1, vec![add1]);
        let g = f_gamma.push_node(
            r,
            ElemTy::I64,
            Op::Gamma {
                pred: cond,
                inputs: vec![p],
                branches: vec![b0, b1],
                output_tys: vec![ElemTy::I64],
            },
        );
        let gp = f_gamma.push_node(r, ElemTy::I64, Op::Project { owner: g, index: 0 });
        f_gamma.set_results(r, vec![gp]);
        let mut rm0 = RegMap::default();
        let abi0 = setup_abi_and_pools(&f_gamma, prof, &mut rm0).expect("gamma-only abi");
        assert!(!abi0.popped_scratch_gpr);

        let mut f_theta = Function::new("with_theta");
        f_theta.return_tys = vec![ElemTy::I64];
        let tr = f_theta.root_region;
        let tp = f_theta.add_param("p", ElemTy::I64, ValueDomain::top());
        let tb = f_theta.new_region(tr, RegionKind::Root);
        let ta = f_theta.add_region_arg(tb, ElemTy::I64, None);
        let tc = f_theta.push_node(tb, ElemTy::I64, Op::ConstInt(0));
        let tcond = f_theta.push_node(tb, ElemTy::Bool, Op::Cmp(crate::ir::CmpKind::Gt, ta, tc));
        f_theta.set_results(tb, vec![tcond, ta]);
        let th = f_theta.push_node(
            tr,
            ElemTy::I64,
            Op::Theta {
                inputs: vec![tp],
                body: tb,
                output_tys: vec![ElemTy::I64],
            },
        );
        f_theta.regions[tb].kind = RegionKind::ThetaBody { theta_node: th };
        let thp = f_theta.push_node(
            tr,
            ElemTy::I64,
            Op::Project {
                owner: th,
                index: 0,
            },
        );
        f_theta.set_results(tr, vec![thp]);
        let mut rm1 = RegMap::default();
        let abi1 = setup_abi_and_pools(&f_theta, prof, &mut rm1).expect("theta abi");
        assert!(abi1.popped_scratch_gpr);
        assert_ne!(abi0.popped_scratch_gpr, abi1.popped_scratch_gpr);

        let mut f_alloc = Function::new("with_alloc");
        f_alloc.return_tys = vec![ElemTy::I64];
        let ar = f_alloc.root_region;
        let ap = f_alloc.add_param("p", ElemTy::I64, ValueDomain::top());
        let am = f_alloc.push_node(ar, ElemTy::MemToken, Op::MemInit);
        let alen = f_alloc.push_node(ar, ElemTy::U64, Op::ConstInt(8));
        let _al = f_alloc.push_node(
            ar,
            ElemTy::MemToken,
            Op::Alloc {
                buf: 0,
                len: alen,
                mem: am,
            },
        );
        f_alloc.set_results(ar, vec![ap]);
        let mut rm2 = RegMap::default();
        let abi2 = setup_abi_and_pools(&f_alloc, prof, &mut rm2).expect("alloc abi");
        assert!(abi2.popped_scratch_gpr);
    }
}
