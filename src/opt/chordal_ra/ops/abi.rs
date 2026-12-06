//! Target ABI preference tables, buffer register reservation, and node classification.

use std::collections::BTreeSet;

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
    let node = &func.nodes[nid];
    if node.ty.is_mem_token() {
        return None;
    }
    if node.ty == ElemTy::F32
        || matches!(
            node.op,
            Op::Broadcast { .. } | Op::Shuffle { .. } | Op::NarrowPack { .. }
        )
    {
        Some(RegClass::Vec)
    } else {
        Some(RegClass::Gpr)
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

/// Computes `static_active` in O(V + E), additionally excluding dead
/// `Op::Project` nodes (`uses == 0`) since `zero-asm` skips them in `find_project_regs`.
pub(crate) fn compute_static_active(func: &Function) -> Vec<bool> {
    let n = func.nodes.len();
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
            is_register_allocated_def_static(func, nid)
                && !(matches!(func.nodes[nid].op, Op::Project { .. }) && !has_use[nid])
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

/// Reserves dedicated buffer registers, records ABI preferences, and partitions scratch registers.
pub(crate) fn setup_abi_and_pools(
    func: &Function,
    profile: ArchProfile,
    reg_map: &mut RegMap,
) -> Result<AbiSetup, DangerSignal> {
    let budget = profile.budget();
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

    // Reserve dedicated registers for declared buffers (never clobbered by SSA defs or moves).
    let mut used_for_bufs = BTreeSet::new();
    let mut abi_idx = 0usize;
    for buf in &func.bufs {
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
                        peak_gprs: func.bufs.len(),
                        max_gprs: budget.max_gprs,
                        peak_vecs: 0,
                        max_vecs: budget.max_vecs,
                    });
                }
            },
        };
        reg_map.buf_regs.insert(buf.id, reg);
        used_for_bufs.insert(reg);
        abi_idx += 1;
        if buf.known_len().is_none() {
            abi_idx += 1;
        }
    }

    let num_nodes = func.nodes.len();
    let mut abi_prefs: Vec<Vec<PhysReg>> = vec![Vec::new(); num_nodes];
    if is_x86_sysv {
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

    let needs_parallel_scratch = func.regions.iter().any(|r| {
        matches!(
            r.kind,
            RegionKind::ThetaBody { .. } | RegionKind::GammaBranch { .. }
        )
    });

    let mut gpr_pool: Vec<PhysReg> = gpr_pool_full
        .iter()
        .copied()
        .filter(|r| !used_for_bufs.contains(r))
        .collect();
    let mut vec_pool: Vec<PhysReg> = vec_pool_full;

    let required_host_scratches = if has_host_effect {
        max_host_effect_non_reg_operands(func).min(2)
    } else {
        0
    };
    let need_s0 = needs_parallel_scratch || required_host_scratches >= 1;

    // Reserve scratch GPRs up front for Theta/Gamma cycle-breaking and HostEffect
    // non-register operand materialization so zero-asm never spuriously runs out.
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
    let scratch_vec = if needs_parallel_scratch && vec_pool.len() > 1 {
        vec_pool.pop()
    } else {
        vec_pool.last().copied()
    };
    reg_map.scratch_gpr = scratch_gpr;
    reg_map.scratch_vec = scratch_vec;

    Ok(AbiSetup {
        used_for_bufs,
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
