#![forbid(unsafe_code)]

//! ISA-parametric hardware register/SIMD spec table and live-pressure-aware
//! safe tile-width selection over RVSDG functions.

use crate::ir::lattice::{NodeId, RegionId};
use crate::ir::rvsdg::{ElemTy, Function, Op};

use super::isa_words::IsaId;

/// Compile-time hardware register, SIMD, and divergence specification for one ISA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IsaHwSpec {
    pub isa: IsaId,
    pub max_live_gprs: u16,
    pub max_live_vec_regs: u16,
    pub simd_width_bits: u16,
    pub warp_lanes: u16,
    pub has_native_fma: bool,
    pub has_tg_barriers: bool,
    pub branch_divergence_cost: u16,
    pub barrier_sync_cost: u16,
}

/// Returns the compile-time hardware specification for any of the six supported ISAs.
#[must_use]
pub const fn isa_hw_spec(isa: IsaId) -> IsaHwSpec {
    match isa {
        IsaId::X86_64Avx2 => IsaHwSpec {
            isa,
            max_live_gprs: 14,
            max_live_vec_regs: 16,
            simd_width_bits: 256,
            warp_lanes: 1,
            has_native_fma: true,
            has_tg_barriers: false,
            branch_divergence_cost: 0,
            barrier_sync_cost: 0,
        },
        IsaId::X86_64Avx512 => IsaHwSpec {
            isa,
            max_live_gprs: 14,
            max_live_vec_regs: 32,
            simd_width_bits: 512,
            warp_lanes: 1,
            has_native_fma: true,
            has_tg_barriers: false,
            branch_divergence_cost: 0,
            barrier_sync_cost: 0,
        },
        IsaId::Arm64Neon => IsaHwSpec {
            isa,
            max_live_gprs: 28,
            max_live_vec_regs: 32,
            simd_width_bits: 128,
            warp_lanes: 1,
            has_native_fma: true,
            has_tg_barriers: false,
            branch_divergence_cost: 0,
            barrier_sync_cost: 0,
        },
        IsaId::AppleAgxG14x => IsaHwSpec {
            isa,
            max_live_gprs: 30,
            max_live_vec_regs: 30,
            simd_width_bits: 1024,
            warp_lanes: 32,
            has_native_fma: true,
            has_tg_barriers: true,
            branch_divergence_cost: 16,
            barrier_sync_cost: 24,
        },
        IsaId::Wasm32Simd128 => IsaHwSpec {
            isa,
            max_live_gprs: 16,
            max_live_vec_regs: 16,
            simd_width_bits: 128,
            warp_lanes: 1,
            has_native_fma: false,
            has_tg_barriers: false,
            branch_divergence_cost: 0,
            barrier_sync_cost: 0,
        },
        IsaId::SbpfV2 => IsaHwSpec {
            isa,
            max_live_gprs: 10,
            max_live_vec_regs: 0,
            simd_width_bits: 64,
            warp_lanes: 1,
            has_native_fma: false,
            has_tg_barriers: false,
            branch_divergence_cost: 0,
            barrier_sync_cost: 0,
        },
    }
}

fn collect_region_preorder(
    func: &Function,
    rid: RegionId,
    visited: &mut [bool],
    out: &mut Vec<NodeId>,
) {
    if rid >= func.regions.len() || visited[rid] {
        return;
    }
    visited[rid] = true;
    let reg = &func.regions[rid];
    for &arg in &reg.arguments {
        out.push(arg);
    }
    for &nid in &reg.nodes {
        out.push(nid);
        if let Some(node) = func.nodes.get(nid) {
            match &node.op {
                Op::Gamma { branches, .. } => {
                    for &br in branches {
                        collect_region_preorder(func, br, visited, out);
                    }
                }
                Op::Theta { body, .. } => {
                    collect_region_preorder(func, *body, visited, out);
                }
                _ => {}
            }
        }
    }
}

/// Computes the peak simultaneous count of live non-`MemToken` SSA values
/// across reachable regions of `func` in lexical preorder (ignoring dead
/// arena entries absent from reachable `Region::nodes` / `Region::results`).
#[must_use]
pub fn peak_live_non_mem_values(func: &Function) -> u64 {
    let n = func.nodes.len();
    if n == 0 || func.regions.is_empty() {
        return 0;
    }
    let mut visited = vec![false; func.regions.len()];
    let mut order = Vec::with_capacity(n);
    collect_region_preorder(func, func.root_region, &mut visited, &mut order);

    let mut rem_uses = vec![0u32; n];
    let mut ops = Vec::with_capacity(4);
    for &nid in &order {
        let Some(node) = func.nodes.get(nid) else {
            continue;
        };
        ops.clear();
        node.op.operands(&mut ops);
        for &src in &ops {
            if src < n {
                rem_uses[src] = rem_uses[src].saturating_add(1);
            }
        }
    }
    for (rid, reg) in func.regions.iter().enumerate() {
        if !visited.get(rid).copied().unwrap_or(false) {
            continue;
        }
        for &res in &reg.results {
            if res < n {
                rem_uses[res] = rem_uses[res].saturating_add(1);
            }
        }
    }

    let mut is_live = vec![false; n];
    let mut live_count = 0u64;
    let mut peak = 0u64;

    for nid in order {
        let Some(node) = func.nodes.get(nid) else {
            continue;
        };
        ops.clear();
        node.op.operands(&mut ops);
        for &src in &ops {
            if src < n && rem_uses[src] > 0 {
                rem_uses[src] -= 1;
                if rem_uses[src] == 0 && is_live[src] {
                    is_live[src] = false;
                    live_count = live_count.saturating_sub(1);
                }
            }
        }
        if node.ty != ElemTy::MemToken && rem_uses[nid] > 0 && !is_live[nid] {
            is_live[nid] = true;
            live_count = live_count.saturating_add(1);
        }
        if live_count > peak {
            peak = live_count;
        }
    }
    peak
}

/// Estimates live register footprint for `base_live` values tiled by `tile_width`.
#[must_use]
pub const fn estimated_tiled_live(base_live: u64, tile_width: u8) -> u64 {
    base_live.saturating_mul(tile_width as u64)
}

/// Selects the largest power-of-two tile width in `[16, 8, 4, 2, 1]` whose
/// estimated live non-memory value footprint fits within `isa_hw_spec(isa).max_live_gprs`.
///
/// Fails closed to `1` when the function has zero live non-memory values or
/// when tiling by `2` would exceed the target GPR budget.
#[must_use]
pub fn choose_safe_tile_width(func: &Function, isa: IsaId) -> u8 {
    let spec = isa_hw_spec(isa);
    let cap = u64::from(spec.max_live_gprs);
    let base = peak_live_non_mem_values(func);
    if base == 0 || cap == 0 {
        return 1;
    }
    for &w in &[16u8, 8, 4, 2, 1] {
        if estimated_tiled_live(base, w) <= cap {
            return w;
        }
    }
    1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::lattice::ValueDomain;
    use crate::ir::witness::ObligationKind;

    fn make_live_fanout_fn(width: usize) -> Function {
        let mut f = Function::new("fanout");
        let r = f.root_region;
        let mut vals = Vec::with_capacity(width);
        for i in 0..width {
            vals.push(f.add_param(format!("p{i}"), ElemTy::U32, ValueDomain::top()));
        }
        let mut acc = vals[0];
        for &v in vals.iter().skip(1) {
            acc = f.push_node(r, ElemTy::U32, Op::Add(acc, v));
        }
        f.set_results(r, vec![acc]);
        f.return_tys = vec![ElemTy::U32];
        f
    }

    #[test]
    fn hw_spec_covers_all_six_isas_consistently() {
        for &isa in &IsaId::ALL {
            let spec = isa_hw_spec(isa);
            assert_eq!(spec.isa, isa);
            assert!(spec.max_live_gprs > 0);
            assert!(spec.simd_width_bits >= 64);
            assert!(spec.warp_lanes >= 1);
        }
        assert_eq!(isa_hw_spec(IsaId::X86_64Avx2).max_live_gprs, 14);
        assert_eq!(isa_hw_spec(IsaId::X86_64Avx2).max_live_vec_regs, 16);
        assert_eq!(isa_hw_spec(IsaId::X86_64Avx2).simd_width_bits, 256);
        assert_eq!(isa_hw_spec(IsaId::X86_64Avx512).max_live_gprs, 14);
        assert_eq!(isa_hw_spec(IsaId::X86_64Avx512).max_live_vec_regs, 32);
        assert_eq!(isa_hw_spec(IsaId::Arm64Neon).max_live_gprs, 28);
        assert_eq!(isa_hw_spec(IsaId::AppleAgxG14x).max_live_gprs, 30);
        assert_eq!(isa_hw_spec(IsaId::AppleAgxG14x).warp_lanes, 32);
        assert!(isa_hw_spec(IsaId::AppleAgxG14x).has_tg_barriers);
        assert_eq!(isa_hw_spec(IsaId::Wasm32Simd128).max_live_gprs, 16);
        assert_eq!(isa_hw_spec(IsaId::SbpfV2).max_live_gprs, 10);
        assert_eq!(isa_hw_spec(IsaId::SbpfV2).max_live_vec_regs, 0);
    }

    #[test]
    fn counterfactual_pressure_sensitivity_and_empty_fail_closed() {
        let empty = Function::new("empty");
        assert_eq!(peak_live_non_mem_values(&empty), 0);
        for &isa in &IsaId::ALL {
            assert_eq!(choose_safe_tile_width(&empty, isa), 1);
        }

        let low = make_live_fanout_fn(2);
        let med = make_live_fanout_fn(6);
        let high = make_live_fanout_fn(18);
        let p_low = peak_live_non_mem_values(&low);
        let p_med = peak_live_non_mem_values(&med);
        let p_high = peak_live_non_mem_values(&high);
        assert!(p_low < p_med && p_med < p_high);

        let w_agx_low = choose_safe_tile_width(&low, IsaId::AppleAgxG14x);
        let w_agx_high = choose_safe_tile_width(&high, IsaId::AppleAgxG14x);
        assert_ne!(w_agx_low, w_agx_high);
        assert_eq!(w_agx_high, 1);
        assert!(estimated_tiled_live(p_low, w_agx_low) <= 30);

        let w_avx_low = choose_safe_tile_width(&low, IsaId::X86_64Avx2);
        let w_avx_med = choose_safe_tile_width(&med, IsaId::X86_64Avx2);
        assert_ne!(w_avx_low, w_avx_med);
        assert!(estimated_tiled_live(p_low, w_avx_low) <= 14);
        assert!(estimated_tiled_live(p_med, w_avx_med) <= 14);
    }

    #[test]
    fn mem_token_chain_does_not_inflate_live_pressure() {
        let mut f = Function::new("mem_only");
        let r = f.root_region;
        let cond = f.add_param("c", ElemTy::Bool, ValueDomain::top());
        let mut mem = f.push_node(r, ElemTy::MemToken, Op::MemInit);
        for _ in 0..20 {
            mem = f.push_node(
                r,
                ElemTy::MemToken,
                Op::SafetyAssert {
                    mem,
                    cond,
                    kind: ObligationKind::DivZero,
                },
            );
        }
        f.set_results(r, vec![mem]);
        f.return_tys = vec![ElemTy::MemToken];
        assert_eq!(peak_live_non_mem_values(&f), 1);
    }

    #[test]
    fn ghost_arena_nodes_and_unvisited_regions_do_not_inflate_liveness() {
        use crate::ir::rvsdg::{Node, Region, RegionKind};

        let clean = make_live_fanout_fn(2);
        let baseline = peak_live_non_mem_values(&clean);
        assert_eq!(baseline, 2);

        let mut poisoned = clean.clone();
        let p0 = poisoned.regions[0].arguments[0];
        let p1 = poisoned.regions[0].arguments[1];
        // Inject untombstoned dead arena nodes referencing p0/p1 outside any region.nodes.
        for _ in 0..24 {
            let gid = poisoned.nodes.len();
            poisoned.nodes.push(Node {
                id: gid,
                region: 0,
                ty: ElemTy::U32,
                op: Op::Add(p0, p1),
                checked_overflow: false,
                domain_hint: None,
            });
        }
        // Inject an unreachable region whose result references a dead node.
        let unreach_id = poisoned.regions.len();
        let ghost_node = poisoned.nodes.len();
        poisoned.nodes.push(Node {
            id: ghost_node,
            region: unreach_id,
            ty: ElemTy::U32,
            op: Op::Add(p0, p1),
            checked_overflow: false,
            domain_hint: None,
        });
        poisoned.regions.push(Region {
            id: unreach_id,
            parent: Some(0),
            kind: RegionKind::GammaBranch { gamma_node: 0, branch_idx: 9 },
            arguments: vec![],
            nodes: vec![ghost_node],
            results: vec![ghost_node],
            proof_guards: Default::default(),
        });
        assert_eq!(peak_live_non_mem_values(&poisoned), baseline);

        // Counterfactual: adding real live params in reachable root DOES raise pressure.
        let larger = make_live_fanout_fn(5);
        assert_ne!(peak_live_non_mem_values(&larger), baseline);
    }
}
