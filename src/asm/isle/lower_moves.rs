//! Parallel-move sequentialization (`StackScratch` + `XorSwap` + vector scratch) and theta-scope helpers.

use std::collections::BTreeMap;

use crate::ir::{
    ArchProfile, DangerSignal, Function, NodeId, Op, ParallelMove, PhysReg, RegClass, RegMap,
    RegionId, RegionKind,
};

use super::lower::GeneralLowerCtx;
use super::sequentialize_parallel_moves;

#[derive(Clone, Copy)]
pub(super) enum LoweredMoveStep {
    Mov { dst: PhysReg, src: PhysReg },
    SpillStore { slot: u16, src: PhysReg },
    SpillLoad { dst: PhysReg, slot: u16 },
    XorSwap(PhysReg, PhysReg),
}

impl LoweredMoveStep {
    pub(super) fn writes_reg(self, r: PhysReg) -> bool {
        match self {
            Self::Mov { dst, .. } | Self::SpillLoad { dst, .. } => dst == r,
            Self::SpillStore { .. } => false,
            Self::XorSwap(a, b) => a == r || b == r,
        }
    }

    pub(super) fn touches_reg(self, r: PhysReg) -> bool {
        self.writes_reg(r)
            || match self {
                Self::Mov { src, .. } | Self::SpillStore { src, .. } => src == r,
                Self::SpillLoad { .. } | Self::XorSwap(..) => false,
            }
    }
}

pub(super) fn try_sequentialize_acyclic(moves: &[ParallelMove]) -> Option<Vec<ParallelMove>> {
    let mut pending: Vec<ParallelMove> = moves.iter().copied().filter(|m| m.dst != m.src).collect();
    let mut ordered = Vec::with_capacity(pending.len());
    while !pending.is_empty() {
        let pos = pending
            .iter()
            .position(|m| pending.iter().all(|other| other.src != m.dst))?;
        ordered.push(pending.remove(pos));
    }
    Some(ordered)
}

pub(super) fn pick_gpr_move_scratch_for_map(
    func: &Function,
    profile: ArchProfile,
    map: &RegMap,
    aliases: &BTreeMap<NodeId, PhysReg>,
    s0: Option<PhysReg>,
    s1: Option<PhysReg>,
    scope_region: Option<RegionId>,
    scope_live_mask: Option<u32>,
    gpr_moves: &[ParallelMove],
    extra_forbidden: &[PhysReg],
) -> Option<PhysReg> {
    let mut live_mask = GeneralLowerCtx::reserved_abi_gpr_mask(func, profile, map);
    for m in gpr_moves {
        if m.dst.index < 32 {
            live_mask |= 1u32 << m.dst.index;
        }
        if m.src.index < 32 {
            live_mask |= 1u32 << m.src.index;
        }
    }
    for &r in extra_forbidden {
        if r.class == RegClass::Gpr && r.index < 32 {
            live_mask |= 1u32 << r.index;
        }
    }
    if let Some(mask) = scope_live_mask {
        live_mask |= mask;
    } else if let Some(scope_reg) = scope_region {
        let mut in_scope = vec![false; func.regions.len()];
        let mut cur = Some(scope_reg);
        while let Some(rid) = cur {
            in_scope[rid] = true;
            cur = func.regions[rid].parent;
        }
        for (&nid, &reg) in map.assignments.iter().chain(aliases.iter()) {
            if reg.class == RegClass::Gpr
                && reg.index < 32
                && let Some(node) = func.nodes.get(nid)
                && in_scope.get(node.region).copied().unwrap_or(false)
            {
                live_mask |= 1u32 << reg.index;
            }
        }
    }
    if let Some(sc) = [s0, s1]
        .into_iter()
        .flatten()
        .find(|&c| c.class == RegClass::Gpr && c.index < 32 && (live_mask & (1u32 << c.index)) == 0)
    {
        return Some(sc);
    }
    if scope_live_mask.is_none() && scope_region.is_none() {
        return None;
    }
    let max_gprs = profile.budget().max_gprs.min(32);
    let cands = || {
        (0..max_gprs)
            .rev()
            .map(|i| PhysReg::gpr(i as u8))
            .filter(|r| (live_mask & (1u32 << r.index)) == 0)
    };
    cands()
        .find(|&r| !profile.is_callee_saved(r))
        .or_else(|| cands().next())
}

pub(super) fn sequentialize_vec_moves_for_map(
    profile: ArchProfile,
    map: &RegMap,
    vec_moves: &[ParallelMove],
) -> Result<Vec<ParallelMove>, DangerSignal> {
    if vec_moves.is_empty() {
        return Ok(Vec::new());
    }
    let budget = profile.budget();
    let scratch = map
        .scratch_vec
        .into_iter()
        .chain(
            (0..budget.max_vecs.min(32))
                .rev()
                .map(|i| PhysReg::vec(i as u8)),
        )
        .find(|&c| {
            !vec_moves.iter().any(|m| m.dst == c || m.src == c)
                && !map.assignments.values().any(|&a| a == c)
        })
        .or_else(|| {
            map.scratch_vec
                .filter(|&c| !vec_moves.iter().any(|m| m.dst == c || m.src == c))
        })
        .ok_or(DangerSignal::RegisterSpill {
            profile,
            peak_gprs: 0,
            max_gprs: budget.max_gprs,
            peak_vecs: budget.max_vecs + 1,
            max_vecs: budget.max_vecs,
        })?;
    Ok(sequentialize_parallel_moves(vec_moves, scratch))
}

pub(super) fn compute_region_in_theta(func: &Function) -> Vec<bool> {
    let n_regs = func.regions.len();
    let mut in_theta = vec![false; n_regs];
    for r in 0..n_regs {
        let mut cur = Some(r);
        let mut hops = 0usize;
        while let Some(rid) = cur {
            if hops >= n_regs {
                break;
            }
            hops += 1;
            match func.regions.get(rid).map(|reg| &reg.kind) {
                Some(RegionKind::ThetaBody { .. }) => {
                    in_theta[r] = true;
                    break;
                }
                Some(RegionKind::GammaBranch { gamma_node, .. }) => {
                    cur = func.nodes.get(*gamma_node).map(|n| n.region);
                }
                _ => break,
            }
        }
    }
    in_theta
}

impl<'a> GeneralLowerCtx<'a> {
    fn dedup_and_partition_moves(
        moves: &[ParallelMove],
    ) -> Result<(Vec<ParallelMove>, Vec<ParallelMove>), DangerSignal> {
        let mut dedup: Vec<ParallelMove> = Vec::with_capacity(moves.len());
        for &m in moves {
            if let Some(prev) = dedup.iter().find(|p| p.dst == m.dst) {
                if prev.src == m.src {
                    continue;
                }
                return Err(DangerSignal::MalformedBinary {
                    detail: format!(
                        "duplicate destination {:?} in parallel moves (conflicting sources {:?} vs {:?})",
                        m.dst, prev.src, m.src
                    ),
                });
            }
            dedup.push(m);
        }
        Ok(dedup
            .into_iter()
            .partition(|m| m.dst.class == RegClass::Gpr && m.src.class == RegClass::Gpr))
    }

    pub(super) fn sequentialize_checked_in_scope(
        &mut self,
        in_theta: bool,
        moves: &[ParallelMove],
        scope_live_mask: u32,
        extra_forbidden: &[PhysReg],
    ) -> Result<Vec<LoweredMoveStep>, DangerSignal> {
        if moves.is_empty() {
            return Ok(Vec::new());
        }
        let (gpr_moves, vec_moves) = Self::dedup_and_partition_moves(moves)?;
        let mut ordered = Vec::with_capacity(moves.len() + 2);
        if !gpr_moves.is_empty() {
            let (s0, s1) = self.spill_scratches();
            if let Some(scratch) = pick_gpr_move_scratch_for_map(
                self.func,
                self.profile,
                self.map,
                &self.aliases,
                s0,
                s1,
                None,
                Some(scope_live_mask),
                &gpr_moves,
                extra_forbidden,
            ) {
                for mv in sequentialize_parallel_moves(&gpr_moves, scratch) {
                    ordered.push(LoweredMoveStep::Mov {
                        dst: mv.dst,
                        src: mv.src,
                    });
                }
            } else if let Some(acyclic) = try_sequentialize_acyclic(&gpr_moves) {
                for mv in acyclic {
                    ordered.push(LoweredMoveStep::Mov {
                        dst: mv.dst,
                        src: mv.src,
                    });
                }
            } else if !self.allow_stack_scratch {
                return Err(self.spill_signal());
            } else {
                let has_alloc = self
                    .func
                    .nodes
                    .iter()
                    .any(|n| matches!(n.op, Op::Alloc { .. }));
                if !in_theta && !has_alloc {
                    const SENTINEL: PhysReg = PhysReg::gpr(u8::MAX);
                    let slot = self.alloc_stack_scratch_slot();
                    for mv in sequentialize_parallel_moves(&gpr_moves, SENTINEL) {
                        if mv.dst == SENTINEL {
                            ordered.push(LoweredMoveStep::SpillStore { slot, src: mv.src });
                        } else if mv.src == SENTINEL {
                            ordered.push(LoweredMoveStep::SpillLoad { dst: mv.dst, slot });
                        } else {
                            ordered.push(LoweredMoveStep::Mov {
                                dst: mv.dst,
                                src: mv.src,
                            });
                        }
                    }
                } else {
                    let mut pending: Vec<ParallelMove> = gpr_moves
                        .iter()
                        .copied()
                        .filter(|m| m.dst != m.src)
                        .collect();
                    while !pending.is_empty() {
                        if let Some(pos) = pending
                            .iter()
                            .position(|m| pending.iter().all(|other| other.src != m.dst))
                        {
                            let mv = pending.remove(pos);
                            ordered.push(LoweredMoveStep::Mov {
                                dst: mv.dst,
                                src: mv.src,
                            });
                            continue;
                        }
                        let first = pending.remove(0);
                        ordered.push(LoweredMoveStep::XorSwap(first.dst, first.src));
                        for m in &mut pending {
                            if m.src == first.dst {
                                m.src = first.src;
                            }
                        }
                        pending.retain(|m| m.dst != m.src);
                    }
                }
            }
        }
        for mv in sequentialize_vec_moves_for_map(self.profile, self.map, &vec_moves)? {
            ordered.push(LoweredMoveStep::Mov {
                dst: mv.dst,
                src: mv.src,
            });
        }
        Ok(ordered)
    }
}
