use std::collections::{BTreeMap, BTreeSet};

use crate::ir::lattice::{NodeId, RegionId};
use crate::ir::rvsdg::{
    BufAccess, EffectAccess, Function, MemSliceToken, Op, effects_commute, node_slice_token,
};

/// Outcome of querying whether two RVSDG nodes inside a region may commute.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CommuteVerdict {
    /// Safe to reorder: disjoint alias groups (or read-only), no value
    /// data dependence, and all dominating `proof_guards` remain satisfied.
    Commutes,
    /// Blocked by a read/write or write/write hazard in `alias_group`.
    BlockedByAliasGroup(u8),
    /// Reordering would hoist a guarded operation above its dominating guard.
    BlockedByGuardDominance(NodeId),
    /// Blocked by direct or transitive value data dependence or `MemInit`.
    BlockedByDataDep,
}

impl CommuteVerdict {
    /// Returns `true` iff reordering is proven valid.
    #[must_use]
    pub const fn commutes(self) -> bool {
        matches!(self, Self::Commutes)
    }
}

/// Summary of all buffer declarations and memory operations belonging to a
/// single `BufDecl::alias_group`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AliasZone {
    pub alias_group: u16,
    pub bufs: Vec<u8>,
    pub has_mutable: bool,
    pub reads: Vec<NodeId>,
    pub writes: Vec<NodeId>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum MemEffect {
    Pure,
    MemRoot,
    GuardBarrier,
    GroupAccess {
        alias_group: u16,
        is_write: bool,
    },
    RegionEffect {
        groups: BTreeMap<u16, bool>,
        opaque: bool,
    },
    UnknownBuf,
}

/// Partition of RVSDG memory operations by `BufDecl::alias_group` and
/// `BufAccess`, paired with `Region::proof_guards` dominance metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AliasZoneMap {
    zones: BTreeMap<u16, AliasZone>,
    buf_groups: BTreeMap<u8, (u16, BufAccess)>,
    node_effects: BTreeMap<NodeId, MemEffect>,
    region_guards: BTreeMap<RegionId, BTreeMap<NodeId, NodeId>>,
}

impl AliasZoneMap {
    /// Constructs an `AliasZoneMap` from an RVSDG [`Function`].
    #[must_use]
    pub fn from_function(func: &Function) -> Self {
        let mut zones: BTreeMap<u16, AliasZone> = BTreeMap::new();
        let mut buf_groups: BTreeMap<u8, (u16, BufAccess)> = BTreeMap::new();
        for decl in &func.bufs {
            buf_groups.insert(decl.id, (decl.alias_group, decl.access));
            let zone = zones.entry(decl.alias_group).or_insert_with(|| AliasZone {
                alias_group: decl.alias_group,
                bufs: Vec::new(),
                has_mutable: false,
                reads: Vec::new(),
                writes: Vec::new(),
            });
            zone.bufs.push(decl.id);
            if matches!(decl.access, BufAccess::MutNoAlias) {
                zone.has_mutable = true;
            }
        }

        let mut node_effects = BTreeMap::new();
        for node in &func.nodes {
            let eff = match &node.op {
                Op::Load { buf, .. } | Op::CheckGen { buf, .. } => {
                    if let Some(&(group, _)) = buf_groups.get(buf) {
                        if let Some(zone) = zones.get_mut(&group) {
                            zone.reads.push(node.id);
                        }
                        MemEffect::GroupAccess {
                            alias_group: group,
                            is_write: false,
                        }
                    } else {
                        MemEffect::UnknownBuf
                    }
                }
                Op::Store { buf, .. }
                | Op::Alloc { buf, .. }
                | Op::Free { buf, .. }
                | Op::Init { buf, .. } => {
                    if let Some(&(group, _)) = buf_groups.get(buf) {
                        if let Some(zone) = zones.get_mut(&group) {
                            zone.has_mutable = true;
                            zone.writes.push(node.id);
                        }
                        MemEffect::GroupAccess {
                            alias_group: group,
                            is_write: true,
                        }
                    } else {
                        MemEffect::UnknownBuf
                    }
                }
                Op::MemInit => MemEffect::MemRoot,
                Op::SafetyAssert { .. } | Op::HostEffect { .. } => MemEffect::GuardBarrier,
                Op::Project { .. } if node.ty.is_mem_token() => MemEffect::RegionEffect {
                    groups: BTreeMap::new(),
                    opaque: true,
                },
                Op::Gamma { branches, .. } => {
                    Self::collect_region_list_effect(func, branches, &buf_groups)
                }
                Op::Theta { body, .. } => {
                    Self::collect_region_list_effect(func, &[*body], &buf_groups)
                }
                _ => MemEffect::Pure,
            };
            node_effects.insert(node.id, eff);
        }

        let mut region_guards = BTreeMap::new();
        for reg in &func.regions {
            region_guards.insert(reg.id, reg.proof_guards.clone());
        }

        Self {
            zones,
            buf_groups,
            node_effects,
            region_guards,
        }
    }

    /// Alias for [`Self::from_function`].
    #[must_use]
    pub fn new(func: &Function) -> Self {
        Self::from_function(func)
    }

    fn collect_region_list_effect(
        func: &Function,
        roots: &[RegionId],
        buf_groups: &BTreeMap<u8, (u16, BufAccess)>,
    ) -> MemEffect {
        let mut groups: BTreeMap<u16, bool> = BTreeMap::new();
        let mut opaque = false;
        let mut stack = roots.to_vec();
        let mut visited = BTreeSet::new();
        while let Some(rid) = stack.pop() {
            if !visited.insert(rid) {
                continue;
            }
            let Some(reg) = func.regions.get(rid) else {
                opaque = true;
                continue;
            };
            for &nid in &reg.nodes {
                let Some(node) = func.nodes.get(nid) else {
                    opaque = true;
                    continue;
                };
                match &node.op {
                    Op::Load { buf, .. } | Op::CheckGen { buf, .. } => {
                        if let Some(&(group, _)) = buf_groups.get(buf) {
                            groups.entry(group).or_insert(false);
                        } else {
                            opaque = true;
                        }
                    }
                    Op::Store { buf, .. }
                    | Op::Alloc { buf, .. }
                    | Op::Free { buf, .. }
                    | Op::Init { buf, .. } => {
                        if let Some(&(group, _)) = buf_groups.get(buf) {
                            let w = groups.entry(group).or_insert(false);
                            *w = true;
                        } else {
                            opaque = true;
                        }
                    }
                    Op::SafetyAssert { .. } | Op::HostEffect { .. } => {
                        opaque = true;
                    }
                    Op::Gamma { branches, .. } => stack.extend_from_slice(branches),
                    Op::Theta { body, .. } => stack.push(*body),
                    _ => {}
                }
            }
        }
        MemEffect::RegionEffect { groups, opaque }
    }

    /// Returns the number of declared alias zones.
    #[must_use]
    pub fn zone_count(&self) -> usize {
        self.zones.len()
    }

    /// Returns the [`AliasZone`] metadata for `alias_group`, if declared.
    #[must_use]
    pub fn zone(&self, alias_group: u16) -> Option<&AliasZone> {
        self.zones.get(&alias_group)
    }

    /// Returns the `(alias_group, BufAccess)` classification of buffer `buf`.
    #[must_use]
    pub fn buf_info(&self, buf: u8) -> Option<(u16, BufAccess)> {
        self.buf_groups.get(&buf).copied()
    }

    /// Returns `true` if `alias_group` exists and contains no mutable buffers or writes.
    #[must_use]
    pub fn is_read_only_zone(&self, alias_group: u16) -> bool {
        self.zones
            .get(&alias_group)
            .is_some_and(|z| !z.has_mutable && z.writes.is_empty())
    }

    /// Returns the dominating proof guard bound to `node` in `region`, if any.
    #[must_use]
    pub fn guard_of(&self, region: RegionId, node: NodeId) -> Option<NodeId> {
        self.region_guards
            .get(&region)
            .and_then(|m| m.get(&node).copied())
    }

    const fn group_to_u8(group: u16) -> u8 {
        if group <= u8::MAX as u16 {
            group as u8
        } else {
            u8::MAX
        }
    }

    /// Checks whether operations `a` and `b` inside `region` of `func` may be
    /// safely commuted past one another.
    ///
    /// Enforces:
    /// 1. `Region::proof_guards` strict dominance for guarded operations.
    /// 2. Direct and transitive non-`MemToken` data dependencies (`MemInit`
    ///    cannot be crossed by any memory-token consumer).
    /// 3. Disjoint `alias_group` / read-only commutation, failing closed on
    ///    same-group read/write or write/write hazards.
    #[must_use]
    pub fn can_commute_ops(
        &self,
        func: &Function,
        region: RegionId,
        a: NodeId,
        b: NodeId,
    ) -> CommuteVerdict {
        if a == b {
            return CommuteVerdict::Commutes;
        }
        let Some(reg) = func.regions.get(region) else {
            return CommuteVerdict::BlockedByDataDep;
        };
        let Some(pos_a) = reg.nodes.iter().position(|&id| id == a) else {
            return CommuteVerdict::BlockedByDataDep;
        };
        let Some(pos_b) = reg.nodes.iter().position(|&id| id == b) else {
            return CommuteVerdict::BlockedByDataDep;
        };

        let (earlier_id, earlier_pos, later_id, later_pos) = if pos_a < pos_b {
            (a, pos_a, b, pos_b)
        } else {
            (b, pos_b, a, pos_a)
        };

        if let Some(&guard) = reg.proof_guards.get(&later_id) {
            if !func.guard_dominates(region, guard, later_id) || guard == earlier_id {
                return CommuteVerdict::BlockedByGuardDominance(guard);
            }
            if let Some(g_pos) = reg.nodes.iter().position(|&id| id == guard)
                && g_pos >= earlier_pos
            {
                return CommuteVerdict::BlockedByGuardDominance(guard);
            }
        }

        let eff_earlier = self
            .node_effects
            .get(&earlier_id)
            .cloned()
            .unwrap_or(MemEffect::Pure);
        let eff_later = self
            .node_effects
            .get(&later_id)
            .cloned()
            .unwrap_or(MemEffect::Pure);

        if matches!(eff_earlier, MemEffect::GuardBarrier) && !matches!(eff_later, MemEffect::Pure) {
            return CommuteVerdict::BlockedByGuardDominance(earlier_id);
        }

        if Self::has_value_data_dep(
            func,
            &reg.nodes[earlier_pos..=later_pos],
            earlier_id,
            later_id,
        ) {
            return CommuteVerdict::BlockedByDataDep;
        }

        if matches!(eff_earlier, MemEffect::MemRoot) && Self::consumes_mem_token(func, later_id) {
            return CommuteVerdict::BlockedByDataDep;
        }

        Self::check_effect_commutation(&eff_earlier, &eff_later, earlier_id)
    }

    fn consumes_mem_token(func: &Function, node_id: NodeId) -> bool {
        let Some(node) = func.nodes.get(node_id) else {
            return true;
        };
        let mut ops = Vec::new();
        node.op.operands(&mut ops);
        ops.into_iter()
            .any(|op_id| func.nodes.get(op_id).is_some_and(|n| n.ty.is_mem_token()))
    }

    fn has_value_data_dep(
        func: &Function,
        slice: &[NodeId],
        earlier_id: NodeId,
        later_id: NodeId,
    ) -> bool {
        let earlier_is_mem = func
            .nodes
            .get(earlier_id)
            .is_some_and(|n| n.ty.is_mem_token());
        let mut tainted = BTreeSet::new();
        tainted.insert(earlier_id);
        let mut ops = Vec::new();
        for &nid in slice.iter().skip(1) {
            let Some(node) = func.nodes.get(nid) else {
                return true;
            };
            ops.clear();
            node.op.operands(&mut ops);
            let hits = ops.iter().any(|&op_id| {
                if !tainted.contains(&op_id) {
                    return false;
                }
                if op_id == earlier_id && earlier_is_mem {
                    return false;
                }
                func.nodes
                    .get(op_id)
                    .is_some_and(|src| !src.ty.is_mem_token())
            });
            if hits {
                if nid == later_id {
                    return true;
                }
                tainted.insert(nid);
            }
        }
        false
    }

    fn check_effect_commutation(
        eff_a: &MemEffect,
        eff_b: &MemEffect,
        earlier_id: NodeId,
    ) -> CommuteVerdict {
        match (eff_a, eff_b) {
            (MemEffect::Pure, _) | (_, MemEffect::Pure) => CommuteVerdict::Commutes,
            (MemEffect::MemRoot, _) | (_, MemEffect::MemRoot) => CommuteVerdict::BlockedByDataDep,
            (MemEffect::GuardBarrier, _) | (_, MemEffect::GuardBarrier) => {
                CommuteVerdict::BlockedByGuardDominance(earlier_id)
            }
            (MemEffect::UnknownBuf, _) | (_, MemEffect::UnknownBuf) => {
                CommuteVerdict::BlockedByAliasGroup(0)
            }
            (
                MemEffect::GroupAccess {
                    alias_group: ga,
                    is_write: wa,
                },
                MemEffect::GroupAccess {
                    alias_group: gb,
                    is_write: wb,
                },
            ) => {
                if ga == gb && (*wa || *wb) {
                    CommuteVerdict::BlockedByAliasGroup(Self::group_to_u8(*ga))
                } else {
                    CommuteVerdict::Commutes
                }
            }
            (
                MemEffect::GroupAccess {
                    alias_group: ga,
                    is_write: wa,
                },
                MemEffect::RegionEffect { groups, opaque },
            )
            | (
                MemEffect::RegionEffect { groups, opaque },
                MemEffect::GroupAccess {
                    alias_group: ga,
                    is_write: wa,
                },
            ) => {
                if *opaque {
                    return CommuteVerdict::BlockedByAliasGroup(Self::group_to_u8(*ga));
                }
                if let Some(&wb) = groups.get(ga)
                    && (*wa || wb)
                {
                    return CommuteVerdict::BlockedByAliasGroup(Self::group_to_u8(*ga));
                }
                CommuteVerdict::Commutes
            }
            (
                MemEffect::RegionEffect {
                    groups: g1,
                    opaque: o1,
                },
                MemEffect::RegionEffect {
                    groups: g2,
                    opaque: o2,
                },
            ) => {
                if *o1 || *o2 {
                    return CommuteVerdict::BlockedByAliasGroup(0);
                }
                for (&g, &w1) in g1 {
                    if let Some(&w2) = g2.get(&g)
                        && (w1 || w2)
                    {
                        return CommuteVerdict::BlockedByAliasGroup(Self::group_to_u8(g));
                    }
                }
                CommuteVerdict::Commutes
            }
        }
    }

    /// Returns the fine-grained [`MemSliceToken`] for `node_id` in `func`, if any.
    #[must_use]
    pub fn slice_token_of(&self, func: &Function, node_id: NodeId) -> Option<MemSliceToken> {
        node_slice_token(func, node_id)
    }

    /// Checks commutation of `a` and `b` in `region` using both `AliasZoneMap`
    /// guard/data-dep checks and the decidable `effects_commute` law.
    #[must_use]
    pub fn can_commute_slice_tokens(
        &self,
        func: &Function,
        region: RegionId,
        a: NodeId,
        b: NodeId,
    ) -> CommuteVerdict {
        let verdict = self.can_commute_ops(func, region, a, b);
        if !verdict.commutes() {
            return verdict;
        }
        if let (Some(ta), Some(tb)) = (self.slice_token_of(func, a), self.slice_token_of(func, b))
            && !effects_commute(ta, tb)
        {
            if matches!(ta.access, EffectAccess::HostIo) {
                return CommuteVerdict::BlockedByGuardDominance(a);
            }
            if matches!(tb.access, EffectAccess::HostIo) {
                return CommuteVerdict::BlockedByGuardDominance(b);
            }
            return CommuteVerdict::BlockedByAliasGroup(Self::group_to_u8(ta.alias_group));
        }
        CommuteVerdict::Commutes
    }
}

/// Convenience helper constructing an [`AliasZoneMap`] for `func` and checking
/// commutation between `a` and `b` inside `region`.
#[must_use]
pub fn can_commute_ops(func: &Function, region: RegionId, a: NodeId, b: NodeId) -> CommuteVerdict {
    AliasZoneMap::from_function(func).can_commute_ops(func, region, a, b)
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;
    use crate::ir::lattice::{CmpKind, Interval, MAX_DBM_VARS, TOP_HI, ValueDomain};
    use crate::ir::packed_dbm::PackedDbm;
    use crate::ir::rvsdg::{BufDecl, ElemTy};

    #[test]
    fn packed_dbm_scales_to_256_vars_across_64_clusters_sub_5ms() {
        let t0 = Instant::now();
        let mut pdbm = PackedDbm::new();

        for cluster in 0..64usize {
            let base = cluster * 4;
            let (v_base, v_idx, v_limit, v_end) = (base, base + 1, base + 2, base + 3);
            assert!(pdbm.add_lower(v_idx, 0));
            assert!(pdbm.add_diff(v_base, v_idx, 0));
            assert!(pdbm.add_diff(v_idx, v_limit, -1));
            assert!(pdbm.add_diff(v_limit, v_end, 0));
            assert!(pdbm.add_upper(v_end, 4096));
        }
        assert!(pdbm.close());
        let elapsed = t0.elapsed();

        assert_eq!(pdbm.pack_count(), 64);
        assert!(pdbm.max_pack_size() <= 4);
        assert_eq!(pdbm.max_pack_size(), 4);
        assert_eq!(pdbm.tracked_vars().len(), 256);

        for cluster in 0..64usize {
            let base = cluster * 4;
            let (v_idx, v_end) = (base + 1, base + 3);
            assert_eq!(pdbm.diff_bound(v_idx, v_end), Some(-1));
            assert!(pdbm.discharge_oob(v_idx, 1, v_end));
            assert!(!pdbm.discharge_oob(v_idx, 2, v_end));
        }

        eprintln!(
            "[packed_dbm] 256 vars across {} packs (max_pack_size={}) closed in {:?}",
            pdbm.pack_count(),
            pdbm.max_pack_size(),
            elapsed
        );
        assert!(
            elapsed < Duration::from_millis(5),
            "256-var PackedDbm exceeded 5 ms budget: {elapsed:?}"
        );
    }

    #[test]
    fn packed_dbm_cross_pack_merge_and_subsumes_order_independence() {
        let (a, b, c, d): (NodeId, NodeId, NodeId, NodeId) = (10, 20, 30, 40);

        let mut unmerged = PackedDbm::new();
        assert!(unmerged.add_diff(a, b, 3));
        assert!(unmerged.add_diff(c, d, 5));
        assert_eq!(unmerged.pack_count(), 2);
        assert_eq!(unmerged.diff_bound(a, d), None);

        let mut merged_fwd = unmerged.clone();
        assert!(merged_fwd.add_diff(b, c, 2));
        assert_eq!(merged_fwd.pack_count(), 1);
        assert_eq!(merged_fwd.max_pack_size(), 4);
        assert_eq!(merged_fwd.diff_bound(a, d), Some(10));
        assert_ne!(merged_fwd.diff_bound(a, d), unmerged.diff_bound(a, d));

        // Reverse pack and slot insertion order must produce semantically equivalent state.
        let mut merged_rev = PackedDbm::new();
        assert!(merged_rev.add_diff(c, d, 5));
        assert!(merged_rev.add_diff(a, b, 3));
        assert!(merged_rev.add_diff(b, c, 2));

        assert!(merged_fwd.subsumes(&merged_rev));
        assert!(merged_rev.subsumes(&merged_fwd));
        assert!(merged_fwd.subsumes(&unmerged));
        assert!(!unmerged.subsumes(&merged_fwd));
        assert_ne!(
            merged_fwd.subsumes(&unmerged),
            unmerged.subsumes(&merged_fwd)
        );
    }

    #[test]
    fn packed_dbm_exceeds_max_vars_graceful_unary_fallback_and_lattice_ops() {
        let mut pdbm = PackedDbm::new();
        for i in 0..MAX_DBM_VARS {
            assert!(pdbm.add_diff(i, i + 1, 0));
            if i + 1 >= MAX_DBM_VARS - 1 {
                break;
            }
        }
        for i in 0..MAX_DBM_VARS {
            assert!(pdbm.add_lower(i, 0));
        }
        let anchor = MAX_DBM_VARS - 1;
        assert!(pdbm.add_upper(anchor, 100));
        assert_eq!(pdbm.max_pack_size(), MAX_DBM_VARS);

        let external = 999usize;
        assert!(pdbm.add_lower(external, 10));
        assert!(pdbm.add_upper(external, 200));

        // Merging pack(anchor) [size 32] + pack(external) [size 1] > MAX_DBM_VARS:
        // must NOT panic or exceed MAX_DBM_VARS, and must soundly tighten unary bounds.
        assert!(pdbm.add_diff(external, anchor, -5));
        assert!(pdbm.max_pack_size() <= MAX_DBM_VARS);
        assert_eq!(pdbm.unary_bounds(external), Some(Interval::range(10, 95)));

        // Contradictory cross-pack bound must fail closed via unary tightening.
        let mut conflict = pdbm.clone();
        assert!(!conflict.add_diff(anchor, external, -100));
        assert!(conflict.is_bottom());

        // Exercise forget, join, widen, narrow across independent packs.
        let mut p1 = PackedDbm::new();
        assert!(p1.add_lower(1, 0));
        assert!(p1.add_diff(1, 2, -1));
        assert!(p1.add_upper(2, 10));

        let mut p2 = PackedDbm::new();
        assert!(p2.add_lower(1, 0));
        assert!(p2.add_diff(1, 2, -1));
        assert!(p2.add_upper(2, 20));

        let joined = p1.join(&p2);
        assert_eq!(joined.diff_bound(1, 2), Some(-1));
        assert_eq!(joined.unary_bounds(2), Some(Interval::range(1, 20)));

        let widened = p1.widen(&joined);
        assert_eq!(widened.diff_bound(1, 2), Some(-1));
        assert_eq!(widened.unary_bounds(2), Some(Interval::range(1, TOP_HI)));

        let narrowed = widened.narrow(&joined);
        assert_eq!(narrowed.unary_bounds(2), Some(Interval::range(1, 20)));

        let mut forgotten = narrowed.clone();
        forgotten.forget(1);
        assert_eq!(forgotten.unary_bounds(1), None);
        assert_eq!(forgotten.unary_bounds(2), Some(Interval::range(1, 20)));
    }

    #[test]
    fn alias_zone_map_commutation_knockout() {
        let mut func = Function::new("alias_zone_knockout");
        let idx = func.add_param("idx", ElemTy::I64, ValueDomain::range(0, 63));
        let val = func.add_param("val", ElemTy::I64, ValueDomain::top());
        let mk = |f: &mut Function, id, name: &str, access, alias_group| {
            f.add_buf(BufDecl {
                id,
                name: name.to_owned(),
                access,
                elem_ty: ElemTy::I64,
                lanes: 1,
                static_len: Some(64),
                domain: ValueDomain::top(),
                pre_init: true,
                alias_group,
            })
        };
        let buf_ro = mk(&mut func, 0, "ro_src", BufAccess::ReadOnly, 0);
        let buf_mut_other = mk(&mut func, 1, "dst_grp1", BufAccess::MutNoAlias, 1);
        let buf_mut_same = mk(&mut func, 2, "dst_grp0", BufAccess::MutNoAlias, 0);
        let root = func.root_region;
        let mem0 = func.push_node(root, ElemTy::MemToken, Op::MemInit);
        let len = func.push_node(root, ElemTy::I64, Op::SliceLen(buf_ro));
        let guard = func.push_node(root, ElemTy::I64, Op::BoundsCheck { idx, len });
        let st = |f: &mut Function, mem, buf, val| {
            f.push_node(root, ElemTy::MemToken, Op::Store { mem, buf, idx, val })
        };
        let ld = |f: &mut Function, mem, idx, g| {
            let n = f.push_node(
                root,
                ElemTy::I64,
                Op::Load {
                    mem,
                    buf: buf_ro,
                    idx,
                },
            );
            f.bind_proof_guard(root, n, g);
            n
        };
        let store_grp1 = st(&mut func, mem0, buf_mut_other, val);
        let load_grp0 = ld(&mut func, store_grp1, guard, guard);
        let store_grp0 = st(&mut func, store_grp1, buf_mut_same, val);
        let load_grp0_after = ld(&mut func, store_grp0, guard, guard);
        let store_dep = st(&mut func, store_grp0, buf_mut_other, load_grp0_after);
        let late_guard = func.push_node(root, ElemTy::Bool, Op::Cmp(CmpKind::Lt, idx, len));
        let late_load_grp0 = ld(&mut func, store_grp1, idx, late_guard);
        func.set_results(root, vec![load_grp0_after]);

        let zones = AliasZoneMap::from_function(&func);
        assert_eq!(zones.zone_count(), 2);
        assert!(!zones.is_read_only_zone(0) && !zones.is_read_only_zone(1));
        let v_disjoint = zones.can_commute_ops(&func, root, store_grp1, load_grp0);
        let v_same = zones.can_commute_ops(&func, root, store_grp0, load_grp0_after);
        let v_guard = zones.can_commute_ops(&func, root, guard, load_grp0);
        assert_eq!(v_disjoint, CommuteVerdict::Commutes);
        assert_eq!(v_same, CommuteVerdict::BlockedByAliasGroup(0));
        assert_ne!(v_disjoint, v_same);
        assert_eq!(v_guard, CommuteVerdict::BlockedByGuardDominance(guard));
        assert_ne!(v_guard, v_disjoint);
        assert_eq!(
            can_commute_ops(&func, root, store_grp1, late_load_grp0),
            CommuteVerdict::BlockedByGuardDominance(late_guard)
        );
        assert_eq!(
            zones.can_commute_ops(&func, root, load_grp0_after, store_dep),
            CommuteVerdict::BlockedByDataDep
        );
    }
}
