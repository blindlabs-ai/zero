//! Fine-grained affine memory slice tokens (`MemSliceToken`) and
//! `HostIo` barrier classification over RVSDG `BufDecl::alias_group`.

use std::collections::BTreeMap;

use crate::ir::lattice::{NodeId, RegionId};
use crate::ir::rvsdg::{BufAccess, BufDecl, Function, Op};

/// Access capability carried by an affine `MemSliceToken`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EffectAccess {
    /// Non-mutating slice read; commutes with other `ReadOnly` tokens and
    /// with writes to strictly disjoint `alias_group`s.
    ReadOnly,
    /// Exclusive mutable slice access; commutes only with non-`HostIo`
    /// tokens having a strictly different `alias_group`.
    MutNoAlias,
    /// Opaque host/external I/O or safety barrier; never commutes.
    HostIo,
}

/// Decidable affine token tagging an RVSDG memory operation with its
/// `BufDecl::alias_group` and `EffectAccess` mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MemSliceToken {
    pub alias_group: u16,
    pub access: EffectAccess,
}

impl MemSliceToken {
    /// Constructs a `ReadOnly` slice token for `alias_group`.
    #[must_use]
    pub const fn read_only(alias_group: u16) -> Self {
        Self {
            alias_group,
            access: EffectAccess::ReadOnly,
        }
    }

    /// Constructs a `MutNoAlias` slice token for `alias_group`.
    #[must_use]
    pub const fn mut_no_alias(alias_group: u16) -> Self {
        Self {
            alias_group,
            access: EffectAccess::MutNoAlias,
        }
    }

    /// Constructs a strict `HostIo` barrier token.
    #[must_use]
    pub const fn host_io() -> Self {
        Self {
            alias_group: u16::MAX,
            access: EffectAccess::HostIo,
        }
    }

    /// Projects a `BufDecl` and operation mutability onto a `MemSliceToken`.
    #[must_use]
    pub const fn from_buf_decl(decl: &BufDecl, is_write: bool) -> Self {
        if is_write {
            Self::mut_no_alias(decl.alias_group)
        } else {
            Self::read_only(decl.alias_group)
        }
    }
}

/// Decidable commutation law for two `MemSliceToken`s:
/// - `HostIo` is a strict barrier (never commutes);
/// - `ReadOnly`/`ReadOnly` always commute;
/// - `a.alias_group != b.alias_group` with non-`HostIo` commutes;
/// - equal `alias_group` with any `MutNoAlias` never commutes.
#[must_use]
pub const fn effects_commute(a: MemSliceToken, b: MemSliceToken) -> bool {
    if matches!(a.access, EffectAccess::HostIo) || matches!(b.access, EffectAccess::HostIo) {
        return false;
    }
    match (a.access, b.access) {
        (EffectAccess::ReadOnly, EffectAccess::ReadOnly) => true,
        _ => a.alias_group != b.alias_group,
    }
}

/// Classification of projected RVSDG effect spines.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EffectTokenKind {
    SliceMem { alias_group: u16 },
    HostIo,
    GlobalFallback,
}

/// Interprocedural summary of alias-group reads/writes and host-I/O barriers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CalleeEffectSummary {
    pub read_groups_mask: u64,
    pub write_groups_mask: u64,
    pub touches_host_io: bool,
    pub pure_when_guards_hold: bool,
}

impl CalleeEffectSummary {
    const fn group_bit(alias_group: u16) -> u64 {
        1u64 << ((alias_group as u32) & 63)
    }

    /// Summarizes all read/write alias groups and `HostIo` barriers in `func`.
    #[must_use]
    pub fn from_function(func: &Function) -> Self {
        let mut read_groups_mask = 0u64;
        let mut write_groups_mask = 0u64;
        let mut touches_host_io = false;
        let mut has_impure = false;

        for node in &func.nodes {
            match &node.op {
                Op::Load { buf, .. } | Op::CheckGen { buf, .. } => {
                    has_impure = true;
                    if let Some(decl) = func.bufs.get(usize::from(*buf)) {
                        read_groups_mask |= Self::group_bit(decl.alias_group);
                    } else {
                        touches_host_io = true;
                    }
                }
                Op::Store { buf, .. }
                | Op::Alloc { buf, .. }
                | Op::Free { buf, .. }
                | Op::Init { buf, .. } => {
                    has_impure = true;
                    if let Some(decl) = func.bufs.get(usize::from(*buf)) {
                        write_groups_mask |= Self::group_bit(decl.alias_group);
                    } else {
                        touches_host_io = true;
                    }
                }
                Op::HostEffect { .. } => {
                    has_impure = true;
                    touches_host_io = true;
                }
                _ => {}
            }
        }

        Self {
            read_groups_mask,
            write_groups_mask,
            touches_host_io,
            pure_when_guards_hold: !has_impure,
        }
    }

    /// Returns `true` iff two callee summaries have non-conflicting alias masks
    /// and neither acts as a `HostIo` barrier.
    #[must_use]
    pub const fn disjoint_with(&self, other: &Self) -> bool {
        if self.touches_host_io || other.touches_host_io {
            return false;
        }
        (self.write_groups_mask & (other.read_groups_mask | other.write_groups_mask)) == 0
            && (other.write_groups_mask & self.read_groups_mask) == 0
    }
}

/// Returns the `MemSliceToken` for a leaf RVSDG memory or barrier node, if any.
#[must_use]
pub fn node_slice_token(func: &Function, node_id: NodeId) -> Option<MemSliceToken> {
    let node = func.nodes.get(node_id)?;
    match &node.op {
        Op::Load { buf, .. } | Op::CheckGen { buf, .. } => func
            .bufs
            .get(usize::from(*buf))
            .map(|decl| MemSliceToken::from_buf_decl(decl, false))
            .or(Some(MemSliceToken::host_io())),
        Op::Store { buf, .. }
        | Op::Alloc { buf, .. }
        | Op::Free { buf, .. }
        | Op::Init { buf, .. } => func
            .bufs
            .get(usize::from(*buf))
            .map(|decl| MemSliceToken::from_buf_decl(decl, true))
            .or(Some(MemSliceToken::host_io())),
        Op::HostEffect { .. } | Op::SafetyAssert { .. } | Op::MemInit => {
            Some(MemSliceToken::host_io())
        }
        _ => None,
    }
}

/// Returns `(buf, mem)` for a leaf RVSDG memory operation, if any.
#[must_use]
pub const fn node_mem_buf_and_input(op: &Op) -> Option<(u8, NodeId)> {
    match *op {
        Op::Load { mem, buf, .. }
        | Op::CheckGen { mem, buf, .. }
        | Op::Store { mem, buf, .. }
        | Op::Alloc { mem, buf, .. }
        | Op::Free { mem, buf, .. }
        | Op::Init { mem, buf, .. } => Some((buf, mem)),
        _ => None,
    }
}

/// Returns the buffer index referenced by a leaf RVSDG memory operation, if any.
#[must_use]
pub const fn node_mem_buf(op: &Op) -> Option<u8> {
    match node_mem_buf_and_input(op) {
        Some((buf, _)) => Some(buf),
        None => None,
    }
}

/// Returns the incoming `MemToken` operand of a leaf RVSDG memory operation, if any.
#[must_use]
pub const fn node_mem_input(op: &Op) -> Option<NodeId> {
    match node_mem_buf_and_input(op) {
        Some((_, mem)) => Some(mem),
        None => None,
    }
}

/// Rewires the incoming `MemToken` operand of a leaf RVSDG memory operation.
pub fn set_node_mem_input(op: &mut Op, new_mem: NodeId) -> bool {
    match op {
        Op::Load { mem, .. }
        | Op::CheckGen { mem, .. }
        | Op::Store { mem, .. }
        | Op::Alloc { mem, .. }
        | Op::Free { mem, .. }
        | Op::Init { mem, .. } => {
            *mem = new_mem;
            true
        }
        _ => false,
    }
}

/// Projection of an RVSDG `Function` into per-`alias_group` chains, `HostIo`
/// barriers, and provably read-only slice loads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AffineEffectGraph {
    node_tokens: BTreeMap<NodeId, MemSliceToken>,
    node_kinds: BTreeMap<NodeId, EffectTokenKind>,
    slice_chains: BTreeMap<u16, Vec<NodeId>>,
    host_io_chain: Vec<NodeId>,
    read_only_loads: Vec<NodeId>,
}

impl AffineEffectGraph {
    /// Builds an [`AffineEffectGraph`] by partitioning `func` along `BufDecl::alias_group`.
    #[must_use]
    pub fn from_function(func: &Function) -> Self {
        let mut node_tokens = BTreeMap::new();
        let mut node_kinds = BTreeMap::new();
        let mut slice_chains: BTreeMap<u16, Vec<NodeId>> = BTreeMap::new();
        let mut host_io_chain = Vec::new();
        let mut read_only_loads = Vec::new();

        for node in &func.nodes {
            if let Some(tok) = node_slice_token(func, node.id) {
                node_tokens.insert(node.id, tok);
                match tok.access {
                    EffectAccess::HostIo => {
                        node_kinds.insert(node.id, EffectTokenKind::HostIo);
                        host_io_chain.push(node.id);
                    }
                    EffectAccess::ReadOnly | EffectAccess::MutNoAlias => {
                        node_kinds.insert(
                            node.id,
                            EffectTokenKind::SliceMem {
                                alias_group: tok.alias_group,
                            },
                        );
                        slice_chains
                            .entry(tok.alias_group)
                            .or_default()
                            .push(node.id);
                        if let Op::Load { buf, .. } = node.op
                            && let Some(decl) = func.bufs.get(usize::from(buf))
                            && matches!(
                                decl.access,
                                BufAccess::ReadOnly | BufAccess::LookupTable(_)
                            )
                        {
                            read_only_loads.push(node.id);
                        }
                    }
                }
            } else if matches!(
                node.op,
                Op::Gamma { .. } | Op::Theta { .. } | Op::Project { .. }
            ) && node.ty.is_mem_token()
            {
                node_kinds.insert(node.id, EffectTokenKind::GlobalFallback);
            }
        }

        Self {
            node_tokens,
            node_kinds,
            slice_chains,
            host_io_chain,
            read_only_loads,
        }
    }

    /// Returns the projected `MemSliceToken` for `node_id`, if any.
    #[must_use]
    pub fn token_of(&self, node_id: NodeId) -> Option<MemSliceToken> {
        self.node_tokens.get(&node_id).copied()
    }

    /// Returns the projected `EffectTokenKind` for `node_id`, if any.
    #[must_use]
    pub fn kind_of(&self, node_id: NodeId) -> Option<EffectTokenKind> {
        self.node_kinds.get(&node_id).copied()
    }

    /// Returns the ordered nodes belonging to `alias_group`.
    #[must_use]
    pub fn slice_chain(&self, alias_group: u16) -> &[NodeId] {
        self.slice_chains
            .get(&alias_group)
            .map_or(&[], Vec::as_slice)
    }

    /// Returns all `HostIo` barrier nodes in node-ID order.
    #[must_use]
    pub fn host_io_chain(&self) -> &[NodeId] {
        &self.host_io_chain
    }

    /// Returns `Load` nodes targeting declared `ReadOnly` or `LookupTable` buffers.
    #[must_use]
    pub fn read_only_loads(&self) -> &[NodeId] {
        &self.read_only_loads
    }

    /// Checks whether leaf nodes `a` and `b` in `region` commute according to
    /// `effects_commute` with no intervening `HostIo` barrier in `region`.
    #[must_use]
    pub fn can_commute_in_region(
        &self,
        func: &Function,
        region: RegionId,
        a: NodeId,
        b: NodeId,
    ) -> bool {
        let (Some(ta), Some(tb)) = (self.token_of(a), self.token_of(b)) else {
            return false;
        };
        if !effects_commute(ta, tb) {
            return false;
        }
        let Some(reg) = func.regions.get(region) else {
            return false;
        };
        let (Some(pa), Some(pb)) = (
            reg.nodes.iter().position(|&id| id == a),
            reg.nodes.iter().position(|&id| id == b),
        ) else {
            return false;
        };
        let (lo, hi) = if pa <= pb { (pa, pb) } else { (pb, pa) };
        !reg.nodes[lo..=hi].iter().any(|&nid| {
            matches!(
                self.kind_of(nid),
                Some(EffectTokenKind::HostIo | EffectTokenKind::GlobalFallback)
            )
        })
    }
}
