#![forbid(unsafe_code)]

//! Symplectic antisymmetric commutation form (`omega in {-1,0,+1}`), 8-word
//! commuting equation, real `AliasZoneMap`/GPU-barrier node omega, and 4-level
//! fractal-room tower with double u-substitution wrapping.

use std::cmp::Ordering;
use std::fmt::Write as _;

use crate::ir::host_effect::{GPU_TAG_TG_BARRIER, is_gpu_intrinsic_tag};
use crate::ir::lattice::{NodeId, RegionId};
use crate::ir::rvsdg::{Function, Op};
use crate::ir::{AliasZoneMap, CommuteVerdict};

use super::color_type::{ColorVec, ColoredFunction, classify_rvsdg_op_to_word};
use super::isa_words::{IsaId, IsaWord, IsaWordBasis};

const WORD_COUNT: usize = 24;
const BASIS_DIM: usize = 8;
const TOTAL_BASIS_PAIRS: u8 = 28;

pub const HAZARD_BARRIER_MEM: u8 = 1 << 0;
pub const HAZARD_MEM_RW_WW: u8 = 1 << 1;
pub const HAZARD_CTRL_EFFECT: u8 = 1 << 2;
pub const HAZARD_SHUFFLE_REDUCE: u8 = 1 << 3;
pub const HAZARD_SINGLE_ISSUE_PORT: u8 = 1 << 4;

/// 4-level fractal-room nesting hierarchy: `Lane0 < Vector1 < Tile2 < Module3`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RoomLevel {
    Lane0 = 0,
    Vector1 = 1,
    Tile2 = 2,
    Module3 = 3,
}

impl RoomLevel {
    #[inline]
    pub const fn from_index(idx: usize) -> RoomLevel {
        match idx {
            0 => Self::Lane0,
            1 => Self::Vector1,
            2 => Self::Tile2,
            _ => Self::Module3,
        }
    }
    #[inline]
    pub const fn index(self) -> usize { self as usize }
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lane0 => "lane0",
            Self::Vector1 => "vector1",
            Self::Tile2 => "tile2",
            Self::Module3 => "module3",
        }
    }
}

/// Exact 8-word commuting equation over an ISA word basis.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommutingEq8 {
    pub isa: IsaId,
    pub basis: [IsaWord; 8],
    pub omega_matrix: [[i8; 8]; 8],
    pub commuting_pairs: u8,
    pub non_commuting_pairs: u8,
    pub max_isotropic_mask: u8,
    pub max_isotropic_dim: u8,
    pub eq_signature: String,
}

impl CommutingEq8 {
    /// Exact integer bilinear pairing `<x, y>_omega = sum_{i,j} x_i * omega[i][j] * y_j`.
    #[inline]
    pub fn pairing(&self, x: &[i64; 8], y: &[i64; 8]) -> i128 {
        let mut acc: i128 = 0;
        for i in 0..BASIS_DIM {
            let xi = i128::from(x[i]);
            for j in 0..BASIS_DIM {
                let w = i128::from(self.omega_matrix[i][j]);
                if w != 0 {
                    acc = acc.saturating_add(xi.saturating_mul(w).saturating_mul(i128::from(y[j])));
                }
            }
        }
        acc
    }

    /// Return all non-empty inclusion-maximal isotropic masks in `1u8..=255u8`.
    pub fn maximal_isotropic_subsets(&self) -> Vec<u8> {
        let mut iso = [false; 256];
        for m in 1u16..=255 {
            iso[m as usize] = matrix_mask_is_isotropic(&self.omega_matrix, m as u8);
        }
        let mut out = Vec::new();
        for m in 1u16..=255 {
            if !iso[m as usize] {
                continue;
            }
            let has_sup = (0..BASIS_DIM).any(|b| {
                let s = m | (1u16 << b);
                s != m && iso[s as usize]
            });
            if !has_sup {
                out.push(m as u8);
            }
        }
        out
    }
}

/// One level of the 4-level fractal-room tower.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FractalRoom {
    pub level: RoomLevel,
    pub word_mask: u8,
    pub isotropic: bool,
    pub seam_defect: u64,
    pub wrapped_child_count: u8,
    pub room_color: ColorVec,
}

/// Full 4-level fractal-room tower wrapping a function's active words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FractalRoomTower {
    pub isa: IsaId,
    pub eq8: CommutingEq8,
    pub rooms: [FractalRoom; 4],
    pub total_seam_defect: u64,
    pub lagrangian_dim: u8,
}

/// Exhaustive map from all 24 `IsaWord` variants to their fractal room level.
#[inline]
pub const fn word_room_level(word: IsaWord) -> RoomLevel {
    use IsaWord as W;
    use RoomLevel as L;
    match word {
        W::ScalarAlu | W::ScalarMul | W::ScalarDivMod | W::ScalarCmp
        | W::BranchlessSelect | W::BarrettShoup | W::FTranscend => L::Lane0,
        W::VecLoad | W::VecAdd | W::VecMul | W::VecFma | W::VecBitwise | W::VecShift
        | W::VecShuffle | W::VecEqScan | W::TreeReduce | W::SimdReduce | W::SimdShuffle => L::Vector1,
        W::TgLoad | W::TgStore | W::TgBarrier | W::CtrlBranch => L::Tile2,
        W::VecStore | W::AtomicRmw => L::Module3,
    }
}

#[inline]
const fn is_write_mem(w: IsaWord) -> bool {
    use IsaWord as W;
    matches!(w, W::VecStore | W::TgStore | W::AtomicRmw)
}

#[inline]
const fn is_any_mem(w: IsaWord) -> bool {
    use IsaWord as W;
    matches!(w, W::VecLoad | W::VecStore | W::TgLoad | W::TgStore | W::AtomicRmw)
}

#[inline]
const fn directional_hazard_flags(isa: IsaId, a: IsaWord, b: IsaWord) -> u8 {
    use IsaWord as W;
    let mut flags: u8 = 0;
    if matches!(a, W::TgBarrier)
        && matches!(b, W::TgLoad | W::TgStore | W::AtomicRmw | W::CtrlBranch)
    {
        flags |= HAZARD_BARRIER_MEM;
    }
    if is_write_mem(a) && is_any_mem(b) {
        flags |= HAZARD_MEM_RW_WW;
    }
    if matches!(a, W::CtrlBranch)
        && matches!(
            b,
            W::TgBarrier | W::SimdReduce | W::SimdShuffle | W::VecStore | W::TgStore | W::AtomicRmw
        )
    {
        flags |= HAZARD_CTRL_EFFECT;
    }
    if matches!(a, W::SimdShuffle | W::VecShuffle)
        && matches!(b, W::SimdReduce | W::TreeReduce | W::TgBarrier)
    {
        flags |= HAZARD_SHUFFLE_REDUCE;
    }
    if matches!(isa, IsaId::SbpfV2)
        && matches!(a, W::ScalarDivMod)
        && matches!(b, W::VecStore | W::AtomicRmw)
    {
        flags |= HAZARD_SINGLE_ISSUE_PORT;
    }
    flags
}

/// Symmetric hardware hazard bitmask between `a` and `b` (`0` when `a == b`).
#[inline]
pub fn hardware_hazard_flags(isa: IsaId, a: IsaWord, b: IsaWord) -> u8 {
    if a == b {
        return 0;
    }
    directional_hazard_flags(isa, a, b) | directional_hazard_flags(isa, b, a)
}

/// Skew-symmetric hardware symplectic form `omega(a, b) in {-1, 0, +1}`.
/// `+1` iff `a.index() < b.index()`, `-1` iff `a.index() > b.index()`.
#[inline]
pub fn symplectic_omega(isa: IsaId, a: IsaWord, b: IsaWord) -> i8 {
    if hardware_hazard_flags(isa, a, b) == 0 {
        return 0;
    }
    match a.index().cmp(&b.index()) {
        Ordering::Less => 1,
        Ordering::Greater => -1,
        Ordering::Equal => 0,
    }
}

#[inline]
fn matrix_mask_is_isotropic(omega: &[[i8; 8]; 8], mask: u8) -> bool {
    for i in 0..BASIS_DIM {
        if (mask & (1u8 << i)) != 0 {
            for j in 0..BASIS_DIM {
                if (mask & (1u8 << j)) != 0 && omega[i][j] != 0 {
                    return false;
                }
            }
        }
    }
    true
}

/// Check full ordered Cartesian product `i, j in mask` for `omega[i][j] == 0`.
#[inline]
pub fn is_isotropic_subset(eq: &CommutingEq8, mask: u8) -> bool {
    matrix_mask_is_isotropic(&eq.omega_matrix, mask)
}

fn format_eq_signature(
    omega: &[[i8; 8]; 8],
    commuting_pairs: u8,
    non_commuting_pairs: u8,
    max_isotropic_dim: u8,
) -> String {
    const MAX_SHOWN: usize = 6;
    let mut sig = String::with_capacity(96);
    if non_commuting_pairs == 0 {
        sig.push_str("[w0..w7]=0");
    } else {
        let mut shown = 0usize;
        let mut truncated = false;
        'outer: for i in 0..BASIS_DIM {
            for j in (i + 1)..BASIS_DIM {
                let v = omega[i][j];
                if v != 0 {
                    if shown >= MAX_SHOWN {
                        truncated = true;
                        break 'outer;
                    }
                    if shown > 0 {
                        sig.push_str("; ");
                    }
                    let sign = if v > 0 { "+1" } else { "-1" };
                    let _ = write!(&mut sig, "[w{i},w{j}]={sign}");
                    shown += 1;
                }
            }
        }
        if truncated {
            sig.push_str("; ...");
        }
    }
    let _ = write!(
        &mut sig,
        " | iso_dim={max_isotropic_dim}/8 | comm={commuting_pairs}/{TOTAL_BASIS_PAIRS}"
    );
    sig
}

/// Build the exact 8x8 commuting equation and exhaustively find the maximal
/// isotropic subset over all `2^8 = 256` masks (lowest-mask tie-break).
pub fn build_commuting_eq8(basis: &IsaWordBasis) -> CommutingEq8 {
    let mut omega_matrix = [[0i8; BASIS_DIM]; BASIS_DIM];
    let mut commuting_pairs: u8 = 0;
    let mut non_commuting_pairs: u8 = 0;
    for i in 0..BASIS_DIM {
        for j in 0..BASIS_DIM {
            let w = symplectic_omega(basis.isa, basis.words[i], basis.words[j]);
            omega_matrix[i][j] = w;
            if j > i {
                if w == 0 {
                    commuting_pairs = commuting_pairs.saturating_add(1);
                } else {
                    non_commuting_pairs = non_commuting_pairs.saturating_add(1);
                }
            }
        }
    }
    let mut max_isotropic_mask: u8 = 0;
    let mut max_isotropic_dim: u8 = 0;
    for mask in 0u8..=u8::MAX {
        let dim = mask.count_ones() as u8;
        if dim > max_isotropic_dim && matrix_mask_is_isotropic(&omega_matrix, mask) {
            max_isotropic_dim = dim;
            max_isotropic_mask = mask;
        }
    }
    let eq_signature = format_eq_signature(
        &omega_matrix,
        commuting_pairs,
        non_commuting_pairs,
        max_isotropic_dim,
    );
    CommutingEq8 {
        isa: basis.isa,
        basis: basis.words,
        omega_matrix,
        commuting_pairs,
        non_commuting_pairs,
        max_isotropic_mask,
        max_isotropic_dim,
        eq_signature,
    }
}

/// Partition `cf`'s active words into 4 nested fractal rooms with exact seam
/// conservation: `total_seam_defect == sum_{L=0..3} rooms[L].seam_defect`.
pub fn build_fractal_room_tower(cf: &ColoredFunction) -> FractalRoomTower {
    let mut eq_basis = cf.basis.clone();
    eq_basis.isa = cf.isa;
    let eq8 = build_commuting_eq8(&eq_basis);

    let mut word_counts = [0u64; WORD_COUNT];
    let mut word_by_idx: [Option<IsaWord>; WORD_COUNT] = [None; WORD_COUNT];
    let mut room_colors = [ColorVec::ZERO; 4];
    for cn in &cf.nodes {
        let idx = cn.word.index();
        if idx < WORD_COUNT {
            word_counts[idx] = word_counts[idx].saturating_add(1);
            word_by_idx[idx] = Some(cn.word);
        }
        let lvl = word_room_level(cn.word).index();
        room_colors[lvl] = room_colors[lvl].add_sat(&cn.color);
    }
    let mut room_masks = [0u8; 4];
    for (i, &w) in cf.basis.words.iter().enumerate() {
        if w.index() < WORD_COUNT && word_counts[w.index()] > 0 {
            room_masks[word_room_level(w).index()] |= 1u8 << i;
        }
    }
    let mut room_active = [0u8; 4];
    for (a, slot) in word_by_idx.iter().enumerate() {
        if let Some(wa) = *slot && word_counts[a] > 0 {
            let lvl = word_room_level(wa).index();
            room_active[lvl] = room_active[lvl].saturating_add(1);
        }
    }
    let (mut room_seam, mut room_intra) = ([0u64; 4], [0u64; 4]);
    for ia in 0..WORD_COUNT {
        let (Some(wa), ca) = (word_by_idx[ia], word_counts[ia]) else { continue };
        if ca == 0 { continue; }
        let la = word_room_level(wa).index();
        for ib in (ia + 1)..WORD_COUNT {
            let (Some(wb), cb) = (word_by_idx[ib], word_counts[ib]) else { continue };
            if cb == 0 || symplectic_omega(cf.isa, wa, wb) == 0 { continue; }
            let lb = word_room_level(wb).index();
            let wt = ca.saturating_mul(cb);
            room_seam[la.max(lb)] = room_seam[la.max(lb)].saturating_add(wt);
            if la == lb { room_intra[la] = room_intra[la].saturating_add(wt); }
        }
    }
    let rooms = std::array::from_fn(|lvl| FractalRoom {
        level: RoomLevel::from_index(lvl),
        word_mask: room_masks[lvl],
        isotropic: room_intra[lvl] == 0,
        seam_defect: room_seam[lvl],
        wrapped_child_count: (0..lvl).filter(|&c| room_active[c] > 0).count() as u8,
        room_color: room_colors[lvl],
    });
    let total_seam_defect = rooms.iter().fold(0u64, |acc, r| acc.saturating_add(r.seam_defect));
    FractalRoomTower {
        isa: cf.isa,
        lagrangian_dim: eq8.max_isotropic_dim,
        eq8,
        rooms,
        total_seam_defect,
    }
}

#[inline]
fn is_opaque_or_barrier(func: &Function, nid: NodeId) -> bool {
    matches!(
        func.nodes.get(nid).map(|n| &n.op),
        Some(Op::HostEffect { op_tag, .. })
            if *op_tag == GPU_TAG_TG_BARRIER || !is_gpu_intrinsic_tag(*op_tag)
    )
}

#[inline]
fn is_effect_or_mem_node(func: &Function, nid: NodeId) -> bool {
    matches!(
        func.nodes.get(nid).map(|n| &n.op),
        Some(
            Op::Load { .. }
                | Op::Store { .. }
                | Op::HostEffect { .. }
                | Op::CheckGen { .. }
                | Op::Gamma { .. }
                | Op::Theta { .. }
        )
    )
}

/// Antisymmetric symplectic form grounded in real `AliasZoneMap` alias/guard
/// dominance, `Op::HostEffect` GPU barrier/atomic precedence, and ISA hazards.
pub fn omega_nodes(func: &Function, alias: &AliasZoneMap, isa: IsaId, u: NodeId, v: NodeId) -> i8 {
    if u == v {
        return 0;
    }
    let shared: Option<(RegionId, usize, usize)> =
        func.regions.iter().enumerate().find_map(|(r, reg)| {
            let pu = reg.nodes.iter().position(|&id| id == u)?;
            let pv = reg.nodes.iter().position(|&id| id == v)?;
            Some((r, pu, pv))
        });
    let (region, pos_u, pos_v) = match shared {
        Some(t) => t,
        None => {
            return if is_effect_or_mem_node(func, u) || is_effect_or_mem_node(func, v) {
                if u < v { 1 } else { -1 }
            } else {
                0
            };
        }
    };
    let (lo, hi) = if u < v { (u, v) } else { (v, u) };
    let alias_blocked = alias.can_commute_ops(func, region, lo, hi) != CommuteVerdict::Commutes;
    let wu = classify_rvsdg_op_to_word(func, u);
    let wv = classify_rvsdg_op_to_word(func, v);
    let barrier_blocked = (is_opaque_or_barrier(func, u) && is_effect_or_mem_node(func, v))
        || (is_opaque_or_barrier(func, v) && is_effect_or_mem_node(func, u));
    let non_alias_hw = match (wu, wv) {
        (Some(a), Some(b)) => (hardware_hazard_flags(isa, a, b) & !HAZARD_MEM_RW_WW) != 0,
        _ => false,
    };
    let atomic_pair = (matches!(wu, Some(IsaWord::AtomicRmw)) && is_effect_or_mem_node(func, v))
        || (matches!(wv, Some(IsaWord::AtomicRmw)) && is_effect_or_mem_node(func, u));
    if !(alias_blocked || barrier_blocked || non_alias_hw || atomic_pair) {
        return 0;
    }
    match pos_u.cmp(&pos_v) {
        Ordering::Less => 1,
        Ordering::Greater => -1,
        Ordering::Equal => 0,
    }
}

/// Build the 4-level tower augmented with real `AliasZoneMap` and GPU barrier
/// node-pair conflicts from `func`.
pub fn build_fractal_room_tower_with_fn(func: &Function, cf: &ColoredFunction) -> FractalRoomTower {
    let mut tower = build_fractal_room_tower(cf);
    let alias = AliasZoneMap::from_function(func);
    for reg in &func.regions {
        let len = reg.nodes.len();
        for i in 0..len {
            let u = reg.nodes[i];
            let wu = classify_rvsdg_op_to_word(func, u);
            let lu = wu.map_or(RoomLevel::Lane0, word_room_level).index();
            for j in (i + 1)..len {
                let v = reg.nodes[j];
                if omega_nodes(func, &alias, cf.isa, u, v) == 0 {
                    continue;
                }
                let wv = classify_rvsdg_op_to_word(func, v);
                let lv = wv.map_or(RoomLevel::Lane0, word_room_level).index();
                let already_word = match (wu, wv) {
                    (Some(a), Some(b)) => a != b && symplectic_omega(cf.isa, a, b) != 0,
                    _ => false,
                };
                if !already_word {
                    let owner = lu.max(lv);
                    tower.rooms[owner].seam_defect =
                        tower.rooms[owner].seam_defect.saturating_add(1);
                    if lu == lv {
                        tower.rooms[owner].isotropic = false;
                    }
                }
            }
        }
    }
    tower.total_seam_defect = tower
        .rooms
        .iter()
        .fold(0u64, |acc, r| acc.saturating_add(r.seam_defect));
    tower
}

/// Counts provably redundant uniform `GPU_TAG_TG_BARRIER` ops in `func`.
/// Delegates to `room_exec::apply_exec_move` as the single source of truth so
/// hazard detection and executable barrier pruning cannot drift.
#[must_use]
pub fn barrier_redundancy_count(func: &Function) -> usize {
    super::room_exec::apply_exec_move(
        &mut func.clone(),
        super::room_exec::ExecMoveKind::BarrierPrune,
        false,
    )
}

/// Double u-substitution wrapping of `0..=inner_level` inside `outer_word`.
/// Returns `(new_seam_defect, preserves_isotropy)`.
pub fn wrap_room_double_usub(
    tower: &FractalRoomTower,
    outer_word: IsaWord,
    inner_level: RoomLevel,
) -> (u64, bool) {
    let inner_idx = inner_level.index();
    let mut combined_mask: u8 = 0;
    let mut base_defect: u64 = 0;
    let mut inner_ok = true;
    for lvl in 0..=inner_idx {
        let room = &tower.rooms[lvl];
        combined_mask |= room.word_mask;
        base_defect = base_defect.saturating_add(room.seam_defect);
        if !room.isotropic || room.seam_defect != 0 {
            inner_ok = false;
        }
    }
    let mut outer_conflicts: u64 = 0;
    let mut seen: u32 = 0;
    for i in 0..BASIS_DIM {
        if (combined_mask & (1u8 << i)) != 0 {
            let w = tower.eq8.basis[i];
            let bit = if w.index() < 32 { 1u32 << w.index() } else { 0 };
            if bit == 0 || (seen & bit) == 0 {
                seen |= bit;
                if symplectic_omega(tower.isa, outer_word, w) != 0 {
                    outer_conflicts = outer_conflicts.saturating_add(1);
                }
            }
        }
    }
    (base_defect.saturating_add(outer_conflicts), inner_ok && outer_conflicts == 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::IsaWord as W;
    use crate::ir::lattice::ValueDomain;
    use crate::ir::rvsdg::{BufAccess, BufDecl, ElemTy};
    use crate::opt::symplectic_color::color_type::{ColoredNode, color_type_function};

    fn make_basis(isa: IsaId, words: [IsaWord; 8]) -> IsaWordBasis {
        IsaWordBasis { isa, words, vocab_len: 8, coverage_permille: 1000 }
    }

    fn pure_words() -> [IsaWord; 8] {
        [W::ScalarAlu, W::ScalarMul, W::BranchlessSelect, W::BarrettShoup,
         W::VecLoad, W::VecAdd, W::VecFma, W::VecEqScan]
    }

    fn hazard_words() -> [IsaWord; 8] {
        [W::ScalarAlu, W::VecLoad, W::VecStore, W::SimdShuffle,
         W::SimdReduce, W::TgBarrier, W::CtrlBranch, W::AtomicRmw]
    }

    fn make_cf(isa: IsaId, basis: [IsaWord; 8], nodes_w: &[IsaWord]) -> ColoredFunction {
        let mut hist = [0u32; 24];
        let mut nodes = Vec::with_capacity(nodes_w.len());
        let mut total_color = ColorVec::ZERO;
        for (i, &word) in nodes_w.iter().enumerate() {
            hist[word.index()] = hist[word.index()].saturating_add(1);
            let color = ColorVec([1, 2, 0, 0, 0, 3, 1, 0]);
            total_color = total_color.add_sat(&color);
            nodes.push(ColoredNode { node: i, region: 0, word, color, is_effectful: word.is_effectful() });
        }
        ColoredFunction {
            fn_name: String::from("test_kernel"), isa, nodes, word_hist: hist, total_color,
            basis: make_basis(isa, basis), max_loop_depth: 1, has_gpu_ops: false,
        }
    }

    #[test]
    fn test_omega_exact_skew_symmetry_all_3456_triples() {
        let (mut checked, mut nonzero) = (0usize, 0usize);
        for &isa in &IsaId::ALL {
            for &a in &IsaWord::ALL {
                assert_eq!(symplectic_omega(isa, a, a), 0);
                for &b in &IsaWord::ALL {
                    let ab = symplectic_omega(isa, a, b);
                    assert!(ab == -1 || ab == 0 || ab == 1);
                    assert_eq!(ab, -symplectic_omega(isa, b, a));
                    assert_eq!(hardware_hazard_flags(isa, a, b), hardware_hazard_flags(isa, b, a));
                    if ab != 0 {
                        nonzero += 1;
                        assert_eq!(ab, if a.index() < b.index() { 1 } else { -1 });
                    }
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 24 * 24 * 6);
        assert!(nonzero > 0);
        let on_sbpf = symplectic_omega(IsaId::SbpfV2, W::ScalarDivMod, W::VecStore);
        let on_avx2 = symplectic_omega(IsaId::X86_64Avx2, W::ScalarDivMod, W::VecStore);
        assert_ne!(on_sbpf, on_avx2);
        assert_eq!(on_avx2, 0);
        assert_ne!(
            hardware_hazard_flags(IsaId::SbpfV2, W::ScalarDivMod, W::AtomicRmw)
                & HAZARD_SINGLE_ISSUE_PORT,
            0
        );
    }

    #[test]
    fn test_commuting_eq8_pairing_and_maximal_subsets() {
        let eq_p = build_commuting_eq8(&make_basis(IsaId::AppleAgxG14x, pure_words()));
        assert_eq!((eq_p.commuting_pairs, eq_p.non_commuting_pairs, eq_p.max_isotropic_dim), (28, 0, 8));
        assert_eq!(eq_p.maximal_isotropic_subsets(), vec![0xFF]);
        assert!(eq_p.eq_signature.is_ascii());

        let eq_h = build_commuting_eq8(&make_basis(IsaId::AppleAgxG14x, hazard_words()));
        assert_eq!(eq_h.commuting_pairs + eq_h.non_commuting_pairs, TOTAL_BASIS_PAIRS);
        assert_ne!(eq_h.max_isotropic_dim, eq_p.max_isotropic_dim);
        assert!(eq_h.non_commuting_pairs > 6 && eq_h.eq_signature.contains("; ..."));
        assert!(eq_h.eq_signature.is_ascii() && !is_isotropic_subset(&eq_h, 0xFF));
        for mask in 0u8..=u8::MAX {
            if is_isotropic_subset(&eq_h, mask) {
                let d = mask.count_ones() as u8;
                assert!(d <= eq_h.max_isotropic_dim);
                if d == eq_h.max_isotropic_dim {
                    assert!(eq_h.max_isotropic_mask <= mask);
                }
            }
        }
        let max_sets = eq_h.maximal_isotropic_subsets();
        assert!(max_sets.contains(&eq_h.max_isotropic_mask));
        for &m in &max_sets {
            assert!(is_isotropic_subset(&eq_h, m));
            for bit in 0..8 {
                if (m & (1 << bit)) == 0 {
                    assert!(!is_isotropic_subset(&eq_h, m | (1 << bit)));
                }
            }
        }
        let x = [1, -3, 5, 7, -11, 13, 17, -19];
        let y = [2, 4, -6, 8, 10, -12, 14, 16];
        assert_eq!(eq_h.pairing(&x, &x), 0);
        assert_eq!(eq_h.pairing(&x, &y), -eq_h.pairing(&y, &x));
        let mut tampered = eq_p.clone();
        tampered.omega_matrix[0][0] = 1;
        assert_ne!(is_isotropic_subset(&eq_p, 1), is_isotropic_subset(&tampered, 1));
    }

    #[test]
    fn test_fractal_room_tower_and_usub_knockouts() {
        let mut counts = [0usize; 4];
        for &w in &IsaWord::ALL {
            counts[word_room_level(w).index()] += 1;
        }
        assert_eq!(counts.iter().sum::<usize>(), 24);
        assert!(counts.iter().all(|&c| c > 0));

        let pw = pure_words();
        let cf_p = make_cf(IsaId::AppleAgxG14x, pw, &pw);
        let t_p = build_fractal_room_tower(&cf_p);
        assert_eq!((t_p.total_seam_defect, t_p.lagrangian_dim), (0, 8));
        assert!(t_p.rooms.iter().all(|r| r.isotropic));
        assert_eq!(t_p.rooms.iter().fold(ColorVec::ZERO, |a, r| a.add_sat(&r.room_color)), cf_p.total_color);

        let mut hw = pw;
        hw[6] = W::TgBarrier;
        hw[7] = W::CtrlBranch;
        let t_h = build_fractal_room_tower(&make_cf(IsaId::AppleAgxG14x, hw, &hw));
        assert!(t_h.total_seam_defect > 0 && !t_h.rooms[RoomLevel::Tile2.index()].isotropic);
        assert_ne!(t_h.total_seam_defect, t_p.total_seam_defect);
        assert!(t_h.lagrangian_dim < t_p.lagrangian_dim);
        assert_eq!(t_h.rooms.iter().map(|r| r.seam_defect).sum::<u64>(), t_h.total_seam_defect);

        let mut rare = pw.to_vec();
        rare.extend_from_slice(&[W::AtomicRmw, W::VecStore]);
        let t_r = build_fractal_room_tower(&make_cf(IsaId::AppleAgxG14x, pw, &rare));
        assert!(t_r.total_seam_defect > 0 && !t_r.rooms[RoomLevel::Module3.index()].isotropic);

        let sw = [W::ScalarAlu, W::ScalarDivMod, W::BranchlessSelect, W::BarrettShoup,
                  W::VecLoad, W::VecAdd, W::VecFma, W::SimdReduce];
        let t_agx = build_fractal_room_tower(&make_cf(IsaId::AppleAgxG14x, sw, &sw));
        let ok = wrap_room_double_usub(&t_agx, W::VecAdd, RoomLevel::Vector1);
        let bad = wrap_room_double_usub(&t_agx, W::CtrlBranch, RoomLevel::Vector1);
        assert_eq!(ok, (0, true));
        assert!(bad.0 > 0 && !bad.1);
        assert_ne!(ok, bad);
        let t_avx = build_fractal_room_tower(&make_cf(IsaId::X86_64Avx2, sw, &sw));
        let t_sbpf = build_fractal_room_tower(&make_cf(IsaId::SbpfV2, sw, &sw));
        assert_eq!(wrap_room_double_usub(&t_avx, W::VecStore, RoomLevel::Lane0), (0, true));
        assert_eq!(wrap_room_double_usub(&t_sbpf, W::VecStore, RoomLevel::Lane0), (1, false));
    }

    #[test]
    fn test_alias_zone_map_and_tg_barrier_node_omega_knockout() {
        let mk_fn = |same_alias: bool, barrier: bool| {
            let mut f = Function::new("room_alias_ko");
            let idx = f.add_param("idx", ElemTy::I64, ValueDomain::range(0, 63));
            let val = f.add_param("val", ElemTy::I64, ValueDomain::top());
            let mk_b = |f: &mut Function, id, name: &str, grp| {
                f.add_buf(BufDecl {
                    id, name: name.to_owned(), access: BufAccess::MutNoAlias, elem_ty: ElemTy::I64,
                    lanes: 1, static_len: Some(64), domain: ValueDomain::top(),
                    pre_init: true, alias_group: grp,
                })
            };
            let b0 = mk_b(&mut f, 0, "dst0", 0);
            let b1 = mk_b(&mut f, 1, "dst1", 1);
            let r = f.root_region;
            let m0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
            let s1 = f.push_node(r, ElemTy::MemToken, Op::Store { mem: m0, buf: b0, idx, val });
            let b_grp = if same_alias { b0 } else { b1 };
            let s2 = f.push_node(r, ElemTy::MemToken, Op::Store { mem: m0, buf: b_grp, idx, val });
            let bar = barrier.then(|| {
                f.push_node(r, ElemTy::MemToken, Op::HostEffect { mem: s2, op_tag: GPU_TAG_TG_BARRIER, args: vec![] })
            });
            f.set_results(r, vec![bar.unwrap_or(s2)]);
            (f, s1, s2, bar)
        };
        let (fc, s1c, s2c, _) = mk_fn(false, false);
        let (fa, s1a, s2a, _) = mk_fn(true, false);
        let (fb, s1b, s2b, bar_opt) = mk_fn(false, true);
        let isa = IsaId::AppleAgxG14x;
        let (ac, aa, ab) = (AliasZoneMap::from_function(&fc), AliasZoneMap::from_function(&fa), AliasZoneMap::from_function(&fb));
        assert_eq!(omega_nodes(&fc, &ac, isa, s1c, s2c), 0);
        assert_eq!(omega_nodes(&fa, &aa, isa, s1a, s2a), 1);
        assert_eq!(omega_nodes(&fa, &aa, isa, s2a, s1a), -1);
        let bar = bar_opt.unwrap();
        assert_eq!(omega_nodes(&fb, &ab, isa, s2b, bar), 1);
        assert_eq!(omega_nodes(&fb, &ab, isa, bar, s2b), -1);
        assert_eq!(omega_nodes(&fb, &ab, isa, s1b, bar), 1);
        assert_eq!(omega_nodes(&fb, &ab, isa, bar, bar), 0);
        let tc = build_fractal_room_tower_with_fn(&fc, &color_type_function(&fc, isa));
        let ta = build_fractal_room_tower_with_fn(&fa, &color_type_function(&fa, isa));
        let tb = build_fractal_room_tower_with_fn(&fb, &color_type_function(&fb, isa));
        assert!(ta.total_seam_defect > tc.total_seam_defect);
        assert!(tb.total_seam_defect > tc.total_seam_defect);
        assert_ne!(ta.total_seam_defect, tc.total_seam_defect);
        assert_ne!(tb.total_seam_defect, tc.total_seam_defect);
    }

    #[test]
    fn test_barrier_redundancy_count_knockout() {
        use crate::ir::host_effect::{GPU_TAG_TG_LOAD_U32, GPU_TAG_TG_STORE_U32};
        let mk = |with_store: bool| {
            let mut f = Function::new("bar_cnt_ko");
            let idx = f.add_param("idx", ElemTy::U32, ValueDomain::top());
            let val = f.add_param("val", ElemTy::U32, ValueDomain::top());
            let m0 = f.push_node(0, ElemTy::MemToken, Op::MemInit);
            let m1 = if with_store {
                f.push_node(0, ElemTy::MemToken, Op::HostEffect { mem: m0, op_tag: GPU_TAG_TG_STORE_U32, args: vec![idx, val] })
            } else {
                m0
            };
            let mb = f.push_node(0, ElemTy::MemToken, Op::HostEffect { mem: m1, op_tag: GPU_TAG_TG_BARRIER, args: vec![] });
            let ld = f.push_node(0, ElemTy::U32, Op::HostEffect { mem: mb, op_tag: GPU_TAG_TG_LOAD_U32, args: vec![idx] });
            f.set_results(0, vec![ld]);
            f
        };
        let red = barrier_redundancy_count(&mk(false));
        let req = barrier_redundancy_count(&mk(true));
        assert!(red >= 1);
        assert_eq!(req, 0);
        assert_ne!(red, req);
    }
}
