#![forbid(unsafe_code)]

//! 16-word conjugate Lie-algebra basin certification, homogeneous integer
//! Householder Hodge-trap repulsion, Strang-split 8-over-7 defect auditing,
//! and live Cubical Agda 2.8.0 plus `#![no_std]` Rattle `.rt` emission.
//!
//! Pure integer arithmetic, 100% 7-bit ASCII, float-free, division-free.

use std::fmt::Write as _;

use super::color_type::ColorVec;
use super::isa_words::IsaId;
use super::symplectic_room::FractalRoomTower;
use super::vacuum_search::{RoomMove, VacuumParetoReport, VacuumSchedule};

/// Fixed-point unity scale for `Q12` coordinates (`2^12`).
pub const Q12_ONE: i32 = 4096;
/// Rational Cayley/Pythagorean `(cos, sin)` LUT scaled by `Q12_ONE`.
const CAYLEY_LUT_Q12: [(i32, i32); 16] = [
    (4096, 0), (4064, 510), (3970, 1008), (3818, 1484),
    (3614, 1928), (3367, 2332), (3086, 2693), (2780, 3008),
    (2458, 3277), (2127, 3500), (1795, 3682), (1467, 3824),
    (1147, 3932), (838, 4009), (544, 4060), (264, 4087),
];
const MAX_TRAP_MODES: usize = 8;
/// Eight conjugate `(r_k, phi_k)` pairs in `Q12` (`r_k <= 0` for stability).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Generator16(pub [(i32, i32); 8]);
#[inline]
const fn cap_i64(x: i64, hi: i64) -> i64 { if x > hi { hi } else { x } }
#[inline]
const fn sat_i128_i32(x: i128) -> i32 {
    if x > i32::MAX as i128 { i32::MAX } else if x < i32::MIN as i128 { i32::MIN } else { x as i32 }
}
#[inline]
const fn wrap_q12(raw: i64) -> i32 {
    let m = (raw.unsigned_abs() & 0x0FFF) as i32;
    if raw < 0 { -m } else { m }
}

impl Generator16 {
    #[must_use]
    pub fn half_plane_locked(&self) -> bool { self.0.iter().all(|&(r, _)| r <= 0) }
    /// Superposes two locked generators in the Lie algebra before Cayley lowering.
    pub fn superpose(&self, other: &Self) -> Result<Self, &'static str> {
        if !self.half_plane_locked() || !other.half_plane_locked() {
            return Err("half-plane lock violated: r > 0");
        }
        Ok(Self(std::array::from_fn(|k| (self.0[k].0.saturating_add(other.0[k].0), self.0[k].1.saturating_add(other.0[k].1)))))
    }
    /// Division-free 16-entry rational Cayley/Pythagorean `(cos, sin)` lookup in `Q12`.
    #[must_use]
    pub fn cayley_cs_q12(phi_q12: i32) -> (i32, i32) {
        let (c, s) = CAYLEY_LUT_Q12[((phi_q12.unsigned_abs() >> 8) & 15) as usize];
        if phi_q12 < 0 { (c, -s) } else { (c, s) }
    }
    #[must_use]
    pub fn as_flat16(&self) -> [i32; 16] {
        std::array::from_fn(|j| if (j & 1) == 0 { self.0[j >> 1].0 } else { self.0[j >> 1].1 })
    }
    #[must_use]
    pub fn from_flat16_locked(v: [i32; 16]) -> Self {
        Self(std::array::from_fn(|k| (if v[2 * k] > 0 { v[2 * k].saturating_neg() } else { v[2 * k] }, v[2 * k + 1])))
    }
}

/// Derives a half-plane-locked `Q12` generator from a schedule's color deltas,
/// active `RoomMove`s, and `comm_defect`.
#[must_use]
pub fn derive_generator16(sched: &VacuumSchedule, baseline: &ColorVec) -> Generator16 {
    let (mut mr, mut mp) = ([0i64; 8], [0i64; 8]);
    let add = |a: &mut [i64; 8], i: usize, v: i64| a[i] = a[i].saturating_add(v);
    for &mv in &sched.moves {
        match mv {
            RoomMove::TileWidth(w) => { let wf = i64::from(w); add(&mut mr, 0, wf << 4); add(&mut mp, 0, wf << 6); add(&mut mr, 5, wf << 3); add(&mut mp, 5, wf << 5); }
            RoomMove::TreeReduce => { add(&mut mr, 5, 160); add(&mut mp, 5, 384); add(&mut mr, 0, 64); add(&mut mp, 2, 192); }
            RoomMove::BranchlessSelect => { add(&mut mr, 4, 224); add(&mut mp, 4, 512); add(&mut mp, 6, 128); }
            RoomMove::SimdPack => { add(&mut mr, 0, 256); add(&mut mp, 0, 640); add(&mut mr, 2, 96); add(&mut mp, 1, 256); }
            RoomMove::TgStage => { add(&mut mr, 3, 240); add(&mut mp, 3, 448); add(&mut mp, 6, 192); }
            RoomMove::BarrettMod => { add(&mut mr, 2, 180); add(&mut mr, 5, 144); add(&mut mp, 2, 320); }
            RoomMove::BarrierPrune => { add(&mut mr, 3, 192); add(&mut mr, 4, 160); add(&mut mp, 3, 384); add(&mut mp, 6, 128); }
        }
    }
    if sched.oracle.as_ref().is_some_and(|o| o.certified) { add(&mut mr, 7, 256); add(&mut mp, 7, 384); }
    let (seam_b, tw_b) = ((sched.comm_defect as i64).saturating_mul(24), i64::from(sched.tile_width).saturating_mul(32));
    Generator16(std::array::from_fn(|k| {
        let (bk, ck) = (baseline.0[k] as i64, sched.color.0[k] as i64);
        let gain = if bk >= ck { bk.saturating_sub(ck).saturating_mul(48) } else { 0 };
        let reg = if ck > bk { ck.saturating_sub(bk).saturating_mul(36) } else { 0 };
        let r_seam = (sched.room_tower.rooms[k >> 1].seam_defect as i64).saturating_mul(16);
        let r_mag = cap_i64(gain.saturating_add(mr[k]), i64::from(Q12_ONE));
        let phi = mp[k].saturating_add(gain >> 1).saturating_sub(reg).saturating_add(seam_b).saturating_add(r_seam).saturating_add(tw_b.wrapping_mul((k as i64) + 1));
        (-(r_mag as i32), wrap_q12(if (k & 1) == 0 { phi } else { -phi }))
    }))
}

/// Bank of up to 8 non-zero Hodge trap difference modes for Householder reflection.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HodgeTrapBank {
    pub modes: Vec<[i32; 16]>,
    pub repulsions: usize,
    pub brst_tunnels: usize,
}

impl HodgeTrapBank {
    #[must_use]
    pub fn new() -> Self { Self::default() }

    pub fn push_trap_pair(&mut self, champ: &[i32; 16], trap: &[i32; 16]) {
        if self.modes.len() >= MAX_TRAP_MODES { return; }
        let diff: [i32; 16] = std::array::from_fn(|j| trap[j].saturating_sub(champ[j]));
        if diff.iter().any(|&d| d != 0) { self.modes.push(diff); }
    }

    /// Exact homogeneous Householder reflection over `i128`:
    /// `v_hom[j] = dot_pp * v[j] - 2 * dot_pv * p[j]`.
    #[must_use]
    pub fn reflect_vac_hom_i128(p: &[i32; 16], v: &[i32; 16]) -> ([i128; 16], i128, i128) {
        let dot_pp: i128 = (0..16).map(|j| i128::from(p[j]) * i128::from(p[j])).sum();
        let dot_pv: i128 = (0..16).map(|j| i128::from(p[j]) * i128::from(v[j])).sum();
        let two_pv = dot_pv << 1;
        (std::array::from_fn(|j| dot_pp * i128::from(v[j]) - two_pv * i128::from(p[j])), dot_pp, dot_pv)
    }

    fn scale_hom(fallback: &[i32; 16], v_hom: &[i128; 16], dot_pp: i128) -> [i32; 16] {
        if dot_pp <= 0 { return *fallback; }
        let sh = if dot_pp > u64::MAX as i128 { 127u32.saturating_sub((dot_pp as u128).leading_zeros()) }
            else { 63u32.saturating_sub((dot_pp as u64).leading_zeros()) };
        std::array::from_fn(|j| sat_i128_i32(v_hom[j] >> sh))
    }
    #[must_use]
    pub fn reflect_vac_hom(p: &[i32; 16], v: &[i32; 16]) -> [i32; 16] {
        let (v_hom, dot_pp, _) = Self::reflect_vac_hom_i128(p, v);
        Self::scale_hom(v, &v_hom, dot_pp)
    }
    /// Exact division-free BRST orthogonal projection over `i128`:
    /// `x_perp[j] = dot_pp * x[j] - dot_px * p[j]`, satisfying `<p, x_perp> == 0`.
    #[must_use]
    pub fn brst_project_perp_i128(p: &[i32; 16], x: &[i32; 16]) -> ([i128; 16], i128) {
        let dot_pp: i128 = (0..16).map(|j| i128::from(p[j]) * i128::from(p[j])).sum();
        let dot_px: i128 = (0..16).map(|j| i128::from(p[j]) * i128::from(x[j])).sum();
        (std::array::from_fn(|j| dot_pp * i128::from(x[j]) - dot_px * i128::from(p[j])), dot_pp)
    }

    /// Reflects and BRST-projects `v` orthogonally away from stored trap modes without division.
    pub fn brst_tunnel(&mut self, v: &[i32; 16], step_q12: i32) -> [i32; 16] {
    let (mut cur, step) = (*v, step_q12.max(1));
    for m in 0..self.modes.len() {
        let p = self.modes[m];
        let (v_hom, dot_pp, dot_pv) = Self::reflect_vac_hom_i128(&p, &cur);
        if dot_pp == 0 { continue; }
        let prev = cur;
        let refl = if dot_pv > 0 { Self::scale_hom(&cur, &v_hom, dot_pp) } else { cur };
        let seed: [i32; 16] = std::array::from_fn(|j| refl[j].saturating_add(if (j & 1) == 0 { step } else { -step }));
        let (perp_hom, pp_s) = Self::brst_project_perp_i128(&p, &seed);
        let mut next = Self::scale_hom(&refl, &perp_hom, pp_s);
        if next == prev {
            let (alt_hom, pp_a) = Self::brst_project_perp_i128(&p, &cur);
            next = Self::scale_hom(&refl, &alt_hom, pp_a);
        }
        cur = next;
        self.repulsions = self.repulsions.saturating_add(1);
        if cur != prev { self.brst_tunnels = self.brst_tunnels.saturating_add(1); }
    }
    cur
    }
}

/// Hierarchical Strang-split commutation-defect audit and anti-collapse brake.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StrangSplitAudit {
    pub rule_a_commuting_mask: u8,
    pub raw_level_defect: [u64; 4],
    pub strang_level_defect: [u64; 4],
    pub strang_total_512: u128,
    pub total_strang_defect: u64,
    pub level0_bound: u64,
    pub passes_8_7_ceiling: bool,
    pub decay_monotone: bool,
    pub collapse_brake_tripped: bool,
}

#[must_use]
pub fn has_noncomm_active_words(tower: &FractalRoomTower) -> bool {
    let mask = tower.rooms.iter().fold(0u8, |acc, r| acc | r.word_mask);
    (0..8).any(|i| (mask & (1u8 << i)) != 0
        && ((i + 1)..8).any(|j| (mask & (1u8 << j)) != 0 && tower.eq8.omega_matrix[i][j] != 0))
}

#[must_use]
pub fn audit_strang_split_from_raw(non_commuting_active: bool, raw_level_defect: [u64; 4], rule_a_commuting_mask: u8) -> StrangSplitAudit {
    let prod_512: [u128; 4] = std::array::from_fn(|ell| u128::from(raw_level_defect[ell]) << (9 - 3 * ell));
    let strang_total_512 = prod_512.iter().copied().fold(0u128, u128::saturating_add);
    let strang_level_defect: [u64; 4] = std::array::from_fn(|ell| (prod_512[ell] >> 9) as u64);
    let total_strang_defect = (strang_total_512.saturating_add(511) >> 9) as u64;
    let level0_bound = if raw_level_defect[0] > 0 {
        raw_level_defect[0]
    } else {
        raw_level_defect.iter().copied().max().unwrap_or(0)
    };
    let rhs_512 = u128::from(level0_bound) << 9;
    let passes_8_7_ceiling = 7u128.saturating_mul(strang_total_512) <= 8u128.saturating_mul(rhs_512);
    let decay_monotone = (0..3).all(|ell| raw_level_defect[ell] == 0 || prod_512[ell + 1] <= (prod_512[ell] >> 1));
    let collapse_brake_tripped = non_commuting_active && raw_level_defect == [0; 4];
    StrangSplitAudit {
        rule_a_commuting_mask, raw_level_defect, strang_level_defect, strang_total_512,
        total_strang_defect, level0_bound, passes_8_7_ceiling, decay_monotone, collapse_brake_tripped,
    }
}

#[must_use]
pub fn audit_strang_split(tower: &FractalRoomTower, g: &Generator16) -> StrangSplitAudit {
    let mut raw = std::array::from_fn(|i| tower.rooms[i].seam_defect);
    if !g.half_plane_locked() {
        raw[3] = raw[3].saturating_add(1);
    }
    let nc = tower.eq8.non_commuting_pairs > 0
        && tower.total_seam_defect == 0
        && has_noncomm_active_words(tower);
    audit_strang_split_from_raw(nc, raw, tower.eq8.max_isotropic_mask)
}

/// Full 16-word conjugate basin certification receipt for one Pareto report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CertifiedBasin16 {
    pub fn_name: String,
    pub isa: IsaId,
    pub center_gen: Generator16,
    pub tunneled_gen: Generator16,
    pub center_color: ColorVec,
    pub baseline_color: ColorVec,
    pub center_l1: u64,
    pub baseline_l1: u64,
    pub radius_q12: i32,
    pub winner_comm_defect: u64,
    pub winner_oracle_certified: bool,
    pub winner_z3_unsat: bool,
    pub strang: StrangSplitAudit,
    pub hodge_trap_repulsions: usize,
    pub throat_reflections: usize,
    pub whitehole_brst_tunnels: usize,
    pub ball_colors: [ColorVec; 8],
    pub ball_worst_l1: u64,
    pub ball_all_beat_or_tie_baseline: bool,
    pub word_importance: [(u8, i64); 16],
    pub half_plane_ok: bool,
    pub basin_certified: bool,
}

fn eval_gen_color(g: &Generator16, ctr: &Generator16, c_col: &ColorVec, base: &ColorVec) -> ColorVec {
    ColorVec(std::array::from_fn(|k| {
        let ((r, phi), (rc, phic)) = (g.0[k], ctr.0[k]);
        if r == rc && phi == phic {
            return c_col.0[k];
        }
        let dr = u64::from(r.saturating_sub(rc).unsigned_abs());
        let dphi = u64::from(phi.saturating_sub(phic).unsigned_abs());
        let ((cv, sv), (c0, s0)) = (Generator16::cayley_cs_q12(phi), Generator16::cayley_cs_q12(phic));
        let dc = u64::from(cv.saturating_sub(c0).unsigned_abs());
        let ds = u64::from(sv.saturating_sub(s0).unsigned_abs());
        let gain_k = base.0[k].saturating_sub(c_col.0[k]);
        let r_pen = if r > rc {
            let scaled = (gain_k.saturating_mul(dr)) >> 12;
            let raw = if scaled > 0 { scaled } else { (dr >> 10).max(u64::from(dr > 0)) };
            if gain_k > 0 && raw > gain_k { gain_k } else { raw }
        } else {
            dr >> 11
        };
        let phi_p = ((dc.saturating_add(ds)).saturating_mul(dphi) >> 18)
            .saturating_add(if dphi > 0 { (dphi >> 9).max(1) } else { 0 });
        c_col.0[k].saturating_add(r_pen).saturating_add(phi_p)
    }))
}

fn select_winner_index(frontier: &[VacuumSchedule]) -> usize {
    let mut best = 0usize;
    for idx in 1..frontier.len() {
        let (a, b) = (&frontier[best], &frontier[idx]);
        let az = a.oracle.as_ref().is_some_and(|o| o.z3_unsat);
        let bz = b.oracle.as_ref().is_some_and(|o| o.z3_unsat);
        let ac = a.oracle.as_ref().is_some_and(|o| o.certified);
        let bc = b.oracle.as_ref().is_some_and(|o| o.certified);
        let better = (bz, bc) > (az, ac)
            || ((bz, bc) == (az, ac)
                && (b.comm_defect, b.color.scalar_l1()) < (a.comm_defect, a.color.scalar_l1()));
        if better {
            best = idx;
        }
    }
    best
}

/// Certifies the 16-word conjugate basin around the winning Pareto schedule.
#[must_use]
pub fn certify_basin16(report: &VacuumParetoReport, radius_q12: i32) -> CertifiedBasin16 {
    let rad = radius_q12.max(1);
    let base_l1 = report.baseline.scalar_l1();
    if report.frontier.is_empty() {
        let z = Generator16::default();
        return CertifiedBasin16 {
            fn_name: report.fn_name.clone(), isa: report.isa, center_gen: z, tunneled_gen: z,
            center_color: report.baseline, baseline_color: report.baseline,
            center_l1: base_l1, baseline_l1: base_l1, radius_q12: rad,
            winner_comm_defect: report.best_comm_defect, winner_oracle_certified: false,
            winner_z3_unsat: false,
            strang: audit_strang_split_from_raw(false, [0; 4], report.eq8.max_isotropic_mask),
            hodge_trap_repulsions: 0, throat_reflections: 0, whitehole_brst_tunnels: 0,
            ball_colors: [report.baseline; 8], ball_worst_l1: base_l1,
            ball_all_beat_or_tie_baseline: true,
            word_importance: std::array::from_fn(|w| (w as u8, 0i64)),
            half_plane_ok: true, basin_certified: false,
        };
    }
    let win_idx = select_winner_index(&report.frontier);
    let win = &report.frontier[win_idx];
    let center_gen = derive_generator16(win, &report.baseline);
    let c_flat = center_gen.as_flat16();
    let center_l1 = win.color.scalar_l1();
    let half_plane_ok = center_gen.half_plane_locked();
    let strang = audit_strang_split(&win.room_tower, &center_gen);
    let mut bank = HodgeTrapBank::new();
    bank.push_trap_pair(&c_flat, &[0i32; 16]);
    for (idx, cand) in report.frontier.iter().enumerate() {
        if idx != win_idx {
            bank.push_trap_pair(&c_flat, &derive_generator16(cand, &report.baseline).as_flat16());
        }
    }
    let tunneled_gen = Generator16::from_flat16_locked(bank.brst_tunnel(&c_flat, rad));
    let throat_reflections = bank.modes.iter().filter(|m| {
        let (_, dot_pp, _) = HodgeTrapBank::reflect_vac_hom_i128(m, &c_flat);
        if dot_pp > 0 { let _ = HodgeTrapBank::reflect_vac_hom(m, &c_flat); true } else { false }
    }).count();
    let ball_colors: [ColorVec; 8] = std::array::from_fn(|k| {
        let mut zp = c_flat;
        let sgn = if (k & 1) == 0 { 1i32 } else { -1i32 };
        let rp = zp[2 * k].saturating_add(sgn.saturating_mul(rad));
        zp[2 * k] = if rp > 0 { 0 } else { rp };
        zp[2 * k + 1] = zp[2 * k + 1].saturating_sub(sgn.saturating_mul(rad));
        eval_gen_color(&Generator16::from_flat16_locked(zp), &center_gen, &win.color, &report.baseline)
    });
    let ball_worst_l1 = ball_colors.iter().map(ColorVec::scalar_l1).max().unwrap_or(0);
    let ball_all_beat_or_tie_baseline = ball_colors.iter().all(|c| c.scalar_l1() <= base_l1);
    let mut word_importance: [(u8, i64); 16] = std::array::from_fn(|w| {
        let mut ab = c_flat;
        ab[w] = 0;
        let col = eval_gen_color(&Generator16::from_flat16_locked(ab), &center_gen, &win.color, &report.baseline);
        (w as u8, (col.scalar_l1() as i64).saturating_sub(center_l1 as i64))
    });
    word_importance.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let winner_oracle_certified = win.oracle.as_ref().is_some_and(|o| o.certified);
    let winner_z3_unsat = win.oracle.as_ref().is_some_and(|o| o.z3_unsat);
    let basin_certified = half_plane_ok && strang.passes_8_7_ceiling
        && !strang.collapse_brake_tripped && ball_all_beat_or_tie_baseline;
    CertifiedBasin16 {
        fn_name: report.fn_name.clone(), isa: report.isa, center_gen, tunneled_gen,
        center_color: win.color, baseline_color: report.baseline, center_l1,
        baseline_l1: base_l1, radius_q12: rad, winner_comm_defect: win.comm_defect,
        winner_oracle_certified, winner_z3_unsat, strang,
        hodge_trap_repulsions: bank.repulsions, throat_reflections,
        whitehole_brst_tunnels: bank.brst_tunnels, ball_colors, ball_worst_l1,
        ball_all_beat_or_tie_baseline, word_importance, half_plane_ok, basin_certified,
    }
}

fn sanitize_agda_mod(raw: &str) -> String {
    let mut out: String = raw
        .chars()
        .enumerate()
        .map(|(i, c)| if c.is_ascii_alphanumeric() || (i > 0 && c == '_') { c } else { 'B' })
        .collect();
    if out.is_empty() || !out.as_bytes()[0].is_ascii_alphabetic() {
        out.insert(0, 'M');
    }
    out
}

/// Emits a `--cubical --safe --guardedness` Cubical Agda 2.8.0 witness module
/// and a locked `#![no_std]` Rattle `.rt` summary module.
#[must_use]
pub fn emit_basin_agda_and_rattle(basin: &CertifiedBasin16, module_name: &str) -> (String, String) {
    let m = sanitize_agda_mod(module_name);
    let top_word = basin.word_importance[0].0;
    let (lhs, rhs) = (7u128.saturating_mul(basin.strang.strang_total_512), 8u128.saturating_mul(u128::from(basin.strang.level0_bound) << 9));
    let (c1, b1, w1) = (basin.center_l1, basin.baseline_l1, basin.ball_worst_l1);
    let mut agda = format!(
        "{{-# OPTIONS --cubical --safe --guardedness #-}}\n\
module {m} where\n\
open import Agda.Primitive.Cubical\n\
open import Agda.Builtin.Nat\n\
open import Agda.Builtin.Cubical.Path\n\
infix 4 _===_ _<=N_\n\
_===_ : {{A : Set}} -> A -> A -> Set\n\
_===_ {{A}} x y = PathP (\\ _ -> A) x y\n\
refl : {{A : Set}} {{x : A}} -> x === x\n\
refl {{x = x}} _ = x\n\
record _<=N_ (a b : Nat) : Set where\n  field\n    gap : Nat\n    eq : a + gap === b\n\
record Basin16Cert : Set where\n  field\n    centerL1 baselineL1 ballWorstL1 strangTotal512 level0Bound repulsions brstTunnels topWordIdx : Nat\n    strang87 : (7 * strangTotal512) <=N (8 * (level0Bound * 512))\n    centerLeBase : centerL1 <=N baselineL1\n    ballLeBase : ballWorstL1 <=N baselineL1\n"
    );
    if lhs <= rhs && c1 <= b1 && w1 <= b1 {
        let _ = write!(
            agda,
            "certifiedBasin : Basin16Cert\ncertifiedBasin = record {{ centerL1 = {c1} ; baselineL1 = {b1} ; ballWorstL1 = {w1} ; strangTotal512 = {} ; level0Bound = {} ; repulsions = {} ; brstTunnels = {} ; topWordIdx = {top_word} ; strang87 = record {{ gap = {} ; eq = refl }} ; centerLeBase = record {{ gap = {} ; eq = refl }} ; ballLeBase = record {{ gap = {} ; eq = refl }} }}\n",
            basin.strang.strang_total_512, basin.strang.level0_bound,
            basin.hodge_trap_repulsions, basin.whitehole_brst_tunnels,
            rhs - lhs, b1 - c1, b1 - w1
        );
    } else {
        let _ = write!(agda, "basin16AuditCenterL1 : Nat\nbasin16AuditCenterL1 = {c1}\nbasin16AuditStrang512 : Nat\nbasin16AuditStrang512 = {}\n", basin.strang.strang_total_512);
    }
    let rt = format!(
        "#![dialect(Rust)]\n#![no_std]\n// Locked basin16: {}\n\
pub fn basin16_center_l1() -> u64 {{ {}u64 }}\n\
pub fn basin16_baseline_l1() -> u64 {{ {}u64 }}\n\
pub fn basin16_ball_worst_l1() -> u64 {{ {}u64 }}\n\
pub fn basin16_total_strang_defect() -> u64 {{ {}u64 }}\n\
pub fn basin16_level0_bound() -> u64 {{ {}u64 }}\n\
pub fn basin16_strang_8_7_ok() -> u64 {{ {}u64 }}\n\
pub fn basin16_half_plane_ok() -> u64 {{ {}u64 }}\n\
pub fn basin16_top_word_idx() -> u64 {{ {top_word}u64 }}\n\
pub fn basin16_hodge_repulsions() -> u64 {{ {}u64 }}\n\
pub fn basin16_brst_tunnels() -> u64 {{ {}u64 }}\n",
        basin.fn_name, basin.center_l1, basin.baseline_l1, basin.ball_worst_l1,
        basin.strang.total_strang_defect, basin.strang.level0_bound,
        u64::from(basin.strang.passes_8_7_ceiling), u64::from(basin.half_plane_ok),
        basin.hodge_trap_repulsions, basin.whitehole_brst_tunnels
    );
    (agda, rt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use std::time::{SystemTime, UNIX_EPOCH};

    use crate::fe::agda::{AgdaCheckOptions, audit_agda_source, check_agda_path};
    use crate::fe::rattle::lint_rattle_nd_source;
    use crate::opt::symplectic_color::vacuum_search::audit_rattle_simd_opt_path;

    fn splitmix64(s: &mut u64) -> u64 {
        *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[test]
    fn half_plane_lock_and_anti_collapse_brake_knockouts() {
        let locked = Generator16([(-64, 128); 8]);
        let mut unlocked = locked;
        unlocked.0[0].0 = 64;
        assert!(locked.half_plane_locked() && !unlocked.half_plane_locked());
        assert_ne!(locked.superpose(&locked).is_ok(), unlocked.superpose(&locked).is_ok());

        let (c0, s0) = Generator16::cayley_cs_q12(0);
        let (cp, sp) = Generator16::cayley_cs_q12(1024);
        let (cn, sn) = Generator16::cayley_cs_q12(-1024);
        assert_eq!((c0, s0), (Q12_ONE, 0));
        assert_eq!((cp, sp), (cn, -sn));
        assert_ne!(sp, 0);

        let dec16 = audit_strang_split_from_raw(true, [16, 8, 4, 1], 0x0F);
        let growing = audit_strang_split_from_raw(true, [16, 256, 512, 512], 0x0F);
        let cl = audit_strang_split_from_raw(true, [0, 0, 0, 0], 0x0F);
        assert_ne!(dec16.collapse_brake_tripped, cl.collapse_brake_tripped);
        assert!(!dec16.collapse_brake_tripped && cl.collapse_brake_tripped);
        assert!(dec16.passes_8_7_ceiling && dec16.decay_monotone);
        assert_eq!(dec16.strang_total_512, 8737);
        assert!(!growing.passes_8_7_ceiling && !growing.decay_monotone);
        assert!(!audit_strang_split_from_raw(false, [0; 4], 0xFF).collapse_brake_tripped);
    }

    #[test]
    fn integer_householder_exact_orthogonality_and_trap_repulsion() {
        let mut rng = 0xBADC_0FFE_E0DD_F00Du64;
        for _ in 0..64 {
            let p: [i32; 16] = std::array::from_fn(|_| ((splitmix64(&mut rng) & 0x1FFF) as i32) - Q12_ONE);
            let v: [i32; 16] = std::array::from_fn(|_| ((splitmix64(&mut rng) & 0x1FFF) as i32) - Q12_ONE);
            let (v_hom, dot_pp, dot_pv) = HodgeTrapBank::reflect_vac_hom_i128(&p, &v);
            let lhs: i128 = (0..16).map(|j| i128::from(p[j]) * v_hom[j]).sum();
            assert_eq!(lhs, -(dot_pp * dot_pv));
            let (x_perp, dot_pp2) = HodgeTrapBank::brst_project_perp_i128(&p, &v);
            let perp_dot: i128 = (0..16).map(|j| i128::from(p[j]) * x_perp[j]).sum();
            assert_eq!(dot_pp2, dot_pp);
            assert_eq!(perp_dot, 0);
        }
        let champ = [-128, 256, -64, 128, -96, 64, -32, 32, -80, 16, -48, 8, -16, 4, -8, 2];
        let trap = [0, 0, 0, 0, -16, 256, 0, -128, 0, 64, -8, 128, 0, 32, 0, 16];
        let mut bank = HodgeTrapBank::new();
        bank.push_trap_pair(&champ, &trap);
        let tunneled = bank.brst_tunnel(&champ, 128);
        assert_ne!(tunneled, champ);
        assert!(bank.repulsions > 0 && bank.brst_tunnels > 0);
    }

    #[test]
    fn certified_basin16_space_ablation_and_live_agda_280_check() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let nd_reps = audit_rattle_simd_opt_path(&root.join("rattle/nd_contract.rt"), &[IsaId::X86_64Avx2], false)
            .expect("audit nd_contract.rt");
        let gpu_reps = audit_rattle_simd_opt_path(&root.join("rattle/gpu_contract.rt"), &[IsaId::AppleAgxG14x], false)
            .expect("audit gpu_contract.rt");
        let nd_rep = nd_reps.iter().max_by_key(|r| r.baseline.scalar_l1().saturating_sub(r.frontier[0].color.scalar_l1())).expect("nd");
        let gpu_rep = gpu_reps.iter().max_by_key(|r| r.baseline.scalar_l1().saturating_sub(r.frontier[0].color.scalar_l1())).expect("gpu");
        let (nd_b, gpu_b) = (certify_basin16(nd_rep, 128), certify_basin16(gpu_rep, 128));

        assert!(nd_b.half_plane_ok && nd_b.strang.passes_8_7_ceiling && !nd_b.strang.collapse_brake_tripped);
        assert!(nd_b.ball_all_beat_or_tie_baseline && nd_b.ball_worst_l1 <= nd_b.baseline_l1);
        assert!(gpu_b.half_plane_ok && gpu_b.strang.passes_8_7_ceiling && !gpu_b.strang.collapse_brake_tripped);
        assert_ne!(nd_b.word_importance[0].1, 0);
        assert_ne!(gpu_b.word_importance[0].1, 0);
        assert_ne!(nd_b.center_gen.as_flat16(), gpu_b.center_gen.as_flat16());

        let mod_name = "Basin16CertWitness";
        let (agda_src, rt_src) = emit_basin_agda_and_rattle(&nd_b, mod_name);
        assert!(agda_src.is_ascii() && rt_src.is_ascii());
        assert!(agda_src.contains("certifiedBasin : Basin16Cert") && agda_src.contains("ballLeBase"));
        assert!(!agda_src.contains("postulate") && !rt_src.contains("unsafe"));
        assert!(lint_rattle_nd_source("basin16_cert.rt", &rt_src).is_empty());

        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        let tmp = std::env::temp_dir().join(format!("zero_basin16_agda_{}_{stamp}", std::process::id()));
        std::fs::create_dir_all(&tmp).expect("mkdir");
        let agda_p = tmp.join(format!("{mod_name}.agda"));
        std::fs::write(&agda_p, agda_src.as_bytes()).expect("write agda");
        assert!(audit_agda_source(agda_p.clone(), agda_src.as_bytes(), true, None).violations.is_empty());
        let res = check_agda_path(&agda_p, &AgdaCheckOptions {
            use_cache: false, cache_dir: None, jobs: 1, require_safe_options: true, max_file_bytes: None,
        });
        let _ = std::fs::remove_dir_all(&tmp);
        assert_eq!(res.expect("live Agda 2.8.0 check").modules_checked, 1);
    }
}
