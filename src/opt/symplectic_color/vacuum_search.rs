#![forbid(unsafe_code)]

//! Pure-integer 8-color vacuum graph search, 8D non-dominated Pareto frontier
//! maintenance, `.rt`/`.rs` batch auditing, and ASCII/JSON reporting.

use std::collections::{BTreeSet, VecDeque};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use crate::fe::parse_rust_module;
use crate::fe::rattle::{default_rattle_stage_dir, is_rattle_file, stage_rattle_source_in};
use crate::ir::rvsdg::{Function, Op, RegionKind};

use super::color_type::{ColorAxis, ColorVec, ColoredFunction, color_type_function};
use super::isa_words::{IsaId, IsaWord, IsaWordBasis};
use super::oracle_cert::{OracleCertReceipt, certify_function_on_target_isa};
use super::symplectic_room::{
    CommutingEq8, FractalRoomTower, RoomLevel, build_fractal_room_tower_with_fn,
    symplectic_omega, wrap_room_double_usub,
};

const MAX_EXPLORED_STATES: usize = 128;
const UNCERTIFIED_PROOF_GAP: u64 = 500;
const TILE_WIDTH_CANDIDATES: [u8; 4] = [2, 4, 8, 16];

/// Discrete optimization transition explored by the vacuum graph search.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RoomMove {
    TileWidth(u8),
    TreeReduce,
    BranchlessSelect,
    SimdPack,
    TgStage,
    BarrettMod,
}

/// One explored optimization schedule in the 8-color minimization cube.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VacuumSchedule {
    pub moves: Vec<RoomMove>,
    pub tile_width: u8,
    pub tree_reduce: bool,
    pub branchless: bool,
    pub simd_packed: bool,
    pub tg_staged: bool,
    pub barrett_mod: bool,
    pub color: ColorVec,
    pub comm_defect: u64,
    pub room_tower: FractalRoomTower,
    pub oracle: Option<OracleCertReceipt>,
}

/// Complete Pareto-frontier search report for one `(function, isa)` pair.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VacuumParetoReport {
    pub fn_name: String,
    pub isa: IsaId,
    pub baseline: ColorVec,
    pub basis: IsaWordBasis,
    pub eq8: CommutingEq8,
    pub frontier: Vec<VacuumSchedule>,
    pub explored_states: usize,
    pub pruned_dominated: usize,
    pub best_comm_defect: u64,
    pub oracle_certified_count: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct SearchKey {
    tile_width: u8,
    tree_reduce: bool,
    branchless: bool,
    simd_packed: bool,
    tg_staged: bool,
    barrett_mod: bool,
}

struct SearchFeatures {
    max_regs: u64,
    base_live: u64,
    simd_lanes: u32,
    has_tg_sram: bool,
    reduce_ok: bool,
    branchless_ok: bool,
    mem_ops: u64,
    div_mod_ops: u64,
    node_count: u64,
}

fn sched_key(s: &VacuumSchedule) -> SearchKey {
    SearchKey {
        tile_width: s.tile_width,
        tree_reduce: s.tree_reduce,
        branchless: s.branchless,
        simd_packed: s.simd_packed,
        tg_staged: s.tg_staged,
        barrett_mod: s.barrett_mod,
    }
}

fn extract_features(func: &Function, cf: &ColoredFunction) -> SearchFeatures {
    let has_loops = cf.max_loop_depth > 0;
    let has_red = cf.word_hist[IsaWord::TreeReduce.index()] > 0
        || cf.word_hist[IsaWord::SimdReduce.index()] > 0;
    let (mut t_acc, mut blk, mut g_eff, mut ok) = (false, false, false, true);
    for cn in &cf.nodes {
        let rk = func.regions.get(cn.region).map(|r| r.kind).unwrap_or(RegionKind::Root);
        blk |= matches!(cn.word, IsaWord::TgBarrier | IsaWord::AtomicRmw);
        t_acc |= matches!(rk, RegionKind::ThetaBody { .. }) && matches!(cn.word, IsaWord::ScalarAlu | IsaWord::ScalarMul | IsaWord::VecAdd | IsaWord::VecMul | IsaWord::VecFma | IsaWord::TreeReduce | IsaWord::SimdReduce);
        g_eff |= matches!(rk, RegionKind::GammaBranch { .. }) && (cn.is_effectful || matches!(cn.word, IsaWord::TgBarrier | IsaWord::AtomicRmw));
        if matches!(cn.word, IsaWord::TgBarrier | IsaWord::AtomicRmw | IsaWord::CtrlBranch)
            && symplectic_omega(cf.isa, cn.word, IsaWord::TreeReduce) != 0
        {
            ok = false;
        }
    }
    let has_gamma = func.nodes.iter().any(|n| matches!(n.op, Op::Gamma { .. }));
    let mem_ops = u64::from(cf.word_hist[IsaWord::VecLoad.index()])
        .saturating_add(u64::from(cf.word_hist[IsaWord::VecStore.index()]));
    let div_mod_ops = u64::from(cf.word_hist[IsaWord::ScalarDivMod.index()]);
    let base_live = (func.params.len() as u64)
        .saturating_add(u64::from(cf.max_loop_depth).saturating_mul(2))
        .saturating_add(if mem_ops > 0 { 2 } else { 0 });
    SearchFeatures {
        max_regs: u64::from(cf.isa.max_live_regs()),
        base_live,
        simd_lanes: cf.isa.simd_lanes_u32(),
        has_tg_sram: cf.isa.has_tg_sram(),
        reduce_ok: (has_loops || has_red || t_acc) && !blk && ok,
        branchless_ok: has_gamma && !g_eff,
        mem_ops,
        div_mod_ops,
        node_count: cf.nodes.len() as u64,
    }
}

fn lw_cut(cur: u64, lanes: u32) -> u64 {
    if lanes >= 32 {
        cur.saturating_sub(cur >> 3)
    } else if lanes >= 16 {
        cur.saturating_sub(cur >> 2)
    } else if lanes >= 8 {
        cur.saturating_sub(cur >> 1)
    } else if lanes >= 4 {
        cur >> 1
    } else {
        0
    }
}

#[inline]
fn add_ax(c: &mut ColorVec, ax: ColorAxis, d: u64) {
    c.set(ax, c.get(ax).saturating_add(d));
}

#[inline]
fn sub_ax(c: &mut ColorVec, ax: ColorAxis, d: u64) {
    c.set(ax, c.get(ax).saturating_sub(d));
}

fn apply_move(
    cur: &VacuumSchedule,
    mv: RoomMove,
    isa: IsaId,
    f: &SearchFeatures,
) -> Option<VacuumSchedule> {
    let mut n = cur.clone();
    let c = &mut n.color;
    let (outer, lvl) = match mv {
        RoomMove::TileWidth(w) if w > cur.tile_width => {
            n.tile_width = w;
            let live = f.base_live
                .saturating_add(u64::from(w).saturating_mul(2))
                .saturating_add(u64::from(cur.simd_packed) << 1);
            if live > f.max_regs {
                let over = live.saturating_sub(f.max_regs);
                add_ax(c, ColorAxis::RegPressure, over.saturating_mul(16).saturating_add(32));
                add_ax(c, ColorAxis::CodeFootprint, u64::from(w) << 1);
            } else {
                let gain = u64::from(w.saturating_sub(cur.tile_width));
                add_ax(c, ColorAxis::RegPressure, u64::from(w));
                sub_ax(c, ColorAxis::LaneWaste, gain << 1);
                sub_ax(c, ColorAxis::LatencyDepth, gain);
                add_ax(c, ColorAxis::CodeFootprint, u64::from(w));
            }
            if f.simd_lanes > 1 {
                (IsaWord::VecAdd, RoomLevel::Vector1)
            } else {
                (IsaWord::ScalarAlu, RoomLevel::Lane0)
            }
        }
        RoomMove::TreeReduce if !cur.tree_reduce && f.reduce_ok => {
            n.tree_reduce = true;
            let lat = c.get(ColorAxis::LatencyDepth);
            sub_ax(c, ColorAxis::LatencyDepth, (lat >> 1).max(u64::from(lat > 0)));
            if f.simd_lanes > 1 {
                sub_ax(c, ColorAxis::LaneWaste, c.get(ColorAxis::LaneWaste) >> 2);
            }
            add_ax(c, ColorAxis::CodeFootprint, 6);
            add_ax(c, ColorAxis::RegPressure, 2);
            (IsaWord::TreeReduce, RoomLevel::Lane0)
        }
        RoomMove::BranchlessSelect if !cur.branchless && f.branchless_ok => {
            n.branchless = true;
            let dv = c.get(ColorAxis::Divergence);
            sub_ax(c, ColorAxis::Divergence, dv.saturating_sub(dv >> 2));
            sub_ax(c, ColorAxis::LatencyDepth, c.get(ColorAxis::LatencyDepth) >> 3);
            add_ax(c, ColorAxis::CodeFootprint, 4);
            add_ax(c, ColorAxis::RegPressure, 1);
            (IsaWord::BranchlessSelect, RoomLevel::Tile2)
        }
        RoomMove::SimdPack if !cur.simd_packed && f.simd_lanes > 1 && f.node_count > 0 => {
            n.simd_packed = true;
            sub_ax(c, ColorAxis::LaneWaste, lw_cut(c.get(ColorAxis::LaneWaste), f.simd_lanes));
            sub_ax(c, ColorAxis::LatencyDepth, c.get(ColorAxis::LatencyDepth) >> 2);
            sub_ax(c, ColorAxis::PortImbalance, c.get(ColorAxis::PortImbalance) >> 2);
            let live = f.base_live.saturating_add(u64::from(cur.tile_width) << 1).saturating_add(2);
            let rp_add = if live > f.max_regs {
                live.saturating_sub(f.max_regs).saturating_mul(16).saturating_add(16)
            } else {
                2
            };
            add_ax(c, ColorAxis::RegPressure, rp_add);
            add_ax(c, ColorAxis::CodeFootprint, 8);
            (IsaWord::VecAdd, RoomLevel::Lane0)
        }
        RoomMove::TgStage if !cur.tg_staged && f.has_tg_sram && f.mem_ops > 0 => {
            n.tg_staged = true;
            let mc = c.get(ColorAxis::MemContention);
            sub_ax(c, ColorAxis::MemContention, mc.saturating_sub(mc >> 2));
            add_ax(c, ColorAxis::CodeFootprint, 12);
            add_ax(c, ColorAxis::RegPressure, 2);
            (IsaWord::TgLoad, RoomLevel::Tile2)
        }
        RoomMove::BarrettMod if !cur.barrett_mod && f.div_mod_ops > 0 => {
            n.barrett_mod = true;
            sub_ax(c, ColorAxis::LatencyDepth, f.div_mod_ops.saturating_mul(16));
            sub_ax(c, ColorAxis::PortImbalance, f.div_mod_ops << 1);
            add_ax(c, ColorAxis::CodeFootprint, f.div_mod_ops << 2);
            add_ax(c, ColorAxis::RegPressure, 1);
            (IsaWord::BarrettShoup, RoomLevel::Lane0)
        }
        _ => return None,
    };
    let (seam, iso) = wrap_room_double_usub(&cur.room_tower, outer, lvl);
    let pen = u64::from(!iso && isa == IsaId::SbpfV2);
    n.comm_defect = if outer == IsaWord::TgLoad && !iso {
        seam.saturating_add(1)
    } else {
        cur.comm_defect.max(seam).saturating_add(pen)
    };
    let delta = n.comm_defect.saturating_sub(n.room_tower.total_seam_defect);
    let rlvl = lvl.index();
    n.room_tower.rooms[rlvl].seam_defect =
        n.room_tower.rooms[rlvl].seam_defect.saturating_add(delta);
    n.room_tower.total_seam_defect = n
        .room_tower
        .rooms
        .iter()
        .map(|r| r.seam_defect)
        .fold(0u64, u64::saturating_add);
    n.moves.push(mv);
    Some(n)
}

fn candidate_moves(cur: &VacuumSchedule, f: &SearchFeatures) -> Vec<RoomMove> {
    let mut out = Vec::with_capacity(9);
    for &w in &TILE_WIDTH_CANDIDATES {
        if w > cur.tile_width {
            out.push(RoomMove::TileWidth(w));
        }
    }
    if !cur.tree_reduce && f.reduce_ok {
        out.push(RoomMove::TreeReduce);
    }
    if !cur.branchless && f.branchless_ok {
        out.push(RoomMove::BranchlessSelect);
    }
    if !cur.simd_packed && f.simd_lanes > 1 && f.node_count > 0 {
        out.push(RoomMove::SimdPack);
    }
    if !cur.tg_staged && f.has_tg_sram && f.mem_ops > 0 {
        out.push(RoomMove::TgStage);
    }
    if !cur.barrett_mod && f.div_mod_ops > 0 {
        out.push(RoomMove::BarrettMod);
    }
    out
}

fn insert_pareto(frontier: &mut Vec<VacuumSchedule>, cand: VacuumSchedule, pruned: &mut usize) -> bool {
    for ex in frontier.iter() {
        if ex.color.dominates(&cand.color)
            || (ex.color == cand.color && (ex.comm_defect, ex.moves.len()) <= (cand.comm_defect, cand.moves.len()))
        {
            *pruned = pruned.saturating_add(1);
            return false;
        }
    }
    let mut kept = Vec::with_capacity(frontier.len().saturating_add(1));
    for ex in frontier.drain(..) {
        if cand.color.dominates(&ex.color) || cand.color == ex.color {
            *pruned = pruned.saturating_add(1);
        } else {
            kept.push(ex);
        }
    }
    kept.push(cand);
    *frontier = kept;
    true
}

/// Runs bounded deterministic 8-color vacuum graph search for `(func, isa)`.
///
/// When `certify_oracle` is `true`, calls [`certify_function_on_target_isa`],
/// folds real `(code_bytes, spills, peak_regs, z3_unsat)` into `ColorVec`,
/// and re-prunes the frontier (`ProofGap == 0` iff live Z3 `UNSAT`).
pub fn run_vacuum_simd_search(
    func: &Function,
    isa: IsaId,
    certify_oracle: bool,
) -> Result<VacuumParetoReport, String> {
    let cf = color_type_function(func, isa);
    let base_tower = build_fractal_room_tower_with_fn(func, &cf);
    let (basis, eq8, baseline) = (cf.basis.clone(), base_tower.eq8.clone(), cf.total_color);
    let feat = extract_features(func, &cf);

    let mut root_color = baseline;
    if !certify_oracle {
        root_color.set(ColorAxis::ProofGap, root_color.get(ColorAxis::ProofGap).max(UNCERTIFIED_PROOF_GAP));
    }
    let root = VacuumSchedule {
        moves: Vec::new(),
        tile_width: 1,
        tree_reduce: false,
        branchless: false,
        simd_packed: false,
        tg_staged: false,
        barrett_mod: false,
        color: root_color,
        comm_defect: base_tower.total_seam_defect,
        room_tower: base_tower,
        oracle: None,
    };

    let (mut frontier, mut visited, mut queue) = (Vec::new(), BTreeSet::new(), VecDeque::new());
    let (mut explored_states, mut pruned_dominated) = (0usize, 0usize);
    visited.insert(sched_key(&root));
    insert_pareto(&mut frontier, root.clone(), &mut pruned_dominated);
    queue.push_back(root);

    while let Some(cur) = queue.pop_front() {
        if explored_states >= MAX_EXPLORED_STATES {
            break;
        }
        explored_states = explored_states.saturating_add(1);
        for mv in candidate_moves(&cur, &feat) {
            if let Some(next) = apply_move(&cur, mv, isa, &feat) {
                if visited.insert(sched_key(&next)) {
                    let nd = insert_pareto(&mut frontier, next.clone(), &mut pruned_dominated);
                    if nd && visited.len() <= MAX_EXPLORED_STATES {
                        queue.push_back(next);
                    }
                }
            }
        }
    }

    if certify_oracle {
        let receipt = certify_function_on_target_isa(func, isa, true);
        let pg = if receipt.z3_unsat { 0u64 } else { UNCERTIFIED_PROOF_GAP };
        let mcode = u64::try_from(receipt.code_bytes).unwrap_or(u64::MAX);
        let spill_pen = u64::try_from(receipt.spills).unwrap_or(u64::MAX).saturating_mul(1000);
        let base_code = baseline.get(ColorAxis::CodeFootprint);
        for mut s in std::mem::take(&mut frontier) {
            if mcode > 0 {
                let delta = s.color.get(ColorAxis::CodeFootprint).saturating_sub(base_code);
                s.color.set(ColorAxis::CodeFootprint, mcode.saturating_add(delta));
            }
            let rp = s.color.get(ColorAxis::RegPressure).max(u64::from(receipt.peak_regs));
            s.color.set(ColorAxis::RegPressure, rp.saturating_add(spill_pen));
            s.color.set(ColorAxis::ProofGap, pg);
            s.oracle = Some(receipt.clone());
            insert_pareto(&mut frontier, s, &mut pruned_dominated);
        }
    }

    frontier.sort_by(|a, b| {
        (a.comm_defect, a.color.scalar_l1(), a.color.0, a.moves.len())
            .cmp(&(b.comm_defect, b.color.scalar_l1(), b.color.0, b.moves.len()))
    });
    let best_comm_defect = frontier
        .iter()
        .map(|s| s.comm_defect)
        .min()
        .unwrap_or(u64::from(eq8.non_commuting_pairs));
    let oracle_certified_count = frontier
        .iter()
        .filter(|s| s.oracle.as_ref().is_some_and(|o| o.certified))
        .count();

    Ok(VacuumParetoReport {
        fn_name: func.name.clone(),
        isa,
        baseline,
        basis,
        eq8,
        frontier,
        explored_states,
        pruned_dominated,
        best_comm_defect,
        oracle_certified_count,
    })
}

fn collect_rt_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let mut entries = Vec::new();
    for ent in fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))? {
        let p = ent.map_err(|e| format!("entry {}: {e}", dir.display()))?.path();
        if p.is_dir() {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if !name.starts_with('.') && !matches!(name, "target" | "node_modules") {
                entries.push(p);
            }
        } else if is_rattle_file(&p) {
            entries.push(p);
        }
    }
    entries.sort();
    for p in entries {
        if p.is_dir() {
            collect_rt_files(&p, out)?;
        } else {
            out.push(p);
        }
    }
    Ok(())
}

fn audit_one_file(p: &Path, isas: &[IsaId], cert: bool, out: &mut Vec<VacuumParetoReport>) -> Result<(), String> {
    let src = match p.extension().and_then(|e| e.to_str()).unwrap_or("") {
        "rt" => {
            let st = stage_rattle_source_in(p, &default_rattle_stage_dir()).map_err(|e| format!("stage {}: {e}", p.display()))?;
            fs::read_to_string(&st.staged_path).map_err(|e| format!("read {}: {e}", st.staged_path.display()))?
        }
        "rs" => fs::read_to_string(p).map_err(|e| format!("read {}: {e}", p.display()))?,
        other => return Err(format!("unsupported ext `{other}`: {}", p.display())),
    };
    let m = parse_rust_module(&src).map_err(|e| format!("parse {}: {e}", p.display()))?;
    m.validate().map_err(|e| format!("validate {}: {e}", p.display()))?;
    for f in &m.functions {
        for &isa in isas {
            out.push(run_vacuum_simd_search(f, isa, cert)?);
        }
    }
    Ok(())
}

/// Audits one `.rt` file, one `.rs` file, or a directory recursively collecting
/// sorted `.rt` files across every requested target ISA.
pub fn audit_rattle_simd_opt_path(
    path: &Path,
    isas: &[IsaId],
    certify_oracle: bool,
) -> Result<Vec<VacuumParetoReport>, String> {
    let mut reports = Vec::new();
    if path.is_file() {
        audit_one_file(path, isas, certify_oracle, &mut reports)?;
        return Ok(reports);
    }
    if !path.is_dir() {
        return Err(format!("rattle path missing: {}", path.display()));
    }
    let mut files = Vec::new();
    collect_rt_files(path, &mut files)?;
    if files.is_empty() {
        return Err(format!("no `.rt` files under {}", path.display()));
    }
    for file in files {
        audit_one_file(&file, isas, certify_oracle, &mut reports)?;
    }
    Ok(reports)
}

fn json_esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_ascii_control() || !c.is_ascii() => {
                let _ = write!(&mut out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn fmt_cvec(c: &ColorVec) -> String {
    let a = c.0;
    format!("[{},{},{},{},{},{},{},{}]", a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7])
}

/// Formats Pareto search reports as deterministic 7-bit ASCII text or JSON.
#[must_use]
pub fn format_vacuum_reports(reps: &[VacuumParetoReport], json: bool) -> String {
    let mut out = if json { String::from("[") } else { String::new() };
    for (idx, r) in reps.iter().enumerate() {
        let b = r.frontier.first();
        let bc = fmt_cvec(&b.map(|s| s.color).unwrap_or(r.baseline));
        let bl = fmt_cvec(&r.baseline);
        let z3 = b.and_then(|s| s.oracle.as_ref()).is_some_and(|o| o.z3_unsat);
        let tier = b.and_then(|s| s.oracle.as_ref()).map(|o| o.proof_tier.as_str()).unwrap_or("none");
        let (nm, isa, iso, cd, fl, pr, ex, sig) = (&r.fn_name, r.isa.as_str(), r.eq8.max_isotropic_dim, r.best_comm_defect, r.frontier.len(), r.pruned_dominated, r.explored_states, &r.eq8.eq_signature);
        let bn = super::basin16::certify_basin16(r, 128);
        let (bb, s87, cb, bw, tw, hr) = (
            bn.ball_all_beat_or_tie_baseline,
            bn.strang.passes_8_7_ceiling,
            bn.strang.collapse_brake_tripped,
            bn.ball_worst_l1,
            bn.word_importance[0].0,
            bn.hodge_trap_repulsions,
        );
        if json {
            if idx > 0 { out.push(','); }
            let _ = write!(&mut out, "{{\"fn\":\"{}\",\"isa\":\"{}\",\"iso_dim\":{iso},\"comm_defect\":{cd},\"baseline_color\":{bl},\"best_pareto_color\":{bc},\"frontier_len\":{fl},\"pruned\":{pr},\"explored\":{ex},\"z3_certified\":{z3},\"proof_tier\":\"{}\",\"eq_signature\":\"{}\",\"basin_ball_ok\":{bb},\"strang_8_7\":{s87},\"collapse_brake\":{cb},\"ball_worst_l1\":{bw},\"top_word\":{tw},\"hodge_repulsions\":{hr}}}", json_esc(nm), json_esc(isa), json_esc(tier), json_esc(sig));
        } else {
            let _ = writeln!(&mut out, "VACUUM_OPT fn={nm} isa={isa} iso_dim={iso} comm_defect={cd} baseline_color={bl} best_pareto_color={bc} frontier_len={fl} pruned={pr} explored={ex} z3_certified={z3} proof_tier={tier} eq_signature={sig} basin_ball_ok={bb} strang_8_7={s87} collapse_brake={cb} ball_worst_l1={bw} top_word={tw} hodge_repulsions={hr}");
        }
    }
    if json { out.push(']'); }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asm::agx::grid_lower::compile_grid_rvsdg_to_agx_g14x;
    use crate::asm::agx::grid_verify::{AGX_GRID_DEFAULT_SEED, verify_agx_grid_full};
    use crate::ir::host_effect::GPU_TAG_TG_BARRIER;
    use crate::ir::lattice::ValueDomain;
    use crate::ir::rvsdg::{ElemTy, RvsdgModule};

    fn mk_binop(name: &str, div: bool) -> Function {
        let mut f = Function::new(name);
        let a = f.add_param("a", ElemTy::I64, ValueDomain::top());
        let b = f.add_param("b", ElemTy::I64, ValueDomain::top());
        f.return_tys = vec![ElemTy::I64];
        let op = if div { Op::Div(a, b) } else { Op::Add(a, b) };
        let res = f.push_node(0, ElemTy::I64, op);
        f.regions[0].results.push(res);
        f
    }

    fn mk_gamma(name: &str, barrier: bool) -> Function {
        let mut f = Function::new(name);
        let cond = f.add_param("c", ElemTy::Bool, ValueDomain::top());
        let x = f.add_param("x", ElemTy::I64, ValueDomain::top());
        let y = f.add_param("y", ElemTy::I64, ValueDomain::top());
        f.return_tys = vec![ElemTy::I64];
        let mem = f.push_node(0, ElemTy::MemToken, Op::MemInit);
        let r0 = f.new_region(0, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 0 });
        let r1 = f.new_region(0, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 1 });
        let _ = f.add_region_arg(r0, ElemTy::MemToken, None);
        let (x0, y0) = (f.add_region_arg(r0, ElemTy::I64, None), f.add_region_arg(r0, ElemTy::I64, None));
        let res0 = f.push_node(r0, ElemTy::I64, Op::Add(x0, y0));
        f.regions[r0].results.push(res0);
        let m1 = f.add_region_arg(r1, ElemTy::MemToken, None);
        let (x1, y1) = (f.add_region_arg(r1, ElemTy::I64, None), f.add_region_arg(r1, ElemTy::I64, None));
        if barrier {
            let _ = f.push_node(r1, ElemTy::MemToken, Op::HostEffect { mem: m1, op_tag: GPU_TAG_TG_BARRIER, args: vec![] });
        }
        let res1 = f.push_node(r1, ElemTy::I64, Op::Sub(x1, y1));
        f.regions[r1].results.push(res1);
        let g = f.push_node(0, ElemTy::I64, Op::Gamma { pred: cond, inputs: vec![mem, x, y], branches: vec![r0, r1], output_tys: vec![ElemTy::I64] });
        let pr = f.push_node(0, ElemTy::I64, Op::Project { owner: g, index: 0 });
        f.regions[0].results.push(pr);
        f
    }

    fn check_nd(rep: &VacuumParetoReport) {
        assert!(!rep.frontier.is_empty());
        for (i, a) in rep.frontier.iter().enumerate() {
            let sum_d: u64 = a.room_tower.rooms.iter().map(|r| r.seam_defect).sum();
            assert_eq!(a.room_tower.total_seam_defect, sum_d, "seam conservation broken at frontier[{i}]");
            for (j, b) in rep.frontier.iter().enumerate() {
                assert!(i == j || !a.color.dominates(&b.color), "frontier[{i}] dominates [{j}]");
            }
        }
    }

    #[test]
    fn frontier_barrett_branchless_and_spill_knockouts() {
        let ra = run_vacuum_simd_search(&mk_binop("add", false), IsaId::X86_64Avx2, false).unwrap();
        let rd = run_vacuum_simd_search(&mk_binop("div", true), IsaId::X86_64Avx2, false).unwrap();
        check_nd(&ra);
        check_nd(&rd);
        assert_ne!(ra.frontier.iter().any(|s| s.barrett_mod), rd.frontier.iter().any(|s| s.barrett_mod));
        assert!(ra.frontier.iter().all(|s| s.color.get(ColorAxis::ProofGap) >= UNCERTIFIED_PROOF_GAP));

        let gp = run_vacuum_simd_search(&mk_gamma("gp", false), IsaId::AppleAgxG14x, false).unwrap();
        let ge = run_vacuum_simd_search(&mk_gamma("ge", true), IsaId::AppleAgxG14x, false).unwrap();
        assert_ne!(gp.frontier.iter().any(|s| s.branchless), ge.frontier.iter().any(|s| s.branchless));

        let add_fn = mk_binop("spill", false);
        let rs = run_vacuum_simd_search(&add_fn, IsaId::SbpfV2, false).unwrap();
        assert!(rs.frontier.iter().all(|s| !s.simd_packed && !s.tg_staged));
        let cf = color_type_function(&add_fn, IsaId::SbpfV2);
        let feat = extract_features(&add_fn, &cf);
        let base = VacuumSchedule {
            moves: vec![], tile_width: 1, tree_reduce: false, branchless: false,
            simd_packed: false, tg_staged: false, barrett_mod: false,
            color: cf.total_color, comm_defect: 0, room_tower: build_fractal_room_tower_with_fn(&add_fn, &cf), oracle: None,
        };
        let wide = apply_move(&base, RoomMove::TileWidth(16), IsaId::SbpfV2, &feat).unwrap();
        assert!(wide.color.get(ColorAxis::RegPressure) > base.color.get(ColorAxis::RegPressure) + 32);
    }

    #[test]
    fn live_z3_contracts_and_1byte_agx_tamper_knockout() {
        let add_fn = mk_binop("z3_add", false);
        for isa in [IsaId::X86_64Avx2, IsaId::Arm64Neon, IsaId::Wasm32Simd128, IsaId::AppleAgxG14x] {
            let r = run_vacuum_simd_search(&add_fn, isa, true).unwrap();
            check_nd(&r);
            assert!(r.oracle_certified_count > 0, "add on {} uncertified", isa.as_str());
            assert!(r.frontier[0].oracle.as_ref().unwrap().z3_unsat);
            assert_eq!(r.frontier[0].color.get(ColorAxis::ProofGap), 0);
        }
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let nd_path = root.join("rattle/nd_contract.rt");
        let gpu_path = root.join("rattle/gpu_contract.rt");
        let nd = audit_rattle_simd_opt_path(&nd_path, &[IsaId::X86_64Avx2], true).unwrap();
        assert!(!nd.is_empty());
        for r in &nd {
            check_nd(r);
            assert!(r.frontier[0].oracle.as_ref().unwrap().z3_unsat, "{} x86", r.fn_name);
            assert_eq!(r.frontier[0].color.get(ColorAxis::ProofGap), 0);
        }
        let gpu = audit_rattle_simd_opt_path(&gpu_path, &[IsaId::AppleAgxG14x], true).unwrap();
        assert!(!gpu.is_empty());
        for r in &gpu {
            check_nd(r);
            assert!(r.oracle_certified_count > 0, "{} agx uncertified", r.fn_name);
        }
        let gw = audit_rattle_simd_opt_path(&gpu_path, &[IsaId::Wasm32Simd128], true).unwrap();
        let rms = gw.iter().find(|r| r.fn_name == "gpu_rmsnorm_step_f32").unwrap();
        assert!(!rms.frontier[0].oracle.as_ref().unwrap().certified);
        assert_eq!(rms.frontier[0].color.get(ColorAxis::ProofGap), UNCERTIFIED_PROOF_GAP);
        assert_ne!(nd[0].frontier[0].color.get(ColorAxis::ProofGap), rms.frontier[0].color.get(ColorAxis::ProofGap));

        // 1-byte AGX machine-code mutation must flip live Z3 UNSAT -> Err.
        let st = stage_rattle_source_in(&gpu_path, &default_rattle_stage_dir()).unwrap();
        let gmod = parse_rust_module(&fs::read_to_string(&st.staged_path).unwrap()).unwrap();
        let rfn = gmod.functions.iter().find(|f| f.name == "gpu_rmsnorm_step_f32").unwrap();
        let mut art = compile_grid_rvsdg_to_agx_g14x(rfn).unwrap();
        let raw = fs::read(&gpu_path).unwrap();
        let ok = verify_agx_grid_full(rfn, &art, &raw, AGX_GRID_DEFAULT_SEED, true).unwrap();
        assert!(ok.z3_icf && !art.agx_code.is_empty());
        art.agx_code[0] ^= 0xFF;
        let bad = verify_agx_grid_full(rfn, &art, &raw, AGX_GRID_DEFAULT_SEED, true);
        assert_ne!(ok.z3_icf, bad.is_ok(), "1-byte AGX tamper must fail live Z3 oracle");
    }

    #[test]
    fn format_reports_ascii_and_json_fields() {
        let f = mk_binop("fmt_add", false);
        let rep = run_vacuum_simd_search(&f, IsaId::Wasm32Simd128, false).unwrap();
        let (t, j) = (format_vacuum_reports(&[rep.clone()], false), format_vacuum_reports(&[rep], true));
        assert!(t.is_ascii() && j.is_ascii());
        for k in ["fmt_add", "wasm32-simd128", "iso_dim", "comm_defect", "baseline_color", "best_pareto_color", "frontier_len", "pruned", "z3_certified", "proof_tier", "eq_signature", "basin_ball_ok", "strang_8_7", "collapse_brake", "ball_worst_l1", "top_word", "hodge_repulsions"] {
            assert!(t.contains(k) && j.contains(k), "missing {k}");
        }
        assert!(RvsdgModule::single(f).validate().is_ok());
    }
}
