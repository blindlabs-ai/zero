//! Fallin-style `{Unknown, Node(NodeId), Conflicted}` linear-time symbolic RA verifier.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    ArchProfile, DangerSignal, Function, NodeId, Op, ParallelMove, PhysReg, RegClass, RegMap,
    RegionId, RegionKind,
};
use crate::opt::ir_util::collect_region_outer_used_sparse;

use super::abi::classify_buf_len_liveness;
use super::spill_sets::verify_spill_sets_disjoint;
use super::theta_moves::{CycleBreakPlan, CycleMoveStep};

const X86_SYSV_FRAME_PTR_GPR: u8 = 9;

/// Abstract value-identity lattice mirroring Fallin's `regalloc2` checker.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SymVal {
    Unknown,
    Node(NodeId),
    Conflicted,
}

impl SymVal {
    /// Lattice join across merging control-flow edges.
    #[must_use]
    pub const fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Node(a), Self::Node(b)) if a == b => Self::Node(a),
            (Self::Conflicted, _) | (_, Self::Conflicted) => Self::Conflicted,
            (Self::Unknown, _) | (_, Self::Unknown) => Self::Unknown,
            _ => Self::Conflicted,
        }
    }
}

#[derive(Clone)]
struct SymState {
    gprs: [SymVal; 32],
    vecs: [SymVal; 32],
    slots: Vec<SymVal>,
    scratch_slots: BTreeMap<u16, SymVal>,
}

impl SymState {
    fn new(num_slots: usize) -> Self {
        Self {
            gprs: [SymVal::Unknown; 32],
            vecs: [SymVal::Unknown; 32],
            slots: vec![SymVal::Unknown; num_slots],
            scratch_slots: BTreeMap::new(),
        }
    }

    #[inline]
    fn reg(&self, r: PhysReg) -> SymVal {
        let bank = if r.class == RegClass::Gpr {
            &self.gprs
        } else {
            &self.vecs
        };
        bank.get(usize::from(r.index))
            .copied()
            .unwrap_or(SymVal::Conflicted)
    }

    #[inline]
    fn set_reg(&mut self, r: PhysReg, val: SymVal) {
        let bank = if r.class == RegClass::Gpr {
            &mut self.gprs
        } else {
            &mut self.vecs
        };
        if let Some(slot) = bank.get_mut(usize::from(r.index)) {
            *slot = val;
        }
    }

    #[inline]
    fn slot(&self, s: u16) -> SymVal {
        self.slots
            .get(usize::from(s))
            .copied()
            .unwrap_or(SymVal::Conflicted)
    }

    #[inline]
    fn set_slot(&mut self, s: u16, val: SymVal) {
        if let Some(entry) = self.slots.get_mut(usize::from(s)) {
            *entry = val;
        }
    }

    fn join_with(&mut self, other: &Self) {
        for (a, &b) in self.gprs.iter_mut().zip(&other.gprs) {
            *a = a.join(b);
        }
        for (a, &b) in self.vecs.iter_mut().zip(&other.vecs) {
            *a = a.join(b);
        }
        for (a, &b) in self.slots.iter_mut().zip(&other.slots) {
            *a = a.join(b);
        }
    }
}

fn sym_err(node: NodeId, detail: impl Into<String>) -> DangerSignal {
    DangerSignal::TcbRefinementFailure {
        node,
        detail: detail.into(),
    }
}

fn check_reg_budget(profile: ArchProfile, reg: PhysReg, node: NodeId) -> Result<(), DangerSignal> {
    let b = profile.budget();
    let max = match reg.class {
        RegClass::Gpr => b.max_gprs,
        RegClass::Vec => b.max_vecs,
    };
    if usize::from(reg.index) >= max {
        return Err(sym_err(
            node,
            format!("register {reg:?} exceeds budget {max}"),
        ));
    }
    Ok(())
}

fn apply_parallel_reg_moves(
    state: &mut SymState,
    dsts: &[(PhysReg, SymVal)],
) -> Result<(), DangerSignal> {
    let mut seen: BTreeMap<PhysReg, SymVal> = BTreeMap::new();
    for &(dst, val) in dsts {
        if let Some(&prev) = seen.get(&dst)
            && prev != val
        {
            state.set_reg(dst, SymVal::Conflicted);
            return Err(sym_err(0, format!("conflicting parallel write to {dst:?}")));
        }
        seen.insert(dst, val);
    }
    for (dst, val) in seen {
        state.set_reg(dst, val);
    }
    Ok(())
}

fn execute_cycle_steps(
    state: &mut SymState,
    steps: &[CycleMoveStep],
    forbid_dsts: &BTreeSet<PhysReg>,
    node_ref: NodeId,
) -> Result<(), DangerSignal> {
    for &step in steps {
        match step {
            CycleMoveStep::Reg(ParallelMove { dst, src }) => {
                if forbid_dsts.contains(&dst) && dst != src {
                    return Err(sym_err(
                        node_ref,
                        format!("cycle move clobbers protected register {dst:?}"),
                    ));
                }
                let val = state.reg(src);
                if matches!(val, SymVal::Unknown | SymVal::Conflicted) && dst != src {
                    return Err(sym_err(
                        node_ref,
                        format!("cycle move reads invalid value {val:?} from {src:?}"),
                    ));
                }
                state.set_reg(dst, val);
            }
            CycleMoveStep::SaveToScratch { src, slot } => {
                let val = state.reg(src);
                if matches!(val, SymVal::Unknown | SymVal::Conflicted) {
                    return Err(sym_err(
                        node_ref,
                        format!("SaveToScratch reads invalid value {val:?} from {src:?}"),
                    ));
                }
                state.scratch_slots.insert(slot, val);
            }
            CycleMoveStep::RestoreFromScratch { dst, slot } => {
                if forbid_dsts.contains(&dst) {
                    return Err(sym_err(
                        node_ref,
                        format!("RestoreFromScratch clobbers protected register {dst:?}"),
                    ));
                }
                let val = state
                    .scratch_slots
                    .get(&slot)
                    .copied()
                    .unwrap_or(SymVal::Unknown);
                if matches!(val, SymVal::Unknown | SymVal::Conflicted) {
                    return Err(sym_err(
                        node_ref,
                        format!("RestoreFromScratch slot {slot} uninitialized"),
                    ));
                }
                state.set_reg(dst, val);
            }
            CycleMoveStep::VictimSwap { a, b } => {
                if (forbid_dsts.contains(&a) || forbid_dsts.contains(&b)) && a != b {
                    return Err(sym_err(
                        node_ref,
                        format!("VictimSwap clobbers protected register {a:?}/{b:?}"),
                    ));
                }
                let va = state.reg(a);
                let vb = state.reg(b);
                if matches!(va, SymVal::Unknown | SymVal::Conflicted)
                    || matches!(vb, SymVal::Unknown | SymVal::Conflicted)
                {
                    return Err(sym_err(
                        node_ref,
                        format!("VictimSwap invalid state {va:?}/{vb:?}"),
                    ));
                }
                state.set_reg(a, vb);
                state.set_reg(b, va);
            }
        }
    }
    Ok(())
}

/// Verifies a standalone [`CycleBreakPlan`] against parallel `(dst, src)` move pairs.
pub fn verify_cycle_break_plan(
    pairs: &[(PhysReg, PhysReg)],
    plan: &CycleBreakPlan,
) -> Result<(), DangerSignal> {
    let mut dst_seen: BTreeMap<PhysReg, PhysReg> = BTreeMap::new();
    for &(dst, src) in pairs {
        if let Some(&prev) = dst_seen.get(&dst)
            && prev != src
        {
            return Err(sym_err(
                plan.region,
                format!("conflicting sources {prev:?} and {src:?} for {dst:?}"),
            ));
        }
        dst_seen.insert(dst, src);
    }
    let mut init = SymState::new(0);
    for i in 0..32u8 {
        init.set_reg(PhysReg::gpr(i), SymVal::Node(usize::from(i) + 1));
        init.set_reg(PhysReg::vec(i), SymVal::Node(usize::from(i) + 33));
    }
    let mut after = init.clone();
    let forbid = BTreeSet::new();
    execute_cycle_steps(&mut after, &plan.steps, &forbid, plan.region)?;
    for (&dst, &src) in &dst_seen {
        if after.reg(dst) != init.reg(src) {
            return Err(sym_err(
                plan.region,
                format!("cycle break mismatch on {dst:?} <- {src:?}"),
            ));
        }
    }
    for r in (0..32u8)
        .map(PhysReg::gpr)
        .chain((0..32u8).map(PhysReg::vec))
    {
        if !dst_seen.contains_key(&r) && plan.scratch_gpr != Some(r) && after.reg(r) != init.reg(r)
        {
            return Err(sym_err(
                plan.region,
                format!("cycle break clobbered live register {r:?}"),
            ));
        }
    }
    Ok(())
}

struct CheckCtx<'a> {
    func: &'a Function,
    reg_map: &'a RegMap,
    outer_memo: &'a [Vec<NodeId>],
    imm_len_regs: &'a BTreeSet<PhysReg>,
    buf_regs_set: &'a BTreeSet<PhysReg>,
    plans_by_region: &'a BTreeMap<RegionId, &'a CycleBreakPlan>,
    theta_regions: &'a [bool],
    post_uses: &'a [BTreeSet<NodeId>],
}

fn is_remat_const_like(func: &Function, nid: NodeId) -> bool {
    matches!(
        func.nodes[nid].op,
        Op::ConstInt(_) | Op::ConstF32(_) | Op::BufPtr(_) | Op::SliceLen(_) | Op::Cast { .. }
    )
}

fn read_node_sym(
    ctx: &CheckCtx<'_>,
    state: &SymState,
    nid: NodeId,
) -> Result<SymVal, DangerSignal> {
    let node = &ctx.func.nodes[nid];
    if node.ty.is_mem_token() {
        return Ok(SymVal::Node(nid));
    }
    if let Some(&reg) = ctx.reg_map.assignments.get(&nid) {
        let got = state.reg(reg);
        if got != SymVal::Node(nid) {
            return Err(sym_err(
                nid,
                format!("register {reg:?} holds {got:?}, expected Node({nid})"),
            ));
        }
        return Ok(got);
    }
    if let Some(&slot) = ctx.reg_map.stack_slots.get(&nid) {
        let got = state.slot(slot);
        if got != SymVal::Node(nid) {
            return Err(sym_err(
                nid,
                format!("stack slot {slot} holds {got:?}, expected Node({nid})"),
            ));
        }
        return Ok(got);
    }
    if ctx.reg_map.hoisted_consts.iter().any(|&(h, _, _)| h == nid) {
        return Ok(SymVal::Node(nid));
    }
    if is_remat_const_like(ctx.func, nid) {
        return Ok(SymVal::Node(nid));
    }
    Err(sym_err(
        nid,
        "operand has neither physical register nor spill slot",
    ))
}

fn write_node_sym(ctx: &CheckCtx<'_>, state: &mut SymState, nid: NodeId) {
    if let Some(&reg) = ctx.reg_map.assignments.get(&nid) {
        state.set_reg(reg, SymVal::Node(nid));
    } else if let Some(&slot) = ctx.reg_map.stack_slots.get(&nid) {
        state.set_slot(slot, SymVal::Node(nid));
    }
}

fn compute_live_after_nodes(func: &Function, outer_memo: &[Vec<NodeId>]) -> Vec<BTreeSet<NodeId>> {
    let mut after = vec![BTreeSet::new(); func.nodes.len()];
    let mut ops = Vec::new();
    for reg in &func.regions {
        let mut live: BTreeSet<NodeId> = reg.results.iter().copied().collect();
        for &nid in reg.nodes.iter().rev() {
            after[nid] = live.clone();
            live.remove(&nid);
            let child_regs: &[RegionId] = match &func.nodes[nid].op {
                Op::Gamma { branches, .. } => branches,
                Op::Theta { body, .. } => std::slice::from_ref(body),
                _ => &[],
            };
            for &cr in child_regs {
                for &u in &outer_memo[cr] {
                    live.insert(u);
                }
            }
            ops.clear();
            func.nodes[nid].op.operands(&mut ops);
            for &op_id in &ops {
                live.insert(op_id);
            }
        }
    }
    after
}

fn check_theta_node(
    ctx: &CheckCtx<'_>,
    state: &mut SymState,
    theta_nid: NodeId,
    inputs: &[NodeId],
    body: RegionId,
) -> Result<(), DangerSignal> {
    let body_reg = &ctx.func.regions[body];
    let mut entry_moves: Vec<(PhysReg, SymVal)> = Vec::new();
    for (slot, &arg_id) in body_reg.arguments.iter().enumerate() {
        if ctx.func.nodes[arg_id].ty.is_mem_token() {
            continue;
        }
        let in_id = inputs[slot];
        let _ = read_node_sym(ctx, state, in_id)?;
        if let Some(&dst) = ctx.reg_map.assignments.get(&arg_id) {
            entry_moves.push((dst, SymVal::Node(arg_id)));
        }
    }
    let mut loop_state = state.clone();
    apply_parallel_reg_moves(&mut loop_state, &entry_moves)?;

    verify_region_sym(ctx, body, &mut loop_state)?;

    if let Some(&pred_id) = body_reg.results.first() {
        let _ = read_node_sym(ctx, &loop_state, pred_id)?;
    }

    let mut pairs: Vec<(PhysReg, PhysReg)> = Vec::new();
    for (slot, &arg_id) in body_reg.arguments.iter().enumerate() {
        if ctx.func.nodes[arg_id].ty.is_mem_token() {
            continue;
        }
        let Some(&res_id) = body_reg.results.get(slot + 1) else {
            continue;
        };
        let src_reg = match ctx.func.nodes[res_id].op {
            Op::BufPtr(b) => ctx.reg_map.buf_regs.get(&b).copied(),
            Op::SliceLen(b) => ctx
                .reg_map
                .buf_len_regs
                .get(&b)
                .or_else(|| ctx.reg_map.assignments.get(&res_id))
                .copied(),
            _ => ctx.reg_map.assignments.get(&res_id).copied(),
        };
        if let (Some(&dst), Some(src)) = (ctx.reg_map.assignments.get(&arg_id), src_reg)
            && dst != src
        {
            pairs.push((dst, src));
        }
    }

    let mut forbid = ctx.buf_regs_set.clone();
    for &r in ctx.imm_len_regs {
        forbid.insert(r);
    }
    for &u in &ctx.post_uses[theta_nid] {
        if u != theta_nid
            && !matches!(ctx.func.nodes[u].op, Op::Project { owner, .. } if owner == theta_nid)
            && let Some(&r) = ctx.reg_map.assignments.get(&u)
        {
            forbid.insert(r);
        }
    }
    for &u in &ctx.outer_memo[body] {
        if let Some(&r) = ctx.reg_map.assignments.get(&u) {
            forbid.insert(r);
        }
    }

    let owned_steps;
    let steps: Option<&[CycleMoveStep]> = if let Some(plan) = ctx.plans_by_region.get(&body) {
        verify_cycle_break_plan(&pairs, plan)?;
        Some(&plan.steps)
    } else if let Some(moves) = ctx.reg_map.loop_back_edges.get(&body) {
        owned_steps = moves
            .iter()
            .copied()
            .map(CycleMoveStep::Reg)
            .collect::<Vec<_>>();
        Some(&owned_steps)
    } else if !pairs.is_empty() {
        return Err(sym_err(
            theta_nid,
            "missing loop_back_edges for non-trivial Theta permutation",
        ));
    } else {
        None
    };
    if let Some(steps) = steps {
        let mut back_state = loop_state.clone();
        execute_cycle_steps(&mut back_state, steps, &forbid, theta_nid)?;
        for &(dst, src) in &pairs {
            if back_state.reg(dst) != loop_state.reg(src) {
                return Err(sym_err(
                    theta_nid,
                    format!("Theta back-edge mismatch on {dst:?} <- {src:?}"),
                ));
            }
        }
    }

    *state = loop_state;
    Ok(())
}

fn verify_region_sym(
    ctx: &CheckCtx<'_>,
    region_id: RegionId,
    state: &mut SymState,
) -> Result<(), DangerSignal> {
    let reg = &ctx.func.regions[region_id];
    let mut ops = Vec::new();
    for &nid in &reg.nodes {
        let node = &ctx.func.nodes[nid];
        match &node.op {
            Op::Gamma {
                pred,
                inputs,
                branches,
                ..
            } => {
                let _ = read_node_sym(ctx, state, *pred)?;
                let mut merged: Option<SymState> = None;
                for &br in branches {
                    let mut br_state = state.clone();
                    let br_reg = &ctx.func.regions[br];
                    let mut entry_moves = Vec::new();
                    for (slot, &arg_id) in br_reg.arguments.iter().enumerate() {
                        if ctx.func.nodes[arg_id].ty.is_mem_token() {
                            continue;
                        }
                        let _ = read_node_sym(ctx, state, inputs[slot])?;
                        if let Some(&dst) = ctx.reg_map.assignments.get(&arg_id) {
                            entry_moves.push((dst, SymVal::Node(arg_id)));
                        }
                    }
                    apply_parallel_reg_moves(&mut br_state, &entry_moves)?;
                    verify_region_sym(ctx, br, &mut br_state)?;
                    for &res_id in &br_reg.results {
                        let _ = read_node_sym(ctx, &br_state, res_id)?;
                    }
                    match &mut merged {
                        Some(acc) => acc.join_with(&br_state),
                        None => merged = Some(br_state),
                    }
                }
                if let Some(m) = merged {
                    *state = m;
                }
            }
            Op::Theta { inputs, body, .. } => {
                check_theta_node(ctx, state, nid, inputs, *body)?;
            }
            Op::Project { .. } => {
                write_node_sym(ctx, state, nid);
            }
            _ => {
                ops.clear();
                node.op.operands(&mut ops);
                for &op_id in &ops {
                    let _ = read_node_sym(ctx, state, op_id)?;
                }
                if ctx.theta_regions[region_id] && ctx.reg_map.stack_slots.contains_key(&nid) {
                    return Err(sym_err(nid, "hot spill inside Theta region"));
                }
                write_node_sym(ctx, state, nid);
            }
        }
    }
    for &res_id in &reg.results {
        let _ = read_node_sym(ctx, state, res_id)?;
    }
    Ok(())
}

fn check_static_reg_map_invariants(
    func: &Function,
    reg_map: &RegMap,
    theta_regions: &[bool],
) -> Result<(BTreeSet<PhysReg>, BTreeSet<PhysReg>), DangerSignal> {
    let profile = reg_map.profile;
    let budget = profile.budget();
    if reg_map.hot_spills > 0
        || reg_map.spills != reg_map.stack_slots.len()
        || reg_map.peak_gprs > budget.max_gprs
        || reg_map.peak_vecs > budget.max_vecs
    {
        return Err(DangerSignal::RegisterSpill {
            profile,
            peak_gprs: reg_map.peak_gprs,
            max_gprs: budget.max_gprs,
            peak_vecs: reg_map.peak_vecs,
            max_vecs: budget.max_vecs,
        });
    }
    if (!reg_map.stack_slots.is_empty() || reg_map.frame_bytes > 0)
        && (reg_map.frame_bytes == 0 || !reg_map.frame_bytes.is_multiple_of(16))
    {
        return Err(sym_err(0, "frame_bytes must be non-zero multiple of 16"));
    }
    for (&nid, &slot) in &reg_map.stack_slots {
        let end = u32::from(slot) * 8 + 8;
        if end > reg_map.frame_bytes {
            return Err(sym_err(
                nid,
                format!(
                    "spill slot {slot} exceeds frame_bytes {}",
                    reg_map.frame_bytes
                ),
            ));
        }
        if func
            .nodes
            .get(nid)
            .is_some_and(|n| theta_regions.get(n.region).copied().unwrap_or(false))
        {
            return Err(sym_err(nid, "hot spill inside ThetaBody forbidden"));
        }
    }
    let cs_set: BTreeSet<PhysReg> = reg_map.callee_saved.iter().copied().collect();
    for (&nid, &reg) in &reg_map.assignments {
        check_reg_budget(profile, reg, nid)?;
        if profile.is_callee_saved(reg) && !cs_set.contains(&reg) {
            return Err(sym_err(nid, format!("unsaved callee-saved reg {reg:?}")));
        }
    }
    let mut buf_regs_set = BTreeSet::new();
    for (&buf, &reg) in &reg_map.buf_regs {
        check_reg_budget(profile, reg, usize::from(buf))?;
        if !buf_regs_set.insert(reg) {
            return Err(sym_err(usize::from(buf), "duplicate buf_regs register"));
        }
    }
    let (imm_bufs, _) = classify_buf_len_liveness(func);
    let mut imm_len_regs = BTreeSet::new();
    for (&buf, &reg) in &reg_map.buf_len_regs {
        check_reg_budget(profile, reg, usize::from(buf))?;
        if buf_regs_set.contains(&reg) {
            return Err(sym_err(usize::from(buf), "buf_len_regs aliases buf_regs"));
        }
        if imm_bufs.contains(&buf) {
            imm_len_regs.insert(reg);
        }
    }
    let has_stack_args = matches!(profile, ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512)
        && func.params.len() > 6;
    for moves in reg_map.loop_back_edges.values() {
        for mv in moves {
            check_reg_budget(profile, mv.dst, 0)?;
            check_reg_budget(profile, mv.src, 0)?;
            if has_stack_args
                && (mv.dst == PhysReg::gpr(X86_SYSV_FRAME_PTR_GPR)
                    || mv.src == PhysReg::gpr(X86_SYSV_FRAME_PTR_GPR))
            {
                return Err(sym_err(0, "Theta back-edge touches frame pointer"));
            }
        }
    }
    Ok((buf_regs_set, imm_len_regs))
}

fn compute_theta_region_mask(func: &Function) -> Vec<bool> {
    (0..func.regions.len())
        .map(|rid| {
            let mut cur = Some(rid);
            while let Some(r) = cur {
                if matches!(func.regions[r].kind, RegionKind::ThetaBody { .. }) {
                    return true;
                }
                cur = func.regions[r].parent;
            }
            false
        })
        .collect()
}

/// Verifies `reg_map` against `func` using Fallin's `{Unknown, Node(NodeId), Conflicted}`
/// symbolic abstract interpreter, plus explicit [`CycleBreakPlan`]s when present.
pub fn verify_reg_map_symbolic_with_plans(
    func: &Function,
    reg_map: &RegMap,
    plans: &[CycleBreakPlan],
) -> Result<(), DangerSignal> {
    func.validate()?;
    let theta_regions = compute_theta_region_mask(func);
    let (buf_regs_set, imm_len_regs) =
        check_static_reg_map_invariants(func, reg_map, &theta_regions)?;
    verify_spill_sets_disjoint(func, &reg_map.stack_slots)?;

    let outer_memo = collect_region_outer_used_sparse(func, false, None);
    let post_uses = compute_live_after_nodes(func, &outer_memo);
    let plans_by_region: BTreeMap<RegionId, &CycleBreakPlan> =
        plans.iter().map(|p| (p.region, p)).collect();

    let num_slots = usize::try_from(reg_map.frame_bytes / 8).unwrap_or(0);
    let mut state = SymState::new(num_slots);
    for &arg_id in &func.regions[func.root_region].arguments {
        if let Some(&reg) = reg_map.assignments.get(&arg_id) {
            state.set_reg(reg, SymVal::Node(arg_id));
        }
    }
    for &(nid, _, reg) in &reg_map.hoisted_consts {
        state.set_reg(reg, SymVal::Node(nid));
    }

    let ctx = CheckCtx {
        func,
        reg_map,
        outer_memo: &outer_memo,
        imm_len_regs: &imm_len_regs,
        buf_regs_set: &buf_regs_set,
        plans_by_region: &plans_by_region,
        theta_regions: &theta_regions,
        post_uses: &post_uses,
    };
    verify_region_sym(&ctx, func.root_region, &mut state)
}

/// Verifies `reg_map` against `func` using Fallin's `{Unknown, Node(NodeId), Conflicted}`
/// symbolic abstract interpreter.
pub fn verify_reg_map_symbolic(func: &Function, reg_map: &RegMap) -> Result<(), DangerSignal> {
    verify_reg_map_symbolic_with_plans(func, reg_map, &[])
}
