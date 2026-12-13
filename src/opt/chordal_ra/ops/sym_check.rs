//! Fallin-style `{Unknown, Node(NodeId), Conflicted}` linear-time symbolic RA verifier.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    ArchProfile, DangerSignal, Function, NodeId, Op, ParallelMove, PhysReg, RegClass, RegMap,
    RegionId, RegionKind,
};
use crate::opt::ir_util::collect_region_outer_used_sparse;

use super::abi::{classify_buf_len_liveness, node_reg_class};
use super::spill_sets::verify_spill_sets_disjoint;
use super::theta_moves::{CycleBreakPlan, CycleBreakTier, CycleMoveStep};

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

fn check_cycle_plan_tier(
    pairs: &[(PhysReg, PhysReg)],
    dst_seen: &BTreeMap<PhysReg, PhysReg>,
    plan: &CycleBreakPlan,
) -> Result<(), DangerSignal> {
    match plan.tier {
        CycleBreakTier::FreeGpr => {
            if plan.scratch_slot.is_some() || plan.victim_reg.is_some() {
                return Err(sym_err(
                    plan.region,
                    "FreeGpr plan must not set scratch_slot or victim_reg",
                ));
            }
            if let Some(sg) = plan.scratch_gpr {
                if sg.class != RegClass::Gpr
                    || sg.index >= 32
                    || dst_seen.contains_key(&sg)
                    || pairs.iter().any(|&(_, s)| s == sg)
                {
                    return Err(sym_err(
                        plan.region,
                        format!("invalid FreeGpr scratch_gpr {sg:?}"),
                    ));
                }
            }
            if plan
                .steps
                .iter()
                .any(|s| !matches!(s, CycleMoveStep::Reg(_)))
            {
                return Err(sym_err(
                    plan.region,
                    "FreeGpr plan contains non-Reg cycle step",
                ));
            }
        }
        CycleBreakTier::StackScratch => {
            let Some(expected_slot) = plan.scratch_slot else {
                return Err(sym_err(
                    plan.region,
                    "StackScratch plan missing scratch_slot",
                ));
            };
            if plan.scratch_gpr.is_some() || plan.victim_reg.is_some() {
                return Err(sym_err(
                    plan.region,
                    "StackScratch plan must not set scratch_gpr or victim_reg",
                ));
            }
            for &step in &plan.steps {
                match step {
                    CycleMoveStep::SaveToScratch { slot, .. }
                    | CycleMoveStep::RestoreFromScratch { slot, .. }
                        if slot != expected_slot =>
                    {
                        return Err(sym_err(
                            plan.region,
                            format!(
                                "StackScratch step slot {slot} != plan.scratch_slot {expected_slot}"
                            ),
                        ));
                    }
                    CycleMoveStep::VictimSwap { .. } => {
                        return Err(sym_err(
                            plan.region,
                            "StackScratch plan contains VictimSwap step",
                        ));
                    }
                    _ => {}
                }
            }
        }
        CycleBreakTier::Victim => {
            if plan.scratch_gpr.is_some() || plan.scratch_slot.is_some() {
                return Err(sym_err(
                    plan.region,
                    "Victim plan must not set scratch_gpr or scratch_slot",
                ));
            }
            if let Some(v) = plan.victim_reg
                && v.index >= 32
            {
                return Err(sym_err(plan.region, format!("invalid victim_reg {v:?}")));
            }
            if plan.steps.iter().any(|s| {
                matches!(
                    s,
                    CycleMoveStep::SaveToScratch { .. } | CycleMoveStep::RestoreFromScratch { .. }
                )
            }) {
                return Err(sym_err(
                    plan.region,
                    "Victim plan contains StackScratch step",
                ));
            }
        }
    }
    Ok(())
}

fn execute_cycle_steps(
    state: &mut SymState,
    steps: &[CycleMoveStep],
    forbid_dsts: &BTreeSet<PhysReg>,
    cold_slots: Option<&BTreeSet<u16>>,
    node_ref: NodeId,
) -> Result<(), DangerSignal> {
    for &step in steps {
        match step {
            CycleMoveStep::Reg(ParallelMove { dst, src }) => {
                if dst.class != src.class || dst.index >= 32 || src.index >= 32 {
                    return Err(sym_err(
                        node_ref,
                        format!("invalid cycle move {dst:?} <- {src:?}"),
                    ));
                }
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
                if src.index >= 32 {
                    return Err(sym_err(
                        node_ref,
                        format!("SaveToScratch invalid register {src:?}"),
                    ));
                }
                if let Some(cold) = cold_slots
                    && (usize::from(slot) >= state.slots.len() || cold.contains(&slot))
                {
                    return Err(sym_err(
                        node_ref,
                        format!("SaveToScratch slot {slot} out of frame_bytes bounds or occupied"),
                    ));
                }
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
                if dst.index >= 32 {
                    return Err(sym_err(
                        node_ref,
                        format!("RestoreFromScratch invalid register {dst:?}"),
                    ));
                }
                if let Some(cold) = cold_slots
                    && (usize::from(slot) >= state.slots.len() || cold.contains(&slot))
                {
                    return Err(sym_err(
                        node_ref,
                        format!(
                            "RestoreFromScratch slot {slot} out of frame_bytes bounds or occupied"
                        ),
                    ));
                }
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
                if a == b || a.class != b.class || a.index >= 32 || b.index >= 32 {
                    return Err(sym_err(
                        node_ref,
                        format!("VictimSwap requires distinct same-class registers {a:?}/{b:?}"),
                    ));
                }
                if forbid_dsts.contains(&a) || forbid_dsts.contains(&b) {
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
        if dst.class != src.class || dst.index >= 32 || src.index >= 32 {
            return Err(sym_err(
                plan.region,
                format!("invalid parallel move pair {dst:?} <- {src:?}"),
            ));
        }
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
    check_cycle_plan_tier(pairs, &dst_seen, plan)?;
    let mut init = SymState::new(0);
    for i in 0..32u8 {
        init.set_reg(PhysReg::gpr(i), SymVal::Node(usize::from(i) + 1));
        init.set_reg(PhysReg::vec(i), SymVal::Node(usize::from(i) + 33));
    }
    let mut after = init.clone();
    let forbid = BTreeSet::new();
    execute_cycle_steps(&mut after, &plan.steps, &forbid, None, plan.region)?;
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
    cold_slots: BTreeSet<u16>,
    cs_set: BTreeSet<PhysReg>,
    has_stack_args: bool,
    plans_by_region: &'a BTreeMap<RegionId, Vec<&'a CycleBreakPlan>>,
    theta_regions: &'a [bool],
    post_uses: &'a [BTreeSet<NodeId>],
}

fn is_remat_const_like(func: &Function, nid: NodeId) -> bool {
    matches!(
        func.nodes[nid].op,
        Op::ConstInt(_)
            | Op::ConstF32(_)
            | Op::ConstF64(_)
            | Op::BufPtr(_)
            | Op::SliceLen(_)
            | Op::Cast { .. }
    )
}

fn read_node_sym(
    ctx: &CheckCtx<'_>,
    state: &SymState,
    nid: NodeId,
    in_theta: bool,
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
        if in_theta {
            return Err(sym_err(nid, "hot spill read inside ThetaBody forbidden"));
        }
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

fn plan_reg_class(plan: &CycleBreakPlan) -> RegClass {
    if let Some(sg) = plan.scratch_gpr {
        return sg.class;
    }
    if let Some(vr) = plan.victim_reg {
        return vr.class;
    }
    for &step in &plan.steps {
        match step {
            CycleMoveStep::Reg(mv) => return mv.dst.class,
            CycleMoveStep::SaveToScratch { src, .. } => return src.class,
            CycleMoveStep::RestoreFromScratch { dst, .. } => return dst.class,
            CycleMoveStep::VictimSwap { a, .. } => return a.class,
        }
    }
    RegClass::Gpr
}

fn check_cycle_step_regs_and_cs(
    ctx: &CheckCtx<'_>,
    plan: &CycleBreakPlan,
    forbid: &BTreeSet<PhysReg>,
    theta_nid: NodeId,
) -> Result<(), DangerSignal> {
    let profile = ctx.reg_map.profile;
    if let Some(sg) = plan.scratch_gpr {
        check_reg_budget(profile, sg, theta_nid)?;
        if forbid.contains(&sg) {
            return Err(sym_err(
                theta_nid,
                format!("CycleBreakPlan scratch_gpr {sg:?} aliases protected register"),
            ));
        }
    }
    for &step in &plan.steps {
        let (written, touched) = match step {
            CycleMoveStep::Reg(ParallelMove { dst, src }) => (vec![dst], vec![dst, src]),
            CycleMoveStep::SaveToScratch { src, .. } => (Vec::new(), vec![src]),
            CycleMoveStep::RestoreFromScratch { dst, .. } => (vec![dst], vec![dst]),
            CycleMoveStep::VictimSwap { a, b } => (vec![a, b], vec![a, b]),
        };
        for r in touched {
            check_reg_budget(profile, r, theta_nid)?;
        }
        for w in written {
            if profile.is_callee_saved(w) && !ctx.cs_set.contains(&w) {
                return Err(sym_err(
                    theta_nid,
                    format!("CycleBreakPlan writes unsaved callee-saved {w:?}"),
                ));
            }
        }
    }
    Ok(())
}

fn check_theta_node(
    ctx: &CheckCtx<'_>,
    state: &mut SymState,
    theta_nid: NodeId,
    inputs: &[NodeId],
    body: RegionId,
    parent_in_theta: bool,
) -> Result<(), DangerSignal> {
    let body_reg = &ctx.func.regions[body];
    if inputs.len() != body_reg.arguments.len()
        || body_reg.results.len() != body_reg.arguments.len() + 1
    {
        return Err(sym_err(
            theta_nid,
            "malformed Theta argument/result arity or split range",
        ));
    }
    let mut entry_moves: Vec<(PhysReg, SymVal)> = Vec::new();
    for (slot, &arg_id) in body_reg.arguments.iter().enumerate() {
        if ctx.reg_map.stack_slots.contains_key(&arg_id) {
            return Err(sym_err(arg_id, "ThetaBody argument cannot spill to stack"));
        }
        if ctx.func.nodes[arg_id].ty.is_mem_token() {
            continue;
        }
        let in_id = inputs[slot];
        let _ = read_node_sym(ctx, state, in_id, parent_in_theta)?;
        if let Some(&dst) = ctx.reg_map.assignments.get(&arg_id) {
            entry_moves.push((dst, SymVal::Node(arg_id)));
        }
    }
    let mut loop_state = state.clone();
    apply_parallel_reg_moves(&mut loop_state, &entry_moves)?;

    verify_region_sym(ctx, body, &mut loop_state)?;

    if let Some(&pred_id) = body_reg.results.first() {
        let _ = read_node_sym(ctx, &loop_state, pred_id, true)?;
    }

    let mut pairs: Vec<(PhysReg, PhysReg)> = Vec::new();
    let mut invariant_arg_regs: BTreeSet<PhysReg> = BTreeSet::new();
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
            _ => ctx
                .reg_map
                .hoisted_consts
                .iter()
                .find(|&&(h, _, _)| h == res_id)
                .map(|&(_, _, hr)| hr)
                .or_else(|| ctx.reg_map.assignments.get(&res_id).copied()),
        };
        if let (Some(&dst), Some(src)) = (ctx.reg_map.assignments.get(&arg_id), src_reg) {
            if dst != src {
                pairs.push((dst, src));
            } else if res_id == arg_id {
                invariant_arg_regs.insert(dst);
            }
        }
    }

    let mut forbid = ctx.buf_regs_set.clone();
    for &r in ctx.imm_len_regs {
        forbid.insert(r);
    }
    if ctx.has_stack_args {
        forbid.insert(PhysReg::gpr(X86_SYSV_FRAME_PTR_GPR));
    }
    for &(_, _, hr) in &ctx.reg_map.hoisted_consts {
        forbid.insert(hr);
    }
    for r in invariant_arg_regs {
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

    let mut back_state = loop_state.clone();
    let mut ran_steps = false;
    if let Some(plans) = ctx.plans_by_region.get(&body) {
        if plans.len() > 2 {
            return Err(sym_err(
                theta_nid,
                "too many CycleBreakPlans for single ThetaBody",
            ));
        }
        let gpr_pairs: Vec<(PhysReg, PhysReg)> = pairs
            .iter()
            .copied()
            .filter(|&(d, _)| d.class == RegClass::Gpr)
            .collect();
        let vec_pairs: Vec<(PhysReg, PhysReg)> = pairs
            .iter()
            .copied()
            .filter(|&(d, _)| d.class == RegClass::Vec)
            .collect();
        let mut seen_gpr = false;
        let mut seen_vec = false;
        for &plan in plans {
            let cls = plan_reg_class(plan);
            let class_pairs = if plans.len() == 1 && !gpr_pairs.is_empty() && !vec_pairs.is_empty()
            {
                &pairs
            } else if cls == RegClass::Gpr {
                if seen_gpr {
                    return Err(sym_err(theta_nid, "duplicate GPR CycleBreakPlan"));
                }
                seen_gpr = true;
                &gpr_pairs
            } else {
                if seen_vec {
                    return Err(sym_err(theta_nid, "duplicate Vec CycleBreakPlan"));
                }
                seen_vec = true;
                &vec_pairs
            };
            verify_cycle_break_plan(class_pairs, plan)?;
            check_cycle_step_regs_and_cs(ctx, plan, &forbid, theta_nid)?;
            execute_cycle_steps(
                &mut back_state,
                &plan.steps,
                &forbid,
                Some(&ctx.cold_slots),
                theta_nid,
            )?;
            ran_steps = true;
        }
    } else if let Some(moves) = ctx.reg_map.loop_back_edges.get(&body) {
        let owned_steps: Vec<CycleMoveStep> =
            moves.iter().copied().map(CycleMoveStep::Reg).collect();
        execute_cycle_steps(
            &mut back_state,
            &owned_steps,
            &forbid,
            Some(&ctx.cold_slots),
            theta_nid,
        )?;
        ran_steps = true;
    } else if !pairs.is_empty() {
        return Err(sym_err(
            theta_nid,
            "missing loop_back_edges for non-trivial Theta permutation",
        ));
    }
    if ran_steps {
        for &(dst, src) in &pairs {
            if back_state.reg(dst) != loop_state.reg(src) {
                return Err(sym_err(
                    theta_nid,
                    format!("Theta back-edge mismatch on {dst:?} <- {src:?}"),
                ));
            }
        }
        for &r in &forbid {
            if !pairs.iter().any(|&(dst, _)| dst == r) && back_state.reg(r) != loop_state.reg(r) {
                return Err(sym_err(
                    theta_nid,
                    format!("Theta back-edge clobbered protected register {r:?}"),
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
    let in_theta = ctx.theta_regions[region_id];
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
                let _ = read_node_sym(ctx, state, *pred, in_theta)?;
                let mut merged: Option<SymState> = None;
                for &br in branches {
                    let mut br_state = state.clone();
                    let br_reg = &ctx.func.regions[br];
                    if br_reg.arguments.len() != inputs.len() {
                        return Err(sym_err(nid, "malformed Gamma branch argument arity"));
                    }
                    let mut entry_moves = Vec::new();
                    for (slot, &arg_id) in br_reg.arguments.iter().enumerate() {
                        if ctx.func.nodes[arg_id].ty.is_mem_token() {
                            continue;
                        }
                        let _ = read_node_sym(ctx, state, inputs[slot], in_theta)?;
                        if let Some(&dst) = ctx.reg_map.assignments.get(&arg_id) {
                            entry_moves.push((dst, SymVal::Node(arg_id)));
                        }
                    }
                    apply_parallel_reg_moves(&mut br_state, &entry_moves)?;
                    verify_region_sym(ctx, br, &mut br_state)?;
                    for &res_id in &br_reg.results {
                        let _ = read_node_sym(ctx, &br_state, res_id, ctx.theta_regions[br])?;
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
                check_theta_node(ctx, state, nid, inputs, *body, in_theta)?;
            }
            Op::Project { .. } => {
                write_node_sym(ctx, state, nid);
            }
            _ => {
                ops.clear();
                node.op.operands(&mut ops);
                for &op_id in &ops {
                    let _ = read_node_sym(ctx, state, op_id, in_theta)?;
                }
                if in_theta && ctx.reg_map.stack_slots.contains_key(&nid) {
                    return Err(sym_err(nid, "hot spill inside Theta region"));
                }
                write_node_sym(ctx, state, nid);
            }
        }
    }
    for &res_id in &reg.results {
        let _ = read_node_sym(ctx, state, res_id, in_theta)?;
    }
    Ok(())
}

struct StaticInvariants {
    buf_regs_set: BTreeSet<PhysReg>,
    imm_len_regs: BTreeSet<PhysReg>,
    cs_set: BTreeSet<PhysReg>,
    has_stack_args: bool,
}

fn check_saved_reg(
    profile: ArchProfile,
    cs_set: &BTreeSet<PhysReg>,
    reg: PhysReg,
    node: NodeId,
    label: &str,
) -> Result<(), DangerSignal> {
    check_reg_budget(profile, reg, node)?;
    if profile.is_callee_saved(reg) && !cs_set.contains(&reg) {
        return Err(sym_err(
            node,
            format!("unsaved callee-saved {label} {reg:?}"),
        ));
    }
    Ok(())
}

fn check_static_reg_map_invariants(
    func: &Function,
    reg_map: &RegMap,
    theta_regions: &[bool],
) -> Result<StaticInvariants, DangerSignal> {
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
        let Some(node) = func.nodes.get(nid) else {
            return Err(sym_err(nid, "stack_slots out-of-bounds NodeId"));
        };
        if u32::from(slot) * 8 + 8 > reg_map.frame_bytes {
            return Err(sym_err(
                nid,
                format!("spill slot {slot} exceeds frame_bytes"),
            ));
        }
        if theta_regions.get(node.region).copied().unwrap_or(false) {
            return Err(sym_err(nid, "hot spill inside ThetaBody forbidden"));
        }
    }
    let mut cs_set = BTreeSet::new();
    for &r in &reg_map.callee_saved {
        check_reg_budget(profile, r, 0)?;
        if !profile.is_callee_saved(r) {
            return Err(sym_err(
                0,
                format!("non-callee-saved {r:?} in callee_saved"),
            ));
        }
        cs_set.insert(r);
    }
    for (&nid, &reg) in &reg_map.assignments {
        if nid >= func.nodes.len() {
            return Err(sym_err(nid, "assignments out-of-bounds NodeId"));
        }
        check_saved_reg(profile, &cs_set, reg, nid, "reg")?;
        if let Some(expected_cls) = node_reg_class(func, nid)
            && reg.class != expected_cls
        {
            return Err(sym_err(
                nid,
                format!("class mismatch: {reg:?} vs {expected_cls:?}"),
            ));
        }
    }
    let mut buf_regs_set = BTreeSet::new();
    for (&buf, &reg) in &reg_map.buf_regs {
        if reg.class != RegClass::Gpr {
            return Err(sym_err(usize::from(buf), "buf_regs must use GPR"));
        }
        check_saved_reg(profile, &cs_set, reg, usize::from(buf), "buf_reg")?;
        if !buf_regs_set.insert(reg) {
            return Err(sym_err(usize::from(buf), "duplicate buf_regs register"));
        }
    }
    let (imm_bufs, _) = classify_buf_len_liveness(func);
    let mut imm_len_regs = BTreeSet::new();
    for (&buf, &reg) in &reg_map.buf_len_regs {
        if reg.class != RegClass::Gpr {
            return Err(sym_err(usize::from(buf), "buf_len_regs must use GPR"));
        }
        check_saved_reg(profile, &cs_set, reg, usize::from(buf), "buf_len_reg")?;
        if buf_regs_set.contains(&reg) {
            return Err(sym_err(usize::from(buf), "buf_len_regs aliases buf_regs"));
        }
        if imm_bufs.contains(&buf) && !imm_len_regs.insert(reg) {
            return Err(sym_err(usize::from(buf), "duplicate imm buf_len_regs"));
        }
    }
    let rbp = PhysReg::gpr(X86_SYSV_FRAME_PTR_GPR);
    let has_stack_args = matches!(profile, ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512)
        && func.params.len() > 6;
    if let Some(sg) = reg_map.scratch_gpr {
        if sg.class != RegClass::Gpr {
            return Err(sym_err(0, "scratch_gpr must use GPR"));
        }
        check_reg_budget(profile, sg, 0)?;
        if has_stack_args && sg == rbp {
            return Err(sym_err(0, "scratch_gpr aliases frame pointer"));
        }
    }
    if let Some(sv) = reg_map.scratch_vec {
        if sv.class != RegClass::Vec {
            return Err(sym_err(0, "scratch_vec must use Vec"));
        }
        check_reg_budget(profile, sv, 0)?;
    }
    for &(nid, _, reg) in &reg_map.hoisted_consts {
        if nid >= func.nodes.len() {
            return Err(sym_err(nid, "hoisted_consts out-of-bounds NodeId"));
        }
        check_saved_reg(profile, &cs_set, reg, nid, "hoisted_const")?;
        if buf_regs_set.contains(&reg) || imm_len_regs.contains(&reg) {
            return Err(sym_err(nid, "hoisted_consts aliases buf/len"));
        }
        if has_stack_args && reg == rbp {
            return Err(sym_err(nid, "hoisted_consts touches frame pointer"));
        }
    }
    for (&rid, moves) in &reg_map.loop_back_edges {
        if !func
            .regions
            .get(rid)
            .is_some_and(|r| matches!(r.kind, RegionKind::ThetaBody { .. }))
        {
            return Err(sym_err(0, "loop_back_edges targets non-ThetaBody"));
        }
        for mv in moves {
            check_reg_budget(profile, mv.src, 0)?;
            if mv.dst != mv.src {
                check_saved_reg(profile, &cs_set, mv.dst, 0, "Theta back-edge")?;
            } else {
                check_reg_budget(profile, mv.dst, 0)?;
            }
            if mv.dst.class != mv.src.class {
                return Err(sym_err(0, "Theta back-edge cross-class move"));
            }
            if has_stack_args && (mv.dst == rbp || mv.src == rbp) {
                return Err(sym_err(0, "Theta back-edge touches frame pointer"));
            }
            if mv.dst != mv.src
                && (buf_regs_set.contains(&mv.dst) || imm_len_regs.contains(&mv.dst))
            {
                return Err(sym_err(0, "Theta back-edge clobbers buf/len"));
            }
        }
    }
    Ok(StaticInvariants {
        buf_regs_set,
        imm_len_regs,
        cs_set,
        has_stack_args,
    })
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
    let inv = check_static_reg_map_invariants(func, reg_map, &theta_regions)?;
    verify_spill_sets_disjoint(func, &reg_map.stack_slots)?;

    let outer_memo = collect_region_outer_used_sparse(func, false, None);
    let post_uses = compute_live_after_nodes(func, &outer_memo);
    let mut plans_by_region: BTreeMap<RegionId, Vec<&CycleBreakPlan>> = BTreeMap::new();
    for p in plans {
        if !func
            .regions
            .get(p.region)
            .is_some_and(|r| matches!(r.kind, RegionKind::ThetaBody { .. }))
        {
            return Err(sym_err(
                0,
                format!("CycleBreakPlan invalid region {}", p.region),
            ));
        }
        plans_by_region.entry(p.region).or_default().push(p);
    }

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

    let cold_slots: BTreeSet<u16> = reg_map.stack_slots.values().copied().collect();
    let ctx = CheckCtx {
        func,
        reg_map,
        outer_memo: &outer_memo,
        imm_len_regs: &inv.imm_len_regs,
        buf_regs_set: &inv.buf_regs_set,
        cold_slots,
        cs_set: inv.cs_set,
        has_stack_args: inv.has_stack_args,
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
