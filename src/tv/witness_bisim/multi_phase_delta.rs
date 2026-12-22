//! Per-register and per-lane delta factorization for unrolled vector phases (`+0` TCB).

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::ir::BufAccess;
use crate::tv::sexpr::{SExpr, parse_all_sexprs, parse_sexpr_bv_lit};
use crate::tv::smt2::{
    SmtBuilder, TvError, TvVerdict, Z3Session, bv_u64, bvadd, bveq, bvne, bvsub, extract, smt_and,
    smt_ite, smt_not, smt_or,
};

use super::multi_phase_bitslice::try_verify_popcnt_lane_bitsliced;
use super::multi_phase_cfg::{DecodedCfg, TopoDagResult, exec_dag_topo_with_delta};
use super::multi_phase_inv::{build_phase_cut_opt, check_phase_state_inv_opt, step_ir_n};
use super::multi_phase_probe::{MultiPhasePlan, PhaseIrCut, eval_hw_acc};
use super::schema::{UntrustedWitness, WitnessBisimReceipt};
use super::step_mem::LocalState;
use super::verify::{run_negated_check, val_eq_for_ty};

const PER_REG_SOFT_TIMEOUT_MS: u32 = 250;

pub(super) fn can_factor_phase(plan: &MultiPhasePlan<'_>, pk: usize, stride_u: usize) -> bool {
    if stride_u < 2
        || plan
            .ir
            .bufs
            .iter()
            .any(|d| matches!(d.access, BufAccess::MutNoAlias))
    {
        return false;
    }
    let phase = &plan.cfg.phases[pk];
    let max_ymms = plan.phase_accs[pk]
        .slot_regs
        .iter()
        .map(|(_, y)| y.len())
        .max()
        .unwrap_or(0);
    let byte_stride = plan.phase_strides[pk].saturating_mul(u64::from(plan.shape.elem_bytes));
    if byte_stride < 32 && max_ymms <= 1 {
        return false;
    }
    if plan.phase_accs[pk].scalar_ymm_mask != 0 {
        return false;
    }
    plan.phase_accs[pk].slot_regs.iter().all(|(_gprs, y_regs)| {
        let active_cnt = y_regs
            .iter()
            .filter(|&&y| (phase.written_ymms & (1 << y)) != 0)
            .count();
        active_cnt > 0 && stride_u % active_cnt == 0
    })
}

fn prove_ir_step_additivity(
    plan: &MultiPhasePlan<'_>,
    pk: usize,
    sess: &mut Z3Session,
    timeout_ms: u32,
    total_ms: &mut u64,
    max_ms: &mut u64,
) -> Result<bool, TvError> {
    let has_popcnt = plan
        .ir
        .nodes
        .iter()
        .any(|n| matches!(n.op, crate::ir::Op::Popcnt(_)));
    let mut b_lin = SmtBuilder::new();
    if !has_popcnt {
        b_lin.enable_simd_bv_tactic();
    }
    let (_, mut cut_lin) = build_phase_cut_opt(&mut b_lin, "lin", plan, pk, false, false)?;
    // `cut_lin.accs` must be symbolic (within natural domain) to prove additivity for all `acc`.
    for (ai, &si) in plan.shape.acc_slots.iter().enumerate() {
        let ty = plan.cp.carry_slots[si].elem_ty;
        let s = b_lin.declare_bv(&format!("lin_acc{ai}"), 64);
        b_lin.assert_value_domain(&s, ty, ty.natural_domain());
        cut_lin.accs[ai] = s;
    }
    let mut cut_zero = cut_lin.clone();
    cut_zero.accs = vec![bv_u64(0, 64); cut_lin.accs.len()];

    let (idx1, accs1, mems1, cont1) = step_ir_n(&mut b_lin, plan, &cut_lin, 1, "l1")?;
    let (idx0, delta0, mems0, cont0) = step_ir_n(&mut b_lin, plan, &cut_zero, 1, "l0")?;

    let next_expected = bvadd(&cut_lin.idx, &bv_u64(1, 64));
    let mut conj = vec![bveq(&idx1, &next_expected), bveq(&idx0, &next_expected)];
    for (bi, m) in cut_lin.mems.iter().enumerate() {
        if mems1[bi] != *m {
            conj.push(bveq(&mems1[bi], m));
        }
        if mems0[bi] != *m {
            conj.push(bveq(&mems0[bi], m));
        }
    }
    if let (Some(c1), Some(c0)) = (cont1, cont0)
        && c1 != c0
    {
        conj.push(bveq(&c1, &c0));
    }
    for (ai, &si) in plan.shape.acc_slots.iter().enumerate() {
        let ty = plan.cp.carry_slots[si].elem_ty;
        let sum = bvadd(&cut_lin.accs[ai], &delta0[ai]);
        conj.push(val_eq_for_ty(&accs1[ai], &sum, ty));
    }
    let verdict = run_negated_check(
        sess,
        &mut b_lin,
        &smt_not(&smt_and(&conj)),
        timeout_ms,
        false,
        total_ms,
        max_ms,
    )?;
    Ok(verdict == TvVerdict::ProvenEquivalent)
}

fn eval_idx_offset<'a>(
    node: &'a SExpr<'a>,
    ri_bv: &str,
    defs: &HashMap<&'a str, &'a SExpr<'a>>,
    memo: &mut HashMap<&'a str, Option<i64>>,
    active: &mut HashSet<&'a str>,
) -> Option<i64> {
    if let Some((v, _)) = parse_sexpr_bv_lit(node) {
        return i64::try_from(v).ok();
    }
    match node {
        SExpr::Atom(s) => {
            let name = s.as_ref();
            if name == ri_bv {
                return Some(0);
            }
            if let Some(&cached) = memo.get(name) {
                return cached;
            }
            let (&k, &rhs) = defs.get_key_value(name)?;
            if !active.insert(k) {
                return None;
            }
            let res = eval_idx_offset(rhs, ri_bv, defs, memo, active);
            active.remove(k);
            memo.insert(k, res);
            res
        }
        SExpr::List(items) => {
            if items.len() == 3 && items[0].is_atom("bvadd") {
                let a = eval_idx_offset(&items[1], ri_bv, defs, memo, active)?;
                let b = eval_idx_offset(&items[2], ri_bv, defs, memo, active)?;
                return a.checked_add(b);
            }
            if items.len() == 3 && items[0].is_atom("bvsub") {
                let a = eval_idx_offset(&items[1], ri_bv, defs, memo, active)?;
                let b = eval_idx_offset(&items[2], ri_bv, defs, memo, active)?;
                return a.checked_sub(b);
            }
            if items.len() == 3 && items[0].is_atom("bvmul") {
                if let (Some(0), _) | (_, Some(0)) = (
                    eval_idx_offset(&items[1], ri_bv, defs, memo, active),
                    eval_idx_offset(&items[2], ri_bv, defs, memo, active),
                ) {
                    return Some(0);
                }
            }
            if items.len() == 3 && items[0].is_atom("bvsdiv") {
                let a = eval_idx_offset(&items[1], ri_bv, defs, memo, active)?;
                let (d, _) = parse_sexpr_bv_lit(&items[2])?;
                let di = i64::try_from(d).ok()?;
                if di != 0 {
                    return Some(a / di);
                }
            }
            None
        }
    }
}

fn scan_select_offsets<'a>(
    node: &'a SExpr<'a>,
    ri_bv: &str,
    defs: &HashMap<&'a str, &'a SExpr<'a>>,
    off_memo: &mut HashMap<&'a str, Option<i64>>,
    off_active: &mut HashSet<&'a str>,
    visited: &mut HashSet<&'a str>,
    min_off: &mut Option<i64>,
) {
    match node {
        SExpr::Atom(s) => {
            let name = s.as_ref();
            if let Some((&k, &rhs)) = defs.get_key_value(name)
                && visited.insert(k)
            {
                scan_select_offsets(rhs, ri_bv, defs, off_memo, off_active, visited, min_off);
            }
        }
        SExpr::List(items) => {
            if items.len() == 3 && items[0].is_atom("select") {
                if let Some(off) = eval_idx_offset(&items[2], ri_bv, defs, off_memo, off_active) {
                    *min_off = Some(min_off.map_or(off, |cur| cur.min(off)));
                }
            }
            for item in items {
                scan_select_offsets(item, ri_bv, defs, off_memo, off_active, visited, min_off);
            }
        }
    }
}

fn order_ymms_by_mem_offset(
    b: &SmtBuilder,
    ri_bv: &str,
    arm_st: &LocalState,
    y_regs: &[u8],
) -> Vec<u8> {
    if y_regs.len() <= 1 {
        return y_regs.to_vec();
    }
    let joined = b.assertions().join("\n");
    let Some(cmds) = parse_all_sexprs(&joined) else {
        return y_regs.to_vec();
    };
    let mut defs: HashMap<&str, &SExpr<'_>> = HashMap::new();
    for cmd in &cmds {
        if let SExpr::List(items) = cmd
            && items.len() == 2
            && items[0].is_atom("assert")
            && let SExpr::List(eq_items) = &items[1]
            && eq_items.len() == 3
            && eq_items[0].is_atom("=")
            && let Some(lhs) = eq_items[1].borrowed_atom()
        {
            defs.insert(lhs, &eq_items[2]);
        }
    }
    let mut off_memo = HashMap::new();
    let mut off_active = HashSet::new();
    let mut scored = Vec::with_capacity(y_regs.len());
    for &y in y_regs {
        let mut visited = HashSet::new();
        let mut min_off = None;
        let root_name = arm_st.ymms[usize::from(y)].as_str();
        if let Some(&rhs) = defs.get(root_name) {
            scan_select_offsets(
                rhs,
                ri_bv,
                &defs,
                &mut off_memo,
                &mut off_active,
                &mut visited,
                &mut min_off,
            );
        }
        scored.push((min_off, y));
    }
    let all_distinct = scored.iter().all(|(o, _)| o.is_some()) && {
        let uniq: BTreeSet<i64> = scored.iter().filter_map(|(o, _)| *o).collect();
        uniq.len() == scored.len()
    };
    if !all_distinct {
        return y_regs.to_vec();
    }
    scored.sort_by_key(|(o, _)| *o);
    scored.into_iter().map(|(_, y)| y).collect()
}

fn check_chunk_reg_query(
    b_hw_base: &SmtBuilder,
    plan: &MultiPhasePlan<'_>,
    pk: usize,
    cut_st: &LocalState,
    cut_ir: &PhaseIrCut,
    back_arms: &[(String, LocalState, usize)],
    step_dag: &TopoDagResult,
    ai: usize,
    y_reg: u8,
    chunk_off: usize,
    chunk_len: usize,
    sess: &mut Z3Session,
    timeout_ms: u32,
    total_ms: &mut u64,
    max_ms: &mut u64,
) -> Result<TvVerdict, TvError> {
    let si = plan.shape.acc_slots[ai];
    let ty = plan.cp.carry_slots[si].elem_ty;
    let mut b_q = b_hw_base.clone();
    let mut chunk_cut = cut_ir.clone();
    if chunk_off > 0 {
        chunk_cut.idx = b_q.define_bv(
            &format!("c{pk}_{ai}_{y_reg}_idx"),
            64,
            &bvadd(&cut_ir.idx, &bv_u64(chunk_off as u64, 64)),
        );
    }
    let (_, ir_deltas, _, _) = step_ir_n(
        &mut b_q,
        plan,
        &chunk_cut,
        chunk_len,
        &format!("cd{pk}_{ai}_{y_reg}"),
    )?;
    let ir_delta = &ir_deltas[ai];
    let y_before = eval_hw_acc(
        &mut b_q,
        cut_st,
        &[],
        &[y_reg],
        0,
        ty,
        &format!("yb{pk}_{ai}_{y_reg}"),
    );
    let mut checks = Vec::new();
    for (idx_a, (cond, st, _)) in back_arms.iter().enumerate() {
        let y_after = eval_hw_acc(
            &mut b_q,
            st,
            &[],
            &[y_reg],
            0,
            ty,
            &format!("yab{pk}_{ai}_{y_reg}_{idx_a}"),
        );
        let hw_delta = bvsub(&y_after, &y_before);
        checks.push(smt_ite(
            cond,
            &val_eq_for_ty(&hw_delta, ir_delta, ty),
            "true",
        ));
    }
    for &epc in &plan.cfg.phases[pk].exit_pcs {
        if let Some(arms) = step_dag.stopped.get(&epc) {
            for (idx_a, (cond, st, _)) in arms.iter().enumerate() {
                let y_after = eval_hw_acc(
                    &mut b_q,
                    st,
                    &[],
                    &[y_reg],
                    0,
                    ty,
                    &format!("yax{pk}_{ai}_{y_reg}_{epc}_{idx_a}"),
                );
                let hw_delta = bvsub(&y_after, &y_before);
                checks.push(smt_ite(
                    cond,
                    &val_eq_for_ty(&hw_delta, ir_delta, ty),
                    "true",
                ));
            }
        }
    }
    run_negated_check(
        sess,
        &mut b_q,
        &smt_not(&smt_and(&checks)),
        timeout_ms,
        false,
        total_ms,
        max_ms,
    )
}

fn check_chunk_per_lane(
    b_hw_base: &SmtBuilder,
    plan: &MultiPhasePlan<'_>,
    pk: usize,
    cut_st: &LocalState,
    cut_ir: &PhaseIrCut,
    back_arms: &[(String, LocalState, usize)],
    step_dag: &TopoDagResult,
    ai: usize,
    y_reg: u8,
    chunk_off: usize,
    chunk_len: usize,
    sess: &mut Z3Session,
    timeout_ms: u32,
    total_ms: &mut u64,
    max_ms: &mut u64,
) -> Result<Option<TvVerdict>, TvError> {
    let si = plan.shape.acc_slots[ai];
    let ty = plan.cp.carry_slots[si].elem_ty;
    let lane_bits: u16 = if ty.bits() == 32 { 32 } else { 64 };
    let n_lanes = usize::from(256 / lane_bits);
    if n_lanes <= 1 || chunk_len % n_lanes != 0 {
        return Ok(None);
    }
    let elem_bytes = usize::from(plan.shape.elem_bytes).max(1);
    let elems_per_ymm = 32 / elem_bytes;
    let (n_chunks, elems_per_lane) = if chunk_len >= elems_per_ymm
        && chunk_len % elems_per_ymm == 0
        && elems_per_ymm % n_lanes == 0
    {
        (chunk_len / elems_per_ymm, elems_per_ymm / n_lanes)
    } else {
        (1, chunk_len / n_lanes)
    };
    for li in 0..n_lanes {
        let mut b_l = b_hw_base.clone();
        let mut ir_lane_sum: Option<String> = None;
        for ci in 0..n_chunks {
            let sub_off = chunk_off + ci * elems_per_ymm + li * elems_per_lane;
            let mut sub_cut = cut_ir.clone();
            if sub_off > 0 {
                sub_cut.idx = b_l.define_bv(
                    &format!("l{pk}_{ai}_{y_reg}_{li}_{ci}_idx"),
                    64,
                    &bvadd(&cut_ir.idx, &bv_u64(sub_off as u64, 64)),
                );
            }
            let (_, ir_deltas, _, _) = step_ir_n(
                &mut b_l,
                plan,
                &sub_cut,
                elems_per_lane,
                &format!("ld{pk}_{ai}_{y_reg}_{li}_{ci}"),
            )?;
            let part = extract(lane_bits - 1, 0, &ir_deltas[ai]);
            ir_lane_sum = Some(match ir_lane_sum {
                None => part,
                Some(prev) => bvadd(&prev, &part),
            });
        }
        let ir_lane = ir_lane_sum.expect("n_chunks >= 1");
        let lo = u16::try_from(li).expect("lane idx") * lane_bits;
        let hi = lo + lane_bits - 1;
        let lane_before = extract(hi, lo, &cut_st.ymms[usize::from(y_reg)]);
        let mut checks = Vec::new();
        let mut hw_arms: Vec<(String, String)> = Vec::new();
        for (cond, st, _) in back_arms {
            let lane_after = extract(hi, lo, &st.ymms[usize::from(y_reg)]);
            let hw_delta = bvsub(&lane_after, &lane_before);
            checks.push(smt_ite(cond, &bveq(&hw_delta, &ir_lane), "true"));
            hw_arms.push((cond.clone(), hw_delta));
        }
        for &epc in &plan.cfg.phases[pk].exit_pcs {
            if let Some(arms) = step_dag.stopped.get(&epc) {
                for (cond, st, _) in arms {
                    let lane_after = extract(hi, lo, &st.ymms[usize::from(y_reg)]);
                    let hw_delta = bvsub(&lane_after, &lane_before);
                    checks.push(smt_ite(cond, &bveq(&hw_delta, &ir_lane), "true"));
                    hw_arms.push((cond.clone(), hw_delta));
                }
            }
        }
        let has_popcnt = plan
            .ir
            .nodes
            .iter()
            .any(|n| matches!(n.op, crate::ir::Op::Popcnt(_)));
        if has_popcnt && n_chunks >= 8 {
            let hw_ri_bv = &cut_st.regs[usize::from(plan.cfg.phases[pk].r_i_hw)].bv;
            match try_verify_popcnt_lane_bitsliced(
                &b_l,
                &hw_arms,
                &ir_lane,
                plan.shape.elem_bytes,
                hw_ri_bv,
                &cut_ir.idx,
                sess,
                timeout_ms,
                total_ms,
                max_ms,
            )? {
                Some(TvVerdict::ProvenEquivalent) => continue,
                Some(ce @ TvVerdict::Counterexample(_)) => return Ok(Some(ce)),
                _ => {}
            }
        }
        let v_lane = run_negated_check(
            sess,
            &mut b_l,
            &smt_not(&smt_and(&checks)),
            timeout_ms,
            false,
            total_ms,
            max_ms,
        )?;
        match v_lane {
            TvVerdict::ProvenEquivalent => {}
            TvVerdict::Counterexample(_) => return Ok(Some(v_lane)),
            TvVerdict::Unknown(_) => return Ok(None),
        }
    }
    Ok(Some(TvVerdict::ProvenEquivalent))
}

pub(super) fn try_verify_phase_factored(
    ir: &crate::ir::Function,
    text: &[u8],
    w: &UntrustedWitness,
    cfg: &DecodedCfg,
    plan: &MultiPhasePlan<'_>,
    pk: usize,
    sess: &mut Z3Session,
    timeout_ms: u32,
    total_ms: &mut u64,
    max_ms: &mut u64,
) -> Result<Option<WitnessBisimReceipt>, TvError> {
    let stride_u = usize::try_from(plan.phase_strides[pk]).unwrap_or(usize::MAX);
    if !can_factor_phase(plan, pk, stride_u) {
        return Ok(None);
    }
    if !prove_ir_step_additivity(plan, pk, sess, timeout_ms, total_ms, max_ms)? {
        return Ok(None);
    }

    let phase = &cfg.phases[pk];
    let has_popcnt = plan
        .ir
        .nodes
        .iter()
        .any(|n| matches!(n.op, crate::ir::Op::Popcnt(_)));
    let mut b_hw_base = SmtBuilder::new();
    if !has_popcnt {
        b_hw_base.enable_simd_bv_tactic();
    }
    let (cut_st, cut_ir) =
        build_phase_cut_opt(&mut b_hw_base, &format!("p{pk}"), plan, pk, false, false)?;
    let mut step_stops: BTreeSet<usize> = phase.exit_pcs.iter().copied().collect();
    step_stops.insert(phase.header_pc);
    let step_dag = exec_dag_topo_with_delta(
        &mut b_hw_base,
        ir,
        text,
        w.code_len,
        cfg,
        phase.header_pc,
        cut_st.clone(),
        &step_stops,
        Some(phase.header_pc),
        None,
        &format!("s{pk}"),
    )?;
    let back_arms = step_dag
        .stopped
        .get(&phase.header_pc)
        .ok_or_else(|| TvError::LoweringStructure(format!("phase {pk} missing back-edge arms")))?;

    // Structural query: induction index, loop bounds, traps, mems, const regs/YMMs, ptrs/lens.
    {
        let mut b_struct = b_hw_base.clone();
        let next_idx = b_struct.define_bv(
            &format!("s{pk}_nidx"),
            64,
            &bvadd(&cut_ir.idx, &bv_u64(stride_u as u64, 64)),
        );
        let last_idx = b_struct.define_bv(
            &format!("s{pk}_lidx"),
            64,
            &bvadd(&cut_ir.idx, &bv_u64((stride_u - 1) as u64, 64)),
        );
        let mut last_cut = cut_ir.clone();
        last_cut.idx = last_idx;
        let (_, _, _, last_cont) =
            step_ir_n(&mut b_struct, plan, &last_cut, 1, &format!("sc{pk}"))?;
        let ir_cont_true = last_cont
            .map(|c| bvne(&c, &bv_u64(0, 64)))
            .unwrap_or_else(|| "true".to_owned());
        let next_view = PhaseIrCut {
            idx: next_idx,
            accs: Vec::new(),
            r_lim: cut_ir.r_lim.clone(),
            mems: cut_ir.mems.clone(),
            lens: cut_ir.lens.clone(),
            lim_extras: Vec::new(),
        };
        let mut struct_checks = Vec::new();
        if !step_dag.trap_conds.is_empty() {
            struct_checks.push(smt_not(&smt_or(&step_dag.trap_conds)));
        }
        for (ai, (cond, st, _)) in back_arms.iter().enumerate() {
            let inv = check_phase_state_inv_opt(
                &mut b_struct,
                st,
                plan,
                pk,
                &next_view,
                false,
                false,
                &format!("sb{pk}_{ai}"),
            )?;
            let mut gpr_eqs = vec![ir_cont_true.clone(), inv];
            for (slot_i, &si) in plan.shape.acc_slots.iter().enumerate() {
                let (ref gprs, ref y_regs) = plan.phase_accs[pk].slot_regs[slot_i];
                let ty = plan.cp.carry_slots[si].elem_ty;
                if !gprs.is_empty() {
                    let before = eval_hw_acc(
                        &mut b_struct,
                        &cut_st,
                        gprs,
                        &[],
                        0,
                        ty,
                        &format!("gb{pk}_{slot_i}_{ai}"),
                    );
                    let after = eval_hw_acc(
                        &mut b_struct,
                        st,
                        gprs,
                        &[],
                        0,
                        ty,
                        &format!("ga{pk}_{slot_i}_{ai}"),
                    );
                    gpr_eqs.push(val_eq_for_ty(&after, &before, ty));
                }
                for &y in y_regs {
                    if (phase.written_ymms & (1 << y)) == 0 {
                        gpr_eqs.push(bveq(&st.ymms[usize::from(y)], &cut_st.ymms[usize::from(y)]));
                    }
                }
            }
            struct_checks.push(smt_ite(cond, &smt_and(&gpr_eqs), "true"));
        }
        for &epc in &phase.exit_pcs {
            if let Some(arms) = step_dag.stopped.get(&epc) {
                for (ai, (cond, st, _)) in arms.iter().enumerate() {
                    let inv = check_phase_state_inv_opt(
                        &mut b_struct,
                        st,
                        plan,
                        pk,
                        &next_view,
                        true,
                        false,
                        &format!("sx{pk}_{epc}_{ai}"),
                    )?;
                    let mut gpr_eqs = vec![inv];
                    for (slot_i, &si) in plan.shape.acc_slots.iter().enumerate() {
                        let (ref gprs, ref y_regs) = plan.phase_accs[pk].slot_regs[slot_i];
                        let ty = plan.cp.carry_slots[si].elem_ty;
                        if !gprs.is_empty() {
                            let before = eval_hw_acc(
                                &mut b_struct,
                                &cut_st,
                                gprs,
                                &[],
                                0,
                                ty,
                                &format!("gxb{pk}_{epc}_{slot_i}_{ai}"),
                            );
                            let after = eval_hw_acc(
                                &mut b_struct,
                                st,
                                gprs,
                                &[],
                                0,
                                ty,
                                &format!("gxa{pk}_{epc}_{slot_i}_{ai}"),
                            );
                            gpr_eqs.push(val_eq_for_ty(&after, &before, ty));
                        }
                        for &y in y_regs {
                            if (phase.written_ymms & (1 << y)) == 0 {
                                gpr_eqs.push(bveq(
                                    &st.ymms[usize::from(y)],
                                    &cut_st.ymms[usize::from(y)],
                                ));
                            }
                        }
                    }
                    struct_checks.push(smt_ite(cond, &smt_and(&gpr_eqs), "true"));
                }
            }
        }
        let v_struct = run_negated_check(
            sess,
            &mut b_struct,
            &smt_not(&smt_and(&struct_checks)),
            timeout_ms,
            false,
            total_ms,
            max_ms,
        )?;
        if v_struct != TvVerdict::ProvenEquivalent {
            return Ok(Some(WitnessBisimReceipt {
                verified_steps: w.steps.len(),
                total_z3_ms: *total_ms,
                max_step_ms: *max_ms,
                verdict: v_struct,
            }));
        }
    }

    // Per-register (+ per-lane fallback) delta queries for each `(acc_slot, ymm_reg)` pair.
    let ri_bv = &cut_st.regs[usize::from(phase.r_i_hw)].bv;
    let probe_arm_st = &back_arms[0].1;
    for (ai, &si) in plan.shape.acc_slots.iter().enumerate() {
        let ty = plan.cp.carry_slots[si].elem_ty;
        let n_lanes: usize = if ty.bits() == 32 { 8 } else { 4 };
        let active_ymms: Vec<u8> = plan.phase_accs[pk].slot_regs[ai]
            .1
            .iter()
            .copied()
            .filter(|&y| (phase.written_ymms & (1 << y)) != 0)
            .collect();
        let ordered_ymms = order_ymms_by_mem_offset(&b_hw_base, ri_bv, probe_arm_st, &active_ymms);
        let n_ymms = ordered_ymms.len();
        if n_ymms == 0 {
            return Ok(None);
        }
        let chunk_len = if n_ymms.is_power_of_two() {
            stride_u >> n_ymms.trailing_zeros()
        } else {
            let mut rem = stride_u;
            let mut q = 0usize;
            while rem >= n_ymms {
                let mut d = n_ymms;
                let mut bit = 1usize;
                while d <= (rem >> 1) {
                    d <<= 1;
                    bit <<= 1;
                }
                rem -= d;
                q += bit;
            }
            q
        };
        let can_split_lanes = n_lanes > 1 && (chunk_len & (n_lanes - 1)) == 0;
        let reg_timeout = if can_split_lanes {
            timeout_ms.min(PER_REG_SOFT_TIMEOUT_MS)
        } else {
            timeout_ms
        };
        let has_popcnt_wide = has_popcnt
            && can_split_lanes
            && chunk_len.saturating_mul(usize::from(plan.shape.elem_bytes)) >= 256;
        for (ci, &y_reg) in ordered_ymms.iter().enumerate() {
            let chunk_off = ci * chunk_len;
            if has_popcnt_wide {
                if let Some(v_lane) = check_chunk_per_lane(
                    &b_hw_base, plan, pk, &cut_st, &cut_ir, back_arms, &step_dag, ai, y_reg,
                    chunk_off, chunk_len, sess, timeout_ms, total_ms, max_ms,
                )? {
                    if v_lane == TvVerdict::ProvenEquivalent {
                        continue;
                    }
                    return Ok(Some(WitnessBisimReceipt {
                        verified_steps: w.steps.len(),
                        total_z3_ms: *total_ms,
                        max_step_ms: *max_ms,
                        verdict: v_lane,
                    }));
                }
            }
            let v_reg = check_chunk_reg_query(
                &b_hw_base,
                plan,
                pk,
                &cut_st,
                &cut_ir,
                back_arms,
                &step_dag,
                ai,
                y_reg,
                chunk_off,
                chunk_len,
                sess,
                reg_timeout,
                total_ms,
                max_ms,
            )?;
            match v_reg {
                TvVerdict::ProvenEquivalent => {}
                TvVerdict::Counterexample(_) => {
                    return Ok(Some(WitnessBisimReceipt {
                        verified_steps: w.steps.len(),
                        total_z3_ms: *total_ms,
                        max_step_ms: *max_ms,
                        verdict: v_reg,
                    }));
                }
                TvVerdict::Unknown(_) => {
                    let lane_verdict = if can_split_lanes && !has_popcnt_wide {
                        check_chunk_per_lane(
                            &b_hw_base, plan, pk, &cut_st, &cut_ir, back_arms, &step_dag, ai,
                            y_reg, chunk_off, chunk_len, sess, timeout_ms, total_ms, max_ms,
                        )?
                    } else {
                        None
                    };
                    match lane_verdict {
                        Some(TvVerdict::ProvenEquivalent) => {}
                        Some(ce @ TvVerdict::Counterexample(_)) => {
                            return Ok(Some(WitnessBisimReceipt {
                                verified_steps: w.steps.len(),
                                total_z3_ms: *total_ms,
                                max_step_ms: *max_ms,
                                verdict: ce,
                            }));
                        }
                        _ => {
                            let v_full = if can_split_lanes && timeout_ms > reg_timeout {
                                check_chunk_reg_query(
                                    &b_hw_base, plan, pk, &cut_st, &cut_ir, back_arms, &step_dag,
                                    ai, y_reg, chunk_off, chunk_len, sess, timeout_ms, total_ms,
                                    max_ms,
                                )?
                            } else {
                                v_reg
                            };
                            if v_full != TvVerdict::ProvenEquivalent {
                                return Ok(Some(WitnessBisimReceipt {
                                    verified_steps: w.steps.len(),
                                    total_z3_ms: *total_ms,
                                    max_step_ms: *max_ms,
                                    verdict: v_full,
                                }));
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(Some(WitnessBisimReceipt {
        verified_steps: w.steps.len(),
        total_z3_ms: *total_ms,
        max_step_ms: *max_ms,
        verdict: TvVerdict::ProvenEquivalent,
    }))
}
