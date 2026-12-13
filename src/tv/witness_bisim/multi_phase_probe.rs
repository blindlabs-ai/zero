//! Shape analysis and accumulator impulse probing for multi-phase `Op::Theta` TV (`+0` TCB).

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op};
use crate::tv::rvsdg_bv::{allocate_shared_inputs, encode_function_bv};
use crate::tv::smt2::{
    SmtBuilder, TvError, bv_u64, bvadd, bvslt, bvult, extract, smt_ite, zero_extend,
};
use crate::tv::x86_decode::RSP;

use super::ir_slice::ThetaContext;
use super::multi_phase_cfg::{DecodedCfg, exec_dag_topo_with_delta};
use super::schema::{UntrustedWitness, WitnessLoc, WitnessLoopCutpoint};
use super::step_mem::{LocalState, LocalVal};
use super::theta_exit::build_theta_post_fn;
use super::verify::{extract_hw_returns, init_local_state};

pub(super) struct ThetaShape {
    pub(super) iv_slot: usize,
    pub(super) acc_slots: Vec<usize>,
    pub(super) lim_nodes: Vec<NodeId>,
    pub(super) lim_ty: ElemTy,
    pub(super) signed_cmp: bool,
    pub(super) elem_bytes: u8,
}

#[derive(Clone)]
pub(super) struct PhaseAccMap {
    /// For each entry in `shape.acc_slots`: `(gpr_regs, ymm_regs)` contributing to that accumulator.
    pub(super) slot_regs: Vec<(Vec<u8>, Vec<u8>)>,
}

pub(super) struct MultiPhasePlan<'a> {
    pub(super) ir: &'a Function,
    pub(super) cp: &'a WitnessLoopCutpoint,
    pub(super) ctx: &'a ThetaContext,
    pub(super) cfg: &'a DecodedCfg,
    pub(super) shape: ThetaShape,
    pub(super) r_lim_hw: u8,
    pub(super) buf_ptr_regs: Vec<(usize, u8)>,
    pub(super) buf_len_locs: Vec<(usize, WitnessLoc)>,
    pub(super) const_regs: Vec<(u8, u64)>,
    pub(super) const_ymms: BTreeMap<u8, String>,
    pub(super) stack_keys: Vec<i64>,
    pub(super) rsp_off: i64,
    pub(super) phase_accs: Vec<PhaseAccMap>,
    pub(super) phase_shifts: Vec<u32>,
    pub(super) phase_strides: Vec<u64>,
    pub(super) phase_align_masks: Vec<u64>,
}

pub(super) struct PhaseIrCut {
    pub(super) idx: String,
    pub(super) accs: Vec<String>,
    pub(super) r_lim: String,
    pub(super) mems: Vec<String>,
    pub(super) lens: Vec<String>,
    pub(super) lim_extras: Vec<(NodeId, ElemTy, crate::ir::ValueDomain, String)>,
}

fn collect_cmp_lims(ir: &Function, nid: NodeId, out: &mut Vec<NodeId>, signed: &mut bool) {
    match ir.nodes[nid].op {
        Op::Cmp(kind, _, rhs) => {
            if matches!(kind, CmpKind::Lt | CmpKind::Le) {
                *signed = true;
            }
            if !out.contains(&rhs) {
                out.push(rhs);
            }
        }
        Op::BitAnd(a, b) => {
            collect_cmp_lims(ir, a, out, signed);
            collect_cmp_lims(ir, b, out, signed);
        }
        _ => {}
    }
}

pub(super) fn analyze_theta_shape(
    ir: &Function,
    cp: &WitnessLoopCutpoint,
) -> Result<ThetaShape, TvError> {
    let mut iv_slot = None;
    for (idx, slot) in cp.carry_slots.iter().enumerate() {
        if slot.elem_ty.is_mem_token() {
            continue;
        }
        if let Op::Add(lhs, rhs) = ir.nodes[slot.result_node].op
            && ((lhs == slot.arg_node && matches!(ir.nodes[rhs].op, Op::ConstInt(1)))
                || (rhs == slot.arg_node && matches!(ir.nodes[lhs].op, Op::ConstInt(1))))
        {
            iv_slot = Some(idx);
            break;
        }
    }
    let iv_slot = iv_slot.ok_or_else(|| {
        let desc: Vec<String> = cp
            .carry_slots
            .iter()
            .map(|s| {
                format!(
                    "{}:{:?}={:?}",
                    s.slot_idx, s.elem_ty, ir.nodes[s.result_node].op
                )
            })
            .collect();
        TvError::LoweringStructure(format!(
            "multi-phase Theta missing unit-step IV slot: [{}]",
            desc.join(", ")
        ))
    })?;
    let acc_slots: Vec<usize> = cp
        .carry_slots
        .iter()
        .enumerate()
        .filter_map(|(i, s)| (i != iv_slot && !s.elem_ty.is_mem_token()).then_some(i))
        .collect();
    if acc_slots.is_empty() {
        return Err(TvError::LoweringStructure(
            "multi-phase Theta missing accumulator slot".to_owned(),
        ));
    }
    let mut lim_nodes = Vec::new();
    let mut signed_cmp = false;
    collect_cmp_lims(ir, cp.cont_pred_node, &mut lim_nodes, &mut signed_cmp);
    if lim_nodes.is_empty() || lim_nodes.len() > 2 {
        return Err(TvError::LoweringStructure(format!(
            "unsupported multi-phase limit nodes: {lim_nodes:?}"
        )));
    }
    let iv_arg = cp.carry_slots[iv_slot].arg_node;
    let mut elem_bytes = u8::MAX;
    for &nid in &ir.regions[cp.body_region].nodes {
        if let Op::Load { buf, idx, .. } | Op::Store { buf, idx, .. } = ir.nodes[nid].op
            && idx == iv_arg
        {
            elem_bytes = elem_bytes.min(ir.bufs[usize::from(buf)].elem_ty.bytes().max(1));
        }
    }
    if elem_bytes == u8::MAX {
        elem_bytes = 1;
    }
    let lim_ty = cp.carry_slots[iv_slot].elem_ty;
    Ok(ThetaShape {
        iv_slot,
        acc_slots,
        lim_nodes,
        lim_ty,
        signed_cmp,
        elem_bytes,
    })
}

pub(super) fn eval_ir_r_lim(
    b: &mut SmtBuilder,
    lim_bvs: &[String],
    signed_cmp: bool,
    tag: &str,
) -> String {
    if lim_bvs.len() == 1 {
        lim_bvs[0].clone()
    } else {
        let lt = if signed_cmp {
            bvslt(&lim_bvs[0], &lim_bvs[1])
        } else {
            bvult(&lim_bvs[0], &lim_bvs[1])
        };
        b.define_bv(tag, 64, &smt_ite(&lt, &lim_bvs[0], &lim_bvs[1]))
    }
}

pub(super) fn try_bv256_const(b: &SmtBuilder, term: &str) -> Option<String> {
    let norm = b.normalize_term(term, Some(256));
    if norm == "(_ bv0 256)" || (norm.starts_with("#x") && norm.len() == 66) {
        return Some(norm);
    }
    if let Some(rest) = norm
        .strip_prefix("(_ bv")
        .and_then(|s| s.strip_suffix(" 256)"))
        && rest.bytes().all(|c| c.is_ascii_digit())
    {
        return Some(norm);
    }
    None
}

fn hsum_ymm_expr(
    b: &mut SmtBuilder,
    ymms: &[u8],
    st: &LocalState,
    lane_bits: u16,
    tag: &str,
) -> String {
    if ymms.is_empty() {
        return bv_u64(0, 64);
    }
    let mut acc_y = st.ymms[usize::from(ymms[0])].clone();
    for &y in &ymms[1..] {
        let mut lanes = Vec::new();
        let n_lanes = 256 / lane_bits;
        for li in 0..n_lanes {
            let lo = li * lane_bits;
            let hi = lo + lane_bits - 1;
            lanes.push(bvadd(
                &extract(hi, lo, &acc_y),
                &extract(hi, lo, &st.ymms[usize::from(y)]),
            ));
        }
        let mut cur = lanes[0].clone();
        for l in &lanes[1..] {
            cur = format!("(concat {l} {cur})");
        }
        acc_y = b.define_bv(&format!("{tag}_ysum"), 256, &cur);
    }
    let n_lanes = 256 / lane_bits;
    let mut tree: Vec<String> = (0..n_lanes)
        .map(|li| {
            let lo = li * lane_bits;
            extract(lo + lane_bits - 1, lo, &acc_y)
        })
        .collect();
    while tree.len() > 1 {
        let mut nxt = Vec::with_capacity((tree.len() + 1) / 2);
        for chunk in tree.chunks(2) {
            if chunk.len() == 2 {
                nxt.push(bvadd(&chunk[0], &chunk[1]));
            } else {
                nxt.push(chunk[0].clone());
            }
        }
        tree = nxt;
    }
    let sum = b.define_bv(&format!("{tag}_hsum"), lane_bits, &tree[0]);
    if lane_bits < 64 {
        zero_extend(64 - lane_bits, &sum)
    } else {
        sum
    }
}

pub(super) fn eval_hw_acc(
    b: &mut SmtBuilder,
    st: &LocalState,
    gprs: &[u8],
    ymms: &[u8],
    ty: ElemTy,
    tag: &str,
) -> String {
    let lane_bits = if ty.bits() == 32 { 32 } else { 64 };
    let mut parts: Vec<String> = gprs
        .iter()
        .map(|&g| st.regs[usize::from(g)].bv.clone())
        .collect();
    if !ymms.is_empty() {
        parts.push(hsum_ymm_expr(b, ymms, st, lane_bits, tag));
    }
    if parts.is_empty() {
        return bv_u64(0, 64);
    }
    let mut cur = parts[0].clone();
    for p in &parts[1..] {
        cur = bvadd(&cur, p);
    }
    b.define_bv(tag, 64, &cur)
}

pub(super) fn discover_phase_accs(
    plan_ir: &Function,
    cp: &WitnessLoopCutpoint,
    ctx: &ThetaContext,
    cfg: &DecodedCfg,
    shape: &ThetaShape,
    text: &[u8],
    code_len: usize,
    r_lim_hw: u8,
    buf_ptr_regs: &[(usize, u8)],
    buf_len_locs: &[(usize, WitnessLoc)],
    const_regs: &[(u8, u64)],
    const_ymms: &BTreeMap<u8, String>,
) -> Result<Vec<PhaseAccMap>, TvError> {
    let mut out = Vec::with_capacity(cfg.phases.len());
    let stop_all: BTreeSet<usize> = cfg.phases.iter().map(|p| p.header_pc).collect();
    for (pk, phase) in cfg.phases.iter().enumerate() {
        let mut live_ymms: Vec<u8> = (0..16u8)
            .filter(|&y| (phase.live_in_ymms & (1 << y)) != 0 && !const_ymms.contains_key(&y))
            .collect();
        let mut live_gprs: Vec<u8> = (0..16u8)
            .filter(|&g| {
                (phase.live_in_gprs & (1 << g)) != 0
                    && g != RSP
                    && g != phase.r_i_hw
                    && g != phase.bound_reg
                    && g != r_lim_hw
                    && !buf_ptr_regs.iter().any(|&(_, pr)| pr == g)
                    && !buf_len_locs
                        .iter()
                        .any(|&(_, loc)| loc == WitnessLoc::Gpr(g))
                    && !const_regs.iter().any(|&(cr, _)| cr == g)
            })
            .collect();
        if shape.acc_slots.len() == 1 {
            out.push(PhaseAccMap {
                slot_regs: vec![(live_gprs, live_ymms)],
            });
            continue;
        }
        // Unit-impulse probe for multi-accumulator kernels (e.g. cosine_u8).
        let mut slot_regs = vec![(Vec::new(), Vec::new()); shape.acc_slots.len()];
        let probe_ir_rets = |slot_idx_in_accs: usize| -> Result<Vec<String>, TvError> {
            let mut b = SmtBuilder::new();
            let mems: Vec<String> = (0..plan_ir.bufs.len())
                .map(|bi| {
                    b.define_array(
                        &format!("pm_{bi}"),
                        "((as const (Array (_ BitVec 64) (_ BitVec 64))) #x0000000000000000)",
                    )
                })
                .collect();
            let lens: Vec<String> = plan_ir
                .bufs
                .iter()
                .enumerate()
                .map(|(bi, d)| match d.known_len() {
                    Some(k) => bv_u64(k as u64, 64),
                    None => b.define_bv(&format!("pl_{bi}"), 64, &bv_u64(0, 64)),
                })
                .collect();
            let mut exit_slots = vec![bv_u64(0, 64); cp.carry_slots.len()];
            exit_slots[shape.acc_slots[slot_idx_in_accs]] = bv_u64(1, 64);
            let (post_fn, post_inputs) =
                build_theta_post_fn(plan_ir, cp, ctx, &[], &exit_slots, mems, lens, &[], &mut b)?;
            let post_ir = encode_function_bv(&mut b, &post_fn, "pir", &post_inputs)?;
            Ok(post_ir
                .returns
                .iter()
                .map(|r| b.normalize_term(r, Some(64)))
                .collect())
        };
        let mut ir_sigs = Vec::with_capacity(shape.acc_slots.len());
        for ai in 0..shape.acc_slots.len() {
            ir_sigs.push(probe_ir_rets(ai)?);
        }
        let epc = phase.exit_pcs[0];
        let mut candidates: Vec<(bool, u8)> = Vec::new();
        for g in live_gprs.drain(..) {
            candidates.push((false, g));
        }
        for y in live_ymms.drain(..) {
            candidates.push((true, y));
        }
        for (is_ymm, reg) in candidates {
            let mut b = SmtBuilder::new();
            let mems: Vec<String> = (0..plan_ir.bufs.len())
                .map(|bi| {
                    b.define_array(
                        &format!("hm_{bi}"),
                        "((as const (Array (_ BitVec 64) (_ BitVec 64))) #x0000000000000000)",
                    )
                })
                .collect();
            let mut regs: [LocalVal; 16] =
                std::array::from_fn(|r| LocalVal::imm(&mut b, &format!("pr{r}"), 0));
            for &(bi, pr) in buf_ptr_regs {
                let base = 0x0040_1000u64 + (bi as u64) * 0x10000u64;
                regs[usize::from(pr)] = LocalVal::ptr_val(bv_u64(base, 64), bi, 0, Some(base));
            }
            for &(cr, cv) in const_regs {
                regs[usize::from(cr)] = LocalVal::imm(&mut b, &format!("pcr{cr}"), cv);
            }
            let mut ymms: [String; 16] = std::array::from_fn(|_| bv_u64(0, 256));
            for (&cy, cv) in const_ymms {
                ymms[usize::from(cy)] = cv.clone();
            }
            if is_ymm {
                ymms[usize::from(reg)] = zero_extend(192, &bv_u64(1, 64));
            } else {
                regs[usize::from(reg)] = LocalVal::imm(&mut b, "imp", 1);
            }
            let st = LocalState {
                regs,
                ymms,
                flags: super::step_alu::LocalFlags::initial(),
                rsp_off: 0,
                stack: BTreeMap::new(),
                vec_stack: BTreeMap::new(),
                mems,
            };
            let dag = exec_dag_topo_with_delta(
                &mut b,
                plan_ir,
                text,
                code_len,
                cfg,
                epc,
                st,
                &stop_all,
                None,
                None,
                &format!("p{pk}"),
            )?;
            let mut matched = None;
            'arm_loop: for (cond, rst, _) in &dag.ret_arms {
                if b.normalize_term(cond, None) == "false" {
                    continue;
                }
                let hw_rets: Vec<String> = extract_hw_returns(&mut b, plan_ir, rst, "pret")
                    .into_iter()
                    .map(|r| b.normalize_term(&r, Some(64)))
                    .collect();
                for (ai, sig) in ir_sigs.iter().enumerate() {
                    if hw_rets == *sig {
                        matched = Some(ai);
                        break 'arm_loop;
                    }
                }
            }
            let ai = matched.ok_or_else(|| {
                TvError::LoweringStructure(format!(
                    "phase {pk} reg {reg} (ymm={is_ymm}) failed unit-impulse mapping"
                ))
            })?;
            if is_ymm {
                slot_regs[ai].1.push(reg);
            } else {
                slot_regs[ai].0.push(reg);
            }
        }
        out.push(PhaseAccMap { slot_regs });
    }
    Ok(out)
}

/// Discovers phase shifts/strides, constant regs/YMMs, buffer locs, and accumulator slots.
pub(super) fn build_multi_phase_plan<'a>(
    ir: &'a Function,
    text: &[u8],
    w: &UntrustedWitness,
    cp: &'a WitnessLoopCutpoint,
    ctx: &'a ThetaContext,
    cfg: &'a DecodedCfg,
) -> Result<(MultiPhasePlan<'a>, bool), TvError> {
    let shape = analyze_theta_shape(ir, cp)?;
    let stop_all: BTreeSet<usize> = cfg.phases.iter().map(|p| p.header_pc).collect();
    let r_lim_hw = cfg
        .phases
        .last()
        .ok_or_else(|| TvError::LoweringStructure("no loop phases".to_owned()))?
        .bound_reg;

    let mut phase_shifts = Vec::with_capacity(cfg.phases.len());
    let mut phase_strides = Vec::with_capacity(cfg.phases.len());
    for p in &cfg.phases {
        let ratio = (u64::from(p.mem_scale) / u64::from(shape.elem_bytes)).max(1);
        let sh = ratio.trailing_zeros();
        phase_shifts.push(sh);
        phase_strides.push(p.hw_step * ratio);
    }
    let mut phase_align_masks = vec![0u64; cfg.phases.len()];
    for pk in 0..cfg.phases.len() {
        let max_later_sh = phase_shifts[pk + 1..].iter().copied().max().unwrap_or(0);
        if max_later_sh > 0 && phase_strides[pk] % (1u64 << max_later_sh) == 0 {
            phase_align_masks[pk] = (1u64 << max_later_sh) - 1;
        }
    }

    let mut b_probe = SmtBuilder::new();
    let inputs_p = allocate_shared_inputs(&mut b_probe, ir)?;
    let init_p = init_local_state(&mut b_probe, ir, w, &inputs_p)?;
    let base_dag_p = exec_dag_topo_with_delta(
        &mut b_probe,
        ir,
        text,
        w.code_len,
        cfg,
        w.entry_pc,
        init_p,
        &stop_all,
        None,
        Some((r_lim_hw, 1)),
        "mp_probe",
    )?;
    let mut merged_starts = Vec::new();
    for (pk, phase) in cfg.phases.iter().enumerate() {
        if let Some(arms) = base_dag_p.stopped.get(&phase.header_pc) {
            let clean_arms: Vec<(String, LocalState)> = arms
                .iter()
                .map(|(c, s, _)| (c.clone(), s.clone()))
                .collect();
            let mst = LocalState::merge_arms(&mut b_probe, &format!("mp_h{pk}"), &clean_arms)?;
            merged_starts.push((pk, mst));
        }
    }
    if merged_starts.is_empty() {
        return Err(TvError::LoweringStructure(
            "entry reached no phase header".to_owned(),
        ));
    }
    let first_st = &merged_starts[0].1;
    let buf_ptr_regs: Vec<(usize, u8)> = first_st
        .regs
        .iter()
        .enumerate()
        .filter_map(|(r, rv)| rv.ptr.and_then(|(bi, o)| (o == 0).then_some((bi, r as u8))))
        .collect();
    let mut buf_len_locs = Vec::new();
    for (bi, lbv) in inputs_p.buf_lens.iter().enumerate() {
        for r in 0..16u8 {
            if first_st.regs[usize::from(r)].bv == *lbv {
                buf_len_locs.push((bi, WitnessLoc::Gpr(r)));
            }
        }
        for (&soff, sv) in &first_st.stack {
            if sv.bv == *lbv && soff < 0 {
                buf_len_locs.push((bi, WitnessLoc::StackSlot((-soff) as u16)));
            }
        }
    }
    let stack_keys: Vec<i64> = first_st.stack.keys().copied().collect();
    let const_regs: Vec<(u8, u64)> = (0..16u8)
        .filter_map(|r| {
            if r == RSP
                || r == r_lim_hw
                || cfg.phases.iter().any(|p| p.r_i_hw == r || p.bound_reg == r)
            {
                return None;
            }
            let rv = &first_st.regs[usize::from(r)];
            let c = rv.concrete?;
            if rv.ptr.is_some()
                || rv.stack_off.is_some()
                || buf_ptr_regs.iter().any(|&(_, pr)| pr == r)
                || buf_len_locs.iter().any(|&(_, l)| l == WitnessLoc::Gpr(r))
            {
                return None;
            }
            merged_starts
                .iter()
                .all(|(_, st)| st.regs[usize::from(r)].concrete == Some(c))
                .then_some((r, c))
        })
        .collect();

    let mut const_ymms = BTreeMap::new();
    for y in 0..16u8 {
        if (cfg.written_ymms_any_loop & (1 << y)) != 0 {
            continue;
        }
        let mut val_opt: Option<String> = None;
        let mut ok = true;
        for &(pk, ref st) in &merged_starts {
            if (cfg.phases[pk].live_in_ymms & (1 << y)) == 0 {
                continue;
            }
            if let Some(c) = try_bv256_const(&b_probe, &st.ymms[usize::from(y)]) {
                if let Some(ref prev) = val_opt {
                    if *prev != c {
                        ok = false;
                        break;
                    }
                } else {
                    val_opt = Some(c);
                }
            } else {
                ok = false;
                break;
            }
        }
        if ok && let Some(v) = val_opt {
            const_ymms.insert(y, v);
        }
    }

    let phase_accs = discover_phase_accs(
        ir,
        cp,
        ctx,
        cfg,
        &shape,
        text,
        w.code_len,
        r_lim_hw,
        &buf_ptr_regs,
        &buf_len_locs,
        &const_regs,
        &const_ymms,
    )?;

    let plan = MultiPhasePlan {
        ir,
        cp,
        ctx,
        cfg,
        shape,
        r_lim_hw,
        buf_ptr_regs,
        buf_len_locs,
        const_regs,
        const_ymms,
        stack_keys,
        rsp_off: first_st.rsp_off,
        phase_accs,
        phase_shifts,
        phase_strides,
        phase_align_masks,
    };
    Ok((plan, !base_dag_p.ret_arms.is_empty()))
}
