//! Shape analysis and accumulator impulse probing for multi-phase `Op::Theta` TV (`+0` TCB).

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, ValueDomain};
use crate::tv::rvsdg_bv::{SharedBvInputs, allocate_shared_inputs, encode_function_bv};
use crate::tv::sexpr::parse_bv_lit;
use crate::tv::smt2::{
    SmtBuilder, TvError, bv_u64, bvadd, bvslt, bvult, extract, smt_ite, zero_extend,
};
use crate::tv::x86_decode::RSP;

use super::ir_slice::{ThetaContext, slice_function_for_region};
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
    /// Bitmask of YMM registers holding a scalar accumulator in lane 0 rather than a packed SIMD reduction.
    pub(super) scalar_ymm_mask: u16,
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

#[derive(Clone)]
pub(super) struct PhaseIrCut {
    pub(super) idx: String,
    pub(super) accs: Vec<String>,
    pub(super) r_lim: String,
    pub(super) mems: Vec<String>,
    pub(super) lens: Vec<String>,
    pub(super) lim_extras: Vec<(NodeId, ElemTy, crate::ir::ValueDomain, String)>,
}

fn collect_cmp_lims(
    ir: &Function,
    nid: NodeId,
    iv_arg: NodeId,
    iv_res: NodeId,
    body_regs: &BTreeSet<crate::ir::RegionId>,
    out: &mut Vec<NodeId>,
    signed: &mut bool,
) -> bool {
    match ir.nodes[nid].op {
        Op::Cmp(kind, lhs, rhs) => {
            if !matches!(
                kind,
                CmpKind::Lt | CmpKind::Ult | CmpKind::Le | CmpKind::Ule
            ) {
                return false;
            }
            if lhs != iv_arg && lhs != iv_res {
                return false;
            }
            if body_regs.contains(&ir.nodes[rhs].region) {
                return false;
            }
            if matches!(kind, CmpKind::Lt | CmpKind::Le) {
                *signed = true;
            }
            if !out.contains(&rhs) {
                out.push(rhs);
            }
            true
        }
        Op::BitAnd(a, b) => {
            collect_cmp_lims(ir, a, iv_arg, iv_res, body_regs, out, signed)
                && collect_cmp_lims(ir, b, iv_arg, iv_res, body_regs, out, signed)
        }
        _ => false,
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
    let mut body_regs = BTreeSet::new();
    let mut reg_stack = vec![cp.body_region];
    while let Some(rid) = reg_stack.pop() {
        if !body_regs.insert(rid) {
            continue;
        }
        for &nid in &ir.regions[rid].nodes {
            if let Op::Gamma { branches, .. } = &ir.nodes[nid].op {
                reg_stack.extend_from_slice(branches);
            } else if let Op::Theta { body, .. } = ir.nodes[nid].op {
                reg_stack.push(body);
            }
        }
    }
    let iv_arg = cp.carry_slots[iv_slot].arg_node;
    let iv_res = cp.carry_slots[iv_slot].result_node;
    let mut lim_nodes = Vec::new();
    let mut signed_cmp = false;
    if !collect_cmp_lims(
        ir,
        cp.cont_pred_node,
        iv_arg,
        iv_res,
        &body_regs,
        &mut lim_nodes,
        &mut signed_cmp,
    ) {
        return Err(TvError::LoweringStructure(
            "multi-phase Theta requires pure IV-bound continuation predicate".to_owned(),
        ));
    }
    if lim_nodes.is_empty() || lim_nodes.len() > 2 {
        return Err(TvError::LoweringStructure(format!(
            "unsupported multi-phase limit nodes: {lim_nodes:?}"
        )));
    }
    let mut ops = Vec::new();
    for &rid in &body_regs {
        for &nid in &ir.regions[rid].nodes {
            ops.clear();
            ir.nodes[nid].op.operands(&mut ops);
            for &op_id in &ops {
                if !body_regs.contains(&ir.nodes[op_id].region)
                    && !lim_nodes.contains(&op_id)
                    && !matches!(
                        ir.nodes[op_id].op,
                        Op::ConstInt(_)
                            | Op::ConstF32(_)
                            | Op::MemInit
                            | Op::BufPtr(_)
                            | Op::SliceLen(_)
                    )
                {
                    return Err(TvError::UnsupportedIr(format!(
                        "multi-phase Theta outer operand {op_id} not supported"
                    )));
                }
            }
        }
        for &op_id in &ir.regions[rid].results {
            if !body_regs.contains(&ir.nodes[op_id].region)
                && !lim_nodes.contains(&op_id)
                && !matches!(
                    ir.nodes[op_id].op,
                    Op::ConstInt(_)
                        | Op::ConstF32(_)
                        | Op::MemInit
                        | Op::BufPtr(_)
                        | Op::SliceLen(_)
                )
            {
                return Err(TvError::UnsupportedIr(format!(
                    "multi-phase Theta outer result {op_id} not supported"
                )));
            }
        }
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

fn eval_concrete_bv_hex(
    node: &crate::tv::sexpr::SExpr<'_>,
    defs: &std::collections::HashMap<&str, &str>,
    depth: usize,
) -> Option<(String, u16)> {
    use crate::tv::sexpr::{SExpr, parse_indexed_bv_lit, parse_single_sexpr};
    if depth > 16 {
        return None;
    }
    match node {
        SExpr::Atom(s) => {
            if let Some(hex) = s.strip_prefix("#x") {
                let w = u16::try_from(hex.len().checked_mul(4)?).ok()?;
                return (w > 0 && w <= 256).then(|| (hex.to_ascii_lowercase(), w));
            }
            if let Some((val, w)) = parse_bv_lit(s.as_ref())
                && w % 4 == 0
            {
                let nibs = usize::from(w / 4);
                return Some((format!("{val:0nibs$x}"), w));
            }
            if let Some(&rhs) = defs.get(s.as_ref()) {
                let sub = parse_single_sexpr(rhs)?;
                return eval_concrete_bv_hex(&sub, defs, depth + 1);
            }
            None
        }
        SExpr::List(items) => {
            if let Some((val, w)) = parse_indexed_bv_lit(items)
                && w % 4 == 0
            {
                let nibs = usize::from(w / 4);
                return Some((format!("{val:0nibs$x}"), w));
            }
            if items.len() == 3 && items[0].is_atom("concat") {
                let (hi, wh) = eval_concrete_bv_hex(&items[1], defs, depth + 1)?;
                let (lo, wl) = eval_concrete_bv_hex(&items[2], defs, depth + 1)?;
                let w = wh.checked_add(wl)?;
                return (w <= 256).then(|| (format!("{hi}{lo}"), w));
            }
            if items.len() == 2
                && let SExpr::List(op_parts) = &items[0]
                && op_parts.len() == 3
                && op_parts[0].is_atom("_")
                && op_parts[1].is_atom("zero_extend")
                && let Some(extra) = op_parts[2].as_atom().and_then(|s| s.parse::<u16>().ok())
                && extra % 4 == 0
            {
                let (inner, wi) = eval_concrete_bv_hex(&items[1], defs, depth + 1)?;
                let w = wi.checked_add(extra)?;
                if w <= 256 {
                    let zeros = "0".repeat(usize::from(extra / 4));
                    return Some((format!("{zeros}{inner}"), w));
                }
            }
            None
        }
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
    let mut defs = std::collections::HashMap::new();
    for a in b.assertions() {
        if let Some(body) = a
            .strip_prefix("(assert (= ")
            .and_then(|s| s.strip_suffix("))"))
            && let Some((lhs, rhs)) = body.split_once(' ')
        {
            defs.insert(lhs, rhs);
        }
    }
    let ast = crate::tv::sexpr::parse_single_sexpr(&norm)?;
    let (hex, w) = eval_concrete_bv_hex(&ast, &defs, 0)?;
    (w == 256).then(|| format!("#x{hex}"))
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
    let n_lanes = if lane_bits == 32 {
        8
    } else if lane_bits == 64 {
        4
    } else if lane_bits > 0 {
        256 / lane_bits
    } else {
        return bv_u64(0, 64);
    };
    let mut acc_y = st.ymms[usize::from(ymms[0])].clone();
    for &y in &ymms[1..] {
        let mut lanes = Vec::new();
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
    scalar_ymm_mask: u16,
    ty: ElemTy,
    tag: &str,
) -> String {
    let lane_bits = if ty.bits() == 32 { 32 } else { 64 };
    let mut parts: Vec<String> = gprs
        .iter()
        .map(|&g| st.regs[usize::from(g)].bv.clone())
        .collect();
    let packed_ymms: Vec<u8> = ymms
        .iter()
        .copied()
        .filter(|&y| (scalar_ymm_mask & (1 << y)) == 0)
        .collect();
    if !packed_ymms.is_empty() {
        parts.push(hsum_ymm_expr(b, &packed_ymms, st, lane_bits, tag));
    }
    for &sy in ymms {
        if (scalar_ymm_mask & (1 << sy)) != 0 {
            let lo = extract(lane_bits - 1, 0, &st.ymms[usize::from(sy)]);
            if lane_bits < 64 {
                parts.push(zero_extend(64 - lane_bits, &lo));
            } else {
                parts.push(lo);
            }
        }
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

fn bv_to_signed_i128(v: u128, ty: ElemTy) -> i128 {
    if ty.bits() == 32 {
        i128::from((v as u32) as i32)
    } else {
        i128::from((v as u64) as i64)
    }
}

fn probe_phase_two_point_accs(
    plan_ir: &Function,
    cp: &WitnessLoopCutpoint,
    cfg: &DecodedCfg,
    shape: &ThetaShape,
    text: &[u8],
    code_len: usize,
    r_lim_hw: u8,
    buf_ptr_regs: &[(usize, u8)],
    buf_len_locs: &[(usize, WitnessLoc)],
    const_regs: &[(u8, u64)],
    const_ymms: &BTreeMap<u8, String>,
    pk: usize,
    shift: u32,
    stride: u64,
    candidates: &[(bool, u8)],
    prev_out: &[PhaseAccMap],
) -> Result<Option<Vec<(Vec<u8>, Vec<u8>)>>, TvError> {
    let phase = &cfg.phases[pk];
    let body_reg = &plan_ir.regions[cp.body_region];
    let mut extra: Vec<(NodeId, ElemTy, ValueDomain)> = cp
        .carry_slots
        .iter()
        .map(|s| (s.arg_node, s.elem_ty, s.elem_ty.natural_domain()))
        .collect();
    for &ln in &shape.lim_nodes {
        extra.push((ln, shape.lim_ty, shape.lim_ty.natural_domain()));
    }
    let body_fn =
        slice_function_for_region(plan_ir, false, &extra, &body_reg.nodes, &body_reg.results)?;
    let probe_vals_a: [u64; 4] = [2, 5, 7, 11];
    let probe_vals_b: [u64; 4] = [3, 7, 13, 17];
    let probe_ir = |vals: &[u64; 4]| -> Result<Option<Vec<i128>>, TvError> {
        let mut b = SmtBuilder::new();
        let mems: Vec<String> = (0..plan_ir.bufs.len())
            .map(|bi| {
                let c = vals[bi % vals.len()];
                b.define_array(
                    &format!("ipm_{bi}"),
                    &format!("((as const (Array (_ BitVec 64) (_ BitVec 64))) #x{c:016x})"),
                )
            })
            .collect();
        let len_val = stride.max(1024);
        let lens: Vec<String> = plan_ir
            .bufs
            .iter()
            .map(|d| bv_u64(d.known_len().map_or(len_val, |k| k as u64), 64))
            .collect();
        let mut scalars = Vec::new();
        for slot in &cp.carry_slots {
            if !slot.elem_ty.is_mem_token() {
                scalars.push(bv_u64(0, 64));
            }
        }
        for _ in &shape.lim_nodes {
            scalars.push(bv_u64(len_val, 64));
        }
        let inputs = SharedBvInputs {
            scalar_args: scalars,
            buf_lens: lens,
            initial_mems: mems,
            host_effects: BTreeMap::new(),
        };
        let res = encode_function_bv(&mut b, &body_fn, "ipr", &inputs)?;
        let mut out_deltas = vec![0i128; shape.acc_slots.len()];
        let mut non_mem_k = 1usize;
        for (slot_idx, slot) in cp.carry_slots.iter().enumerate() {
            if slot.elem_ty.is_mem_token() {
                continue;
            }
            let norm = b.normalize_term(&res.returns[non_mem_k], Some(64));
            non_mem_k += 1;
            if let Some(ai) = shape.acc_slots.iter().position(|&s| s == slot_idx) {
                let Some((v, _)) = parse_bv_lit(&norm) else {
                    return Ok(None);
                };
                out_deltas[ai] = bv_to_signed_i128(v, slot.elem_ty);
            }
        }
        Ok(Some(out_deltas))
    };
    let Some(ir_da) = probe_ir(&probe_vals_a)? else {
        return Ok(None);
    };
    let Some(ir_db) = probe_ir(&probe_vals_b)? else {
        return Ok(None);
    };

    let probe_hw = |vals: &[u64; 4]| -> Result<Option<(SmtBuilder, LocalState)>, TvError> {
        let mut b = SmtBuilder::new();
        let mems: Vec<String> = (0..plan_ir.bufs.len())
            .map(|bi| {
                let c = vals[bi % vals.len()];
                b.define_array(
                    &format!("hpm_{bi}"),
                    &format!("((as const (Array (_ BitVec 64) (_ BitVec 64))) #x{c:016x})"),
                )
            })
            .collect();
        let len_val = stride.max(1024);
        let mut regs: [LocalVal; 16] =
            std::array::from_fn(|r| LocalVal::imm(&mut b, &format!("hpr{r}"), 0));
        for &(bi, pr) in buf_ptr_regs {
            let base = 0x0040_1000u64 + (bi as u64) * 0x10000u64;
            regs[usize::from(pr)] = LocalVal::ptr_val(bv_u64(base, 64), bi, 0, Some(base));
        }
        for &(cr, cv) in const_regs {
            regs[usize::from(cr)] = LocalVal::imm(&mut b, &format!("hpcr{cr}"), cv);
        }
        let rlim_scaled = if shift == 0 {
            len_val
        } else {
            len_val >> shift
        };
        regs[usize::from(phase.r_i_hw)] = LocalVal::imm(&mut b, "hpri", 0);
        regs[usize::from(r_lim_hw)] = LocalVal::imm(&mut b, "hplim", len_val);
        if phase.bound_reg != r_lim_hw {
            let bv_bound = if phase.is_ule {
                rlim_scaled.saturating_sub(phase.hw_step)
            } else {
                rlim_scaled
            };
            regs[usize::from(phase.bound_reg)] = LocalVal::imm(&mut b, "hpbnd", bv_bound);
        }
        let mut ymms: [String; 16] = std::array::from_fn(|_| bv_u64(0, 256));
        for (&cy, cv) in const_ymms {
            ymms[usize::from(cy)] = cv.clone();
        }
        let mut st = LocalState {
            regs,
            ymms,
            flags: super::step_alu::LocalFlags::initial(),
            rsp_off: 0,
            stack: BTreeMap::new(),
            vec_stack: BTreeMap::new(),
            mems,
        };
        for &(bi, loc) in buf_len_locs {
            let bl = plan_ir.bufs[bi].known_len().map_or(len_val, |k| k as u64);
            let bl_val = LocalVal::imm(&mut b, "hpbl", bl);
            st.write_loc(&mut b, loc, bl_val, "hpbl")?;
        }
        let mut step_stops: BTreeSet<usize> = phase.exit_pcs.iter().copied().collect();
        step_stops.insert(phase.header_pc);
        let dag = exec_dag_topo_with_delta(
            &mut b,
            plan_ir,
            text,
            code_len,
            cfg,
            phase.header_pc,
            st,
            &step_stops,
            Some(phase.header_pc),
            None,
            &format!("hp{pk}"),
        )?;
        let mut live_st = None;
        for (cond, ast, _) in dag
            .stopped
            .get(&phase.header_pc)
            .into_iter()
            .flatten()
            .chain(
                phase
                    .exit_pcs
                    .iter()
                    .filter_map(|epc| dag.stopped.get(epc))
                    .flatten(),
            )
        {
            if b.normalize_term(cond, None) != "false" {
                live_st = Some(ast.clone());
                break;
            }
        }
        Ok(live_st.map(|ast| (b, ast)))
    };

    let Some((mut ba, sta)) = probe_hw(&probe_vals_a)? else {
        return Ok(None);
    };
    let Some((mut bb, stb)) = probe_hw(&probe_vals_b)? else {
        return Ok(None);
    };

    let mut slot_regs = vec![(Vec::new(), Vec::new()); shape.acc_slots.len()];
    let eval_reg =
        |b: &mut SmtBuilder, st: &LocalState, is_ymm: bool, reg: u8, ty: ElemTy| -> Option<i128> {
            let expr = if is_ymm {
                eval_hw_acc(b, st, &[], &[reg], phase.scalar_ymms, ty, "hpe")
            } else {
                eval_hw_acc(b, st, &[reg], &[], 0, ty, "hpe")
            };
            let norm = b.normalize_term(&expr, Some(64));
            parse_bv_lit(&norm).map(|(v, _)| bv_to_signed_i128(v, ty))
        };
    let base_ty = cp.carry_slots[shape.acc_slots[0]].elem_ty;
    for &(is_ymm, reg) in candidates {
        let Some(ha) = eval_reg(&mut ba, &sta, is_ymm, reg, base_ty) else {
            return Ok(None);
        };
        let Some(hb) = eval_reg(&mut bb, &stb, is_ymm, reg, base_ty) else {
            return Ok(None);
        };
        let mut matched = None;
        if ha != 0 || hb != 0 {
            let mut hits = Vec::new();
            for (ai, &si) in shape.acc_slots.iter().enumerate() {
                let ty = cp.carry_slots[si].elem_ty;
                let Some(ha_i) = eval_reg(&mut ba, &sta, is_ymm, reg, ty) else {
                    return Ok(None);
                };
                let Some(hb_i) = eval_reg(&mut bb, &stb, is_ymm, reg, ty) else {
                    return Ok(None);
                };
                if (ir_da[ai] != 0 || ir_db[ai] != 0) && ha_i * ir_db[ai] == hb_i * ir_da[ai] {
                    hits.push(ai);
                }
            }
            if hits.len() == 1 {
                matched = Some(hits[0]);
            }
        } else {
            for prev in prev_out.iter().rev() {
                for (ai, (pg, py)) in prev.slot_regs.iter().enumerate() {
                    let has_reg = if is_ymm {
                        py.contains(&reg)
                    } else {
                        pg.contains(&reg)
                    };
                    if has_reg {
                        matched = Some(ai);
                        break;
                    }
                }
                if matched.is_some() {
                    break;
                }
            }
        }
        let Some(ai) = matched else {
            return Ok(None);
        };
        if is_ymm {
            slot_regs[ai].1.push(reg);
        } else {
            slot_regs[ai].0.push(reg);
        }
    }
    Ok(Some(slot_regs))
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
    phase_shifts: &[u32],
    phase_strides: &[u64],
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
                scalar_ymm_mask: phase.scalar_ymms,
            });
            continue;
        }
        let mut candidates: Vec<(bool, u8)> = Vec::new();
        for g in live_gprs.drain(..) {
            candidates.push((false, g));
        }
        for y in live_ymms.drain(..) {
            candidates.push((true, y));
        }
        if let Some(slot_regs) = probe_phase_two_point_accs(
            plan_ir,
            cp,
            cfg,
            shape,
            text,
            code_len,
            r_lim_hw,
            buf_ptr_regs,
            buf_len_locs,
            const_regs,
            const_ymms,
            pk,
            phase_shifts[pk],
            phase_strides[pk],
            &candidates,
            &out,
        )? {
            out.push(PhaseAccMap {
                slot_regs,
                scalar_ymm_mask: phase.scalar_ymms,
            });
            continue;
        }
        // Unit-impulse fallback for multi-accumulator kernels.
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
                for (ai, expected_rets) in ir_sigs.iter().enumerate() {
                    if hw_rets == *expected_rets {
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
        out.push(PhaseAccMap {
            slot_regs,
            scalar_ymm_mask: phase.scalar_ymms,
        });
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
    let eb = u64::from(shape.elem_bytes).max(1);
    let eb_pow2 = eb.is_power_of_two();
    let eb_shift = eb.trailing_zeros();
    for p in &cfg.phases {
        let scale = u64::from(p.mem_scale);
        let ratio = (if eb_pow2 {
            scale >> eb_shift
        } else {
            let mut rem = scale;
            let mut q = 0u64;
            while rem >= eb {
                let mut d = eb;
                let mut bit = 1u64;
                while d <= (rem >> 1) {
                    d <<= 1;
                    bit <<= 1;
                }
                rem -= d;
                q += bit;
            }
            q
        })
        .max(1);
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
                || (cfg.written_gprs_any_phase & (1 << r)) != 0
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
        &phase_shifts,
        &phase_strides,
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
