//! Gamma-wrapped `Op::Theta` base-case and skip-path verification helpers.

use std::collections::BTreeMap;

use crate::ir::{BufAccess, ElemTy, Function, NodeId, Op, ValueDomain};
use crate::tv::rvsdg_bv::{EncodedFunctionBv, SharedBvInputs, encode_function_bv};
use crate::tv::smt2::{
    SmtBuilder, TvError, bv_u64, bveq, bvsle, bvule, smt_and, smt_ite, smt_not, smt_or,
};
use crate::tv::x86_decode::RSP;

use super::ir_slice::{GammaWrapInfo, ThetaContext, slice_with_arg_aliases};
use super::schema::{WitnessLoc, WitnessLoopCutpoint};
use super::step_alu::LocalFlags;
use super::step_mem::{LocalState, LocalVal};
use super::verify::{ExecDagResult, extract_hw_returns, val_eq_for_ty};

pub(super) struct CutState {
    pub st: LocalState,
    pub slot_syms: Vec<String>,
    pub mems: Vec<String>,
    pub lens: Vec<String>,
    pub preserved: Vec<(WitnessLoc, String)>,
    pub outer_syms: Vec<String>,
}

pub(super) struct CutSpec<'a> {
    pub ir: &'a Function,
    pub cp: &'a WitnessLoopCutpoint,
    pub rsp_off: i64,
    pub stack_keys: &'a [i64],
    pub buf_ptr_regs: &'a [(usize, u8)],
    pub buf_len_locs: &'a [(usize, WitnessLoc)],
    pub inv_outer_locs: &'a [(NodeId, ElemTy, ValueDomain, WitnessLoc)],
    pub const_regs: &'a [(u8, u64)],
}

pub(super) fn collect_const_regs(
    pre_st: &LocalState,
    buf_ptr_regs: &[(usize, u8)],
    buf_len_locs: &[(usize, WitnessLoc)],
    inv_outer_locs: &[(NodeId, ElemTy, ValueDomain, WitnessLoc)],
    cp: &WitnessLoopCutpoint,
) -> Vec<(u8, u64)> {
    (0..16u8)
        .filter_map(|r| {
            if r == RSP {
                return None;
            }
            let rv = &pre_st.regs[usize::from(r)];
            let c = rv.concrete?;
            if rv.ptr.is_some() || rv.stack_off.is_some() {
                return None;
            }
            let loc = WitnessLoc::Gpr(r);
            let covered = buf_ptr_regs.iter().any(|&(_, pr)| pr == r)
                || buf_len_locs.iter().any(|&(_, l)| l == loc)
                || inv_outer_locs.iter().any(|&(_, _, _, l)| l == loc)
                || cp.carry_slots.iter().any(|s| s.loc == loc);
            (!covered).then_some((r, c))
        })
        .collect()
}

pub(super) fn build_cut_state(
    b: &mut SmtBuilder,
    tag: &str,
    spec: &CutSpec<'_>,
) -> Result<CutState, TvError> {
    let regs: [LocalVal; 16] =
        std::array::from_fn(|r| LocalVal::sym(b.declare_bv(&format!("{tag}_sr{r}"), 64)));
    let ymms: [String; 16] = std::array::from_fn(|r| b.declare_bv(&format!("{tag}_sy{r}"), 256));
    let stack: BTreeMap<i64, LocalVal> = spec
        .stack_keys
        .iter()
        .map(|&s| {
            (
                s,
                LocalVal::sym(b.declare_bv(&format!("{tag}_stk{}", s.unsigned_abs()), 64)),
            )
        })
        .collect();
    let mems: Vec<String> = (0..spec.ir.bufs.len())
        .map(|bi| b.declare_array(&format!("{tag}_m{bi}")))
        .collect();
    let mut lens = Vec::with_capacity(spec.ir.bufs.len());
    for (bi, d) in spec.ir.bufs.iter().enumerate() {
        lens.push(match d.known_len() {
            Some(k) => b.define_bv(&format!("{tag}_l{bi}"), 64, &bv_u64(k as u64, 64)),
            None => {
                let s = b.declare_bv(&format!("{tag}_l{bi}"), 64);
                b.assert(&bvule(&s, &bv_u64(i64::MAX as u64, 64)));
                s
            }
        });
    }
    let mut st = LocalState {
        regs,
        ymms,
        flags: LocalFlags::fresh(b, tag),
        rsp_off: spec.rsp_off,
        stack,
        vec_stack: BTreeMap::new(),
        mems: mems.clone(),
    };
    let mut preserved = Vec::new();
    for &(bi, r) in spec.buf_ptr_regs {
        let base = 0x0040_1000u64 + (bi as u64) * 0x10000u64;
        let bv = b.define_bv(&format!("{tag}_bp{bi}_{r}"), 64, &bv_u64(base, 64));
        st.regs[usize::from(r)] = LocalVal::ptr_val(bv.clone(), bi, 0, Some(base));
        preserved.push((WitnessLoc::Gpr(r), bv));
    }
    for &(bi, loc) in spec.buf_len_locs {
        st.write_loc(
            b,
            loc,
            LocalVal::sym(lens[bi].clone()),
            &format!("{tag}_bl{bi}"),
        )?;
        preserved.push((loc, lens[bi].clone()));
    }
    let mut outer_syms = Vec::new();
    for &(nid, ty, dom, loc) in spec.inv_outer_locs {
        if matches!(loc, WitnessLoc::Ymm(_)) {
            return Err(TvError::LoweringStructure(format!(
                "scalar 64-bit cutpoint cannot hold outer ref {nid} at {loc:?}"
            )));
        }
        let s = b.declare_bv(&format!("{tag}_ov{nid}"), 64);
        b.assert_value_domain(&s, ty, dom);
        st.write_loc(b, loc, LocalVal::sym(s.clone()), &format!("{tag}_ol{nid}"))?;
        preserved.push((loc, s.clone()));
        outer_syms.push(s);
    }
    let mut slot_syms = Vec::with_capacity(spec.cp.carry_slots.len());
    for slot in &spec.cp.carry_slots {
        if slot.elem_ty.is_mem_token() {
            slot_syms.push(bv_u64(0, 64));
        } else {
            if matches!(slot.loc, WitnessLoc::Ymm(_)) {
                return Err(TvError::LoweringStructure(format!(
                    "scalar 64-bit cutpoint cannot hold slot {} at {:?}",
                    slot.slot_idx, slot.loc
                )));
            }
            let s = b.declare_bv(&format!("{tag}_cs{}", slot.slot_idx), 64);
            b.assert_value_domain(&s, slot.elem_ty, slot.elem_ty.natural_domain());
            st.write_loc(
                b,
                slot.loc,
                LocalVal::sym(s.clone()),
                &format!("{tag}_cs_{}", slot.slot_idx),
            )?;
            slot_syms.push(s);
        }
    }
    for &(r, c) in spec.const_regs {
        st.regs[usize::from(r)] = LocalVal::imm(b, &format!("{tag}_cr{r}"), c);
        preserved.push((WitnessLoc::Gpr(r), bv_u64(c, 64)));
    }
    Ok(CutState {
        st,
        slot_syms,
        mems,
        lens,
        preserved,
        outer_syms,
    })
}

pub(super) struct GammaSkipInfo<'a> {
    pub gw: &'a GammaWrapInfo,
    pub skip_ir: EncodedFunctionBv,
    pub out_to_slot: Vec<Option<usize>>,
    pub skip_aliases: Vec<(NodeId, NodeId)>,
}

pub(super) fn check_state_matches_ir(
    st: &LocalState,
    cp: &WitnessLoopCutpoint,
    ir_rets: &[String],
    ir_mems: &[String],
    out_to_slot: Option<&[Option<usize>]>,
) -> Result<String, TvError> {
    let mut c = Vec::new();
    if let Some(map) = out_to_slot {
        for (k, slot_opt) in map.iter().enumerate() {
            if let Some(si) = slot_opt
                && !cp.carry_slots[*si].elem_ty.is_mem_token()
            {
                let slot = &cp.carry_slots[*si];
                c.push(val_eq_for_ty(
                    &st.read_loc(slot.loc)?,
                    &ir_rets[k],
                    slot.elem_ty,
                ));
            }
        }
    } else {
        for (j, slot) in cp.carry_slots.iter().enumerate() {
            if !slot.elem_ty.is_mem_token() {
                c.push(val_eq_for_ty(
                    &st.read_loc(slot.loc)?,
                    &ir_rets[j],
                    slot.elem_ty,
                ));
            }
        }
    }
    for (bi, m) in ir_mems.iter().enumerate() {
        if st.mems[bi] != *m {
            c.push(bveq(&st.mems[bi], m));
        }
    }
    Ok(smt_and(&c))
}

pub(super) fn encode_gamma_theta_base<'a>(
    ir: &Function,
    cp: &WitnessLoopCutpoint,
    ctx: &'a ThetaContext,
    gw: &'a GammaWrapInfo,
    init_nodes: &[NodeId],
    b_base: &mut SmtBuilder,
    inputs: &SharedBvInputs,
) -> Result<(EncodedFunctionBv, GammaSkipInfo<'a>), TvError> {
    let root_nodes = &ir.regions[ir.root_region].nodes;
    let br_run = &ir.regions[gw.br_run];
    let theta_in_br = br_run
        .nodes
        .iter()
        .position(|&id| id == cp.theta_node)
        .ok_or_else(|| TvError::InvalidIr("Theta missing from GammaBranch".to_owned()))?;
    let mut nodes = root_nodes[..ctx.anchor_pos].to_vec();
    nodes.extend_from_slice(&br_run.nodes[..theta_in_br]);
    let run_aliases: Vec<(NodeId, NodeId)> = br_run
        .arguments
        .iter()
        .copied()
        .zip(gw.g_inputs.iter().copied())
        .collect();
    let mut res = vec![gw.pred];
    res.extend_from_slice(init_nodes);
    let b_fn = slice_with_arg_aliases(ir, true, &[], &run_aliases, &nodes, &res)?;
    let b_ir = encode_function_bv(b_base, &b_fn, "base_ir", inputs)?;

    let br_skip = &ir.regions[gw.br_skip];
    let mut snodes = root_nodes[..ctx.anchor_pos].to_vec();
    snodes.extend_from_slice(&br_skip.nodes);
    let skip_aliases: Vec<(NodeId, NodeId)> = br_skip
        .arguments
        .iter()
        .copied()
        .zip(gw.g_inputs.iter().copied())
        .collect();
    let s_fn = slice_with_arg_aliases(ir, true, &[], &skip_aliases, &snodes, &br_skip.results)?;
    let skip_ir = encode_function_bv(b_base, &s_fn, "skip_ir", inputs)?;
    let out_to_slot: Vec<Option<usize>> = br_run
        .results
        .iter()
        .map(|&rid| match ir.nodes[rid].op {
            Op::Project { owner, index } if owner == cp.theta_node => Some(index),
            _ => None,
        })
        .collect();
    Ok((
        b_ir,
        GammaSkipInfo {
            gw,
            skip_ir,
            out_to_slot,
            skip_aliases,
        },
    ))
}

pub(super) fn append_gamma_base_checks(
    ir: &Function,
    cp: &WitnessLoopCutpoint,
    ctx: &ThetaContext,
    info: &GammaSkipInfo<'_>,
    base_ir: &EncodedFunctionBv,
    base_dag: &ExecDagResult,
    hdr_arms: &[(String, LocalState)],
    pre_st: &LocalState,
    exit_pc: usize,
    b_base: &mut SmtBuilder,
    inputs: &SharedBvInputs,
    base_checks: &mut Vec<String>,
) -> Result<Option<(String, LocalState)>, TvError> {
    let root_nodes = &ir.regions[ir.root_region].nodes;
    let is_le0 = bvsle(&base_ir.returns[0], &bv_u64(0, 64));
    let take_run = if info.gw.branch_idx == 0 {
        is_le0
    } else {
        smt_not(&is_le0)
    };
    let hdr_cond = smt_or(&hdr_arms.iter().map(|(c, _)| c.clone()).collect::<Vec<_>>());
    base_checks.push(bveq(&hdr_cond, &take_run));
    let enter_eq =
        check_state_matches_ir(pre_st, cp, &base_ir.returns[1..], &base_ir.final_mems, None)?;
    base_checks.push(smt_ite(&take_run, &enter_eq, "true"));

    let skip_cond_ir = smt_not(&take_run);
    if let Some(skip_arms) = base_dag.stopped.get(&exit_pc) {
        let skip_st = LocalState::merge_arms(b_base, "base_skip", skip_arms)?;
        let skip_hw_c = smt_or(&skip_arms.iter().map(|(c, _)| c.clone()).collect::<Vec<_>>());
        base_checks.push(bveq(&skip_hw_c, &skip_cond_ir));
        if skip_st.rsp_off != pre_st.rsp_off {
            return Err(TvError::LoweringStructure(
                "Gamma skip altered rsp_off".to_owned(),
            ));
        }
        let skip_eq = check_state_matches_ir(
            &skip_st,
            cp,
            &info.skip_ir.returns,
            &info.skip_ir.final_mems,
            Some(&info.out_to_slot),
        )?;
        base_checks.push(smt_ite(&skip_cond_ir, &skip_eq, "true"));
        return Ok(Some((skip_cond_ir, skip_st)));
    }
    if base_dag.ret_arms.is_empty() {
        return Err(TvError::LoweringStructure(
            "Gamma skip reached neither exit_pc nor Ret".to_owned(),
        ));
    }
    let br_skip = &ir.regions[info.gw.br_skip];
    let mut full_nodes = root_nodes[..ctx.anchor_pos].to_vec();
    full_nodes.extend_from_slice(&br_skip.nodes);
    let mut full_aliases = info.skip_aliases.clone();
    for &nid in &root_nodes[ctx.anchor_pos + 1..] {
        if let Op::Project { owner, index } = ir.nodes[nid].op
            && owner == info.gw.gamma_node
        {
            full_aliases.push((nid, br_skip.results[index]));
        } else {
            full_nodes.push(nid);
        }
    }
    let full_fn = slice_with_arg_aliases(
        ir,
        true,
        &[],
        &full_aliases,
        &full_nodes,
        &ir.regions[ir.root_region].results,
    )?;
    let full_ir = encode_function_bv(b_base, &full_fn, "skip_full", inputs)?;
    let ret_c = smt_or(
        &base_dag
            .ret_arms
            .iter()
            .map(|(c, _)| c.clone())
            .collect::<Vec<_>>(),
    );
    base_checks.push(bveq(&ret_c, &skip_cond_ir));
    for (idx, (c, st)) in base_dag.ret_arms.iter().enumerate() {
        let hw_rets = extract_hw_returns(b_base, ir, st, &format!("sk_ret{idx}"));
        let mut conj: Vec<String> = full_ir
            .returns
            .iter()
            .zip(&hw_rets)
            .enumerate()
            .map(|(k, (a, b))| {
                let rty = ir
                    .return_tys
                    .iter()
                    .copied()
                    .filter(|t| !t.is_mem_token())
                    .nth(k)
                    .unwrap_or(ElemTy::I64);
                val_eq_for_ty(a, b, rty)
            })
            .collect();
        for (bi, decl) in ir.bufs.iter().enumerate() {
            if matches!(decl.access, BufAccess::MutNoAlias) && st.mems[bi] != full_ir.final_mems[bi]
            {
                conj.push(bveq(&st.mems[bi], &full_ir.final_mems[bi]));
            }
        }
        base_checks.push(smt_ite(c, &smt_and(&conj), "true"));
    }
    Ok(None)
}
