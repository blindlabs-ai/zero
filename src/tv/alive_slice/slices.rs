//! Explicit Alive2 `(value, poison/trap)` RVSDG-to-`QF_BV` encoder.

use std::collections::{BTreeMap, HashSet};

use crate::ir::{ElemTy, Function, Node, NodeId, Op, RegionId};
use crate::tv::smt2::{
    SmtBuilder, TvError, arr_select, arr_store, bv_cmp_pred, bv_cmp_u64, bv_i128, bv_u64, bvand,
    bveq, bvne, bvnot, bvor, bvsge, bvslt, bvxor, combine_smt_and, smt_ite, smt_not, smt_or,
};

use super::scc_contract::{AliveCalleeSummary, encode_host_effect_call};
use super::width_prefilter::{
    active_bits_for, cast_at_carrier, encode_extended_scalar_op, encode_int_binop_lattice,
    extend_to_carrier,
};
use super::{
    AliveInputs, CallSiteRecord, EncodedAliveState, LatticeBinOp, SymVal, WrapFlags,
    assert_domain_at_carrier,
};

fn bounds_oob_pred(idx: &str, len: &str, bits: u16) -> String {
    smt_or(&[bvslt(idx, &bv_u64(0, bits)), bvsge(idx, len)])
}

struct AliveEncodeCtx<'a> {
    builder: &'a mut SmtBuilder,
    func: &'a Function,
    prefix: &'a str,
    inputs: &'a AliveInputs,
    bits: u16,
    max_unroll: usize,
    summaries: &'a BTreeMap<u16, AliveCalleeSummary>,
    env: BTreeMap<NodeId, SymVal>,
    mems: Vec<String>,
    tuple_outs: BTreeMap<NodeId, Vec<SymVal>>,
    bounds_preconds: Vec<String>,
    call_sites: Vec<CallSiteRecord>,
    bool_atoms: HashSet<String>,
}

impl<'a> AliveEncodeCtx<'a> {
    fn sym(&self, val_smt: String, poison_smt: String) -> SymVal {
        SymVal {
            bits: self.bits,
            val_smt,
            poison_smt,
        }
    }

    fn zero_sym(&self) -> SymVal {
        self.sym(bv_u64(0, self.bits), "false".to_owned())
    }

    fn get_val(&self, id: NodeId, user: NodeId) -> Result<SymVal, TvError> {
        self.env.get(&id).cloned().ok_or_else(|| {
            TvError::InvalidIr(format!("node {user} references undefined operand {id}"))
        })
    }

    fn define_bool(&mut self, tag: &str, pred: &str) -> String {
        if pred == "true" || pred == "false" || self.bool_atoms.contains(pred) {
            return pred.to_owned();
        }
        let name = self.builder.define_bv(tag, 1, &smt_ite(pred, "#b1", "#b0"));
        if name == "#b1" || name == "(_ bv1 1)" {
            "true".to_owned()
        } else if name == "#b0" || name == "(_ bv0 1)" {
            "false".to_owned()
        } else {
            let eq = bveq("#b1", &name);
            self.bool_atoms.insert(eq.clone());
            eq
        }
    }

    fn sym_def(&mut self, tag: &str, val_smt: &str, poison_smt: &str) -> SymVal {
        let v = self.builder.define_bv(tag, self.bits, val_smt);
        let p = self.define_bool(&format!("{tag}_p"), poison_smt);
        self.sym(v, p)
    }

    fn record_ub(&mut self, tag: &str, region_ub: &mut String, cond: &str) {
        if cond != "false" {
            let combined = smt_or(&[region_ub.clone(), cond.to_owned()]);
            *region_ub = self.define_bool(tag, &combined);
        }
    }

    fn encode_bin_lattice(
        &mut self,
        node: &Node,
        op: LatticeBinOp,
        a: NodeId,
        b: NodeId,
        region_ub: &mut String,
    ) -> Result<SymVal, TvError> {
        let (sa, sb) = (self.get_val(a, node.id)?, self.get_val(b, node.id)?);
        let w = active_bits_for(node.ty, self.bits);
        let flags = WrapFlags::from_node(node.checked_overflow, node.ty);
        let raw = encode_int_binop_lattice(op, flags, w, &sa, &sb);
        let val = cast_at_carrier(
            &extend_to_carrier(&raw.val_smt, w, self.bits, node.ty.is_signed()),
            node.ty,
            self.bits,
        );
        let res = self.sym_def(
            &format!("{}_n{}", self.prefix, node.id),
            &val,
            &raw.poison_smt,
        );
        if node.checked_overflow {
            self.record_ub(
                &format!("{}_ub{}", self.prefix, node.id),
                region_ub,
                &res.poison_smt,
            );
        }
        Ok(res)
    }

    fn encode_buf_mem_op(
        &mut self,
        node: &Node,
        buf: u8,
        idx: NodeId,
        store_val: Option<NodeId>,
        region_ub: &mut String,
    ) -> Result<SymVal, TvError> {
        let nid = node.id;
        let b_idx = usize::from(buf);
        let decl = self
            .func
            .bufs
            .get(b_idx)
            .ok_or_else(|| TvError::InvalidIr(format!("missing buf {buf} at {nid}")))?;
        let slot = *self
            .inputs
            .buf_to_group_slot
            .get(b_idx)
            .ok_or_else(|| TvError::InvalidIr(format!("missing group slot {buf}")))?;
        let si = self.get_val(idx, nid)?;
        let oob = bounds_oob_pred(&si.val_smt, &self.inputs.buf_lens[b_idx], self.bits);
        if let Some(vid) = store_val {
            let sv = self.get_val(vid, nid)?;
            self.record_ub(
                &format!("{}_ub{nid}", self.prefix),
                region_ub,
                &smt_or(&[si.poison_smt, sv.poison_smt, oob]),
            );
            let stored = cast_at_carrier(&sv.val_smt, decl.elem_ty, self.bits);
            let next_m = arr_store(&self.mems[slot], &si.val_smt, &stored);
            self.mems[slot] = self
                .builder
                .define_array(&format!("{}_st{nid}_g{slot}", self.prefix), &next_m);
            Ok(self.zero_sym())
        } else {
            self.record_ub(
                &format!("{}_ub{nid}", self.prefix),
                region_ub,
                &smt_or(&[si.poison_smt, oob]),
            );
            let raw = arr_select(&self.mems[slot], &si.val_smt);
            let elem = cast_at_carrier(&raw, decl.elem_ty, self.bits);
            let loaded =
                self.builder
                    .define_bv(&format!("{}_ld{nid}", self.prefix), self.bits, &elem);
            let dom = decl.domain.meet(decl.elem_ty.natural_domain());
            assert_domain_at_carrier(self.builder, &loaded, decl.elem_ty, dom, self.bits);
            Ok(self.sym(loaded, "false".to_owned()))
        }
    }

    fn encode_scalar(&mut self, node: &Node, region_ub: &mut String) -> Result<SymVal, TvError> {
        let (nid, bits) = (node.id, self.bits);
        match &node.op {
            Op::ConstInt(c) => {
                let v = cast_at_carrier(&bv_i128(i128::from(*c), bits), node.ty, bits);
                Ok(self.sym(v, "false".to_owned()))
            }
            Op::ConstF32(_) | Op::ConstF64(_) | Op::FSqrt(_) => Err(TvError::UnsupportedIr(format!(
                "float op at {nid} outside QF_BV"
            ))),
            Op::MemInit
            | Op::BufPtr(_)
            | Op::Alloc { .. }
            | Op::Free { .. }
            | Op::Init { .. }
            | Op::CheckGen { .. } => Ok(self.zero_sym()),
            Op::SliceLen(buf) => {
                let len = self
                    .inputs
                    .buf_lens
                    .get(usize::from(*buf))
                    .cloned()
                    .ok_or_else(|| TvError::InvalidIr(format!("missing SliceLen buf {buf}")))?;
                Ok(self.sym(len, "false".to_owned()))
            }
            Op::BoundsCheck { idx, len } => {
                let (si, sl) = (self.get_val(*idx, nid)?, self.get_val(*len, nid)?);
                let oob = bounds_oob_pred(&si.val_smt, &sl.val_smt, bits);
                self.record_ub(
                    &format!("{}_ub{nid}", self.prefix),
                    region_ub,
                    &smt_or(&[si.poison_smt, sl.poison_smt, oob]),
                );
                Ok(self.sym(si.val_smt, "false".to_owned()))
            }
            Op::SafetyAssert { cond, .. } => {
                let sc = self.get_val(*cond, nid)?;
                self.record_ub(
                    &format!("{}_ub{nid}", self.prefix),
                    region_ub,
                    &smt_or(&[sc.poison_smt, bveq(&sc.val_smt, &bv_u64(0, bits))]),
                );
                Ok(self.zero_sym())
            }
            Op::Load { buf, idx, .. } => self.encode_buf_mem_op(node, *buf, *idx, None, region_ub),
            Op::Store { buf, idx, val, .. } => {
                self.encode_buf_mem_op(node, *buf, *idx, Some(*val), region_ub)
            }
            Op::HostEffect { args, .. } => {
                let mut arg_syms = Vec::with_capacity(args.len());
                for &aid in args {
                    arg_syms.push(self.get_val(aid, nid)?);
                }
                let (sv, ub) = encode_host_effect_call(
                    self.builder,
                    self.inputs,
                    self.summaries,
                    self.prefix,
                    node,
                    &arg_syms,
                    &mut self.call_sites,
                )?;
                self.record_ub(&format!("{}_ub{nid}", self.prefix), region_ub, &ub);
                Ok(sv)
            }
            Op::Add(a, b) => self.encode_bin_lattice(node, LatticeBinOp::Add, *a, *b, region_ub),
            Op::Sub(a, b) => self.encode_bin_lattice(node, LatticeBinOp::Sub, *a, *b, region_ub),
            Op::Mul(a, b) => self.encode_bin_lattice(node, LatticeBinOp::Mul, *a, *b, region_ub),
            Op::BitAnd(a, b) | Op::BitOr(a, b) | Op::BitXor(a, b) => {
                let (sa, sb) = (self.get_val(*a, nid)?, self.get_val(*b, nid)?);
                let raw = match &node.op {
                    Op::BitAnd(..) => bvand(&sa.val_smt, &sb.val_smt),
                    Op::BitOr(..) => bvor(&sa.val_smt, &sb.val_smt),
                    Op::BitXor(..) => bvxor(&sa.val_smt, &sb.val_smt),
                    _ => unreachable!(),
                };
                Ok(self.sym_def(
                    &format!("{}_n{nid}", self.prefix),
                    &cast_at_carrier(&raw, node.ty, bits),
                    &smt_or(&[sa.poison_smt, sb.poison_smt]),
                ))
            }
            Op::BitNot(a) => {
                let sa = self.get_val(*a, nid)?;
                Ok(self.sym_def(
                    &format!("{}_n{nid}", self.prefix),
                    &cast_at_carrier(&bvnot(&sa.val_smt), node.ty, bits),
                    &sa.poison_smt,
                ))
            }
            Op::Cmp(k, a, b) => {
                let (sa, sb) = (self.get_val(*a, nid)?, self.get_val(*b, nid)?);
                let val = if bits == 64 {
                    bv_cmp_u64(*k, &sa.val_smt, &sb.val_smt)
                } else {
                    smt_ite(
                        &bv_cmp_pred(*k, &sa.val_smt, &sb.val_smt),
                        &bv_u64(1, bits),
                        &bv_u64(0, bits),
                    )
                };
                Ok(self.sym_def(
                    &format!("{}_n{nid}", self.prefix),
                    &val,
                    &smt_or(&[sa.poison_smt, sb.poison_smt]),
                ))
            }
            Op::Select { cond, t_val, f_val } => {
                let (sc, st, sf) = (
                    self.get_val(*cond, nid)?,
                    self.get_val(*t_val, nid)?,
                    self.get_val(*f_val, nid)?,
                );
                let nz = self.define_bool(
                    &format!("{}_n{nid}_c", self.prefix),
                    &bvne(&sc.val_smt, &bv_u64(0, bits)),
                );
                let val = smt_ite(&nz, &st.val_smt, &sf.val_smt);
                let p = smt_or(&[sc.poison_smt, smt_ite(&nz, &st.poison_smt, &sf.poison_smt)]);
                Ok(self.sym_def(&format!("{}_n{nid}", self.prefix), &val, &p))
            }
            Op::Cast { val, to, .. } => {
                let sv = self.get_val(*val, nid)?;
                Ok(self.sym_def(
                    &format!("{}_n{nid}", self.prefix),
                    &cast_at_carrier(&sv.val_smt, *to, bits),
                    &sv.poison_smt,
                ))
            }
            Op::Broadcast { val, .. } | Op::Shuffle { lhs: val, .. } => self.get_val(*val, nid),
            Op::Neg(a)
            | Op::Popcnt(a)
            | Op::Tzcnt(a)
            | Op::Lzcnt(a)
            | Op::Abs(a)
            | Op::BarrettDiv { val: a, .. }
            | Op::MersenneRem { val: a, .. }
            | Op::NarrowPack { lhs: a, .. } => {
                let args = [self.get_val(*a, nid)?];
                let sv = encode_extended_scalar_op(self.builder, node, &args, bits, region_ub)?;
                *region_ub = self.define_bool(&format!("{}_ub{nid}", self.prefix), region_ub);
                Ok(self.sym_def(
                    &format!("{}_n{nid}", self.prefix),
                    &sv.val_smt,
                    &sv.poison_smt,
                ))
            }
            Op::Div(a, b)
            | Op::Rem(a, b)
            | Op::Shl(a, b)
            | Op::Shr(a, b)
            | Op::Ushr(a, b)
            | Op::Min(a, b)
            | Op::Max(a, b) => {
                let args = [self.get_val(*a, nid)?, self.get_val(*b, nid)?];
                let sv = encode_extended_scalar_op(self.builder, node, &args, bits, region_ub)?;
                *region_ub = self.define_bool(&format!("{}_ub{nid}", self.prefix), region_ub);
                Ok(self.sym_def(
                    &format!("{}_n{nid}", self.prefix),
                    &sv.val_smt,
                    &sv.poison_smt,
                ))
            }
            Op::Fma(a, b, c) => {
                let args = [
                    self.get_val(*a, nid)?,
                    self.get_val(*b, nid)?,
                    self.get_val(*c, nid)?,
                ];
                let sv = encode_extended_scalar_op(self.builder, node, &args, bits, region_ub)?;
                *region_ub = self.define_bool(&format!("{}_ub{nid}", self.prefix), region_ub);
                Ok(self.sym_def(
                    &format!("{}_n{nid}", self.prefix),
                    &sv.val_smt,
                    &sv.poison_smt,
                ))
            }
            Op::RegionArg { .. } | Op::Gamma { .. } | Op::Theta { .. } | Op::Project { .. } => {
                unreachable!("handled in encode_region")
            }
        }
    }

    fn encode_gamma(
        &mut self,
        nid: NodeId,
        pred: NodeId,
        g_inputs: &[NodeId],
        branches: &[RegionId],
        output_tys: &[ElemTy],
    ) -> Result<String, TvError> {
        if branches.is_empty() {
            return Err(TvError::InvalidIr(format!("Gamma {nid} has no branches")));
        }
        let bits = self.bits;
        let sp = self.get_val(pred, nid)?;
        let mut init_args = Vec::with_capacity(g_inputs.len());
        for &inp in g_inputs {
            init_args.push(self.get_val(inp, nid)?);
        }
        let saved_mems = self.mems.clone();
        let (mut br_outs, mut br_mems, mut br_ubs) = (Vec::new(), Vec::new(), Vec::new());

        for &br_rid in branches {
            self.mems = saved_mems.clone();
            for (slot, &arg_id) in self.func.regions[br_rid].arguments.iter().enumerate() {
                let v = init_args
                    .get(slot)
                    .cloned()
                    .ok_or_else(|| TvError::InvalidIr(format!("Gamma {nid} missing arg {slot}")))?;
                self.env.insert(arg_id, v);
            }
            let (outs, br_ub) = self.encode_region(br_rid)?;
            br_outs.push(outs);
            br_mems.push(self.mems.clone());
            br_ubs.push(br_ub);
        }

        let mut merged_outs = Vec::with_capacity(output_tys.len());
        for i in 0..output_tys.len() {
            let last = br_outs
                .last()
                .and_then(|v| v.get(i))
                .cloned()
                .ok_or_else(|| TvError::InvalidIr(format!("Gamma {nid} missing output {i}")))?;
            let (mut val_e, mut poison_e) = (last.val_smt, last.poison_smt);
            for k in (0..branches.len().saturating_sub(1)).rev() {
                let cond = bveq(&sp.val_smt, &bv_u64(k as u64, bits));
                val_e = smt_ite(&cond, &br_outs[k][i].val_smt, &val_e);
                poison_e = smt_ite(&cond, &br_outs[k][i].poison_smt, &poison_e);
            }
            let defined =
                self.builder
                    .define_bv(&format!("{}_gm{nid}_o{i}", self.prefix), bits, &val_e);
            let poison_def = self.define_bool(&format!("{}_gm{nid}_p{i}", self.prefix), &poison_e);
            merged_outs.push(self.sym(defined, poison_def));
        }
        self.tuple_outs.insert(nid, merged_outs);

        for slot in 0..saved_mems.len() {
            let mut m_e = br_mems.last().unwrap()[slot].clone();
            for k in (0..branches.len().saturating_sub(1)).rev() {
                let cond = bveq(&sp.val_smt, &bv_u64(k as u64, bits));
                m_e = smt_ite(&cond, &br_mems[k][slot], &m_e);
            }
            self.mems[slot] = self
                .builder
                .define_array(&format!("{}_gm{nid}_m{slot}", self.prefix), &m_e);
        }

        let mut ub_e = br_ubs.last().cloned().unwrap_or_else(|| "false".to_owned());
        for k in (0..branches.len().saturating_sub(1)).rev() {
            let cond = bveq(&sp.val_smt, &bv_u64(k as u64, bits));
            ub_e = smt_ite(&cond, &br_ubs[k], &ub_e);
        }
        Ok(self.define_bool(
            &format!("{}_gm{nid}_ub", self.prefix),
            &smt_or(&[sp.poison_smt, ub_e]),
        ))
    }

    fn encode_theta(
        &mut self,
        nid: NodeId,
        t_inputs: &[NodeId],
        body: RegionId,
        output_tys: &[ElemTy],
    ) -> Result<String, TvError> {
        let bits = self.bits;
        let mut state = Vec::with_capacity(t_inputs.len());
        for &inp in t_inputs {
            state.push(self.get_val(inp, nid)?);
        }
        let (mut active, mut theta_ub) = ("true".to_owned(), "false".to_owned());
        for step in 0..self.max_unroll.max(1) {
            let pre_mems = self.mems.clone();
            for (slot, &arg_id) in self.func.regions[body].arguments.iter().enumerate() {
                let v = state
                    .get(slot)
                    .cloned()
                    .ok_or_else(|| TvError::InvalidIr(format!("Theta {nid} missing arg {slot}")))?;
                self.env.insert(arg_id, v);
            }
            let (b_outs, b_ub) = self.encode_region(body)?;
            let cont = b_outs
                .first()
                .ok_or_else(|| TvError::InvalidIr(format!("Theta {nid} empty body")))?;
            self.record_ub(
                &format!("{}_th{nid}_s{step}_ub0", self.prefix),
                &mut theta_ub,
                &combine_smt_and(&active, &b_ub),
            );
            self.record_ub(
                &format!("{}_th{nid}_s{step}_ub1", self.prefix),
                &mut theta_ub,
                &combine_smt_and(&active, &cont.poison_smt),
            );
            for slot in 0..pre_mems.len() {
                let nm = smt_ite(&active, &self.mems[slot], &pre_mems[slot]);
                self.mems[slot] = self
                    .builder
                    .define_array(&format!("{}_th{nid}_s{step}_m{slot}", self.prefix), &nm);
            }
            for (i, cur) in state.iter_mut().enumerate() {
                if let Some(next_v) = b_outs.get(i + 1) {
                    let nv = smt_ite(&active, &next_v.val_smt, &cur.val_smt);
                    cur.val_smt = self.builder.define_bv(
                        &format!("{}_th{nid}_s{step}_o{i}", self.prefix),
                        bits,
                        &nv,
                    );
                    let np = smt_ite(&active, &next_v.poison_smt, &cur.poison_smt);
                    cur.poison_smt =
                        self.define_bool(&format!("{}_th{nid}_s{step}_p{i}", self.prefix), &np);
                }
            }
            let next_act = combine_smt_and(&active, &bvne(&cont.val_smt, &bv_u64(0, bits)));
            active = self.define_bool(&format!("{}_th{nid}_s{step}_act", self.prefix), &next_act);
        }
        self.bounds_preconds.push(smt_not(&active));
        let outs = (0..output_tys.len())
            .map(|i| state.get(i).cloned().unwrap_or_else(|| self.zero_sym()))
            .collect();
        self.tuple_outs.insert(nid, outs);
        Ok(theta_ub)
    }

    fn encode_region(&mut self, region_id: RegionId) -> Result<(Vec<SymVal>, String), TvError> {
        let node_ids = self.func.regions[region_id].nodes.clone();
        let mut region_ub = "false".to_owned();
        for nid in node_ids {
            let node = &self.func.nodes[nid];
            let val = match &node.op {
                Op::RegionArg { .. } => continue,
                Op::Gamma {
                    pred,
                    inputs,
                    branches,
                    output_tys,
                } => {
                    let g_ub = self.encode_gamma(nid, *pred, inputs, branches, output_tys)?;
                    self.record_ub(&format!("{}_ub{nid}", self.prefix), &mut region_ub, &g_ub);
                    self.zero_sym()
                }
                Op::Theta {
                    inputs,
                    body,
                    output_tys,
                } => {
                    let t_ub = self.encode_theta(nid, inputs, *body, output_tys)?;
                    self.record_ub(&format!("{}_ub{nid}", self.prefix), &mut region_ub, &t_ub);
                    self.zero_sym()
                }
                Op::Project { owner, index } => self
                    .tuple_outs
                    .get(owner)
                    .and_then(|v| v.get(*index))
                    .cloned()
                    .ok_or_else(|| {
                        TvError::InvalidIr(format!("Project {nid} invalid {owner}:{index}"))
                    })?,
                _ => self.encode_scalar(node, &mut region_ub)?,
            };
            self.env.insert(nid, val);
        }
        let result_ids = self.func.regions[region_id].results.clone();
        let mut results = Vec::with_capacity(result_ids.len());
        for rid in result_ids {
            results.push(self.get_val(rid, rid)?);
        }
        Ok((results, region_ub))
    }
}

/// Encodes an RVSDG `Function` into Alive2 `(value, poison, immediate_ub, mem)`.
pub fn encode_alive_function(
    builder: &mut SmtBuilder,
    func: &Function,
    prefix: &str,
    inputs: &AliveInputs,
    max_unroll: usize,
    summaries: &BTreeMap<u16, AliveCalleeSummary>,
) -> Result<EncodedAliveState, TvError> {
    let mut ctx = AliveEncodeCtx {
        builder,
        func,
        prefix,
        inputs,
        bits: inputs.carrier_bits,
        max_unroll,
        summaries,
        env: BTreeMap::new(),
        mems: inputs.initial_group_mems.clone(),
        tuple_outs: BTreeMap::new(),
        bounds_preconds: Vec::new(),
        call_sites: Vec::new(),
        bool_atoms: HashSet::new(),
    };
    let mut s_idx = 0usize;
    for (idx, &arg_id) in func.regions[func.root_region].arguments.iter().enumerate() {
        let node = &func.nodes[arg_id];
        if func.params.get(idx).and_then(|p| p.buf).is_some() || node.ty.is_mem_token() {
            ctx.env.insert(arg_id, ctx.zero_sym());
        } else {
            let sym = inputs
                .scalar_args
                .get(s_idx)
                .cloned()
                .ok_or_else(|| TvError::InvalidIr("missing shared scalar input".to_owned()))?;
            s_idx += 1;
            ctx.env.insert(arg_id, ctx.sym(sym, "false".to_owned()));
        }
    }
    let (returns, immediate_ub) = ctx.encode_region(func.root_region)?;
    Ok(EncodedAliveState {
        returns,
        final_group_mems: ctx.mems,
        immediate_ub,
        bound_preconds: ctx.bounds_preconds,
        call_sites: ctx.call_sites,
    })
}
