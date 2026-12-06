//! Bit-accurate SMT-LIB2 `QF_BV` (and `QF_ABV` for buffer memory) symbolic
//! semantics for lowered x86-64 scalar and AVX2 256-bit `MachineInstr` blocks.

pub mod evex;
mod ops;

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    BlockLoweringWitness, ElemTy, EquivWitness, Function, MachineOp, MachineOperand, Op, PhysReg,
    RegClass, RegionKind,
};

use crate::tv::rvsdg_bv::{
    DEFAULT_MAX_THETA_UNROLL, EncodedFunctionBv, SharedBvInputs, allocate_shared_inputs,
    encode_function_bv_bounded_with_bounds, return_values_equal,
};
use crate::tv::smt2::{
    SmtBuilder, TvError, TvVerdict, arr_select, bv_i64, bv_u64, bvadd, bveq, bvne,
    cast_bv64_to_elem_ty, combine_smt_and, extract, smt_and, smt_ite, smt_not, smt_or, zero_extend,
};

#[derive(Clone)]
pub(super) struct MachineState {
    pub(super) gprs: BTreeMap<u8, String>,
    pub(super) vecs: BTreeMap<u8, String>,
    pub(super) mems: Vec<String>,
    pub(super) stack_slots: BTreeMap<u16, String>,
}

impl MachineState {
    fn lookup_reg(&self, reg: PhysReg) -> String {
        match reg.class {
            RegClass::Gpr => self
                .gprs
                .get(&reg.index)
                .cloned()
                .unwrap_or_else(|| bv_u64(0, 64)),
            RegClass::Vec => self
                .vecs
                .get(&reg.index)
                .cloned()
                .unwrap_or_else(|| bv_u64(0, 256)),
        }
    }

    pub(super) fn read_gpr(&self, reg: PhysReg, builder: &mut SmtBuilder, prefix: &str) -> String {
        let raw = self.lookup_reg(reg);
        if reg.class == RegClass::Gpr {
            raw
        } else {
            builder.define_bv(&format!("{prefix}_vlo"), 64, &extract(63, 0, &raw))
        }
    }

    pub(super) fn read_vec(&self, reg: PhysReg) -> String {
        let raw = self.lookup_reg(reg);
        if reg.class == RegClass::Vec {
            raw
        } else {
            zero_extend(192, &raw)
        }
    }

    pub(super) fn write_gpr(&mut self, reg: PhysReg, val64: String) {
        match reg.class {
            RegClass::Gpr => {
                self.gprs.insert(reg.index, val64);
            }
            RegClass::Vec => {
                self.vecs.insert(reg.index, zero_extend(192, &val64));
            }
        }
    }

    pub(super) fn write_vec(&mut self, reg: PhysReg, val256: String) {
        self.vecs.insert(reg.index, val256);
    }

    pub(super) fn eval_operand_64(
        &self,
        op: &MachineOperand,
        ir: &Function,
        inputs: &SharedBvInputs,
        builder: &mut SmtBuilder,
        prefix: &str,
    ) -> Result<String, TvError> {
        match *op {
            MachineOperand::Reg(r) => Ok(self.read_gpr(r, builder, prefix)),
            MachineOperand::Imm(c) => Ok(bv_i64(c, 64)),
            MachineOperand::StackSlot(slot) => {
                self.stack_slots.get(&slot).cloned().ok_or_else(|| {
                    TvError::LoweringStructure(format!("read of uninitialized StackSlot({slot})"))
                })
            }
            MachineOperand::Mem {
                buf,
                index,
                disp,
                elem_bytes,
            } => {
                if disp == -8 && index.is_none() && elem_bytes == 8 {
                    return inputs
                        .buf_lens
                        .get(usize::from(buf))
                        .cloned()
                        .ok_or_else(|| {
                            TvError::LoweringStructure(format!("missing SliceLen buffer {buf}"))
                        });
                }
                let b_idx = usize::from(buf);
                let decl = ir.bufs.get(b_idx).ok_or_else(|| {
                    TvError::LoweringStructure(format!("missing buffer {buf} in Mem operand"))
                })?;
                let mem = self.mems.get(b_idx).ok_or_else(|| {
                    TvError::LoweringStructure(format!("missing mem array for buffer {buf}"))
                })?;
                let base_idx = match index {
                    Some(r) => self.read_gpr(r, builder, prefix),
                    None => bv_u64(0, 64),
                };
                let elem_off = if disp != 0 && elem_bytes > 0 {
                    i64::from(disp) / i64::from(elem_bytes)
                } else {
                    0
                };
                let idx_bv = if elem_off == 0 {
                    base_idx
                } else {
                    bvadd(&base_idx, &bv_i64(elem_off, 64))
                };
                let raw = arr_select(mem, &idx_bv);
                let loaded = cast_bv64_to_elem_ty(&raw, decl.elem_ty);
                let sym = builder.define_bv(&format!("{prefix}_memop"), 64, &loaded);
                builder.assert_value_domain(
                    &sym,
                    decl.elem_ty,
                    decl.domain.meet(decl.elem_ty.natural_domain()),
                );
                Ok(sym)
            }
        }
    }
}

fn merge_states(
    builder: &mut SmtBuilder,
    prefix: &str,
    arms: &[(String, MachineState)],
) -> MachineState {
    if arms.len() == 1 {
        return arms[0].1.clone();
    }
    let mut all_gprs = BTreeSet::new();
    let mut all_vecs = BTreeSet::new();
    for (_, st) in arms {
        all_gprs.extend(st.gprs.keys().copied());
        all_vecs.extend(st.vecs.keys().copied());
    }
    let mem_count = arms.first().map_or(0, |(_, s)| s.mems.len());

    let mut gprs = BTreeMap::new();
    for g in all_gprs {
        let mut expr = arms
            .last()
            .and_then(|(_, s)| s.gprs.get(&g))
            .cloned()
            .unwrap_or_else(|| bv_u64(0, 64));
        for (cond, st) in arms[..arms.len() - 1].iter().rev() {
            let v = st.gprs.get(&g).cloned().unwrap_or_else(|| bv_u64(0, 64));
            expr = smt_ite(cond, &v, &expr);
        }
        let sym = builder.define_bv(&format!("{prefix}_mg_g{g}"), 64, &expr);
        gprs.insert(g, sym);
    }

    let mut vecs = BTreeMap::new();
    for vreg in all_vecs {
        let mut expr = arms
            .last()
            .and_then(|(_, s)| s.vecs.get(&vreg))
            .cloned()
            .unwrap_or_else(|| bv_u64(0, 256));
        for (cond, st) in arms[..arms.len() - 1].iter().rev() {
            let v = st
                .vecs
                .get(&vreg)
                .cloned()
                .unwrap_or_else(|| bv_u64(0, 256));
            expr = smt_ite(cond, &v, &expr);
        }
        let sym = builder.define_bv(&format!("{prefix}_mg_v{vreg}"), 256, &expr);
        vecs.insert(vreg, sym);
    }

    let mut mems = Vec::with_capacity(mem_count);
    for m in 0..mem_count {
        let mut expr = arms
            .last()
            .map(|(_, s)| s.mems[m].clone())
            .unwrap_or_else(|| "true".to_owned());
        for (cond, st) in arms[..arms.len() - 1].iter().rev() {
            expr = smt_ite(cond, &st.mems[m], &expr);
        }
        let has_mem = arms.iter().any(|(_, s)| s.mems[m] != arms[0].1.mems[m]);
        if has_mem {
            mems.push(builder.define_array(&format!("{prefix}_mg_m{m}"), &expr));
        } else {
            mems.push(arms[0].1.mems[m].clone());
        }
    }

    // Only keep stack slots initialized on all incoming arms (fail-closed otherwise).
    let mut stack_slots = BTreeMap::new();
    if let Some((_, first)) = arms.first() {
        for (&slot, first_val) in &first.stack_slots {
            if arms.iter().all(|(_, s)| s.stack_slots.contains_key(&slot)) {
                if arms
                    .iter()
                    .all(|(_, s)| s.stack_slots.get(&slot) == Some(first_val))
                {
                    stack_slots.insert(slot, first_val.clone());
                } else {
                    let mut expr = arms
                        .last()
                        .and_then(|(_, s)| s.stack_slots.get(&slot))
                        .cloned()
                        .unwrap_or_else(|| bv_u64(0, 64));
                    for (cond, st) in arms[..arms.len() - 1].iter().rev() {
                        if let Some(v) = st.stack_slots.get(&slot) {
                            expr = smt_ite(cond, v, &expr);
                        }
                    }
                    let sym = builder.define_bv(&format!("{prefix}_mg_ss{slot}"), 64, &expr);
                    stack_slots.insert(slot, sym);
                }
            }
        }
    }

    MachineState {
        gprs,
        vecs,
        mems,
        stack_slots,
    }
}

/// Encodes an acyclic lowered `EquivWitness` machine-instruction block graph
/// into `QF_BV` (or `QF_ABV` when memory ops are present) over `inputs`.
pub fn encode_lowering_bv(
    builder: &mut SmtBuilder,
    ir: &Function,
    equiv: &EquivWitness,
    prefix: &str,
    inputs: &SharedBvInputs,
) -> Result<EncodedFunctionBv, TvError> {
    if equiv.blocks.is_empty() {
        return Err(TvError::LoweringStructure(
            "EquivWitness contains zero basic blocks".to_owned(),
        ));
    }

    let mut id_to_idx = BTreeMap::new();
    for (idx, blk) in equiv.blocks.iter().enumerate() {
        id_to_idx.insert(blk.block_id, idx);
    }

    let mut init_gprs = BTreeMap::new();
    let mut init_vecs = BTreeMap::new();
    let root = &ir.regions[ir.root_region];
    let mut abi_idx = 0usize;
    for b_id in 0..ir.bufs.len() {
        let uses_buf =
            equiv.reg_map.buf_regs.is_empty() || equiv.reg_map.buf_regs.contains_key(&(b_id as u8));
        if uses_buf {
            abi_idx += 1;
        }
        if ir.bufs[b_id].known_len().is_none() {
            abi_idx += 1;
        }
    }
    let has_stack_arg_load = |target_idx: usize| -> bool {
        equiv.blocks.iter().any(|blk| {
            blk.instrs.iter().any(|ins| {
                matches!(
                    ins.op,
                    MachineOp::StackArgLoad { arg_index, .. }
                        if usize::from(arg_index) == target_idx
                )
            })
        })
    };
    let mut s_idx = 0usize;
    for (idx, &arg_id) in root.arguments.iter().enumerate() {
        let node = &ir.nodes[arg_id];
        let is_buf = ir.params.get(idx).and_then(|p| p.buf).is_some() || node.ty.is_mem_token();
        if is_buf {
            continue;
        }
        let arg_sym = inputs.scalar_args.get(s_idx).ok_or_else(|| {
            TvError::LoweringStructure(format!("scalar parameter {s_idx} missing from inputs"))
        })?;
        if let Some(reg) = equiv.reg_map.assignments.get(&arg_id) {
            match reg.class {
                RegClass::Gpr => {
                    init_gprs.insert(reg.index, arg_sym.clone());
                }
                RegClass::Vec => {
                    init_vecs.insert(reg.index, zero_extend(192, arg_sym));
                }
            }
        } else if abi_idx >= 6 && has_stack_arg_load(abi_idx) {
            // Parameter arrives on the System V stack and is loaded by StackArgLoad.
        } else {
            return Err(TvError::LoweringStructure(format!(
                "parameter node {arg_id} missing from EquivWitness.reg_map.assignments"
            )));
        }
        abi_idx += 1;
        s_idx += 1;
    }

    for &(_, imm, reg) in &equiv.reg_map.hoisted_consts {
        match reg.class {
            RegClass::Gpr => {
                init_gprs.insert(reg.index, bv_i64(imm, 64));
            }
            RegClass::Vec => {
                init_vecs.insert(reg.index, zero_extend(192, &bv_i64(imm, 64)));
            }
        }
    }

    let entry_id = equiv.blocks[0].block_id;
    let topo = topo_order_acyclic(&equiv.blocks, &id_to_idx, entry_id)?;

    let mut incoming: BTreeMap<usize, Vec<(String, MachineState)>> = BTreeMap::new();
    incoming.insert(
        entry_id,
        vec![(
            "true".to_owned(),
            MachineState {
                gprs: init_gprs,
                vecs: init_vecs,
                mems: inputs.initial_mems.clone(),
                stack_slots: BTreeMap::new(),
            },
        )],
    );

    let mut ret_arms: Vec<(String, Vec<String>, Vec<String>)> = Vec::new();
    let mut step_counter = 0usize;

    for blk_id in topo {
        let Some(arms) = incoming.remove(&blk_id) else {
            continue;
        };
        let blk = &equiv.blocks[id_to_idx[&blk_id]];
        let mut path_cond = if arms.len() == 1 {
            arms[0].0.clone()
        } else {
            let conds: Vec<String> = arms.iter().map(|(c, _)| c.clone()).collect();
            smt_or(&conds)
        };
        let mut state = merge_states(builder, &format!("{prefix}_b{blk_id}"), &arms);
        let mut terminated = false;

        for instr in &blk.instrs {
            step_counter += 1;
            let tag = format!("{prefix}_b{blk_id}_i{step_counter}");
            match &instr.op {
                MachineOp::BranchIf { cond, target_block } => {
                    let target_idx = id_to_idx.get(target_block).ok_or_else(|| {
                        TvError::LoweringStructure(format!(
                            "BranchIf targets unknown block {target_block}"
                        ))
                    })?;
                    let target_blk = &equiv.blocks[*target_idx];
                    let cond_val = state.read_gpr(*cond, builder, &tag);
                    let branch_on_zero = ir.regions.get(target_blk.region).is_some_and(|r| {
                        matches!(r.kind, RegionKind::GammaBranch { branch_idx: 0, .. })
                    });
                    let taken_local = if branch_on_zero {
                        bveq(&cond_val, &bv_u64(0, 64))
                    } else {
                        bvne(&cond_val, &bv_u64(0, 64))
                    };
                    let taken_cond = combine_cond(&path_cond, &taken_local);
                    incoming
                        .entry(*target_block)
                        .or_default()
                        .push((taken_cond, state.clone()));
                    let fall_local = smt_not(&taken_local);
                    path_cond = combine_cond(&path_cond, &fall_local);
                }
                MachineOp::CmpBranch {
                    kind,
                    lhs,
                    rhs,
                    target_block,
                } => {
                    if !id_to_idx.contains_key(target_block) {
                        return Err(TvError::LoweringStructure(format!(
                            "CmpBranch targets unknown block {target_block}"
                        )));
                    }
                    let l64 = state.read_gpr(*lhs, builder, &format!("{tag}_l"));
                    let r64 =
                        state.eval_operand_64(rhs, ir, inputs, builder, &format!("{tag}_r"))?;
                    let taken_local = crate::tv::smt2::bv_cmp_pred(*kind, &l64, &r64);
                    let taken_cond = combine_cond(&path_cond, &taken_local);
                    incoming
                        .entry(*target_block)
                        .or_default()
                        .push((taken_cond, state.clone()));
                    let fall_local = smt_not(&taken_local);
                    path_cond = combine_cond(&path_cond, &fall_local);
                }
                MachineOp::Jump { target_block } => {
                    if !id_to_idx.contains_key(target_block) {
                        return Err(TvError::LoweringStructure(format!(
                            "Jump targets unknown block {target_block}"
                        )));
                    }
                    incoming
                        .entry(*target_block)
                        .or_default()
                        .push((path_cond.clone(), state.clone()));
                    terminated = true;
                    break;
                }
                MachineOp::Ret { vals } => {
                    let mut ret_exprs = Vec::with_capacity(vals.len());
                    for (r_idx, &r) in vals.iter().enumerate() {
                        ret_exprs.push(state.read_gpr(r, builder, &format!("{tag}_r{r_idx}")));
                    }
                    ret_arms.push((path_cond.clone(), ret_exprs, state.mems.clone()));
                    terminated = true;
                    break;
                }
                _ => {
                    ops::apply_machine_op(
                        builder,
                        ir,
                        &equiv.reg_map.buf_regs,
                        inputs,
                        &mut state,
                        instr,
                        &tag,
                    )?;
                }
            }
        }

        if !terminated {
            if let Some(next_blk) = equiv.blocks.get(id_to_idx[&blk_id] + 1) {
                incoming
                    .entry(next_blk.block_id)
                    .or_default()
                    .push((path_cond, state));
            } else {
                return Err(TvError::LoweringStructure(format!(
                    "block {blk_id} fell off end without Ret or Jump"
                )));
            }
        }
    }

    if ret_arms.is_empty() {
        return Err(TvError::LoweringStructure(
            "lowered CFG has no reachable Ret instruction".to_owned(),
        ));
    }
    if ret_arms.len() == 1 {
        return Ok(EncodedFunctionBv {
            returns: ret_arms[0].1.clone(),
            final_mems: ret_arms[0].2.clone(),
        });
    }

    let ret_len = ret_arms[0].1.len();
    for arm in &ret_arms {
        if arm.1.len() != ret_len {
            return Err(TvError::LoweringStructure(
                "inconsistent Ret arity across CFG paths".to_owned(),
            ));
        }
    }
    let mut returns = Vec::with_capacity(ret_len);
    for slot in 0..ret_len {
        let mut expr = ret_arms
            .last()
            .map(|a| a.1[slot].clone())
            .unwrap_or_default();
        for (cond, vals, _) in ret_arms[..ret_arms.len() - 1].iter().rev() {
            expr = smt_ite(cond, &vals[slot], &expr);
        }
        returns.push(builder.define_bv(&format!("{prefix}_ret_{slot}"), 64, &expr));
    }

    let mem_len = ret_arms[0].2.len();
    let mut final_mems = Vec::with_capacity(mem_len);
    for m_idx in 0..mem_len {
        let all_same = ret_arms
            .iter()
            .all(|(_, _, ms)| ms[m_idx] == ret_arms[0].2[m_idx]);
        if all_same {
            final_mems.push(ret_arms[0].2[m_idx].clone());
        } else {
            let mut expr = ret_arms
                .last()
                .map(|a| a.2[m_idx].clone())
                .unwrap_or_default();
            for (cond, _, ms) in ret_arms[..ret_arms.len() - 1].iter().rev() {
                expr = smt_ite(cond, &ms[m_idx], &expr);
            }
            final_mems.push(builder.define_array(&format!("{prefix}_ret_m{m_idx}"), &expr));
        }
    }

    Ok(EncodedFunctionBv {
        returns,
        final_mems,
    })
}

fn combine_cond(a: &str, b: &str) -> String {
    combine_smt_and(a, b)
}

fn topo_order_acyclic(
    blocks: &[BlockLoweringWitness],
    id_to_idx: &BTreeMap<usize, usize>,
    entry_id: usize,
) -> Result<Vec<usize>, TvError> {
    fn dfs(
        blk_id: usize,
        blocks: &[BlockLoweringWitness],
        id_to_idx: &BTreeMap<usize, usize>,
        visiting: &mut BTreeSet<usize>,
        visited: &mut BTreeSet<usize>,
        post: &mut Vec<usize>,
    ) -> Result<(), TvError> {
        if visited.contains(&blk_id) {
            return Ok(());
        }
        if !visiting.insert(blk_id) {
            return Err(TvError::UnsupportedIr(format!(
                "cyclic CFG back-edge reaching block {blk_id} requires loop invariant"
            )));
        }
        let idx = *id_to_idx.get(&blk_id).ok_or_else(|| {
            TvError::LoweringStructure(format!("edge targets missing block {blk_id}"))
        })?;
        let blk = &blocks[idx];
        let mut terminated = false;
        for instr in &blk.instrs {
            match &instr.op {
                MachineOp::BranchIf { target_block, .. }
                | MachineOp::CmpBranch { target_block, .. } => {
                    dfs(*target_block, blocks, id_to_idx, visiting, visited, post)?;
                }
                MachineOp::Jump { target_block } => {
                    dfs(*target_block, blocks, id_to_idx, visiting, visited, post)?;
                    terminated = true;
                    break;
                }
                MachineOp::Ret { .. } => {
                    terminated = true;
                    break;
                }
                _ => {}
            }
        }
        if !terminated && let Some(next_blk) = blocks.get(idx + 1) {
            dfs(
                next_blk.block_id,
                blocks,
                id_to_idx,
                visiting,
                visited,
                post,
            )?;
        }
        visiting.remove(&blk_id);
        visited.insert(blk_id);
        post.push(blk_id);
        Ok(())
    }

    let mut visiting = BTreeSet::new();
    let mut visited = BTreeSet::new();
    let mut post = Vec::new();
    dfs(
        entry_id,
        blocks,
        id_to_idx,
        &mut visiting,
        &mut visited,
        &mut post,
    )?;
    post.reverse();
    Ok(post)
}

/// Verifies via Z3 `QF_BV` (or `QF_ABV`) that the lowered machine-op register
/// transfers in `equiv` refine the RVSDG `ir` function bit-for-bit across all
/// inputs satisfying `ir`'s input `ValueDomain` preconditions.
pub fn validate_lowering_refinement(
    ir: &Function,
    equiv: &EquivWitness,
) -> Result<TvVerdict, TvError> {
    ir.validate()
        .map_err(|sig| TvError::InvalidIr(sig.to_string()))?;

    let mut builder = SmtBuilder::new();
    let inputs = allocate_shared_inputs(&mut builder, ir)?;
    let (ir_out, _, ir_bounds) = encode_function_bv_bounded_with_bounds(
        &mut builder,
        ir,
        "ir",
        &inputs,
        DEFAULT_MAX_THETA_UNROLL,
    )?;
    for pred in ir_bounds {
        builder.assert(&pred);
    }
    let asm_out = encode_lowering_bv(&mut builder, ir, equiv, "asm", &inputs)?;

    if ir_out.returns.len() != asm_out.returns.len() {
        return Err(TvError::LoweringStructure(format!(
            "return arity mismatch: IR {} != lowered {}",
            ir_out.returns.len(),
            asm_out.returns.len()
        )));
    }

    let mut eq_terms = Vec::with_capacity(ir_out.returns.len() + ir_out.final_mems.len());
    for (idx, (ir_ret, asm_ret)) in ir_out
        .returns
        .iter()
        .zip(asm_out.returns.iter())
        .enumerate()
    {
        let ty = ir.return_tys.get(idx).copied().unwrap_or(ElemTy::I64);
        if ty.is_mem_token() {
            continue;
        }
        eq_terms.push(return_values_equal(ir_ret, asm_ret, ty));
    }

    let uses_mem = ir.nodes.iter().any(|n| matches!(n.op, Op::Store { .. }))
        || equiv.blocks.iter().any(|b| {
            b.instrs
                .iter()
                .any(|i| matches!(i.op, MachineOp::Store { .. }))
        });
    if uses_mem {
        for (ir_mem, asm_mem) in ir_out.final_mems.iter().zip(asm_out.final_mems.iter()) {
            eq_terms.push(bveq(ir_mem, asm_mem));
        }
    }

    builder.assert(&smt_not(&smt_and(&eq_terms)));
    builder.check_sat()
}
