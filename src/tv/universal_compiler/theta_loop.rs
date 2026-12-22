// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Bounded counted `Op::Theta` loop lowering (with optional 2-branch `Op::Gamma` guard)
//! to real ARM64 `CBZ`/`CBNZ`/`B.cond` loops and Wasm32 `block`/`loop`/`br_if` loops,
//! certified via live Z3 `QF_BV` inductive-step translation validation + `ZICF0001`.

use std::collections::BTreeMap;

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionKind};
use crate::tv::arm64_machine::{Arm64Op, build_minimal_macho_arm64, decode_arm64_word, encode_arm64_op};
use crate::tv::is_compiled_from::{
    IcfTarget, IsCompiledFromCert, VerifiedZ3Witness, append_macho_icf_trailer,
    append_wasm_icf_section,
};
use crate::tv::universal_compiler::{
    ARM_REG_CMP_TMP, ARM_REG_ONE, emit_arm64_const_u64, emit_arm64_scalar_op, eval_cmp_u64,
    eval_region_nodes, lower_region_smt64, run_z3_smt2_unsat, smt_cmp_bv,
};
use crate::tv::wasm32_machine::{WasmExecOp, build_wasm32_module, decode_wasm_ops, encode_wasm_op};

struct ThetaShape {
    arity: usize,
    theta_inputs: Vec<NodeId>,
    body_region: usize,
    proj_index: usize,
    gamma_guard: Option<(CmpKind, NodeId, NodeId, NodeId)>,
}

fn extract_theta_shape(func: &Function) -> Result<ThetaShape, String> {
    func.validate().map_err(|e| format!("invalid RVSDG theta function: {e:?}"))?;
    if !func.bufs.is_empty() || func.return_tys != [ElemTy::I64] {
        return Err("theta compiler requires pure scalar function returning [I64]".into());
    }
    let root = &func.regions[func.root_region];
    if root.results.len() != 1 || func.params.len() > 8 {
        return Err("theta compiler requires <= 8 params and 1 result".into());
    }
    if let Op::Project { owner, index } = func.nodes[root.results[0]].op {
        if let Op::Theta { ref inputs, body, .. } = func.nodes[owner].op {
            if !matches!(func.regions[body].kind, RegionKind::ThetaBody { .. }) {
                return Err("Theta body region kind mismatch".into());
            }
            return Ok(ThetaShape {
                arity: func.params.len(),
                theta_inputs: inputs.clone(),
                body_region: body,
                proj_index: index,
                gamma_guard: None,
            });
        }
        if let Op::Gamma { pred, ref branches, ref inputs, .. } = func.nodes[owner].op {
            if branches.len() == 2 && index == 0 {
                let (gk, ca, cb) = match func.nodes[pred].op {
                    Op::Cmp(k @ (CmpKind::Lt | CmpKind::Ult | CmpKind::Ne | CmpKind::Eq), a, b) => (k, a, b),
                    Op::Cmp(other, _, _) => return Err(format!("Gamma guard supports Lt/Ult/Ne/Eq, got {other:?}")),
                    _ => return Err("Gamma guard pred must be Op::Cmp".into()),
                };
                let (br0, br1) = (&func.regions[branches[0]], &func.regions[branches[1]]);
                if br0.results.len() != 1 || br1.results.len() != 1 {
                    return Err("Gamma branches must yield 1 result".into());
                }
                let Op::Project { owner: th_owner, index: p_idx } = func.nodes[br1.results[0]].op else {
                    return Err("Gamma branch 1 must project Theta output".into());
                };
                let Op::Theta { inputs: ref th_inputs, body, .. } = func.nodes[th_owner].op else {
                    return Err("Gamma branch 1 owner must be Theta".into());
                };
                let mut resolved_inputs = Vec::with_capacity(th_inputs.len());
                for &ti in th_inputs {
                    match func.nodes[ti].op {
                        Op::RegionArg { index: ri, .. } => resolved_inputs.push(inputs[ri]),
                        _ => return Err("Theta input in Gamma must be RegionArg".into()),
                    }
                }
                let empty_val = match func.nodes[br0.results[0]].op {
                    Op::RegionArg { index: ri, .. } => inputs[ri],
                    Op::ConstInt(_) => br0.results[0],
                    ref other => return Err(format!("Gamma empty branch unsupported op: {other:?}")),
                };
                return Ok(ThetaShape {
                    arity: func.params.len(),
                    theta_inputs: resolved_inputs,
                    body_region: body,
                    proj_index: p_idx,
                    gamma_guard: Some((gk, ca, cb, empty_val)),
                });
            }
        }
    }
    Err("expected root result to project Theta (or Gamma-guarded Theta)".into())
}

/// Exact bounded reference evaluator for an RVSDG `Theta` (or `Gamma`-guarded `Theta`) loop.
pub fn eval_rvsdg_theta_i64(func: &Function, args: &[u64], max_iters: usize) -> Result<u64, String> {
    let shape = extract_theta_shape(func)?;
    if args.len() != shape.arity {
        return Err(format!("expected {} args, got {}", shape.arity, args.len()));
    }
    let mut root_vals = BTreeMap::new();
    let root = &func.regions[func.root_region];
    for (i, &arg_id) in root.arguments.iter().enumerate() {
        root_vals.insert(arg_id, args[i]);
    }
    for &nid in &root.nodes {
        match func.nodes[nid].op {
            Op::RegionArg { .. } | Op::Theta { .. } | Op::Gamma { .. } | Op::Project { .. } => {}
            Op::ConstInt(c) => { root_vals.insert(nid, c as u64); }
            Op::Add(a, b) => { root_vals.insert(nid, root_vals[&a].wrapping_add(root_vals[&b])); }
            Op::Sub(a, b) => { root_vals.insert(nid, root_vals[&a].wrapping_sub(root_vals[&b])); }
            Op::Mul(a, b) => { root_vals.insert(nid, root_vals[&a].wrapping_mul(root_vals[&b])); }
            Op::Cmp(k, a, b) => { root_vals.insert(nid, u64::from(eval_cmp_u64(k, root_vals[&a], root_vals[&b]))); }
            ref other => return Err(format!("unsupported root prelude op in Theta: {other:?}")),
        }
    }
    if let Some((gk, ga, gb, empty_nid)) = shape.gamma_guard {
        if !eval_cmp_u64(gk, root_vals[&ga], root_vals[&gb]) {
            if let Op::ConstInt(c) = func.nodes[empty_nid].op {
                return Ok(c as u64);
            }
            return root_vals.get(&empty_nid).copied().ok_or("missing gamma empty value".into());
        }
    }
    let mut state: Vec<u64> = shape.theta_inputs.iter().map(|id| root_vals[id]).collect();
    let body = &func.regions[shape.body_region];
    for _ in 0..max_iters {
        let mut bvals = BTreeMap::new();
        eval_region_nodes(func, shape.body_region, &state, &mut bvals)?;
        let cont = bvals[&body.results[0]] != 0;
        for (i, &res_id) in body.results[1..].iter().enumerate() {
            state[i] = bvals[&res_id];
        }
        if !cont {
            return Ok(state[shape.proj_index]);
        }
    }
    Err(format!("Theta loop exceeded max_iters={max_iters}"))
}

/// Certified proof-carrying loop bundle (ARM64 Mach-O + Wasm32 `.wasm`, live Z3 inductive-step TV).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CertifiedLoopBundle {
    pub arm64_code: Vec<u8>,
    pub arm64_macho_bundled: Vec<u8>,
    pub arm64_loop_start_word: usize,
    pub wasm32_ops_raw: Vec<u8>,
    pub wasm32_bundled: Vec<u8>,
    pub state_count: usize,
    pub arm64_step_smt: String,
    pub wasm32_step_smt: String,
}

fn emit_wasm_cmp_i64_bv(kind: CmpKind, a: u32, b: u32, ops: &mut Vec<WasmExecOp>) -> Result<(), String> {
    match kind {
        CmpKind::Eq => { ops.push(WasmExecOp::LocalGet(a)); ops.push(WasmExecOp::LocalGet(b)); ops.push(WasmExecOp::I64Eq); }
        CmpKind::Ne => { ops.push(WasmExecOp::LocalGet(a)); ops.push(WasmExecOp::LocalGet(b)); ops.push(WasmExecOp::I64Ne); }
        CmpKind::Ult => {
            ops.extend_from_slice(&[
                WasmExecOp::LocalGet(a), WasmExecOp::I64Const(-1), WasmExecOp::I64Xor,
                WasmExecOp::LocalGet(b), WasmExecOp::I64And,
                WasmExecOp::LocalGet(a), WasmExecOp::LocalGet(b), WasmExecOp::I64Xor,
                WasmExecOp::I64Const(-1), WasmExecOp::I64Xor,
                WasmExecOp::LocalGet(a), WasmExecOp::LocalGet(b), WasmExecOp::I64Sub,
                WasmExecOp::I64And, WasmExecOp::I64Or,
                WasmExecOp::I64Const(63), WasmExecOp::I64ShrU,
                WasmExecOp::I64Const(1), WasmExecOp::I64Eq,
            ]);
        }
        CmpKind::Lt => {
            ops.extend_from_slice(&[
                WasmExecOp::LocalGet(a), WasmExecOp::LocalGet(b), WasmExecOp::I64Sub,
                WasmExecOp::LocalGet(a), WasmExecOp::LocalGet(b), WasmExecOp::I64Xor,
                WasmExecOp::LocalGet(a), WasmExecOp::LocalGet(b), WasmExecOp::I64Sub,
                WasmExecOp::LocalGet(a), WasmExecOp::I64Xor,
                WasmExecOp::I64And, WasmExecOp::I64Xor,
                WasmExecOp::I64Const(63), WasmExecOp::I64ShrU,
                WasmExecOp::I64Const(1), WasmExecOp::I64Eq,
            ]);
        }
        other => return Err(format!("unsupported Wasm32 CmpKind {other:?}")),
    }
    Ok(())
}

/// Compile an RVSDG `Theta` (or `Gamma`-guarded `Theta`) loop into ARM64 `CBZ`/`CBNZ`/`B.cond` machine code.
pub fn compile_theta_to_arm64_macho(func: &Function) -> Result<(Vec<u8>, Vec<u8>, usize), String> {
    let shape = extract_theta_shape(func)?;
    let k = shape.theta_inputs.len();
    let mut reg_map = BTreeMap::new();
    let mut next_reg = (shape.arity as u8).max(8);
    let mut ops: Vec<Arm64Op> = Vec::new();
    let root = &func.regions[func.root_region];
    for (i, &arg_id) in root.arguments.iter().enumerate() {
        reg_map.insert(arg_id, i as u8);
    }
    for &nid in &root.nodes {
        if !matches!(func.nodes[nid].op, Op::RegionArg { .. } | Op::Theta { .. } | Op::Gamma { .. } | Op::Project { .. } | Op::Cmp(..)) {
            if next_reg >= ARM_REG_ONE {
                return Err("ARM64 Theta prelude register overflow".into());
            }
            let rd = next_reg; next_reg += 1;
            let mut dummy_cmp = BTreeMap::new();
            emit_arm64_scalar_op(func, nid, rd, &reg_map, &mut dummy_cmp, &mut ops)?;
            reg_map.insert(nid, rd);
        }
    }
    let mut state_regs = Vec::with_capacity(k);
    for &inp in &shape.theta_inputs {
        if next_reg >= ARM_REG_ONE {
            return Err("ARM64 Theta state register overflow".into());
        }
        let sr = next_reg; next_reg += 1;
        ops.push(Arm64Op::Add { rd: sr, rn: reg_map[&inp], rm: 31, set_flags: false });
        state_regs.push(sr);
    }
    let mut guard_patch: Option<(usize, CmpKind)> = None;
    if let Some((gk, ga, gb, empty_nid)) = shape.gamma_guard {
        // Evaluate guard condition BEFORE overwriting X0 (arg 0) with empty_nid!
        let set_flags = matches!(gk, CmpKind::Lt | CmpKind::Ult);
        ops.push(Arm64Op::Sub { rd: ARM_REG_CMP_TMP, rn: reg_map[&ga], rm: reg_map[&gb], set_flags });
        if let Op::ConstInt(c) = func.nodes[empty_nid].op {
            emit_arm64_const_u64(0, c as u64, &mut ops);
        } else {
            ops.push(Arm64Op::Add { rd: 0, rn: reg_map[&empty_nid], rm: 31, set_flags: false });
        }
        guard_patch = Some((ops.len(), gk));
        match gk {
            CmpKind::Ne | CmpKind::Eq => ops.push(Arm64Op::Cbz { rt: ARM_REG_CMP_TMP, off_bytes: 0 }),
            CmpKind::Lt | CmpKind::Ult => {
                ops.push(Arm64Op::BCond { cond: if gk == CmpKind::Lt { 0xA } else { 0x2 }, off_bytes: 0 });
            }
            other => return Err(format!("ARM64 Theta guard unsupported cmp {other:?}")),
        }
    }
    let loop_start_word = ops.len();
    let body = &func.regions[shape.body_region];
    let mut bmap = BTreeMap::new();
    let mut bcmp = BTreeMap::new();
    for (i, &arg_id) in body.arguments.iter().enumerate() {
        bmap.insert(arg_id, state_regs[i]);
    }
    let cont_id = body.results[0];
    let mut b_reg = next_reg;
    for &nid in &body.nodes {
        if matches!(func.nodes[nid].op, Op::RegionArg { .. }) { continue; }
        if nid == cont_id {
            if let Op::Cmp(kind, ca, cb) = func.nodes[nid].op {
                bcmp.insert(nid, (kind, bmap[&ca], bmap[&cb]));
                continue;
            }
        }
        if b_reg >= ARM_REG_ONE { return Err("ARM64 Theta body scratch overflow".into()); }
        let rd = b_reg; b_reg += 1;
        emit_arm64_scalar_op(func, nid, rd, &bmap, &mut bcmp, &mut ops)?;
        bmap.insert(nid, rd);
    }
    let latch_kind = match func.nodes[cont_id].op {
        Op::Cmp(CmpKind::Ne, ca, cb) => { ops.push(Arm64Op::Sub { rd: ARM_REG_CMP_TMP, rn: bmap[&ca], rm: bmap[&cb], set_flags: false }); 0u8 }
        Op::Cmp(CmpKind::Eq, ca, cb) => { ops.push(Arm64Op::Sub { rd: ARM_REG_CMP_TMP, rn: bmap[&ca], rm: bmap[&cb], set_flags: false }); 1u8 }
        Op::Cmp(kind @ (CmpKind::Lt | CmpKind::Ult), ca, cb) => {
            ops.push(Arm64Op::Sub { rd: ARM_REG_CMP_TMP, rn: bmap[&ca], rm: bmap[&cb], set_flags: true });
            if kind == CmpKind::Lt { 2u8 } else { 3u8 }
        }
        _ => { ops.push(Arm64Op::Add { rd: ARM_REG_CMP_TMP, rn: bmap[&cont_id], rm: 31, set_flags: false }); 0u8 }
    };
    let any_alias = body.results[1..].iter().any(|rid| state_regs.contains(&bmap[rid]));
    let mut staged = Vec::with_capacity(k);
    if any_alias {
        for &res_id in &body.results[1..] {
            if b_reg >= ARM_REG_ONE { return Err("ARM64 Theta swap staging overflow".into()); }
            let tmp = b_reg; b_reg += 1;
            ops.push(Arm64Op::Add { rd: tmp, rn: bmap[&res_id], rm: 31, set_flags: false });
            staged.push(tmp);
        }
    } else {
        for &res_id in &body.results[1..] { staged.push(bmap[&res_id]); }
    }
    for (i, &src) in staged.iter().enumerate() {
        if src != state_regs[i] {
            ops.push(Arm64Op::Add { rd: state_regs[i], rn: src, rm: 31, set_flags: false });
        }
    }
    let off = -(((ops.len() - loop_start_word) as i64) * 4);
    ops.push(match latch_kind {
        0 => Arm64Op::Cbnz { rt: ARM_REG_CMP_TMP, off_bytes: off },
        1 => Arm64Op::Cbz { rt: ARM_REG_CMP_TMP, off_bytes: off },
        2 => Arm64Op::BCond { cond: 0xB, off_bytes: off },
        _ => Arm64Op::BCond { cond: 0x3, off_bytes: off },
    });
    ops.push(Arm64Op::Add { rd: 0, rn: state_regs[shape.proj_index], rm: 31, set_flags: false });
    let after_loop_word = ops.len();
    if let Some((g_idx, gk)) = guard_patch {
        let fwd = ((after_loop_word - g_idx) as i64) * 4;
        ops[g_idx] = match gk {
            CmpKind::Ne => Arm64Op::Cbz { rt: ARM_REG_CMP_TMP, off_bytes: fwd },
            CmpKind::Eq => Arm64Op::Cbnz { rt: ARM_REG_CMP_TMP, off_bytes: fwd },
            CmpKind::Lt => Arm64Op::BCond { cond: 0xA, off_bytes: fwd },
            _ => Arm64Op::BCond { cond: 0x2, off_bytes: fwd },
        };
    }
    ops.push(Arm64Op::Ret);
    let mut code = Vec::with_capacity(ops.len() * 4);
    for op in ops { code.extend_from_slice(&encode_arm64_op(op)?); }
    Ok((code.clone(), build_minimal_macho_arm64(&code), loop_start_word))
}

/// Compile an RVSDG `Theta` (or `Gamma`-guarded `Theta`) loop into Wasm32 `block`/`loop`/`br_if`.
pub fn compile_theta_to_wasm32_module(func: &Function) -> Result<(Vec<u8>, Vec<u8>), String> {
    let shape = extract_theta_shape(func)?;
    let root = &func.regions[func.root_region];
    let mut lmap = BTreeMap::new();
    for (i, &arg_id) in root.arguments.iter().enumerate() { lmap.insert(arg_id, i as u32); }
    let mut next_local = shape.arity as u32;
    let mut ops = Vec::new();
    for &nid in &root.nodes {
        match func.nodes[nid].op {
            Op::RegionArg { .. } | Op::Theta { .. } | Op::Gamma { .. } | Op::Project { .. } | Op::Cmp(..) => {}
            Op::ConstInt(c) => {
                let s = next_local; next_local += 1;
                ops.push(WasmExecOp::I64Const(c)); ops.push(WasmExecOp::LocalSet(s)); lmap.insert(nid, s);
            }
            Op::Add(a, b) | Op::Sub(a, b) | Op::Mul(a, b) => {
                let s = next_local; next_local += 1;
                ops.push(WasmExecOp::LocalGet(lmap[&a])); ops.push(WasmExecOp::LocalGet(lmap[&b]));
                ops.push(match func.nodes[nid].op { Op::Add(..) => WasmExecOp::I64Add, Op::Sub(..) => WasmExecOp::I64Sub, _ => WasmExecOp::I64Mul });
                ops.push(WasmExecOp::LocalSet(s)); lmap.insert(nid, s);
            }
            ref other => return Err(format!("Wasm32 Theta prelude unsupported op: {other:?}")),
        }
    }
    let result_slot = next_local; next_local += 1;
    let mut state_locals = Vec::with_capacity(shape.theta_inputs.len());
    for &inp in &shape.theta_inputs {
        let s = next_local; next_local += 1;
        ops.push(WasmExecOp::LocalGet(lmap[&inp])); ops.push(WasmExecOp::LocalSet(s)); state_locals.push(s);
    }
    ops.push(WasmExecOp::Block);
    if let Some((gk, ga, gb, empty_nid)) = shape.gamma_guard {
        if let Op::ConstInt(c) = func.nodes[empty_nid].op { ops.push(WasmExecOp::I64Const(c)); }
        else { ops.push(WasmExecOp::LocalGet(lmap[&empty_nid])); }
        ops.push(WasmExecOp::LocalSet(result_slot));
        emit_wasm_cmp_i64_bv(gk, lmap[&ga], lmap[&gb], &mut ops)?;
        ops.push(WasmExecOp::I32Eqz); ops.push(WasmExecOp::BrIf(0));
    }
    ops.push(WasmExecOp::Loop);
    let body = &func.regions[shape.body_region];
    let mut bmap = BTreeMap::new();
    for (i, &arg_id) in body.arguments.iter().enumerate() { bmap.insert(arg_id, state_locals[i]); }
    let cont_id = body.results[0];
    for &nid in &body.nodes {
        if matches!(func.nodes[nid].op, Op::RegionArg { .. }) || nid == cont_id { continue; }
        match func.nodes[nid].op {
            Op::ConstInt(c) => ops.push(WasmExecOp::I64Const(c)),
            Op::Add(a, b) => { ops.push(WasmExecOp::LocalGet(bmap[&a])); ops.push(WasmExecOp::LocalGet(bmap[&b])); ops.push(WasmExecOp::I64Add); }
            Op::Sub(a, b) => { ops.push(WasmExecOp::LocalGet(bmap[&a])); ops.push(WasmExecOp::LocalGet(bmap[&b])); ops.push(WasmExecOp::I64Sub); }
            Op::Mul(a, b) => { ops.push(WasmExecOp::LocalGet(bmap[&a])); ops.push(WasmExecOp::LocalGet(bmap[&b])); ops.push(WasmExecOp::I64Mul); }
            Op::BitAnd(a, b) => { ops.push(WasmExecOp::LocalGet(bmap[&a])); ops.push(WasmExecOp::LocalGet(bmap[&b])); ops.push(WasmExecOp::I64And); }
            Op::BitOr(a, b) => { ops.push(WasmExecOp::LocalGet(bmap[&a])); ops.push(WasmExecOp::LocalGet(bmap[&b])); ops.push(WasmExecOp::I64Or); }
            Op::BitXor(a, b) => { ops.push(WasmExecOp::LocalGet(bmap[&a])); ops.push(WasmExecOp::LocalGet(bmap[&b])); ops.push(WasmExecOp::I64Xor); }
            Op::Shl(a, b) => { ops.push(WasmExecOp::LocalGet(bmap[&a])); ops.push(WasmExecOp::LocalGet(bmap[&b])); ops.push(WasmExecOp::I64Shl); }
            Op::Ushr(a, b) => { ops.push(WasmExecOp::LocalGet(bmap[&a])); ops.push(WasmExecOp::LocalGet(bmap[&b])); ops.push(WasmExecOp::I64ShrU); }
            ref other => return Err(format!("Wasm32 Theta body unsupported op: {other:?}")),
        }
        let s = next_local; next_local += 1;
        ops.push(WasmExecOp::LocalSet(s)); bmap.insert(nid, s);
    }
    let mut temp_next = Vec::with_capacity(state_locals.len());
    for &res_id in &body.results[1..] {
        let tmp = next_local; next_local += 1;
        ops.push(WasmExecOp::LocalGet(bmap[&res_id])); ops.push(WasmExecOp::LocalSet(tmp)); temp_next.push(tmp);
    }
    for (i, &tmp) in temp_next.iter().enumerate() {
        ops.push(WasmExecOp::LocalGet(tmp)); ops.push(WasmExecOp::LocalSet(state_locals[i]));
    }
    match func.nodes[cont_id].op {
        Op::Cmp(kind, ca, cb) => emit_wasm_cmp_i64_bv(kind, bmap[&ca], bmap[&cb], &mut ops)?,
        _ => { ops.push(WasmExecOp::LocalGet(bmap[&cont_id])); ops.push(WasmExecOp::I64Const(0)); ops.push(WasmExecOp::I64Ne); }
    }
    ops.extend_from_slice(&[
        WasmExecOp::BrIf(0), WasmExecOp::End,
        WasmExecOp::LocalGet(state_locals[shape.proj_index]), WasmExecOp::LocalSet(result_slot),
        WasmExecOp::End, WasmExecOp::LocalGet(result_slot), WasmExecOp::End,
    ]);
    let mut raw_ops = Vec::new();
    for &op in &ops { encode_wasm_op(op, &mut raw_ops); }
    let param_types = vec![0x7Eu8; shape.arity];
    let extra_cnt = next_local - (shape.arity as u32);
    let extra_locals = if extra_cnt > 0 { vec![(extra_cnt, 0x7Eu8)] } else { vec![] };
    Ok((raw_ops, build_wasm32_module(&param_types, &[0x7E], &extra_locals, &ops)))
}

fn build_theta_canonical_smt(func: &Function, shape: &ThetaShape) -> Result<(Vec<String>, String, String), String> {
    let body = &func.regions[shape.body_region];
    let mut env = BTreeMap::new();
    for (i, &arg_id) in body.arguments.iter().enumerate() { env.insert(arg_id, format!("s{i}")); }
    let mut bindings = Vec::new();
    lower_region_smt64(func, shape.body_region, &mut env, "tb", &mut bindings)?;
    let mut prefix = String::new();
    for (sym, rhs) in &bindings { prefix.push_str(&format!("(define-fun {sym} () (_ BitVec 64) {rhs})\n")); }
    let state_ids = body.results.get(1..).ok_or("Theta body missing state results")?;
    let states = state_ids.iter().map(|id| env.get(id).cloned().ok_or("missing state smt")).collect::<Result<Vec<_>, _>>()?;
    let cont_id = body.results[0];
    let cont = match func.nodes[cont_id].op {
        Op::Cmp(k, a, b) => smt_cmp_bv(k, &env[&a], &env[&b]),
        _ => format!("(distinct {} #x0000000000000000)", env[&cont_id]),
    };
    Ok((states, cont, prefix))
}

/// Live Z3 `QF_BV` inductive-step TV over decoded ARM64 loop body + latch branch bytes.
pub fn verify_theta_step_arm64_z3(func: &Function, arm64_code: &[u8], loop_start_word: usize) -> Result<(bool, String), String> {
    let shape = extract_theta_shape(func)?;
    let k = shape.theta_inputs.len();
    let pre_bytes = loop_start_word
        .checked_mul(4)
        .and_then(|end| arm64_code.get(..end))
        .ok_or("ARM64 loop_start_word exceeds code buffer")?;
    let pre_state_regs: Vec<usize> = pre_bytes
        .chunks_exact(4)
        .filter_map(|c| match decode_arm64_word(u32::from_le_bytes([c[0], c[1], c[2], c[3]])).ok()? {
            Arm64Op::Add { rd, rm: 31, .. } if rd >= 8 && rd < ARM_REG_ONE => Some(usize::from(rd)),
            _ => None,
        })
        .collect();
    if pre_state_regs.len() < k {
        return Err("ARM64 loop TV missing pre-loop state register bindings".into());
    }
    let state_regs = pre_state_regs.get(pre_state_regs.len() - k..).ok_or("ARM64 state reg slice OOB")?;
    let (exp_states, exp_cont, exp_defs) = build_theta_canonical_smt(func, &shape)?;
    let mut smt = String::with_capacity(4096);
    smt.push_str("(set-logic QF_BV)\n");
    for i in 0..k { smt.push_str(&format!("(declare-const s{i} (_ BitVec 64))\n")); }
    smt.push_str(&exp_defs);
    let mut regs: Vec<String> = vec!["#x0000000000000000".into(); 31];
    for (i, &sr) in state_regs.iter().enumerate() {
        regs[sr] = format!("s{i}");
    }
    let mut last_sub: Option<(String, String)> = None;
    let mut step_id = 0usize;
    let mut got_cont: Option<String> = None;
    for (idx, chunk) in arm64_code.chunks_exact(4).enumerate().skip(loop_start_word) {
        let op = decode_arm64_word(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))?;
        let r = |ri: u8, regs: &[String]| if ri == 31 { "#x0000000000000000".to_string() } else { regs[usize::from(ri)].clone() };
        let mut bind = |rd: u8, expr: String, regs: &mut [String]| {
            if rd < 31 {
                let nm = format!("la{step_id}"); step_id += 1;
                smt.push_str(&format!("(define-fun {nm} () (_ BitVec 64) {expr})\n"));
                regs[usize::from(rd)] = nm;
            }
        };
        match op {
            Arm64Op::Movz { rd, imm16, hw } => bind(rd, format!("#x{:016x}", u64::from(imm16) << (u32::from(hw) * 16)), &mut regs),
            Arm64Op::Movk { rd, imm16, hw } => {
                let sh = u32::from(hw) * 16;
                bind(rd, format!("(bvor (bvand {} #x{:016x}) #x{:016x})", r(rd, &regs), !(0xFFFFu64 << sh), u64::from(imm16) << sh), &mut regs);
            }
            Arm64Op::Add { rd, rn, rm, .. } => bind(rd, format!("(bvadd {} {})", r(rn, &regs), r(rm, &regs)), &mut regs),
            Arm64Op::Sub { rd, rn, rm, set_flags } => {
                let (a, b) = (r(rn, &regs), r(rm, &regs));
                if set_flags { last_sub = Some((a.clone(), b.clone())); }
                bind(rd, format!("(bvsub {a} {b})"), &mut regs);
            }
            Arm64Op::Mul { rd, rn, rm } => bind(rd, format!("(bvmul {} {})", r(rn, &regs), r(rm, &regs)), &mut regs),
            Arm64Op::And { rd, rn, rm } => bind(rd, format!("(bvand {} {})", r(rn, &regs), r(rm, &regs)), &mut regs),
            Arm64Op::Orr { rd, rn, rm } => bind(rd, format!("(bvor {} {})", r(rn, &regs), r(rm, &regs)), &mut regs),
            Arm64Op::Eor { rd, rn, rm } => bind(rd, format!("(bvxor {} {})", r(rn, &regs), r(rm, &regs)), &mut regs),
            Arm64Op::Lslv { rd, rn, rm } => bind(rd, format!("(bvshl {} (bvand {} #x000000000000003f))", r(rn, &regs), r(rm, &regs)), &mut regs),
            Arm64Op::Lsrv { rd, rn, rm } => bind(rd, format!("(bvlshr {} (bvand {} #x000000000000003f))", r(rn, &regs), r(rm, &regs)), &mut regs),
            Arm64Op::Cbnz { rt, off_bytes } => {
                if (idx as i64) * 4 + off_bytes != (loop_start_word as i64) * 4 { return Err("ARM64 loop CBNZ target mismatch".into()); }
                got_cont = Some(format!("(distinct {} #x0000000000000000)", r(rt, &regs))); break;
            }
            Arm64Op::Cbz { rt, off_bytes } => {
                if (idx as i64) * 4 + off_bytes != (loop_start_word as i64) * 4 { return Err("ARM64 loop CBZ target mismatch".into()); }
                got_cont = Some(format!("(= {} #x0000000000000000)", r(rt, &regs))); break;
            }
            Arm64Op::BCond { cond, off_bytes } => {
                if (idx as i64) * 4 + off_bytes != (loop_start_word as i64) * 4 { return Err("ARM64 loop B.cond target mismatch".into()); }
                let (sa, sb) = last_sub.ok_or("ARM64 B.cond missing preceding SUBS")?;
                got_cont = Some(match cond { 0xB => format!("(bvslt {sa} {sb})"), 0x3 => format!("(bvult {sa} {sb})"), _ => return Err(format!("ARM64 loop cond {cond}")) });
                break;
            }
            other => return Err(format!("ARM64 loop TV unsupported op: {other:?}")),
        }
    }
    let gc = got_cont.ok_or("ARM64 loop missing backward latch branch")?;
    let mut clauses = vec![format!("(distinct {gc} {exp_cont})")];
    for (i, &sr) in state_regs.iter().enumerate() { clauses.push(format!("(distinct {} {})", regs[sr], exp_states[i])); }
    smt.push_str(&format!("(assert (or {}))\n(check-sat)\n", clauses.join(" ")));
    Ok((run_z3_smt2_unsat(&smt)?, smt))
}

/// Live Z3 `QF_BV` inductive-step TV over decoded Wasm32 `loop` body + `br_if 0` bytes.
pub fn verify_theta_step_wasm32_z3(func: &Function, wasm_raw: &[u8]) -> Result<(bool, String), String> {
    let shape = extract_theta_shape(func)?;
    let k = shape.theta_inputs.len();
    let ops = decode_wasm_ops(wasm_raw)?;
    let block_pos = ops.iter().position(|o| matches!(o, WasmExecOp::Block)).ok_or("missing Wasm32 Block")?;
    let loop_pos = ops.iter().position(|o| matches!(o, WasmExecOp::Loop)).ok_or("missing Wasm32 Loop")?;
    let loop_tail = ops.get(loop_pos + 1..).ok_or("missing Wasm32 Loop body")?;
    let br_pos = loop_tail.iter().position(|o| matches!(o, WasmExecOp::BrIf(0))).ok_or("missing Wasm32 BrIf(0)")? + loop_pos + 1;
    let pre_ops = ops.get(..block_pos).ok_or("invalid Wasm32 Block offset")?;
    let pre_sets: Vec<usize> = pre_ops.iter().filter_map(|o| match *o { WasmExecOp::LocalSet(i) => Some(i as usize), _ => None }).collect();
    if pre_sets.len() < k { return Err("Wasm32 loop TV missing state local initializations".into()); }
    let state_locals = pre_sets.get(pre_sets.len() - k..).ok_or("Wasm32 state local slice OOB")?;
    let (exp_states, exp_cont, exp_defs) = build_theta_canonical_smt(func, &shape)?;
    let mut smt = String::with_capacity(4096);
    smt.push_str("(set-logic QF_BV)\n");
    for i in 0..k { smt.push_str(&format!("(declare-const s{i} (_ BitVec 64))\n")); }
    smt.push_str(&exp_defs);
    let mut max_l = state_locals.iter().copied().max().unwrap_or(0) + 4;
    let body_ops = ops.get(loop_pos + 1..br_pos).ok_or("invalid Wasm32 loop slice")?;
    for op in body_ops {
        if let WasmExecOp::LocalGet(i) | WasmExecOp::LocalSet(i) = *op { max_l = max_l.max(i as usize + 1); }
    }
    let mut locals: Vec<String> = vec!["#x0000000000000000".into(); max_l];
    for (i, &slot) in state_locals.iter().enumerate() { locals[slot] = format!("s{i}"); }
    let mut stack: Vec<String> = Vec::new();
    let mut step_id = 0usize;
    for &op in body_ops {
        match op {
            WasmExecOp::LocalGet(i) => stack.push(locals[i as usize].clone()),
            WasmExecOp::LocalSet(i) => locals[i as usize] = stack.pop().ok_or("loop TV underflow")?,
            WasmExecOp::I64Const(c) => stack.push(format!("#x{:016x}", c as u64)),
            WasmExecOp::I64Add | WasmExecOp::I64Sub | WasmExecOp::I64Mul
            | WasmExecOp::I64And | WasmExecOp::I64Or | WasmExecOp::I64Xor => {
                let (b, a) = (stack.pop().ok_or("underflow")?, stack.pop().ok_or("underflow")?);
                let sym = match op {
                    WasmExecOp::I64Add => "bvadd", WasmExecOp::I64Sub => "bvsub", WasmExecOp::I64Mul => "bvmul",
                    WasmExecOp::I64And => "bvand", WasmExecOp::I64Or => "bvor", _ => "bvxor",
                };
                let nm = format!("lw{step_id}"); step_id += 1;
                smt.push_str(&format!("(define-fun {nm} () (_ BitVec 64) ({sym} {a} {b}))\n"));
                stack.push(nm);
            }
            WasmExecOp::I64Shl | WasmExecOp::I64ShrU => {
                let (b, a) = (stack.pop().ok_or("underflow")?, stack.pop().ok_or("underflow")?);
                let sym = if matches!(op, WasmExecOp::I64Shl) { "bvshl" } else { "bvlshr" };
                let nm = format!("lw{step_id}"); step_id += 1;
                smt.push_str(&format!("(define-fun {nm} () (_ BitVec 64) ({sym} {a} (bvand {b} #x000000000000003f)))\n"));
                stack.push(nm);
            }
            WasmExecOp::I64Eq | WasmExecOp::I64Ne => {
                let (b, a) = (stack.pop().ok_or("underflow")?, stack.pop().ok_or("underflow")?);
                let sym = if matches!(op, WasmExecOp::I64Eq) { "=" } else { "distinct" };
                let nm = format!("lc{step_id}"); step_id += 1;
                smt.push_str(&format!("(define-fun {nm} () Bool ({sym} {a} {b}))\n"));
                stack.push(nm);
            }
            other => return Err(format!("Wasm32 loop TV unsupported op: {other:?}")),
        }
    }
    if stack.len() != 1 { return Err(format!("Wasm32 loop TV expected 1 cont bool, got {}", stack.len())); }
    let mut clauses = vec![format!("(distinct {} {exp_cont})", stack[0])];
    for (i, &slot) in state_locals.iter().enumerate() { clauses.push(format!("(distinct {} {})", locals[slot], exp_states[i])); }
    smt.push_str(&format!("(assert (or {}))\n(check-sat)\n", clauses.join(" ")));
    Ok((run_z3_smt2_unsat(&smt)?, smt))
}

/// Compile, live-Z3 inductive-step verify, and seal `ZICF0001` bundles for an RVSDG `Theta` loop.
pub fn certify_theta_loop_targets(func: &Function, source_bytes: &[u8]) -> Result<CertifiedLoopBundle, String> {
    let shape = extract_theta_shape(func)?;
    let (arm_code, macho, loop_start_word) = compile_theta_to_arm64_macho(func)?;
    let (a_ok, arm64_step_smt) = verify_theta_step_arm64_z3(func, &arm_code, loop_start_word)?;
    if !a_ok { return Err("ARM64 Theta inductive-step TV returned sat/unknown".into()); }
    let a_wit = VerifiedZ3Witness::from_live_verdict(arm64_step_smt.as_bytes(), true)?;
    let a_cert = IsCompiledFromCert::seal_with_witness(IcfTarget::MachoArm64, source_bytes, &macho, &a_wit)?;
    let arm64_macho_bundled = append_macho_icf_trailer(&macho, &a_cert)?;

    let (wasm_raw, wasm_mod) = compile_theta_to_wasm32_module(func)?;
    let (w_ok, wasm32_step_smt) = verify_theta_step_wasm32_z3(func, &wasm_raw)?;
    if !w_ok { return Err("Wasm32 Theta inductive-step TV returned sat/unknown".into()); }
    let w_wit = VerifiedZ3Witness::from_live_verdict(wasm32_step_smt.as_bytes(), true)?;
    let w_cert = IsCompiledFromCert::seal_with_witness(IcfTarget::Wasm32Simd128, source_bytes, &wasm_mod, &w_wit)?;
    let wasm32_bundled = append_wasm_icf_section(&wasm_mod, &w_cert)?;

    Ok(CertifiedLoopBundle {
        arm64_code: arm_code,
        arm64_macho_bundled,
        arm64_loop_start_word: loop_start_word,
        wasm32_ops_raw: wasm_raw,
        wasm32_bundled,
        state_count: shape.theta_inputs.len(),
        arm64_step_smt,
        wasm32_step_smt,
    })
}
