// Copyright 2026 BlindLabs
//! Fail-closed scalar RVSDG evaluator verifying emitted `#![dialect(Rust)]`
//! Rattle `.rt` programs across `I8..I64`, `U8..U64`, `Bool`, and `F32` carriers.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId};

use super::emit_rattle::carrier_ty_name;

pub(crate) fn trunc_carrier(val: u64, ty: ElemTy) -> u64 {
    match ty {
        ElemTy::Bool => u64::from(val != 0),
        ElemTy::I8 | ElemTy::U8 => val & 0xFF,
        ElemTy::I16 | ElemTy::U16 => val & 0xFFFF,
        ElemTy::I32 | ElemTy::U32 | ElemTy::F32 => val & 0xFFFF_FFFF,
        ElemTy::I64 | ElemTy::U64 | ElemTy::F64 => val,
        ElemTy::MemToken => 0,
        _ => val,
    }
}

pub(crate) fn as_signed_carrier(val: u64, ty: ElemTy) -> i64 {
    match ty {
        ElemTy::I8 | ElemTy::U8 => (val as i8) as i64,
        ElemTy::I16 | ElemTy::U16 => (val as i16) as i64,
        ElemTy::I32 | ElemTy::U32 => (val as i32) as i64,
        ElemTy::I64 | ElemTy::U64 => val as i64,
        ElemTy::Bool => i64::from(val != 0),
        _ => val as i64,
    }
}

fn eval_cmp_carrier(kind: CmpKind, va: u64, ta: ElemTy, vb: u64, tb: ElemTy) -> Result<u64, String> {
    if ta == ElemTy::Bool && tb == ElemTy::Bool {
        let ba = va != 0;
        let bb = vb != 0;
        return match kind {
            CmpKind::Eq => Ok(u64::from(ba == bb)),
            CmpKind::Ne => Ok(u64::from(ba != bb)),
            other => Err(format!("unsupported bool comparison {other:?}")),
        };
    }
    if ta == ElemTy::F32 && tb == ElemTy::F32 {
        let fa = f32::from_bits(va as u32);
        let fb = f32::from_bits(vb as u32);
        let res = match kind {
            CmpKind::Eq => fa == fb,
            CmpKind::Ne => fa != fb,
            CmpKind::Lt | CmpKind::Ult => fa < fb,
            CmpKind::Le | CmpKind::Ule => fa <= fb,
            CmpKind::Gt | CmpKind::Ugt => fa > fb,
            CmpKind::Ge | CmpKind::Uge => fa >= fb,
        };
        return Ok(u64::from(res));
    }
    let target_ty = if ta.bits() >= tb.bits() { ta } else { tb };
    let sa = as_signed_carrier(va, target_ty);
    let sb = as_signed_carrier(vb, target_ty);
    let ua = trunc_carrier(va, target_ty);
    let ub = trunc_carrier(vb, target_ty);
    let res = match kind {
        CmpKind::Eq => ua == ub,
        CmpKind::Ne => ua != ub,
        CmpKind::Lt => sa < sb,
        CmpKind::Le => sa <= sb,
        CmpKind::Gt => sa > sb,
        CmpKind::Ge => sa >= sb,
        CmpKind::Ult => ua < ub,
        CmpKind::Ule => ua <= ub,
        CmpKind::Ugt => ua > ub,
        CmpKind::Uge => ua >= ub,
    };
    Ok(u64::from(res))
}

fn eval_rattle_region(
    func: &Function,
    region_id: RegionId,
    arg_vals: &[u64],
    vals: &mut BTreeMap<NodeId, u64>,
) -> Result<Vec<u64>, String> {
    let region = func
        .regions
        .get(region_id)
        .ok_or_else(|| format!("missing RVSDG region {region_id}"))?;
    if region.arguments.len() != arg_vals.len() {
        return Err(format!(
            "region {region_id} arg arity mismatch: got {}, expected {}",
            arg_vals.len(),
            region.arguments.len()
        ));
    }
    for (&arg_nid, &val) in region.arguments.iter().zip(arg_vals.iter()) {
        let aty = func.nodes[arg_nid].ty;
        vals.insert(arg_nid, trunc_carrier(val, aty));
    }
    let mut gamma_projs: BTreeMap<(NodeId, usize), u64> = BTreeMap::new();
    for &nid in &region.nodes {
        let node = &func.nodes[nid];
        let nty = node.ty;
        let v = match &node.op {
            Op::RegionArg { region: r, index } => {
                if *r != region_id {
                    return Err(format!(
                        "cross-region RegionArg v{nid} references region {r} from {region_id}"
                    ));
                }
                let raw = *arg_vals
                    .get(*index)
                    .ok_or_else(|| format!("RegionArg index {index} out of bounds"))?;
                trunc_carrier(raw, nty)
            }
            Op::MemInit => 0,
            Op::SafetyAssert { cond, kind, .. } => {
                let cv = *vals
                    .get(cond)
                    .ok_or_else(|| format!("unbound SafetyAssert cond v{cond}"))?;
                if cv == 0 {
                    return Err(format!("SafetyAssert ({kind:?}) failed at node v{nid}"));
                }
                0
            }
            Op::Project { owner, index } => *gamma_projs
                .get(&(*owner, *index))
                .ok_or_else(|| {
                    format!("Project v{nid} references unknown owner v{owner}[{index}]")
                })?,
            Op::Gamma {
                pred,
                inputs,
                branches,
                output_tys,
            } => {
                if branches.len() < 2 || output_tys.is_empty() {
                    return Err(format!("malformed Gamma node v{nid}"));
                }
                let pv = *vals
                    .get(pred)
                    .ok_or_else(|| format!("unbound Gamma pred v{pred}"))?;
                let pty = func.nodes[*pred].ty;
                let bidx = if branches.len() == 2 {
                    let take_true = if pty == ElemTy::Bool {
                        pv != 0
                    } else {
                        (pv & 1) != 0
                    };
                    usize::from(take_true)
                } else {
                    let max_idx = branches.len() - 1;
                    let idx = trunc_carrier(pv, pty) as usize;
                    if idx < max_idx { idx } else { max_idx }
                };
                let mut in_vals = Vec::with_capacity(inputs.len());
                for &inp in inputs {
                    let iv = *vals
                        .get(&inp)
                        .ok_or_else(|| format!("unbound Gamma input v{inp}"))?;
                    in_vals.push(iv);
                }
                let mut sub_vals = vals.clone();
                let outs = eval_rattle_region(func, branches[bidx], &in_vals, &mut sub_vals)?;
                if outs.len() != output_tys.len() {
                    return Err(format!(
                        "Gamma v{nid} branch[{bidx}] output arity mismatch: got {}, expected {}",
                        outs.len(),
                        output_tys.len()
                    ));
                }
                for (k, (&ov, &oty)) in outs.iter().zip(output_tys.iter()).enumerate() {
                    gamma_projs.insert((nid, k), trunc_carrier(ov, oty));
                }
                trunc_carrier(outs[0], output_tys[0])
            }
            Op::ConstInt(c) => trunc_carrier(*c as u64, nty),
            Op::ConstF32(bits) => u64::from(*bits),
            Op::ConstF64(bits) => *bits,
            Op::Add(a, b) if nty == ElemTy::F32 => {
                u64::from((f32::from_bits(vals[a] as u32) + f32::from_bits(vals[b] as u32)).to_bits())
            }
            Op::Sub(a, b) if nty == ElemTy::F32 => {
                u64::from((f32::from_bits(vals[a] as u32) - f32::from_bits(vals[b] as u32)).to_bits())
            }
            Op::Mul(a, b) if nty == ElemTy::F32 => {
                u64::from((f32::from_bits(vals[a] as u32) * f32::from_bits(vals[b] as u32)).to_bits())
            }
            Op::Div(a, b) if nty == ElemTy::F32 => u64::from(
                core::ops::Div::div(f32::from_bits(vals[a] as u32), f32::from_bits(vals[b] as u32))
                    .to_bits(),
            ),
            Op::Neg(a) if nty == ElemTy::F32 => {
                u64::from((-f32::from_bits(vals[a] as u32)).to_bits())
            }
            Op::Abs(a) if nty == ElemTy::F32 => {
                u64::from(f32::from_bits(vals[a] as u32).abs().to_bits())
            }
            Op::FSqrt(a) if nty == ElemTy::F32 => {
                u64::from(f32::from_bits(vals[a] as u32).sqrt().to_bits())
            }
            Op::Fma(a, b, c) if nty == ElemTy::F32 => u64::from(
                f32::from_bits(vals[a] as u32)
                    .mul_add(f32::from_bits(vals[b] as u32), f32::from_bits(vals[c] as u32))
                    .to_bits(),
            ),
            Op::Min(a, b) if nty == ElemTy::F32 => {
                u64::from(f32::from_bits(vals[a] as u32).min(f32::from_bits(vals[b] as u32)).to_bits())
            }
            Op::Max(a, b) if nty == ElemTy::F32 => {
                u64::from(f32::from_bits(vals[a] as u32).max(f32::from_bits(vals[b] as u32)).to_bits())
            }
            Op::Add(a, b) => trunc_carrier(vals[a].wrapping_add(vals[b]), nty),
            Op::Sub(a, b) => trunc_carrier(vals[a].wrapping_sub(vals[b]), nty),
            Op::Mul(a, b) => trunc_carrier(vals[a].wrapping_mul(vals[b]), nty),
            Op::Neg(a) => trunc_carrier(vals[a].wrapping_neg(), nty),
            Op::BitAnd(a, b) => trunc_carrier(vals[a] & vals[b], nty),
            Op::BitOr(a, b) => trunc_carrier(vals[a] | vals[b], nty),
            Op::BitXor(a, b) => trunc_carrier(vals[a] ^ vals[b], nty),
            Op::BitNot(a) => {
                if nty == ElemTy::Bool {
                    u64::from(vals[a] == 0)
                } else {
                    trunc_carrier(!vals[a], nty)
                }
            }
            Op::Shl(a, b) => {
                let sh = (vals[b] & u64::from(nty.bits().saturating_sub(1))) as u32;
                trunc_carrier(trunc_carrier(vals[a], nty).wrapping_shl(sh), nty)
            }
            Op::Ushr(a, b) => {
                let sh = (vals[b] & u64::from(nty.bits().saturating_sub(1))) as u32;
                trunc_carrier(trunc_carrier(vals[a], nty).wrapping_shr(sh), nty)
            }
            Op::Shr(a, b) => {
                let sh = (vals[b] & u64::from(nty.bits().saturating_sub(1))) as u32;
                trunc_carrier(as_signed_carrier(vals[a], nty).wrapping_shr(sh) as u64, nty)
            }
            Op::Cmp(kind, a, b) => {
                eval_cmp_carrier(*kind, vals[a], func.nodes[*a].ty, vals[b], func.nodes[*b].ty)?
            }
            Op::Select { cond, t_val, f_val } => {
                let cty = func.nodes[*cond].ty;
                let take_true = if cty == ElemTy::Bool {
                    vals[cond] != 0
                } else {
                    (vals[cond] & 1) != 0
                };
                trunc_carrier(if take_true { vals[t_val] } else { vals[f_val] }, nty)
            }
            Op::Cast { val, to, signed } => {
                let src_ty = func.nodes[*val].ty;
                let raw = vals[val];
                if *to == ElemTy::Bool {
                    u64::from(trunc_carrier(raw, src_ty) != 0)
                } else if src_ty == ElemTy::Bool {
                    u64::from(raw != 0)
                } else if *to == ElemTy::F32 && !src_ty.is_float() {
                    let f = if *signed || src_ty.is_signed() {
                        as_signed_carrier(raw, src_ty) as f32
                    } else {
                        trunc_carrier(raw, src_ty) as f32
                    };
                    u64::from(f.to_bits())
                } else if !to.is_float() && src_ty == ElemTy::F32 {
                    let f = f32::from_bits(raw as u32);
                    if to.is_signed() {
                        trunc_carrier((f as i32) as u64, *to)
                    } else {
                        trunc_carrier(u64::from(f as u32), *to)
                    }
                } else if to.bits() > src_ty.bits() && *signed {
                    trunc_carrier(as_signed_carrier(raw, src_ty) as u64, *to)
                } else {
                    trunc_carrier(trunc_carrier(raw, src_ty), *to)
                }
            }
            other => {
                return Err(format!(
                    "unsupported RVSDG op in eval_emitted_rattle_scalar: {other:?}"
                ));
            }
        };
        vals.insert(nid, v);
    }
    let mut out = Vec::with_capacity(region.results.len());
    for &rnid in &region.results {
        let rv = *vals
            .get(&rnid)
            .ok_or_else(|| format!("unbound region result v{rnid}"))?;
        out.push(rv);
    }
    Ok(out)
}

/// Fail-closed scalar RVSDG evaluator covering every op emitted by
/// `emit_rattle_from_agda_rvsdg` (`Add`, `Sub`, `Mul`, `Neg`, bitwise ops,
/// `Shl`/`Ushr`/`Shr`, `Cmp`, `Select`, `Cast`, `Gamma`/`Project`, and `F32` ops)
/// across `I8..I64`, `U8..U64`, `Bool`, and `F32` carriers.
pub fn eval_emitted_rattle_scalar(func: &Function, args: &[u64]) -> Result<u64, String> {
    if !func.bufs.is_empty() {
        return Err("eval_emitted_rattle_scalar rejects buffer-backed functions".into());
    }
    if func.return_tys.len() != 1 || args.len() != func.params.len() {
        return Err("eval_emitted_rattle_scalar arity mismatch".into());
    }
    let _ = carrier_ty_name(func.return_tys[0])?;
    let mut vals = BTreeMap::new();
    let res = eval_rattle_region(func, func.root_region, args, &mut vals)?;
    if res.len() != 1 {
        return Err("eval_emitted_rattle_scalar expected 1 root result".into());
    }
    Ok(trunc_carrier(res[0], func.return_tys[0]))
}
