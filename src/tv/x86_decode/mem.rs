//! Scalar and 256-bit vector memory addressing, `ValueDomain` lane assertions,
//! and buffer array load/store encoding for raw `x86_64` byte validation.

use crate::ir::{ElemTy, Function};

use crate::tv::rvsdg_bv::SharedBvInputs;
use crate::tv::smt2::{
    SmtBuilder, TvError, arr_select, arr_store, bv_i64, bv_u64, bvadd, bvmul, bvsdiv,
    cast_bv64_to_elem_ty, concat, extract, sign_extend, zero_extend,
};

use super::{ExecState, MemAddr, RSP, RegVal, RmOperand};

pub(super) fn width_to_elem_ty(bytes: u8, signed: bool) -> ElemTy {
    match (bytes, signed) {
        (1, false) => ElemTy::U8,
        (1, true) => ElemTy::I8,
        (2, false) => ElemTy::U16,
        (2, true) => ElemTy::I16,
        (4, false) => ElemTy::U32,
        (4, true) => ElemTy::I32,
        _ => ElemTy::I64,
    }
}

pub(crate) fn mask_for_width(val: u64, width: u16) -> u64 {
    if width >= 64 {
        val
    } else {
        val & ((1u64 << u32::from(width)) - 1)
    }
}

pub(crate) fn extract_w(expr: &str, width: u16) -> String {
    if width >= 64 {
        expr.to_owned()
    } else {
        extract(width - 1, 0, expr)
    }
}

pub(crate) fn zext_to_64(expr: &str, width: u16) -> String {
    if width >= 64 {
        expr.to_owned()
    } else {
        zero_extend(64 - width, expr)
    }
}

pub(crate) fn concat_le_lanes(lanes: &[String]) -> String {
    let mut acc = lanes[0].clone();
    for lane in &lanes[1..] {
        acc = concat(lane, &acc);
    }
    acc
}

pub(crate) fn extend_to_ymm256(expr: &str, bits: u16) -> String {
    if bits >= 256 {
        expr.to_owned()
    } else {
        zero_extend(256 - bits, expr)
    }
}

fn resolve_mem_elem_idx(
    builder: &mut SmtBuilder,
    state: &ExecState,
    ir: &Function,
    addr: MemAddr,
    tag: &str,
) -> Result<(usize, String, Option<u64>), TvError> {
    let base_r = addr.base.ok_or_else(|| {
        TvError::LoweringStructure("memory operand missing base register".to_owned())
    })?;
    let base_val = &state.regs[usize::from(base_r)];
    let (b_idx, base_off) = base_val.ptr.ok_or_else(|| {
        TvError::LoweringStructure(format!(
            "memory access through non-buffer register r{base_r}"
        ))
    })?;
    let decl = ir
        .bufs
        .get(b_idx)
        .ok_or_else(|| TvError::LoweringStructure(format!("invalid buffer id {b_idx}")))?;
    let elem_bytes = i64::from(decl.elem_ty.bytes()).max(1);
    let total_disp = base_off + i64::from(addr.disp);

    if let Some((idx_r, scale)) = addr.index {
        let idx_val = &state.regs[usize::from(idx_r)];
        let scale_i = i64::from(scale);
        let disp_elems = total_disp / elem_bytes;
        let idx_bv = if scale_i == elem_bytes {
            if disp_elems == 0 {
                idx_val.bv.clone()
            } else {
                builder.define_bv(
                    &format!("{tag}_idx"),
                    64,
                    &bvadd(&idx_val.bv, &bv_i64(disp_elems, 64)),
                )
            }
        } else {
            let scaled = bvmul(&idx_val.bv, &bv_i64(scale_i, 64));
            let byte_off = if total_disp == 0 {
                scaled
            } else {
                bvadd(&scaled, &bv_i64(total_disp, 64))
            };
            let elem_idx = if elem_bytes == 1 {
                byte_off
            } else {
                bvsdiv(&byte_off, &bv_i64(elem_bytes, 64))
            };
            builder.define_bv(&format!("{tag}_idx"), 64, &elem_idx)
        };
        let conc_idx = if total_disp % elem_bytes == 0 {
            idx_val.concrete.and_then(|c| {
                (c as i64)
                    .checked_mul(scale_i)?
                    .checked_add(total_disp)
                    .map(|off| (off / elem_bytes) as u64)
            })
        } else {
            None
        };
        Ok((b_idx, idx_bv, conc_idx))
    } else if total_disp % elem_bytes == 0 {
        let disp_elems = total_disp / elem_bytes;
        let idx_bv = builder.define_bv(&format!("{tag}_idx"), 64, &bv_i64(disp_elems, 64));
        Ok((b_idx, idx_bv, Some(disp_elems as u64)))
    } else {
        let disp_elems = total_disp / elem_bytes;
        let idx_bv = builder.define_bv(&format!("{tag}_idx"), 64, &bv_i64(disp_elems, 64));
        Ok((b_idx, idx_bv, None))
    }
}

fn resolve_stack_off(state: &ExecState, addr: MemAddr) -> Option<i64> {
    if addr.index.is_some() {
        return None;
    }
    let base_off = match addr.base {
        Some(r) if r == RSP => state.rsp_off,
        Some(r) => state.regs[usize::from(r)].stack_off?,
        None => return None,
    };
    Some(base_off + i64::from(addr.disp))
}

fn is_null_trap_addr(state: &ExecState, addr: MemAddr) -> bool {
    if let Some(base_r) = addr.base {
        let rv = &state.regs[usize::from(base_r)];
        return rv.ptr.is_none()
            && rv.concrete == Some(0)
            && addr.index.is_none()
            && addr.disp == 0;
    }
    false
}

pub(super) fn read_rm(
    builder: &mut SmtBuilder,
    state: &ExecState,
    ir: &Function,
    inputs: &SharedBvInputs,
    rm: RmOperand,
    bytes: u8,
    signed: bool,
    tag: &str,
) -> Result<(RegVal, bool), TvError> {
    match rm {
        RmOperand::Reg(r) => {
            let rv = &state.regs[usize::from(r)];
            if bytes == 8 && !signed {
                return Ok((rv.clone(), false));
            }
            let ty = width_to_elem_ty(bytes, signed);
            let casted_bv = builder.define_bv(
                &format!("{tag}_ldreg"),
                64,
                &cast_bv64_to_elem_ty(&rv.bv, ty),
            );
            let conc = rv.concrete.map(|c| ty.cast_i64(c as i64) as u64);
            Ok((RegVal::val(casted_bv, conc, None), false))
        }
        RmOperand::Mem(addr) => {
            if is_null_trap_addr(state, addr) {
                return Ok((RegVal::sym(bv_u64(0, 64)), true));
            }
            if let Some(off) = resolve_stack_off(state, addr) {
                let rv = state.stack.get(&off).cloned().ok_or_else(|| {
                    TvError::LoweringStructure(format!(
                        "read of uninitialized stack slot at rsp_off={off}"
                    ))
                })?;
                if bytes == 8 && !signed {
                    return Ok((rv, false));
                }
                let ty = width_to_elem_ty(bytes, signed);
                let casted_bv = builder.define_bv(
                    &format!("{tag}_ldstk"),
                    64,
                    &cast_bv64_to_elem_ty(&rv.bv, ty),
                );
                let conc = rv.concrete.map(|c| ty.cast_i64(c as i64) as u64);
                return Ok((RegVal::val(casted_bv, conc, None), false));
            }
            if addr.disp == -8
                && addr.index.is_none()
                && bytes == 8
                && let Some(br) = addr.base
                && let Some((b_idx, 0)) = state.regs[usize::from(br)].ptr
            {
                let len_bv = inputs.buf_lens.get(b_idx).cloned().ok_or_else(|| {
                    TvError::LoweringStructure(format!("missing buf_len for buffer {b_idx}"))
                })?;
                let conc_len = ir
                    .bufs
                    .get(b_idx)
                    .and_then(|d| d.known_len())
                    .map(|n| n as u64);
                return Ok((RegVal::val(len_bv, conc_len, None), false));
            }

            let (b_idx, idx_bv, conc_idx) = resolve_mem_elem_idx(builder, state, ir, addr, tag)?;
            let decl = &ir.bufs[b_idx];
            let elem_bytes = usize::from(decl.elem_ty.bytes()).max(1);
            let req_bytes = usize::from(bytes);
            if req_bytes > elem_bytes && req_bytes.is_multiple_of(elem_bytes) {
                let elem_bits = u16::try_from(elem_bytes * 8).expect("elem bits fit u16");
                let dom = decl.domain.meet(decl.elem_ty.natural_domain());
                let num_elems = req_bytes / elem_bytes;
                let mut lanes = Vec::with_capacity(num_elems);
                for lane in 0..num_elems {
                    let lane_idx = match conc_idx {
                        Some(k) => bv_u64(k + lane as u64, 64),
                        None if lane == 0 => idx_bv.clone(),
                        None => bvadd(&idx_bv, &bv_u64(lane as u64, 64)),
                    };
                    let raw = arr_select(&state.mems[b_idx], &lane_idx);
                    let canon = cast_bv64_to_elem_ty(&raw, decl.elem_ty);
                    let canon_sym = builder.define_bv(&format!("{tag}_canon{lane}"), 64, &canon);
                    builder.assert_value_domain(&canon_sym, decl.elem_ty, dom);
                    let lane_bv = if elem_bits == 64 {
                        canon_sym
                    } else {
                        extract(elem_bits - 1, 0, &canon_sym)
                    };
                    lanes.push(lane_bv);
                }
                let packed = concat_le_lanes(&lanes);
                let total_bits = u16::try_from(req_bytes * 8).expect("bits fit u16");
                let wide = if total_bits >= 64 {
                    packed
                } else if signed {
                    sign_extend(64 - total_bits, &packed)
                } else {
                    zero_extend(64 - total_bits, &packed)
                };
                let final_bv = builder.define_bv(&format!("{tag}_ldwide"), 64, &wide);
                return Ok((RegVal::sym(final_bv), false));
            }
            let sel_idx = match conc_idx {
                Some(k) => bv_u64(k, 64),
                None => idx_bv,
            };
            let raw = arr_select(&state.mems[b_idx], &sel_idx);
            let canon = cast_bv64_to_elem_ty(&raw, decl.elem_ty);
            let canon_sym = builder.define_bv(&format!("{tag}_canon"), 64, &canon);
            builder.assert_value_domain(
                &canon_sym,
                decl.elem_ty,
                decl.domain.meet(decl.elem_ty.natural_domain()),
            );
            let insn_ty = width_to_elem_ty(bytes, signed);
            let final_bv = if insn_ty == decl.elem_ty {
                canon_sym
            } else {
                builder.define_bv(
                    &format!("{tag}_ldcast"),
                    64,
                    &cast_bv64_to_elem_ty(&canon_sym, insn_ty),
                )
            };
            Ok((RegVal::sym(final_bv), false))
        }
        RmOperand::RipConst { .. } => Err(TvError::UnsupportedIr(
            "RIP-relative constant operand is disallowed on scalar read".to_owned(),
        )),
    }
}

pub(super) fn write_rm(
    builder: &mut SmtBuilder,
    state: &mut ExecState,
    ir: &Function,
    rm: RmOperand,
    val: RegVal,
    bytes: u8,
    tag: &str,
) -> Result<bool, TvError> {
    match rm {
        RmOperand::Reg(r) => {
            if bytes == 8 {
                state.regs[usize::from(r)] = val;
            } else if bytes == 4 {
                let z = builder.define_bv(
                    &format!("{tag}_z32"),
                    64,
                    &zero_extend(32, &extract(31, 0, &val.bv)),
                );
                state.regs[usize::from(r)] =
                    RegVal::val(z, val.concrete.map(|c| c & 0xFFFF_FFFF), None);
            } else if bytes == 1 {
                let prev = &state.regs[usize::from(r)];
                let hi = extract(63, 8, &prev.bv);
                let lo = extract(7, 0, &val.bv);
                let merged = builder.define_bv(&format!("{tag}_w8"), 64, &concat(&hi, &lo));
                let conc = match (prev.concrete, val.concrete) {
                    (Some(p), Some(v)) => Some((p & !0xFF) | (v & 0xFF)),
                    _ => None,
                };
                state.regs[usize::from(r)] = RegVal::val(merged, conc, None);
            } else {
                let prev = &state.regs[usize::from(r)];
                let hi = extract(63, 16, &prev.bv);
                let lo = extract(15, 0, &val.bv);
                let merged = builder.define_bv(&format!("{tag}_w16"), 64, &concat(&hi, &lo));
                let conc = match (prev.concrete, val.concrete) {
                    (Some(p), Some(v)) => Some((p & !0xFFFF) | (v & 0xFFFF)),
                    _ => None,
                };
                state.regs[usize::from(r)] = RegVal::val(merged, conc, None);
            }
            Ok(false)
        }
        RmOperand::Mem(addr) => {
            if is_null_trap_addr(state, addr) {
                return Ok(true);
            }
            if let Some(off) = resolve_stack_off(state, addr) {
                let stored_val = if bytes == 8 {
                    val
                } else {
                    let ty = width_to_elem_ty(bytes, false);
                    let narrowed = builder.define_bv(
                        &format!("{tag}_ststk"),
                        64,
                        &cast_bv64_to_elem_ty(&val.bv, ty),
                    );
                    let conc = val.concrete.map(|c| ty.cast_i64(c as i64) as u64);
                    RegVal::val(narrowed, conc, None)
                };
                state.stack.insert(off, stored_val);
                return Ok(false);
            }
            let (b_idx, idx_bv, conc_idx) = resolve_mem_elem_idx(builder, state, ir, addr, tag)?;
            state.store_slots.record(b_idx, conc_idx);
            let decl = &ir.bufs[b_idx];
            let store_ty = if usize::from(bytes) == usize::from(decl.elem_ty.bytes()) {
                decl.elem_ty
            } else {
                width_to_elem_ty(bytes, false)
            };
            let stored = cast_bv64_to_elem_ty(&val.bv, store_ty);
            let st_idx = match conc_idx {
                Some(k) => bv_u64(k, 64),
                None => idx_bv,
            };
            let next_mem = arr_store(&state.mems[b_idx], &st_idx, &stored);
            state.mems[b_idx] = builder.define_array(&format!("{tag}_st_b{b_idx}"), &next_mem);
            Ok(false)
        }
        RmOperand::RipConst { .. } => Err(TvError::UnsupportedIr(
            "RIP-relative constant operand is read-only".to_owned(),
        )),
    }
}

fn read_rip_const_bits(
    builder: &mut SmtBuilder,
    code_bytes: &[u8],
    code_len: usize,
    target_pc: usize,
    total_bytes: u8,
    tag: &str,
) -> Result<String, TvError> {
    if !matches!(total_bytes, 4 | 16 | 32) {
        return Err(TvError::UnsupportedIr(format!(
            "RIP-relative constant load width {total_bytes}B unsupported"
        )));
    }
    let end = target_pc
        .checked_add(usize::from(total_bytes))
        .ok_or_else(|| {
            TvError::LoweringStructure("RIP-relative constant end overflow".to_owned())
        })?;
    if target_pc < code_len || end > code_bytes.len() {
        return Err(TvError::LoweringStructure(format!(
            "RIP-relative constant [{target_pc}..{end}) outside trailing pool [{code_len}..{})",
            code_bytes.len()
        )));
    }
    let slice = &code_bytes[target_pc..end];
    let total_bits = u16::from(total_bytes) * 8;
    let expr = if total_bytes == 4 {
        let v = u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
        bv_u64(u64::from(v), 32)
    } else {
        let mut lanes = Vec::with_capacity(slice.len() / 8);
        for chunk in slice.chunks_exact(8) {
            let v = u64::from_le_bytes(chunk.try_into().expect("8B chunk"));
            lanes.push(bv_u64(v, 64));
        }
        concat_le_lanes(&lanes)
    };
    Ok(builder.define_bv(&format!("{tag}_ripc"), total_bits, &expr))
}

pub(super) fn read_vec_rm_bits(
    builder: &mut SmtBuilder,
    state: &ExecState,
    ir: &Function,
    rm: RmOperand,
    total_bytes: u8,
    rip_pool: Option<(&[u8], usize)>,
    tag: &str,
) -> Result<(String, bool), TvError> {
    let total_bits = u16::from(total_bytes) * 8;
    match rm {
        RmOperand::Reg(r) => {
            let ymm = &state.ymms[usize::from(r)];
            let bv = if total_bits >= 256 {
                ymm.clone()
            } else {
                extract(total_bits - 1, 0, ymm)
            };
            Ok((bv, false))
        }
        RmOperand::Mem(addr) => {
            if is_null_trap_addr(state, addr) {
                return Ok((bv_u64(0, total_bits), true));
            }
            if let Some(off) = resolve_stack_off(state, addr) {
                let ymm = state.vec_stack.get(&off).ok_or_else(|| {
                    TvError::LoweringStructure(format!(
                        "read of uninitialized vector stack slot at rsp_off={off}"
                    ))
                })?;
                let bv = if total_bits >= 256 {
                    ymm.clone()
                } else {
                    extract(total_bits - 1, 0, ymm)
                };
                return Ok((bv, false));
            }
            let (b_idx, base_idx_bv, conc_idx) =
                resolve_mem_elem_idx(builder, state, ir, addr, tag)?;
            let decl = &ir.bufs[b_idx];
            let elem_bytes = usize::from(decl.elem_ty.bytes()).max(1);
            let elem_bits = u16::try_from(elem_bytes * 8).expect("elem bits fit u16");
            let dom = decl.domain.meet(decl.elem_ty.natural_domain());
            let req_bytes = usize::from(total_bytes);
            if req_bytes >= elem_bytes && req_bytes % elem_bytes == 0 {
                let num_elems = req_bytes / elem_bytes;
                let mut lanes = Vec::with_capacity(num_elems);
                for lane in 0..num_elems {
                    let lane_idx = match conc_idx {
                        Some(k) => bv_u64(k + lane as u64, 64),
                        None if lane == 0 => base_idx_bv.clone(),
                        None => bvadd(&base_idx_bv, &bv_u64(lane as u64, 64)),
                    };
                    let raw = arr_select(&state.mems[b_idx], &lane_idx);
                    let canon = cast_bv64_to_elem_ty(&raw, decl.elem_ty);
                    let canon_sym = builder.define_bv(&format!("{tag}_vld{lane}"), 64, &canon);
                    builder.assert_value_domain(&canon_sym, decl.elem_ty, dom);
                    let lane_bv = if elem_bits == 64 {
                        canon_sym
                    } else {
                        extract(elem_bits - 1, 0, &canon_sym)
                    };
                    lanes.push(lane_bv);
                }
                let packed = concat_le_lanes(&lanes);
                Ok((
                    builder.define_bv(&format!("{tag}_vld"), total_bits, &packed),
                    false,
                ))
            } else if req_bytes < elem_bytes {
                let lane_idx = match conc_idx {
                    Some(k) => bv_u64(k, 64),
                    None => base_idx_bv,
                };
                let raw = arr_select(&state.mems[b_idx], &lane_idx);
                let canon = cast_bv64_to_elem_ty(&raw, decl.elem_ty);
                let canon_sym = builder.define_bv(&format!("{tag}_vld0"), 64, &canon);
                builder.assert_value_domain(&canon_sym, decl.elem_ty, dom);
                let sub = extract(total_bits - 1, 0, &canon_sym);
                Ok((
                    builder.define_bv(&format!("{tag}_vld"), total_bits, &sub),
                    false,
                ))
            } else {
                Err(TvError::LoweringStructure(format!(
                    "vector load size {req_bytes}B incompatible with buffer {b_idx} elem size {elem_bytes}B"
                )))
            }
        }
        RmOperand::RipConst { target_pc } => {
            let (code_bytes, code_len) = rip_pool.ok_or_else(|| {
                TvError::UnsupportedIr(
                    "RIP-relative constant load only allowed on vpbroadcastd/vpand/vpor/vmovdqu"
                        .to_owned(),
                )
            })?;
            let bv =
                read_rip_const_bits(builder, code_bytes, code_len, target_pc, total_bytes, tag)?;
            Ok((bv, false))
        }
    }
}

pub(super) fn write_vec_rm_bits(
    builder: &mut SmtBuilder,
    state: &mut ExecState,
    ir: &Function,
    rm: RmOperand,
    val_bv: &str,
    total_bytes: u8,
    tag: &str,
) -> Result<bool, TvError> {
    let total_bits = u16::from(total_bytes) * 8;
    match rm {
        RmOperand::Reg(r) => {
            let ymm_expr = extend_to_ymm256(val_bv, total_bits);
            state.ymms[usize::from(r)] = builder.define_bv(&format!("{tag}_vreg"), 256, &ymm_expr);
            Ok(false)
        }
        RmOperand::Mem(addr) => {
            if is_null_trap_addr(state, addr) {
                return Ok(true);
            }
            if let Some(off) = resolve_stack_off(state, addr) {
                let ymm_expr = extend_to_ymm256(val_bv, total_bits);
                state.vec_stack.insert(
                    off,
                    builder.define_bv(&format!("{tag}_vstk"), 256, &ymm_expr),
                );
                return Ok(false);
            }
            let (b_idx, base_idx_bv, conc_idx) =
                resolve_mem_elem_idx(builder, state, ir, addr, tag)?;
            let decl = &ir.bufs[b_idx];
            let elem_bytes = usize::from(decl.elem_ty.bytes()).max(1);
            let elem_bits = u16::try_from(elem_bytes * 8).expect("elem bits fit u16");
            let req_bytes = usize::from(total_bytes);
            if req_bytes % elem_bytes != 0 {
                return Err(TvError::LoweringStructure(format!(
                    "vector store size {req_bytes}B not divisible by buffer {b_idx} elem size {elem_bytes}B"
                )));
            }
            let num_elems = req_bytes / elem_bytes;
            let mut cur_mem = state.mems[b_idx].clone();
            for lane in 0..num_elems {
                let slot_conc = conc_idx.map(|k| k + lane as u64);
                state.store_slots.record(b_idx, slot_conc);
                let st_idx = match slot_conc {
                    Some(k) => bv_u64(k, 64),
                    None if lane == 0 => base_idx_bv.clone(),
                    None => bvadd(&base_idx_bv, &bv_u64(lane as u64, 64)),
                };
                let lo = u16::try_from(lane * elem_bytes * 8).expect("bit offset fit u16");
                let hi = lo + elem_bits - 1;
                let slice = if total_bits == elem_bits {
                    val_bv.to_owned()
                } else {
                    extract(hi, lo, val_bv)
                };
                let raw64 = if elem_bits < 64 {
                    zero_extend(64 - elem_bits, &slice)
                } else {
                    slice
                };
                let stored = cast_bv64_to_elem_ty(&raw64, decl.elem_ty);
                cur_mem = arr_store(&cur_mem, &st_idx, &stored);
            }
            state.mems[b_idx] = builder.define_array(&format!("{tag}_vst_b{b_idx}"), &cur_mem);
            Ok(false)
        }
        RmOperand::RipConst { .. } => Err(TvError::UnsupportedIr(
            "RIP-relative constant operand is read-only".to_owned(),
        )),
    }
}
