//! VEX FP (`f32`) and VEX integer vector helpers for `LocalState`.

use crate::ir::{BufAccess, Function};
use crate::tv::smt2::{
    SmtBuilder, TvError, arr_select, arr_store, bv_u64, bvadd, bvand, bvor, bvxor,
    cast_bv64_to_elem_ty, concat, extract, zero_extend,
};
use crate::tv::smt2_fp::FP32_RNE;
use crate::tv::smt2_fp_mem::{
    PackedF32LaneOp, ScalarFpBitwise, ScalarFpCvtKind, VexFpOp, build_vex_packed_f32_ymm,
    build_vex_scalar_alu_bv32, build_vex_scalar_fma_bv32, build_vucomiss_flags, bv32_to_fp32,
    define_fp32, fp_cse::resolve_lo32, fp32_to_ieee_bv,
};
use crate::tv::x86_decode::RmOperand;
use crate::tv::x86_decode::mem::{concat_le_lanes, extract_w};

use super::step_alu::LocalFlags;
use super::step_mem::{
    LocalState, LocalVal, MemTarget, read_rip_const, read_scalar_rm, resolve_mem_elem_idx,
};

pub(super) fn read_vec_rm(
    b: &mut SmtBuilder,
    st: &LocalState,
    ir: &Function,
    text: &[u8],
    code_len: usize,
    rm: RmOperand,
    bytes: u8,
    tag: &str,
) -> Result<Option<String>, TvError> {
    match rm {
        RmOperand::Reg(r) => {
            let y = &st.ymms[usize::from(r)];
            Ok(Some(match bytes {
                4 => resolve_lo32(b, y),
                8 => extract(63, 0, y),
                16 => extract(127, 0, y),
                _ => y.clone(),
            }))
        }
        RmOperand::RipConst { target_pc } => Ok(Some(
            read_rip_const(b, text, code_len, target_pc, bytes, tag)?.0,
        )),
        RmOperand::Mem(addr) => match st.classify_mem_addr(addr) {
            MemTarget::NullTrap => Ok(None),
            MemTarget::Stack(soff) => {
                if bytes >= 16 {
                    let y = st.vec_stack.get(&soff).ok_or_else(|| {
                        TvError::LoweringStructure(format!("uninit vec stack read at {soff}"))
                    })?;
                    return Ok(Some(if bytes == 16 {
                        extract(127, 0, y)
                    } else {
                        y.clone()
                    }));
                }
                let rv = st.stack.get(&soff).ok_or_else(|| {
                    TvError::LoweringStructure(format!("uninit stack read at {soff}"))
                })?;
                Ok(Some(extract_w(&rv.bv, u16::from(bytes) * 8)))
            }
            MemTarget::General => {
                let (b_idx, idx_bv) = resolve_mem_elem_idx(b, st, ir, addr, tag)?;
                let eb = ir.bufs[b_idx].elem_ty.bytes().max(1);
                let n_elems = (usize::from(bytes) / usize::from(eb)).max(1);
                let lane_bits = u16::from(eb) * 8;
                let mut lanes = Vec::with_capacity(n_elems);
                for k in 0..n_elems {
                    let idx_k = if k == 0 {
                        idx_bv.clone()
                    } else {
                        bvadd(&idx_bv, &bv_u64(k as u64, 64))
                    };
                    lanes.push(extract_w(&arr_select(&st.mems[b_idx], &idx_k), lane_bits));
                }
                let expr = if n_elems == 1 {
                    lanes[0].clone()
                } else {
                    concat_le_lanes(&lanes)
                };
                Ok(Some(b.define_bv(
                    &format!("{tag}_vld"),
                    u16::from(bytes) * 8,
                    &expr,
                )))
            }
        },
    }
}

pub(super) fn write_vec_rm(
    b: &mut SmtBuilder,
    st: &mut LocalState,
    ir: &Function,
    rm: RmOperand,
    val_bv: &str,
    bytes: u8,
    tag: &str,
) -> Result<bool, TvError> {
    match rm {
        RmOperand::Reg(r) => {
            let bits = u16::from(bytes) * 8;
            let ymm = if bits < 256 {
                zero_extend(256 - bits, val_bv)
            } else {
                val_bv.to_owned()
            };
            st.ymms[usize::from(r)] = b.define_bv(tag, 256, &ymm);
            Ok(false)
        }
        RmOperand::RipConst { .. } => {
            Err(TvError::LoweringStructure("write to RipConst".to_owned()))
        }
        RmOperand::Mem(addr) => match st.classify_mem_addr(addr) {
            MemTarget::NullTrap => Ok(true),
            MemTarget::Stack(soff) => {
                if bytes >= 16 {
                    let y = if bytes == 16 {
                        zero_extend(128, val_bv)
                    } else {
                        val_bv.to_owned()
                    };
                    st.vec_stack.insert(soff, b.define_bv(tag, 256, &y));
                } else {
                    let v64 = zero_extend(64 - u16::from(bytes) * 8, val_bv);
                    st.stack
                        .insert(soff, LocalVal::sym(b.define_bv(tag, 64, &v64)));
                }
                Ok(false)
            }
            MemTarget::General => {
                let (b_idx, idx_bv) = resolve_mem_elem_idx(b, st, ir, addr, tag)?;
                let decl = &ir.bufs[b_idx];
                if !matches!(decl.access, BufAccess::MutNoAlias) {
                    return Err(TvError::LoweringStructure(format!(
                        "write to read-only buffer {b_idx}"
                    )));
                }
                let eb = decl.elem_ty.bytes().max(1);
                let n_elems = (usize::from(bytes) / usize::from(eb)).max(1);
                let lane_bits = u16::from(eb) * 8;
                let mut mem = st.mems[b_idx].clone();
                for k in 0..n_elems {
                    let lo = (k as u16) * lane_bits;
                    let slice = extract(lo + lane_bits - 1, lo, val_bv);
                    let val64 = if lane_bits < 64 {
                        zero_extend(64 - lane_bits, &slice)
                    } else {
                        slice
                    };
                    let idx_k = if k == 0 {
                        idx_bv.clone()
                    } else {
                        bvadd(&idx_bv, &bv_u64(k as u64, 64))
                    };
                    mem = arr_store(&mem, &idx_k, &cast_bv64_to_elem_ty(&val64, decl.elem_ty));
                }
                st.mems[b_idx] = b.define_array(&format!("{tag}_vst"), &mem);
                Ok(false)
            }
        },
    }
}

fn step_vex_fp_mov(
    b: &mut SmtBuilder,
    st: &mut LocalState,
    ir: &Function,
    text: &[u8],
    code_len: usize,
    op: VexFpOp,
    tag: &str,
) -> Result<bool, TvError> {
    match op {
        VexFpOp::MovssLoad { dst, lhs, rm } => {
            let Some(v32) = read_vec_rm(b, st, ir, text, code_len, rm, 4, tag)? else {
                return Ok(true);
            };
            st.set_xmm_f32(
                b,
                dst,
                matches!(rm, RmOperand::Reg(_)).then_some(lhs),
                &v32,
                tag,
            );
        }
        VexFpOp::MovssStore { src, lhs, rm } => {
            let v32 = resolve_lo32(b, &st.ymms[usize::from(src)]);
            if let RmOperand::Reg(r) = rm {
                st.set_xmm_f32(b, r, Some(lhs), &v32, tag);
            } else if write_vec_rm(b, st, ir, rm, &v32, 4, tag)? {
                return Ok(true);
            }
        }
        VexFpOp::MovVec { dst, rm, l } => {
            let bytes = if l != 0 { 32 } else { 16 };
            let Some(v) = read_vec_rm(b, st, ir, text, code_len, rm, bytes, tag)? else {
                return Ok(true);
            };
            st.ymms[usize::from(dst)] = b.define_bv(
                tag,
                256,
                &if bytes == 16 { zero_extend(128, &v) } else { v },
            );
        }
        VexFpOp::MovVecStore { src, rm, l } => {
            let bytes = if l != 0 { 32 } else { 16 };
            let v = if bytes == 32 {
                st.ymms[usize::from(src)].clone()
            } else {
                extract(127, 0, &st.ymms[usize::from(src)])
            };
            return write_vec_rm(b, st, ir, rm, &v, bytes, tag);
        }
        VexFpOp::Unpcklps { dst, lhs, rm, l } => {
            let bytes = if l != 0 { 32 } else { 16 };
            let Some(rbv) = read_vec_rm(b, st, ir, text, code_len, rm, bytes, tag)? else {
                return Ok(true);
            };
            let lbv = &st.ymms[usize::from(lhs)];
            let lo = concat(
                &extract(63, 32, &rbv),
                &concat(
                    &extract(63, 32, lbv),
                    &concat(&extract(31, 0, &rbv), &extract(31, 0, lbv)),
                ),
            );
            let y = if l == 0 {
                zero_extend(128, &lo)
            } else {
                let hi = concat(
                    &extract(191, 160, &rbv),
                    &concat(
                        &extract(191, 160, lbv),
                        &concat(&extract(159, 128, &rbv), &extract(159, 128, lbv)),
                    ),
                );
                concat(&hi, &lo)
            };
            st.ymms[usize::from(dst)] = b.define_bv(tag, 256, &y);
        }
        _ => unreachable!(),
    }
    Ok(false)
}

fn step_vex_fp_alu_fma(
    b: &mut SmtBuilder,
    st: &mut LocalState,
    ir: &Function,
    text: &[u8],
    code_len: usize,
    op: VexFpOp,
    tag: &str,
) -> Result<bool, TvError> {
    match op {
        VexFpOp::ScalarAlu {
            op: fp_op,
            dst,
            lhs,
            rm,
        } => {
            let Some(b32) = read_vec_rm(b, st, ir, text, code_len, rm, 4, tag)? else {
                return Ok(true);
            };
            let a32 = resolve_lo32(b, &st.ymms[usize::from(lhs)]);
            let alu_expr = build_vex_scalar_alu_bv32(b, tag, fp_op, &a32, &b32);
            let r32 = b.define_bv(&format!("{tag}_fp"), 32, &alu_expr);
            st.set_xmm_f32(b, dst, Some(lhs), &r32, tag);
        }
        VexFpOp::ScalarFma { kind, dst, lhs, rm } => {
            let Some(r32) = read_vec_rm(b, st, ir, text, code_len, rm, 4, tag)? else {
                return Ok(true);
            };
            let d32 = resolve_lo32(b, &st.ymms[usize::from(dst)]);
            let l32 = resolve_lo32(b, &st.ymms[usize::from(lhs)]);
            let fma_expr = build_vex_scalar_fma_bv32(b, tag, kind, &d32, &l32, &r32);
            let f32s = b.define_bv(&format!("{tag}_fma"), 32, &fma_expr);
            st.set_xmm_f32(b, dst, Some(dst), &f32s, tag);
        }
        VexFpOp::PackedAlu {
            op: fp_op,
            dst,
            lhs,
            rm,
            l,
        } => {
            let bytes = if l != 0 { 32 } else { 16 };
            let Some(rbv) = read_vec_rm(b, st, ir, text, code_len, rm, bytes, tag)? else {
                return Ok(true);
            };
            let lbv = st.ymms[usize::from(lhs)].clone();
            st.ymms[usize::from(dst)] =
                build_vex_packed_f32_ymm(b, tag, PackedF32LaneOp::Alu(fp_op), None, &lbv, &rbv, l);
        }
        VexFpOp::PackedFma {
            kind,
            dst,
            lhs,
            rm,
            l,
        } => {
            let bytes = if l != 0 { 32 } else { 16 };
            let Some(rbv) = read_vec_rm(b, st, ir, text, code_len, rm, bytes, tag)? else {
                return Ok(true);
            };
            let dbv = st.ymms[usize::from(dst)].clone();
            let lbv = st.ymms[usize::from(lhs)].clone();
            st.ymms[usize::from(dst)] = build_vex_packed_f32_ymm(
                b,
                tag,
                PackedF32LaneOp::Fma(kind),
                Some(&dbv),
                &lbv,
                &rbv,
                l,
            );
        }
        VexFpOp::BitwisePs {
            op: bop,
            dst,
            lhs,
            rm,
            l,
        } => {
            let bytes = if l != 0 { 32 } else { 16 };
            let Some(rbv) = read_vec_rm(b, st, ir, text, code_len, rm, bytes, tag)? else {
                return Ok(true);
            };
            let lbv = if bytes == 32 {
                st.ymms[usize::from(lhs)].clone()
            } else {
                extract(127, 0, &st.ymms[usize::from(lhs)])
            };
            let res = match bop {
                ScalarFpBitwise::And => bvand(&lbv, &rbv),
                ScalarFpBitwise::Or => bvor(&lbv, &rbv),
                ScalarFpBitwise::Xor => bvxor(&lbv, &rbv),
            };
            st.ymms[usize::from(dst)] = b.define_bv(
                tag,
                256,
                &if bytes == 16 {
                    zero_extend(128, &res)
                } else {
                    res
                },
            );
        }
        _ => unreachable!(),
    }
    Ok(false)
}

fn step_vex_fp_cmp_cvt(
    b: &mut SmtBuilder,
    st: &mut LocalState,
    ir: &Function,
    text: &[u8],
    code_len: usize,
    op: VexFpOp,
    tag: &str,
) -> Result<bool, TvError> {
    match op {
        VexFpOp::Ucomiss { lhs, rm } => {
            let Some(b32) = read_vec_rm(b, st, ir, text, code_len, rm, 4, tag)? else {
                return Ok(true);
            };
            let a32 = resolve_lo32(b, &st.ymms[usize::from(lhs)]);
            let (zf, cf) = build_vucomiss_flags(b, tag, &a32, &b32);
            st.flags = LocalFlags {
                zf,
                sf: "false".to_owned(),
                cf,
                of: "false".to_owned(),
            };
        }
        VexFpOp::Cvt {
            kind,
            dst,
            lhs,
            rm,
            is_64,
        } => {
            let w: u16 = if is_64 { 64 } else { 32 };
            match kind {
                ScalarFpCvtKind::Si2Ss => {
                    let Some(rv) =
                        read_scalar_rm(b, st, ir, text, code_len, rm, (w / 8) as u8, true, tag)?
                    else {
                        return Ok(true);
                    };
                    let src = if is_64 { rv.bv } else { extract(31, 0, &rv.bv) };
                    let fp = define_fp32(
                        b,
                        &format!("{tag}_fp"),
                        &format!("((_ to_fp 8 24) {FP32_RNE} {src})"),
                    );
                    st.set_xmm_f32(b, dst, Some(lhs), &fp32_to_ieee_bv(&fp), tag);
                }
                ScalarFpCvtKind::TtSs2Si | ScalarFpCvtKind::Ss2Si => {
                    let Some(b32) = read_vec_rm(b, st, ir, text, code_len, rm, 4, tag)? else {
                        return Ok(true);
                    };
                    let mode = if matches!(kind, ScalarFpCvtKind::TtSs2Si) {
                        "RTZ"
                    } else {
                        FP32_RNE
                    };
                    let fp = define_fp32(b, &format!("{tag}_fp"), &bv32_to_fp32(&b32));
                    let sbv = format!("((_ fp.to_sbv {w}) {mode} {fp})");
                    let v64 = if is_64 { sbv } else { zero_extend(32, &sbv) };
                    st.regs[usize::from(dst)] = LocalVal::sym(b.define_bv(tag, 64, &v64));
                }
            }
        }
        _ => unreachable!(),
    }
    Ok(false)
}

pub(super) fn step_vex_fp(
    b: &mut SmtBuilder,
    st: &mut LocalState,
    ir: &Function,
    text: &[u8],
    code_len: usize,
    op: VexFpOp,
    tag: &str,
) -> Result<bool, TvError> {
    match op {
        VexFpOp::MovssLoad { .. }
        | VexFpOp::MovssStore { .. }
        | VexFpOp::MovVec { .. }
        | VexFpOp::MovVecStore { .. }
        | VexFpOp::Unpcklps { .. } => step_vex_fp_mov(b, st, ir, text, code_len, op, tag),
        VexFpOp::ScalarAlu { .. }
        | VexFpOp::ScalarFma { .. }
        | VexFpOp::PackedAlu { .. }
        | VexFpOp::PackedFma { .. }
        | VexFpOp::BitwisePs { .. } => step_vex_fp_alu_fma(b, st, ir, text, code_len, op, tag),
        VexFpOp::Ucomiss { .. } | VexFpOp::Cvt { .. } => {
            step_vex_fp_cmp_cvt(b, st, ir, text, code_len, op, tag)
        }
    }
}
