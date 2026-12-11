//! VEX2/VEX3 128-bit and 256-bit AVX2 vector instruction symbolic execution.

use crate::smt2::{TvError, bv_u64, concat, extract, zero_extend};

use super::mem::{
    concat_le_lanes, extend_to_ymm256, read_rm, read_vec_rm_bits, write_rm, write_vec_rm_bits,
};
use super::{ExecState, RegVal, RmOperand, StepCtx, VecAluKind, X86Op};

pub(crate) use super::vex_alu::{
    encode_vex_broadcast, encode_vex_extend, encode_vex_pack, encode_vex_psadbw,
    encode_vex_shift_imm, encode_vex_var_shift, encode_vex_vec_abs, encode_vex_vec_alu,
};
pub(crate) use super::vex_permute::{
    encode_vex_imm_blend, encode_vex_perm2i128, encode_vex_pmovmskb, encode_vex_pshufb,
    encode_vex_pshufd, encode_vex_sign_blend, encode_vex_unpack, encode_vex_vpermq,
};

pub(super) fn is_vex_op(op: &X86Op) -> bool {
    matches!(
        op,
        X86Op::Vzeroupper { .. }
            | X86Op::VexMovGprToXmm { .. }
            | X86Op::VexMovXmmToGpr { .. }
            | X86Op::VexLoad { .. }
            | X86Op::VexStore { .. }
            | X86Op::VexBroadcast { .. }
            | X86Op::VexExtend { .. }
            | X86Op::VexVecAlu { .. }
            | X86Op::VexVecAbs { .. }
            | X86Op::VexVecShiftImm { .. }
            | X86Op::VexVarShift { .. }
            | X86Op::VexVecPack { .. }
            | X86Op::VexUnpack { .. }
            | X86Op::VexPshufd { .. }
            | X86Op::VexPshufb { .. }
            | X86Op::VexVpermq { .. }
            | X86Op::VexVpblendvb { .. }
            | X86Op::VexVblendvps { .. }
            | X86Op::VexVpblendd { .. }
            | X86Op::VexVpblendw { .. }
            | X86Op::VexPextr { .. }
            | X86Op::VexPinsr { .. }
            | X86Op::VexInsertI128 { .. }
            | X86Op::VexExtractI128 { .. }
            | X86Op::VexPerm2I128 { .. }
            | X86Op::VexPmovmskb { .. }
            | X86Op::VexPsadbw { .. }
    )
}

pub(super) fn exec_vex_op(
    ctx: &mut StepCtx<'_>,
    mut state: ExecState,
    op: X86Op,
) -> Result<(), TvError> {
    let tag = ctx.tag.clone();
    match op {
        X86Op::Vzeroupper { zero_all } => {
            for r in 0..16 {
                let next_ymm = if zero_all {
                    ctx.builder
                        .define_bv(&format!("{tag}_vza{r}"), 256, &bv_u64(0, 256))
                } else {
                    let lo = extract(127, 0, &state.ymms[r]);
                    ctx.builder.define_bv(
                        &format!("{tag}_vzu{r}"),
                        256,
                        &extend_to_ymm256(&lo, 128),
                    )
                };
                state.ymms[r] = next_ymm;
            }
            ctx.push_next(state);
        }
        X86Op::VexMovGprToXmm { dst, rm, bytes } => {
            let (rv, trapped) = read_rm(
                ctx.builder,
                &state,
                ctx.ir,
                ctx.inputs,
                rm,
                bytes,
                false,
                &tag,
            )?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let bits = u16::from(bytes) * 8;
            let low = if bits < 64 {
                extract(bits - 1, 0, &rv.bv)
            } else {
                rv.bv
            };
            state.ymms[usize::from(dst)] =
                ctx.builder
                    .define_bv(&format!("{tag}_vgpr2x"), 256, &extend_to_ymm256(&low, bits));
            ctx.push_next(state);
        }
        X86Op::VexMovXmmToGpr { src, rm, bytes } => {
            let bits = u16::from(bytes) * 8;
            let raw = extract(bits - 1, 0, &state.ymms[usize::from(src)]);
            let val64 = if bits < 64 {
                zero_extend(64 - bits, &raw)
            } else {
                raw
            };
            let rv = RegVal::sym(ctx.builder.define_bv(&format!("{tag}_vx2gpr"), 64, &val64));
            if write_rm(ctx.builder, &mut state, ctx.ir, rm, rv, bytes, &tag)? {
                ctx.push_trap();
            } else {
                ctx.push_next(state);
            }
        }
        X86Op::VexLoad { dst, rm, bytes } => {
            let rip_pool = matches!(bytes, 16 | 32).then_some((ctx.code_bytes, ctx.code_len));
            let (bv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, bytes, rip_pool, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let bits = u16::from(bytes) * 8;
            state.ymms[usize::from(dst)] =
                ctx.builder
                    .define_bv(&format!("{tag}_vload"), 256, &extend_to_ymm256(&bv, bits));
            ctx.push_next(state);
        }
        X86Op::VexStore { src, rm, bytes } => {
            let bits = u16::from(bytes) * 8;
            let val_bv = if bits >= 256 {
                state.ymms[usize::from(src)].clone()
            } else {
                extract(bits - 1, 0, &state.ymms[usize::from(src)])
            };
            if write_vec_rm_bits(ctx.builder, &mut state, ctx.ir, rm, &val_bv, bytes, &tag)? {
                ctx.push_trap();
            } else {
                ctx.push_next(state);
            }
        }
        X86Op::VexBroadcast {
            dst,
            rm,
            lane_bits,
            l,
        } => {
            let rip_pool = (lane_bits == 32).then_some((ctx.code_bytes, ctx.code_len));
            let (src_bv, trapped) = read_vec_rm_bits(
                ctx.builder,
                &state,
                ctx.ir,
                rm,
                lane_bits / 8,
                rip_pool,
                &tag,
            )?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            state.ymms[usize::from(dst)] =
                encode_vex_broadcast(ctx.builder, &src_bv, lane_bits, l, &tag);
            ctx.push_next(state);
        }
        X86Op::VexExtend {
            dst,
            rm,
            src_bits,
            dst_bits,
            signed,
            l,
        } => {
            let total_bits = if l != 0 { 256u16 } else { 128u16 };
            let num_lanes = total_bits / u16::from(dst_bits);
            let src_bytes = u8::try_from(usize::from(num_lanes) * usize::from(src_bits / 8))
                .map_err(|_| {
                    TvError::LoweringStructure("vector extend byte size overflow".to_owned())
                })?;
            let (src_bv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, src_bytes, None, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            state.ymms[usize::from(dst)] =
                encode_vex_extend(ctx.builder, &src_bv, src_bits, dst_bits, signed, l, &tag);
            ctx.push_next(state);
        }
        X86Op::VexVecAlu {
            kind,
            dst,
            lhs,
            rm,
            lane_bits,
            l,
        } => {
            let req_bytes = if l != 0 { 32 } else { 16 };
            let rip_pool = matches!(kind, VecAluKind::And | VecAluKind::Or)
                .then_some((ctx.code_bytes, ctx.code_len));
            let (rhs_bv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, req_bytes, rip_pool, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let lhs_bv = state.ymms[usize::from(lhs)].clone();
            state.ymms[usize::from(dst)] =
                encode_vex_vec_alu(ctx.builder, kind, &lhs_bv, &rhs_bv, lane_bits, l, &tag);
            ctx.push_next(state);
        }
        X86Op::VexVecAbs {
            dst,
            rm,
            lane_bits,
            l,
        } => {
            let req_bytes = if l != 0 { 32 } else { 16 };
            let (src_bv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, req_bytes, None, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            state.ymms[usize::from(dst)] =
                encode_vex_vec_abs(ctx.builder, &src_bv, lane_bits, l, &tag);
            ctx.push_next(state);
        }
        X86Op::VexVecShiftImm {
            op,
            dst,
            src,
            lane_bits,
            imm,
            l,
        } => {
            let src_bv = state.ymms[usize::from(src)].clone();
            state.ymms[usize::from(dst)] =
                encode_vex_shift_imm(ctx.builder, op, &src_bv, lane_bits, imm, l, &tag);
            ctx.push_next(state);
        }
        X86Op::VexVecPack {
            dst,
            lhs,
            rm,
            src_ty,
            dst_ty,
            saturating,
            l,
        } => {
            let req_bytes = if l != 0 { 32 } else { 16 };
            let (rhs_bv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, req_bytes, None, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let lhs_bv = state.ymms[usize::from(lhs)].clone();
            state.ymms[usize::from(dst)] = encode_vex_pack(
                ctx.builder,
                &lhs_bv,
                &rhs_bv,
                src_ty,
                dst_ty,
                saturating,
                l,
                &tag,
            );
            ctx.push_next(state);
        }
        X86Op::VexPshufd { dst, rm, imm, l } => {
            let req_bytes = if l != 0 { 32 } else { 16 };
            let (src_bv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, req_bytes, None, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            state.ymms[usize::from(dst)] = encode_vex_pshufd(ctx.builder, &src_bv, imm, l, &tag);
            ctx.push_next(state);
        }
        X86Op::VexVpermq { dst, rm, imm } => {
            let (src_bv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, 32, None, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            state.ymms[usize::from(dst)] = encode_vex_vpermq(ctx.builder, &src_bv, imm, &tag);
            ctx.push_next(state);
        }
        X86Op::VexVpblendvb {
            dst,
            lhs,
            rm,
            mask_reg,
            l,
        }
        | X86Op::VexVblendvps {
            dst,
            lhs,
            rm,
            mask_reg,
            l,
        } => {
            let lane_bits = if matches!(op, X86Op::VexVpblendvb { .. }) {
                8
            } else {
                32
            };
            let req_bytes = if l != 0 { 32 } else { 16 };
            let (rhs_bv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, req_bytes, None, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let lhs_bv = state.ymms[usize::from(lhs)].clone();
            let mask_bv = state.ymms[usize::from(mask_reg)].clone();
            state.ymms[usize::from(dst)] =
                encode_vex_sign_blend(ctx.builder, &lhs_bv, &rhs_bv, &mask_bv, lane_bits, l, &tag);
            ctx.push_next(state);
        }
        X86Op::VexVpblendd {
            dst,
            lhs,
            rm,
            imm,
            l,
        }
        | X86Op::VexVpblendw {
            dst,
            lhs,
            rm,
            imm,
            l,
        } => {
            let lane_bits = if matches!(op, X86Op::VexVpblendd { .. }) {
                32
            } else {
                16
            };
            let req_bytes = if l != 0 { 32 } else { 16 };
            let (rhs_bv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, req_bytes, None, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let lhs_bv = state.ymms[usize::from(lhs)].clone();
            state.ymms[usize::from(dst)] =
                encode_vex_imm_blend(ctx.builder, &lhs_bv, &rhs_bv, imm, lane_bits, l, &tag);
            ctx.push_next(state);
        }
        X86Op::VexUnpack {
            dst,
            lhs,
            rm,
            lane_bits,
            high,
            l,
        } => {
            let req_bytes = if l != 0 { 32 } else { 16 };
            let (rhs_bv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, req_bytes, None, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let lhs_bv = state.ymms[usize::from(lhs)].clone();
            state.ymms[usize::from(dst)] =
                encode_vex_unpack(ctx.builder, &lhs_bv, &rhs_bv, lane_bits, high, l, &tag);
            ctx.push_next(state);
        }
        X86Op::VexPshufb { dst, lhs, rm, l } => {
            let req_bytes = if l != 0 { 32 } else { 16 };
            let (rhs_bv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, req_bytes, None, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let lhs_bv = state.ymms[usize::from(lhs)].clone();
            state.ymms[usize::from(dst)] =
                encode_vex_pshufb(ctx.builder, &lhs_bv, &rhs_bv, l, &tag);
            ctx.push_next(state);
        }
        X86Op::VexVarShift {
            op,
            dst,
            lhs,
            rm,
            lane_bits,
            l,
        } => {
            let req_bytes = if l != 0 { 32 } else { 16 };
            let (rhs_bv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, req_bytes, None, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let lhs_bv = state.ymms[usize::from(lhs)].clone();
            state.ymms[usize::from(dst)] =
                encode_vex_var_shift(ctx.builder, op, &lhs_bv, &rhs_bv, lane_bits, l, &tag);
            ctx.push_next(state);
        }
        X86Op::VexPextr {
            src,
            rm,
            imm,
            bytes,
        } => {
            let bits = u16::from(bytes) * 8;
            let lane = u16::from(imm & if bytes == 8 { 1 } else { 3 });
            let lo = lane * bits;
            let raw = extract(lo + bits - 1, lo, &state.ymms[usize::from(src)]);
            let val64 = if bits < 64 {
                zero_extend(64 - bits, &raw)
            } else {
                raw
            };
            let rv = RegVal::sym(ctx.builder.define_bv(&format!("{tag}_pextr"), 64, &val64));
            if write_rm(ctx.builder, &mut state, ctx.ir, rm, rv, bytes, &tag)? {
                ctx.push_trap();
            } else {
                ctx.push_next(state);
            }
        }
        X86Op::VexPinsr {
            dst,
            lhs,
            rm,
            imm,
            bytes,
        } => {
            let (rv, trapped) = read_rm(
                ctx.builder,
                &state,
                ctx.ir,
                ctx.inputs,
                rm,
                bytes,
                false,
                &tag,
            )?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let bits = u16::from(bytes) * 8;
            let elem = if bits < 64 {
                extract(bits - 1, 0, &rv.bv)
            } else {
                rv.bv
            };
            let lhs_bv = &state.ymms[usize::from(lhs)];
            let num_lanes = 128 / bits;
            let target_lane = u16::from(imm) & (num_lanes - 1);
            let mut lanes = Vec::with_capacity(usize::from(num_lanes));
            for k in 0..num_lanes {
                if k == target_lane {
                    lanes.push(elem.clone());
                } else {
                    let lo = k * bits;
                    lanes.push(extract(lo + bits - 1, lo, lhs_bv));
                }
            }
            let lo128 = concat_le_lanes(&lanes);
            state.ymms[usize::from(dst)] =
                ctx.builder
                    .define_bv(&format!("{tag}_pinsr"), 256, &extend_to_ymm256(&lo128, 128));
            ctx.push_next(state);
        }
        X86Op::VexInsertI128 { dst, lhs, rm, imm } => {
            let (rm128, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, 16, None, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let lhs_bv = &state.ymms[usize::from(lhs)];
            let res = if (imm & 1) == 0 {
                concat(&extract(255, 128, lhs_bv), &rm128)
            } else {
                concat(&rm128, &extract(127, 0, lhs_bv))
            };
            state.ymms[usize::from(dst)] = ctx.builder.define_bv(&format!("{tag}_vins"), 256, &res);
            ctx.push_next(state);
        }
        X86Op::VexExtractI128 { src, rm, imm } => {
            let src_bv = &state.ymms[usize::from(src)];
            let half = if (imm & 1) == 0 {
                extract(127, 0, src_bv)
            } else {
                extract(255, 128, src_bv)
            };
            if write_vec_rm_bits(ctx.builder, &mut state, ctx.ir, rm, &half, 16, &tag)? {
                ctx.push_trap();
            } else {
                ctx.push_next(state);
            }
        }
        X86Op::VexPerm2I128 { dst, lhs, rm, imm } => {
            let (rhs256, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, 32, None, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let lhs256 = &state.ymms[usize::from(lhs)];
            state.ymms[usize::from(dst)] =
                encode_vex_perm2i128(ctx.builder, lhs256, &rhs256, imm, &tag);
            ctx.push_next(state);
        }
        X86Op::VexPmovmskb { dst, src, l } => {
            let src_bv = &state.ymms[usize::from(src)];
            let mask64 = encode_vex_pmovmskb(ctx.builder, src_bv, l, &tag);
            state.regs[usize::from(dst)] = RegVal::sym(mask64);
            ctx.push_next(state);
        }
        X86Op::VexPsadbw { dst, lhs, rm, l } => {
            let req_bytes = if l != 0 { 32 } else { 16 };
            let (rhs_bv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, req_bytes, None, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let lhs_bv = state.ymms[usize::from(lhs)].clone();
            state.ymms[usize::from(dst)] =
                encode_vex_psadbw(ctx.builder, &lhs_bv, &rhs_bv, l, &tag);
            ctx.push_next(state);
        }
        other => {
            return Err(TvError::UnsupportedIr(format!(
                "non-VEX op routed to VEX executor: {other:?}"
            )));
        }
    }
    Ok(())
}

pub(super) fn vex_written_reg(op: &X86Op) -> Option<u8> {
    match *op {
        X86Op::VexMovGprToXmm { dst, .. }
        | X86Op::VexLoad { dst, .. }
        | X86Op::VexBroadcast { dst, .. }
        | X86Op::VexExtend { dst, .. }
        | X86Op::VexVecAlu { dst, .. }
        | X86Op::VexVecAbs { dst, .. }
        | X86Op::VexVecShiftImm { dst, .. }
        | X86Op::VexVecPack { dst, .. }
        | X86Op::VexPshufd { dst, .. }
        | X86Op::VexVpermq { dst, .. }
        | X86Op::VexVpblendvb { dst, .. }
        | X86Op::VexVblendvps { dst, .. }
        | X86Op::VexVpblendd { dst, .. }
        | X86Op::VexVpblendw { dst, .. }
        | X86Op::VexUnpack { dst, .. }
        | X86Op::VexPshufb { dst, .. }
        | X86Op::VexVarShift { dst, .. }
        | X86Op::VexPinsr { dst, .. }
        | X86Op::VexInsertI128 { dst, .. }
        | X86Op::VexPerm2I128 { dst, .. }
        | X86Op::VexPsadbw { dst, .. } => Some(dst),
        X86Op::VexStore { rm, .. } | X86Op::VexExtractI128 { rm, .. } => match rm {
            RmOperand::Reg(r) => Some(r),
            RmOperand::Mem(_) | RmOperand::RipConst { .. } => None,
        },
        _ => None,
    }
}
