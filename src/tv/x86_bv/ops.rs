//! Instruction-level `MachineOp` SMT-LIB2 bitvector transfer helpers for `x86_bv`.

use std::collections::BTreeMap;

use crate::ir::{
    AluKind, CmpKind, ElemTy, Function, MachineInstr, MachineOp, MachineOperand, PhysReg, RegClass,
};

use crate::tv::rvsdg_bv::SharedBvInputs;
use crate::tv::smt2::{
    SmtBuilder, TvError, arr_select, arr_store, bv_abs, bv_cmp_pred, bv_cmp_u64, bv_i64, bv_smax,
    bv_smin, bv_u64, bv_umax, bv_umin, bvadd, bvand, bvashr, bvlshr, bvmul, bvne, bvor, bvsdiv,
    bvshl, bvsrem, bvsub, bvudiv, bvurem, bvxor, cast_bv64_to_elem_ty, concat, encode_barrett_64,
    extract, saturating_pack_bv, smt_ite, zero_extend,
};

use super::MachineState;

pub(super) fn apply_machine_op(
    builder: &mut SmtBuilder,
    ir: &Function,
    buf_regs: &BTreeMap<u8, PhysReg>,
    inputs: &SharedBvInputs,
    state: &mut MachineState,
    instr: &MachineInstr,
    tag: &str,
) -> Result<(), TvError> {
    let source_node = instr.source_node;
    match &instr.op {
        MachineOp::Mov { dst, src } => {
            if dst.class == RegClass::Vec {
                let val256 = match *src {
                    MachineOperand::Reg(r) => state.read_vec(r),
                    MachineOperand::Imm(c) => zero_extend(192, &bv_i64(c, 64)),
                    MachineOperand::Mem { .. } | MachineOperand::StackSlot(_) => {
                        let v64 = state.eval_operand_64(src, ir, inputs, builder, tag)?;
                        zero_extend(192, &v64)
                    }
                };
                let sym = builder.define_bv(tag, 256, &val256);
                state.write_vec(*dst, sym);
            } else {
                let v64 = state.eval_operand_64(src, ir, inputs, builder, tag)?;
                let sym = builder.define_bv(tag, 64, &v64);
                state.write_gpr(*dst, sym);
            }
        }
        MachineOp::Alu {
            kind,
            dst,
            lhs,
            rhs,
            width_bits,
        } => {
            if dst.class == RegClass::Vec {
                let lane_bits: u16 = match *width_bits {
                    8 | 16 | 32 | 64 => u16::from(*width_bits),
                    _ => 32,
                };
                let l256 = state.read_vec(*lhs);
                let r256 = match *rhs {
                    MachineOperand::Reg(r) => state.read_vec(r),
                    MachineOperand::Imm(c) => broadcast_imm_256(c, lane_bits),
                    MachineOperand::Mem { .. } | MachineOperand::StackSlot(_) => {
                        let v64 = state.eval_operand_64(rhs, ir, inputs, builder, tag)?;
                        zero_extend(192, &v64)
                    }
                };
                let res256 = encode_vec_alu_256(*kind, &l256, &r256, lane_bits, lane_bits == 8)?;
                let sym = builder.define_bv(tag, 256, &res256);
                state.write_vec(*dst, sym);
            } else {
                let w: u16 = match *width_bits {
                    8 | 16 | 32 => u16::from(*width_bits),
                    _ => 64,
                };
                let src_node = source_node.and_then(|nid| ir.nodes.get(nid));
                let is_unsigned = src_node.is_some_and(|n| n.ty.is_unsigned());
                let l64 = state.read_gpr(*lhs, builder, &format!("{tag}_l"));
                let r64 = state.eval_operand_64(rhs, ir, inputs, builder, &format!("{tag}_r"))?;
                let res64 = if matches!(kind, AluKind::Min | AluKind::Max)
                    && let Some(node) = src_node
                {
                    let ln = cast_bv64_to_elem_ty(&l64, node.ty);
                    let rn = cast_bv64_to_elem_ty(&r64, node.ty);
                    encode_scalar_alu(*kind, &ln, &rn, 64, node.ty.is_unsigned())?
                } else {
                    let lw = if w < 64 { extract(w - 1, 0, &l64) } else { l64 };
                    let rw = if w < 64 { extract(w - 1, 0, &r64) } else { r64 };
                    let raw_w = encode_scalar_alu(*kind, &lw, &rw, w, is_unsigned)?;
                    if w < 64 {
                        zero_extend(64 - w, &raw_w)
                    } else {
                        raw_w
                    }
                };
                let sym = builder.define_bv(tag, 64, &res64);
                state.write_gpr(*dst, sym);
            }
        }
        MachineOp::Cmp {
            kind,
            dst,
            lhs,
            rhs,
        } => {
            if dst.class == RegClass::Vec {
                let l256 = state.read_vec(*lhs);
                let r256 = match *rhs {
                    MachineOperand::Reg(r) => state.read_vec(r),
                    MachineOperand::Imm(c) => broadcast_imm_256(c, 32),
                    MachineOperand::Mem { .. } | MachineOperand::StackSlot(_) => {
                        let v64 = state.eval_operand_64(rhs, ir, inputs, builder, tag)?;
                        zero_extend(192, &v64)
                    }
                };
                let res256 = encode_vec_cmp_256(*kind, &l256, &r256, 32);
                let sym = builder.define_bv(tag, 256, &res256);
                state.write_vec(*dst, sym);
            } else {
                let l64 = state.read_gpr(*lhs, builder, &format!("{tag}_l"));
                let r64 = state.eval_operand_64(rhs, ir, inputs, builder, &format!("{tag}_r"))?;
                let sym = builder.define_bv(tag, 64, &bv_cmp_u64(*kind, &l64, &r64));
                state.write_gpr(*dst, sym);
            }
        }
        MachineOp::Select {
            dst,
            cond,
            t_val,
            f_val,
        } => {
            if dst.class == RegClass::Vec {
                let c256 = state.read_vec(*cond);
                let t256 = state.read_vec(*t_val);
                let f256 = state.read_vec(*f_val);
                let res256 = encode_vec_select_256(&c256, &t256, &f256, 32);
                let sym = builder.define_bv(tag, 256, &res256);
                state.write_vec(*dst, sym);
            } else {
                let c64 = state.read_gpr(*cond, builder, &format!("{tag}_c"));
                let t64 = state.read_gpr(*t_val, builder, &format!("{tag}_t"));
                let f64 = state.read_gpr(*f_val, builder, &format!("{tag}_f"));
                let sel = smt_ite(&bvne(&c64, &bv_u64(0, 64)), &t64, &f64);
                let sym = builder.define_bv(tag, 64, &sel);
                state.write_gpr(*dst, sym);
            }
        }
        MachineOp::Load {
            dst,
            buf,
            idx,
            elem_ty,
        } => {
            let b_idx = usize::from(*buf);
            let decl = ir.bufs.get(b_idx).ok_or_else(|| {
                TvError::LoweringStructure(format!("MachineOp::Load missing buf {buf}"))
            })?;
            let idx_bv = state.eval_operand_64(idx, ir, inputs, builder, &format!("{tag}_idx"))?;
            let raw = arr_select(&state.mems[b_idx], &idx_bv);
            let casted = cast_bv64_to_elem_ty(&raw, *elem_ty);
            let sym = builder.define_bv(tag, 64, &casted);
            builder.assert_value_domain(
                &sym,
                decl.elem_ty,
                decl.domain.meet(decl.elem_ty.natural_domain()),
            );
            state.write_gpr(*dst, sym);
        }
        MachineOp::Store {
            buf,
            idx,
            src,
            elem_ty,
        } => {
            let b_idx = usize::from(*buf);
            if b_idx >= state.mems.len() {
                return Err(TvError::LoweringStructure(format!(
                    "MachineOp::Store missing buf {buf}"
                )));
            }
            let idx_bv = state.eval_operand_64(idx, ir, inputs, builder, &format!("{tag}_idx"))?;
            let val_bv = state.read_gpr(*src, builder, &format!("{tag}_val"));
            let stored = cast_bv64_to_elem_ty(&val_bv, *elem_ty);
            let next_mem = arr_store(&state.mems[b_idx], &idx_bv, &stored);
            state.mems[b_idx] = builder.define_array(&format!("{tag}_st_b{b_idx}"), &next_mem);
        }
        MachineOp::SpillStore { slot, src, elem_ty } => {
            let val_bv = state.read_gpr(*src, builder, &format!("{tag}_sval"));
            let casted = cast_bv64_to_elem_ty(&val_bv, *elem_ty);
            let sym = builder.define_bv(&format!("{tag}_ss{slot}"), 64, &casted);
            state.stack_slots.insert(*slot, sym);
        }
        MachineOp::SpillLoad { dst, slot, elem_ty } => {
            let raw = state.stack_slots.get(slot).cloned().ok_or_else(|| {
                TvError::LoweringStructure(format!(
                    "SpillLoad from uninitialized StackSlot({slot})"
                ))
            })?;
            let casted = cast_bv64_to_elem_ty(&raw, *elem_ty);
            let sym = builder.define_bv(&format!("{tag}_sl{slot}"), 64, &casted);
            state.write_gpr(*dst, sym);
        }
        MachineOp::HostBarrier { dst, .. } => {
            if let Some(dst_reg) = dst {
                let sym = if let Some(nid) = source_node
                    && let Some(shared_sym) = inputs.host_effects.get(&nid)
                {
                    shared_sym.clone()
                } else {
                    let fresh = builder.declare_bv(&format!("{tag}_hbar"), 64);
                    if let Some(nid) = source_node
                        && let Some(node) = ir.nodes.get(nid)
                    {
                        builder.assert_value_domain(&fresh, node.ty, node.ty.natural_domain());
                    }
                    fresh
                };
                state.write_gpr(*dst_reg, sym);
            }
        }
        MachineOp::BarrettMulShift {
            dst,
            src,
            mul_const,
            shift,
            signed,
        } => {
            if dst.class == RegClass::Vec {
                let s256 = state.read_vec(*src);
                let mut acc: Option<String> = None;
                for lane in 0u16..4 {
                    let lo = lane * 64;
                    let lane_s = extract(lo + 63, lo, &s256);
                    let res64 = encode_barrett_64(&lane_s, *mul_const, *shift, *signed);
                    acc = Some(match acc {
                        None => res64,
                        Some(prev) => concat(&res64, &prev),
                    });
                }
                let sym = builder.define_bv(tag, 256, &acc.unwrap_or_else(|| bv_u64(0, 256)));
                state.write_vec(*dst, sym);
            } else {
                let s64 = state.read_gpr(*src, builder, &format!("{tag}_s"));
                let res64 = encode_barrett_64(&s64, *mul_const, *shift, *signed);
                let sym = builder.define_bv(tag, 64, &res64);
                state.write_gpr(*dst, sym);
            }
        }
        MachineOp::MersenneFold { dst, src, k } => {
            if *k == 0 || *k > 64 {
                return Err(TvError::LoweringStructure(format!(
                    "MersenneFold k={k} out of range 1..=64"
                )));
            }
            if dst.class == RegClass::Vec {
                let s256 = state.read_vec(*src);
                let mut acc: Option<String> = None;
                for lane in 0u16..4 {
                    let lo = lane * 64;
                    let lane_s = extract(lo + 63, lo, &s256);
                    let res64 =
                        encode_mersenne_fold_64(builder, &lane_s, *k, &format!("{tag}_l{lane}"));
                    acc = Some(match acc {
                        None => res64,
                        Some(prev) => concat(&res64, &prev),
                    });
                }
                let sym = builder.define_bv(tag, 256, &acc.unwrap_or_else(|| bv_u64(0, 256)));
                state.write_vec(*dst, sym);
            } else {
                let s64 = state.read_gpr(*src, builder, &format!("{tag}_s"));
                let res64 = encode_mersenne_fold_64(builder, &s64, *k, tag);
                state.write_gpr(*dst, res64);
            }
        }
        MachineOp::SimdPack {
            dst,
            lhs,
            rhs,
            src_ty,
            dst_ty,
            saturating,
        } => {
            if dst.class == RegClass::Gpr {
                let l64 = state.read_gpr(*lhs, builder, &format!("{tag}_l"));
                let src_bits = u16::from(src_ty.bits().max(1));
                let res64 = if *saturating {
                    saturating_pack_bv(&l64, src_bits, *dst_ty)
                } else {
                    cast_bv64_to_elem_ty(&l64, *dst_ty)
                };
                let sym = builder.define_bv(tag, 64, &res64);
                state.write_gpr(*dst, sym);
            } else {
                let l256 = state.read_vec(*lhs);
                let r256 = state.read_vec(*rhs);
                let res256 = encode_avx2_pack_256(&l256, &r256, *src_ty, *dst_ty, *saturating)?;
                let sym = builder.define_bv(tag, 256, &res256);
                state.write_vec(*dst, sym);
            }
        }
        MachineOp::SimdBroadcast { dst, src, lanes } => {
            let s64 = state.read_gpr(*src, builder, &format!("{tag}_s"));
            let lane_bits = if *lanes == 0 {
                64
            } else {
                (256u16 / u16::from(*lanes)).clamp_free_lane_bits()
            };
            let lane_val = extract(lane_bits - 1, 0, &s64);
            let mut acc = lane_val.clone();
            let count = 256u16 / lane_bits;
            for _ in 1..count {
                acc = concat(&lane_val, &acc);
            }
            let sym = builder.define_bv(tag, 256, &acc);
            state.write_vec(*dst, sym);
        }
        MachineOp::SimdShuffle {
            dst,
            lhs,
            rhs: _,
            lanes,
        } => {
            let l256 = state.read_vec(*lhs);
            let count = if *lanes <= 4 { 4u16 } else { 8u16 };
            let lane_bits = 256 / count;
            let mut acc: Option<String> = None;
            for i in 0..count {
                let src_lane = count - 1 - i;
                let lo = src_lane * lane_bits;
                let slice = extract(lo + lane_bits - 1, lo, &l256);
                acc = Some(match acc {
                    None => slice,
                    Some(prev) => concat(&slice, &prev),
                });
            }
            let sym = builder.define_bv(tag, 256, &acc.unwrap_or(l256));
            state.write_vec(*dst, sym);
        }
        MachineOp::NopMarker => {}
        MachineOp::SimdBroadcastConst { dst, .. } => {
            let fresh = builder.declare_bv(&format!("{tag}_bconst"), 256);
            state.write_vec(*dst, fresh);
        }
        MachineOp::SimdConstMask {
            kind,
            dst,
            lhs,
            mask,
            lanes,
        } => {
            if !matches!(kind, AluKind::And | AluKind::Or) || !matches!(*lanes, 16 | 32) {
                return Err(TvError::UnsupportedIr(format!(
                    "SimdConstMask {kind:?} lanes={lanes} outside QF_BV"
                )));
            }
            let neutral = if *kind == AluKind::And {
                0xFFu8
            } else {
                0x00u8
            };
            let mut full = *mask;
            if *lanes == 16 {
                full[16..].fill(neutral);
            }
            let l256 = state.read_vec(*lhs);
            let mut r256 = bv_u64(
                u64::from_le_bytes(full[0..8].try_into().expect("8 bytes")),
                64,
            );
            for c in 1..4 {
                let w = bv_u64(
                    u64::from_le_bytes(full[c * 8..(c + 1) * 8].try_into().expect("8 bytes")),
                    64,
                );
                r256 = concat(&w, &r256);
            }
            let res256 = if *kind == AluKind::And {
                bvand(&l256, &r256)
            } else {
                bvor(&l256, &r256)
            };
            let sym = builder.define_bv(tag, 256, &res256);
            state.write_vec(*dst, sym);
        }
        MachineOp::SimdFma {
            dst,
            a,
            b,
            c,
            elem_ty,
            lanes: _,
        } => {
            if elem_ty.is_float() {
                return Err(TvError::UnsupportedIr(format!(
                    "floating-point SimdFma {elem_ty:?} is outside QF_BV"
                )));
            }
            let lane_bits = u16::from(elem_ty.bits().max(8));
            let a256 = state.read_vec(*a);
            let b256 = state.read_vec(*b);
            let c256 = state.read_vec(*c);
            let prod = encode_vec_alu_256(AluKind::Mul, &a256, &b256, lane_bits, false)?;
            let sum = encode_vec_alu_256(AluKind::Add, &prod, &c256, lane_bits, false)?;
            let sym = builder.define_bv(tag, 256, &sum);
            state.write_vec(*dst, sym);
        }
        MachineOp::StackArgLoad { dst, arg_index } => {
            let target = usize::from(*arg_index);
            let mut abi_idx = 0usize;
            let mut found: Option<String> = None;
            for b_id in 0..ir.bufs.len() {
                let uses_buf = buf_regs.is_empty() || buf_regs.contains_key(&(b_id as u8));
                if uses_buf {
                    if abi_idx == target {
                        return Err(TvError::LoweringStructure(format!(
                            "StackArgLoad arg_index={arg_index} targets buffer pointer"
                        )));
                    }
                    abi_idx += 1;
                }
                if ir.bufs[b_id].known_len().is_none() {
                    if abi_idx == target {
                        found = inputs.buf_lens.get(b_id).cloned();
                        break;
                    }
                    abi_idx += 1;
                }
            }
            if found.is_none()
                && let Some(s_idx) = target.checked_sub(abi_idx)
            {
                found = inputs.scalar_args.get(s_idx).cloned();
            }
            let sym = found.ok_or_else(|| {
                TvError::LoweringStructure(format!(
                    "StackArgLoad arg_index={arg_index} out of ABI range"
                ))
            })?;
            let val = builder.define_bv(&format!("{tag}_sarg{arg_index}"), 64, &sym);
            state.write_gpr(*dst, val);
        }
        MachineOp::BranchIf { .. }
        | MachineOp::CmpBranch { .. }
        | MachineOp::Jump { .. }
        | MachineOp::Ret { .. } => {
            unreachable!("handled by block loop")
        }
    }
    Ok(())
}

trait LaneBitsHelper {
    fn clamp_free_lane_bits(self) -> u16;
}

impl LaneBitsHelper for u16 {
    fn clamp_free_lane_bits(self) -> u16 {
        match self {
            8 | 16 | 32 | 64 => self,
            0..=15 => 8,
            17..=31 => 16,
            33..=63 => 32,
            _ => 64,
        }
    }
}

fn broadcast_imm_256(imm: i64, lane_bits: u16) -> String {
    let lane = bv_i64(imm, lane_bits);
    let lanes = 256 / lane_bits;
    let mut acc = lane.clone();
    for _ in 1..lanes {
        acc = concat(&lane, &acc);
    }
    acc
}

fn encode_scalar_alu(
    kind: AluKind,
    lhs: &str,
    rhs: &str,
    width_bits: u16,
    is_unsigned: bool,
) -> Result<String, TvError> {
    let sh_mask = bv_u64(u64::from(width_bits - 1), width_bits);
    let sh = bvand(rhs, &sh_mask);
    match kind {
        AluKind::Add => Ok(bvadd(lhs, rhs)),
        AluKind::Sub => Ok(bvsub(lhs, rhs)),
        AluKind::Mul => Ok(bvmul(lhs, rhs)),
        AluKind::Div => Ok(if is_unsigned {
            bvudiv(lhs, rhs)
        } else {
            bvsdiv(lhs, rhs)
        }),
        AluKind::Rem => Ok(if is_unsigned {
            bvurem(lhs, rhs)
        } else {
            bvsrem(lhs, rhs)
        }),
        AluKind::Shl => Ok(bvshl(lhs, &sh)),
        AluKind::Shr => Ok(bvashr(lhs, &sh)),
        AluKind::Ushr => Ok(bvlshr(lhs, &sh)),
        AluKind::And => Ok(bvand(lhs, rhs)),
        AluKind::Or => Ok(bvor(lhs, rhs)),
        AluKind::Xor => Ok(bvxor(lhs, rhs)),
        AluKind::Abs => Ok(bv_abs(lhs, width_bits)),
        AluKind::Min => Ok(if is_unsigned {
            bv_umin(lhs, rhs)
        } else {
            bv_smin(lhs, rhs)
        }),
        AluKind::Max => Ok(if is_unsigned {
            bv_umax(lhs, rhs)
        } else {
            bv_smax(lhs, rhs)
        }),
        AluKind::FAdd | AluKind::FSub | AluKind::FMul | AluKind::FDiv => Err(
            TvError::UnsupportedIr(format!("floating-point ALU {kind:?} is outside QF_BV")),
        ),
    }
}

fn pack_vec_256_lanes(
    lane_bits: u16,
    mut build_lane: impl FnMut(u16, u16) -> Result<String, TvError>,
) -> Result<String, TvError> {
    let lanes = 256 / lane_bits;
    let mut acc: Option<String> = None;
    for lane in 0..lanes {
        let lo = lane * lane_bits;
        let hi = lo + lane_bits - 1;
        let out_lane = build_lane(hi, lo)?;
        acc = Some(match acc {
            None => out_lane,
            Some(prev) => concat(&out_lane, &prev),
        });
    }
    Ok(acc.unwrap_or_else(|| bv_u64(0, 256)))
}

fn encode_vec_alu_256(
    kind: AluKind,
    lhs256: &str,
    rhs256: &str,
    lane_bits: u16,
    is_unsigned: bool,
) -> Result<String, TvError> {
    pack_vec_256_lanes(lane_bits, |hi, lo| {
        encode_scalar_alu(
            kind,
            &extract(hi, lo, lhs256),
            &extract(hi, lo, rhs256),
            lane_bits,
            is_unsigned,
        )
    })
}

fn pack_vec_256_infallible(
    lane_bits: u16,
    mut build_lane: impl FnMut(u16, u16) -> String,
) -> String {
    pack_vec_256_lanes(lane_bits, |hi, lo| Ok(build_lane(hi, lo)))
        .unwrap_or_else(|_| bv_u64(0, 256))
}

fn encode_vec_cmp_256(kind: CmpKind, lhs256: &str, rhs256: &str, lane_bits: u16) -> String {
    let all_ones = bv_i64(-1, lane_bits);
    let zeros = bv_u64(0, lane_bits);
    pack_vec_256_infallible(lane_bits, |hi, lo| {
        let pred = bv_cmp_pred(kind, &extract(hi, lo, lhs256), &extract(hi, lo, rhs256));
        smt_ite(&pred, &all_ones, &zeros)
    })
}

fn encode_vec_select_256(cond256: &str, t256: &str, f256: &str, lane_bits: u16) -> String {
    let zeros = bv_u64(0, lane_bits);
    pack_vec_256_infallible(lane_bits, |hi, lo| {
        let nz = bvne(&extract(hi, lo, cond256), &zeros);
        smt_ite(&nz, &extract(hi, lo, t256), &extract(hi, lo, f256))
    })
}

/// Compare-free Mersenne fold matching `x86_64/scalar.rs`:
/// `s = (x & ((1 << k) - 1)) + (x >> k); res = (s + ((s + 1) >> k)) & ((1 << k) - 1)`.
fn encode_mersenne_fold_64(builder: &mut SmtBuilder, src64: &str, k: u8, tag: &str) -> String {
    let mask = if k >= 64 {
        u64::MAX
    } else {
        (1u64 << u32::from(k)) - 1
    };
    let mask_bv = bv_u64(mask, 64);
    let k_bv = bv_u64(u64::from(k), 64);
    let lo = bvand(src64, &mask_bv);
    let hi = bvlshr(src64, &k_bv);
    let s_fold = builder.define_bv(&format!("{tag}_sfold"), 64, &bvadd(&lo, &hi));
    let carry = bvlshr(&bvadd(&s_fold, &bv_u64(1, 64)), &k_bv);
    let sum = bvadd(&s_fold, &carry);
    builder.define_bv(tag, 64, &bvand(&sum, &mask_bv))
}

fn encode_avx2_pack_256(
    lhs256: &str,
    rhs256: &str,
    src_ty: ElemTy,
    dst_ty: ElemTy,
    saturating: bool,
) -> Result<String, TvError> {
    let src_bits = u16::from(src_ty.bits());
    let dst_bits = u16::from(dst_ty.bits());
    if src_bits == 0 || dst_bits == 0 || src_bits != dst_bits * 2 {
        return Err(TvError::UnsupportedIr(format!(
            "SimdPack {src_ty:?} -> {dst_ty:?} requires 2:1 narrowing"
        )));
    }
    let half_lanes = 128 / src_bits;
    let pack_one = |lane_expr: &str| -> String {
        if saturating {
            let p64 = saturating_pack_bv(lane_expr, src_bits, dst_ty);
            extract(dst_bits - 1, 0, &p64)
        } else {
            extract(dst_bits - 1, 0, lane_expr)
        }
    };

    let mut acc: Option<String> = None;
    for half in 0u16..2 {
        let base = half * 128;
        for i in 0..half_lanes {
            let lo = base + i * src_bits;
            let l_lane = extract(lo + src_bits - 1, lo, lhs256);
            let packed = pack_one(&l_lane);
            acc = Some(match acc {
                None => packed,
                Some(prev) => concat(&packed, &prev),
            });
        }
        for i in 0..half_lanes {
            let lo = base + i * src_bits;
            let r_lane = extract(lo + src_bits - 1, lo, rhs256);
            let packed = pack_one(&r_lane);
            acc = Some(match acc {
                None => packed,
                Some(prev) => concat(&packed, &prev),
            });
        }
    }
    Ok(acc.unwrap_or_else(|| bv_u64(0, 256)))
}
