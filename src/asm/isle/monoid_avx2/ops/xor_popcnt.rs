//! AVX2 `HarleySeal8x32` (`256B` stateless 3:2 CSA bit-compressor), `1x32B` YMM tail,
//! `16B` XMM short-slice tier (`0` `vzeroupper`), and `8B` `u64` scalar `popcnt` tail
//! lowering for `TwoBufReduceOp::XorPopcntU8` and `TwoBufReduceOp::XorPopcntU64`.

use crate::ir::{AluKind, ArchProfile, CmpKind, ElemTy, Function, MachineOperand, PhysReg, RegMap};
use crate::monoid::{TwoBufPostEpilogue, TwoBufReduceOp, TwoBufReduceSpec};

use super::super::consts::{MASK_0F_I64, OPC_VPSADBW, OPC_VPUNPCKHWD};
use super::super::types::LowerCtx;
use super::ctx::CtxStep::{Alu, CmpBr, HReduce, Load, Pack, Pshufb, Unary};
use super::guard_epilogue::{
    eval_outer_and_root_results, finalize_with_guards_opt, live_scalar_param_gprs,
};
use super::tail::{emit_vec_precheck, materialize_bound_nodes, materialize_init_acc};
use super::twobuf_reduce::{emit_twobuf_entry_guards, eval_init_acc_opt};
use crate::asm::isle::{LoweredFunction, LoweredOp, SelectedClass, UnaryKind};

use AluKind as A;
use ElemTy as E;
use MachineOperand::{Imm, Reg};
use SelectedClass as S;

fn buf_mem_fits_static(func: &Function, buf: u8, disp: i32, width: u64) -> bool {
    func.bufs.get(usize::from(buf)).is_none_or(|d| {
        d.static_len.is_none_or(|sl| {
            (sl as u64).saturating_mul(u64::from(d.elem_ty.bytes())) >= (disp as u64) + width
        })
    })
}

fn emit_xor_load_pair(
    ctx: &mut LowerCtx,
    func: &Function,
    blk: usize,
    spec: &TwoBufReduceSpec,
    r_i: PhysReg,
    disp: i32,
    is_u8: bool,
    dst: PhysReg,
    tmp: PhysReg,
) {
    let (cls, ety, lanes, elem_bytes) = if is_u8 {
        (S::VecU8x32, E::U8, 32, 1u8)
    } else {
        (S::VecI64x4, E::U64, 4, 8u8)
    };
    let width = u64::from(lanes) * u64::from(elem_bytes);
    if buf_mem_fits_static(func, spec.buf_b, disp, width) {
        let mem_b = MachineOperand::Mem {
            buf: spec.buf_b,
            index: Some(r_i),
            disp,
            elem_bytes,
        };
        ctx.emit_steps(
            blk,
            &[
                Load(cls, dst, spec.buf_a, Some(r_i), disp, ety, lanes),
                Alu(S::VecU8x32, A::Xor, dst, dst, mem_b, E::U8),
            ],
        );
    } else {
        ctx.emit_steps(
            blk,
            &[
                Load(cls, dst, spec.buf_a, Some(r_i), disp, ety, lanes),
                Load(cls, tmp, spec.buf_b, Some(r_i), disp, ety, lanes),
                Alu(S::VecU8x32, A::Xor, dst, dst, Reg(tmp), E::U8),
            ],
        );
    }
}

const POPCNT_LUT_16: [u8; 16] = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4];

/// Loads the 16-byte nibble popcount LUT into `vlut` (replicated to 32B when `lanes == 4`)
/// via RIP-relative `vmovdqu`, `0x0F` nibble mask into `v0f`, and zeroes `vz`.
fn emit_popcnt_lut_setup(
    ctx: &mut LowerCtx,
    blk: usize,
    v0f: PhysReg,
    vlut: PhysReg,
    vz: PhysReg,
    lanes: u8,
) {
    ctx.bcast_seq(
        blk,
        S::VecI64x4,
        E::I64,
        lanes,
        &[(v0f, Imm(MASK_0F_I64)), (vz, Imm(0))],
    );
    let mask_lanes = lanes * 8;
    let mut mask = [0u8; 32];
    mask[..16].copy_from_slice(&POPCNT_LUT_16);
    if mask_lanes == 32 {
        mask[16..].copy_from_slice(&POPCNT_LUT_16);
    }
    ctx.emit(
        blk,
        LoweredOp::SimdConstMask {
            kind: A::Or,
            dst: vlut,
            lhs: vz,
            mask,
            lanes: mask_lanes,
        },
        S::VecU8x32,
    );
}

/// 5-instruction AVX2 3:2 Carry-Save Adder (`agda/ZeroHarleySealCSA.agda`):
/// overwrites `(a, b)` with `(sum = a ^ b ^ c, carry = (a & b) | ((a ^ b) & c))`.
fn emit_csa_inplace(
    ctx: &mut LowerCtx,
    blk: usize,
    a: PhysReg,
    b: PhysReg,
    c: PhysReg,
    t1: PhysReg,
    t2: PhysReg,
) {
    ctx.emit_steps(
        blk,
        &[
            Alu(S::VecU8x32, A::Xor, t1, a, Reg(b), E::U8),
            Alu(S::VecU8x32, A::And, t2, a, Reg(b), E::U8),
            Alu(S::VecU8x32, A::And, b, t1, Reg(c), E::U8),
            Alu(S::VecU8x32, A::Xor, a, t1, Reg(c), E::U8),
            Alu(S::VecU8x32, A::Or, b, b, Reg(t2), E::U8),
        ],
    );
}

/// Lowers `TwoBufReduceOp::XorPopcntU8` / `TwoBufReduceOp::XorPopcntU64` to AVX2
/// `HarleySeal8x32` (`256B` stateless 3:2 CSA), `1x32B` YMM tail, `16B` XMM short-slice
/// tier (`0` `vzeroupper`), and `8B` `u64` scalar `popcnt` tail.
pub(super) fn lower_xor_popcnt(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    spec: &TwoBufReduceSpec,
) -> Option<LoweredFunction> {
    if spec.epilogue != TwoBufPostEpilogue::IdentityU64 {
        return None;
    }
    let acc_slot = *spec.acc_slots.first()?;
    let is_u8 = spec.op == TwoBufReduceOp::XorPopcntU8;
    let use_tail8_for_u8 = is_u8 && (spec.iv.init_val % 8 == 0);
    let (root_id, body_id) = (func.root_region, spec.loc.theta_body);

    let mut ctx = LowerCtx::new(func, map);
    let mut guard_state = emit_twobuf_entry_guards(&mut ctx, func, spec, map)?;
    let pre_blk = guard_state.loop_pre_blk;
    let vec_pre_blk = ctx.new_block(root_id, false, false);
    let vec_main_blk = ctx.new_block(body_id, true, true);
    let v1_hdr = if is_u8 {
        ctx.new_block(root_id, false, false)
    } else {
        usize::MAX
    };
    let v1_blk = if is_u8 {
        ctx.new_block(body_id, true, true)
    } else {
        usize::MAX
    };
    let hred_blk = ctx.new_block(root_id, false, false);
    let xmm16_hdr = if is_u8 {
        ctx.new_block(root_id, false, false)
    } else {
        usize::MAX
    };
    let xmm16_blk = if is_u8 {
        ctx.new_block(root_id, false, false)
    } else {
        usize::MAX
    };
    let tail8_4x_hdr = if !is_u8 {
        ctx.new_block(root_id, false, false)
    } else {
        usize::MAX
    };
    let tail8_4x_blk = if !is_u8 {
        ctx.new_block(body_id, true, true)
    } else {
        usize::MAX
    };
    let tail8_hdr = if !is_u8 || use_tail8_for_u8 {
        ctx.new_block(root_id, false, false)
    } else {
        usize::MAX
    };
    let tail8_blk = if !is_u8 || use_tail8_for_u8 {
        ctx.new_block(body_id, true, true)
    } else {
        usize::MAX
    };
    let tail8_post = if use_tail8_for_u8 {
        ctx.new_block(root_id, false, false)
    } else {
        usize::MAX
    };
    let tail1_hdr = if is_u8 {
        ctx.new_block(root_id, false, false)
    } else {
        usize::MAX
    };
    let tail1_blk = if is_u8 {
        ctx.new_block(body_id, true, true)
    } else {
        usize::MAX
    };
    let exit_blk = ctx.new_block(root_id, false, false);

    let r_lim = materialize_bound_nodes(
        &mut ctx,
        func,
        &spec.iv.bound_nodes,
        spec.iv.signed_cmp,
        pre_blk,
        map,
        &mut guard_state.cache,
        &guard_state.aliases,
    )?;
    let r_acc = materialize_init_acc(
        &mut ctx,
        func,
        eval_init_acc_opt(func, spec, acc_slot),
        pre_blk,
        map,
        &mut guard_state.cache,
    )?;
    guard_state.release_pre_cache(&mut ctx, &[r_lim, r_acc]);
    ctx.release_scalar_params_except(&live_scalar_param_gprs(func, &spec.loc, map));

    let (r_i, r_vec_end) = (ctx.alloc_gpr()?, ctx.alloc_gpr()?);
    if spec.iv.signed_cmp {
        ctx.emit_steps(pre_blk, &[CmpBr(CmpKind::Lt, r_lim, Imm(0), exit_blk)]);
    }
    ctx.mov_imm(pre_blk, r_i, spec.iv.init_val);
    let small_step = 32;
    let big_step = if is_u8 { small_step * 8 } else { 32 };
    let precheck_step = 32;
    let short_skip_blk = if is_u8 { xmm16_hdr } else { tail8_4x_hdr };
    emit_vec_precheck(
        &mut ctx,
        pre_blk,
        r_i,
        r_lim,
        r_vec_end,
        spec.iv.init_val,
        precheck_step,
        short_skip_blk,
    );

    let (v0f, vz, vlut, vacc) = (
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
    );
    let (vr0, vr1, vr2, vr3, vr4) = (
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
    );
    let (vt1, vt2) = (ctx.alloc_vec()?, ctx.alloc_vec()?);

    let nibble_lut = |ctx: &mut LowerCtx, blk: usize, l: u8, vx: PhysReg, dst: PhysReg| {
        ctx.emit_steps(
            blk,
            &[
                Alu(S::VecI16x16, A::Ushr, vt2, vx, Imm(4), E::U16),
                Alu(S::VecU8x32, A::And, vt1, vx, Reg(v0f), E::U8),
                Alu(S::VecU8x32, A::And, vt2, vt2, Reg(v0f), E::U8),
                Pshufb(S::VecU8x32, l, vt1, vlut, vt1),
                Pshufb(S::VecU8x32, l, vt2, vlut, vt2),
                Alu(S::VecU8x32, A::Add, dst, vt1, Reg(vt2), E::U8),
            ],
        );
    };

    emit_popcnt_lut_setup(&mut ctx, vec_pre_blk, v0f, vlut, vz, 4);
    ctx.bcast(vec_pre_blk, S::VecI64x4, vacc, Imm(0), E::I64, 4);
    if is_u8 {
        ctx.emit_steps(
            vec_pre_blk,
            &[
                Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Reg(r_i), E::U64),
                CmpBr(CmpKind::Ult, r_vec_end, Imm(big_step), v1_hdr),
                Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Imm(big_step), E::U64),
            ],
        );
    }

    // Stateless Harley-Seal 8x32B (256B) 3:2 CSA bit-compressor:
    // compresses 8 XOR'd 32B vectors -> 4 weighted planes (ones_a:1, x7:1, twos:2, fours:4),
    // halving Zen 2 FP1/FP2 vpshufb+vpsrlw pressure with max byte sum 64 <= 255.
    emit_xor_load_pair(&mut ctx, func, vec_main_blk, spec, r_i, 0, is_u8, vr0, vt1);
    emit_xor_load_pair(&mut ctx, func, vec_main_blk, spec, r_i, 32, is_u8, vr1, vt1);
    emit_xor_load_pair(&mut ctx, func, vec_main_blk, spec, r_i, 64, is_u8, vr2, vt1);
    emit_csa_inplace(&mut ctx, vec_main_blk, vr0, vr1, vr2, vt1, vt2);
    emit_xor_load_pair(&mut ctx, func, vec_main_blk, spec, r_i, 96, is_u8, vr2, vt1);
    emit_xor_load_pair(&mut ctx, func, vec_main_blk, spec, r_i, 128, is_u8, vr3, vt1);
    emit_xor_load_pair(&mut ctx, func, vec_main_blk, spec, r_i, 160, is_u8, vr4, vt1);
    emit_csa_inplace(&mut ctx, vec_main_blk, vr2, vr3, vr4, vt1, vt2);
    emit_xor_load_pair(&mut ctx, func, vec_main_blk, spec, r_i, 192, is_u8, vr4, vt1);
    emit_csa_inplace(&mut ctx, vec_main_blk, vr0, vr2, vr4, vt1, vt2);
    emit_csa_inplace(&mut ctx, vec_main_blk, vr1, vr2, vr3, vt1, vt2);
    emit_xor_load_pair(&mut ctx, func, vec_main_blk, spec, r_i, 224, is_u8, vr3, vt1);

    nibble_lut(&mut ctx, vec_main_blk, 1, vr0, vr4);
    nibble_lut(&mut ctx, vec_main_blk, 1, vr3, vt1);
    ctx.emit_steps(
        vec_main_blk,
        &[Alu(S::VecU8x32, A::Add, vr4, vr4, Reg(vt1), E::U8)],
    );
    nibble_lut(&mut ctx, vec_main_blk, 1, vr1, vt1);
    ctx.emit_steps(
        vec_main_blk,
        &[
            Alu(S::VecU8x32, A::Add, vt1, vt1, Reg(vt1), E::U8),
            Alu(S::VecU8x32, A::Add, vr4, vr4, Reg(vt1), E::U8),
        ],
    );
    nibble_lut(&mut ctx, vec_main_blk, 1, vr2, vt1);
    ctx.emit_steps(
        vec_main_blk,
        &[
            Alu(S::VecU8x32, A::Add, vt1, vt1, Reg(vt1), E::U8),
            Alu(S::VecU8x32, A::Add, vt1, vt1, Reg(vt1), E::U8),
            Alu(S::VecU8x32, A::Add, vr4, vr4, Reg(vt1), E::U8),
            Pack(S::VecI64x4, OPC_VPSADBW, 1, vt1, vr4, vz, E::U8, E::U64),
            Alu(S::VecI64x4, A::Add, vacc, vacc, Reg(vt1), E::U64),
            Alu(S::Scalar64, A::Add, r_i, r_i, Imm(big_step), E::U64),
            CmpBr(CmpKind::Ule, r_i, Reg(r_vec_end), vec_main_blk),
        ],
    );

    if is_u8 {
        ctx.emit_steps(
            v1_hdr,
            &[
                Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Reg(r_i), E::U64),
                CmpBr(CmpKind::Ult, r_vec_end, Imm(small_step), hred_blk),
                Alu(
                    S::Scalar64,
                    A::Sub,
                    r_vec_end,
                    r_lim,
                    Imm(small_step),
                    E::U64,
                ),
            ],
        );
        emit_xor_load_pair(&mut ctx, func, v1_blk, spec, r_i, 0, is_u8, vr0, vr1);
        nibble_lut(&mut ctx, v1_blk, 1, vr0, vt1);
        ctx.emit_steps(
            v1_blk,
            &[
                Pack(S::VecI64x4, OPC_VPSADBW, 1, vt1, vt1, vz, E::U8, E::U64),
                Alu(S::VecI64x4, A::Add, vacc, vacc, Reg(vt1), E::U64),
                Alu(S::Scalar64, A::Add, r_i, r_i, Imm(small_step), E::U64),
                CmpBr(CmpKind::Ule, r_i, Reg(r_vec_end), v1_blk),
            ],
        );
    }

    if !use_tail8_for_u8 && is_u8 {
        ctx.free_gpr(r_vec_end);
    }
    let r_t0 = ctx.alloc_gpr()?;
    ctx.emit_steps(
        hred_blk,
        &[
            HReduce(S::VecI64x4, r_t0, vacc, vt1, vt2, E::U64),
            Alu(S::Scalar64, A::Add, r_acc, r_acc, Reg(r_t0), E::U64),
        ],
    );
    ctx.vzeroupper(hred_blk);

    if is_u8 {
        let xmm_next = if use_tail8_for_u8 {
            tail8_hdr
        } else {
            tail1_hdr
        };
        ctx.emit_steps(
            xmm16_hdr,
            &[
                Alu(S::Scalar64, A::Sub, r_t0, r_lim, Reg(r_i), E::U64),
                CmpBr(CmpKind::Ult, r_t0, Imm(16), xmm_next),
            ],
        );
        emit_popcnt_lut_setup(&mut ctx, xmm16_blk, v0f, vlut, vz, 2);
        if buf_mem_fits_static(func, spec.buf_b, 0, 16) {
            let mem_b = MachineOperand::Mem {
                buf: spec.buf_b,
                index: Some(r_i),
                disp: 0,
                elem_bytes: 1,
            };
            ctx.emit_steps(
                xmm16_blk,
                &[
                    Load(S::VecU8x32, vr0, spec.buf_a, Some(r_i), 0, E::U8, 16),
                    Alu(S::VecU8x32, A::Xor, vr0, vr0, mem_b, E::U8),
                ],
            );
        } else {
            ctx.emit_steps(
                xmm16_blk,
                &[
                    Load(S::VecU8x32, vr0, spec.buf_a, Some(r_i), 0, E::U8, 16),
                    Load(S::VecU8x32, vr1, spec.buf_b, Some(r_i), 0, E::U8, 16),
                    Alu(S::VecU8x32, A::Xor, vr0, vr0, Reg(vr1), E::U8),
                ],
            );
        }
        nibble_lut(&mut ctx, xmm16_blk, 0, vr0, vt1);
        ctx.emit_steps(
            xmm16_blk,
            &[
                Pack(S::VecU8x32, OPC_VPSADBW, 0, vr1, vt1, vz, E::U8, E::U8),
                Pack(S::VecU8x32, OPC_VPUNPCKHWD, 0, vt1, vr1, vz, E::U8, E::U8),
            ],
        );
        ctx.mov_op(xmm16_blk, S::Scalar64, r_t0, Reg(vr1));
        ctx.emit_steps(
            xmm16_blk,
            &[Alu(S::Scalar64, A::Add, r_acc, r_acc, Reg(r_t0), E::U64)],
        );
        ctx.mov_op(xmm16_blk, S::Scalar64, r_t0, Reg(vt1));
        ctx.emit_steps(
            xmm16_blk,
            &[
                Alu(S::Scalar64, A::Add, r_acc, r_acc, Reg(r_t0), E::U64),
                Alu(S::Scalar64, A::Add, r_i, r_i, Imm(16), E::U64),
            ],
        );
    }

    let r_t1 = ctx.alloc_gpr()?;
    let scalar_step = |ctx: &mut LowerCtx, blk: usize, ty: ElemTy| {
        ctx.emit_steps(
            blk,
            &[
                Load(S::Scalar64, r_t0, spec.buf_a, Some(r_i), 0, ty, 1),
                Load(S::Scalar64, r_t1, spec.buf_b, Some(r_i), 0, ty, 1),
                Alu(S::Scalar64, A::Xor, r_t0, r_t0, Reg(r_t1), E::U64),
                Unary(UnaryKind::Popcnt, r_t0, r_t0, E::U64),
                Alu(S::Scalar64, A::Add, r_acc, r_acc, Reg(r_t0), E::U64),
            ],
        );
    };
    if use_tail8_for_u8 {
        ctx.emit_steps(
            tail8_hdr,
            &[
                Alu(S::Scalar64, A::Sub, r_t0, r_lim, Reg(r_i), E::U64),
                CmpBr(CmpKind::Ult, r_t0, Imm(8), tail1_hdr),
                Alu(S::Scalar64, A::Ushr, r_i, r_i, Imm(3), E::U64),
                Alu(S::Scalar64, A::Ushr, r_vec_end, r_lim, Imm(3), E::U64),
            ],
        );
        scalar_step(&mut ctx, tail8_blk, E::U64);
        ctx.emit_steps(
            tail8_blk,
            &[
                Alu(S::Scalar64, A::Add, r_i, r_i, Imm(1), E::U64),
                CmpBr(CmpKind::Ult, r_i, Reg(r_vec_end), tail8_blk),
            ],
        );
        ctx.free_gpr(r_vec_end);
        ctx.emit_steps(
            tail8_post,
            &[Alu(S::Scalar64, A::Shl, r_i, r_i, Imm(3), E::U64)],
        );
    } else if !is_u8 {
        ctx.emit_steps(
            tail8_4x_hdr,
            &[
                Alu(S::Scalar64, A::Sub, r_t0, r_lim, Reg(r_i), E::U64),
                CmpBr(CmpKind::Ult, r_t0, Imm(4), tail8_hdr),
                Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Imm(4), E::U64),
            ],
        );
        for disp in [0, 8, 16, 24] {
            ctx.emit_steps(
                tail8_4x_blk,
                &[
                    Load(S::Scalar64, r_t0, spec.buf_a, Some(r_i), disp, E::U64, 1),
                    Load(S::Scalar64, r_t1, spec.buf_b, Some(r_i), disp, E::U64, 1),
                    Alu(S::Scalar64, A::Xor, r_t0, r_t0, Reg(r_t1), E::U64),
                    Unary(UnaryKind::Popcnt, r_t0, r_t0, E::U64),
                    Alu(S::Scalar64, A::Add, r_acc, r_acc, Reg(r_t0), E::U64),
                ],
            );
        }
        ctx.emit_steps(
            tail8_4x_blk,
            &[
                Alu(S::Scalar64, A::Add, r_i, r_i, Imm(4), E::U64),
                CmpBr(CmpKind::Ule, r_i, Reg(r_vec_end), tail8_4x_blk),
            ],
        );
        ctx.free_gpr(r_vec_end);

        ctx.emit_steps(tail8_hdr, &[CmpBr(CmpKind::Uge, r_i, Reg(r_lim), exit_blk)]);
        scalar_step(&mut ctx, tail8_blk, E::U64);
        ctx.emit_steps(
            tail8_blk,
            &[
                Alu(S::Scalar64, A::Add, r_i, r_i, Imm(1), E::U64),
                CmpBr(CmpKind::Ult, r_i, Reg(r_lim), tail8_blk),
            ],
        );
    }

    if is_u8 {
        ctx.emit_steps(tail1_hdr, &[CmpBr(CmpKind::Uge, r_i, Reg(r_lim), exit_blk)]);
        scalar_step(&mut ctx, tail1_blk, E::U8);
        ctx.emit_steps(
            tail1_blk,
            &[
                Alu(S::Scalar64, A::Add, r_i, r_i, Imm(1), E::U64),
                CmpBr(CmpKind::Ult, r_i, Reg(r_lim), tail1_blk),
            ],
        );
    }

    ctx.free_gpr(r_t0);
    ctx.free_gpr(r_t1);
    ctx.free_gpr(r_i);
    ctx.free_gpr(r_lim);

    let mut end_blk = exit_blk;
    let mut final_rets = vec![r_acc];
    let non_mem_rets = func.return_tys.iter().filter(|t| !t.is_mem_token()).count();
    if !spec.loc.outer_gamma_chain.is_empty()
        || !spec.loc.post_exit_gammas.is_empty()
        || non_mem_rets != final_rets.len()
    {
        let slot_regs = vec![(acc_slot, r_acc)];
        (end_blk, final_rets) = eval_outer_and_root_results(
            &mut ctx,
            func,
            &spec.loc,
            exit_blk,
            map,
            &slot_regs,
            &guard_state.aliases,
        )?;
        if final_rets.len() == 1 && func.return_tys == [E::I32] {
            let r_ret = final_rets[0];
            let sx = LoweredOp::Cast {
                dst: r_ret,
                src: r_ret,
                from: E::I32,
                to: E::I32,
                signed: true,
            };
            ctx.emit(end_blk, sx, S::Scalar64);
        }
    }

    let sel_cls = if is_u8 { S::VecU8x32 } else { S::VecI64x4 };
    finalize_with_guards_opt(
        ctx,
        func,
        &spec.loc,
        map,
        profile,
        sel_cls,
        end_blk,
        final_rets,
        Some(&guard_state),
        false,
    )
}
