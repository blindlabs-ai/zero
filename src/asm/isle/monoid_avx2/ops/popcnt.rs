//! Branchless AVX2 lowering for `AssocFold(Popcnt, u64 -> u64)`.

use crate::ir::{AluKind, ArchProfile, CmpKind, ElemTy, Function, MachineOperand, PhysReg, RegMap};

use super::super::consts::{
    MASK_0F_I64, OPC_VPSADBW, OPC_VPUNPCKLQDQ, POPCNT_LUT_HI, POPCNT_LUT_LO,
};
use super::super::types::{LowerCtx, MonoidLoopPlan};
use super::ctx::CtxStep::*;
use super::tail::StripScaffold;
use crate::asm::isle::{LoweredFunction, SelectedClass, UnaryKind};

use AluKind as A;
use ElemTy as E;
use MachineOperand::{Imm, Reg};
use SelectedClass as S;

fn emit_popcnt_chunks(
    ctx: &mut LowerCtx,
    blk: usize,
    buf: u8,
    r_i: PhysReg,
    disps: &[i32],
    v: [PhysReg; 8],
) {
    let [v0f, vz, vlut, vacc, vt0, vt1, vt2, vsum] = v;
    for (idx, &disp) in disps.iter().enumerate() {
        let lhs = if idx == 0 { vz } else { vsum };
        ctx.emit_steps(
            blk,
            &[
                Load(S::VecI64x4, vt0, buf, Some(r_i), disp, E::U64, 4),
                Alu(S::VecI16x16, A::Ushr, vt2, vt0, Imm(4), E::U16),
                Alu(S::VecU8x32, A::And, vt1, vt0, Reg(v0f), E::U8),
                Alu(S::VecU8x32, A::And, vt2, vt2, Reg(v0f), E::U8),
                Pshufb(S::VecU8x32, 1, vt1, vlut, vt1),
                Pshufb(S::VecU8x32, 1, vt2, vlut, vt2),
                Alu(S::VecU8x32, A::Add, vt1, vt1, Reg(vt2), E::U8),
                Alu(S::VecU8x32, A::Add, vsum, lhs, Reg(vt1), E::U8),
            ],
        );
    }
    ctx.emit_steps(
        blk,
        &[
            Pack(S::VecI64x4, OPC_VPSADBW, 1, vsum, vsum, vz, E::U8, E::U64),
            Alu(S::VecI64x4, A::Add, vacc, vacc, Reg(vsum), E::U64),
        ],
    );
}

/// Lowers `AssocFold(Popcnt, u64 -> u64)` via 4x32B AVX2 `vpshufb` + `vpaddb` +
/// `vpsadbw` + `vpaddq` + 1x32B vec tail + scalar hardware `popcnt` tail.
pub(super) fn lower_assoc_fold_u64_popcnt(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    plan: &MonoidLoopPlan,
) -> Option<LoweredFunction> {
    let buf = plan.slice_args.first()?.buf;
    let mut sc = StripScaffold::new(func, map, plan, 3, true, false)?;
    let (v1_hdr, v1_blk, hred) = (sc.mid_blks[0], sc.mid_blks[1], sc.mid_blks[2]);
    let (r_i, r_lim, r_acc) = (sc.r_i, sc.r_lim, sc.r_acc?);
    let (r_v1_end, r_tmp, r_pc) = (
        sc.ctx.alloc_gpr()?,
        sc.ctx.alloc_gpr()?,
        sc.ctx.alloc_gpr()?,
    );
    let v = [
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
    ];
    let [v0f, vz, vlut, vacc, vt0, vt1, _, _] = v;

    sc.ctx.bcast_seq(
        sc.pre_blk,
        S::VecI64x4,
        E::I64,
        4,
        &[
            (v0f, Imm(MASK_0F_I64)),
            (vz, Imm(0)),
            (vlut, Imm(POPCNT_LUT_LO)),
            (vt0, Imm(POPCNT_LUT_HI)),
            (vacc, Imm(0)),
        ],
    );
    sc.ctx.emit_steps(
        sc.pre_blk,
        &[Pack(
            S::VecI64x4,
            OPC_VPUNPCKLQDQ,
            1,
            vlut,
            vlut,
            vt0,
            E::U64,
            E::U64,
        )],
    );

    emit_popcnt_chunks(&mut sc.ctx, sc.vec_blk, buf, r_i, &[0, 32, 64, 96], v);
    sc.ctx.emit_steps(
        v1_hdr,
        &[
            Alu(S::Scalar64, A::Sub, r_tmp, r_lim, Reg(r_i), E::U64),
            CmpBr(CmpKind::Ult, r_tmp, Imm(4), hred),
            Alu(S::Scalar64, A::Sub, r_v1_end, r_lim, Imm(4), E::U64),
        ],
    );
    emit_popcnt_chunks(&mut sc.ctx, v1_blk, buf, r_i, &[0], v);
    sc.ctx.emit_steps(
        v1_blk,
        &[
            Alu(S::Scalar64, A::Add, r_i, r_i, Imm(4), E::U64),
            CmpBr(CmpKind::Ule, r_i, Reg(r_v1_end), v1_blk),
        ],
    );
    sc.ctx.emit_steps(
        hred,
        &[
            HReduce(S::VecI64x4, r_tmp, vacc, vt0, vt1, E::U64),
            Alu(S::Scalar64, A::Add, r_acc, r_acc, Reg(r_tmp), E::U64),
        ],
    );
    sc.ctx.emit_steps(
        sc.tail_blk,
        &[
            Load(S::Scalar64, r_tmp, buf, Some(r_i), 0, E::U64, 1),
            Unary(UnaryKind::Popcnt, r_pc, r_tmp, E::U64),
            Alu(S::Scalar64, A::Add, r_acc, r_acc, Reg(r_pc), E::U64),
        ],
    );
    sc.finish(
        func,
        map,
        profile,
        plan,
        S::VecI64x4,
        v1_hdr,
        16,
        vec![r_acc],
    )
}
