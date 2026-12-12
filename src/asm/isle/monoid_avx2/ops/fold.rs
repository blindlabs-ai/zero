//! Branchless AVX2 lowering for `AssocFold` (`BitOr|BitAnd|BitXor` on `u8`
//! and `Add` on `u16 -> u32/u64`).

use crate::ir::{AluKind, ArchProfile, CmpKind, ElemTy, Function, MachineOperand, PhysReg, RegMap};

use super::super::types::{LowerCtx, MonoidFoldOp, MonoidLoopPlan};
use super::ctx::CtxStep::{self, *};
use super::tail::StripScaffold;
use crate::asm::isle::{LoweredFunction, SelectedClass, UnaryKind};

use AluKind as A;
use ElemTy as E;
use MachineOperand::{Imm, Reg};
use SelectedClass as S;

fn fold_alu(op: MonoidFoldOp) -> Option<AluKind> {
    [A::Or, A::And, A::Xor, A::Add].get(op as usize).copied()
}

fn emit_u8_bit_fold_reduce(
    ctx: &mut LowerCtx,
    blk: usize,
    op: MonoidFoldOp,
    alu: AluKind,
    high_bit_only: bool,
    regs: [PhysReg; 4],
) -> Option<()> {
    let [v_acc0, v_tmp, r_acc, r_tmp] = regs;
    if op == MonoidFoldOp::BitOr && high_bit_only {
        let r_mask = ctx.alloc_gpr()?;
        ctx.vpmovmskb(blk, r_mask, v_acc0);
        ctx.emit_steps(
            blk,
            &[
                Cmp(
                    S::Scalar32,
                    CmpKind::Ne,
                    r_tmp,
                    r_mask,
                    Imm(0),
                    E::U32,
                    false,
                ),
                Alu(S::Scalar64, A::Shl, r_tmp, r_tmp, Imm(7), E::U64),
                Alu(S::Scalar64, A::Or, r_acc, r_acc, Reg(r_tmp), E::U64),
            ],
        );
        ctx.free_gpr(r_mask);
        return Some(());
    }
    let (r_mask, r_byte, r_bit) = (ctx.alloc_gpr()?, ctx.alloc_gpr()?, ctx.alloc_gpr()?);
    ctx.mov_imm(blk, r_byte, 0);
    for bit in 0..8u8 {
        let src_v = if bit < 7 {
            ctx.alu(
                blk,
                S::VecI16x16,
                A::Shl,
                v_tmp,
                v_acc0,
                Imm(i64::from(7 - bit)),
                E::U16,
            );
            v_tmp
        } else {
            v_acc0
        };
        ctx.vpmovmskb(blk, r_mask, src_v);
        match op {
            MonoidFoldOp::BitOr => {
                ctx.cmp(
                    blk,
                    S::Scalar32,
                    CmpKind::Ne,
                    r_bit,
                    r_mask,
                    Imm(0),
                    E::U32,
                    false,
                );
            }
            MonoidFoldOp::BitAnd => {
                ctx.cmp(
                    blk,
                    S::Scalar32,
                    CmpKind::Eq,
                    r_bit,
                    r_mask,
                    Imm(0xFFFF_FFFF),
                    E::U32,
                    false,
                );
            }
            MonoidFoldOp::BitXor => ctx.emit_steps(
                blk,
                &[
                    Unary(UnaryKind::Popcnt, r_bit, r_mask, E::U32),
                    Alu(S::Scalar32, A::And, r_bit, r_bit, Imm(1), E::U32),
                ],
            ),
            _ => return None,
        }
        if bit > 0 {
            ctx.alu(
                blk,
                S::Scalar64,
                A::Shl,
                r_bit,
                r_bit,
                Imm(i64::from(bit)),
                E::U64,
            );
        }
        ctx.alu(blk, S::Scalar64, A::Or, r_byte, r_byte, Reg(r_bit), E::U64);
    }
    ctx.alu(blk, S::Scalar64, alu, r_acc, r_acc, Reg(r_byte), E::U64);
    Some(())
}

enum FoldVariant {
    U8Bit {
        op: MonoidFoldOp,
        high_bit_only: bool,
    },
    U16Add {
        acc_class: SelectedClass,
        acc_ty: ElemTy,
        max_vec_lim: Option<i64>,
    },
}

struct Fold4AccSpec {
    buf: u8,
    elem_ty: ElemTy,
    vec_class: SelectedClass,
    vec_ty: ElemTy,
    bcast_class: SelectedClass,
    bcast_ty: ElemTy,
    bcast_lanes: u8,
    init_val: i64,
    alu: AluKind,
    rounds: i32,
    lane_step: i64,
    byte_step: i32,
    tail_class: SelectedClass,
    tail_ty: ElemTy,
    main_width: i64,
    variant: FoldVariant,
}

fn push_vec_accum_step(
    steps: &mut Vec<CtxStep>,
    spec: &Fold4AccSpec,
    v_acc: PhysReg,
    v_ld: PhysReg,
    r_i: PhysReg,
    disp: i32,
) {
    match spec.variant {
        FoldVariant::U8Bit { .. } => {
            let m = MachineOperand::Mem {
                buf: spec.buf,
                index: Some(r_i),
                disp,
                elem_bytes: 1,
            };
            steps.push(Alu(spec.vec_class, spec.alu, v_acc, v_acc, m, spec.vec_ty));
        }
        FoldVariant::U16Add { .. } => {
            steps.push(LoadExtend(
                spec.vec_class,
                v_ld,
                spec.buf,
                Some(r_i),
                disp,
                E::U16,
                E::U32,
                8,
            ));
            steps.push(Alu(
                spec.vec_class,
                spec.alu,
                v_acc,
                v_acc,
                Reg(v_ld),
                spec.vec_ty,
            ));
        }
    }
}

fn emit_4acc_assoc_fold(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    plan: &MonoidLoopPlan,
    spec: Fold4AccSpec,
) -> Option<LoweredFunction> {
    let mut sc = StripScaffold::new(func, map, plan, 3, true, false)?;
    let (merge_hdr, rem_blk, hred_blk) = (sc.mid_blks[0], sc.mid_blks[1], sc.mid_blks[2]);
    sc.ctx.blocks[sc.vec_blk].align16 = false;
    sc.ctx.blocks[rem_blk].align16 = false;
    sc.ctx.blocks[sc.tail_blk].align16 = false;
    let (r_i, r_lim, r_acc) = (sc.r_i, sc.r_lim, sc.r_acc?);
    let r_tmp = sc.ctx.alloc_gpr()?;
    let va = [
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
    ];
    let vl = match spec.variant {
        FoldVariant::U8Bit {
            high_bit_only: true,
            ..
        } => [va[0]; 4],
        FoldVariant::U8Bit {
            high_bit_only: false,
            ..
        } => [sc.ctx.alloc_vec()?; 4],
        FoldVariant::U16Add { .. } => [
            sc.ctx.alloc_vec()?,
            sc.ctx.alloc_vec()?,
            sc.ctx.alloc_vec()?,
            sc.ctx.alloc_vec()?,
        ],
    };

    if let FoldVariant::U16Add {
        max_vec_lim: Some(cap),
        ..
    } = spec.variant
    {
        sc.ctx.emit_steps(
            sc.pre_blk,
            &[CmpBr(CmpKind::Ugt, r_lim, Imm(cap), sc.tail_hdr_blk)],
        );
    }
    sc.ctx.emit_steps(
        sc.pre_blk,
        &[CmpBr(
            CmpKind::Ult,
            r_lim,
            Imm(spec.lane_step),
            sc.tail_hdr_blk,
        )],
    );
    let iv = Imm(spec.init_val);
    sc.ctx.bcast_seq(
        sc.pre_blk,
        spec.bcast_class,
        spec.bcast_ty,
        spec.bcast_lanes,
        &[(va[0], iv), (va[1], iv), (va[2], iv), (va[3], iv)],
    );

    let mut vec_steps = Vec::with_capacity(usize::try_from(spec.rounds).unwrap_or(1) * 8);
    for round in 0..spec.rounds {
        let base = round * 4 * spec.byte_step;
        for slot in 0..4usize {
            let disp = base + (slot as i32) * spec.byte_step;
            push_vec_accum_step(&mut vec_steps, &spec, va[slot], vl[slot], r_i, disp);
        }
    }
    sc.ctx.emit_steps(sc.vec_blk, &vec_steps);
    sc.ctx.emit_steps(
        merge_hdr,
        &[
            Alu(
                spec.vec_class,
                spec.alu,
                va[0],
                va[0],
                Reg(va[1]),
                spec.vec_ty,
            ),
            Alu(
                spec.vec_class,
                spec.alu,
                va[2],
                va[2],
                Reg(va[3]),
                spec.vec_ty,
            ),
            Alu(
                spec.vec_class,
                spec.alu,
                va[0],
                va[0],
                Reg(va[2]),
                spec.vec_ty,
            ),
            Alu(S::Scalar64, A::Sub, r_tmp, r_lim, Reg(r_i), E::U64),
            CmpBr(CmpKind::Ult, r_tmp, Imm(spec.lane_step), hred_blk),
        ],
    );
    let mut rem_steps = Vec::with_capacity(5);
    push_vec_accum_step(&mut rem_steps, &spec, va[0], vl[0], r_i, 0);
    rem_steps.extend([
        Alu(S::Scalar64, A::Add, r_i, r_i, Imm(spec.lane_step), E::U64),
        Alu(S::Scalar64, A::Sub, r_tmp, r_lim, Reg(r_i), E::U64),
        CmpBr(CmpKind::Uge, r_tmp, Imm(spec.lane_step), rem_blk),
    ]);
    sc.ctx.emit_steps(rem_blk, &rem_steps);

    match spec.variant {
        FoldVariant::U8Bit { op, high_bit_only } => {
            emit_u8_bit_fold_reduce(
                &mut sc.ctx,
                hred_blk,
                op,
                spec.alu,
                high_bit_only,
                [va[0], vl[0], r_acc, r_tmp],
            )?;
        }
        FoldVariant::U16Add {
            acc_class, acc_ty, ..
        } => sc.ctx.emit_steps(
            hred_blk,
            &[
                CtxStep::HReduce(spec.vec_class, r_tmp, va[0], vl[0], vl[1], E::U32),
                Alu(acc_class, A::Add, r_acc, r_acc, Reg(r_tmp), acc_ty),
            ],
        ),
    }

    sc.ctx.emit_steps(
        sc.tail_blk,
        &[
            Load(S::Scalar64, r_tmp, spec.buf, Some(r_i), 0, spec.elem_ty, 1),
            Alu(
                spec.tail_class,
                spec.alu,
                r_acc,
                r_acc,
                Reg(r_tmp),
                spec.tail_ty,
            ),
        ],
    );
    sc.ctx.free_gpr(r_tmp);
    sc.finish(
        func,
        map,
        profile,
        plan,
        spec.vec_class,
        merge_hdr,
        spec.main_width,
        vec![r_acc],
    )
}

/// Lowers `AssocFold(BitOr|BitAnd|BitXor, u8)` with 8x32B AVX2 main loop +
/// 32B residual loop + `vpmovmskb` horizontal reduction + branchless scalar tail.
pub(super) fn lower_assoc_fold_u8_bit(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    plan: &MonoidLoopPlan,
    op: MonoidFoldOp,
    high_bit_only: bool,
) -> Option<LoweredFunction> {
    let alu = fold_alu(op)?;
    let first = plan.slice_args.first()?;
    let spec = Fold4AccSpec {
        buf: first.buf,
        elem_ty: first.elem_ty,
        vec_class: S::VecU8x32,
        vec_ty: E::U8,
        bcast_class: S::VecI64x4,
        bcast_ty: E::I64,
        bcast_lanes: 4,
        init_val: if op == MonoidFoldOp::BitAnd { -1 } else { 0 },
        alu,
        rounds: 2,
        lane_step: 32,
        byte_step: 32,
        tail_class: S::Scalar64,
        tail_ty: E::U64,
        main_width: 256,
        variant: FoldVariant::U8Bit { op, high_bit_only },
    };
    emit_4acc_assoc_fold(func, map, profile, plan, spec)
}

/// Lowers `AssocFold(Add, u16 -> u32/u64)` with 4x8-lane AVX2 `vpmovzxwd` +
/// `vpaddd` across 4 independent accumulators + 8-lane vector residual + `SimdHReduceSum`.
pub(super) fn lower_assoc_fold_u16_add(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    plan: &MonoidLoopPlan,
    acc_bits: u8,
) -> Option<LoweredFunction> {
    let first = plan.slice_args.first()?;
    if first.elem_ty != E::U16 {
        return None;
    }
    let (acc_class, acc_ty) = if acc_bits <= 32 {
        (S::Scalar32, E::U32)
    } else {
        (S::Scalar64, E::U64)
    };
    let spec = Fold4AccSpec {
        buf: first.buf,
        elem_ty: E::U16,
        vec_class: S::VecI32x8,
        vec_ty: E::U32,
        bcast_class: S::VecI32x8,
        bcast_ty: E::I32,
        bcast_lanes: 8,
        init_val: 0,
        alu: A::Add,
        rounds: 2,
        lane_step: 8,
        byte_step: 16,
        tail_class: acc_class,
        tail_ty: acc_ty,
        main_width: 64,
        variant: FoldVariant::U16Add {
            acc_class,
            acc_ty,
            max_vec_lim: (acc_bits > 32).then_some(65_536),
        },
    };
    emit_4acc_assoc_fold(func, map, profile, plan, spec)
}
