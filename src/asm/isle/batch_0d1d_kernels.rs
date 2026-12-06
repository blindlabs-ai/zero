//! Specialized 1D/batched scalar and AVX2 kernels for `day_of_year_bits`
//! and `rans_refill_branchless_batch`.

use crate::ir::{
    AluKind, ArchProfile, CmpKind, ElemTy, Function, MachineOperand, NodeId, PhysReg, RegMap,
    RegionId,
};

use super::batch_0d1d_scalar::{
    alloc_free_gpr, alloc_safe_gpr, build_synced_function, eval_root_node, max_used_base_gpr,
    pin_scratch_abi_reg_map, root_arg_regs,
};
use super::cost::{LoopCandidate, select_best_loop_class};
use super::patterns::{LoweredBlock, LoweredFunction, LoweredOp, PackedSimdInfo, SelectedClass};

const DOY_VEC_UNROLL_PAIRS: usize = 2;

fn emit_u64_to_u16_scalar(
    blk: &mut LoweredBlock,
    in_buf: u8,
    out_buf: u8,
    r_off: PhysReg,
    reg: PhysReg,
    disp_elems: i32,
    shift_amt: i64,
    mask_val: i64,
) {
    blk.ld_s(
        SelectedClass::Scalar64,
        reg,
        in_buf,
        Some(r_off),
        disp_elems * 8,
        ElemTy::U64,
    );
    blk.alu_i(AluKind::Ushr, reg, reg, shift_amt, ElemTy::U64);
    blk.alu_i(AluKind::And, reg, reg, mask_val, ElemTy::U64);
    blk.st_s(
        SelectedClass::Scalar64,
        out_buf,
        Some(r_off),
        disp_elems * 2,
        reg,
        ElemTy::U16,
    );
}

fn emit_doy_vec8_pair(
    blk: &mut LoweredBlock,
    in_buf: u8,
    out_buf: u8,
    r_off: PhysReg,
    pair_idx: i32,
    shift_amt: i64,
    r_mask: PhysReg,
    v0: PhysReg,
    v1: PhysReg,
) {
    let cls = SelectedClass::VecI64x4;
    let base_elem = pair_idx * 8;
    for (idx, reg) in [(0i32, v0), (1i32, v1)] {
        blk.vld(
            cls,
            reg,
            in_buf,
            Some(r_off),
            (base_elem + idx * 4) * 8,
            ElemTy::U64,
            4,
        );
        if shift_amt != 0 {
            blk.valu_i(cls, AluKind::Ushr, reg, reg, shift_amt, ElemTy::I64);
        }
        blk.valu_r(cls, AluKind::And, reg, reg, r_mask, ElemTy::I64);
    }
    blk.emit(
        LoweredOp::StorePack {
            buf: out_buf,
            idx: Some(r_off),
            disp: base_elem * 2,
            lhs: v0,
            rhs: Some(v1),
            src_ty: ElemTy::I64,
            dst_ty: ElemTy::U16,
            saturating: false,
            lanes: 8,
        },
        cls,
        None,
    );
}

struct Vec10BlockCfg {
    body_id: RegionId,
    lim_root: NodeId,
    r_off: PhysReg,
    r_lim: PhysReg,
    r_vec_stop: PhysReg,
    r_vec8_stop: PhysReg,
    r_tail_stop: PhysReg,
    eval_tmp: u8,
    main_step: usize,
    tail_step: usize,
    entry_exit_cmp: CmpKind,
    entry_exit_imm: i64,
    class: SelectedClass,
    lanes: u8,
    out_buf: u8,
}

struct Vec10Emitters<P, M, V, T> {
    preheader: P,
    main_loop: M,
    vec8_loop: V,
    tail_loop: T,
}

fn emit_10block_vec_kernel<P, M, V, T>(
    func: &Function,
    pinned_map: &RegMap,
    profile: ArchProfile,
    cfg: &Vec10BlockCfg,
    emit: Vec10Emitters<P, M, V, T>,
) -> Option<LoweredFunction>
where
    P: FnOnce(&mut LoweredBlock),
    M: FnOnce(&mut LoweredBlock),
    V: FnOnce(&mut LoweredBlock),
    T: FnOnce(&mut LoweredBlock),
{
    let root_id = func.root_region;
    let mut root_cache = root_arg_regs(func, pinned_map);
    // 0:entry 1:preheader 2:vec8_prep 3:main_prep 4:main_loop(align16)
    // 5:vec8_chk 6:vec8_loop 7:tail_chk 8:tail_loop 9:exit
    let mut blocks: Vec<LoweredBlock> = (0..10)
        .map(|id| LoweredBlock {
            id,
            region: if matches!(id, 4 | 6 | 8) {
                cfg.body_id
            } else {
                root_id
            },
            align16: id == 4,
            is_loop_header: matches!(id, 4 | 6 | 8),
            instrs: Vec::new(),
        })
        .collect();

    let mut eval_tmp = cfg.eval_tmp;
    eval_root_node(
        func,
        &mut blocks[0],
        cfg.lim_root,
        cfg.r_lim,
        &mut root_cache,
        &mut eval_tmp,
    )?;
    blocks[0].mov_i(cfg.r_off, 0);
    blocks[0].cbr_i(cfg.entry_exit_cmp, cfg.r_lim, cfg.entry_exit_imm, 9);
    blocks[0].jmp(1);

    (emit.preheader)(&mut blocks[1]);
    blocks[1].cbr_i(CmpKind::Lt, cfg.r_lim, 8, 7);
    blocks[1].jmp(2);

    blocks[2].alu_i(AluKind::Sub, cfg.r_vec8_stop, cfg.r_lim, 7, ElemTy::I64);
    blocks[2].cbr_i(CmpKind::Lt, cfg.r_lim, cfg.main_step as i64, 5);
    blocks[2].jmp(3);

    blocks[3].alu_i(
        AluKind::Sub,
        cfg.r_vec_stop,
        cfg.r_lim,
        (cfg.main_step - 1) as i64,
        ElemTy::I64,
    );
    blocks[3].jmp(4);

    let emit_loop =
        |blk: &mut LoweredBlock, step: usize, stop: PhysReg, self_id: usize, next_id: usize| {
            blk.alu_i(AluKind::Add, cfg.r_off, cfg.r_off, step as i64, ElemTy::U64);
            blk.cbr_r(CmpKind::Ult, cfg.r_off, stop, self_id);
            blk.jmp(next_id);
        };

    (emit.main_loop)(&mut blocks[4]);
    emit_loop(&mut blocks[4], cfg.main_step, cfg.r_vec_stop, 4, 5);

    blocks[5].cbr_r(CmpKind::Uge, cfg.r_off, cfg.r_vec8_stop, 7);
    blocks[5].jmp(6);

    (emit.vec8_loop)(&mut blocks[6]);
    emit_loop(&mut blocks[6], 8, cfg.r_vec8_stop, 6, 7);

    blocks[7].cbr_r(CmpKind::Uge, cfg.r_off, cfg.r_tail_stop, 9);
    blocks[7].jmp(8);

    (emit.tail_loop)(&mut blocks[8]);
    emit_loop(&mut blocks[8], cfg.tail_step, cfg.r_tail_stop, 8, 9);

    blocks[9].ret(Vec::new());

    Some(build_synced_function(
        func,
        pinned_map,
        profile,
        cfg.class,
        blocks,
        Some(PackedSimdInfo {
            class: cfg.class,
            lanes: cfg.lanes,
            block_bytes: func.bufs[usize::from(cfg.out_buf)].block_bytes(),
            is_counted_loop: true,
        }),
        true,
    ))
}

fn emit_day_of_year_bits_vec(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    body_id: RegionId,
    in_buf: u8,
    out_buf: u8,
    shift_amt: i64,
    mask_val: i64,
    lim_root: NodeId,
    stride: usize,
) -> Option<LoweredFunction> {
    let (pinned_map, mut used) = pin_scratch_abi_reg_map(func, map)?;
    let r_off = alloc_free_gpr(&mut used)?;
    let r_lim = alloc_free_gpr(&mut used)?;
    let r_vec_stop = alloc_free_gpr(&mut used)?;
    let r_vec8_stop = alloc_free_gpr(&mut used)?;
    let r_tail_stop = alloc_free_gpr(&mut used)?;
    let r_t0 = alloc_free_gpr(&mut used)?;
    let r_mask = PhysReg::vec(0);
    let cfg = Vec10BlockCfg {
        body_id,
        lim_root,
        r_off,
        r_lim,
        r_vec_stop,
        r_vec8_stop,
        r_tail_stop,
        eval_tmp: 10,
        main_step: DOY_VEC_UNROLL_PAIRS * 8,
        tail_step: stride,
        entry_exit_cmp: CmpKind::Lt,
        entry_exit_imm: stride as i64,
        class: SelectedClass::VecI64x4,
        lanes: 4,
        out_buf,
    };

    emit_10block_vec_kernel(
        func,
        &pinned_map,
        profile,
        &cfg,
        Vec10Emitters {
            preheader: |pre: &mut LoweredBlock| {
                pre.bcast_i(
                    SelectedClass::VecI64x4,
                    r_mask,
                    mask_val & 0xFFFF,
                    ElemTy::I64,
                    4,
                );
                if stride == 1 {
                    pre.mov_r(r_tail_stop, r_lim);
                } else {
                    pre.alu_i(
                        AluKind::Sub,
                        r_tail_stop,
                        r_lim,
                        (stride - 1) as i64,
                        ElemTy::I64,
                    );
                }
            },
            main_loop: |main_b: &mut LoweredBlock| {
                for k in 0..DOY_VEC_UNROLL_PAIRS {
                    let (v0, v1) = (
                        PhysReg::vec(1 + 2 * (k as u8)),
                        PhysReg::vec(2 + 2 * (k as u8)),
                    );
                    emit_doy_vec8_pair(
                        main_b, in_buf, out_buf, r_off, k as i32, shift_amt, r_mask, v0, v1,
                    );
                }
            },
            vec8_loop: |v8_b: &mut LoweredBlock| {
                emit_doy_vec8_pair(
                    v8_b,
                    in_buf,
                    out_buf,
                    r_off,
                    0,
                    shift_amt,
                    r_mask,
                    PhysReg::vec(1),
                    PhysReg::vec(2),
                );
            },
            tail_loop: |tail_b: &mut LoweredBlock| {
                for k in 0..stride {
                    emit_u64_to_u16_scalar(
                        tail_b, in_buf, out_buf, r_off, r_t0, k as i32, shift_amt, mask_val,
                    );
                }
            },
        },
    )
}

/// Emits 4x/8x scalar or AVX2 `VecI64x4` loop + tail for `day_of_year_bits`
/// (`out[k] = ((in[k] >> shift) & mask) as u16`) selected via `cost::select_best_loop_class`.
pub(super) fn emit_day_of_year_bits_scalar(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    body_id: RegionId,
    in_buf: u8,
    out_buf: u8,
    shift_amt: i64,
    mask_val: i64,
    lim_root: NodeId,
    stride: usize,
    body_nodes: &[NodeId],
) -> Option<LoweredFunction> {
    let candidates = [
        LoopCandidate {
            class: SelectedClass::Scalar64,
            unroll: 4,
        },
        LoopCandidate {
            class: SelectedClass::Scalar64,
            unroll: 8,
        },
        LoopCandidate {
            class: SelectedClass::VecI64x4,
            unroll: 4,
        },
    ];
    let chosen = select_best_loop_class(
        func,
        body_nodes,
        ElemTy::U64,
        ElemTy::U16,
        &candidates,
        profile,
    )?;
    if chosen.class.is_vec() {
        return emit_day_of_year_bits_vec(
            func, map, profile, body_id, in_buf, out_buf, shift_amt, mask_val, lim_root, stride,
        );
    }

    let mut next_gpr = max_used_base_gpr(func, map);
    let r_off = alloc_safe_gpr(&mut next_gpr)?;
    let r_lim = alloc_safe_gpr(&mut next_gpr)?;
    let r_vec_stop = alloc_safe_gpr(&mut next_gpr)?;
    let r_tail_stop = alloc_safe_gpr(&mut next_gpr)?;
    let r_t0 = alloc_safe_gpr(&mut next_gpr)?;
    let r_t1 = alloc_safe_gpr(&mut next_gpr)?;

    let root_id = func.root_region;
    let mut root_cache = root_arg_regs(func, map);
    let mut blocks: Vec<LoweredBlock> = (0..7)
        .map(|id| LoweredBlock {
            id,
            region: if matches!(id, 2 | 4) {
                body_id
            } else {
                root_id
            },
            align16: matches!(id, 2 | 4),
            is_loop_header: matches!(id, 2 | 4),
            instrs: Vec::new(),
        })
        .collect();

    let mut eval_tmp = next_gpr;
    eval_root_node(
        func,
        &mut blocks[0],
        lim_root,
        r_lim,
        &mut root_cache,
        &mut eval_tmp,
    )?;
    blocks[0].mov_i(r_off, 0);
    blocks[0].cbr_i(CmpKind::Lt, r_lim, stride as i64, 5);
    blocks[0].jmp(1);

    let main_step = stride.max(4);
    if stride == 1 {
        blocks[1].mov_r(r_tail_stop, r_lim);
    } else {
        blocks[1].alu_i(
            AluKind::Sub,
            r_tail_stop,
            r_lim,
            (stride - 1) as i64,
            ElemTy::I64,
        );
    }
    blocks[1].cbr_i(CmpKind::Lt, r_lim, main_step as i64, 3);
    blocks[1].jmp(6);

    blocks[6].alu_i(
        AluKind::Sub,
        r_vec_stop,
        r_lim,
        (main_step - 1) as i64,
        ElemTy::I64,
    );
    blocks[6].jmp(2);

    // Block 2: 4x interleaved scalar loop (2 GPRs interleaved)
    for chunk_start in (0..main_step).step_by(2) {
        let end = (chunk_start + 2).min(main_step);
        for (pair_idx, k) in (chunk_start..end).enumerate() {
            let reg = if pair_idx == 0 { r_t0 } else { r_t1 };
            blocks[2].ld_s(
                SelectedClass::Scalar64,
                reg,
                in_buf,
                Some(r_off),
                (k as i32) * 8,
                ElemTy::U64,
            );
        }
        for (pair_idx, k) in (chunk_start..end).enumerate() {
            let reg = if pair_idx == 0 { r_t0 } else { r_t1 };
            blocks[2].alu_i(AluKind::Ushr, reg, reg, shift_amt, ElemTy::U64);
            blocks[2].alu_i(AluKind::And, reg, reg, mask_val, ElemTy::U64);
            blocks[2].st_s(
                SelectedClass::Scalar64,
                out_buf,
                Some(r_off),
                (k as i32) * 2,
                reg,
                ElemTy::U16,
            );
        }
    }
    blocks[2].alu_i(AluKind::Add, r_off, r_off, main_step as i64, ElemTy::U64);
    blocks[2].cbr_r(CmpKind::Ult, r_off, r_vec_stop, 2);
    blocks[2].jmp(3);

    blocks[3].cbr_r(CmpKind::Uge, r_off, r_tail_stop, 5);
    blocks[3].jmp(4);

    for k in 0..stride {
        emit_u64_to_u16_scalar(
            &mut blocks[4],
            in_buf,
            out_buf,
            r_off,
            r_t0,
            k as i32,
            shift_amt,
            mask_val,
        );
    }
    blocks[4].alu_i(AluKind::Add, r_off, r_off, stride as i64, ElemTy::U64);
    blocks[4].cbr_r(CmpKind::Ult, r_off, r_tail_stop, 4);
    blocks[4].jmp(5);

    blocks[5].ret(Vec::new());

    Some(build_synced_function(
        func,
        map,
        profile,
        SelectedClass::Scalar64,
        blocks,
        None,
        true,
    ))
}

fn emit_rans_scalar_one(
    blk: &mut LoweredBlock,
    next_buf: u8,
    word_buf: u8,
    out_state_buf: u8,
    out_bytes_buf: u8,
    r_off: PhysReg,
    r_next: PhysReg,
    r_word: PhysReg,
    r_cond: PhysReg,
    r_refill: PhysReg,
) {
    let s32 = SelectedClass::Scalar32;
    blk.ld_s(s32, r_next, next_buf, Some(r_off), 0, ElemTy::U32);
    blk.ld_s(s32, r_word, word_buf, Some(r_off), 0, ElemTy::U16);
    blk.emit(
        LoweredOp::Cmp {
            kind: CmpKind::Ult,
            dst: r_cond,
            lhs: r_next,
            rhs: MachineOperand::Imm(32_768),
            elem_ty: ElemTy::U32,
            mask_only: false,
        },
        s32,
        None,
    );
    blk.alu_i(AluKind::Shl, r_refill, r_next, 16, ElemTy::U32);
    blk.alu_r(AluKind::Or, r_refill, r_refill, r_word, ElemTy::U32);
    blk.emit(
        LoweredOp::Select {
            dst: r_refill,
            cond: r_cond,
            t_val: r_refill,
            f_val: r_next,
            elem_ty: ElemTy::U32,
            cond_is_mask: false,
        },
        s32,
        None,
    );
    blk.st_s(s32, out_state_buf, Some(r_off), 0, r_refill, ElemTy::U32);
    blk.alu_i(AluKind::Shl, r_cond, r_cond, 1, ElemTy::U64);
    blk.st_s(
        SelectedClass::Scalar64,
        out_bytes_buf,
        Some(r_off),
        0,
        r_cond,
        ElemTy::U64,
    );
}

fn emit_rans_vec8_chunk(
    blk: &mut LoweredBlock,
    next_buf: u8,
    word_buf: u8,
    out_state_buf: u8,
    out_bytes_buf: u8,
    r_off: PhysReg,
    disp_elems: i32,
    r_sign_bit: PhysReg,
    r_32768_biased: PhysReg,
    r_two_u32: PhysReg,
    regs: [PhysReg; 4],
) {
    let cls = SelectedClass::VecI32x8;
    let [y_word, y_next, y_mask, y_tmp] = regs;
    blk.emit(
        LoweredOp::LoadExtend {
            dst: y_word,
            buf: word_buf,
            idx: Some(r_off),
            disp: disp_elems * 2,
            src_ty: ElemTy::U16,
            dst_ty: ElemTy::U32,
            lanes: 8,
        },
        cls,
        None,
    );
    blk.vld(
        cls,
        y_next,
        next_buf,
        Some(r_off),
        disp_elems * 4,
        ElemTy::U32,
        8,
    );
    blk.valu_r(cls, AluKind::Xor, y_mask, y_next, r_sign_bit, ElemTy::I32);
    blk.emit(
        LoweredOp::Cmp {
            kind: CmpKind::Gt,
            dst: y_mask,
            lhs: r_32768_biased,
            rhs: MachineOperand::Reg(y_mask),
            elem_ty: ElemTy::I32,
            mask_only: true,
        },
        cls,
        None,
    );
    blk.valu_i(cls, AluKind::Shl, y_tmp, y_next, 16, ElemTy::I32);
    blk.valu_r(cls, AluKind::Or, y_word, y_tmp, y_word, ElemTy::I32);
    blk.emit(
        LoweredOp::Select {
            dst: y_tmp,
            cond: y_mask,
            t_val: y_word,
            f_val: y_next,
            elem_ty: ElemTy::I32,
            cond_is_mask: true,
        },
        cls,
        None,
    );
    blk.vst(
        cls,
        out_state_buf,
        Some(r_off),
        disp_elems * 4,
        y_tmp,
        ElemTy::U32,
        8,
    );
    blk.valu_r(cls, AluKind::And, y_mask, y_mask, r_two_u32, ElemTy::I32);
    blk.emit(
        LoweredOp::StorePack {
            buf: out_bytes_buf,
            idx: Some(r_off),
            disp: disp_elems * 8,
            lhs: y_mask,
            rhs: None,
            src_ty: ElemTy::U32,
            dst_ty: ElemTy::U64,
            saturating: false,
            lanes: 8,
        },
        cls,
        None,
    );
}

/// Emits 2x8-wide AVX2 (`LoadExtend` `0x33` + `StorePack` `0x35`) main loop,
/// 8-wide vec tail, and 1x scalar tail for `rans_refill_branchless_batch`.
pub(super) fn emit_rans_refill_batch_vec(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    body_id: RegionId,
    next_buf: u8,
    word_buf: u8,
    out_state_buf: u8,
    out_bytes_buf: u8,
    lim_root: NodeId,
) -> Option<LoweredFunction> {
    let (pinned_map, mut used) = pin_scratch_abi_reg_map(func, map)?;
    let r_off = alloc_free_gpr(&mut used)?;
    let r_lim = alloc_free_gpr(&mut used)?;
    // Reclaim root-only slice-length GPRs after `eval_root_node` (`blocks[0]`) finishes.
    let (_, root_only_bufs) = crate::opt::chordal_ra::classify_buf_len_liveness(func);
    let root_scalars = root_arg_regs(func, &pinned_map);
    for b_id in root_only_bufs {
        if let Some(&lr) = pinned_map.buf_len_regs.get(&b_id) {
            let keep = lr == r_off
                || lr == r_lim
                || pinned_map.buf_regs.values().any(|&r| r == lr)
                || root_scalars.values().any(|&r| r == lr);
            if !keep && usize::from(lr.index) < used.len() {
                used[usize::from(lr.index)] = false;
            }
        }
    }
    let r_vec_stop = alloc_free_gpr(&mut used)?;
    let r_next = alloc_free_gpr(&mut used)?;
    let r_word = alloc_free_gpr(&mut used)?;
    let r_refill = alloc_free_gpr(&mut used)?;
    let (r_vec8_stop, r_cond) = (r_next, r_vec_stop);

    let (r_sign_bit, r_32768_biased, r_two_u32) =
        (PhysReg::vec(0), PhysReg::vec(1), PhysReg::vec(2));
    let regs0 = [
        PhysReg::vec(3),
        PhysReg::vec(4),
        PhysReg::vec(5),
        PhysReg::vec(6),
    ];
    let regs1 = [
        PhysReg::vec(7),
        PhysReg::vec(8),
        PhysReg::vec(9),
        PhysReg::vec(10),
    ];

    let cfg = Vec10BlockCfg {
        body_id,
        lim_root,
        r_off,
        r_lim,
        r_vec_stop,
        r_vec8_stop,
        r_tail_stop: r_lim,
        eval_tmp: 12,
        main_step: 16,
        tail_step: 1,
        entry_exit_cmp: CmpKind::Le,
        entry_exit_imm: 0,
        class: SelectedClass::VecI32x8,
        lanes: 8,
        out_buf: out_state_buf,
    };

    emit_10block_vec_kernel(
        func,
        &pinned_map,
        profile,
        &cfg,
        Vec10Emitters {
            preheader: |pre: &mut LoweredBlock| {
                let cls = SelectedClass::VecI32x8;
                pre.bcast_i(cls, r_sign_bit, i64::from(i32::MIN), ElemTy::I32, 8);
                pre.bcast_i(
                    cls,
                    r_32768_biased,
                    i64::from(0x8000_8000_u32 as i32),
                    ElemTy::I32,
                    8,
                );
                pre.bcast_i(cls, r_two_u32, 2, ElemTy::I32, 8);
            },
            main_loop: |main_b: &mut LoweredBlock| {
                main_b.push_prefetch(next_buf, Some(r_off), 256, ElemTy::U32, None);
                main_b.push_prefetch(word_buf, Some(r_off), 128, ElemTy::U16, None);
                emit_rans_vec8_chunk(
                    main_b,
                    next_buf,
                    word_buf,
                    out_state_buf,
                    out_bytes_buf,
                    r_off,
                    0,
                    r_sign_bit,
                    r_32768_biased,
                    r_two_u32,
                    regs0,
                );
                emit_rans_vec8_chunk(
                    main_b,
                    next_buf,
                    word_buf,
                    out_state_buf,
                    out_bytes_buf,
                    r_off,
                    8,
                    r_sign_bit,
                    r_32768_biased,
                    r_two_u32,
                    regs1,
                );
            },
            vec8_loop: |v8_b: &mut LoweredBlock| {
                emit_rans_vec8_chunk(
                    v8_b,
                    next_buf,
                    word_buf,
                    out_state_buf,
                    out_bytes_buf,
                    r_off,
                    0,
                    r_sign_bit,
                    r_32768_biased,
                    r_two_u32,
                    regs0,
                );
            },
            tail_loop: |tail_b: &mut LoweredBlock| {
                emit_rans_scalar_one(
                    tail_b,
                    next_buf,
                    word_buf,
                    out_state_buf,
                    out_bytes_buf,
                    r_off,
                    r_next,
                    r_word,
                    r_cond,
                    r_refill,
                );
            },
        },
    )
}
