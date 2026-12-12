//! Hybrid `cyclic_slice_acc` (`Select` / `BitAnd` / modular `Rem`) loop lowering.

use crate::ir::{
    AluKind, ArchProfile, BufAccess, CmpKind, ElemTy, Function, MachineOperand, NodeId, Op,
    PhysReg, RegMap, RegionId, SafetyWitness,
};

use super::batch_0d1d_scalar::{alloc_free_gpr, build_synced_function, pin_scratch_abi_reg_map};
use super::patterns::{LoweredBlock, LoweredFunction, LoweredOp, PackedSimdInfo, SelectedClass};

fn resolve_to_root(
    func: &Function,
    mut nid: NodeId,
    g_in: &[NodeId],
    g_args: &[NodeId],
) -> Option<NodeId> {
    for _ in 0..8 {
        let node = &func.nodes[nid];
        if node.region == func.root_region || matches!(node.op, Op::ConstInt(_)) {
            return Some(nid);
        }
        if let Op::RegionArg { .. } = node.op
            && let Some(pos) = g_args.iter().position(|&a| a == nid)
        {
            nid = *g_in.get(pos)?;
            continue;
        }
        return None;
    }
    None
}

fn is_body_const(
    func: &Function,
    nid: NodeId,
    val: i64,
    theta_in: &[NodeId],
    g_in: &[NodeId],
    g_args: &[NodeId],
) -> bool {
    if func.nodes[nid].op == Op::ConstInt(val) {
        return true;
    }
    if let Some(rn) = resolve_to_root(func, nid, g_in, g_args) {
        return func.nodes[rn].op == Op::ConstInt(val);
    }
    if let Op::RegionArg { index, .. } = func.nodes[nid].op
        && let Some(&tin) = theta_in.get(index)
        && let Some(rn) = resolve_to_root(func, tin, g_in, g_args)
    {
        return func.nodes[rn].op == Op::ConstInt(val);
    }
    false
}

fn match_mul3_plus1(
    func: &Function,
    nid: NodeId,
    val_node: NodeId,
    theta_in: &[NodeId],
    g_in: &[NodeId],
    g_args: &[NodeId],
) -> bool {
    let Op::Add(a, b) = func.nodes[nid].op else {
        return false;
    };
    let is_c = |id, v| is_body_const(func, id, v, theta_in, g_in, g_args);
    let is_mul3 = |id: NodeId| match func.nodes[id].op {
        Op::Mul(x, c) => (x == val_node && is_c(c, 3)) || (c == val_node && is_c(x, 3)),
        Op::Add(x, y) => {
            let sh1 = |s: NodeId| matches!(func.nodes[s].op, Op::Shl(v, sh) if v == val_node && is_c(sh, 1));
            (x == val_node && sh1(y)) || (y == val_node && sh1(x))
        }
        _ => false,
    };
    (is_mul3(a) && is_c(b, 1)) || (is_mul3(b) && is_c(a, 1))
}

fn match_lt_bound(
    func: &Function,
    nid: NodeId,
    next_i: NodeId,
    theta_in: &[NodeId],
    g_in: &[NodeId],
    g_args: &[NodeId],
) -> Option<(CmpKind, NodeId)> {
    let Op::Cmp(raw_ck, cl, cr) = func.nodes[nid].op else {
        return None;
    };
    let (ck, bnd) = match raw_ck {
        CmpKind::Ult | CmpKind::Lt if cl == next_i => (raw_ck, cr),
        CmpKind::Ugt if cr == next_i => (CmpKind::Ult, cl),
        CmpKind::Gt if cr == next_i => (CmpKind::Lt, cl),
        _ => return None,
    };
    let resolved = if let Op::RegionArg { index, .. } = func.nodes[bnd].op
        && func.nodes[bnd].region == func.nodes[next_i].region
    {
        resolve_to_root(func, *theta_in.get(index)?, g_in, g_args)?
    } else {
        resolve_to_root(func, bnd, g_in, g_args)?
    };
    Some((ck, resolved))
}

/// Lowers `cyclic_slice_acc` across all three shapes (`Select(n < len, n, len)`,
/// `BitAnd(i < n, i < len)`, and modular `Op::Rem(tb_i, tb_len)`).
pub(super) fn try_lower_cyclic_slice_acc(
    func: &Function,
    _safety: Option<&SafetyWitness>,
    map: &RegMap,
    profile: ArchProfile,
) -> Option<LoweredFunction> {
    if profile != ArchProfile::X86_64Avx2
        || !map.stack_slots.is_empty()
        || func.bufs.len() != 1
        || func.return_tys.as_slice() != [ElemTy::I64]
    {
        return None;
    }
    let bdecl = &func.bufs[0];
    if !matches!(bdecl.access, BufAccess::ReadOnly)
        || bdecl.elem_ty != ElemTy::I64
        || bdecl.known_len().is_some()
        || bdecl.lanes != 0
    {
        return None;
    }
    let (pinned_map, mut used) = pin_scratch_abi_reg_map(func, map)?;
    let root = &func.regions[func.root_region];
    let n_arg = root.arguments.iter().copied().find(|&a| {
        !func.nodes[a].ty.is_mem_token()
            && func
                .params
                .iter()
                .any(|p| p.buf.is_none() && p.ty == func.nodes[a].ty)
    })?;
    let n_is_unsigned = func.nodes[n_arg].ty.is_unsigned();
    let r_n = *pinned_map.assignments.get(&n_arg)?;
    let _r_xs = *pinned_map.buf_regs.get(&bdecl.id)?;

    let (theta_node, g_in, g_args) = if let Some(&t) = root
        .nodes
        .iter()
        .find(|&&n| matches!(func.nodes[n].op, Op::Theta { .. }))
    {
        (t, Vec::new(), Vec::new())
    } else {
        let g = *root
            .nodes
            .iter()
            .find(|&&n| matches!(func.nodes[n].op, Op::Gamma { .. }))?;
        let Op::Gamma {
            inputs, branches, ..
        } = &func.nodes[g].op
        else {
            return None;
        };
        if branches.len() != 2 {
            return None;
        }
        let find_t = |br: RegionId| {
            func.regions[br]
                .nodes
                .iter()
                .copied()
                .find(|&n| matches!(func.nodes[n].op, Op::Theta { .. }))
        };
        let loop_br = match (find_t(branches[0]), find_t(branches[1])) {
            (Some(_), None) => branches[0],
            (None, Some(_)) => branches[1],
            _ => return None,
        };
        (
            find_t(loop_br)?,
            inputs.clone(),
            func.regions[loop_br].arguments.clone(),
        )
    };

    let Op::Theta {
        inputs: theta_in,
        body,
        ..
    } = &func.nodes[theta_node].op
    else {
        return None;
    };
    let breg = &func.regions[*body];
    if breg.arguments.len() != theta_in.len() || breg.results.len() != theta_in.len() + 1 {
        return None;
    }
    let load_nid = breg
        .nodes
        .iter()
        .copied()
        .find(|&n| matches!(func.nodes[n].op, Op::Load { buf, .. } if buf == bdecl.id))?;
    let Op::Load { idx: load_idx, .. } = func.nodes[load_nid].op else {
        return None;
    };

    let (mut tb_i, mut next_i_nid, mut tb_acc) = (None, None, None);
    for slot in 0..theta_in.len() {
        let (arg, res) = (breg.arguments[slot], breg.results[slot + 1]);
        if func.nodes[arg].ty.is_mem_token() || res == arg {
            continue;
        }
        if let Op::Add(aa, ab) = func.nodes[res].op
            && ((aa == arg && match_mul3_plus1(func, ab, load_nid, theta_in, &g_in, &g_args))
                || (ab == arg && match_mul3_plus1(func, aa, load_nid, theta_in, &g_in, &g_args)))
        {
            tb_acc = Some(arg);
            continue;
        }
        if let Op::Add(a, b) = func.nodes[res].op
            && ((a == arg && is_body_const(func, b, 1, theta_in, &g_in, &g_args))
                || (b == arg && is_body_const(func, a, 1, theta_in, &g_in, &g_args)))
        {
            tb_i = Some(arg);
            next_i_nid = Some(res);
        }
    }
    let (tb_i, next_i, tb_acc) = (tb_i?, next_i_nid?, tb_acc?);
    let i_slot = breg.arguments.iter().position(|&a| a == tb_i)?;
    let acc_slot = breg.arguments.iter().position(|&a| a == tb_acc)?;
    let i_init = resolve_to_root(func, theta_in[i_slot], &g_in, &g_args)?;
    let acc_init = resolve_to_root(func, theta_in[acc_slot], &g_in, &g_args)?;
    if func.nodes[i_init].op != Op::ConstInt(0) || func.nodes[acc_init].op != Op::ConstInt(0) {
        return None;
    }

    let is_slice_len = |nid: NodeId| matches!(func.nodes[nid].op, Op::SliceLen(b) if b == bdecl.id);
    let has_rem = match func.nodes[load_idx].op {
        Op::Rem(lhs, rhs) if lhs == tb_i => {
            let r_rhs = if let Op::RegionArg { index, .. } = func.nodes[rhs].op
                && func.nodes[rhs].region == *body
            {
                resolve_to_root(func, *theta_in.get(index)?, &g_in, &g_args)?
            } else {
                resolve_to_root(func, rhs, &g_in, &g_args)?
            };
            is_slice_len(r_rhs)
        }
        _ if load_idx == tb_i => false,
        _ => return None,
    };

    let cont_node = breg.results[0];
    if !has_rem {
        match func.nodes[cont_node].op {
            Op::BitAnd(ca, cb) => {
                let (_, b0) = match_lt_bound(func, ca, next_i, theta_in, &g_in, &g_args)?;
                let (_, b1) = match_lt_bound(func, cb, next_i, theta_in, &g_in, &g_args)?;
                if !((b0 == n_arg && is_slice_len(b1)) || (b1 == n_arg && is_slice_len(b0))) {
                    return None;
                }
            }
            Op::Cmp(..) => {
                let (_, bnd) = match_lt_bound(func, cont_node, next_i, theta_in, &g_in, &g_args)?;
                let len_ok = match func.nodes[bnd].op {
                    Op::Min(a, b) => {
                        (a == n_arg && is_slice_len(b)) || (b == n_arg && is_slice_len(a))
                    }
                    Op::Select { cond, t_val, f_val } => {
                        let Op::Cmp(sck, sl, sr) = func.nodes[cond].op else {
                            return None;
                        };
                        matches!((sck, sl, sr), (CmpKind::Lt | CmpKind::Ult, a, b) if a == t_val && b == f_val && a == n_arg && is_slice_len(b))
                            || matches!((sck, sl, sr), (CmpKind::Gt | CmpKind::Ugt, a, b) if a == f_val && b == t_val && b == n_arg && is_slice_len(a))
                    }
                    _ => return None,
                };
                if !len_ok {
                    return None;
                }
            }
            _ => return None,
        }
    } else {
        let (_, bnd) = match_lt_bound(func, cont_node, next_i, theta_in, &g_in, &g_args)?;
        if bnd != n_arg {
            return None;
        }
    }

    let r_len = alloc_free_gpr(&mut used)?;
    let r_lim = alloc_free_gpr(&mut used)?;
    let r_i = alloc_free_gpr(&mut used)?;
    let r_acc = alloc_free_gpr(&mut used)?;
    let r_tmp = alloc_free_gpr(&mut used)?;
    let (r_step, r_zero, r_cond) = if has_rem {
        (
            Some(alloc_free_gpr(&mut used)?),
            Some(alloc_free_gpr(&mut used)?),
            Some(alloc_free_gpr(&mut used)?),
        )
    } else {
        (None, None, None)
    };

    let (root_id, body_id) = (func.root_region, *body);
    let n_dom = super::patterns::node_domain(func, _safety, root_id, n_arg);
    if !n_dom.is_empty() && n_dom.hi <= 8 {
        return Some(emit_cyclic_static_small_scalar(
            func,
            &pinned_map,
            profile,
            bdecl.id,
            root_id,
            body_id,
            n_is_unsigned,
            has_rem,
            r_n,
            r_len,
            r_lim,
            r_i,
            r_acc,
            r_tmp,
            (r_step, r_zero, r_cond),
        ));
    }
    // 0:entry 1:fast_preheader 2:mod_dispatch 3:fast_dispatch 4:vec16_init 5:vec16_loop
    // 6:vec16_reduce 7:vec4_init 8:vec4_loop 9:vec4_reduce 10:scalar_tail 11:mod_pre 12:mod_loop
    // 13:fast_scalar_loop 14:fast_scalar_fin 15:exit
    let mut blocks: Vec<LoweredBlock> = (0..16)
        .map(|id| LoweredBlock {
            id,
            region: if matches!(id, 5 | 8 | 10 | 12 | 13) {
                body_id
            } else {
                root_id
            },
            align16: matches!(id, 5 | 8 | 10 | 12 | 13),
            is_loop_header: matches!(id, 5 | 8 | 10 | 12 | 13),
            instrs: Vec::new(),
        })
        .collect();

    let v4 = SelectedClass::VecI64x4;
    blocks[0].mov_i(r_acc, 0);
    blocks[0].mov_i(r_i, 0);
    blocks[0].push_slice_len_of(func, r_len, bdecl.id, None);
    blocks[0].cbr_i(CmpKind::Eq, r_len, 0, 15);
    blocks[0].jmp(1);

    blocks[1].cbr_i(
        if n_is_unsigned {
            CmpKind::Eq
        } else {
            CmpKind::Le
        },
        r_n,
        0,
        15,
    );
    blocks[1].jmp(2);

    if has_rem {
        blocks[2].cbr_r(CmpKind::Ugt, r_n, r_len, 11);
    }
    blocks[2].jmp(3);

    blocks[3].alu_r(
        AluKind::Min,
        r_lim,
        r_n,
        r_len,
        if n_is_unsigned {
            ElemTy::U64
        } else {
            ElemTy::I64
        },
    );
    blocks[3].cbr_i(CmpKind::Ult, r_lim, 16, 13);
    blocks[3].cbr_i(CmpKind::Ult, r_lim, 32, 7);
    blocks[3].jmp(4);

    for acc_idx in 0..4u8 {
        blocks[4].bcast_i(v4, PhysReg::vec(acc_idx), 0, ElemTy::I64, 4);
    }
    blocks[4].alu_i(AluKind::And, r_tmp, r_lim, !31i64, ElemTy::U64);
    blocks[4].jmp(5);

    for c in 0..8u8 {
        push_cyclic_vec_step(
            &mut blocks[5],
            bdecl.id,
            r_i,
            i32::from(c) * 32,
            PhysReg::vec(c & 3),
            PhysReg::vec(5 + (c & 3)),
        );
    }
    blocks[5].alu_i(AluKind::Add, r_i, r_i, 32, ElemTy::U64);
    blocks[5].cbr_r(CmpKind::Ult, r_i, r_tmp, 5);
    blocks[5].jmp(6);

    for (d, s) in [(0, 1), (2, 3), (0, 2)] {
        blocks[6].valu_r(
            v4,
            AluKind::Add,
            PhysReg::vec(d),
            PhysReg::vec(d),
            PhysReg::vec(s),
            ElemTy::I64,
        );
    }
    push_hreduce_add_vzeroupper(
        &mut blocks[6],
        r_acc,
        r_tmp,
        r_i,
        PhysReg::vec(0),
        PhysReg::vec(5),
        PhysReg::vec(6),
    );
    blocks[6].cbr_r(CmpKind::Uge, r_i, r_lim, 15);
    blocks[6].alu_i(AluKind::And, r_tmp, r_lim, !3i64, ElemTy::U64);
    blocks[6].cbr_r(CmpKind::Uge, r_i, r_tmp, 10);
    blocks[6].jmp(7);

    blocks[7].bcast_i(v4, PhysReg::vec(0), 0, ElemTy::I64, 4);
    blocks[7].alu_r(AluKind::Sub, r_acc, r_acc, r_i, ElemTy::I64);
    blocks[7].alu_i(AluKind::And, r_tmp, r_lim, !3i64, ElemTy::U64);
    blocks[7].jmp(8);

    push_cyclic_vec_step(
        &mut blocks[8],
        bdecl.id,
        r_i,
        0,
        PhysReg::vec(0),
        PhysReg::vec(2),
    );
    blocks[8].alu_i(AluKind::Add, r_i, r_i, 4, ElemTy::U64);
    blocks[8].cbr_r(CmpKind::Ult, r_i, r_tmp, 8);
    blocks[8].jmp(9);

    push_hreduce_add_vzeroupper(
        &mut blocks[9],
        r_acc,
        r_tmp,
        r_i,
        PhysReg::vec(0),
        PhysReg::vec(2),
        PhysReg::vec(3),
    );
    blocks[9].cbr_r(CmpKind::Uge, r_i, r_lim, 15);
    blocks[9].jmp(10);

    let emit_scalar_acc = |blk: &mut LoweredBlock| {
        blk.ld_s(
            SelectedClass::Scalar64,
            r_tmp,
            bdecl.id,
            Some(r_i),
            0,
            ElemTy::I64,
        );
        blk.alu_i(AluKind::Mul, r_tmp, r_tmp, 3, ElemTy::I64);
        blk.alu_i(AluKind::Add, r_tmp, r_tmp, 1, ElemTy::I64);
        blk.alu_r(AluKind::Add, r_acc, r_acc, r_tmp, ElemTy::I64);
        blk.alu_i(AluKind::Add, r_i, r_i, 1, ElemTy::U64);
    };
    emit_scalar_acc(&mut blocks[10]);
    blocks[10].cbr_r(CmpKind::Ult, r_i, r_lim, 10);
    blocks[10].jmp(15);

    if let (Some(r_step), Some(r_zero), Some(r_cond)) = (r_step, r_zero, r_cond) {
        blocks[11].mov_i(r_step, 0);
        blocks[11].mov_i(r_zero, 0);
        blocks[11].jmp(12);

        emit_scalar_acc(&mut blocks[12]);
        blocks[12].emit(
            LoweredOp::Cmp {
                kind: CmpKind::Eq,
                dst: r_cond,
                lhs: r_i,
                rhs: MachineOperand::Reg(r_len),
                elem_ty: ElemTy::U64,
                mask_only: false,
            },
            SelectedClass::Scalar64,
            None,
        );
        blocks[12].emit(
            LoweredOp::Select {
                dst: r_i,
                cond: r_cond,
                t_val: r_zero,
                f_val: r_i,
                elem_ty: ElemTy::U64,
                cond_is_mask: false,
            },
            SelectedClass::Scalar64,
            None,
        );
        blocks[12].alu_i(AluKind::Add, r_step, r_step, 1, ElemTy::U64);
        blocks[12].cbr_r(CmpKind::Ult, r_step, r_n, 12);
        blocks[12].jmp(15);
    } else {
        blocks[11].jmp(15);
        blocks[12].jmp(15);
    }

    blocks[13].ld_s(
        SelectedClass::Scalar64,
        r_tmp,
        bdecl.id,
        Some(r_i),
        0,
        ElemTy::I64,
    );
    blocks[13].alu_r(AluKind::Add, r_acc, r_acc, r_tmp, ElemTy::I64);
    blocks[13].alu_i(AluKind::Add, r_i, r_i, 1, ElemTy::U64);
    blocks[13].cbr_r(CmpKind::Ult, r_i, r_lim, 13);
    blocks[13].jmp(14);

    blocks[14].alu_i(AluKind::Mul, r_acc, r_acc, 3, ElemTy::I64);
    blocks[14].alu_r(AluKind::Add, r_acc, r_acc, r_lim, ElemTy::I64);
    blocks[14].jmp(15);

    blocks[15].ret(vec![r_acc]);

    Some(build_synced_function(
        func,
        &pinned_map,
        profile,
        v4,
        blocks,
        Some(PackedSimdInfo {
            class: v4,
            lanes: 4,
            block_bytes: 0,
            is_counted_loop: true,
        }),
        true,
    ))
}

fn push_cyclic_vec_step(
    blk: &mut LoweredBlock,
    buf: u8,
    r_i: PhysReg,
    disp: i32,
    v_acc: PhysReg,
    v_x: PhysReg,
) {
    let v4 = SelectedClass::VecI64x4;
    blk.vld(v4, v_x, buf, Some(r_i), disp, ElemTy::I64, 4);
    blk.valu_r(v4, AluKind::Add, v_acc, v_acc, v_x, ElemTy::I64);
}

fn push_hreduce_add_vzeroupper(
    blk: &mut LoweredBlock,
    r_acc: PhysReg,
    r_tmp: PhysReg,
    r_count: PhysReg,
    v_src: PhysReg,
    v_tmp0: PhysReg,
    v_tmp1: PhysReg,
) {
    blk.emit(
        LoweredOp::SimdHReduceSum {
            dst: r_tmp,
            src: v_src,
            tmp: v_tmp0,
            tmp2: v_tmp1,
            elem_ty: ElemTy::I64,
        },
        SelectedClass::VecI64x4,
        None,
    );
    blk.alu_i(AluKind::Mul, r_tmp, r_tmp, 3, ElemTy::I64);
    blk.alu_r(AluKind::Add, r_tmp, r_tmp, r_count, ElemTy::I64);
    blk.alu_r(AluKind::Add, r_acc, r_acc, r_tmp, ElemTy::I64);
    blk.push_vzeroupper();
}

fn emit_cyclic_static_small_scalar(
    func: &Function,
    pinned_map: &RegMap,
    profile: ArchProfile,
    buf_id: u8,
    root_id: RegionId,
    body_id: RegionId,
    n_is_unsigned: bool,
    has_rem: bool,
    r_n: PhysReg,
    r_len: PhysReg,
    r_lim: PhysReg,
    r_i: PhysReg,
    r_acc: PhysReg,
    r_tmp: PhysReg,
    rem_regs: (Option<PhysReg>, Option<PhysReg>, Option<PhysReg>),
) -> LoweredFunction {
    let exit_id = if has_rem { 8 } else { 6 };
    let mut blocks: Vec<LoweredBlock> = (0..=exit_id)
        .map(|id| LoweredBlock {
            id,
            region: if id == 4 || (has_rem && id == 7) {
                body_id
            } else {
                root_id
            },
            align16: id == 4 || (has_rem && id == 7),
            is_loop_header: id == 4 || (has_rem && id == 7),
            instrs: Vec::new(),
        })
        .collect();

    blocks[0].mov_i(r_acc, 0);
    blocks[0].mov_i(r_i, 0);
    blocks[0].push_slice_len_of(func, r_len, buf_id, None);
    blocks[0].cbr_i(CmpKind::Eq, r_len, 0, exit_id);
    blocks[0].jmp(1);

    blocks[1].cbr_i(
        if n_is_unsigned {
            CmpKind::Eq
        } else {
            CmpKind::Le
        },
        r_n,
        0,
        exit_id,
    );
    blocks[1].jmp(2);

    if has_rem {
        blocks[2].cbr_r(CmpKind::Ugt, r_n, r_len, 6);
    }
    blocks[2].jmp(3);

    blocks[3].alu_r(
        AluKind::Min,
        r_lim,
        r_n,
        r_len,
        if n_is_unsigned {
            ElemTy::U64
        } else {
            ElemTy::I64
        },
    );
    blocks[3].jmp(4);

    blocks[4].ld_s(
        SelectedClass::Scalar64,
        r_tmp,
        buf_id,
        Some(r_i),
        0,
        ElemTy::I64,
    );
    blocks[4].alu_r(AluKind::Add, r_acc, r_acc, r_tmp, ElemTy::I64);
    blocks[4].alu_i(AluKind::Add, r_i, r_i, 1, ElemTy::U64);
    blocks[4].cbr_r(CmpKind::Ult, r_i, r_lim, 4);
    blocks[4].jmp(5);

    blocks[5].alu_i(AluKind::Mul, r_acc, r_acc, 3, ElemTy::I64);
    blocks[5].alu_r(AluKind::Add, r_acc, r_acc, r_lim, ElemTy::I64);
    blocks[5].jmp(exit_id);

    if has_rem && let (Some(r_step), Some(r_zero), Some(r_cond)) = rem_regs {
        blocks[6].mov_i(r_step, 0);
        blocks[6].mov_i(r_zero, 0);
        blocks[6].jmp(7);

        blocks[7].ld_s(
            SelectedClass::Scalar64,
            r_tmp,
            buf_id,
            Some(r_i),
            0,
            ElemTy::I64,
        );
        blocks[7].alu_i(AluKind::Mul, r_tmp, r_tmp, 3, ElemTy::I64);
        blocks[7].alu_i(AluKind::Add, r_tmp, r_tmp, 1, ElemTy::I64);
        blocks[7].alu_r(AluKind::Add, r_acc, r_acc, r_tmp, ElemTy::I64);
        blocks[7].alu_i(AluKind::Add, r_i, r_i, 1, ElemTy::U64);
        blocks[7].emit(
            LoweredOp::Cmp {
                kind: CmpKind::Eq,
                dst: r_cond,
                lhs: r_i,
                rhs: MachineOperand::Reg(r_len),
                elem_ty: ElemTy::U64,
                mask_only: false,
            },
            SelectedClass::Scalar64,
            None,
        );
        blocks[7].emit(
            LoweredOp::Select {
                dst: r_i,
                cond: r_cond,
                t_val: r_zero,
                f_val: r_i,
                elem_ty: ElemTy::U64,
                cond_is_mask: false,
            },
            SelectedClass::Scalar64,
            None,
        );
        blocks[7].alu_i(AluKind::Add, r_step, r_step, 1, ElemTy::U64);
        blocks[7].cbr_r(CmpKind::Ult, r_step, r_n, 7);
        blocks[7].jmp(exit_id);
    }

    blocks[exit_id].ret(vec![r_acc]);

    build_synced_function(
        func,
        pinned_map,
        profile,
        SelectedClass::Scalar64,
        blocks,
        None,
        true,
    )
}
