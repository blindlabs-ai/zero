//! Panel drivers and `B` packing for the `MR=4 x NR=24` SGEMM kernel.

use crate::ir::{AluKind, CmpKind, MachineOperand, PhysReg};

use super::super::sgemm_common::{SCRATCH_BUF, SgemmCore};
use super::super::sgemm_detect::DimRef;

/// Packs `B[kk..kk+k_len, j..j+nrv*8]` into `[rsp + pack_off ..)`.
pub(super) fn emit_pack_b(
    core: &mut SgemmCore<'_>,
    nrv: u8,
    use_k8: bool,
    reset_po: bool,
    entry_blk: usize,
    done_blk: usize,
) -> Option<()> {
    let k_body = core.spec.k_body;
    let n_op = core.dim_op(core.spec.n_dim)?;
    let k_op = core.dim_op(core.spec.k_dim)?;
    let b_nt = core.spec.b_transposed;
    let (b_buf, b_node) = (core.spec.b_buf, core.spec.b_load_node);
    let (r_j, r_kk, r_k, r_po, r_b, r_tmp) = (
        core.r_j,
        core.r_kk,
        core.r_k,
        core.r_pack_off,
        core.r_a0,
        core.r_tmp,
    );
    let nr_cols = usize::from(nrv) * 8;
    let row_bytes = i32::from(nrv) * 32;
    let k8_bytes = i64::from(row_bytes) * 8;
    let p_bytes = core
        .panel_limit_override
        .unwrap_or(core.kc_limit * i64::from(row_bytes));
    let (pk8_lim, pk1_lim) = (p_bytes - k8_bytes + 1, p_bytes - i64::from(row_bytes) + 1);
    let cn_stride = if b_nt {
        None
    } else {
        core.const_n_stride(8, nrv)
    };
    let skip_k1 = use_k8 && core.is_k8_exact();
    let fast_k8 = if use_k8 {
        core.const_k8_pack_limit(nrv)
    } else {
        None
    };
    let fast_k1 = if !use_k8 {
        core.const_k1_pack_limit(nrv)
    } else {
        None
    };

    if fast_k8.is_none() && fast_k1.is_none() {
        core.emit_k_len(entry_blk)?;
    }
    if reset_po {
        core.alu_r(entry_blk, AluKind::Xor, r_po, r_po, r_po);
    }
    if b_nt {
        core.alu(entry_blk, AluKind::Mul, r_b, r_j, k_op);
        core.alu_r(entry_blk, AluKind::Add, r_b, r_b, r_kk);
    } else {
        core.alu(entry_blk, AluKind::Mul, r_b, r_kk, n_op);
        core.alu_r(entry_blk, AluKind::Add, r_b, r_b, r_j);
    }
    core.prefetch(entry_blk, (b_buf, Some(r_b), 0), b_node);

    let copy_row = |c: &mut SgemmCore<'_>, blk: usize, b_disp: i32, s_disp: i32| {
        for cv in 0..nrv {
            let (vr, off) = (PhysReg::vec(12 + cv), i32::from(cv) * 32);
            c.f32_ld(blk, vr, (b_buf, r_b, b_disp + off), 8, b_node);
        }
        for cv in 0..nrv {
            let (vr, off) = (PhysReg::vec(12 + cv), i32::from(cv) * 32);
            c.f32_st(blk, (SCRATCH_BUF, r_po, s_disp + off), vr, 8, b_node);
        }
    };

    let emit_k1 = |c: &mut SgemmCore<'_>, blk: usize, dec_k: bool| {
        if b_nt {
            c.mov(blk, r_tmp, MachineOperand::Reg(r_b));
            let v0 = PhysReg::vec(12);
            for col in 0..nr_cols {
                c.f32_ld(blk, v0, (b_buf, r_b, 0), 1, b_node);
                c.f32_st(blk, (SCRATCH_BUF, r_po, (col as i32) * 4), v0, 1, b_node);
                if col + 1 < nr_cols {
                    c.alu(blk, AluKind::Add, r_b, r_b, k_op);
                }
            }
            c.alu_i(blk, AluKind::Add, r_tmp, r_tmp, 1);
            c.mov(blk, r_b, MachineOperand::Reg(r_tmp));
        } else {
            copy_row(c, blk, 0, 0);
            c.alu(blk, AluKind::Add, r_b, r_b, n_op);
        }
        c.alu_i(blk, AluKind::Add, r_po, r_po, i64::from(row_bytes));
        if dec_k {
            c.alu_i(blk, AluKind::Sub, r_k, r_k, 1);
        }
    };

    let emit_k8 = |c: &mut SgemmCore<'_>, blk: usize, dec_k: bool| -> Option<()> {
        if b_nt {
            let vs = [
                PhysReg::vec(12),
                PhysReg::vec(13),
                PhysReg::vec(14),
                PhysReg::vec(15),
            ];
            c.mov(blk, r_tmp, MachineOperand::Reg(r_b));
            for col in 0..nr_cols {
                if (col & 3) == 0 {
                    c.prefetch(blk, (b_buf, Some(r_b), 64), b_node);
                }
                let col_off = (col as i32) * 4;
                for half in [0i32, 4] {
                    for u in 0i32..4 {
                        c.f32_ld(blk, vs[u as usize], (b_buf, r_b, (half + u) * 4), 1, b_node);
                    }
                    for u in 0i32..4 {
                        c.f32_st(
                            blk,
                            (SCRATCH_BUF, r_po, (half + u) * row_bytes + col_off),
                            vs[u as usize],
                            1,
                            b_node,
                        );
                    }
                }
                if col + 1 < nr_cols {
                    c.alu(blk, AluKind::Add, r_b, r_b, k_op);
                }
            }
            c.alu_i(blk, AluKind::Add, r_tmp, r_tmp, 8);
            c.mov(blk, r_b, MachineOperand::Reg(r_tmp));
        } else if let Some(sb) = cn_stride {
            if let Some(pf) = sb.checked_mul(16) {
                c.prefetch(blk, (b_buf, Some(r_b), pf), b_node);
                if nrv == 3
                    && let Some(pf2) = pf.checked_add(64)
                {
                    c.prefetch(blk, (b_buf, Some(r_b), pf2), b_node);
                }
            }
            for u in 0i32..8 {
                copy_row(c, blk, u * sb, u * row_bytes);
            }
            let MachineOperand::Imm(nv) = n_op else {
                return None;
            };
            c.alu_i(blk, AluKind::Add, r_b, r_b, nv * 8);
        } else {
            for u in 0i32..8 {
                copy_row(c, blk, 0, u * row_bytes);
                c.alu(blk, AluKind::Add, r_b, r_b, n_op);
            }
        }
        c.alu_i(blk, AluKind::Add, r_po, r_po, k8_bytes);
        if dec_k {
            c.alu_i(blk, AluKind::Sub, r_k, r_k, 8);
        }
        Some(())
    };

    if let Some(lim) = fast_k8 {
        let b_pad = core.new_block(k_body, false, false);
        let b_body = core.new_block(k_body, true, true);
        let b_g = core.new_block(k_body, false, false);
        core.jmp(entry_blk, b_pad);
        core.jmp(b_pad, b_g);
        emit_k8(core, b_body, false)?;
        core.jmp(b_body, b_g);
        core.cbr_i(b_g, CmpKind::Ult, r_po, lim, b_body);
        core.jmp(b_g, done_blk);
        return Some(());
    }
    if let Some(lim) = fast_k1 {
        let b_g = core.new_block(k_body, false, false);
        let b_b = b_g + 2;
        core.jmp(entry_blk, b_g);
        core.emit_pack_guard_and_bridge(k_body, b_g, lim, b_b, done_blk);
        assert_eq!(core.new_block(k_body, false, true), b_b);
        emit_k1(core, b_b, false);
        core.jmp(b_b, b_g);
        return Some(());
    }
    if use_k8 {
        let b_pad = core.new_block(k_body, false, false);
        let b_body = core.new_block(k_body, true, true);
        let b_chk = core.new_block(k_body, false, false);
        let b_g = core.new_block(k_body, false, false);
        let k8_exit = if skip_k1 { done_blk } else { b_g + 1 };
        core.jmp(entry_blk, b_pad);
        core.jmp(b_pad, b_chk);
        emit_k8(core, b_body, true)?;
        core.jmp(b_body, b_chk);
        core.cbr_i(b_chk, CmpKind::Ult, r_k, 8, k8_exit);
        core.jmp(b_chk, b_g);
        core.cbr_i(b_g, CmpKind::Ult, r_po, pk8_lim, b_body);
        core.jmp(b_g, k8_exit);
        if !skip_k1 {
            let (b_k1c, b_k1g, b_k1b) = (k8_exit, k8_exit + 1, k8_exit + 3);
            assert_eq!(core.new_block(k_body, false, false), b_k1c);
            core.cbr_i(b_k1c, CmpKind::Eq, r_k, 0, done_blk);
            core.jmp(b_k1c, b_k1g);
            assert_eq!(core.new_block(k_body, false, false), b_k1g);
            core.emit_pack_guard_and_bridge(k_body, b_k1g, pk1_lim, b_k1b, done_blk);
            assert_eq!(core.new_block(k_body, false, true), b_k1b);
            emit_k1(core, b_k1b, true);
            core.jmp(b_k1b, b_k1c);
        }
        return Some(());
    }

    let b_k1c = core.new_block(k_body, false, false);
    let b_k1g = core.new_block(k_body, false, false);
    let b_k1b = b_k1g + 2;
    core.jmp(entry_blk, b_k1c);
    core.cbr_i(b_k1c, CmpKind::Eq, r_k, 0, done_blk);
    core.jmp(b_k1c, b_k1g);
    core.emit_pack_guard_and_bridge(k_body, b_k1g, pk1_lim, b_k1b, done_blk);
    assert_eq!(core.new_block(k_body, false, true), b_k1b);
    emit_k1(core, b_k1b, true);
    core.jmp(b_k1b, b_k1c);
    Some(())
}

pub(super) fn emit_n_panel(
    core: &mut SgemmCore<'_>,
    nrv: u8,
    is_loop: bool,
    use_k8: bool,
    next_j: usize,
) -> Option<usize> {
    let root = core.spec.root_region;
    let (n_op, k_op) = (core.dim_op(core.spec.n_dim)?, core.dim_op(core.spec.k_dim)?);
    let nr = i64::from(nrv) * 8;
    let (r_j, r_kk, r_i, r_tmp) = (core.r_j, core.r_kk, core.r_i, core.r_tmp);

    let b_j_chk = core.new_block(root, false, false);
    let b_kk_init = core.new_block(root, false, false);
    let b_kk_hdr = core.new_block(root, false, false);
    let b_kk_next = core.new_block(root, false, false);
    let b_j_next = core.new_block(root, false, false);

    core.alu_i(b_j_chk, AluKind::Add, r_tmp, r_j, nr);
    core.cbr(b_j_chk, CmpKind::Ugt, r_tmp, n_op, next_j);
    core.jmp(b_j_chk, b_kk_init);
    core.mov_i(b_kk_init, r_kk, 0);
    core.jmp(b_kk_init, b_kk_hdr);

    let mr_main: u8 = if nrv == 1 && use_k8 { 8 } else { 4 };
    let m_rem = match core.spec.m_dim {
        DimRef::Const(m) if m > 0 => Some((m % i64::from(mr_main)) as usize),
        _ => None,
    };
    let tail_k8 = use_k8 && core.const_k8_pack_limit(nrv).is_some();
    let mut nm = b_kk_next;
    if m_rem.is_none_or(|rem| (rem & 1) != 0) {
        nm = core.emit_mr_tile(1, nrv, false, tail_k8, nm)?;
    }
    if m_rem.is_none_or(|rem| (rem & 2) != 0) {
        nm = core.emit_mr_tile(2, nrv, false, tail_k8, nm)?;
    }
    if mr_main == 8 && m_rem.is_none_or(|rem| (rem & 4) != 0) {
        nm = core.emit_mr_tile(4, nrv, false, tail_k8, nm)?;
    }
    let b_i_main = core.emit_mr_tile(mr_main, nrv, true, use_k8, nm)?;

    let b_pack_done = core.new_block(root, false, false);
    let i_start = core
        .r_ii_opt
        .map_or(MachineOperand::Imm(0), MachineOperand::Reg);
    core.mov(b_pack_done, r_i, i_start);
    core.jmp(b_pack_done, b_i_main);
    emit_pack_b(core, nrv, use_k8, true, b_kk_hdr, b_pack_done)?;

    let kc = core.kc_limit;
    core.alu_i(b_kk_next, AluKind::Add, r_kk, r_kk, kc);
    core.cbr(b_kk_next, CmpKind::Ult, r_kk, k_op, b_kk_hdr);
    core.jmp(b_kk_next, b_j_next);

    core.alu_i(b_j_next, AluKind::Add, r_j, r_j, nr);
    core.jmp(b_j_next, if is_loop { b_j_chk } else { next_j });
    Some(b_j_chk)
}
