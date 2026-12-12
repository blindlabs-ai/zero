//! Goto-style `Bp_all` cache-tiled `MR=4 x NR=24` (`KC=512, NC=48, MC=96`) AVX2+FMA3 SGEMM.

use crate::ir::{
    AluKind, ArchProfile, CmpKind, Function, MachineOperand, PhysReg, RegMap, RegionId,
};

use super::super::patterns::LoweredFunction;
use super::super::sgemm_common::{ARCH_AVX2_4X24, SgemmCore, next_free_gpr, setup_sgemm_abi};
use super::super::sgemm_detect::{DimRef, SgemmSpec};
use super::kernel_4x24_tail::emit_pack_b;

const MC_GOTO: i64 = 96;
const NC_GOTO: i64 = 48;
const KC_GOTO: i64 = 512;
const PANEL_ALL_BYTES: i64 = KC_GOTO * NC_GOTO * 4;
const FRAME_BYTES_GOTO: u32 = (PANEL_ALL_BYTES as u32) + 64;

fn emit_sub_block_guard(
    core: &mut SgemmCore<'_>,
    reg: RegionId,
    regs: [PhysReg; 2],
    lims: [i64; 3],
    dsts: [usize; 3],
) -> usize {
    let r_tmp = core.r_tmp;
    let b1 = core.new_block(reg, false, false);
    let b2 = core.new_block(reg, false, false);
    core.alu_i(b1, AluKind::Add, r_tmp, regs[1], lims[0]);
    core.cbr_i(b1, CmpKind::Ugt, r_tmp, lims[1], dsts[0]);
    core.jmp(b1, b2);
    core.mov(b2, r_tmp, MachineOperand::Reg(regs[1]));
    core.alu_r(b2, AluKind::Sub, r_tmp, r_tmp, regs[0]);
    core.alu_i(b2, AluKind::Add, r_tmp, r_tmp, lims[0]);
    core.cbr_i(b2, CmpKind::Ugt, r_tmp, lims[2], dsts[1]);
    core.jmp(b2, dsts[2]);
    b1
}

/// Attempts to lower a large constant-shape SGEMM (`N >= 256`) using `Bp_all` Goto tiling.
pub(super) fn try_lower_sgemm_goto(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    spec: &SgemmSpec,
) -> Option<LoweredFunction> {
    let (DimRef::Const(m_val), DimRef::Const(n_val), DimRef::Const(k_val)) =
        (spec.m_dim, spec.n_dim, spec.k_dim)
    else {
        return None;
    };
    if n_val < 256 || m_val < 4 || k_val < 8 {
        return None;
    }

    let mut abi = setup_sgemm_abi(func, map, spec, true)?;
    let r_kk = next_free_gpr(&mut abi.used_gprs)?;
    let r_jj = next_free_gpr(&mut abi.used_gprs)?;
    let r_j = next_free_gpr(&mut abi.used_gprs)?;
    let r_ii = next_free_gpr(&mut abi.used_gprs)?;
    let r_i = next_free_gpr(&mut abi.used_gprs)?;
    let r_k = next_free_gpr(&mut abi.used_gprs)?;
    let r_pack_off = next_free_gpr(&mut abi.used_gprs)?;
    let r_bp_off = next_free_gpr(&mut abi.used_gprs)?;
    let r_a0 = next_free_gpr(&mut abi.used_gprs)?;
    let r_tmp = next_free_gpr(&mut abi.used_gprs)?;

    let mut core = SgemmCore {
        spec,
        arch: ARCH_AVX2_4X24,
        kc_limit: KC_GOTO,
        panel_limit_override: Some(PANEL_ALL_BYTES),
        mc_limit_opt: Some(MC_GOTO),
        dim_regs: abi.dim_regs,
        r_j,
        r_kk,
        r_i,
        r_k,
        r_pack_off,
        r_a0,
        r_tmp,
        r_a_hi_opt: Some(r_tmp),
        r_bp_off_opt: Some(r_bp_off),
        r_ii_opt: Some(r_ii),
        r_iend_opt: None,
        blocks: Vec::new(),
    };

    let n_vec = n_val - (n_val % 8);
    let need_j1 = n_val % 8 != 0;
    let need_j16 = (0..n_vec)
        .step_by(NC_GOTO as usize)
        .any(|jj| ((n_vec - jj).min(NC_GOTO) % 24) >= 16);
    let need_j8 = (0..n_vec)
        .step_by(NC_GOTO as usize)
        .any(|jj| (((n_vec - jj).min(NC_GOTO) % 24) % 16) != 0);

    let root = spec.root_region;
    let b_entry = core.new_block(root, false, false);
    let b_exit = core.new_block(root, false, false);
    core.blocks[b_exit].push_ret(Vec::new());

    let after_kk = if need_j1 {
        let b_s = core.new_block(root, false, false);
        let b_l = core.emit_tail_j_panel(1, b_exit)?;
        core.mov_i(b_s, r_j, n_vec);
        core.jmp(b_s, b_l);
        b_s
    } else {
        b_exit
    };

    let b_kk_chk = core.new_block(root, false, false);
    let b_kk_init = core.new_block(root, false, false);
    let b_kk_next = core.new_block(root, false, false);
    let b_jj_chk = core.new_block(root, false, false);
    let b_jj_pack = core.new_block(root, false, false);
    let b_jj_next = core.new_block(root, false, false);
    let b_pack_done = core.new_block(root, false, false);
    let b_ii_chk = core.new_block(root, false, false);
    let b_ii_prep = core.new_block(root, false, false);
    let b_ii_next = core.new_block(root, false, false);

    let emit_pack = |c: &mut SgemmCore<'_>, nrv: u8, fail: usize| -> Option<usize> {
        let step = i64::from(nrv) * 8;
        let b_body = c.new_block(root, false, false);
        let b_next = c.new_block(root, false, false);
        let b_chk = emit_sub_block_guard(
            c,
            root,
            [r_jj, r_j],
            [step, n_vec, NC_GOTO],
            [fail, b_pack_done, b_body],
        );
        emit_pack_b(c, nrv, true, false, b_body, b_next)?;
        c.alu_i(b_next, AluKind::Add, r_j, r_j, step);
        c.jmp(b_next, b_chk);
        Some(b_chk)
    };
    let b_p8 = if need_j8 {
        emit_pack(&mut core, 1, b_pack_done)?
    } else {
        b_pack_done
    };
    let b_p16 = if need_j16 {
        emit_pack(&mut core, 2, b_p8)?
    } else {
        b_p8
    };
    let b_p24 = emit_pack(&mut core, 3, b_p16)?;

    let emit_comp =
        |c: &mut SgemmCore<'_>, nrv: u8, mr: u8, ft: usize, fb: usize| -> Option<usize> {
            let nr = i64::from(nrv) * 8;
            let b_ent = c.new_block(root, false, false);
            let b_jn = c.new_block(root, false, false);
            let m_rem = (m_val % i64::from(mr)) as usize;
            let mut nm = b_jn;
            if (m_rem & 1) != 0 {
                nm = c.emit_mr_tile(1, nrv, false, true, nm)?;
            }
            if (m_rem & 2) != 0 {
                nm = c.emit_mr_tile(2, nrv, false, true, nm)?;
            }
            if mr == 8 && (m_rem & 4) != 0 {
                nm = c.emit_mr_tile(4, nrv, false, true, nm)?;
            }
            let b_ie = c.emit_mr_tile(mr, nrv, true, true, nm)?;
            c.mov(b_ent, r_i, MachineOperand::Reg(r_ii));
            c.jmp(b_ent, b_ie);
            let b_jc =
                emit_sub_block_guard(c, root, [r_jj, r_j], [nr, n_vec, NC_GOTO], [ft, fb, b_ent]);
            c.emit_k_len(b_jn)?;
            c.alu_i(b_jn, AluKind::Mul, r_k, r_k, i64::from(nrv) * 32);
            c.alu_r(b_jn, AluKind::Add, r_bp_off, r_bp_off, r_k);
            c.alu_i(b_jn, AluKind::Add, r_j, r_j, nr);
            c.jmp(b_jn, b_jc);
            Some(b_jc)
        };

    let b_j8 = if need_j8 {
        emit_comp(&mut core, 1, 8, b_ii_next, b_ii_next)?
    } else {
        b_ii_next
    };
    let b_j16 = if need_j16 {
        emit_comp(&mut core, 2, 4, b_j8, b_ii_next)?
    } else {
        b_j8
    };
    let b_j24 = emit_comp(&mut core, 3, 4, b_j16, b_ii_next)?;

    let extra = [r_jj, r_ii, r_bp_off];
    for r in [
        r_kk, r_jj, r_j, r_ii, r_i, r_k, r_pack_off, r_bp_off, r_a0, r_tmp,
    ] {
        core.mov_i(b_entry, r, 0);
    }
    core.jmp(b_entry, b_kk_chk);

    core.cbr_i(b_kk_chk, CmpKind::Uge, r_kk, k_val, after_kk);
    core.jmp(b_kk_chk, b_kk_init);
    core.mov_i(b_kk_init, r_jj, 0);
    core.jmp(b_kk_init, b_jj_chk);

    core.cbr_i(b_jj_chk, CmpKind::Uge, r_jj, n_vec, b_kk_next);
    core.jmp(b_jj_chk, b_jj_pack);
    core.alu_r(b_jj_pack, AluKind::Xor, r_pack_off, r_pack_off, r_pack_off);
    core.mov(b_jj_pack, r_j, MachineOperand::Reg(r_jj));
    core.jmp(b_jj_pack, b_p24);

    core.mov_i(b_pack_done, r_ii, 0);
    core.jmp(b_pack_done, b_ii_chk);
    core.cbr_i(b_ii_chk, CmpKind::Uge, r_ii, m_val, b_jj_next);
    core.jmp(b_ii_chk, b_ii_prep);

    core.mov(b_ii_prep, r_j, MachineOperand::Reg(r_jj));
    core.alu_r(b_ii_prep, AluKind::Xor, r_bp_off, r_bp_off, r_bp_off);
    core.jmp(b_ii_prep, b_j24);

    core.alu_i(b_ii_next, AluKind::Add, r_ii, r_ii, MC_GOTO);
    core.jmp(b_ii_next, b_ii_chk);
    core.alu_i(b_jj_next, AluKind::Add, r_jj, r_jj, NC_GOTO);
    core.jmp(b_jj_next, b_jj_chk);
    core.alu_i(b_kk_next, AluKind::Add, r_kk, r_kk, KC_GOTO);
    core.jmp(b_kk_next, b_kk_chk);

    Some(core.finish_sgemm_function(
        func,
        map,
        profile,
        abi.pinned_buf_regs,
        FRAME_BYTES_GOTO,
        &extra,
    ))
}
