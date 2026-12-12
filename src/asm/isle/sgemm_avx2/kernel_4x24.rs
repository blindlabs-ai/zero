//! Cache-tiled `B`-packed `MR=4 x NR=24` (`k_unroll=8`, `MC=128`) AVX2+FMA3 SGEMM for `N >= 256`.

use crate::ir::{AluKind, ArchProfile, CmpKind, Function, RegMap};

use super::super::patterns::LoweredFunction;
use super::super::sgemm_common::{ARCH_AVX2_4X24, SgemmCore, next_free_gpr, setup_sgemm_abi};
use super::super::sgemm_detect::{DimRef, SgemmSpec};
use super::KC;
use super::kernel_4x24_tail::emit_n_panel;

const MC: i64 = 128;
const PANEL_BYTES_24: i64 = KC * 96;
const FRAME_BYTES_24: u32 = (PANEL_BYTES_24 as u32) + 64;

/// Attempts to lower an AVX2+FMA3 SGEMM kernel using `MR=4 x NR=24` and `MC=128` blocking.
pub(super) fn try_lower_sgemm_4x24(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    spec: &SgemmSpec,
) -> Option<LoweredFunction> {
    let mut abi = setup_sgemm_abi(func, map, spec, false)?;
    let need_mc = !matches!(
        (spec.m_dim, spec.k_dim),
        (DimRef::Const(m), DimRef::Const(k)) if m <= 256 && k <= 256
    );
    let r_j = next_free_gpr(&mut abi.used_gprs)?;
    let r_kk = next_free_gpr(&mut abi.used_gprs)?;
    let r_i = next_free_gpr(&mut abi.used_gprs)?;
    let r_k = next_free_gpr(&mut abi.used_gprs)?;
    let r_pack_off = next_free_gpr(&mut abi.used_gprs)?;
    let r_a0 = next_free_gpr(&mut abi.used_gprs)?;
    let r_a2 = next_free_gpr(&mut abi.used_gprs)?;
    let r_tmp = next_free_gpr(&mut abi.used_gprs)?;
    let r_ii_opt = if need_mc {
        Some(next_free_gpr(&mut abi.used_gprs)?)
    } else {
        None
    };
    let r_iend_opt = if need_mc {
        Some(next_free_gpr(&mut abi.used_gprs)?)
    } else {
        None
    };

    let mut core = SgemmCore {
        spec,
        arch: ARCH_AVX2_4X24,
        kc_limit: KC,
        panel_limit_override: None,
        mc_limit_opt: None,
        dim_regs: abi.dim_regs,
        r_j,
        r_kk,
        r_i,
        r_k,
        r_pack_off,
        r_a0,
        r_tmp,
        r_a_hi_opt: Some(r_a2),
        r_bp_off_opt: None,
        r_ii_opt,
        r_iend_opt,
        blocks: Vec::new(),
    };

    let root = spec.root_region;
    let (m_op, n_op, k_op) = (
        core.dim_op(spec.m_dim)?,
        core.dim_op(spec.n_dim)?,
        core.dim_op(spec.k_dim)?,
    );
    let b_entry = core.new_block(root, false, false);
    let b_exit = core.new_block(root, false, false);
    core.blocks[b_exit].push_ret(Vec::new());

    let n_rem = match spec.n_dim {
        DimRef::Const(n) if n > 0 => Some((n % 24) as usize),
        _ => None,
    };
    let after_ii = if n_rem.is_none_or(|rem| (rem % 8) != 0) {
        core.emit_tail_j_panel(1, b_exit)?
    } else {
        b_exit
    };

    let (b_ii_chk, b_ii_prep, b_ii_next) = if need_mc {
        (
            core.new_block(root, false, false),
            core.new_block(root, false, false),
            core.new_block(root, false, false),
        )
    } else {
        (usize::MAX, usize::MAX, after_ii)
    };

    let mut next_j = b_ii_next;
    if n_rem.is_none_or(|rem| (rem % 16) >= 8) {
        next_j = emit_n_panel(&mut core, 1, false, true, next_j)?;
    }
    if n_rem.is_none_or(|rem| rem >= 16) {
        next_j = emit_n_panel(&mut core, 2, false, true, next_j)?;
    }
    let b_j24 = emit_n_panel(&mut core, 3, true, true, next_j)?;

    if need_mc {
        let (r_ii, r_iend) = (r_ii_opt?, r_iend_opt?);
        core.cbr(b_ii_chk, CmpKind::Uge, r_ii, m_op, after_ii);
        core.jmp(b_ii_chk, b_ii_prep);
        core.alu_i(b_ii_prep, AluKind::Add, r_iend, r_ii, MC);
        core.alu(b_ii_prep, AluKind::Min, r_iend, r_iend, m_op);
        core.mov_i(b_ii_prep, r_j, 0);
        core.jmp(b_ii_prep, b_j24);
        core.alu_i(b_ii_next, AluKind::Add, r_ii, r_ii, MC);
        core.jmp(b_ii_next, b_ii_chk);
    }

    let first = if need_mc { b_ii_chk } else { b_j24 };
    let mut extra = vec![r_a2];
    extra.extend([r_ii_opt, r_iend_opt].into_iter().flatten());
    core.emit_entry_dim_guards(b_entry, b_exit, first, [m_op, n_op, k_op], &extra)?;
    Some(core.finish_sgemm_function(
        func,
        map,
        profile,
        abi.pinned_buf_regs,
        FRAME_BYTES_24,
        &extra,
    ))
}
