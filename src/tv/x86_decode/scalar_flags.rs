//! Flag computation helpers for scalar ALU and shift `x86_64` symbolic execution.

use crate::tv::smt2::{
    SmtBuilder, bv_u64, bvadd, bvand, bvashr, bveq, bvlshr, bvne, bvor, bvshl, bvsub, bvule, bvult,
    bvxor, extract, sign_extend, smt_and, smt_ite,
};

use super::mem::mask_for_width;
use super::{ExecState, FlagsState, ShiftOp, X86AluOp};

fn sign_extend_u64(v: u64, width: u16) -> i64 {
    let shift = 64 - u32::from(width);
    ((v << shift) as i64) >> shift
}

pub(super) fn eval_alu_with_flags(
    builder: &mut SmtBuilder,
    state: &mut ExecState,
    op: X86AluOp,
    lhs_w: &str,
    rhs_w: &str,
    conc_lhs: Option<u64>,
    conc_rhs: Option<u64>,
    width: u16,
    tag: &str,
) -> (String, Option<u64>) {
    let l_sym = builder.define_bv(&format!("{tag}_alul"), width, lhs_w);
    let r_sym = builder.define_bv(&format!("{tag}_alur"), width, rhs_w);
    let cf_in_sym = state.flags.cf.clone();
    let res_expr = match op {
        X86AluOp::Add => bvadd(&l_sym, &r_sym),
        X86AluOp::Sub | X86AluOp::Cmp => bvsub(&l_sym, &r_sym),
        X86AluOp::Sbb => {
            let cf_bv = smt_ite(&cf_in_sym, &bv_u64(1, width), &bv_u64(0, width));
            bvsub(&bvsub(&l_sym, &r_sym), &cf_bv)
        }
        X86AluOp::And => bvand(&l_sym, &r_sym),
        X86AluOp::Or => bvor(&l_sym, &r_sym),
        X86AluOp::Xor => bvxor(&l_sym, &r_sym),
    };
    let res_sym = builder.define_bv(&format!("{tag}_alur_res"), width, &res_expr);
    let msb_l = extract(width - 1, width - 1, &l_sym);
    let msb_r = extract(width - 1, width - 1, &r_sym);
    let msb_res = extract(width - 1, width - 1, &res_sym);

    let cf_expr = match op {
        X86AluOp::Add => bvult(&res_sym, &l_sym),
        X86AluOp::Sub | X86AluOp::Cmp => bvult(&l_sym, &r_sym),
        X86AluOp::Sbb => smt_ite(&cf_in_sym, &bvule(&l_sym, &r_sym), &bvult(&l_sym, &r_sym)),
        X86AluOp::And | X86AluOp::Or | X86AluOp::Xor => "false".to_owned(),
    };
    let of_expr = match op {
        X86AluOp::Add => smt_and(&[bveq(&msb_l, &msb_r), bvne(&msb_l, &msb_res)]),
        X86AluOp::Sub | X86AluOp::Cmp => smt_and(&[bvne(&msb_l, &msb_r), bvne(&msb_l, &msb_res)]),
        X86AluOp::Sbb => {
            let cf_ext = smt_ite(&cf_in_sym, &bv_u64(1, width + 1), &bv_u64(0, width + 1));
            let diff_ext = bvsub(
                &bvsub(&sign_extend(1, &l_sym), &sign_extend(1, &r_sym)),
                &cf_ext,
            );
            bvne(&extract(width, width, &diff_ext), &msb_res)
        }
        X86AluOp::And | X86AluOp::Or | X86AluOp::Xor => "false".to_owned(),
    };
    let zf_expr = if matches!(op, X86AluOp::Sub | X86AluOp::Cmp) {
        bveq(&l_sym, &r_sym)
    } else {
        bveq(&res_sym, &bv_u64(0, width))
    };
    let sf_expr = bveq(&msb_res, "#b1");

    let sign_bit = 1u64 << u32::from(width - 1);
    let (conc_res, conc_zf, conc_sf, conc_cf, conc_of) = match (op, conc_lhs, conc_rhs) {
        (X86AluOp::Sbb, Some(l), Some(r)) => {
            let lm = mask_for_width(l, width);
            let rm = mask_for_width(r, width);
            if let Some(cf_in) = state.flags.conc_cf {
                let borrow = u64::from(cf_in);
                let res = mask_for_width(lm.wrapping_sub(rm).wrapping_sub(borrow), width);
                let cf_out = if cf_in { lm <= rm } else { lm < rm };
                let diff_i128 = i128::from(sign_extend_u64(lm, width))
                    - i128::from(sign_extend_u64(rm, width))
                    - i128::from(borrow);
                let of_out = diff_i128 != i128::from(sign_extend_u64(res, width));
                (
                    Some(res),
                    Some(res == 0),
                    Some((res & sign_bit) != 0),
                    Some(cf_out),
                    Some(of_out),
                )
            } else {
                (None, None, None, None, None)
            }
        }
        (_, Some(l), Some(r)) => {
            let lm = mask_for_width(l, width);
            let rm = mask_for_width(r, width);
            let res = match op {
                X86AluOp::Add => mask_for_width(lm.wrapping_add(rm), width),
                X86AluOp::Sub | X86AluOp::Cmp => mask_for_width(lm.wrapping_sub(rm), width),
                X86AluOp::And => lm & rm,
                X86AluOp::Or => lm | rm,
                X86AluOp::Xor => lm ^ rm,
                X86AluOp::Sbb => unreachable!(),
            };
            let cf_out = match op {
                X86AluOp::Add => res < lm,
                X86AluOp::Sub | X86AluOp::Cmp => lm < rm,
                _ => false,
            };
            let of_out = match op {
                X86AluOp::Add => ((!(lm ^ rm)) & (lm ^ res) & sign_bit) != 0,
                X86AluOp::Sub | X86AluOp::Cmp => ((lm ^ rm) & (lm ^ res) & sign_bit) != 0,
                _ => false,
            };
            (
                Some(res),
                Some(res == 0),
                Some((res & sign_bit) != 0),
                Some(cf_out),
                Some(of_out),
            )
        }
        _ => (None, None, None, None, None),
    };

    state.flags = FlagsState {
        zf: zf_expr,
        sf: sf_expr,
        cf: cf_expr,
        of: of_expr,
        conc_zf,
        conc_sf,
        conc_cf,
        conc_of,
    };
    (res_sym, conc_res)
}

pub(super) fn update_shift_imm_flags(
    builder: &mut SmtBuilder,
    state: &mut ExecState,
    op: ShiftOp,
    lw: &str,
    res_w: &str,
    conc_lhs: Option<u64>,
    conc_res: Option<u64>,
    sh: u16,
    width: u16,
    tag: &str,
) {
    if sh == 0 {
        return;
    }
    let res_sym = builder.define_bv(&format!("{tag}_sh"), width, res_w);
    let cf_bit = match op {
        ShiftOp::Shl => extract(width - sh, width - sh, lw),
        ShiftOp::Ushr | ShiftOp::Shr => extract(sh - 1, sh - 1, lw),
    };
    let of_expr = if sh == 1 {
        match op {
            ShiftOp::Shl => bvne(
                &extract(width - 1, width - 1, &res_sym),
                &extract(width - 1, width - 1, lw),
            ),
            ShiftOp::Ushr => bveq(&extract(width - 1, width - 1, lw), "#b1"),
            ShiftOp::Shr => "false".to_owned(),
        }
    } else {
        "false".to_owned()
    };
    let sign_bit = 1u64 << u32::from(width - 1);
    let conc_cf = conc_lhs.map(|l| {
        let lm = mask_for_width(l, width);
        let bit_pos = match op {
            ShiftOp::Shl => u32::from(width - sh),
            ShiftOp::Ushr | ShiftOp::Shr => u32::from(sh - 1),
        };
        ((lm >> bit_pos) & 1) == 1
    });
    let conc_of = if sh == 1 {
        match (op, conc_lhs, conc_res) {
            (ShiftOp::Shl, Some(l), Some(r)) => {
                Some(((mask_for_width(l, width) ^ r) & sign_bit) != 0)
            }
            (ShiftOp::Ushr, Some(l), _) => Some((mask_for_width(l, width) & sign_bit) != 0),
            (ShiftOp::Shr, _, _) => Some(false),
            _ => None,
        }
    } else {
        Some(false)
    };
    state.flags = FlagsState {
        zf: bveq(&res_sym, &bv_u64(0, width)),
        sf: bveq(&extract(width - 1, width - 1, &res_sym), "#b1"),
        cf: bveq(&cf_bit, "#b1"),
        of: of_expr,
        conc_zf: conc_res.map(|r| mask_for_width(r, width) == 0),
        conc_sf: conc_res.map(|r| (mask_for_width(r, width) & sign_bit) != 0),
        conc_cf,
        conc_of,
    };
}

pub(super) fn update_shift_cl_flags(
    builder: &mut SmtBuilder,
    state: &mut ExecState,
    op: ShiftOp,
    lw: &str,
    cw: &str,
    res_w: &str,
    conc_lhs: Option<u64>,
    conc_cl: Option<u64>,
    conc_res: Option<u64>,
    width: u16,
    tag: &str,
) {
    let res_sym = builder.define_bv(&format!("{tag}_shcl"), width, res_w);
    let zero_w = bv_u64(0, width);
    let one_w = bv_u64(1, width);
    let nz = bvne(cw, &zero_w);
    let cw_m1 = bvsub(cw, &one_w);
    let new_cf = match op {
        ShiftOp::Shl => bveq(&extract(width - 1, width - 1, &bvshl(lw, &cw_m1)), "#b1"),
        ShiftOp::Ushr => bveq(&extract(0, 0, &bvlshr(lw, &cw_m1)), "#b1"),
        ShiftOp::Shr => bveq(&extract(0, 0, &bvashr(lw, &cw_m1)), "#b1"),
    };
    let of_1 = match op {
        ShiftOp::Shl => bvne(
            &extract(width - 1, width - 1, &res_sym),
            &extract(width - 1, width - 1, lw),
        ),
        ShiftOp::Ushr => bveq(&extract(width - 1, width - 1, lw), "#b1"),
        ShiftOp::Shr => "false".to_owned(),
    };
    let new_of = smt_ite(&bveq(cw, &one_w), &of_1, "false");
    let old = state.flags.clone();
    let sign_bit = 1u64 << u32::from(width - 1);
    let sh_conc = conc_cl.map(|c| (c as u16) & (width - 1));
    let (conc_zf, conc_sf, conc_cf, conc_of) = match sh_conc {
        Some(0) => (old.conc_zf, old.conc_sf, old.conc_cf, old.conc_of),
        Some(sh) => {
            let c_cf = conc_lhs.map(|l| {
                let lm = mask_for_width(l, width);
                let bit_pos = match op {
                    ShiftOp::Shl => u32::from(width - sh),
                    ShiftOp::Ushr | ShiftOp::Shr => u32::from(sh - 1),
                };
                ((lm >> bit_pos) & 1) == 1
            });
            let c_of = if sh == 1 {
                match (op, conc_lhs, conc_res) {
                    (ShiftOp::Shl, Some(l), Some(r)) => {
                        Some(((mask_for_width(l, width) ^ r) & sign_bit) != 0)
                    }
                    (ShiftOp::Ushr, Some(l), _) => Some((mask_for_width(l, width) & sign_bit) != 0),
                    (ShiftOp::Shr, _, _) => Some(false),
                    _ => None,
                }
            } else {
                Some(false)
            };
            (
                conc_res.map(|r| mask_for_width(r, width) == 0),
                conc_res.map(|r| (mask_for_width(r, width) & sign_bit) != 0),
                c_cf,
                c_of,
            )
        }
        None => (None, None, None, None),
    };
    state.flags = FlagsState {
        zf: smt_ite(&nz, &bveq(&res_sym, &zero_w), &old.zf),
        sf: smt_ite(
            &nz,
            &bveq(&extract(width - 1, width - 1, &res_sym), "#b1"),
            &old.sf,
        ),
        cf: smt_ite(&nz, &new_cf, &old.cf),
        of: smt_ite(&nz, &new_of, &old.of),
        conc_zf,
        conc_sf,
        conc_cf,
        conc_of,
    };
}
