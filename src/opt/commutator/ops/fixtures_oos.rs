//! Out-of-sample (OOS) associative monoids and counterfactual non-associative
//! RVSDG loop fixtures for `[opt_passes, classify]` commutator verification.

use crate::ir::{BufAccess, CmpKind, ElemTy, Function, Op};

use super::fixtures_base::{build_theta_shell, finish_iv_and_bounds, load_at_iv};
use super::perturb::SplitMix64;

/// Builds the 5 unseen OOS associative monoids (`ArgMax`, `PrefixScan`,
/// `Adler32TwoAcc`, `PopcountBitmap`, `FusedMapFold`) that intentionally do NOT
/// match the 4 static drawers.
pub(crate) fn build_oos_algebra_monoids(
    rng: &mut SplitMix64,
) -> Vec<(&'static str, Function, usize)> {
    vec![
        ("ArgMax", build_oos_argmax(), 1),
        ("PrefixScan", build_oos_prefix_scan(), 2),
        ("Adler32TwoAcc", build_oos_adler32(), 1),
        ("PopcountBitmap", build_oos_map_fold_case(true, rng), 2),
        ("FusedMapFold", build_oos_map_fold_case(false, rng), 1),
    ]
}

fn build_oos_argmax() -> Function {
    let mut sh = build_theta_shell(
        "oos_argmax",
        &[("xs", ElemTy::U64, BufAccess::ReadOnly)],
        &[(ElemTy::U64, 0), (ElemTy::U64, 0)],
        ElemTy::U64,
    );
    let ld = load_at_iv(&mut sh, 0, ElemTy::U64);
    let cond = sh
        .func
        .push_node(sh.tb, ElemTy::Bool, Op::Cmp(CmpKind::Ugt, ld, sh.t_accs[0]));
    let next_val = sh.func.push_node(
        sh.tb,
        ElemTy::U64,
        Op::Select {
            cond,
            t_val: ld,
            f_val: sh.t_accs[0],
        },
    );
    let next_idx = sh.func.push_node(
        sh.tb,
        ElemTy::U64,
        Op::Select {
            cond,
            t_val: sh.t_i,
            f_val: sh.t_accs[1],
        },
    );
    let root = sh.func.root_region;
    let gamma = sh.func.nodes[sh.func.regions[root].results[0]].op.clone();
    let gamma_id = match gamma {
        Op::Project { owner, .. } => owner,
        _ => 0,
    };
    let idx_out = sh.func.push_node(
        root,
        ElemTy::U64,
        Op::Project {
            owner: gamma_id,
            index: 2,
        },
    );
    sh.func.set_results(root, vec![idx_out]);
    let t_mem = sh.t_mem;
    finish_iv_and_bounds(&mut sh, &[next_val, next_idx], t_mem);
    sh.func
}

fn build_oos_prefix_scan() -> Function {
    let mut sh = build_theta_shell(
        "oos_prefix_scan",
        &[
            ("xs", ElemTy::U64, BufAccess::ReadOnly),
            ("out", ElemTy::U64, BufAccess::MutNoAlias),
        ],
        &[(ElemTy::U64, 0)],
        ElemTy::U64,
    );
    let ld = load_at_iv(&mut sh, 0, ElemTy::U64);
    let next_acc = sh
        .func
        .push_node(sh.tb, ElemTy::U64, Op::Add(sh.t_accs[0], ld));
    let st = sh.func.push_node(
        sh.tb,
        ElemTy::MemToken,
        Op::Store {
            mem: sh.t_mem,
            buf: 1,
            idx: sh.t_i,
            val: next_acc,
        },
    );
    finish_iv_and_bounds(&mut sh, &[next_acc], st);
    sh.func
}

fn build_oos_adler32() -> Function {
    let mut sh = build_theta_shell(
        "oos_adler32_two_acc",
        &[("bytes", ElemTy::U8, BufAccess::ReadOnly)],
        &[(ElemTy::U32, 1), (ElemTy::U32, 0)],
        ElemTy::U32,
    );
    let ld = load_at_iv(&mut sh, 0, ElemTy::U8);
    let wide = sh.func.push_node(
        sh.tb,
        ElemTy::U32,
        Op::Cast {
            val: ld,
            to: ElemTy::U32,
            signed: false,
        },
    );
    let next_s1 = sh
        .func
        .push_node(sh.tb, ElemTy::U32, Op::Add(sh.t_accs[0], wide));
    let next_s2 = sh
        .func
        .push_node(sh.tb, ElemTy::U32, Op::Add(sh.t_accs[1], next_s1));
    let t_mem = sh.t_mem;
    finish_iv_and_bounds(&mut sh, &[next_s1, next_s2], t_mem);
    sh.func
}

fn build_oos_map_fold_case(is_popcount: bool, rng: &mut SplitMix64) -> Function {
    let (name, bufs): (&str, &[&str]) = if is_popcount {
        ("oos_popcount_bitmap", &["a", "b"])
    } else {
        ("oos_fused_map_fold", &["xs"])
    };
    let k0 = ((rng.next_u64() & 15) + 1) as i64;
    let k1 = (rng.next_u64() & 31) as i64;
    let buf_specs: Vec<(&str, ElemTy, BufAccess)> = bufs
        .iter()
        .map(|&b| (b, ElemTy::U64, BufAccess::ReadOnly))
        .collect();
    let mut sh = build_theta_shell(name, &buf_specs, &[(ElemTy::U64, 0)], ElemTy::U64);
    let rhs = if is_popcount {
        let bias = sh.func.push_node(sh.tb, ElemTy::U64, Op::ConstInt(k0));
        let la = load_at_iv(&mut sh, 0, ElemTy::U64);
        let lb = load_at_iv(&mut sh, 1, ElemTy::U64);
        let masked = sh.func.push_node(sh.tb, ElemTy::U64, Op::BitAnd(la, lb));
        let adjusted = sh.func.push_node(sh.tb, ElemTy::U64, Op::Sub(masked, bias));
        sh.func.push_node(sh.tb, ElemTy::U64, Op::Popcnt(adjusted))
    } else {
        let w = sh
            .func
            .push_node(sh.tb, ElemTy::U64, Op::ConstInt((k0 & 7) + 3));
        let c = sh.func.push_node(sh.tb, ElemTy::U64, Op::ConstInt(k1));
        let ld = load_at_iv(&mut sh, 0, ElemTy::U64);
        let scaled = sh.func.push_node(sh.tb, ElemTy::U64, Op::Mul(ld, w));
        sh.func.push_node(sh.tb, ElemTy::U64, Op::BitXor(scaled, c))
    };
    let next_acc = sh
        .func
        .push_node(sh.tb, ElemTy::U64, Op::Add(sh.t_accs[0], rhs));
    let t_mem = sh.t_mem;
    finish_iv_and_bounds(&mut sh, &[next_acc], t_mem);
    sh.func
}

/// Counterfactual non-associative / nonlinear loops that MUST reject as
/// `Err(WhyNotMonoid::NonAssociativeOp)`.
pub(crate) fn build_non_associative_counterfactuals() -> Vec<(&'static str, Function)> {
    let mut out = Vec::new();
    for (tag, mode) in [
        ("sub_acc_minus_x", 0u8),
        ("sub_x_minus_acc", 1u8),
        ("div_acc_by_x", 2u8),
        ("nonlinear_acc_sq_plus_x", 3u8),
    ] {
        let mut sh = build_theta_shell(
            tag,
            &[("xs", ElemTy::U64, BufAccess::ReadOnly)],
            &[(ElemTy::U64, 100)],
            ElemTy::U64,
        );
        let ld = load_at_iv(&mut sh, 0, ElemTy::U64);
        let next_acc = match mode {
            0 => sh
                .func
                .push_node(sh.tb, ElemTy::U64, Op::Sub(sh.t_accs[0], ld)),
            1 => sh
                .func
                .push_node(sh.tb, ElemTy::U64, Op::Sub(ld, sh.t_accs[0])),
            2 => {
                let c1 = sh.func.push_node(sh.tb, ElemTy::U64, Op::ConstInt(1));
                let nz = sh.func.push_node(sh.tb, ElemTy::U64, Op::BitOr(ld, c1));
                sh.func
                    .push_node(sh.tb, ElemTy::U64, Op::Div(sh.t_accs[0], nz))
            }
            _ => {
                let sq = sh
                    .func
                    .push_node(sh.tb, ElemTy::U64, Op::Mul(sh.t_accs[0], sh.t_accs[0]));
                sh.func.push_node(sh.tb, ElemTy::U64, Op::Add(sq, ld))
            }
        };
        let t_mem = sh.t_mem;
        finish_iv_and_bounds(&mut sh, &[next_acc], t_mem);
        out.push((tag, sh.func));
    }
    out
}
