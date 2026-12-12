//! Floating-point (`(_ FloatingPoint 8 24)`) untrusted candidate evaluation,
//! logic selection, and `f32`/`xmm`/`Gamma` cut-point verification helpers.

use crate::tv::fuzz_rvsdg::SplitMix64;
use crate::tv::smt2_fp::{FP32_RNE, FP32_SORT};

use super::eval::{EvalVal, Expr, FastMap, eval_expr, parse_expr_bv_lit};

pub(super) fn is_fp32_sort(sort_str: &str) -> bool {
    sort_str == FP32_SORT || sort_str == "Float32"
}

pub(super) fn smt_logic_for(uses_arr: bool, uses_fp: bool) -> &'static str {
    match (uses_arr, uses_fp) {
        (true, true) => "ALL",
        (false, true) => "QF_BVFP",
        (true, false) => "QF_ABV",
        (false, false) => "QF_BV",
    }
}

pub(super) fn is_fp_query(body: &str) -> bool {
    const NEEDLES: [&str; 6] = [
        "(set-logic ALL)",
        "QF_BVFP",
        "QF_ABVFP",
        "(_ FloatingPoint",
        "to_fp",
        "(fp.",
    ];
    NEEDLES.iter().any(|needle| body.contains(needle))
}

pub(super) fn is_fp_nontrivial_op(op: &str) -> bool {
    matches!(
        op,
        "fp.add"
            | "fp.sub"
            | "fp.mul"
            | "fp.div"
            | "fp.sqrt"
            | "fp.fma"
            | "fp.min"
            | "fp.max"
            | "fp.neg"
            | "fp.abs"
            | "fp.to_ieee_bv"
            | "to_fp"
            | "to_fp_unsigned"
            | "fp.to_sbv"
            | "fp.to_ubv"
    )
}

pub(super) fn is_fp_cmp_op(op: &str) -> bool {
    matches!(
        op,
        "fp.lt"
            | "fp.leq"
            | "fp.gt"
            | "fp.geq"
            | "fp.eq"
            | "fp.isNaN"
            | "fp.isZero"
            | "fp.isInfinite"
            | "fp.isNormal"
            | "fp.isSubnormal"
    )
}

pub(super) fn expr_uses_fp(e: &Expr) -> bool {
    match e {
        Expr::Sym(_) => false,
        Expr::Atom(s) => s == "Float32" || s == FP32_RNE || s.starts_with("fp."),
        Expr::List(items) => {
            if items.len() >= 2 && items[0].is_atom("_") {
                if let Some(op) = items[1].as_atom()
                    && (is_fp_nontrivial_op(op)
                        || matches!(
                            op,
                            "FloatingPoint" | "+zero" | "-zero" | "+oo" | "-oo" | "NaN"
                        ))
                {
                    return true;
                }
            }
            items.iter().any(expr_uses_fp)
        }
    }
}

pub(super) fn fp32_ground_val(fill_byte: u8) -> String {
    if fill_byte == 0 {
        format!("((_ to_fp 8 24) #x00000000)")
    } else {
        format!("((_ to_fp 8 24) #x3f800000)")
    }
}

pub(super) fn fp32_splitmix_cands(rng: &mut SplitMix64) -> [u32; 6] {
    let w0 = rng.next_u64();
    let w1 = rng.next_u64();
    let f0 = (((w0 & 0x7f) as f32) * 0.25) - 15.5;
    let f1 = 1.0 + (((w0 >> 8) & 0xff) as f32) * 0.125;
    let f2 = -((((w1 & 0x3f) as f32) + 0.5) * 0.5);
    let f3 = ((w1 >> 16) & 0x1f) as f32 * 0.0625 + 0.03125;
    [
        f0.to_bits(),
        f1.to_bits(),
        f2.to_bits(),
        f3.to_bits(),
        (-0.0f32).to_bits(),
        0x3f80_0001u32,
    ]
}

fn eval_fp32_val(e: &Expr, env: &[EvalVal], decl_map: &FastMap<String, usize>) -> Option<u32> {
    match eval_expr(e, env, decl_map) {
        EvalVal::Fp32(bits) => Some(bits),
        _ => None,
    }
}

pub(super) fn fp32_from_sexpr(e: &Expr) -> Option<u32> {
    let empty: FastMap<String, usize> = FastMap::default();
    match eval_expr(e, &[], &empty) {
        EvalVal::Fp32(bits) => Some(bits),
        _ => None,
    }
}

fn fp32_special_lit(parts: &[Expr]) -> Option<u32> {
    if parts.len() == 4 && parts[0].is_atom("_") && parts[2].is_atom("8") && parts[3].is_atom("24")
    {
        return match parts[1].as_atom()? {
            "+zero" => Some(0x0000_0000),
            "-zero" => Some(0x8000_0000),
            "+oo" => Some(0x7f80_0000),
            "-oo" => Some(0xff80_0000),
            "NaN" => Some(0x7fc0_0000),
            _ => None,
        };
    }
    None
}

pub(super) fn eval_fp_expr(
    items: &[Expr],
    env: &[EvalVal],
    decl_map: &FastMap<String, usize>,
) -> Option<EvalVal> {
    if let Some(bits) = fp32_special_lit(items) {
        return Some(EvalVal::Fp32(bits));
    }
    if let Expr::List(head) = &items[0]
        && head.len() >= 2
        && head[0].is_atom("_")
        && let Some(iop) = head[1].as_atom()
    {
        if iop == "to_fp" && head.len() == 4 && head[2].is_atom("8") && head[3].is_atom("24") {
            if items.len() == 2 {
                return match eval_expr(&items[1], env, decl_map) {
                    EvalVal::Bv(b, 32) => Some(EvalVal::Fp32(b as u32)),
                    EvalVal::Fp32(b) => Some(EvalVal::Fp32(b)),
                    _ => None,
                };
            }
            if items.len() == 3 {
                return match eval_expr(&items[2], env, decl_map) {
                    EvalVal::Bv(b, 32) => {
                        let f = ((b as u32) as i32) as f32;
                        Some(EvalVal::Fp32(f.to_bits()))
                    }
                    EvalVal::Fp32(b) => Some(EvalVal::Fp32(b)),
                    _ => None,
                };
            }
        } else if iop == "to_fp_unsigned"
            && head.len() == 4
            && head[2].is_atom("8")
            && head[3].is_atom("24")
            && items.len() == 3
        {
            if let EvalVal::Bv(b, 32) = eval_expr(&items[2], env, decl_map) {
                return Some(EvalVal::Fp32(((b as u32) as f32).to_bits()));
            }
        } else if matches!(iop, "fp.to_sbv" | "fp.to_ubv")
            && head.len() == 3
            && head[2].is_atom("32")
            && items.len() == 3
            && let Some(b) = eval_fp32_val(&items[2], env, decl_map)
        {
            let f = f32::from_bits(b);
            let bv = if iop == "fp.to_sbv" {
                u128::from((f as i32) as u32)
            } else {
                u128::from(f as u32)
            };
            return Some(EvalVal::Bv(bv, 32));
        }
        return None;
    }

    let op = items[0].as_atom()?;
    match op {
        "fp" if items.len() == 4 => {
            let (s, 1) = parse_expr_bv_lit(&items[1])? else {
                return None;
            };
            let (e, 8) = parse_expr_bv_lit(&items[2])? else {
                return None;
            };
            let (m, 23) = parse_expr_bv_lit(&items[3])? else {
                return None;
            };
            Some(EvalVal::Fp32(
                ((s as u32) << 31) | ((e as u32) << 23) | (m as u32),
            ))
        }
        "fp.to_ieee_bv" if items.len() == 2 => {
            let b = eval_fp32_val(&items[1], env, decl_map)?;
            Some(EvalVal::Bv(u128::from(b), 32))
        }
        "fp.neg" if items.len() == 2 => {
            let b = eval_fp32_val(&items[1], env, decl_map)?;
            Some(EvalVal::Fp32(b ^ 0x8000_0000))
        }
        "fp.abs" if items.len() == 2 => {
            let b = eval_fp32_val(&items[1], env, decl_map)?;
            Some(EvalVal::Fp32(b & 0x7fff_ffff))
        }
        "fp.sqrt" if items.len() == 3 => {
            let b = eval_fp32_val(&items[2], env, decl_map)?;
            Some(EvalVal::Fp32(f32::from_bits(b).sqrt().to_bits()))
        }
        "fp.isNaN" | "fp.isZero" | "fp.isInfinite" | "fp.isNormal" | "fp.isSubnormal"
            if items.len() == 2 =>
        {
            let b = eval_fp32_val(&items[1], env, decl_map)?;
            let f = f32::from_bits(b);
            let res = match op {
                "fp.isNaN" => f.is_nan(),
                "fp.isZero" => f == 0.0,
                "fp.isInfinite" => f.is_infinite(),
                "fp.isNormal" => f.is_normal(),
                "fp.isSubnormal" => f.is_subnormal(),
                _ => false,
            };
            Some(EvalVal::Bv(u128::from(res), 1))
        }
        "fp.add" | "fp.sub" | "fp.mul" | "fp.div" if items.len() == 4 => {
            let a = f32::from_bits(eval_fp32_val(&items[2], env, decl_map)?);
            let b = f32::from_bits(eval_fp32_val(&items[3], env, decl_map)?);
            let res = match op {
                "fp.add" => a + b,
                "fp.sub" => a - b,
                "fp.mul" => a * b,
                "fp.div" => a / b,
                _ => return None,
            };
            Some(EvalVal::Fp32(res.to_bits()))
        }
        "fp.fma" if items.len() == 5 => {
            let a = f32::from_bits(eval_fp32_val(&items[2], env, decl_map)?);
            let b = f32::from_bits(eval_fp32_val(&items[3], env, decl_map)?);
            let c = f32::from_bits(eval_fp32_val(&items[4], env, decl_map)?);
            Some(EvalVal::Fp32(a.mul_add(b, c).to_bits()))
        }
        "fp.min" | "fp.max" if items.len() == 3 => {
            let ab = eval_fp32_val(&items[1], env, decl_map)?;
            let bb = eval_fp32_val(&items[2], env, decl_map)?;
            let (a, b) = (f32::from_bits(ab), f32::from_bits(bb));
            let res = if a.is_nan() {
                bb
            } else if b.is_nan() {
                ab
            } else if op == "fp.min" {
                if a < b { ab } else { bb }
            } else if a > b {
                ab
            } else {
                bb
            };
            Some(EvalVal::Fp32(res))
        }
        "fp.lt" | "fp.leq" | "fp.gt" | "fp.geq" | "fp.eq" if items.len() == 3 => {
            let a = f32::from_bits(eval_fp32_val(&items[1], env, decl_map)?);
            let b = f32::from_bits(eval_fp32_val(&items[2], env, decl_map)?);
            let res = match op {
                "fp.lt" => a < b,
                "fp.leq" => a <= b,
                "fp.gt" => a > b,
                "fp.geq" => a >= b,
                "fp.eq" => a == b,
                _ => false,
            };
            Some(EvalVal::Bv(u128::from(res), 1))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::fmt::Write as _;
    use std::time::{Duration, Instant};

    use crate::tv::smt2::{TvVerdict, Z3Session, resolve_z3_bin};

    use super::super::eval::{parse_one_expr, parse_script_data};
    use super::super::probe::{BoolFacts, validate_sat_model_on_full};
    use super::super::render::render_cell_script;
    use super::super::{cell_check_cmd, solve_raw_partition_with_cutpoints};

    #[derive(Clone, Copy)]
    enum MutKind {
        None,
        FpOp,
        FpConst,
        XmmUpper,
    }

    fn def_stmt(raw: &mut String, name: &str, sort: &str, rhs: &str) {
        let _ = writeln!(
            raw,
            "(declare-const {name} {sort})\n(assert (= {name} {rhs}))"
        );
    }

    fn build_fp_xmm_gamma_fixture(
        stages: usize,
        mut_kind: MutKind,
    ) -> (String, Vec<String>, String) {
        let mut raw = String::new();
        raw.push_str(
            "(declare-const a_bits (_ BitVec 32))\n\
             (declare-const b_bits (_ BitVec 32))\n\
             (declare-const sel (_ BitVec 3))\n\
             (declare-const extra_guard (_ BitVec 32))\n\
             (assert (bvule sel #b101))\n\
             (assert (bvuge extra_guard #x00000001))\n",
        );
        def_stmt(
            &mut raw,
            "fp_a",
            "(_ FloatingPoint 8 24)",
            "((_ to_fp 8 24) a_bits)",
        );
        def_stmt(
            &mut raw,
            "fp_b",
            "(_ FloatingPoint 8 24)",
            "((_ to_fp 8 24) b_bits)",
        );
        def_stmt(
            &mut raw,
            "xmm_in",
            "(_ BitVec 128)",
            "((_ zero_extend 96) a_bits)",
        );
        def_stmt(
            &mut raw,
            "ir_g0",
            "(_ FloatingPoint 8 24)",
            "(ite (= sel #b000) (fp.add RNE fp_a fp_b) ((_ to_fp 8 24) #x3f800000))",
        );
        def_stmt(
            &mut raw,
            "asm_g0",
            "(_ FloatingPoint 8 24)",
            "(ite (= sel #b000) (fp.add RNE ((_ to_fp 8 24) ((_ extract 31 0) xmm_in)) fp_b) ((_ to_fp 8 24) #x3f800000))",
        );
        for i in 1..=stages {
            let prev = i - 1;
            let op = if i == stages && matches!(mut_kind, MutKind::FpOp) {
                "fp.sub"
            } else {
                "fp.add"
            };
            let c_hex = if i == stages && matches!(mut_kind, MutKind::FpConst) {
                "#x3f800001"
            } else {
                "#x3f800000"
            };
            let hi_lit = if i == stages && matches!(mut_kind, MutKind::XmmUpper) {
                "(_ bv1 96)"
            } else {
                "(_ bv0 96)"
            };
            def_stmt(
                &mut raw,
                &format!("ir_x{i}"),
                "(_ BitVec 128)",
                &format!("((_ zero_extend 96) (fp.to_ieee_bv ir_g{prev}))"),
            );
            def_stmt(
                &mut raw,
                &format!("asm_x{i}"),
                "(_ BitVec 128)",
                &format!("(concat {hi_lit} (fp.to_ieee_bv asm_g{prev}))"),
            );
            def_stmt(
                &mut raw,
                &format!("ir_g{i}"),
                "(_ FloatingPoint 8 24)",
                &format!(
                    "(ite (bvule sel #b010) ({op} RNE ((_ to_fp 8 24) ((_ extract 31 0) ir_x{i})) ((_ to_fp 8 24) #x3f800000)) (fp.mul RNE ((_ to_fp 8 24) ((_ extract 31 0) ir_x{i})) ((_ to_fp 8 24) {c_hex})))"
                ),
            );
            def_stmt(
                &mut raw,
                &format!("asm_g{i}"),
                "(_ FloatingPoint 8 24)",
                &format!(
                    "(ite (bvule sel #b010) (fp.add RNE ((_ to_fp 8 24) ((_ extract 31 0) asm_x{i})) ((_ to_fp 8 24) #x3f800000)) (fp.mul RNE ((_ to_fp 8 24) ((_ extract 31 0) asm_x{i})) ((_ to_fp 8 24) #x3f800000)))"
                ),
            );
        }
        let partition: Vec<String> = (0..6u8).map(|k| format!("(= sel #b{:03b})", k)).collect();
        let goal = format!(
            "(not (and (= ir_x{stages} asm_x{stages}) (= (fp.to_ieee_bv ir_g{stages}) (fp.to_ieee_bv asm_g{stages}))))"
        );
        (raw, partition, goal)
    }

    #[test]
    fn fp32_xmm_gamma_6cell_unsat_and_1byte_mutations_sat() {
        let (raw, part, goal) = build_fp_xmm_gamma_fixture(65, MutKind::None);
        let verdict = solve_raw_partition_with_cutpoints(&raw, None, 10_000, &part, &goal)
            .expect("solve fp32/xmm/gamma UNSAT")
            .expect("partition solver produced verdict");
        assert!(
            matches!(verdict, TvVerdict::ProvenEquivalent),
            "expected UNSAT, got {verdict:?}"
        );

        for kind in [MutKind::FpOp, MutKind::FpConst, MutKind::XmmUpper] {
            let (m_raw, m_part, m_goal) = build_fp_xmm_gamma_fixture(65, kind);
            let m_verdict =
                solve_raw_partition_with_cutpoints(&m_raw, None, 10_000, &m_part, &m_goal)
                    .expect("solve mutated fp32/xmm/gamma")
                    .expect("partition solver produced SAT verdict");
            assert!(
                matches!(m_verdict, TvVerdict::Counterexample(_)),
                "expected SAT Counterexample on mutation, got {m_verdict:?}"
            );
        }

        // Explicitly exercise validate_sat_model_on_full on a pruned SAT cell query.
        let (s_raw, s_part, s_goal) = build_fp_xmm_gamma_fixture(4, MutKind::FpConst);
        let combined = format!("{s_raw}(assert (and {} {s_goal}))\n", s_part[5]);
        let script = parse_script_data(&combined, true).expect("parse script");
        let cell_expr = parse_one_expr(&s_part[5]).expect("cell expr");
        let goal_expr = parse_one_expr(&s_goal).expect("goal expr");
        let subst = HashMap::new();
        let facts = BoolFacts::default();
        let (prep, skipped) = render_cell_script(
            &script, &cell_expr, &goal_expr, &subst, &facts, 2_000, false,
        );
        assert!(skipped, "extra_guard non_def should be pruned in fast cell");
        let (full_prep, _) =
            render_cell_script(&script, &cell_expr, &goal_expr, &subst, &facts, 2_000, true);
        let z3_bin = resolve_z3_bin(None).expect("resolve z3");
        let mut sess = Z3Session::spawn(&z3_bin).expect("spawn z3");
        let deadline = Instant::now() + Duration::from_millis(2_000);
        let validated = validate_sat_model_on_full(
            &script,
            None,
            &cell_expr,
            (&prep, &full_prep),
            (2_000, deadline),
            &mut sess,
        )
        .expect("validate_sat_model_on_full");
        assert!(
            validated.is_some(),
            "validate_sat_model_on_full must confirm SAT model on full script"
        );
    }

    #[test]
    fn xmm_frontier_zext96_vs_zero_soundness_knockout_and_1ms_timeout() {
        let (raw, part, _) = build_fp_xmm_gamma_fixture(1, MutKind::None);
        let goal = "(not (= ((_ extract 127 32) xmm_alias) (_ bv0 96)))";
        let combined = format!(
            "{raw}(declare-const xmm_alias (_ BitVec 128))\n(assert (= xmm_alias xmm_in))\n(assert (and {} {goal}))\n",
            part[0]
        );
        let script = parse_script_data(&combined, true).expect("parse script");
        let xmm_idx = *script.decl_map.get("xmm_in").expect("xmm_in decl");
        let alias_idx = *script.decl_map.get("xmm_alias").expect("xmm_alias decl");
        assert_eq!(script.zext_bits[xmm_idx], 96);

        let mut subst = HashMap::new();
        subst.insert(alias_idx, xmm_idx);
        let cell_expr = parse_one_expr(&part[0]).expect("cell expr");
        let goal_expr = parse_one_expr(goal).expect("goal expr");
        let facts = BoolFacts::default();

        let (good_q, _) = render_cell_script(
            &script, &cell_expr, &goal_expr, &subst, &facts, 2_000, false,
        );
        assert!(good_q.contains("((_ zero_extend 96) __cp_lo_"));
        let z3_bin = resolve_z3_bin(None).expect("resolve z3");
        let mut sess = Z3Session::spawn(&z3_bin).expect("spawn z3");
        let good_cmd = cell_check_cmd(&good_q, 2_000);
        let good_out = sess
            .run_query(&format!("{good_q}{good_cmd}"))
            .expect("z3 good");
        assert_eq!(good_out.lines().next().map(str::trim), Some("unsat"));

        // Knockout: dropping zext_bits from 96 -> 0 leaves upper 96 bits unconstrained -> SAT.
        let mut bad_script = script;
        bad_script.zext_bits[xmm_idx] = 0;
        let (bad_q, _) = render_cell_script(
            &bad_script,
            &cell_expr,
            &goal_expr,
            &subst,
            &facts,
            2_000,
            false,
        );
        assert!(!bad_q.contains("zero_extend 96"));
        let bad_cmd = cell_check_cmd(&bad_q, 2_000);
        let bad_out = sess
            .run_query(&format!("{bad_q}{bad_cmd}"))
            .expect("z3 bad");
        assert_eq!(bad_out.lines().next().map(str::trim), Some("sat"));

        // Fail-closed 1ms timeout must return Unknown("timeout").
        let to_verdict = solve_raw_partition_with_cutpoints(&raw, None, 1, &part, goal)
            .expect("1ms timeout returns Ok(Some(Unknown))")
            .expect("verdict");
        assert!(
            matches!(to_verdict, TvVerdict::Unknown(ref msg) if msg == "timeout"),
            "expected Unknown(\"timeout\"), got {to_verdict:?}"
        );
    }
}
