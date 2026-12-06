#![forbid(unsafe_code)]

//! Gate `G-STACK` (`v0.4.7` W2-D): bounded stack-depth guards across `kernel_fe`
//! (`Cur::else_if` iterative loop, `MAX_MATCH_ARMS = 64`, `MAX_FE_NESTING_DEPTH = 64`).

use std::fmt::Write as _;

use zero::audit::{CatalyzeOptions, catalyze_source};
use zero::fe::{
    parse_mir_module, parse_mir_module_permissive, parse_rust_fn_permissive, parse_rust_kernel,
};

fn build_match_fn(arms: usize) -> String {
    let mut s = String::from("pub fn k_match(x: i64) -> i64 {\n    match x {\n");
    for i in 0..arms {
        let _ = writeln!(s, "        {i} => {},", i + 1);
    }
    s.push_str("        _ => 0,\n    }\n}\n");
    s
}

fn build_else_if_fn(branches: usize) -> String {
    let mut s = String::from("pub fn k_elseif(x: i64) -> i64 {\n    if x == 0 {\n        1\n");
    for i in 1..branches {
        let _ = writeln!(s, "    }} else if x == {i} {{\n        {}", i + 1);
    }
    s.push_str("    } else {\n        0\n    }\n}\n");
    s
}

fn build_nested_paren_expr_fn(depth: usize) -> String {
    let mut s = String::from("pub fn k_expr(x: i64) -> i64 {\n    ");
    for _ in 0..depth {
        s.push('(');
    }
    s.push_str("x + 1i64");
    for _ in 0..depth {
        s.push(')');
    }
    s.push_str("\n}\n");
    s
}

fn build_nested_prefix_fn(depth: usize) -> String {
    let mut s = String::from("pub fn k_prefix(x: i64) -> i64 {\n    ");
    for _ in 0..depth {
        s.push('-');
    }
    s.push_str("x\n}\n");
    s
}

fn build_nested_if_fn(depth: usize) -> String {
    let mut s = String::from("pub fn k_nested_if(x: i64) -> i64 {\n");
    for _ in 0..depth {
        s.push_str("if x > 0 {\n");
    }
    s.push_str("x");
    for _ in 0..depth {
        s.push_str("\n} else { 0 }");
    }
    s.push_str("\n}\n");
    s
}

#[test]
fn g_stack_bounded_match_arms_good_vs_sin() {
    let small_src = build_match_fn(4);
    let mid_src = build_match_fn(16);
    let over_cap_src = build_match_fn(65);
    let huge_src = build_match_fn(3_000);

    let small_match = parse_rust_fn_permissive(&small_src);
    let mid_match = parse_rust_fn_permissive(&mid_src);
    let over_cap_match = parse_rust_fn_permissive(&over_cap_src);
    let huge_match = parse_rust_fn_permissive(&huge_src);

    assert!(
        small_match.is_ok(),
        "4-arm match should lower: {small_match:?}"
    );
    assert!(small_match.as_ref().unwrap().validate().is_ok());
    assert!(
        mid_match.is_ok(),
        "16-arm match should lower: {mid_match:?}"
    );
    assert!(over_cap_match.is_err(), "65-arm match must fail closed");
    assert!(huge_match.is_err(), "3,000-arm match must fail closed");
    assert!(
        huge_match
            .as_ref()
            .unwrap_err()
            .message
            .contains("match_arms_exceeded"),
        "expected match_arms_exceeded error, got {:?}",
        huge_match.as_ref().unwrap_err()
    );
    assert_ne!(small_match.is_ok(), huge_match.is_ok());

    let cat = catalyze_source(
        "huge_match.rs",
        &huge_src,
        &CatalyzeOptions::external_audit(),
    );
    assert_eq!(cat.tcb_compiled_fns, 0);
    assert!(cat.tiers_conserved());
    assert_eq!(cat.proven_fns, 1);
}

#[test]
fn g_stack_iterative_else_if_good_vs_sin() {
    let small_src = build_else_if_fn(8);
    let huge_src = build_else_if_fn(3_000);

    let small_perm = parse_rust_fn_permissive(&small_src);
    let huge_perm = parse_rust_fn_permissive(&huge_src);
    assert!(
        small_perm.is_ok(),
        "8-branch else-if perm should lower: {small_perm:?}"
    );
    assert!(small_perm.as_ref().unwrap().validate().is_ok());
    assert!(
        huge_perm.is_err(),
        "3,000-branch else-if perm must fail closed"
    );
    assert_ne!(small_perm.is_ok(), huge_perm.is_ok());

    let small_strict = parse_rust_kernel(&small_src);
    let huge_strict = parse_rust_kernel(&huge_src);
    assert!(
        small_strict.is_ok(),
        "8-branch else-if strict should lower: {small_strict:?}"
    );
    assert!(small_strict.as_ref().unwrap().validate().is_ok());
    assert!(
        huge_strict.is_err(),
        "3,000-branch else-if strict must fail closed"
    );
    assert_ne!(small_strict.is_ok(), huge_strict.is_ok());
}

#[test]
fn g_stack_deep_expr_and_nesting_good_vs_sin() {
    let small_expr_src =
        "pub fn k_small_expr(x: i64) -> i64 {\n    ((((x + 1i64) * 2i64) - 3i64) ^ 4i64)\n}\n";
    let deep_paren_src = build_nested_paren_expr_fn(512);
    let deep_prefix_src = build_nested_prefix_fn(512);
    let deep_if_src = build_nested_if_fn(512);

    let small_perm = parse_rust_fn_permissive(small_expr_src);
    let deep_paren_perm = parse_rust_fn_permissive(&deep_paren_src);
    let deep_prefix_perm = parse_rust_fn_permissive(&deep_prefix_src);
    let deep_if_perm = parse_rust_fn_permissive(&deep_if_src);

    assert!(small_perm.is_ok(), "moderate nested expr perm should pass");
    assert!(
        deep_paren_perm.is_err(),
        "512-deep paren expr perm must fail closed"
    );
    assert!(
        deep_prefix_perm.is_err(),
        "512-deep prefix perm must fail closed"
    );
    assert!(
        deep_if_perm.is_err(),
        "512-deep nested if perm must fail closed"
    );
    assert_ne!(small_perm.is_ok(), deep_paren_perm.is_ok());

    let small_strict = parse_rust_kernel(small_expr_src);
    let deep_paren_strict = parse_rust_kernel(&deep_paren_src);
    let deep_prefix_strict = parse_rust_kernel(&deep_prefix_src);
    let deep_if_strict = parse_rust_kernel(&deep_if_src);

    assert!(
        small_strict.is_ok(),
        "moderate nested expr strict should pass"
    );
    assert!(
        deep_paren_strict.is_err(),
        "512-deep paren expr strict must fail closed"
    );
    assert!(
        deep_prefix_strict.is_err(),
        "512-deep prefix strict must fail closed"
    );
    assert!(
        deep_if_strict.is_err(),
        "512-deep nested if strict must fail closed"
    );
    assert_ne!(small_strict.is_ok(), deep_paren_strict.is_ok());
}

#[test]
fn g_stack_mixed_moderate_control_flow_succeeds() {
    let src = r#"
pub fn k_mixed(xs: &[i64], mode: i64) -> i64 {
    let mut acc: i64 = 0;
    for i in 0..xs.len() {
        let v = xs[i];
        let delta = match mode {
            0 => if v > 0 { v } else if v < -10 { -v } else { 1 },
            1 => v * 2,
            2 => v + 3,
            _ => 0,
        };
        acc = acc.wrapping_add(delta);
    }
    acc
}
"#;
    let f = parse_rust_fn_permissive(src).expect("moderate mixed kernel must lower");
    assert!(f.validate().is_ok());
}

fn build_mir_switch_fn(arms: usize) -> String {
    let mut s = String::from(
        "fn k_mir_switch(_1: i64) -> i64 {\n    let mut _0: i64;\n    bb0: {\n        switchInt(copy _1) -> [",
    );
    for i in 0..arms {
        let _ = write!(s, "{i}: bb{}, ", i + 1);
    }
    let def_bb = arms + 1;
    let ret_bb = arms + 2;
    let _ = writeln!(s, "otherwise: bb{def_bb}];\n    }}");
    for i in 0..arms {
        let bb = i + 1;
        let _ = writeln!(
            s,
            "    bb{bb}: {{\n        _0 = const {}_i64;\n        goto -> bb{ret_bb};\n    }}",
            i + 1
        );
    }
    let _ = writeln!(
        s,
        "    bb{def_bb}: {{\n        _0 = const 0_i64;\n        goto -> bb{ret_bb};\n    }}"
    );
    let _ = writeln!(s, "    bb{ret_bb}: {{\n        return;\n    }}\n}}");
    s
}

#[test]
fn g_stack_mir_bridge_switch_int_good_vs_sin() {
    let small_mir = build_mir_switch_fn(4);
    let huge_mir = build_mir_switch_fn(3_000);

    let small_strict = parse_mir_module(&small_mir);
    let huge_strict = parse_mir_module(&huge_mir);
    assert!(
        small_strict.is_ok(),
        "4-arm MIR SwitchInt strict should pass: {small_strict:?}"
    );
    assert!(small_strict.as_ref().unwrap().validate().is_ok());
    assert!(
        huge_strict.is_err(),
        "3,000-arm MIR SwitchInt strict must fail closed"
    );
    assert!(
        huge_strict
            .as_ref()
            .unwrap_err()
            .message
            .contains("mir_switch_arms_exceeded"),
        "expected mir_switch_arms_exceeded, got {:?}",
        huge_strict.as_ref().unwrap_err()
    );
    assert_ne!(small_strict.is_ok(), huge_strict.is_ok());

    let small_perm = parse_mir_module_permissive(&small_mir);
    let huge_perm = parse_mir_module_permissive(&huge_mir);
    assert!(
        small_perm.is_ok(),
        "4-arm MIR SwitchInt perm should pass: {small_perm:?}"
    );
    assert!(
        huge_perm.is_err(),
        "3,000-arm MIR SwitchInt perm must fail closed"
    );
    assert_ne!(small_perm.is_ok(), huge_perm.is_ok());
}
