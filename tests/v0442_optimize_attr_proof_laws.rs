//! v0.4.42 Laws: Proof-carrying `#[optimize(speed|size|none)]` attribute parsing,
//! optimization-contract enforcement, counterfactual non-degeneracy, and live Z3
//! `QF_BV` byte-level translation validation across all three modes.

#![forbid(unsafe_code)]

use zero::cli::{
    CertifiedArtifact, CompileTarget, compile_and_verify_function, verify_x86_bundle_bytes,
};
use zero::fe::kernel_fe::{parse_rust_fn_permissive, parse_rust_kernel, parse_rust_module};
use zero::ir::{ArchProfile, BufAccess, BufDecl, ElemTy, Function, Op, OptHint, ValueDomain};
use zero::opt::{prove_and_optimize, prove_and_optimize_strip_mined};
use zero::tv::smt2::TvVerdict;

const Z3_TIMEOUT_MS: u64 = 30_000;

fn x86_code_bytes(art: &CertifiedArtifact) -> &[u8] {
    match art {
        CertifiedArtifact::X86Object(c) | CertifiedArtifact::X86Exec(c) => &c.code_bytes,
        other => panic!("expected x86 artifact, got {other:?}"),
    }
}

fn arith_src(attr: &str) -> String {
    format!(
        r#"
{attr}
pub fn opt_arith(a: u64, b: u64) -> u64 {{
    let p = a.wrapping_mul(5).wrapping_add(b.wrapping_mul(5));
    let q = p.wrapping_add(0) ^ 0;
    q.wrapping_add(a.wrapping_sub(a))
}}
"#
    )
}

fn loop_src(attr: &str) -> String {
    format!(
        r#"
{attr}
pub fn opt_loop8(x: u64) -> u64 {{
    let mut acc: u64 = 0;
    let mut i: u64 = 0;
    while i < 8 {{
        acc = acc.wrapping_add(x.wrapping_mul(3).wrapping_add(i));
        i = i.wrapping_add(1);
    }}
    acc
}}
"#
    )
}

#[test]
fn law_parse_optimize_attr_strict_and_permissive() {
    let cases = [
        ("", OptHint::Default),
        ("#[optimize(speed)]", OptHint::Speed),
        ("#[optimize(size)]", OptHint::Size),
        ("#[optimize(none)]", OptHint::None),
        (
            "#[inline]\n#[optimize(speed)]\n#[no_mangle]",
            OptHint::Speed,
        ),
        (
            "#[optimize(size)]\n#[optimize(none)]",
            OptHint::None,
        ),
    ];

    for (attr, expected) in cases {
        let src = arith_src(attr);
        let strict_fn = parse_rust_kernel(&src)
            .unwrap_or_else(|e| panic!("strict parse failed for {attr:?}: {e}"));
        assert_eq!(
            strict_fn.opt_hint, expected,
            "strict opt_hint mismatch for {attr:?}"
        );

        let perm_src = format!("#![no_std]\n{src}");
        let perm_fn = parse_rust_fn_permissive(&perm_src)
            .unwrap_or_else(|e| panic!("permissive parse failed for {attr:?}: {e}"));
        assert_eq!(
            perm_fn.opt_hint, expected,
            "permissive opt_hint mismatch for {attr:?}"
        );
    }

    let const_fn_src = "#[optimize(size)]\npub const fn cf(x: u64) -> u64 { x.wrapping_add(1) }\n";
    let cf_s = parse_rust_kernel(const_fn_src).expect("strict const fn");
    let cf_p = parse_rust_fn_permissive(const_fn_src).expect("permissive const fn");
    assert_eq!(cf_s.opt_hint, OptHint::Size);
    assert_eq!(cf_p.opt_hint, OptHint::Size);
}

#[test]
fn law_malformed_optimize_attr_fails_closed() {
    let bad_attrs = [
        "#[optimize(invalid_mode)]",
        "#[optimize()]",
        "#[optimize]",
        "#[optimize = \"speed\"]",
        "#[optimize(speed, size)]",
        "#[optimize(speed) extra]",
        "#[optimize(bogus)]\n#[optimize(speed)]",
        "#[optimize(123)]",
    ];

    for attr in bad_attrs {
        let src = arith_src(attr);
        let strict_res = parse_rust_kernel(&src);
        assert!(
            strict_res.is_err(),
            "strict parser must reject malformed {attr:?}"
        );
        let perm_res = parse_rust_fn_permissive(&src);
        assert!(
            perm_res.is_err(),
            "permissive parser must reject malformed {attr:?}"
        );
    }

    let on_struct = "#[optimize(size)]\npub struct S { pub x: u64 }\npub fn k(x: u64) -> u64 { x }\n";
    assert!(
        parse_rust_module(on_struct).is_err(),
        "strict parser must reject #[optimize] on struct"
    );

    let on_const = "#[optimize(none)]\nconst K: u64 = 7;\npub fn k(x: u64) -> u64 { x.wrapping_add(K) }\n";
    assert!(
        parse_rust_module(on_const).is_err(),
        "strict parser must reject #[optimize] on const item"
    );
}

#[test]
fn law_arith_optimize_modes_counterfactual_and_z3_qfbv_unsat() {
    let f_def = parse_rust_kernel(&arith_src("")).expect("parse default");
    let f_spd = parse_rust_kernel(&arith_src("#[optimize(speed)]")).expect("parse speed");
    let f_siz = parse_rust_kernel(&arith_src("#[optimize(size)]")).expect("parse size");
    let f_non = parse_rust_kernel(&arith_src("#[optimize(none)]")).expect("parse none");

    assert_eq!(f_def.opt_hint, OptHint::Default);
    assert_eq!(f_spd.opt_hint, OptHint::Speed);
    assert_eq!(f_siz.opt_hint, OptHint::Size);
    assert_eq!(f_non.opt_hint, OptHint::None);

    let target = CompileTarget::X86Object;
    let mut b_def =
        compile_and_verify_function(&f_def, ArchProfile::X86_64Avx2, &target).expect("def compile");
    let mut b_spd =
        compile_and_verify_function(&f_spd, ArchProfile::X86_64Avx2, &target).expect("spd compile");
    let mut b_siz =
        compile_and_verify_function(&f_siz, ArchProfile::X86_64Avx2, &target).expect("siz compile");
    let mut b_non =
        compile_and_verify_function(&f_non, ArchProfile::X86_64Avx2, &target).expect("non compile");

    let rw_def = b_def.opt.trace.steps.len();
    let rw_spd = b_spd.opt.trace.steps.len();
    let rw_non = b_non.opt.trace.steps.len();

    assert_eq!(rw_non, 0, "OptHint::None must skip all rewrite passes");
    assert!(
        rw_spd > 0,
        "OptHint::Speed must apply algebraic rewrites on opt_arith"
    );
    assert_ne!(
        rw_non, rw_spd,
        "counterfactual knockout: none vs speed rewrite count must differ"
    );
    assert_eq!(
        rw_def, rw_spd,
        "Default and Speed must share the same full optimization contract"
    );
    assert_eq!(
        x86_code_bytes(&b_def.artifact),
        x86_code_bytes(&b_spd.artifact),
        "Default and Speed must emit identical machine bytes"
    );

    for (label, bundle) in [
        ("default", &mut b_def),
        ("speed", &mut b_spd),
        ("size", &mut b_siz),
        ("none", &mut b_non),
    ] {
        let rep = verify_x86_bundle_bytes(bundle, Z3_TIMEOUT_MS)
            .unwrap_or_else(|e| panic!("Z3 QF_BV byte TV failed for {label}: {e}"));
        assert!(
            matches!(rep.verdict, TvVerdict::ProvenEquivalent),
            "{label} must prove ProvenEquivalent, got {:?}",
            rep.verdict
        );
    }
}

#[test]
fn law_loop_size_strictly_smaller_than_speed_and_all_modes_z3_unsat() {
    let f_spd = parse_rust_kernel(&loop_src("#[optimize(speed)]")).expect("parse loop speed");
    let f_siz = parse_rust_kernel(&loop_src("#[optimize(size)]")).expect("parse loop size");
    let f_non = parse_rust_kernel(&loop_src("#[optimize(none)]")).expect("parse loop none");

    assert_eq!(f_spd.opt_hint, OptHint::Speed);
    assert_eq!(f_siz.opt_hint, OptHint::Size);
    assert_eq!(f_non.opt_hint, OptHint::None);

    let target = CompileTarget::X86Object;
    let mut b_spd =
        compile_and_verify_function(&f_spd, ArchProfile::X86_64Avx2, &target).expect("loop spd");
    let mut b_siz =
        compile_and_verify_function(&f_siz, ArchProfile::X86_64Avx2, &target).expect("loop siz");
    let mut b_non =
        compile_and_verify_function(&f_non, ArchProfile::X86_64Avx2, &target).expect("loop non");

    let spd_bytes = x86_code_bytes(&b_spd.artifact).to_vec();
    let siz_bytes = x86_code_bytes(&b_siz.artifact).to_vec();

    assert_eq!(b_non.opt.trace.steps.len(), 0, "loop none must have 0 rewrites");
    assert!(
        !b_spd.opt.trace.steps.is_empty(),
        "loop speed must apply optimization rewrites"
    );
    assert_ne!(
        b_non.opt.trace.steps.len(),
        b_spd.opt.trace.steps.len(),
        "counterfactual knockout: loop none vs speed rewrites must differ"
    );
    assert!(
        siz_bytes.len() <= spd_bytes.len(),
        "size code_bytes ({}) must be <= speed code_bytes ({})",
        siz_bytes.len(),
        spd_bytes.len()
    );
    assert_ne!(
        siz_bytes, spd_bytes,
        "size (compact loop) and speed (unrolled) must emit distinct machine code"
    );
    assert!(
        siz_bytes.len() < spd_bytes.len(),
        "expected unrolled speed ({} B) > compact size ({} B)",
        spd_bytes.len(),
        siz_bytes.len()
    );

    let sm_non = prove_and_optimize_strip_mined(&f_non, ArchProfile::X86_64Avx2, 4)
        .expect("strip_mined none");
    assert_eq!(
        sm_non.trace.steps.len(),
        0,
        "strip_mined pipeline must honor OptHint::None"
    );
    let sm_siz = prove_and_optimize_strip_mined(&f_siz, ArchProfile::X86_64Avx2, 4)
        .expect("strip_mined size");
    assert_eq!(
        sm_siz.optimized.func.nodes.len(),
        b_siz.opt.optimized.func.nodes.len(),
        "strip_mined OptHint::Size must match size pipeline (no unroll/strip-mine bloat)"
    );

    for (label, bundle) in [
        ("loop_speed", &mut b_spd),
        ("loop_size", &mut b_siz),
        ("loop_none", &mut b_non),
    ] {
        let rep = verify_x86_bundle_bytes(bundle, Z3_TIMEOUT_MS)
            .unwrap_or_else(|e| panic!("Z3 QF_BV byte TV failed for {label}: {e}"));
        assert!(
            matches!(rep.verdict, TvVerdict::ProvenEquivalent),
            "{label} must prove ProvenEquivalent, got {:?}",
            rep.verdict
        );
    }
}

#[test]
fn law_opt_none_preserves_safety_verification_fail_closed() {
    let mut f = Function::new("oob_under_opt_none");
    f.opt_hint = OptHint::None;
    let bid = f.add_buf(BufDecl {
        id: 0,
        name: "buf".to_owned(),
        elem_ty: ElemTy::U64,
        lanes: 1,
        static_len: Some(4),
        access: BufAccess::ReadOnly,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    });
    let root = f.root_region;
    let idx = f.add_param("idx", ElemTy::U64, ValueDomain::range(0, 16));
    let mem = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    let load = f.push_node(root, ElemTy::U64, Op::Load { mem, buf: bid, idx });
    f.return_tys = vec![ElemTy::U64];
    f.set_results(root, vec![load]);

    let res = prove_and_optimize(&f, ArchProfile::X86_64Avx2);
    assert!(
        res.is_err(),
        "OptHint::None must still run safety checks and reject unguarded OOB load"
    );
}
