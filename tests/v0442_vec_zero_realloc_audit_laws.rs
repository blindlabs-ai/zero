//! Laws and counterfactual knockout tests for `zero::audit::lint::alloc_audit`.

#![forbid(unsafe_code)]

use std::path::Path;

use zero::audit::lint::{
    AllocAuditKind, audit_vec_zero_realloc_dir, audit_vec_zero_realloc_source,
    try_into_boxed_slice_no_realloc,
};

#[test]
fn cf_unsized_into_boxed_slice_vs_with_capacity() {
    let bad_src = r#"
fn build_bad(xs: &[u64]) -> Box<[u64]> {
    let mut v = Vec::new();
    for &x in xs {
        v.push(x);
    }
    v.into_boxed_slice()
}
"#;
    let good_src = r#"
fn build_good(xs: &[u64]) -> Box<[u64]> {
    let mut v = Vec::with_capacity(xs.len());
    for &x in xs {
        v.push(x);
    }
    v.into_boxed_slice()
}
"#;
    let bad_findings = audit_vec_zero_realloc_source("bad.rs", bad_src);
    let good_findings = audit_vec_zero_realloc_source("good.rs", good_src);

    assert_ne!(bad_findings.len(), good_findings.len());
    assert!(
        bad_findings
            .iter()
            .any(|f| f.kind == AllocAuditKind::UnsizedIntoBoxedSlice && f.var_name == "v"),
        "expected UnsizedIntoBoxedSlice on bad_src, got: {bad_findings:?}"
    );
    assert!(
        good_findings.is_empty(),
        "expected 0 findings on with_capacity version, got: {good_findings:?}"
    );
}

#[test]
fn cf_extend_unsized_into_boxed_slice_vs_reserve_exact_and_shrink_and_macro() {
    let bad_extend = r#"
fn bad_ext(xs: &[u8]) -> Box<[u8]> {
    let mut v = Vec::new();
    v.extend_from_slice(xs);
    v.into_boxed_slice()
}
"#;
    let bad_reserve_only = r#"
fn bad_res(xs: &[u8]) -> Box<[u8]> {
    let mut v = Vec::new();
    v.reserve(xs.len());
    v.extend(xs.iter().copied());
    v.into_boxed_slice()
}
"#;
    let good_reserve_exact = r#"
fn ok_exact(xs: &[u8]) -> Box<[u8]> {
    let mut v = Vec::new();
    v.reserve_exact(xs.len());
    v.extend_from_slice(xs);
    v.into_boxed_slice()
}
"#;
    let good_shrink = r#"
fn ok_shrink(xs: &[u8]) -> Box<[u8]> {
    let mut v = Vec::new();
    v.extend_from_slice(xs);
    v.shrink_to_fit();
    v.into_boxed_slice()
}
"#;
    let good_macro = r#"
fn ok_macro(n: usize) -> Box<[u64]> {
    let v = vec![0u64; n];
    v.into_boxed_slice()
}
"#;

    let f_bad_ext = audit_vec_zero_realloc_source("bad_ext.rs", bad_extend);
    let f_bad_res = audit_vec_zero_realloc_source("bad_res.rs", bad_reserve_only);
    let f_ok_exact = audit_vec_zero_realloc_source("ok_exact.rs", good_reserve_exact);
    let f_ok_shrink = audit_vec_zero_realloc_source("ok_shrink.rs", good_shrink);
    let f_ok_macro = audit_vec_zero_realloc_source("ok_macro.rs", good_macro);

    assert_ne!(f_bad_ext.len(), f_ok_exact.len());
    assert_ne!(f_bad_res.len(), f_ok_exact.len());
    assert_eq!(f_bad_ext.len(), 1);
    assert_eq!(f_bad_ext[0].kind, AllocAuditKind::UnsizedIntoBoxedSlice);
    assert_eq!(f_bad_res.len(), 1);
    assert_eq!(f_bad_res[0].kind, AllocAuditKind::UnsizedIntoBoxedSlice);
    assert!(f_ok_exact.is_empty(), "got: {f_ok_exact:?}");
    assert!(f_ok_shrink.is_empty(), "got: {f_ok_shrink:?}");
    assert!(f_ok_macro.is_empty(), "got: {f_ok_macro:?}");
}

#[test]
fn cf_loop_unbounded_vec_push_vs_preallocated() {
    let bad_for = r#"
fn push_for(n: usize) -> Vec<usize> {
    let mut out = Vec::new();
    for i in 0..n {
        out.push(i);
    }
    out
}
"#;
    let bad_while = r#"
fn push_while(mut n: usize) -> Vec<usize> {
    let mut out = Vec::new();
    while n > 0 {
        out.push(n);
        n -= 1;
    }
    out
}
"#;
    let bad_loop = r#"
fn push_loop(mut n: usize) -> Vec<usize> {
    let mut out = Vec::new();
    loop {
        if n == 0 {
            break;
        }
        out.push(n);
        n -= 1;
    }
    out
}
"#;
    let good_cap = r#"
fn push_cap(n: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(i);
    }
    out
}
"#;
    let good_reserve = r#"
fn push_reserve(n: usize) -> Vec<usize> {
    let mut out = Vec::new();
    out.reserve(n);
    for i in 0..n {
        out.push(i);
    }
    out
}
"#;
    let f_for = audit_vec_zero_realloc_source("for.rs", bad_for);
    let f_while = audit_vec_zero_realloc_source("while.rs", bad_while);
    let f_loop = audit_vec_zero_realloc_source("loop.rs", bad_loop);
    let f_cap = audit_vec_zero_realloc_source("cap.rs", good_cap);
    let f_res = audit_vec_zero_realloc_source("res.rs", good_reserve);

    assert_ne!(f_for.len(), f_cap.len());
    assert_ne!(f_while.len(), f_cap.len());
    assert_ne!(f_loop.len(), f_cap.len());
    assert_eq!(f_for.len(), 1);
    assert_eq!(f_for[0].kind, AllocAuditKind::LoopUnboundedVecPush);
    assert_eq!(f_for[0].var_name, "out");
    assert_eq!(f_while.len(), 1);
    assert_eq!(f_while[0].kind, AllocAuditKind::LoopUnboundedVecPush);
    assert_eq!(f_loop.len(), 1);
    assert_eq!(f_loop[0].kind, AllocAuditKind::LoopUnboundedVecPush);
    assert!(f_cap.is_empty(), "got: {f_cap:?}");
    assert!(f_res.is_empty(), "got: {f_res:?}");
}

#[test]
fn comment_and_string_literal_immunity() {
    let src = r##"
fn clean_doc_and_strings() -> usize {
    // let mut v = Vec::new(); v.push(1); v.into_boxed_slice();
    // for i in 0..10 { v.push(i); }
    /* let mut w = Vec::new();
       for j in 0..5 { w.push(j); }
       w.into_boxed_slice(); */
    /* nested /* let mut nested = Vec::new(); nested.push(1); nested.into_boxed_slice(); */ end */
    let s1 = "let mut a = Vec::new(); a.push(1); a.into_boxed_slice();";
    let s2 = "let mut b = Vec::new(); for i in 0..4 { b.push(i); }";
    let s3 = r#"let mut c = Vec::new(); c.push(9); c.into_boxed_slice();"#;
    let s4 = b"let mut d = Vec::new(); d.push(2); d.into_boxed_slice();";
    s1.len() + s2.len() + s3.len() + s4.len()
}
"##;
    let findings = audit_vec_zero_realloc_source("comments.rs", src);
    assert!(
        findings.is_empty(),
        "comments and strings must produce 0 findings, got: {findings:?}"
    );
}

#[test]
fn hrtb_shadowing_and_qualified_path_edges() {
    let hrtb_clean = r#"
fn apply<F>(f: F) where F: for<'a> Fn(&'a [u8]) {
    let mut v: Vec<u8> = Vec::new();
    v.push(1);
    let _ = f;
}
"#;
    let shadow_bad = r#"
fn shadow(n: usize) -> Box<[u64]> {
    let mut v = Vec::new();
    v.push(1);
    let v = v.into_boxed_slice();
    let _ = n;
    v
}
"#;
    let shadow_safe_inner = r#"
fn shadow_inner(n: usize) -> Box<[u64]> {
    let mut v = std::vec::Vec::<u64>::new();
    {
        let mut v = std::vec::Vec::<u64>::with_capacity(n);
        for i in 0..n {
            v.push(i as u64);
        }
        let _ = v.into_boxed_slice();
    }
    v.push(42);
    v.into_boxed_slice()
}
"#;
    let f_hrtb = audit_vec_zero_realloc_source("hrtb.rs", hrtb_clean);
    let f_shadow_bad = audit_vec_zero_realloc_source("shadow_bad.rs", shadow_bad);
    let f_shadow_inner = audit_vec_zero_realloc_source("shadow_inner.rs", shadow_safe_inner);

    assert!(f_hrtb.is_empty(), "HRTB for<'a> must not trigger loop mode: {f_hrtb:?}");
    assert_eq!(f_shadow_bad.len(), 1, "expected shadow tail finding: {f_shadow_bad:?}");
    assert_eq!(f_shadow_bad[0].kind, AllocAuditKind::UnsizedIntoBoxedSlice);
    assert_eq!(f_shadow_inner.len(), 1, "expected only outer v finding: {f_shadow_inner:?}");
    assert_eq!(f_shadow_inner[0].kind, AllocAuditKind::UnsizedIntoBoxedSlice);
}

#[test]
fn runtime_try_into_boxed_slice_no_realloc_pointer_identity_and_slack_knockout() {
    let mut exact = Vec::with_capacity(8);
    for i in 0u64..8 {
        exact.push(i * 3 + 1);
    }
    let ptr_before = exact.as_ptr();
    assert_eq!(exact.len(), exact.capacity());
    let ok_res = try_into_boxed_slice_no_realloc(exact);
    assert!(ok_res.is_ok());
    let boxed = ok_res.expect("exact-capacity vec must convert");
    assert_eq!(boxed.as_ptr(), ptr_before);
    assert_eq!(boxed.len(), 8);

    let mut slack = Vec::with_capacity(8);
    for i in 0u64..3 {
        slack.push(i);
    }
    let slack_ptr_before = slack.as_ptr();
    assert_ne!(slack.len(), slack.capacity());
    let err_res = try_into_boxed_slice_no_realloc(slack);
    assert_ne!(err_res.is_ok(), true);
    let returned = err_res.expect_err("slack-capacity vec must be rejected");
    assert_eq!(returned.as_ptr(), slack_ptr_before);
    assert_eq!(returned.len(), 3);
    assert_eq!(returned.capacity(), 8);
}

#[test]
fn live_self_audit_tcb_zero_unsized_into_boxed_slice() {
    let tcb_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/tcb");
    let report = audit_vec_zero_realloc_dir(&tcb_dir).expect("tcb dir audit must succeed");
    assert!(report.files_scanned > 0, "expected to scan src/tcb files");
    let unsized_count = report.unsized_into_boxed_slice_count();
    assert_eq!(
        unsized_count, 0,
        "src/tcb/ must have 0 UnsizedIntoBoxedSlice findings, got: {:?}",
        report
            .findings
            .iter()
            .filter(|f| f.kind == AllocAuditKind::UnsizedIntoBoxedSlice)
            .collect::<Vec<_>>()
    );
}
