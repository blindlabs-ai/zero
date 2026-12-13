#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;

use zero::cli::cargo_wrap::bridge::BridgeFnSpec;
use zero::cli::cargo_wrap::bridge_emit::emit_hybrid_body;

fn make_two_buf_spec(fn_name: &str, ret_ty: &str, cutoff: usize, has_post: bool) -> BridgeFnSpec {
    BridgeFnSpec {
        fn_name: fn_name.to_owned(),
        symbol_name: format!("__zw_{fn_name}"),
        extern_decl: format!(
            "fn __zw_{fn_name}(a: *const u8, la: u64, b: *const u8, lb: u64) -> {ret_ty};"
        ),
        call_args: "a.as_ptr(), a.len() as u64, b.as_ptr(), b.len() as u64".to_owned(),
        ret_expr: format!("__zw_{fn_name}(a.as_ptr(), a.len() as u64, b.as_ptr(), b.len() as u64)"),
        rust_ret_ty: ret_ty.to_owned(),
        bridge_params: "a: &[u8], b: &[u8]".to_owned(),
        bridge_param_names: vec!["a".to_owned(), "b".to_owned()],
        hybrid_call_args: "a, b".to_owned(),
        hybrid_guard: Some(("a.len().min(b.len())".to_owned(), cutoff)),
        bound_ret_by_guard_len: false,
        has_post_epilogue: has_post,
        pair_struct: None,
        inline_binds: Vec::new(),
    }
}

fn make_single_buf_spec(
    fn_name: &str,
    params: &str,
    arg: &str,
    ret_ty: &str,
    cutoff: usize,
    bound_ret: bool,
) -> BridgeFnSpec {
    BridgeFnSpec {
        fn_name: fn_name.to_owned(),
        symbol_name: format!("__zw_{fn_name}"),
        extern_decl: format!("fn __zw_{fn_name}(p: *const u8, len: u64) -> {ret_ty};"),
        call_args: format!("{arg}.as_ptr(), {arg}.len() as u64"),
        ret_expr: format!("__zw_{fn_name}({arg}.as_ptr(), {arg}.len() as u64)"),
        rust_ret_ty: ret_ty.to_owned(),
        bridge_params: params.to_owned(),
        bridge_param_names: vec![arg.to_owned()],
        hybrid_call_args: arg.to_owned(),
        hybrid_guard: Some((format!("{arg}.len()"), cutoff)),
        bound_ret_by_guard_len: bound_ret,
        has_post_epilogue: false,
        pair_struct: None,
        inline_binds: Vec::new(),
    }
}

#[test]
fn law1_bitwise_mask_vs_min_cutoff_counterfactual_non_degeneracy() {
    let zip_i32_body = "{ let mut acc = 0i32; for (x, y) in a.iter().zip(b) { acc += (*x as i32) * (*y as i32); } acc }";
    let i32_spec = make_two_buf_spec("vec_dot_i32", "i32", 32, false);
    let masked = emit_hybrid_body(Some("__zw_b"), 0, &i32_spec, zip_i32_body, true).expect("mask");
    let unmasked =
        emit_hybrid_body(Some("__zw_b"), 0, &i32_spec, zip_i32_body, false).expect("min");

    assert!(
        masked.contains("(a.len() >= 32) & (b.len() >= 32)"),
        "mask_cutoff=true must emit bitwise &: {masked}"
    );
    assert!(
        !masked.contains("a.len().min(b.len()) >= 32"),
        "mask_cutoff=true must not serialize via .min(): {masked}"
    );
    assert!(
        unmasked.contains("a.len().min(b.len()) >= 32"),
        "mask_cutoff=false must preserve .min() CSE for zip fallback: {unmasked}"
    );
    assert!(
        !unmasked.contains("(a.len() >= 32) & (b.len() >= 32)"),
        "mask_cutoff=false must not emit dual compares before zip fallback: {unmasked}"
    );
    assert_ne!(masked, unmasked);
    assert_ne!(masked.contains(".min("), unmasked.contains(".min("));
    assert_ne!(masked.contains(") & ("), unmasked.contains(") & ("));

    let bool_spec = make_two_buf_spec("slice_eq_like", "bool", 32, false);
    let bool_body = "{ a == b }";
    let bool_unmasked =
        emit_hybrid_body(Some("__zw_b"), 1, &bool_spec, bool_body, false).expect("bool_min");
    let bool_masked =
        emit_hybrid_body(Some("__zw_b"), 1, &bool_spec, bool_body, true).expect("bool_mask");
    assert!(bool_unmasked.contains("a.len().min(b.len()) >= 32"));
    assert!(bool_masked.contains("(a.len() >= 32) & (b.len() >= 32)"));
    assert_ne!(bool_unmasked, bool_masked);
}

#[test]
fn law2_cold_shrink_wrap_and_zw_slow_isolation_counterfactuals() {
    let contains_spec = make_single_buf_spec("scan_set", "s: &str", "s", "bool", 4, false);
    let contains_body = "{ s.chars().all(|c| TABLE.contains(c)) }";
    let contains_safe =
        emit_hybrid_body(Some("__zw_b"), 0, &contains_spec, contains_body, false).expect("cs");
    let contains_unsafe =
        emit_hybrid_body(None, 0, &contains_spec, contains_body, false).expect("cu");

    assert!(!contains_safe.contains("__zw_cold"));
    assert!(contains_safe.contains("#[inline(never)] fn __zw_slow(s: &str) -> bool"));
    assert!(contains_unsafe.contains("unsafe extern \"C\" { #[cold] "));
    assert!(!contains_unsafe.contains("__zw_fast"));
    assert!(contains_unsafe.contains("#[inline(never)] fn __zw_slow(s: &str) -> bool"));

    let scan_spec = make_single_buf_spec("scan_idx", "b: &[u8]", "b", "usize", 16, true);
    let scan_body =
        "{ for (i, &x) in b.iter().enumerate() { if x == b'-' { return i; } } b.len() }";
    let scan_unsafe = emit_hybrid_body(None, 1, &scan_spec, scan_body, false).expect("su");
    assert!(scan_unsafe.contains("unsafe extern \"C\" { #[cold] "));
    assert!(!scan_unsafe.contains("__zw_fast"));
    assert!(!scan_unsafe.contains("__zw_slow"));
    assert_ne!(
        contains_unsafe.contains("__zw_slow"),
        scan_unsafe.contains("__zw_slow")
    );
}

#[test]
fn law3_bridge_tissue_size_zero_hardcoding_and_hygiene_gates() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/cli/cargo_wrap");
    let files = ["bridge_emit.rs", "bridge_epilogue.rs", "bridge_tokens.rs"];
    let forbidden_crate_fn_tokens = [
        "charset",
        "utf7_",
        "xml_no_std",
        "is_whitespace_str",
        "dot_similarity",
        "euclid_similarity",
        "xor_popcnt",
        "qrcodegen",
        "is_alphanumeric",
        "ureq_proto",
        "find_crlf",
        "structmeta",
        "binfarce",
    ];
    let clamp_lit = ["cl", "amp("].concat();
    let ignore_lit = ["#[ig", "nore]"].concat();

    for fname in files {
        let path = root.join(fname);
        let bytes = fs::read(&path).expect("read bridge file");
        assert!(
            bytes.len() < 15_000,
            "{fname} exceeded 15,000 B ceiling: {} B",
            bytes.len()
        );
        assert!(
            bytes.iter().all(|&b| b.is_ascii()),
            "{fname} contains non-ASCII byte"
        );
        let text = String::from_utf8(bytes).expect("utf8");
        assert!(
            !text.contains(&clamp_lit),
            "{fname} must not contain clamp literal"
        );
        assert!(
            !text.contains(&ignore_lit),
            "{fname} must not contain ignore attr"
        );
        let lower = text.to_ascii_lowercase();
        for tok in forbidden_crate_fn_tokens {
            assert!(
                !lower.contains(tok),
                "{fname} hardcoded crate/fn token `{tok}`"
            );
        }
    }
}
