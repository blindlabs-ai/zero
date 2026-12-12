#![forbid(unsafe_code)]

use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use zero::cli::cargo_wrap::bridge::BridgeFnSpec;
use zero::cli::cargo_wrap::bridge_emit::emit_hybrid_body;
use zero::cli::cargo_wrap::epilogue::factor_post_epilogue;
use zero::cli::offload_tier::{
    compile_and_classify_native_elf, compute_0d_dispatch_cost, compute_hybrid_cutoff_elems,
    hybrid_cutoff_elems_decoupled,
};
use zero::fe::mir_bridge::parse_mir_crate_text;
use zero::ir::{ElemTy, Function, RvsdgModule};
use zero::opt::aegraph_elab::{ElabConfig, elaborate_function_with_config};
use zero::opt::chordal_ra;
use zero::opt::scc_inline::{InlineBudget, inline_pure_dag};
use zero::opt::struct_soa::collapse_pure_gammas_and_hoist_bounds;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn compile_crate_mir(name: &str, src: &str) -> RvsdgModule {
    let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let root = std::env::temp_dir().join(format!("zero_w11a_{n}_{}", std::process::id()));
    fs::create_dir_all(&root).expect("mkdir");
    let rs = root.join("lib.rs");
    let mir = root.join("out.mir");
    fs::write(&rs, src).expect("write rs");
    let out = Command::new("rustc")
        .args([
            "--crate-type",
            "lib",
            "--crate-name",
            name,
            "--edition",
            "2021",
            "--emit=mir",
            "-C",
            "opt-level=0",
            "-C",
            "overflow-checks=off",
            "-A",
            "warnings",
            "-o",
            mir.to_str().unwrap(),
            rs.to_str().unwrap(),
        ])
        .output()
        .expect("run rustc");
    assert!(
        out.status.success(),
        "rustc failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mir_text = fs::read_to_string(&mir).expect("read mir");
    let _ = fs::remove_dir_all(&root);
    let pairs = parse_mir_crate_text(&mir_text).expect("parse mir");
    RvsdgModule {
        name: name.to_owned(),
        functions: pairs.into_iter().map(|(_, f)| f).collect(),
        entry: 0,
    }
}

fn prep(orig_mod: &RvsdgModule, fid: usize) -> Function {
    let budget = InlineBudget {
        max_callee_nodes: 256,
        max_depth: 4,
        max_module_growth: 65536 / 16,
        ..InlineBudget::default()
    };
    let mut work_mod = orig_mod.clone();
    work_mod.entry = fid;
    let _ = inline_pure_dag(&mut work_mod, fid, budget).expect("inline_pure_dag");
    let mut cur = work_mod.functions[fid].clone();
    chordal_ra::apply_pre_ra_collapse(&mut cur, None, None);
    collapse_pure_gammas_and_hoist_bounds(&mut cur);
    let elab = elaborate_function_with_config(&cur, ElabConfig::default()).expect("elaborate");
    if elab.func != cur {
        cur = elab.func;
    }
    chordal_ra::apply_pre_ra_collapse(&mut cur, None, None);
    cur
}

fn make_spec(
    fn_name: &str,
    params: &str,
    param_names: &[&str],
    call_args: &str,
    guard: (&str, usize),
    rust_ret_ty: &str,
    has_post_epilogue: bool,
    bound_ret_by_guard_len: bool,
    pair_struct: Option<&'static str>,
) -> BridgeFnSpec {
    BridgeFnSpec {
        fn_name: fn_name.to_owned(),
        symbol_name: format!("__zw_{fn_name}"),
        extern_decl: format!("fn __zw_{fn_name}(p: *const u8, l: u64) -> {rust_ret_ty};"),
        call_args: format!("{call_args}.as_ptr(), {call_args}.len() as u64"),
        ret_expr: format!("__zw_{fn_name}({call_args}.as_ptr(), {call_args}.len() as u64)"),
        rust_ret_ty: rust_ret_ty.to_owned(),
        bridge_params: params.to_owned(),
        bridge_param_names: param_names.iter().map(|s| (*s).to_owned()).collect(),
        hybrid_call_args: call_args.to_owned(),
        hybrid_guard: Some((guard.0.to_owned(), guard.1)),
        bound_ret_by_guard_len,
        has_post_epilogue,
        pair_struct,
        inline_binds: Vec::new(),
    }
}

#[test]
fn law1_has_slow_loop_contains_only_and_zero_d0_soundness_counterfactuals() {
    let utf7_spec = make_spec(
        "utf7_base64_up_to",
        "bytes: &[u8]",
        &["bytes"],
        "bytes",
        ("bytes.len()", 16),
        "usize",
        false,
        true,
        None,
    );
    let utf7_body = r#"{
    for (i, &byte) in bytes.into_iter().enumerate() {
        match byte {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'+' | b'/' => {}
            _ => return i,
        }
    }
    bytes.len()
}"#;
    let utf7_emitted =
        emit_hybrid_body(Some("__zw_b"), 0, &utf7_spec, utf7_body, false).expect("utf7");
    assert!(
        !utf7_emitted.contains("__zw_slow"),
        "non-.contains() for-loop must NOT wrap fallback in __zw_slow: {utf7_emitted}"
    );
    assert!(
        !utf7_emitted.contains("== 0"),
        "bound_ret_by_guard_len scan must NOT emit d=0 early return: {utf7_emitted}"
    );

    let dot_i32_spec = make_spec(
        "dot_bytes_i32",
        "v1: &[u8], v2: &[u8]",
        &["v1", "v2"],
        "v1, v2",
        ("v1.len().min(v2.len())", 32),
        "i32",
        false,
        false,
        None,
    );
    let dot_i32_body = r#"{
    let mut dot = 0i32;
    for (a, b) in v1.iter().zip(v2) {
        dot += i32::from(*a) * i32::from(*b);
    }
    dot
}"#;
    let dot_i32_emitted =
        emit_hybrid_body(Some("__zw_b"), 1, &dot_i32_spec, dot_i32_body, false).expect("dot_i32");
    assert!(
        !dot_i32_emitted.contains("__zw_slow"),
        "dot_bytes_i32 must NOT emit __zw_slow: {dot_i32_emitted}"
    );
    assert!(
        !dot_i32_emitted.contains("if __zw_n == 0"),
        "non-epilogue integer reduction must NOT emit d=0 early return: {dot_i32_emitted}"
    );

    let xp_spec = make_spec(
        "xor_popcnt_u64",
        "v1: &[u64], v2: &[u64]",
        &["v1", "v2"],
        "v1, v2",
        ("v1.len().min(v2.len())", 8),
        "usize",
        false,
        false,
        None,
    );
    let xp_body = r#"{
    let mut r = 0usize;
    for (&b1, &b2) in v1.iter().zip(v2.iter()) {
        r += (b1 ^ b2).count_ones() as usize;
    }
    r
}"#;
    let xp_emitted = emit_hybrid_body(Some("__zw_b"), 2, &xp_spec, xp_body, false).expect("xp");
    assert!(!xp_emitted.contains("__zw_slow"));
    assert!(!xp_emitted.contains("if __zw_n == 0"));

    // Real .contains( leaf still emits #[inline(never)] fn __zw_slow (counterfactual assert_ne!).
    let contains_spec = make_spec(
        "is_alphanumeric",
        "text: &str",
        &["text"],
        "text",
        ("text.len()", 4),
        "bool",
        false,
        false,
        None,
    );
    let contains_body = "{ text.chars().all(|c| ALPHANUMERIC_CHARSET.contains(c)) }";
    let contains_emitted =
        emit_hybrid_body(Some("__zw_b"), 3, &contains_spec, contains_body, false).expect("cont");
    assert!(
        contains_emitted.contains("#[inline(never)] fn __zw_slow(text: &str) -> bool"),
        ".contains( leaf must still isolate __zw_slow: {contains_emitted}"
    );
    assert_ne!(
        utf7_emitted.contains("__zw_slow"),
        contains_emitted.contains("__zw_slow")
    );

    // Positive zero_d0_ret_expr cases for f32 post-epilogue: (acc as f32), -(acc as f32), .iter().sum.
    let dot_f32_spec = make_spec(
        "dot_bytes",
        "v1: &[u8], v2: &[u8]",
        &["v1", "v2"],
        "v1, v2",
        ("v1.len().min(v2.len())", 32),
        "f32",
        true,
        false,
        None,
    );
    let mut dot_f32_pos = String::new();
    for pos_body in [
        "{ let mut dot = 0; for (a, b) in v1.iter().zip(v2) { dot += i32::from(*a) * i32::from(*b); } (dot as f32) }",
        "{ let mut dot = 0; for (a, b) in v1.iter().zip(v2) { dot += i32::from(*a) * i32::from(*b); } -(dot as f32) }",
        "{ v1.iter().zip(v2).map(|(a, b)| i32::from(*a) * i32::from(*b)).sum::<i32>() as f32 }",
        "{ -(v1.iter().zip(v2).map(|(a, b)| i32::from(*a) * i32::from(*b)).sum::<i32>() as f32) }",
    ] {
        let out = emit_hybrid_body(Some("__zw_b"), 4, &dot_f32_spec, pos_body, false).expect("pos");
        assert!(
            out.contains("if __zw_n == 0 { return 0.0f32; }"),
            "expected d=0 early return for {pos_body}, got: {out}"
        );
        dot_f32_pos = out;
    }

    // Negative counterfactuals: post-loop offsets/mutations/non-zero init/inclusive ranges must NOT emit d=0!
    for neg_i32_body in [
        "{ let mut acc = 0; for (a, b) in v1.iter().zip(v2) { acc += i32::from(*a) * i32::from(*b); } acc + 1 }",
        "{ let mut acc = 0; for (a, b) in v1.iter().zip(v2) { acc += i32::from(*a) * i32::from(*b); } acc ^ 1 }",
        "{ let mut acc = 0; for (a, b) in v1.iter().zip(v2) { acc += i32::from(*a) * i32::from(*b); } acc as i32 + 1 }",
        "{ let mut acc = 0; for (a, b) in v1.iter().zip(v2) { acc += i32::from(*a) * i32::from(*b); } acc += 1; acc }",
        "{ let mut acc = 1; for (a, b) in v1.iter().zip(v2) { acc += i32::from(*a) * i32::from(*b); } acc }",
        "{ let mut acc = 0; for i in 0..=v1.len() { acc += i as i32; } acc }",
        "{ let mut acc = 0; for i in 0..v1.len() + 1 { acc += i as i32; } acc }",
        "{ v1.iter().zip(v2).map(|(a, b)| i32::from(*a) * i32::from(*b)).sum::<i32>() + 1 }",
        "{ v1.iter().zip(v2).map(|(a, b)| i32::from(*a) * i32::from(*b)).sum::<i32>() ^ 1 }",
        "{ 1 + v1.iter().zip(v2).map(|(a, b)| i32::from(*a) * i32::from(*b)).sum::<i32>() }",
    ] {
        let out =
            emit_hybrid_body(Some("__zw_b"), 5, &dot_i32_spec, neg_i32_body, false).expect("neg");
        assert!(
            !out.contains("if __zw_n == 0"),
            "unsound d=0 early return for {neg_i32_body}: {out}"
        );
        assert_ne!(
            dot_f32_pos.contains("if __zw_n == 0"),
            out.contains("if __zw_n == 0")
        );
    }

    for neg_f32_body in [
        "{ let mut acc = 0; for (a, b) in v1.iter().zip(v2) { acc += i32::from(*a) * i32::from(*b); } (acc as f32) + 1.0 }",
        "{ let mut acc = 0; for (a, b) in v1.iter().zip(v2) { acc += i32::from(*a) * i32::from(*b); } -(acc as f32) + 1.0 }",
        "{ let mut acc = 0; for (a, b) in v1.iter().zip(v2) { acc += i32::from(*a) * i32::from(*b); } acc as f32 + 1.0 }",
        "{ v1.iter().zip(v2).map(|(a, b)| i32::from(*a) * i32::from(*b)).sum::<i32>() as f32 + 1.0 }",
    ] {
        let out =
            emit_hybrid_body(Some("__zw_b"), 6, &dot_f32_spec, neg_f32_body, false).expect("negf");
        assert!(
            !out.contains("if __zw_n == 0"),
            "unsound f32 d=0 early return for {neg_f32_body}: {out}"
        );
    }

    let masked = emit_hybrid_body(Some("__zw_b"), 7, &dot_i32_spec, dot_i32_body, true).expect("m");
    assert!(!masked.contains("if __zw_n == 0"));
}

#[test]
fn law2_sq_cost_400_xor_popcnt_u8_tail8_and_typed_bool_nibble_floor_4() {
    let src = r#"
static ALPHANUMERIC_CHARSET: &str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:";

pub fn is_alphanumeric(text: &str) -> bool {
    text.chars().all(|c| ALPHANUMERIC_CHARSET.contains(c))
}

pub fn is_snake_case(s: &str) -> bool {
    s.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

#[inline]
pub fn utf7_base64_up_to(bytes: &[u8]) -> usize {
    for (i, &byte) in bytes.into_iter().enumerate() {
        match byte {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'+' | b'/' => {}
            _ => return i,
        }
    }
    bytes.len()
}

pub fn nibble_b64_scan(bytes: &[u8]) -> usize {
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'+' | b'/' => {}
            _ => return i,
        }
    }
    bytes.len()
}

pub fn dot_bytes_i32(v1: &[u8], v2: &[u8]) -> i32 {
    let mut dot = 0;
    for (a, b) in v1.iter().zip(v2) {
        dot += i32::from(*a) * i32::from(*b);
    }
    dot
}

pub fn dot_bytes(v1: &[u8], v2: &[u8]) -> f32 {
    let mut dot = 0;
    for (a, b) in v1.iter().zip(v2) {
        dot += i32::from(*a) * i32::from(*b);
    }
    dot as f32
}

pub fn euclid_bytes(v1: &[u8], v2: &[u8]) -> f32 {
    -v1.iter().zip(v2).map(|(a, b)| { let d = i32::from(*a) - i32::from(*b); d * d }).sum::<i32>() as f32
}

pub fn cosine_bytes(v1: &[u8], v2: &[u8]) -> f32 {
    let (mut d, mut n1, mut n2) = (0, 0, 0);
    for (a, b) in v1.iter().zip(v2) {
        d += i32::from(*a) * i32::from(*b);
        n1 += i32::from(*a) * i32::from(*a);
        n2 += i32::from(*b) * i32::from(*b);
    }
    if n1 == 0 || n2 == 0 { return 0.0; }
    d as f32 / (n1 as f32 * n2 as f32).sqrt()
}

pub fn xor_popcnt_u8(v1: &[u8], v2: &[u8]) -> usize {
    let mut r = 0;
    for (&b1, &b2) in v1.iter().zip(v2.iter()) {
        r += (b1 ^ b2).count_ones() as usize;
    }
    r
}

pub fn xor_popcnt_u64(v1: &[u64], v2: &[u64]) -> usize {
    let mut r = 0;
    for (&b1, &b2) in v1.iter().zip(v2.iter()) {
        r += (b1 ^ b2).count_ones() as usize;
    }
    r
}
"#;
    let rmod = compile_crate_mir("w11a_cutoff_probe", src);
    let cutoff_of = |name: &str, force_epi: Option<bool>| -> usize {
        let fid = rmod
            .functions
            .iter()
            .position(|f| f.name.ends_with(name))
            .unwrap_or_else(|| panic!("missing {name}"));
        let raw = prep(&rmod, fid);
        let factored = factor_post_epilogue(&raw);
        let has_epi = force_epi.unwrap_or(factored.is_some());
        let f = factored.as_ref().map_or(&raw, |x| &x.f_int);
        let (b, _, _) = compile_and_classify_native_elf(f).expect(name);
        compute_hybrid_cutoff_elems(f, &b.lowered, has_epi)
    };

    // SQ single-return post_cost = 400 -> cutoff <= 32, and calibrated vpmaddwd multi-ret
    // tree cosine post_cost = 12_000 + eff_hreduce * 2_500 also lands at cutoff == 32
    // so d=32 enters AVX2 while d<=24 stays scalar.
    let dot_i32_c = cutoff_of("dot_bytes_i32", None);
    let dot_f32_c = cutoff_of("dot_bytes", None);
    let euclid_c = cutoff_of("euclid_bytes", None);
    let cosine_c = cutoff_of("cosine_bytes", None);
    assert!(dot_i32_c <= 32, "dot_bytes_i32 cutoff={dot_i32_c}");
    assert!(dot_f32_c <= 32, "dot_bytes cutoff={dot_f32_c}");
    assert!(euclid_c <= 32, "euclid_bytes cutoff={euclid_c}");
    assert_eq!(
        cosine_c, 32,
        "cosine_bytes multi-ret tree cutoff={cosine_c}"
    );
    assert!(cosine_c >= dot_f32_c);

    // Byte hw popcnt tail8 -> cutoff == 8, matching xor_popcnt_u64 == 8.
    let xp_u8_c = cutoff_of("xor_popcnt_u8", None);
    let xp_u64_c = cutoff_of("xor_popcnt_u64", None);
    assert_eq!(xp_u8_c, 8, "xor_popcnt_u8 tail8 cutoff={xp_u8_c}");
    assert_eq!(xp_u64_c, 8, "xor_popcnt_u64 cutoff={xp_u64_c}");

    // Typed Bool heavy nibble LUT scan -> 4, while structmeta (c0d < 450) and U64 scans stay >= 16.
    let alpha_fid = rmod
        .functions
        .iter()
        .position(|f| f.name.ends_with("is_alphanumeric"))
        .expect("is_alphanumeric");
    let alpha_f = prep(&rmod, alpha_fid);
    let alpha_vc = compute_0d_dispatch_cost(&alpha_f, false, true);
    let alpha_c = cutoff_of("is_alphanumeric", None);
    assert!(
        alpha_vc.c0d_scalar >= 450 && alpha_f.return_tys.contains(&ElemTy::Bool),
        "expected heavy Bool nibble LUT scan: vc={alpha_vc:?}"
    );
    assert_eq!(alpha_c, 4, "is_alphanumeric cutoff={alpha_c}");

    let snake_fid = rmod
        .functions
        .iter()
        .position(|f| f.name.ends_with("is_snake_case"))
        .expect("is_snake_case");
    let snake_f = prep(&rmod, snake_fid);
    let snake_vc = compute_0d_dispatch_cost(&snake_f, false, true);
    let snake_c = cutoff_of("is_snake_case", None);
    assert!(
        snake_vc.c0d_scalar < 450,
        "expected structmeta shape c0d < 450: vc={snake_vc:?}"
    );
    assert_eq!(snake_c, 16, "is_snake_case cutoff={snake_c}");
    assert_ne!(alpha_c, snake_c);

    let utf7_c = cutoff_of("utf7_base64_up_to", None);
    let b64_c = cutoff_of("nibble_b64_scan", None);
    assert!(utf7_c >= 16, "U64 utf7 prefix scan cutoff={utf7_c}");
    assert!(b64_c >= 16, "U64 nibble_b64_scan cutoff={b64_c}");
    assert_ne!(alpha_c, utf7_c);

    // SplitMix64 monotonicity of decoupled cutoff helper wrt c_call and min_vec_elems.
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    for _ in 0..128 {
        let vec_w = 4 + (splitmix64(&mut seed) % 29);
        let c_scalar = 200 + (splitmix64(&mut seed) % 600);
        let c_vec = 1 + (splitmix64(&mut seed) % (c_scalar * vec_w - 1));
        let c_call_lo = 200 + (splitmix64(&mut seed) % 5_000);
        let c_call_hi = c_call_lo + 400 + (splitmix64(&mut seed) % 10_000);
        let c1 = hybrid_cutoff_elems_decoupled(c_scalar, c_vec, c_call_lo, 4, vec_w);
        let c2 = hybrid_cutoff_elems_decoupled(c_scalar, c_vec, c_call_hi, 4, vec_w);
        let c3 = hybrid_cutoff_elems_decoupled(c_scalar, c_vec, c_call_lo, 16, vec_w);
        assert!(c1 <= c2 && c1 <= c3 && c3 >= 16);
    }
}

#[test]
fn law3_lane_a_file_caps_ascii_no_clamp_and_zero_hardcoding() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let bridge_emit = root.join("src/cli/cargo_wrap/bridge_emit.rs");
    let offload_tier = root.join("src/cli/offload_tier.rs");
    let test_file = root.join("tests/v0421_w11a_short_path_and_sq_cost_laws.rs");

    let be_bytes = fs::metadata(&bridge_emit).expect("stat bridge_emit").len();
    let ot_bytes = fs::metadata(&offload_tier)
        .expect("stat offload_tier")
        .len();
    assert!(
        be_bytes < 18_000,
        "bridge_emit.rs={be_bytes} B must stay < 18,000 B"
    );
    assert!(
        ot_bytes < 40_000,
        "offload_tier.rs={ot_bytes} B must stay < 40,000 B"
    );

    for path in [&bridge_emit, &offload_tier, &test_file] {
        let txt = fs::read_to_string(path).expect("read file");
        assert!(txt.is_ascii(), "non-ASCII byte in {}", path.display());
        assert!(
            !txt.contains(concat!(".cla", "mp(")),
            "forbidden clamp in {}",
            path.display()
        );
        assert!(
            !txt.contains(concat!("#[ig", "nore]")),
            "forbidden ignore attr in {}",
            path.display()
        );
    }

    for src_path in [&bridge_emit, &offload_tier] {
        let txt = fs::read_to_string(src_path).expect("read src");
        for banned in [
            "qrcodegen",
            "structmeta",
            "ureq",
            "charset",
            "is_alphanumeric",
            "is_snake_case",
            "utf7_base64",
            "dot_bytes",
            "euclid_bytes",
            "cosine_bytes",
            "xor_popcnt",
        ] {
            assert!(
                !txt.contains(banned),
                "hardcoded crate/fn name '{banned}' in {}",
                src_path.display()
            );
        }
    }
}
