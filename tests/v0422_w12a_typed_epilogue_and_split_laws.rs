#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use zero::cli::cargo_wrap::bridge::BridgeFnSpec;
use zero::cli::cargo_wrap::bridge_emit::{
    PostEpilogueKind, bridge_rlib_source, classify_post_epilogue, emit_hybrid_body,
    fn_has_inline_attr,
};
use zero::cli::cargo_wrap::bridge_epilogue::zero_d0_ret_expr;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("zero_w12a_{tag}_{}_{seq}", std::process::id()));
        fs::create_dir_all(&path).expect("mkdir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn make_opt_usize_spec(fn_name: &str, cutoff: usize, has_post_epilogue: bool) -> BridgeFnSpec {
    BridgeFnSpec {
        fn_name: fn_name.to_owned(),
        symbol_name: format!("__zw_{fn_name}"),
        extern_decl: format!("fn __zw_{fn_name}(b: *const u8, len: u64) -> ZeroRetPair;"),
        call_args: "b.as_ptr(), b.len() as u64".to_owned(),
        ret_expr: format!(
            "let _r = unsafe {{ __zw_{fn_name}(b.as_ptr(), b.len() as u64) }}; if (_r.0 as u8) != 0 {{ ::core::option::Option::Some(_r.1 as usize) }} else {{ ::core::option::Option::None }}"
        ),
        rust_ret_ty: "::core::option::Option<usize>".to_owned(),
        bridge_params: "b: &[u8]".to_owned(),
        bridge_param_names: vec!["b".to_owned()],
        hybrid_call_args: "b".to_owned(),
        hybrid_guard: Some(("b.len()".to_owned(), cutoff)),
        bound_ret_by_guard_len: false,
        has_post_epilogue,
        pair_struct: Some("#[repr(C)] struct ZeroRetPair(u64, u64);"),
        inline_binds: Vec::new(),
    }
}

fn make_cos3_spec(fn_name: &str, cutoff: usize) -> BridgeFnSpec {
    BridgeFnSpec {
        fn_name: fn_name.to_owned(),
        symbol_name: format!("__zw_{fn_name}"),
        extern_decl: format!(
            "fn __zw_{fn_name}(a: *const u8, la: u64, b: *const u8, lb: u64) -> ZeroCos3;"
        ),
        call_args: "a.as_ptr(), a.len() as u64, b.as_ptr(), b.len() as u64".to_owned(),
        ret_expr: format!(
            "unsafe {{ let _r = __zw_{fn_name}(a.as_ptr(), a.len() as u64, b.as_ptr(), b.len() as u64); if _r.1 == 0 || _r.2 == 0 {{ 0.0f32 }} else {{ (_r.0 as f32) / (::core::arch::x86_64::_mm_cvtss_f32(::core::arch::x86_64::_mm_sqrt_ss(::core::arch::x86_64::_mm_set_ss(_r.1 as f32))) * ::core::arch::x86_64::_mm_cvtss_f32(::core::arch::x86_64::_mm_sqrt_ss(::core::arch::x86_64::_mm_set_ss(_r.2 as f32)))) }} }}"
        ),
        rust_ret_ty: "f32".to_owned(),
        bridge_params: "a: &[u8], b: &[u8]".to_owned(),
        bridge_param_names: vec!["a".to_owned(), "b".to_owned()],
        hybrid_call_args: "a, b".to_owned(),
        hybrid_guard: Some(("a.len().min(b.len())".to_owned(), cutoff)),
        bound_ret_by_guard_len: false,
        has_post_epilogue: true,
        pair_struct: Some("#[repr(C)] struct ZeroCos3(i32, i32, i32);"),
        inline_binds: Vec::new(),
    }
}

#[test]
fn law1_typed_post_epilogue_kind_and_counterfactual_knockout() {
    let none_spec = make_opt_usize_spec("plain_scan", 16, false);
    assert_eq!(classify_post_epilogue(&none_spec), PostEpilogueKind::None);
    assert!(classify_post_epilogue(&none_spec).uses_cold_shrink_wrap());
    assert!(!classify_post_epilogue(&none_spec).allows_zero_d0());

    let opt_spec = make_opt_usize_spec("crlf_scan", 16, true);
    assert_eq!(
        classify_post_epilogue(&opt_spec),
        PostEpilogueKind::LightSentinelWrap
    );
    assert!(classify_post_epilogue(&opt_spec).uses_cold_shrink_wrap());
    assert!(!classify_post_epilogue(&opt_spec).allows_zero_d0());

    let mut opt_u32_spec = opt_spec.clone();
    opt_u32_spec.rust_ret_ty = "Option<u32>".to_owned();
    assert_eq!(
        classify_post_epilogue(&opt_u32_spec),
        PostEpilogueKind::LightSentinelWrap
    );

    let mut bool_spec = opt_spec.clone();
    bool_spec.rust_ret_ty = "bool".to_owned();
    assert_eq!(
        classify_post_epilogue(&bool_spec),
        PostEpilogueKind::LightSentinelWrap
    );

    let mut scalar_f32_spec = make_opt_usize_spec("scalar_cast", 32, true);
    scalar_f32_spec.rust_ret_ty = "f32".to_owned();
    scalar_f32_spec.pair_struct = None;
    scalar_f32_spec.ret_expr = "(__zw_scalar_cast(b.as_ptr(), b.len() as u64)) as f32".to_owned();
    assert_eq!(
        classify_post_epilogue(&scalar_f32_spec),
        PostEpilogueKind::LightScalarCast
    );
    assert!(classify_post_epilogue(&scalar_f32_spec).uses_cold_shrink_wrap());
    assert!(classify_post_epilogue(&scalar_f32_spec).allows_zero_d0());
    let scalar_f32_body =
        "{ let mut acc = 0i32; for x in b.iter() { acc += *x as i32; } acc as f32 }";
    let scalar_f32_safe =
        emit_hybrid_body(Some("__zw_b"), 2, &scalar_f32_spec, scalar_f32_body, false)
            .expect("sf32");
    assert!(
        !scalar_f32_safe.contains("__zw_cold")
            && scalar_f32_safe.contains("extern crate __zw_b as __zw; __zw::call_2(b)")
            && scalar_f32_safe.contains("if __zw_n == 0 { return 0.0f32; }"),
        "LightScalarCast must dispatch directly with zero __zw_cold trampoline AND zero_d0: {scalar_f32_safe}"
    );

    let cos_spec = make_cos3_spec("cos_u8", 35);
    assert_eq!(
        classify_post_epilogue(&cos_spec),
        PostEpilogueKind::HeavyFloatPost
    );
    assert!(!classify_post_epilogue(&cos_spec).uses_cold_shrink_wrap());
    assert!(classify_post_epilogue(&cos_spec).allows_zero_d0());

    let opt_body = "{ let i = b.iter().position(|c| *c == b'\\r')?; let m = b.get(i + 1)?; if *m == b'\\n' { Some(i) } else { None } }";
    let cos_body = "{ let (mut d, mut n1, mut n2) = (0i32, 0i32, 0i32); for (x, y) in a.iter().zip(b) { d += (*x as i32)*(*y as i32); n1 += (*x as i32)*(*x as i32); n2 += (*y as i32)*(*y as i32); } if n1 == 0 || n2 == 0 { return 0.0; } d as f32 / ((n1 as f32).sqrt() * (n2 as f32).sqrt()) }";

    let opt_safe = emit_hybrid_body(Some("__zw_b"), 0, &opt_spec, opt_body, false).expect("osafe");
    let opt_unsafe = emit_hybrid_body(None, 0, &opt_spec, opt_body, false).expect("ounsafe");
    let cos_safe = emit_hybrid_body(Some("__zw_b"), 1, &cos_spec, cos_body, false).expect("csafe");
    let cos_unsafe = emit_hybrid_body(None, 1, &cos_spec, cos_body, false).expect("cunsafe");
    let opt_rlib = bridge_rlib_source(&[&opt_spec]);
    let cos_rlib = bridge_rlib_source(&[&cos_spec]);

    assert!(
        !opt_safe.contains("__zw_cold")
            && opt_safe.contains("extern crate __zw_b as __zw; __zw::call_0(b)")
            && opt_rlib.contains("#[cold]\n    fn __zw_crlf_scan"),
        "Option<usize> LightSentinelWrap must place #[cold] on extern C without __zw_cold trampoline: {opt_safe}\n{opt_rlib}"
    );
    assert!(
        !opt_safe.contains("if __zw_n == 0"),
        "Option<usize> must keep zero_d0 = false: {opt_safe}"
    );
    assert!(
        !opt_unsafe.contains("__zw_fast") && opt_unsafe.contains("unsafe extern \"C\" { #[cold] "),
        "Option<usize> unsafe path must place #[cold] on extern C without __zw_fast trampoline: {opt_unsafe}"
    );
    assert!(
        !cos_safe.contains("__zw_cold")
            && !cos_safe.contains("#[cold]")
            && !cos_rlib.contains("#[cold]")
            && cos_safe.contains("if __zw_n == 0 { return 0.0f32; }")
            && cos_safe.contains("extern crate __zw_b as __zw; __zw::call_1(a, b)"),
        "ZeroCos3 HeavyFloatPost must inline directly with zero_d0 and no #[cold]: {cos_safe}"
    );
    assert!(
        !cos_unsafe.contains("__zw_fast") && !cos_unsafe.contains("#[cold]"),
        "ZeroCos3 unsafe path must inline directly without __zw_fast or #[cold]: {cos_unsafe}"
    );

    assert_ne!(
        opt_rlib.contains("#[cold]"),
        cos_rlib.contains("#[cold]"),
        "counterfactual knockout: Option<usize> vs ZeroCos3 bridge #[cold] extern C"
    );
    assert_ne!(
        opt_unsafe.contains("#[cold]"),
        cos_unsafe.contains("#[cold]"),
        "counterfactual knockout: Option<usize> vs ZeroCos3 unsafe #[cold] extern C"
    );
    assert_ne!(
        opt_safe.contains("if __zw_n == 0"),
        cos_safe.contains("if __zw_n == 0"),
        "counterfactual knockout: Option<usize> vs ZeroCos3 zero_d0"
    );
}

#[test]
fn law2_live_rustc_shrink_wrapping_for_option_usize_vs_inline_for_cos3() {
    let tmp = TempDir::new("shrink_wrap");
    let c_stub = tmp.path.join("stub.c");
    fs::write(
        &c_stub,
        r#"
#include <stdint.h>
typedef struct { uint64_t found; uint64_t idx; } ZeroRetPair;
typedef struct { int32_t d; int32_t n1; int32_t n2; } ZeroCos3;
ZeroRetPair __zw_crlf_scan(const uint8_t *b, uint64_t len) {
    for (uint64_t i = 0; i + 1 < len; i++) {
        if (b[i] == '\r' && b[i + 1] == '\n') {
            ZeroRetPair out = { 1, i };
            return out;
        }
    }
    ZeroRetPair out = { 0, 0 };
    return out;
}
ZeroCos3 __zw_cos_u8(const uint8_t *a, uint64_t la, const uint8_t *b, uint64_t lb) {
    uint64_t n = la < lb ? la : lb;
    int32_t d = 0, n1 = 0, n2 = 0;
    for (uint64_t i = 0; i < n; i++) {
        d += (int32_t)a[i] * (int32_t)b[i];
        n1 += (int32_t)a[i] * (int32_t)a[i];
        n2 += (int32_t)b[i] * (int32_t)b[i];
    }
    ZeroCos3 out = { d, n1, n2 };
    return out;
}
"#,
    )
    .expect("write c");
    let o_path = tmp.path.join("stub.o");
    let a_path = tmp.path.join("libzw_w12a.a");
    assert!(
        Command::new("cc")
            .args(["-O3", "-c"])
            .arg(&c_stub)
            .arg("-o")
            .arg(&o_path)
            .status()
            .expect("cc")
            .success()
    );
    assert!(
        Command::new("ar")
            .args(["rcs"])
            .arg(&a_path)
            .arg(&o_path)
            .status()
            .expect("ar")
            .success()
    );

    let opt_spec = make_opt_usize_spec("crlf_scan", 16, true);
    let cos_spec = make_cos3_spec("cos_u8", 35);
    let rlib_src = bridge_rlib_source(&[&opt_spec, &cos_spec]);
    let bridge_rs = tmp.path.join("bridge.rs");
    let br_rlib = tmp.path.join("lib__zw_b.rlib");
    fs::write(&bridge_rs, rlib_src).expect("write bridge.rs");
    assert!(
        Command::new("rustc")
            .args([
                "--crate-type",
                "rlib",
                "--edition",
                "2021",
                "--crate-name",
                "__zw_b",
                "-C",
                "opt-level=3",
                "-D",
                "warnings",
                "-L",
                &format!("native={}", tmp.path.display()),
                "-l",
                "static:+bundle=zw_w12a",
                "-o",
            ])
            .arg(&br_rlib)
            .arg(&bridge_rs)
            .status()
            .expect("rustc bridge")
            .success()
    );

    let opt_body = emit_hybrid_body(
        Some("__zw_b"),
        0,
        &opt_spec,
        "{ let i = b.iter().position(|c| *c == b'\\r')?; let m = b.get(i + 1)?; if *m == b'\\n' { Some(i) } else { None } }",
        false,
    )
    .expect("opt body");
    let cos_body = emit_hybrid_body(
        Some("__zw_b"),
        1,
        &cos_spec,
        "{ let (mut d, mut n1, mut n2) = (0i32, 0i32, 0i32); for (x, y) in a.iter().zip(b) { d += (*x as i32)*(*y as i32); n1 += (*x as i32)*(*x as i32); n2 += (*y as i32)*(*y as i32); } if n1 == 0 || n2 == 0 { return 0.0; } d as f32 / ((n1 as f32).sqrt() * (n2 as f32).sqrt()) }",
        false,
    )
    .expect("cos body");

    let lib_rs = tmp.path.join("lib.rs");
    fs::write(
        &lib_rs,
        format!(
            "#![forbid(unsafe_code)]\n#[inline(never)]\npub fn probe_crlf(b: &[u8]) -> Option<usize> {opt_body}\n#[inline(never)]\npub fn probe_cos(a: &[u8], b: &[u8]) -> f32 {cos_body}\n"
        ),
    )
    .expect("write lib.rs");
    let user_rlib = tmp.path.join("libuser_w12a.rlib");
    assert!(
        Command::new("rustc")
            .args([
                "--crate-type",
                "rlib",
                "--edition",
                "2021",
                "--crate-name",
                "user_w12a",
                "-C",
                "opt-level=3",
                "-D",
                "warnings",
                "--extern",
            ])
            .arg(format!("__zw_b={}", br_rlib.display()))
            .arg("-o")
            .arg(&user_rlib)
            .arg(&lib_rs)
            .status()
            .expect("rustc user")
            .success()
    );

    let main_rs = tmp.path.join("main.rs");
    fs::write(
        &main_rs,
        r#"
extern crate user_w12a;
fn main() {
    assert_eq!(user_w12a::probe_crlf(std::hint::black_box(b"abc\r\ndef")), Some(3));
    assert_eq!(user_w12a::probe_crlf(std::hint::black_box(&b"0123456789abcdef\r\nzz"[..])), Some(16));
    assert_eq!(user_w12a::probe_crlf(std::hint::black_box(b"none")), None);
    let a = [3u8; 64];
    let b = [4u8; 64];
    assert_eq!(user_w12a::probe_cos(std::hint::black_box(&a[..0]), std::hint::black_box(&b[..0])), 0.0);
    assert!((user_w12a::probe_cos(std::hint::black_box(&a), std::hint::black_box(&b)) - 1.0).abs() < 1e-6);
}
"#,
    )
    .expect("write main");
    let bin = tmp.path.join("probe_bin");
    assert!(
        Command::new("rustc")
            .args([
                "--crate-type",
                "bin",
                "--edition",
                "2021",
                "-C",
                "opt-level=3",
                "-D",
                "warnings",
                "-L",
                &format!("dependency={}", tmp.path.display()),
                "--extern",
            ])
            .arg(format!("user_w12a={}", user_rlib.display()))
            .arg("-o")
            .arg(&bin)
            .arg(&main_rs)
            .status()
            .expect("rustc bin")
            .success()
    );
    assert!(Command::new(&bin).status().expect("run probe").success());

    let nm = Command::new("nm")
        .args(["-C"])
        .arg(&bin)
        .output()
        .expect("nm");
    let nm_txt = String::from_utf8_lossy(&nm.stdout);
    let cold_syms: Vec<&str> = nm_txt.lines().filter(|l| l.contains("__zw_cold")).collect();
    assert!(
        cold_syms.is_empty(),
        "zero-trampoline #[cold] extern C must emit ZERO __zw_cold wrapper symbols, got: {cold_syms:?}"
    );

    let obj = Command::new("objdump")
        .args(["-d", "-C", "-M", "intel"])
        .arg(&bin)
        .output()
        .expect("objdump");
    let obj_txt = String::from_utf8_lossy(&obj.stdout);
    let crlf_pos = obj_txt.find("<user_w12a::probe_crlf").expect("probe_crlf");
    let crlf_end = obj_txt[crlf_pos + 1..]
        .find("\n\n")
        .map_or(obj_txt.len(), |d| crlf_pos + 1 + d);
    let crlf_asm = &obj_txt[crlf_pos..crlf_end];
    let crlf_hot_end = crlf_asm.find("\tret").unwrap_or(crlf_asm.len());
    let crlf_hot = &crlf_asm[..crlf_hot_end];
    assert!(
        !crlf_hot.contains("\tpush ") && !crlf_hot.contains("sub    rsp"),
        "ShrinkWrapped probe_crlf hot short path must have ZERO callee-saved push/stack spills before ret:\n{crlf_asm}"
    );
}

#[test]
fn law3_star_split_sizes_ascii_no_clamp_and_zero_hardcoding() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let cargo_wrap_dir = root.join("src/cli/cargo_wrap");
    let split_files = [
        cargo_wrap_dir.join("bridge_emit.rs"),
        cargo_wrap_dir.join("bridge_epilogue.rs"),
        cargo_wrap_dir.join("bridge_tokens.rs"),
    ];
    for p in &split_files {
        let sz = fs::metadata(p).expect("stat split file").len();
        assert!(
            sz < 15_000,
            "{} = {sz} B must be strictly < 15,000 B",
            p.display()
        );
    }

    let mut all_cargo_wrap = Vec::new();
    for ent in fs::read_dir(&cargo_wrap_dir).expect("read cargo_wrap") {
        let p = ent.expect("ent").path();
        if p.extension().is_some_and(|e| e == "rs") {
            let sz = fs::metadata(&p).expect("stat").len();
            assert!(sz < 18_000, "{} = {sz} B must stay < 18,000 B", p.display());
            all_cargo_wrap.push(p);
        }
    }

    let test_self = root.join("tests/v0422_w12a_typed_epilogue_and_split_laws.rs");
    for p in all_cargo_wrap.iter().chain(std::iter::once(&test_self)) {
        let s = fs::read_to_string(p).expect("read rs");
        assert!(s.is_ascii(), "non-ASCII in {}", p.display());
        assert!(
            !s.contains(concat!(".cla", "mp(")),
            "clamp in {}",
            p.display()
        );
        assert!(
            !s.contains(concat!("#[ig", "nore]")),
            "ignore in {}",
            p.display()
        );
        assert!(
            !s.contains(concat!("#[al", "low(")),
            "allow attr in {}",
            p.display()
        );
    }

    for p in &all_cargo_wrap {
        let s = fs::read_to_string(p).expect("read cargo_wrap src");
        for banned in [
            "qrcodegen",
            "structmeta",
            "ureq",
            "find_crlf",
            "utf7_base64",
            "dot_bytes",
            "euclid_bytes",
            "cosine_bytes",
            "cosine_similarity_bytes",
            "xor_popcnt",
        ] {
            assert!(
                !s.contains(banned),
                "hardcoded name {banned} in {}",
                p.display()
            );
        }
    }
}

#[test]
fn law4_tokenize_and_zero_d0_roundtrip_invariants() {
    let src = "/* #[inline] */\n#[inline]\npub fn f(x: u8) -> u8 { x }";
    let body_start = src.rfind('{').expect("brace");
    assert!(fn_has_inline_attr(src, body_start, "f"));
    assert!(!fn_has_inline_attr(src, body_start, "g"));

    let opt_spec = make_opt_usize_spec("opt_fn", 16, true);
    let cos_spec = make_cos3_spec("cos_fn", 35);
    let loop_body = "{ let mut acc = 0i32; for a in x.iter() { acc += *a as i32; } acc as f32 }";
    let inner = loop_body.trim_matches(['{', '}']);
    assert_eq!(zero_d0_ret_expr(&opt_spec, inner), None);
    assert_eq!(zero_d0_ret_expr(&cos_spec, inner), Some("0.0f32"));
}
