#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use zero::cli::cargo_wrap::bridge::BridgeFnSpec;
use zero::cli::cargo_wrap::bridge_emit::{bridge_rlib_source, emit_hybrid_body};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("zero_w11p4_{tag}_{}_{seq}", std::process::id()));
        fs::create_dir_all(&path).expect("mkdir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn make_spec(
    fn_name: &str,
    params: &str,
    param_names: &[&str],
    hybrid_call_args: &str,
    guard: (&str, usize),
    rust_ret_ty: &str,
    has_post_epilogue: bool,
    pair_struct: Option<&'static str>,
    inline_binds: Vec<(String, String)>,
) -> BridgeFnSpec {
    let args_call = param_names
        .iter()
        .map(|p| format!("{p}.as_ptr(), {p}.len() as u64"))
        .collect::<Vec<_>>()
        .join(", ");
    let decl_args = param_names
        .iter()
        .enumerate()
        .map(|(i, _)| format!("p{i}: *const u8, l{i}: u64"))
        .collect::<Vec<_>>()
        .join(", ");
    let ret_decl = if rust_ret_ty == "()" {
        String::new()
    } else if pair_struct.is_some_and(|p| p.contains("ZeroCos3")) {
        " -> ZeroCos3".to_owned()
    } else {
        format!(" -> {rust_ret_ty}")
    };
    let ret_expr = if pair_struct.is_some_and(|p| p.contains("ZeroCos3")) {
        format!(
            "unsafe {{ let _r = __zw_{fn_name}({args_call}); if _r.1 == 0 || _r.2 == 0 {{ 0.0f32 }} else {{ (_r.0 as f32) / (::core::arch::x86_64::_mm_cvtss_f32(::core::arch::x86_64::_mm_sqrt_ss(::core::arch::x86_64::_mm_set_ss(_r.1 as f32))) * ::core::arch::x86_64::_mm_cvtss_f32(::core::arch::x86_64::_mm_sqrt_ss(::core::arch::x86_64::_mm_set_ss(_r.2 as f32)))) }} }}"
        )
    } else {
        format!("unsafe {{ __zw_{fn_name}({args_call}) }}")
    };
    BridgeFnSpec {
        fn_name: fn_name.to_owned(),
        symbol_name: format!("__zw_{fn_name}"),
        extern_decl: format!("fn __zw_{fn_name}({decl_args}){ret_decl};"),
        call_args: args_call,
        ret_expr,
        rust_ret_ty: rust_ret_ty.to_owned(),
        bridge_params: params.to_owned(),
        bridge_param_names: param_names.iter().map(|s| (*s).to_owned()).collect(),
        hybrid_call_args: hybrid_call_args.to_owned(),
        hybrid_guard: Some((guard.0.to_owned(), guard.1)),
        bound_ret_by_guard_len: false,
        has_post_epilogue,
        pair_struct,
        inline_binds,
    }
}

#[test]
fn law1_tokenized_brace_scan_rejects_char_string_comment_spoofs() {
    let dot_f32_spec = make_spec(
        "dot_bytes",
        "v1: &[u8], v2: &[u8]",
        &["v1", "v2"],
        "v1, v2",
        ("v1.len().min(v2.len())", 32),
        "f32",
        true,
        None,
        Vec::new(),
    );

    // Positive: b'}', "}", r#"} }"#, /* } */, // }, and nested `{}` inside loop, returning `acc as f32`.
    let pos_body = r##"{
    let mut acc = 0i32;
    for (a, b) in v1.iter().zip(v2) {
        let _ = b'}';
        let _ = "}";
        let _ = r#"} }"#;
        /* } */
        // }
        if *a > 0 {
            let _ = b'}';
        }
        acc += i32::from(*a) * i32::from(*b);
    }
    acc as f32
}"##;
    let pos_out = emit_hybrid_body(Some("__zw_b"), 0, &dot_f32_spec, pos_body, false).expect("pos");
    assert!(
        pos_out.contains("if __zw_n == 0 { return 0.0f32; }"),
        "tokenized brace scan must recognize true identity loop despite literal/comment braces: {pos_out}"
    );

    // Negative counterfactual: same literal/comment `}` traps followed by `acc as f32 + 1.0`
    // (non-zero at d=0!). Also check nested `if` before `b'}'` where a raw-byte brace scan would
    // prematurely close the loop and mis-evaluate the tail.
    for neg_body in [
        r#"{
    let mut acc = 0i32;
    for (a, b) in v1.iter().zip(v2) {
        let _ = b'}';
        let _ = "}";
        // }
        acc += i32::from(*a) * i32::from(*b);
    }
    acc as f32 + 1.0
}"#,
        r#"{
    let mut acc = 0i32;
    for (a, b) in v1.iter().zip(v2) {
        if *a > 0 {
            let _ = b'}';
            acc += i32::from(*a) * i32::from(*b);
        }
    }
    acc as f32 + 1.0
}"#,
    ] {
        let neg_out =
            emit_hybrid_body(Some("__zw_b"), 1, &dot_f32_spec, neg_body, false).expect("neg");
        assert!(
            !neg_out.contains("if __zw_n == 0"),
            "unsound d=0 fast-exit emitted for non-identity tail after comment/char brace: {neg_out}"
        );
        assert_ne!(
            pos_out.contains("if __zw_n == 0"),
            neg_out.contains("if __zw_n == 0"),
            "counterfactual must separate identity vs +1.0 tail"
        );
    }
}

#[test]
fn law2_post_epilogue_inlines_without_cold_hop_and_gates_zero_d0_strictly() {
    let cos_spec = make_spec(
        "cos_u8",
        "a: &[u8], b: &[u8]",
        &["a", "b"],
        "a, b",
        ("a.len().min(b.len())", 35),
        "f32",
        true,
        Some("#[repr(C)] struct ZeroCos3(i32, i32, i32);"),
        Vec::new(),
    );
    let cos_body = r#"{
    let (mut d, mut n1, mut n2) = (0i32, 0i32, 0i32);
    for (x, y) in a.iter().zip(b) {
        d += (*x as i32) * (*y as i32);
        n1 += (*x as i32) * (*x as i32);
        n2 += (*y as i32) * (*y as i32);
    }
    if n1 == 0 || n2 == 0 { return 0.0; }
    d as f32 / ((n1 as f32).sqrt() * (n2 as f32).sqrt())
}"#;
    let cos_safe =
        emit_hybrid_body(Some("__zw_b"), 0, &cos_spec, cos_body, false).expect("cos_safe");
    assert!(
        cos_safe.contains("if __zw_n == 0 { return 0.0f32; }"),
        "post-epilogue must keep d==0 fast-exit: {cos_safe}"
    );
    assert!(
        cos_safe.contains(
            "if __zw_n >= 35 { return { extern crate __zw_b as __zw; __zw::call_0(a, b) }; }"
        ),
        "post-epilogue must inline __zw::call_0 directly: {cos_safe}"
    );
    assert!(
        !cos_safe.contains("__zw_cold")
            && !cos_safe.contains("#[cold]")
            && !cos_safe.contains("__zw_fast"),
        "post-epilogue must NOT emit cold thunk double-call hop: {cos_safe}"
    );

    // Non-empty inline_binds on HeavyFloatPost (ZeroCos3): safe path uses hybrid_call_args (`self, b`),
    // unsafe path emits `let __zero_self = self.data.as_slice();` before `unsafe extern "C"`.
    // Meanwhile single-scalar f32 cast (pair_struct = None) stays LightScalarCast with __zw_cold/__zw_fast.
    let method_heavy_spec = make_spec(
        "cos_method",
        "__zero_self: &[u8], b: &[u8]",
        &["__zero_self", "b"],
        "self.data.as_slice(), b",
        ("self.data.as_slice().len().min(b.len())", 35),
        "f32",
        true,
        Some("#[repr(C)] struct ZeroCos3(i32, i32, i32);"),
        vec![("__zero_self".to_owned(), "self.data.as_slice()".to_owned())],
    );
    let method_heavy_safe =
        emit_hybrid_body(Some("__zw_b"), 2, &method_heavy_spec, cos_body, false).expect("msafe");
    assert!(
        method_heavy_safe
            .contains("extern crate __zw_b as __zw; __zw::call_2(self.data.as_slice(), b)")
            && !method_heavy_safe.contains("__zw_cold")
            && !method_heavy_safe.contains("#[cold]"),
        "inlined HeavyFloatPost bridge call must pass hybrid_call_args: {method_heavy_safe}"
    );
    let method_heavy_unsafe =
        emit_hybrid_body(None, 2, &method_heavy_spec, cos_body, false).expect("munsafe");
    assert!(
        method_heavy_unsafe.contains("let __zero_self = self.data.as_slice(); unsafe extern \"C\"")
            && !method_heavy_unsafe.contains("__zw_fast")
            && !method_heavy_unsafe.contains("#[cold]"),
        "inlined unsafe HeavyFloatPost must emit inline_binds without __zw_fast: {method_heavy_unsafe}"
    );

    let method_scalar_spec = make_spec(
        "dot_method",
        "__zero_self: &[u8], b: &[u8]",
        &["__zero_self", "b"],
        "self.data.as_slice(), b",
        ("self.data.as_slice().len().min(b.len())", 32),
        "f32",
        true,
        None,
        vec![("__zero_self".to_owned(), "self.data.as_slice()".to_owned())],
    );
    let method_body = "{ let mut acc = 0i32; for (x, y) in self.data.as_slice().iter().zip(b) { acc += i32::from(*x) * i32::from(*y); } acc as f32 }";
    let method_scalar_safe =
        emit_hybrid_body(Some("__zw_b"), 2, &method_scalar_spec, method_body, false)
            .expect("ssafe");
    assert!(
        method_scalar_safe.contains("#[cold] #[inline(never)] fn __zw_cold")
            && method_scalar_safe.contains("__zw::call_2(__zero_self, b)"),
        "single-scalar f32 cast must keep __zw_cold ShrinkWrapping: {method_scalar_safe}"
    );

    // Non-epilogue (`has_post_epilogue == false`): NO `if __zw_n == 0` branch on short path,
    // while keeping `#[cold] #[inline(never)] fn __zw_cold` sibcall ShrinkWrapping!
    let dot_i32_spec = make_spec(
        "dot_i32",
        "a: &[u8], b: &[u8]",
        &["a", "b"],
        "a, b",
        ("a.len().min(b.len())", 32),
        "i32",
        false,
        None,
        Vec::new(),
    );
    let dot_i32_body = "{ let mut acc = 0i32; for (x, y) in a.iter().zip(b) { acc += i32::from(*x) * i32::from(*y); } acc }";
    let dot_safe =
        emit_hybrid_body(Some("__zw_b"), 1, &dot_i32_spec, dot_i32_body, false).expect("dot_safe");
    assert!(
        !dot_safe.contains("if __zw_n == 0"),
        "non-epilogue integer reduction must NOT waste a d==0 branch on short path: {dot_safe}"
    );
    assert!(
        dot_safe.contains("#[cold] #[inline(never)] fn __zw_cold(a: &[u8], b: &[u8]) -> i32"),
        "non-epilogue must preserve __zw_cold sibcall ShrinkWrapping: {dot_safe}"
    );
    assert_ne!(
        cos_safe.contains("if __zw_n == 0"),
        dot_safe.contains("if __zw_n == 0")
    );
    assert_ne!(
        cos_safe.contains("__zw_cold"),
        dot_safe.contains("__zw_cold")
    );
}

#[test]
fn law3_live_rustc_parities_zero_cold_hop_for_epilogue_and_sibcall_for_int() {
    let tmp = TempDir::new("live_epi");
    let c_stub = tmp.path.join("stub.c");
    fs::write(
        &c_stub,
        r#"
#include <stdint.h>
typedef struct { int32_t d; int32_t n1; int32_t n2; } ZeroCos3;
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
int32_t __zw_dot_i32(const uint8_t *a, uint64_t la, const uint8_t *b, uint64_t lb) {
    uint64_t n = la < lb ? la : lb;
    int32_t d = 0;
    for (uint64_t i = 0; i < n; i++) {
        d += (int32_t)a[i] * (int32_t)b[i];
    }
    return d;
}
"#,
    )
    .expect("write c");
    let o_path = tmp.path.join("stub.o");
    let a_path = tmp.path.join("libzw_p4.a");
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

    let cos_spec = make_spec(
        "cos_u8",
        "a: &[u8], b: &[u8]",
        &["a", "b"],
        "a, b",
        ("a.len().min(b.len())", 35),
        "f32",
        true,
        Some("#[repr(C)] struct ZeroCos3(i32, i32, i32);"),
        Vec::new(),
    );
    let dot_spec = make_spec(
        "dot_i32",
        "a: &[u8], b: &[u8]",
        &["a", "b"],
        "a, b",
        ("a.len().min(b.len())", 32),
        "i32",
        false,
        None,
        Vec::new(),
    );
    let rlib_src = bridge_rlib_source(&[&cos_spec, &dot_spec]);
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
                "static:+bundle=zw_p4",
                "-o",
            ])
            .arg(&br_rlib)
            .arg(&bridge_rs)
            .status()
            .expect("rustc bridge")
            .success()
    );

    let cos_body = emit_hybrid_body(
        Some("__zw_b"),
        0,
        &cos_spec,
        "{ let (mut d, mut n1, mut n2) = (0i32, 0i32, 0i32); for (x, y) in a.iter().zip(b) { d += (*x as i32)*(*y as i32); n1 += (*x as i32)*(*x as i32); n2 += (*y as i32)*(*y as i32); } if n1 == 0 || n2 == 0 { return 0.0; } d as f32 / ((n1 as f32).sqrt() * (n2 as f32).sqrt()) }",
        false,
    )
    .expect("cos body");
    let dot_body = emit_hybrid_body(
        Some("__zw_b"),
        1,
        &dot_spec,
        "{ let mut d = 0i32; for (x, y) in a.iter().zip(b) { d += (*x as i32)*(*y as i32); } d }",
        false,
    )
    .expect("dot body");

    let lib_rs = tmp.path.join("lib.rs");
    fs::write(
        &lib_rs,
        format!(
            "#![forbid(unsafe_code)]\n#[inline(never)]\npub fn cos_u8(a: &[u8], b: &[u8]) -> f32 {cos_body}\n#[inline(never)]\npub fn dot_i32(a: &[u8], b: &[u8]) -> i32 {dot_body}\n"
        ),
    )
    .expect("write lib.rs");
    let user_rlib = tmp.path.join("libuser_p4.rlib");
    assert!(
        Command::new("rustc")
            .args([
                "--crate-type",
                "rlib",
                "--edition",
                "2021",
                "--crate-name",
                "user_p4",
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
extern crate user_p4;
fn main() {
    let a = [3u8; 64];
    let b = [4u8; 64];
    assert_eq!(user_p4::cos_u8(std::hint::black_box(&a[..0]), std::hint::black_box(&b[..0])), 0.0);
    let c_long = user_p4::cos_u8(std::hint::black_box(&a), std::hint::black_box(&b));
    assert!((c_long - 1.0).abs() < 1e-6);
    assert_eq!(user_p4::dot_i32(std::hint::black_box(&a[..0]), std::hint::black_box(&b[..0])), 0);
    assert_eq!(user_p4::dot_i32(std::hint::black_box(&a), std::hint::black_box(&b)), 64 * 12);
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
            .arg(format!("user_p4={}", user_rlib.display()))
            .arg("-o")
            .arg(&bin)
            .arg(&main_rs)
            .status()
            .expect("rustc bin")
            .success()
    );
    assert!(Command::new(&bin).status().expect("run probe").success());

    let obj = Command::new("objdump")
        .args(["-d", "-M", "intel"])
        .arg(&bin)
        .output()
        .expect("objdump");
    let obj_txt = String::from_utf8_lossy(&obj.stdout);
    let cos_sym_pos = obj_txt.find("cos_u8").expect("cos_u8 in objdump");
    let cos_slice = &obj_txt[cos_sym_pos..obj_txt.len().min(cos_sym_pos + 1600)];
    assert!(
        !cos_slice.contains("__zw_cold"),
        "cos_u8 must NOT jump/call into a __zw_cold thunk:\n{cos_slice}"
    );
    let nm = Command::new("nm")
        .args(["-C"])
        .arg(&bin)
        .output()
        .expect("nm");
    let nm_txt = String::from_utf8_lossy(&nm.stdout);
    let cold_syms = nm_txt.lines().filter(|l| l.contains("__zw_cold")).count();
    assert_eq!(
        cold_syms, 1,
        "only dot_i32 should have __zw_cold (cos_u8 inlined):\n{nm_txt}"
    );
}

#[test]
fn law4_hygiene_bridge_emit_under_18kb_ascii_no_clamp_no_hardcoding() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let bridge_emit = root.join("src/cli/cargo_wrap/bridge_emit.rs");
    let test_file = root.join("tests/v0421_p4_bridge_token_and_epilogue_laws.rs");
    let bytes = fs::metadata(&bridge_emit).expect("stat").len();
    assert!(
        bytes < 18_000,
        "bridge_emit.rs={bytes} B must remain strictly < 18,000 B"
    );
    for p in [&bridge_emit, &test_file] {
        let s = fs::read_to_string(p).expect("read");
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
    }
    let be = fs::read_to_string(&bridge_emit).expect("read bridge_emit");
    for banned in [
        "qrcodegen",
        "structmeta",
        "ureq",
        "utf7_base64",
        "dot_bytes",
        "euclid_bytes",
        "cosine_bytes",
        "xor_popcnt",
    ] {
        assert!(
            !be.contains(banned),
            "hardcoded name {banned} in bridge_emit.rs"
        );
    }
}
