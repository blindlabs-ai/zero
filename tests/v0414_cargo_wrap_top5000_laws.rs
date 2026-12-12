#![forbid(unsafe_code)]

//! Gate `v0.4.14` Lane A3 (`zero cargo` & `mir_bridge` Top-5000 Scale-Up) Laws:
//! 1. Positive MIR cast allowlist + Z3 TV UNSAT & 0-ULP parity on signed/unsigned `IntToInt`.
//! 2. Safe ABI matching (`Option<T>`, `char`/`&char` params ONLY, `&T` ok / `&mut T` rejected,
//!    `&[T; N]`/`&mut [T; N]`, 2-tuples, `#![no_implicit_prelude]` + shadowed `Some`/`None`).
//! 3. Non-macro `impl` method discovery (`self`/`&self`/`&mut self`, `Self` return, `Self::Assoc`
//!    preserved, `macro_rules! foo (...)`/`[...]`/`{...}` skipped, inline-unsafe & `forbid(unsafe_code)`).
//! 4. Bit/byte builtins (`rotate_left`/`rotate_right`, `swap_bytes`, `to_le`/`to_be`, `from_le_bytes`,
//!    `from_be_bytes`, `to_le_bytes`) + `MirVal::Tuple` indexing + end-to-end `zero cargo build|run|test`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use zero::asm::ExecSpec;
use zero::cli::cargo_wrap::tv_seam::{WITNESS_TV_DOMAIN, verify_tv_bounded};
use zero::cli::{
    CertifiedArtifact, CompileTarget, compile_and_verify_function, run_elf_exec_atomic,
};
use zero::fe::{
    compile_source_via_rustc_mir, compile_source_via_rustc_mir_permissive, parse_mir_module,
    parse_mir_module_permissive,
};
use zero::ir::{ArchProfile, DangerSignal, ZeroStubOracle};
use zero::tv::{TvVerdict, verify_emitted_kernel_bytes};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = env::temp_dir().join(format!("zero_v0414_a3_{tag}_{}_{id}", std::process::id()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn write_file(path: &Path, contents: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("mkdir parent");
    }
    fs::write(path, contents).expect("write file");
}

fn zero_cli_bin() -> PathBuf {
    if let Some(p) = env::var_os("ZERO_CLI_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return pb;
        }
    }
    if let Some(p) = option_env!("CARGO_BIN_EXE_zero-cli") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return pb;
        }
    }
    let exe = env::current_exe().expect("current_exe");
    let deps_dir = exe.parent().expect("deps dir");
    let prof_dir = deps_dir.parent().expect("profile dir");
    let same_prof = prof_dir.join("zero-cli");
    if same_prof.is_file() {
        return same_prof;
    }
    let target_root = prof_dir.parent().expect("target dir");
    let rel = target_root.join("release").join("zero-cli");
    if rel.is_file() {
        return rel;
    }
    panic!("could not locate zero-cli binary near {}", exe.display());
}

fn run_zero_cargo(proj: &Path, target_dir: &Path, strict: bool, args: &[&str]) -> Output {
    let mut cmd = Command::new(zero_cli_bin());
    cmd.current_dir(proj)
        .arg("cargo")
        .args(args)
        .env("CARGO_TARGET_DIR", target_dir)
        .env("CARGO_BUILD_JOBS", "2")
        .env("ZERO_WRAP", "1")
        .env("ZERO_WRAP_ALL_FNS", "1")
        .env("ZERO_WRAP_TRACE", "1")
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env_remove("RUSTUP_TOOLCHAIN");
    if strict {
        cmd.env("ZERO_WRAP_STRICT", "1");
    } else {
        cmd.env_remove("ZERO_WRAP_STRICT");
    }
    cmd.output().expect("spawn zero-cli cargo")
}

fn collect_manifests(target_dir: &Path) -> Vec<String> {
    fn walk(dir: &Path, out: &mut Vec<String>) {
        let Ok(rd) = fs::read_dir(dir) else {
            return;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                walk(&p, out);
            } else if p.file_name().and_then(|s| s.to_str()) == Some("zero_wrap_manifest.json") {
                out.push(fs::read_to_string(&p).expect("read manifest"));
            }
        }
    }
    let mut out = Vec::new();
    walk(target_dir, &mut out);
    out
}

fn assert_z3_parity_for_rust_src(name: &str, src: &str, expected_fns: usize, permissive: bool) {
    let m = if permissive {
        compile_source_via_rustc_mir_permissive(name, src)
    } else {
        compile_source_via_rustc_mir(name, src)
    }
    .expect("compile_source_via_rustc_mir");
    assert_eq!(m.functions.len(), expected_fns, "unexpected fn count");
    for func in &m.functions {
        let mut bundle =
            compile_and_verify_function(func, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)
                .expect("compile_and_verify_function");
        assert!(bundle.proof.code_bytes_checked > 0 && bundle.proof.blocks_checked > 0);
        let tv_ms = verify_tv_bounded(&mut bundle).expect("verify_tv_bounded");
        assert!(
            tv_ms.is_some(),
            "expected witness_bisim UNSAT for {}",
            func.name
        );
        assert_eq!(
            bundle.proof.trust_boundary.byte_tv_domain,
            WITNESS_TV_DOMAIN
        );
        let CertifiedArtifact::X86Object(obj) = &bundle.artifact else {
            panic!("expected X86Object for {}", func.name);
        };
        let tv = verify_emitted_kernel_bytes(
            &bundle.opt.optimized.func,
            &obj.witness,
            &obj.code_bytes,
            None,
            10_000,
        )
        .expect("byte-level TV");
        assert_eq!(
            tv.verdict,
            TvVerdict::ProvenEquivalent,
            "expected Z3 UNSAT for {}",
            func.name
        );
    }
}

fn eval_exec_scalar(func: &zero::ir::Function, tag: &str, scalar_args: Vec<i64>) -> u64 {
    let spec = ExecSpec {
        buf_inputs: Vec::new(),
        scalar_args,
        primary_out_buf: None,
        bench_iters: 1,
        exit_checksum: false,
        batch_blocks: 1,
    };
    let bundle =
        compile_and_verify_function(func, ArchProfile::X86_64Avx2, &CompileTarget::X86Exec(spec))
            .expect("compile X86Exec");
    let CertifiedArtifact::X86Exec(exec) = &bundle.artifact else {
        panic!("expected X86Exec for {}", func.name);
    };
    let (out, _) = run_elf_exec_atomic(tag, &exec.elf_bytes).expect("run_elf_exec_atomic");
    assert!(out.len() >= 8, "expected 8-byte scalar output for {tag}");
    u64::from_le_bytes(out[..8].try_into().expect("8 bytes"))
}

#[test]
fn law1_cast_allowlist_and_int_to_int_z3_parity() {
    let bad_casts = [
        ("f32 (IntToFloat)", "u32", "f32"),
        ("f64 (IntToFloat)", "u64", "f64"),
        ("u32 (FloatToInt)", "f32", "u32"),
        ("f64 (FloatToFloat)", "f32", "f64"),
        ("u64 (Transmute)", "u64", "u64"),
        ("*const u8 (PtrToPtr)", "*const u8", "*const u8"),
        (
            "*const u8 (PointerWithExposedProvenance)",
            "usize",
            "*const u8",
        ),
        ("usize (FnPtrAddrCast)", "fn()", "usize"),
        (
            "&dyn core::fmt::Debug (PointerCoercion(Unsize))",
            "&u32",
            "&dyn core::fmt::Debug",
        ),
        (
            "*const u8 (PointerCoercion(MutToConstPointer))",
            "*mut u8",
            "*const u8",
        ),
        ("u32 (Subtype)", "u32", "u32"),
        ("f16", "u16", "f16"),
        ("f128", "u64", "f128"),
        ("f64", "u64", "f64"),
    ];
    let cast_mir = |rhs: &str, in_ty: &str, out_ty: &str| {
        format!(
            "fn cast_case(_1: {in_ty}) -> {out_ty} {{\nlet mut _0: {out_ty};\nbb0: {{\n_0 = copy _1 as {rhs};\nreturn;\n}}\n}}"
        )
    };
    for (rhs, in_ty, out_ty) in bad_casts {
        let mir = cast_mir(rhs, in_ty, out_ty);
        let err_strict = parse_mir_module(&mir)
            .expect_err(&format!("strict MIR parser must reject `{rhs}`"))
            .to_string();
        assert!(
            err_strict.contains("unsupported MIR cast"),
            "strict MIR parser error for `{rhs}` must mention unsupported MIR cast, got: {err_strict}"
        );
        let err_perm = parse_mir_module_permissive(&mir)
            .expect_err(&format!("permissive MIR parser must reject `{rhs}`"))
            .to_string();
        assert!(
            err_perm.contains("unsupported MIR cast"),
            "permissive MIR parser error for `{rhs}` must mention unsupported MIR cast, got: {err_perm}"
        );
    }
    let ok_ctrl = cast_mir("u64 (IntToInt)", "u32", "u64");
    assert!(
        parse_mir_module(&ok_ctrl).is_ok(),
        "strict MIR parser must accept valid u32->u64 IntToInt control"
    );
    assert!(
        parse_mir_module_permissive(&ok_ctrl).is_ok(),
        "permissive MIR parser must accept valid u32->u64 IntToInt control"
    );

    let expose_mir = "fn expose_bad(_1: *const u8) -> usize {\nlet mut _0: usize;\nbb0: {\n_0 = copy _1 as usize (PointerExposeProvenance);\nreturn;\n}\n}";
    assert!(
        parse_mir_module(expose_mir).is_err(),
        "strict MIR parser must reject PointerExposeProvenance"
    );
    let expose_buf_mir = "fn expose_buf(_1: &mut [u8]) -> usize {\nlet mut _0: usize;\nlet _2: *const u8;\nbb0: {\n_2 = &raw const (*_1);\n_0 = copy _2 as usize (PointerExposeProvenance);\nreturn;\n}\n}";
    assert!(
        parse_mir_module(expose_buf_mir).is_err(),
        "strict MIR parser must reject BufPtr PointerExposeProvenance"
    );
    let expose_perm =
        parse_mir_module_permissive(expose_buf_mir).expect("permissive BufPtr expose");
    let mut oracle = ZeroStubOracle;
    let trap = expose_perm.functions[0].eval_with_host(&[], &mut [vec![0i64; 4]], &mut oracle);
    assert!(matches!(
        trap,
        Err(DangerSignal::TcbRefinementFailure { ref detail, .. })
            if detail == "eval_ptr_to_int_cast"
    ));

    let ok_src = r#"
pub fn sext_i32_to_u64(x: i32) -> u64 {
    x as u64
}
pub fn zext_u16_to_i32(x: u16) -> i32 {
    x as i32
}
pub fn trunc_u64_to_u16(x: u64) -> u16 {
    x as u16
}
pub fn char_to_u32(c: char) -> u32 {
    c as u32
}
pub fn u8_to_char_bits(b: u8) -> u32 {
    (b as char) as u32
}
"#;
    assert_z3_parity_for_rust_src("int_to_int_parity", ok_src, 5, false);
}

#[test]
fn law2_safe_abi_option_char_refs_arrays_tuples() {
    let tmp = TempDir::new("abi_ok");
    write_file(
        &tmp.path().join("Cargo.toml"),
        "[package]\nname = \"abi_ok\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_file(
        &tmp.path().join("src/lib.rs"),
        r#"#![no_implicit_prelude]
#![forbid(unsafe_code)]

extern crate core;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Option {
    Some(u8),
    None,
}

#[inline(never)]
pub fn from_hex(digit: u8) -> ::core::option::Option<u8> {
    match digit {
        b'0'..=b'9' => ::core::option::Option::Some(digit - b'0'),
        b'a'..=b'f' => ::core::option::Option::Some(digit - b'a' + 10),
        _ => ::core::option::Option::None,
    }
}

#[inline(never)]
pub fn opt_unit(flag: bool) -> ::core::option::Option<()> {
    if flag { ::core::option::Option::Some(()) } else { ::core::option::Option::None }
}

#[inline(never)]
pub fn is_digit_char(c: char) -> bool {
    c >= '0' && c <= '9'
}

#[inline(never)]
pub fn ref_char_val(c: &char, x: &u32) -> u32 {
    (*c as u32).wrapping_add(*x)
}

#[inline(never)]
pub fn sum_arr4(xs: &[u32; 4]) -> u32 {
    xs[0].wrapping_add(xs[1]).wrapping_add(xs[2]).wrapping_add(xs[3])
}

#[inline(never)]
pub fn bump_arr2(xs: &mut [u32; 2], d: u32) {
    xs[0] = xs[0].wrapping_add(d);
    xs[1] = xs[1].wrapping_sub(d);
}

#[inline(never)]
pub fn pair_mix(a: u16, b: i32) -> (u16, i32) {
    (a.wrapping_add(1), b.wrapping_sub(3))
}

#[cfg(test)]
mod tests {
    extern crate std;
    #[test]
    fn verify_runtime_abi() {
        let _ = super::Option::Some(1);
        let _ = super::Option::None;
        std::assert_eq!(super::from_hex(b'b'), ::core::option::Option::Some(11));
        std::assert_eq!(super::from_hex(b'?'), ::core::option::Option::None);
        std::assert_eq!(super::opt_unit(true), ::core::option::Option::Some(()));
        std::assert_eq!(super::opt_unit(false), ::core::option::Option::None);
        std::assert!(super::is_digit_char('7'));
        std::assert!(!super::is_digit_char('x'));
        std::assert_eq!(super::ref_char_val(&'A', &5), 70);
        std::assert_eq!(super::sum_arr4(&[1, 2, 3, 4]), 10);
        let mut pair = [10u32, 20u32];
        super::bump_arr2(&mut pair, 3);
        std::assert_eq!(pair, [13, 17]);
        std::assert_eq!(super::pair_mix(9, 10), (10, 7));
    }
}
"#,
    );
    let tdir = tmp.path().join("target_wrap");
    let out = run_zero_cargo(tmp.path(), &tdir, true, &["test", "--offline"]);
    assert!(
        out.status.success(),
        "abi_ok failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let manifests = collect_manifests(&tdir);
    assert!(!manifests.is_empty(), "expected zero_wrap_manifest.json");
    let joined = manifests.join("\n");
    for sym in [
        "from_hex",
        "opt_unit",
        "is_digit_char",
        "ref_char_val",
        "sum_arr4",
        "bump_arr2",
        "pair_mix",
    ] {
        assert!(joined.contains(sym), "expected `{sym}` spliced in {joined}");
    }

    let neg = TempDir::new("abi_neg");
    write_file(
        &neg.path().join("Cargo.toml"),
        "[package]\nname = \"abi_neg\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_file(
        &neg.path().join("src/lib.rs"),
        r#"pub fn ret_char(x: u8) -> char {
    x as char
}
pub fn ret_opt_char(x: u8) -> Option<char> {
    if x < 128 { Some(x as char) } else { None }
}
pub fn mut_scalar(x: &mut u32) {
    *x = x.wrapping_add(1);
}
pub fn float_cast(n: usize) -> f64 {
    (n as f64) * 2.0
}
"#,
    );
    let neg_tdir = neg.path().join("target_wrap");
    let neg_out = run_zero_cargo(
        neg.path(),
        &neg_tdir,
        false,
        &["build", "--release", "--offline"],
    );
    assert!(
        neg_out.status.success(),
        "neg crate must still build cleanly"
    );
    assert!(
        collect_manifests(&neg_tdir).is_empty(),
        "rejected ABI signatures must produce 0 spliced kernels"
    );
}

#[test]
fn law3_impl_discovery_self_macros_and_forbid_unsafe() {
    for forbid_unsafe in [false, true] {
        let tag = if forbid_unsafe { "forbid" } else { "inline" };
        let tmp = TempDir::new(&format!("impl_{tag}"));
        let header = if forbid_unsafe {
            "#![forbid(unsafe_code)]\n"
        } else {
            ""
        };
        write_file(
            &tmp.path().join("Cargo.toml"),
            &format!("[package]\nname = \"impl_{tag}\"\nversion = \"0.1.0\"\nedition = \"2015\"\n"),
        );
        write_file(
            &tmp.path().join("src/lib.rs"),
            &format!(
                r#"{header}
macro_rules! paren_impl (
    () => {{ impl Shadowed {{ fn bogus(x: u32) -> u32 {{ x }} }} }};
);
macro_rules! bracket_impl [
    () => {{ impl Shadowed2 {{ fn bogus2(x: u32) -> u32 {{ x }} }} }};
];
macro_rules! brace_impl {{
    () => {{ fn bogus3(x: u32) -> u32 {{ x }} }};
}}

pub struct Shadowed;
pub struct Shadowed2;

pub trait AssocTrait {{
    type Assoc;
    fn assoc_id(&self, v: Self::Assoc) -> Self::Assoc;
}}

pub trait ScalarExt {{
    fn mk(x: u32) -> Self;
    fn add_self(self, x: u32) -> u32;
    fn read_ref(&self, x: u32) -> u32;
}}

pub trait ArrExt {{
    fn bump_mut(&mut self, k: u32) -> u32;
}}

impl AssocTrait for u32 {{
    type Assoc = u32;
    fn assoc_id(&self, v: Self::Assoc) -> Self::Assoc {{
        self.wrapping_add(v)
    }}
}}

impl ScalarExt for u32 {{
    fn mk(x: u32) -> Self {{
        x.wrapping_add(7)
    }}
    fn add_self(self, x: u32) -> u32 {{
        self.wrapping_add(x)
    }}
    fn read_ref(&self, x: u32) -> u32 {{
        *self ^ x
    }}
}}

impl ArrExt for [u32; 2] {{
    fn bump_mut(&mut self, k: u32) -> u32 {{
        self[0] = self[0].wrapping_add(10);
        self[1] = self[1].wrapping_add(k);
        self[0].wrapping_add(self[1])
    }}
}}

#[cfg(test)]
mod tests {{
    use super::*;
    #[test]
    fn test_impls() {{
        let a = <u32 as ScalarExt>::mk(3);
        assert_eq!(a, 10);
        assert_eq!(a.add_self(5), 15);
        assert_eq!(a.read_ref(6), 12);
        let mut arr = [1u32, 2u32];
        assert_eq!(arr.bump_mut(4), 17);
        assert_eq!(arr, [11, 6]);
        assert_eq!(a.assoc_id(9), 19);
    }}
}}
"#
            ),
        );
        let tdir = tmp.path().join("target_wrap");
        let out = run_zero_cargo(tmp.path(), &tdir, true, &["test", "--offline"]);
        assert!(
            out.status.success(),
            "impl_{tag} failed:\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let manifests = collect_manifests(&tdir);
        assert!(!manifests.is_empty(), "expected manifest for impl_{tag}");
        let joined = manifests.join("\n");
        for expected in ["mk", "add_self", "read_ref", "bump_mut"] {
            assert!(
                joined.contains(expected),
                "expected impl method `{expected}` in {joined}"
            );
        }
        assert!(!joined.contains("bogus"), "macro_rules must be skipped");
    }
}

#[test]
fn law4_bit_bytes_z3_parity_and_e2e_build_run_test() {
    let bit_src = r#"
pub fn rot_mix(x: u32, s: u32) -> u32 {
    x.rotate_left(s).wrapping_add(x.rotate_right(s ^ 7))
}
pub fn endian_le_be(b: &[u8; 4], x: u32) -> u32 {
    let v = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    v.swap_bytes().wrapping_add(x.to_be()).wrapping_add(x.to_le())
}
pub fn bytes_roundtrip(x: u32, idx: usize) -> u8 {
    let arr = x.to_le_bytes();
    arr[idx & 3]
}
pub fn bit_counts(x: u64) -> u32 {
    x.leading_ones() + x.trailing_ones() + x.count_zeros() + (x.is_power_of_two() as u32)
}
"#;
    assert_z3_parity_for_rust_src("bit_bytes_parity", bit_src, 4, true);

    let narrow_src = r#"
pub fn rot_u8_l(x: u8, s: u32) -> u8 {
    x.rotate_left(s)
}
pub fn rot_i8_r(x: i8, s: u32) -> i8 {
    x.rotate_right(s)
}
pub fn rot_u16_l(x: u16, s: u32) -> u16 {
    x.rotate_left(s)
}
pub fn cz_u8(x: u8) -> u32 {
    x.count_zeros()
}
pub fn lo_u8(x: u8) -> u32 {
    x.leading_ones()
}
pub fn to_i8(x: i8) -> u32 {
    x.trailing_ones()
}
pub fn lo_u16(x: u16) -> u32 {
    x.leading_ones()
}
pub fn to_i32(x: i32) -> u32 {
    x.trailing_ones()
}
pub fn cz_i32(x: i32) -> u32 {
    x.count_zeros()
}
pub fn swap_u16(x: u16) -> u16 {
    x.swap_bytes()
}
"#;
    assert_z3_parity_for_rust_src("bit_bytes_narrow_parity", narrow_src, 10, false);
    let narrow_mod =
        compile_source_via_rustc_mir("bit_bytes_narrow_exec", narrow_src).expect("compile narrow");
    let find_fn = |name: &str| {
        narrow_mod
            .functions
            .iter()
            .find(|f| f.name == name || f.name.ends_with(&format!("::{name}")))
            .expect("narrow fn present")
    };
    assert_eq!(
        eval_exec_scalar(find_fn("rot_u8_l"), "rot_u8_l", vec![0x81, 1]) & 0xFF,
        0x03
    );
    assert_eq!(
        (eval_exec_scalar(
            find_fn("rot_i8_r"),
            "rot_i8_r",
            vec![0x81u8 as i8 as i64, 1]
        ) as i8),
        0xC0u8 as i8
    );
    assert_eq!(
        eval_exec_scalar(find_fn("rot_u16_l"), "rot_u16_l", vec![0x8001, 1]) & 0xFFFF,
        0x0003
    );
    assert_eq!(
        eval_exec_scalar(find_fn("cz_u8"), "cz_u8", vec![0xFF]) & 0xFFFF_FFFF,
        0
    );
    assert_eq!(
        eval_exec_scalar(find_fn("lo_u8"), "lo_u8", vec![0xFF]) & 0xFFFF_FFFF,
        8
    );
    assert_eq!(
        eval_exec_scalar(find_fn("to_i8"), "to_i8", vec![-1]) & 0xFFFF_FFFF,
        8
    );
    assert_eq!(
        eval_exec_scalar(find_fn("lo_u16"), "lo_u16", vec![0xFFF0]) & 0xFFFF_FFFF,
        12
    );
    assert_eq!(
        eval_exec_scalar(find_fn("to_i32"), "to_i32", vec![0x0000_00FF]) & 0xFFFF_FFFF,
        8
    );
    assert_eq!(
        eval_exec_scalar(find_fn("cz_i32"), "cz_i32", vec![-1]) & 0xFFFF_FFFF,
        0
    );
    assert_eq!(
        eval_exec_scalar(find_fn("swap_u16"), "swap_u16", vec![0x1234]) & 0xFFFF,
        0x3412
    );

    let tmp = TempDir::new("e2e_bin");
    write_file(
        &tmp.path().join("Cargo.toml"),
        "[package]\nname = \"e2e_bin\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_file(
        &tmp.path().join("src/main.rs"),
        r#"#![forbid(unsafe_code)]

pub fn hash_step(state: &mut [u32; 4], block: &[u8; 16]) {
    let w0 = u32::from_le_bytes([block[0], block[1], block[2], block[3]]);
    let w1 = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    let w2 = u32::from_le_bytes([block[8], block[9], block[10], block[11]]);
    let w3 = u32::from_le_bytes([block[12], block[13], block[14], block[15]]);
    let words = [w0, w1, w2, w3];
    let mut i = 0usize;
    while i < 4 {
        let a = state[i].wrapping_add(words[i]);
        state[i] = a.rotate_left(7).wrapping_add(i as u32);
        i += 1;
    }
}

fn main() {
    let mut s = [1u32, 2, 3, 4];
    let b = [1u8, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0];
    hash_step(&mut s, &b);
    println!("S={},{},{},{}", s[0], s[1], s[2], s[3]);
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_hash_step() {
        let mut s = [1u32, 2, 3, 4];
        let b = [1u8, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0];
        super::hash_step(&mut s, &b);
        assert_eq!(s, [256, 513, 770, 1027]);
    }
}
"#,
    );
    let tdir = tmp.path().join("target_wrap");
    let build_out = run_zero_cargo(
        tmp.path(),
        &tdir,
        true,
        &["build", "--release", "--offline"],
    );
    assert!(build_out.status.success(), "e2e build failed");
    let run_out = run_zero_cargo(tmp.path(), &tdir, true, &["run", "--release", "--offline"]);
    assert!(run_out.status.success(), "e2e run failed");
    assert_eq!(
        String::from_utf8_lossy(&run_out.stdout).trim(),
        "S=256,513,770,1027"
    );
    let test_out = run_zero_cargo(tmp.path(), &tdir, true, &["test", "--offline"]);
    assert!(test_out.status.success(), "e2e test failed");
    let manifests = collect_manifests(&tdir);
    assert!(!manifests.is_empty());
    assert!(manifests.join("\n").contains("hash_step"));
}
