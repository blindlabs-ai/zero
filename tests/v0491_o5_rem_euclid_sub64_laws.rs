#![forbid(unsafe_code)]

//! Gate G-O5 (`v0.4.9.1` Cone O_5): Euclidean division/remainder (`div_euclid` /
//! `rem_euclid`) and widening cast parity across `i8/i16/i32/i64` and
//! `u8/u16/u32/u64` in `fe/mir_bridge` (`+0` TCB).

#[path = "common/exec.rs"]
mod exec;

use std::fs;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use exec::run_live_elf_exec;
use zero::asm::{CompiledX86, ExecSpec, compile_x86_64_exec, verify_elf64_object};
use zero::cli::{CompileTarget, compile_and_verify_function};
use zero::fe::{compile_source_via_rustc_mir, parse_rust_fn_permissive};
use zero::ir::ArchProfile;

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

fn compile_mir_fn(name: &str, src: &str) -> (zero::cli::CertifiedFunctionBundle, CompiledX86) {
    let m = compile_source_via_rustc_mir(name, src)
        .unwrap_or_else(|e| panic!("compile_source_via_rustc_mir({name}) failed: {e}"));
    let f = m
        .functions
        .into_iter()
        .find(|f| f.name == name)
        .unwrap_or_else(|| panic!("missing function `{name}`"));
    let bundle = compile_and_verify_function(&f, PROF, &CompileTarget::X86Object)
        .unwrap_or_else(|e| panic!("compile_and_verify_function({name}) failed: {e}"));
    let obj = match &bundle.artifact {
        zero::cli::CertifiedArtifact::X86Object(c) => c.clone(),
        _ => panic!("expected X86Object"),
    };
    verify_elf64_object(&obj.elf_bytes).expect("verify_elf64_object");
    (bundle, obj)
}

fn exec_i64(bundle: &zero::cli::CertifiedFunctionBundle, args: &[i64]) -> i64 {
    let spec = ExecSpec {
        scalar_args: args.to_vec(),
        ..ExecSpec::default()
    };
    let ex = compile_x86_64_exec(&bundle.lowered, &spec).expect("compile_x86_64_exec");
    let out = run_live_elf_exec(&bundle.lowered.name, &ex.elf_bytes);
    assert_eq!(out.len(), 8, "expected 8-byte stdout");
    i64::from_le_bytes(out.try_into().unwrap())
}

fn run_c_harness(objs: &[&CompiledX86], c_main: &str) -> String {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("zero_g_o5_{}_{seq}", std::process::id()));
    fs::create_dir_all(&dir).expect("create temp dir");
    let mut cmd = Command::new("cc");
    cmd.arg("-O2");
    for (idx, obj) in objs.iter().enumerate() {
        let p = dir.join(format!("k_{idx}.o"));
        fs::write(&p, &obj.elf_bytes).expect("write .o");
        cmd.arg(p);
    }
    let c_path = dir.join("driver.c");
    let bin_path = dir.join("driver_bin");
    fs::write(&c_path, c_main).expect("write driver.c");
    cmd.arg(&c_path).arg("-o").arg(&bin_path);
    let cc_out = cmd.output().expect("invoke cc");
    assert!(
        cc_out.status.success(),
        "cc failed: {}",
        String::from_utf8_lossy(&cc_out.stderr)
    );
    let run_out = Command::new(&bin_path).output().expect("run driver_bin");
    let _ = fs::remove_dir_all(&dir);
    assert!(
        run_out.status.success(),
        "driver_bin failed ({:?}): {}",
        run_out.status,
        String::from_utf8_lossy(&run_out.stderr)
    );
    String::from_utf8(run_out.stdout).expect("utf8 stdout")
}

#[test]
fn law_signed_rem_and_div_euclid_across_widths_i8_i16_i32_i64() {
    let src = r#"
pub fn rem_i8_to_i64(a: i8, b: i8) -> i64 {
    if b <= 0 {
        return 0;
    }
    (a as i64).rem_euclid(b as i64)
}
pub fn rem_i8_narrow(a: i8, b: i8) -> i8 {
    if b >= -1 {
        return 0;
    }
    a.rem_euclid(b)
}
pub fn div_i8_narrow(a: i8, b: i8) -> i8 {
    if b >= -1 {
        return 0;
    }
    a.div_euclid(b)
}
pub fn rem_i16_narrow(a: i16, b: i16) -> i16 {
    if b >= -1 {
        return 0;
    }
    a.rem_euclid(b)
}
pub fn div_i16_narrow(a: i16, b: i16) -> i16 {
    if b >= -1 {
        return 0;
    }
    a.div_euclid(b)
}
pub fn rem_i32_widen(a: i32) -> i64 {
    (a as i64).rem_euclid(2820)
}
pub fn rem_i32_narrow(a: i32, b: i32) -> i32 {
    if b >= -1 {
        return 0;
    }
    a.rem_euclid(b)
}
pub fn div_i32_narrow(a: i32, b: i32) -> i32 {
    if b >= -1 {
        return 0;
    }
    a.div_euclid(b)
}
pub fn rem_i64_full(a: i64, b: i64) -> i64 {
    if b >= -1 {
        return 0;
    }
    a.rem_euclid(b)
}
pub fn div_i64_full(a: i64, b: i64) -> i64 {
    if b >= -1 {
        return 0;
    }
    a.div_euclid(b)
}
"#;
    let (b_r8w, o_r8w) = compile_mir_fn("rem_i8_to_i64", src);
    let (_b_r8, o_r8) = compile_mir_fn("rem_i8_narrow", src);
    let (_b_d8, o_d8) = compile_mir_fn("div_i8_narrow", src);
    let (_b_r16, o_r16) = compile_mir_fn("rem_i16_narrow", src);
    let (_b_d16, o_d16) = compile_mir_fn("div_i16_narrow", src);
    let (b_r32w, o_r32w) = compile_mir_fn("rem_i32_widen", src);
    let (_b_r32, o_r32) = compile_mir_fn("rem_i32_narrow", src);
    let (_b_d32, o_d32) = compile_mir_fn("div_i32_narrow", src);
    let (b_r64, o_r64) = compile_mir_fn("rem_i64_full", src);
    let (b_d64, o_d64) = compile_mir_fn("div_i64_full", src);

    let harv_p_year = 0x96bd_fc7a_u32 as i32;
    assert_eq!(harv_p_year, -1765933958);
    let z_harv = exec_i64(&b_r32w, &[i64::from(harv_p_year)]);
    let expected_harv = i64::from(harv_p_year).rem_euclid(2820);
    assert_eq!(z_harv, expected_harv);
    assert_ne!(
        z_harv,
        i64::from(harv_p_year) % 2820,
        "rem_euclid must differ from truncated % on negative HARV_ERR input"
    );

    let z_r8_neg = exec_i64(&b_r8w, &[-1, 19]);
    assert_eq!(z_r8_neg, (-1_i64).rem_euclid(19));
    assert_ne!(z_r8_neg, -1_i64 % 19);

    assert_eq!(exec_i64(&b_r64, &[-234, -19]), (-234_i64).rem_euclid(-19));
    assert_eq!(exec_i64(&b_d64, &[-234, -19]), (-234_i64).div_euclid(-19));
    assert_ne!(exec_i64(&b_d64, &[-234, -19]), -234_i64 / -19);

    let c_main = r#"
#include <stdint.h>
#include <stdio.h>
extern int64_t zero_rem_i8_to_i64(int64_t a, int64_t b);
extern int64_t zero_rem_i8_narrow(int64_t a, int64_t b);
extern int64_t zero_div_i8_narrow(int64_t a, int64_t b);
extern int64_t zero_rem_i16_narrow(int64_t a, int64_t b);
extern int64_t zero_div_i16_narrow(int64_t a, int64_t b);
extern int64_t zero_rem_i32_widen(int64_t a);
extern int64_t zero_rem_i32_narrow(int64_t a, int64_t b);
extern int64_t zero_div_i32_narrow(int64_t a, int64_t b);
extern int64_t zero_rem_i64_full(int64_t a, int64_t b);
extern int64_t zero_div_i64_full(int64_t a, int64_t b);

int main(void) {
    // Pass dirty upper bits in SysV registers to verify sub-64 ABI normalization.
    int64_t r8w = zero_rem_i8_to_i64((int64_t)0x77777777000000ffULL, (int64_t)0xdeadbeef00000013ULL);
    int8_t r8 = (int8_t)zero_rem_i8_narrow((int64_t)0x1234560000000080ULL, (int64_t)0x12340000000000fdULL);
    int8_t d8 = (int8_t)zero_div_i8_narrow((int64_t)0x1234560000000080ULL, (int64_t)0x12340000000000fdULL);
    int16_t r16 = (int16_t)zero_rem_i16_narrow((int64_t)0xabcd0000ffff8000ULL, (int64_t)0xbeef00000000fff9ULL);
    int16_t d16 = (int16_t)zero_div_i16_narrow((int64_t)0xabcd0000ffff8000ULL, (int64_t)0xbeef00000000fff9ULL);
    int64_t r32w = zero_rem_i32_widen((int64_t)0x5555555596bdfc7aULL);
    int32_t r32 = (int32_t)zero_rem_i32_narrow((int64_t)0x1111111180000000ULL, (int64_t)0x22222222fffffff9ULL);
    int32_t d32 = (int32_t)zero_div_i32_narrow((int64_t)0x1111111180000000ULL, (int64_t)0x22222222fffffff9ULL);
    int64_t r64 = zero_rem_i64_full(-1765933958LL, -19LL);
    int64_t d64 = zero_div_i64_full(-1765933958LL, -19LL);
    printf("%lld,%d,%d,%d,%d,%lld,%d,%d,%lld,%lld\n",
        (long long)r8w, (int)r8, (int)d8, (int)r16, (int)d16,
        (long long)r32w, (int)r32, (int)d32, (long long)r64, (long long)d64);
    return 0;
}
"#;
    let stdout = run_c_harness(
        &[
            &o_r8w, &o_r8, &o_d8, &o_r16, &o_d16, &o_r32w, &o_r32, &o_d32, &o_r64, &o_d64,
        ],
        c_main,
    );
    let expected = format!(
        "{},{},{},{},{},{},{},{},{},{}",
        (-1_i64).rem_euclid(19),
        i8::MIN.rem_euclid(-3),
        i8::MIN.div_euclid(-3),
        i16::MIN.rem_euclid(-7),
        i16::MIN.div_euclid(-7),
        i64::from(harv_p_year).rem_euclid(2820),
        i32::MIN.rem_euclid(-7),
        i32::MIN.div_euclid(-7),
        (-1765933958_i64).rem_euclid(-19),
        (-1765933958_i64).div_euclid(-19),
    );
    assert_eq!(stdout.trim(), expected);
}

#[test]
fn law_unsigned_rem_and_div_euclid_across_widths_u8_u16_u32_u64() {
    let src = r#"
pub fn rem_u8_widen(a: u8, b: u8) -> u64 {
    if b == 0 {
        return 0;
    }
    (a as u64).rem_euclid(b as u64)
}
pub fn div_u8_narrow(a: u8, b: u8) -> u8 {
    if b == 0 {
        return 0;
    }
    a.div_euclid(b)
}
pub fn rem_u16_narrow(a: u16, b: u16) -> u16 {
    if b == 0 {
        return 0;
    }
    a.rem_euclid(b)
}
pub fn div_u32_widen(a: u32, b: u32) -> i64 {
    if b == 0 {
        return 0;
    }
    (a as i64).div_euclid(b as i64)
}
pub fn rem_u64_full(a: u64, b: u64) -> u64 {
    if b == 0 {
        return 0;
    }
    a.rem_euclid(b)
}
"#;
    let (b_ru8, _) = compile_mir_fn("rem_u8_widen", src);
    let (b_du8, _) = compile_mir_fn("div_u8_narrow", src);
    let (b_ru16, _) = compile_mir_fn("rem_u16_narrow", src);
    let (b_du32, _) = compile_mir_fn("div_u32_widen", src);
    let (b_ru64, _) = compile_mir_fn("rem_u64_full", src);

    assert_eq!(
        exec_i64(&b_ru8, &[250, 19]),
        (250_u64.rem_euclid(19)) as i64
    );
    assert_eq!(exec_i64(&b_du8, &[250, 19]) as u8, 250_u8.div_euclid(19));
    assert_eq!(
        exec_i64(&b_ru16, &[65530, 128]) as u16,
        65530_u16.rem_euclid(128)
    );
    assert_eq!(
        exec_i64(&b_du32, &[i64::from(0xffff_fffe_u32), 19]),
        (0xffff_fffe_u32 as i64).div_euclid(19)
    );
    assert_eq!(
        exec_i64(&b_ru64, &[u64::MAX as i64, 19]) as u64,
        u64::MAX.rem_euclid(19)
    );
}

#[test]
fn law_months_preceding_molad_exact_euclid_parity() {
    let src = r#"
pub fn months_preceding_molad(h_year: i32) -> i64 {
    (235 * (i64::from(h_year) - 1) + 1).div_euclid(19)
}
"#;
    let (b_molad, _) = compile_mir_fn("months_preceding_molad", src);
    for yr in [-100_000_i32, -1, 0, 1, 2, 19, 20, 5785] {
        let expected = (235 * (i64::from(yr) - 1) + 1).div_euclid(19);
        assert_eq!(exec_i64(&b_molad, &[i64::from(yr)]), expected);
    }
    // Counterfactual against truncated `/` at h_year=0 (-234 / 19 = -12 vs -13):
    assert_eq!(exec_i64(&b_molad, &[0]), -13);
    assert_ne!(exec_i64(&b_molad, &[0]), -234_i64 / 19);
}

#[test]
fn law_kernel_fe_permissive_rem_and_div_euclid_counterfactual_i32() {
    let rem_src = r#"
pub fn cal_arith_leap(p_year: i32) -> i32 {
    if p_year.rem_euclid(2820) == 0 {
        1
    } else {
        0
    }
}
"#;
    let div_src = r#"
pub fn cal_neg_div(a: i32) -> i32 {
    a.div_euclid(19)
}
"#;
    let f_rem = parse_rust_fn_permissive(rem_src).expect("parse_rust_fn_permissive(rem)");
    let b_rem = compile_and_verify_function(&f_rem, PROF, &CompileTarget::X86Object)
        .expect("compile_and_verify_function(cal_arith_leap)");
    let f_div = parse_rust_fn_permissive(div_src).expect("parse_rust_fn_permissive(div)");
    let b_div = compile_and_verify_function(&f_div, PROF, &CompileTarget::X86Object)
        .expect("compile_and_verify_function(cal_neg_div)");

    // Counterfactual on negative i32 inputs:
    // -2820_i32 % 2820 == 0 and (-2820_i32).rem_euclid(2820) == 0, whereas
    // -1_i32.rem_euclid(2820) == 2819 != -1_i32 % 2820 (-1).
    let neg_probe = -1765933958_i32;
    let rem_fn_src = r#"
pub fn cal_neg_rem(a: i32) -> i32 {
    a.rem_euclid(2820)
}
"#;
    let f_rem_val =
        parse_rust_fn_permissive(rem_fn_src).expect("parse_rust_fn_permissive(rem_val)");
    let b_rem_val = compile_and_verify_function(&f_rem_val, PROF, &CompileTarget::X86Object)
        .expect("compile_and_verify_function(cal_neg_rem)");
    let got_rem = exec_i64(&b_rem_val, &[i64::from(neg_probe)]) as i32;
    assert_eq!(got_rem, neg_probe.rem_euclid(2820));
    assert_ne!(got_rem, neg_probe % 2820);

    assert_eq!(exec_i64(&b_rem, &[i64::from(-2820)]), 1);
    assert_eq!(exec_i64(&b_rem, &[i64::from(-1)]), 0);

    let got_div = exec_i64(&b_div, &[i64::from(-234)]) as i32;
    assert_eq!(got_div, (-234_i32).div_euclid(19));
    assert_ne!(got_div, -234_i32 / 19);
}

#[test]
fn law_permissive_untyped_lhs_literal_book_hebrew_and_unary_neg_i32() {
    let leap_src = r#"
pub fn is_hebrew_leap_year(book_year: i32) -> bool {
    (7 * book_year + 1).rem_euclid(19) < 7
}
"#;
    let neg_src = r#"
pub fn neg_seven_mul_rem(book_year: i32) -> i32 {
    (-7 * book_year + 1).rem_euclid(19)
}
"#;
    let suffixed_src = r#"
pub fn suffixed_i64_mul_rem(book_year: i32) -> i64 {
    (7_i64 * (book_year as i64) + 1).rem_euclid(19)
}
"#;
    let f_leap = parse_rust_fn_permissive(leap_src).expect("parse is_hebrew_leap_year");
    let b_leap = compile_and_verify_function(&f_leap, PROF, &CompileTarget::X86Object)
        .expect("compile is_hebrew_leap_year");
    let f_neg = parse_rust_fn_permissive(neg_src).expect("parse neg_seven_mul_rem");
    let b_neg = compile_and_verify_function(&f_neg, PROF, &CompileTarget::X86Object)
        .expect("compile neg_seven_mul_rem");
    let f_suf = parse_rust_fn_permissive(suffixed_src).expect("parse suffixed_i64_mul_rem");
    let b_suf = compile_and_verify_function(&f_suf, PROF, &CompileTarget::X86Object)
        .expect("compile suffixed_i64_mul_rem");

    let witness: i32 = -1_531_095_635;
    let rust_leap = (7_i32.wrapping_mul(witness).wrapping_add(1)).rem_euclid(19) < 7;
    let widened_i64_leap = (7_i64 * i64::from(witness) + 1).rem_euclid(19) < 7;
    assert!(rust_leap);
    assert!(!widened_i64_leap);
    let got_leap = exec_i64(&b_leap, &[i64::from(witness)]) != 0;
    assert_eq!(got_leap, rust_leap);
    assert_ne!(got_leap, widened_i64_leap);

    let rust_neg = ((-7_i32).wrapping_mul(witness).wrapping_add(1)).rem_euclid(19);
    let widened_neg = (-7_i64 * i64::from(witness) + 1).rem_euclid(19) as i32;
    assert_ne!(rust_neg, widened_neg);
    let got_neg = exec_i64(&b_neg, &[i64::from(witness)]) as i32;
    assert_eq!(got_neg, rust_neg);
    assert_ne!(got_neg, widened_neg);

    let got_suf = exec_i64(&b_suf, &[i64::from(witness)]);
    assert_eq!(got_suf, (7_i64 * i64::from(witness) + 1).rem_euclid(19));
}

#[test]
fn law_permissive_untyped_lhs_shift_preserves_width() {
    let src = r#"
pub fn shift_wide_u8(shift_u8: u8) -> i64 {
    let s = shift_u8 & 15;
    1 << s
}
"#;
    let f = parse_rust_fn_permissive(src).expect("parse shift_wide_u8");
    let b = compile_and_verify_function(&f, PROF, &CompileTarget::X86Object)
        .expect("compile shift_wide_u8");

    for s in [0_u8, 7, 8, 10, 15] {
        let got = exec_i64(&b, &[i64::from(s)]);
        let expected = 1_i64 << (s & 15);
        assert_eq!(got, expected);
        if s >= 8 {
            let truncated_u8 = i64::from(1_u8.wrapping_shl(u32::from(s)));
            assert_ne!(got, truncated_u8);
        }
    }
}
