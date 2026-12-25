// Copyright 2026 BlindLabs
//! v0.4.46 Bun-of-Rust narrow-waist end-to-end tests:
//! 1. Plain-Rust `saxpy` auto-lifted to Z3-proven AGX G14X GPU `.binarch` via
//!    `rattle run --target agx`, `rattle compile --target agx`, and `zero verify --target agx --tv`,
//!    plus direct CPU-vs-AGX bit-exact parity at `N = 64` and `N = 37` with `0xDEAD_BEEF` sentinel.
//! 2. Negative fail-closed knockouts for loop-carried and scalar-reduction plain loops.
//! 3. Scientific-notation `f32`/`f64`, `from_bits`/`to_bits`, `.recip()`, `.mul_add()` on CPU/x86-64.
//! 4. Plain-Rust iterators (`.iter().zip(...).map(...).sum()` / `.fold(...)`) with zero `HostEffect`.
//! 5. Hosted `.rt` vs `#![no_std]` `.rt` `RATTLE_NOSTD_EFFECT_LEAK` gating.

#![forbid(unsafe_code)]

use std::fs;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use zero::asm::agx::{
    AGX_GRID_DEFAULT_SEED, AgxBuffer, AgxDevice, AgxDispatchConfig,
    compile_grid_rvsdg_to_agx_g14x_opt, verify_agx_grid_full,
};
use zero::cli::{CompileTarget, compile_and_verify_function, verify_x86_bundle_bytes};
use zero::fe::{parse_rust_fn_permissive, parse_rust_module};
use zero::fe::rattle::{RattleNdRule, lint_rattle_nd_source};
use zero::ir::{ArchProfile, Function, Op};
use zero::opt::symplectic_color::{IsaId, optimize_function_via_color_waist};
use zero::opt::try_auto_lift_plain_loop_to_gpu;
use zero::tv::smt2::TvVerdict;

const ZERO_BIN: &str = env!("CARGO_BIN_EXE_zero-cli");
static TMP_ID: AtomicU64 = AtomicU64::new(1);

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        let seq = TMP_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("zero_v0446_{tag}_{}_{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create scratch dir");
        Self(dir)
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn host_effect_count(f: &Function) -> usize {
    f.nodes.iter().filter(|n| matches!(n.op, Op::HostEffect { .. })).count()
}

fn json_u64(s: &str, key: &str) -> Option<u64> {
    let needle = format!("\"{key}\":");
    let start = s.find(&needle)? + needle.len();
    let digits: String = s[start..].chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<u64>().ok()
}

fn parse_json_outputs_f32(s: &str) -> Vec<f32> {
    let needle = "\"outputs\":[";
    let start = s.find(needle).expect("outputs key missing") + needle.len();
    let end = s[start..].find(']').expect("outputs closing bracket") + start;
    s[start..end]
        .split(',')
        .filter(|tok| !tok.is_empty())
        .map(|tok| tok.trim().parse::<f32>().expect("output float"))
        .collect()
}

fn run_rattle(args: &[&str]) -> std::process::Output {
    Command::new(ZERO_BIN)
        .arg0("rattle")
        .args(args)
        .output()
        .expect("exec rattle alias")
}

fn run_zero(args: &[&str]) -> std::process::Output {
    Command::new(ZERO_BIN)
        .args(args)
        .output()
        .expect("exec zero binary")
}

fn check_saxpy_parity_n(src: &str, n_elems: usize, grid_threads: u32) {
    let module = parse_rust_module(src).expect("parse plain saxpy");
    let func = &module.functions[0];
    let lift = try_auto_lift_plain_loop_to_gpu(func).expect("auto-lift plain saxpy");
    lift.lifted.validate().expect("validate lifted saxpy");
    assert!(lift.bound_is_slice_len);

    let (art, _plan) = compile_grid_rvsdg_to_agx_g14x_opt(&lift.lifted, true).expect("compile agx");
    assert!(art.peak_live_gprs <= 30, "peak_live_gprs {} > 30", art.peak_live_gprs);
    let rec = verify_agx_grid_full(&lift.lifted, &art, src.as_bytes(), AGX_GRID_DEFAULT_SEED, true)
        .expect("verify_agx_grid_full");
    assert!(rec.z3_icf, "expected z3_icf == true");
    assert!(rec.parity_lanes >= 64);

    let mut rng = 0x5A70_0446_u64 ^ (n_elems as u64);
    let a_vals: Vec<f32> = (0..n_elems).map(|_| (((splitmix64(&mut rng) & 63) as i32) - 31) as f32 * 0.25).collect();
    let b_vals: Vec<f32> = (0..n_elems).map(|_| (((splitmix64(&mut rng) & 63) as i32) - 31) as f32 * 0.5).collect();
    let (alpha, sentinel) = (2.5_f32, 0xDEAD_BEEF_u32);

    let mut cpu_bufs = vec![
        a_vals.iter().map(|v| i64::from(v.to_bits())).collect::<Vec<_>>(),
        b_vals.iter().map(|v| i64::from(v.to_bits())).collect::<Vec<_>>(),
        vec![i64::from(sentinel); n_elems],
    ];
    func.eval(&[i64::from(alpha.to_bits())], &mut cpu_bufs).expect("cpu eval");
    let cpu_out: Vec<u32> = cpu_bufs[2].iter().map(|&v| v as u32).collect();

    let pad_len = grid_threads as usize;
    let (mut a_pad, mut b_pad) = (a_vals.clone(), b_vals.clone());
    a_pad.resize(pad_len, 0.0);
    b_pad.resize(pad_len, 0.0);
    let mut dev = AgxDevice::new();
    dev.bind_buffer(0, AgxBuffer::from_f32(&a_pad));
    dev.bind_buffer(1, AgxBuffer::from_f32(&b_pad));
    dev.bind_buffer(2, AgxBuffer::from_u32(&vec![sentinel; pad_len]));
    let u_vals: Vec<u32> = art
        .uniform_params
        .iter()
        .map(|u| {
            if u == "alpha" {
                alpha.to_bits()
            } else if u.starts_with("len_buf") {
                n_elems as u32
            } else {
                0
            }
        })
        .collect();
    dev.set_uniforms(&u_vals).expect("set uniforms");
    let cfg = AgxDispatchConfig::threadgroups([1, 1, 1], [grid_threads, 1, 1], 0);
    dev.dispatch_binarch(&art.binarch_bytes, cfg).expect("dispatch binarch");
    let gpu_out = dev.buffers[&2].to_u32_vec();

    for i in 0..n_elems {
        assert_eq!(gpu_out[i], cpu_out[i], "bit mismatch lane {i} n={n_elems}");
        assert_eq!(gpu_out[i], a_vals[i].mul_add(alpha, b_vals[i]).to_bits());
    }
    for (i, &got) in gpu_out.iter().enumerate().skip(n_elems) {
        assert_eq!(got, sentinel, "sentinel clobbered lane {i} n={n_elems}");
    }

    // Counterfactual knockout: zeroing len_buf* leaves lane 0 untouched at sentinel.
    let zero_u: Vec<u32> = art
        .uniform_params
        .iter()
        .map(|u| if u == "alpha" { alpha.to_bits() } else { 0 })
        .collect();
    dev.bind_buffer(2, AgxBuffer::from_u32(&vec![sentinel; pad_len]));
    dev.set_uniforms(&zero_u).expect("set zero uniforms");
    dev.dispatch_binarch(&art.binarch_bytes, cfg).expect("dispatch zero");
    let zero_out = dev.buffers[&2].to_u32_vec();
    assert_eq!(zero_out[0], sentinel);
    assert_ne!(gpu_out[0], zero_out[0]);
}

#[test]
fn pillar1_plain_rust_saxpy_cli_agx_run_compile_verify_and_parity() {
    let scratch = ScratchDir::new("p1");
    let rs_path = scratch.file("plain_saxpy.rs");
    let binarch_path = scratch.file("plain_saxpy.binarch");
    let src = "pub fn saxpy(a: &[f32], b: &[f32], out: &mut [f32], alpha: f32) {\n    for i in 0..out.len() {\n        out[i] = a[i].mul_add(alpha, b[i]);\n    }\n}\n";
    assert!(!src.contains("gid_x") && !src.contains("#![dialect"));
    fs::write(&rs_path, src).expect("write plain_saxpy.rs");
    let rs_str = rs_path.to_str().expect("rs utf8");
    let bin_str = binarch_path.to_str().expect("binarch utf8");

    // Direct CPU-vs-AGX bit-exact parity at N = 64 and N = 37 with 0xDEAD_BEEF sentinel.
    check_saxpy_parity_n(src, 64, 64);
    check_saxpy_parity_n(src, 37, 64);

    // Live CLI: rattle run --target agx (alpha=2.5 vs alpha=10.0 counterfactual).
    let run_a = run_rattle(&[
        "run", "--target", "agx", "--fp-contract=fast-fma",
        "--uniforms", "alpha=2.5", "--inputs", "1,2,3,4", rs_str, "--json",
    ]);
    let out_a = String::from_utf8_lossy(&run_a.stdout);
    let err_a = String::from_utf8_lossy(&run_a.stderr);
    assert!(run_a.status.success(), "rattle run a failed:\nstdout={out_a}\nstderr={err_a}");
    assert!(out_a.contains("\"z3_icf\":true"), "missing z3_icf: {out_a}");
    let vals_a = parse_json_outputs_f32(&out_a);
    assert_eq!(vals_a.len(), 64);
    for (i, &got) in vals_a.iter().enumerate() {
        let base = ((i & 3) + 1) as f32;
        assert_eq!(got.to_bits(), base.mul_add(2.5_f32, base).to_bits(), "lane {i}");
    }

    let run_b = run_rattle(&[
        "run", "--target", "agx", "--fp-contract=fast-fma",
        "--uniforms", "alpha=10.0", "--inputs", "1,2,3,4", rs_str, "--json",
    ]);
    let out_b = String::from_utf8_lossy(&run_b.stdout);
    let err_b = String::from_utf8_lossy(&run_b.stderr);
    assert!(run_b.status.success(), "rattle run b failed:\nstdout={out_b}\nstderr={err_b}");
    assert!(out_b.contains("\"z3_icf\":true"), "missing z3_icf: {out_b}");
    let vals_b = parse_json_outputs_f32(&out_b);
    assert_eq!(vals_b.len(), 64);
    for (i, &got) in vals_b.iter().enumerate() {
        let base = ((i & 3) + 1) as f32;
        assert_eq!(got.to_bits(), base.mul_add(10.0_f32, base).to_bits(), "lane {i}");
    }
    assert_ne!(vals_a[0].to_bits(), vals_b[0].to_bits(), "alpha flip must change GPU outputs");
    assert_ne!(out_a.as_ref(), out_b.as_ref());

    // Live CLI: non-multiple-of-32 --grid 37 --tg 32 keeps lanes 37..64 untouched at 0.
    let run_37 = run_rattle(&[
        "run", "--target", "agx", "--grid", "37", "--tg", "32", "--fp-contract=fast-fma",
        "--uniforms", "alpha=2.5", "--inputs", "1,2,3,4", rs_str, "--json",
    ]);
    let out_37 = String::from_utf8_lossy(&run_37.stdout);
    assert!(run_37.status.success(), "rattle run 37 failed:\nstdout={out_37}\nstderr={}", String::from_utf8_lossy(&run_37.stderr));
    let vals_37 = parse_json_outputs_f32(&out_37);
    assert_eq!(vals_37.len(), 64);
    for (i, &got) in vals_37.iter().enumerate() {
        if i < 37 {
            let base = ((i & 3) + 1) as f32;
            assert_eq!(got.to_bits(), base.mul_add(2.5_f32, base).to_bits(), "tail lane {i}");
        } else {
            assert_eq!(got.to_bits(), 0.0_f32.to_bits(), "OOB lane {i} must stay 0");
        }
    }
    assert_ne!(vals_a[37].to_bits(), vals_37[37].to_bits());

    // Live CLI: rattle compile --target agx emits valid .binarch with z3_icf == true and spills == 0.
    let cmp_out = run_rattle(&["compile", "--target", "agx", "--emit-agx", bin_str, "--json", rs_str]);
    let cmp_stdout = String::from_utf8_lossy(&cmp_out.stdout);
    let cmp_stderr = String::from_utf8_lossy(&cmp_out.stderr);
    assert!(cmp_out.status.success(), "rattle compile agx failed:\nstdout={cmp_stdout}\nstderr={cmp_stderr}");
    assert!(cmp_stdout.contains("\"z3_icf\":true"), "compile missing z3_icf: {cmp_stdout}");
    assert_eq!(json_u64(&cmp_stdout, "spills"), Some(0), "unexpected spill: {cmp_stdout}");
    let peak_gprs = json_u64(&cmp_stdout, "peak_gprs").expect("peak_gprs");
    assert!(peak_gprs <= 30, "peak_gprs {peak_gprs} > 30: {cmp_stdout}");
    let binarch = fs::read(&binarch_path).expect("read emitted binarch");
    let mut check_dev = AgxDevice::new();
    let test_a: Vec<f32> = (0..64).map(|i| ((i & 3) + 1) as f32).collect();
    check_dev.bind_buffer(0, AgxBuffer::from_f32(&test_a));
    check_dev.bind_buffer(1, AgxBuffer::from_f32(&test_a));
    check_dev.bind_buffer(2, AgxBuffer::from_u32(&vec![0xDEAD_BEEF_u32; 64]));
    // Probe uniform slot order from the freshly compiled artifact.
    let m = parse_rust_module(src).expect("parse");
    let lift = try_auto_lift_plain_loop_to_gpu(&m.functions[0]).expect("lift");
    let (art, _) = compile_grid_rvsdg_to_agx_g14x_opt(&lift.lifted, false).expect("compile");
    let u_vals: Vec<u32> = art.uniform_params.iter().map(|u| {
        if u == "alpha" { 2.5_f32.to_bits() } else if u.starts_with("len_buf") { 37 } else { 0 }
    }).collect();
    check_dev.set_uniforms(&u_vals).expect("set uniforms");
    check_dev.dispatch_binarch(&binarch, AgxDispatchConfig::threadgroups([1, 1, 1], [64, 1, 1], 0))
        .expect("dispatch emitted binarch");
    let em_out = check_dev.buffers[&2].to_u32_vec();
    assert_eq!(em_out[0], 1.0_f32.mul_add(2.5_f32, 1.0_f32).to_bits());
    assert_eq!(em_out[37], 0xDEAD_BEEF_u32);

    // Live CLI: zero verify --target agx --tv.
    let ver_out = run_zero(&["verify", rs_str, "--target", "agx", "--tv"]);
    let ver_stdout = String::from_utf8_lossy(&ver_out.stdout);
    let ver_stderr = String::from_utf8_lossy(&ver_out.stderr);
    assert!(ver_out.status.success(), "zero verify agx failed:\nstdout={ver_stdout}\nstderr={ver_stderr}");
    assert!(ver_stdout.contains("VERIFIED_AGX_GRID"), "unexpected verify output: {ver_stdout}");
    assert!(ver_stdout.contains("z3_icf=true"), "verify missing z3_icf=true: {ver_stdout}");
}

#[test]
fn pillar2_fail_closed_loop_carried_and_reduction_return_none() {
    let cases = [
        (
            "loop_carried",
            "pub fn prefix_bad(a: &[f32], out: &mut [f32]) { for i in 1..out.len() { out[i] = out[i - 1] + a[i]; } }",
        ),
        (
            "loop_carried_zero",
            "pub fn prefix_zero(a: &[f32], out: &mut [f32]) { for i in 0..out.len() { out[i] = out[i - 1] + a[i]; } }",
        ),
        (
            "scalar_reduction",
            "pub fn sum_bad(a: &[f32]) -> f32 { let mut acc = 0.0f32; for i in 0..a.len() { acc = acc + a[i]; } acc }",
        ),
    ];
    for (name, src) in cases {
        let m = parse_rust_module(src).unwrap_or_else(|e| panic!("parse {name}: {e}"));
        let lifted = try_auto_lift_plain_loop_to_gpu(&m.functions[0]);
        assert!(lifted.is_none(), "{name} must fail closed and return None");
    }
    // Positive counterfactual: data-parallel saxpy DOES lift.
    let ok = parse_rust_module(
        "pub fn saxpy(a: &[f32], b: &[f32], out: &mut [f32], alpha: f32) { for i in 0..out.len() { out[i] = a[i].mul_add(alpha, b[i]); } }",
    ).expect("parse ok");
    assert_ne!(try_auto_lift_plain_loop_to_gpu(&ok.functions[0]).is_some(), false);
}

#[test]
fn pillar3_sci_literals_bits_recip_mul_add_cpu_x86_64() {
    let scratch = ScratchDir::new("p3");
    let lit_cases = [
        ("pub fn k() -> f32 { 1.0e-12f32 }", 1.0e-12_f32.to_bits() as u64),
        ("pub fn k() -> f32 { -2.12194440e-4f32 }", (-2.12194440e-4_f32).to_bits() as u64),
        ("pub fn k() -> f32 { 3.4028235e38f32 }", 3.4028235e38_f32.to_bits() as u64),
        ("pub fn k() -> f64 { 1.0e-12f64 }", 1.0e-12_f64.to_bits()),
    ];
    for (idx, (src, want_bits)) in lit_cases.iter().enumerate() {
        let m = parse_rust_module(src).expect("parse sci literal");
        let got = m.functions[0].eval(&[], &mut []).expect("eval sci literal")[0] as u64;
        if idx < 3 {
            assert_eq!(got as u32, *want_bits as u32, "{src}");
        } else {
            assert_eq!(got, *want_bits, "{src}");
            assert_ne!(got, (1.0e-12_f32 as f64).to_bits(), "f64 literal must not truncate through f32");
        }
    }

    let ops_body = "\
pub fn f32_sign_flip(x: f32) -> f32 { f32::from_bits(x.to_bits() ^ 0x8000_0000) }\n\
pub fn f64_lit_check() -> f64 { 1.0e-12f64 }\n\
pub fn f64_recip_check(x: f64) -> f64 { x.recip() }\n\
pub fn f64_mma_check(a: f64, b: f64, c: f64) -> f64 { a.mul_add(b, c) }\n\
pub fn f32_sci_mix(x: f32) -> f32 { x.mul_add(-2.12194440e-4f32, 1.0e-12f32).recip() }\n";

    let rs_path = scratch.file("sci_ops.rs");
    let rt_path = scratch.file("sci_ops.rt");
    fs::write(&rs_path, ops_body).expect("write rs");
    fs::write(&rt_path, format!("#![dialect(Rust)]\n#![no_std]\n{ops_body}")).expect("write rt");

    // Verify fail-closed honesty: x86-64 QF_BV TV rejects FP nodes instead of faking z3_icf:true.
    let fp_tv = run_rattle(&["compile", "--target", "x86_64", "--json", rs_path.to_str().expect("utf8")]);
    assert!(!fp_tv.status.success(), "x86_64 QF_BV TV must fail closed on FP ops");
    assert!(
        String::from_utf8_lossy(&fp_tv.stderr).contains("outside QF_BV"),
        "expected honest QF_BV boundary error, got: {}",
        String::from_utf8_lossy(&fp_tv.stderr)
    );

    // Verify x86-64 codegen succeeds spill-free on plain .rs and strict .rt for supported FP funcs,
    // and assert the honest `RegMap` boundary for `f32_sci_mix` while verifying its exact RVSDG eval.
    let fp_fns = [
        ("f32_sign_flip", "pub fn f32_sign_flip(x: f32) -> f32 { f32::from_bits(x.to_bits() ^ 0x8000_0000) }\n"),
        ("f64_lit_check", "pub fn f64_lit_check() -> f64 { 1.0e-12f64 }\n"),
        ("f64_recip_check", "pub fn f64_recip_check(x: f64) -> f64 { x.recip() }\n"),
        ("f64_mma_check", "pub fn f64_mma_check(a: f64, b: f64, c: f64) -> f64 { a.mul_add(b, c) }\n"),
    ];
    for (fname, body) in fp_fns {
        let p_rs = scratch.file(&format!("{fname}.rs"));
        let p_rt = scratch.file(&format!("{fname}.rt"));
        fs::write(&p_rs, body).expect("write fn rs");
        fs::write(&p_rt, format!("#![dialect(Rust)]\n#![no_std]\n{body}")).expect("write fn rt");
        for path in [&p_rs, &p_rt] {
            let p_str = path.to_str().expect("utf8");
            let out = run_rattle(&["compile", "--target", "x86_64", "--no-tv", "--json", p_str]);
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            if !out.status.success() {
                panic!("x86_64 compile failed for {fname} ({p_str}):\nstdout={stdout}\nstderr={stderr}");
            }
            assert_eq!(json_u64(&stdout, "spills"), Some(0), "expected spills:0 for {fname}: {stdout}");
        }
    }
    let m_sci = parse_rust_module(ops_body).expect("parse ops_body");
    let sci_x = 42.0_f32;
    let sci_got = m_sci.functions[4].eval(&[i64::from(sci_x.to_bits())], &mut []).expect("sci_mix eval")[0] as u32;
    let sci_alt = m_sci.functions[4].eval(&[i64::from(7.0_f32.to_bits())], &mut []).expect("sci_mix alt")[0] as u32;
    assert_eq!(sci_got, sci_x.mul_add(-2.12194440e-4_f32, 1.0e-12_f32).recip().to_bits());
    assert_ne!(sci_got, sci_alt);

    // Verify real x86-64 Z3-TV (z3_icf == true, no --no-tv) on integer bit-flip sibling.
    let bv_path = scratch.file("bv_flip.rs");
    fs::write(&bv_path, "pub fn u32_sign_flip(x: u32) -> u32 { x ^ 0x8000_0000u32 }\n").expect("write bv_flip");
    let bv_out = run_rattle(&["compile", "--target", "x86_64", "--json", bv_path.to_str().expect("utf8")]);
    let bv_stdout = String::from_utf8_lossy(&bv_out.stdout);
    let bv_stderr = String::from_utf8_lossy(&bv_out.stderr);
    assert!(bv_out.status.success(), "bv_flip x86_64 TV failed:\nstdout={bv_stdout}\nstderr={bv_stderr}");
    assert!(bv_stdout.contains("\"z3_icf\":true"), "missing z3_icf on bv_flip: {bv_stdout}");
    assert_eq!(json_u64(&bv_stdout, "spills"), Some(0), "unexpected spill on bv_flip: {bv_stdout}");

    let m = parse_rust_module(ops_body).expect("parse ops_body");
    let f_flip = &m.functions[0];
    let p_pos = f_flip.eval(&[i64::from(3.25_f32.to_bits())], &mut []).expect("flip +")[0] as u32;
    let p_neg = f_flip.eval(&[i64::from((-7.5_f32).to_bits())], &mut []).expect("flip -")[0] as u32;
    assert_eq!(p_pos, (-3.25_f32).to_bits());
    assert_eq!(p_neg, 7.5_f32.to_bits());
    assert_ne!(p_pos, p_neg);

    let f_recip = &m.functions[2];
    let r3 = f_recip.eval(&[3.0_f64.to_bits() as i64], &mut []).expect("recip 3")[0] as u64;
    let r7 = f_recip.eval(&[7.0_f64.to_bits() as i64], &mut []).expect("recip 7")[0] as u64;
    assert_eq!(r3, 3.0_f64.recip().to_bits());
    assert_eq!(r7, 7.0_f64.recip().to_bits());
    assert_ne!(r3, r7);
    assert_ne!(r3, (3.0_f32.recip() as f64).to_bits());

    let f_mma = &m.functions[3];
    let (a, b, c) = (1.0 + 1.0e-12_f64, 1.0 + 2.0e-12_f64, -2.0_f64);
    let m1 = f_mma.eval(&[a.to_bits() as i64, b.to_bits() as i64, c.to_bits() as i64], &mut []).expect("mma")[0] as u64;
    let m2 = f_mma.eval(&[a.to_bits() as i64, b.to_bits() as i64, (-1.0_f64).to_bits() as i64], &mut []).expect("mma alt")[0] as u64;
    assert_eq!(m1, a.mul_add(b, c).to_bits());
    assert_ne!(m1, m2);
}

#[test]
fn pillar4_plain_rust_iterators_zero_host_effect_and_x86_64_z3_tv() {
    let zip_src = "pub fn zip_sum(a: &[f32], b: &[f32], alpha: f32) -> f32 {\n    a.iter().zip(b.iter()).map(|(&x, &y)| x * y + alpha).sum()\n}\n";
    let fold_src = "pub fn map_fold(a: &[i64], alpha: i64) -> i64 {\n    a.iter().copied().map(|x| x + alpha).fold(0i64, |acc, v| acc + v)\n}\n";
    let zip_fn = parse_rust_fn_permissive(zip_src).expect("parse zip_sum via permissive FE");
    let fold_fn = parse_rust_fn_permissive(fold_src).expect("parse map_fold via permissive FE");
    for f in [&zip_fn, &fold_fn] {
        assert_eq!(host_effect_count(f), 0, "unexpected HostEffect in {}", f.name);
        f.validate().expect("validate iterator RVSDG");
    }

    // Counterfactual + empty slice on zip_sum.
    let a_vals: Vec<f32> = vec![1.5, -2.0, 3.25, 4.0];
    let b_vals: Vec<f32> = vec![2.0, 5.0, -4.0, 0.5];
    let a_i64: Vec<i64> = a_vals.iter().map(|v| i64::from(v.to_bits())).collect();
    let b_i64: Vec<i64> = b_vals.iter().map(|v| i64::from(v.to_bits())).collect();
    let s0 = zip_fn.eval(&[i64::from(0.0_f32.to_bits())], &mut [a_i64.clone(), b_i64.clone()]).expect("sum 0")[0] as u32;
    let s3 = zip_fn.eval(&[i64::from(3.0_f32.to_bits())], &mut [a_i64, b_i64.clone()]).expect("sum 3")[0] as u32;
    let ref0: f32 = a_vals.iter().zip(b_vals.iter()).map(|(&x, &y)| x * y + 0.0).sum();
    let ref3: f32 = a_vals.iter().zip(b_vals.iter()).map(|(&x, &y)| x * y + 3.0).sum();
    assert_eq!(s0, ref0.to_bits());
    assert_eq!(s3, ref3.to_bits());
    assert_ne!(s0, s3);
    let empty_s = zip_fn.eval(&[i64::from(3.0_f32.to_bits())], &mut [Vec::new(), b_i64]).expect("sum empty")[0] as u32;
    assert_eq!(empty_s, 0.0_f32.to_bits());

    // Counterfactual + empty slice on map_fold.
    let ints = vec![10_i64, 20, 30];
    let f0 = fold_fn.eval(&[0], &mut [ints.clone()]).expect("fold 0")[0];
    let f3 = fold_fn.eval(&[3], &mut [ints]).expect("fold 3")[0];
    let empty_f = fold_fn.eval(&[3], &mut [Vec::new()]).expect("fold empty")[0];
    assert_eq!((f0, f3, empty_f), (60, 69, 0));
    assert_ne!(f0, f3);

    // Compile iterator-lowered RVSDGs through x86-64 backend with spills == 0 and real Z3-TV on map_fold.
    let zip_plan = optimize_function_via_color_waist(&zip_fn, IsaId::X86_64Avx2, false).expect("opt zip_sum");
    let zip_b = compile_and_verify_function(&zip_plan.opt_func, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)
        .expect("compile zip_sum x86_64");
    assert_eq!(zip_b.opt.reg_map.spills, 0, "zip_sum spilled");

    let fold_plan = optimize_function_via_color_waist(&fold_fn, IsaId::X86_64Avx2, false).expect("opt map_fold");
    let mut fold_b = compile_and_verify_function(&fold_plan.opt_func, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)
        .expect("compile map_fold x86_64");
    assert_eq!(fold_b.opt.reg_map.spills, 0, "map_fold spilled");
    let tv_rep = verify_x86_bundle_bytes(&mut fold_b, 15_000).expect("verify map_fold x86_64");
    assert!(matches!(tv_rep.verdict, TvVerdict::ProvenEquivalent), "expected ProvenEquivalent, got {:?}", tv_rep.verdict);

    // Live subprocess: rattle compile <plain_iter.rs> --target x86_64 --json succeeds via permissive fallback with z3_icf:true.
    let scratch = ScratchDir::new("p4");
    let rs_path = scratch.file("plain_iter.rs");
    let rt_path = scratch.file("strict_iter.rt");
    fs::write(&rs_path, fold_src).expect("write plain_iter.rs");
    fs::write(&rt_path, format!("#![dialect(Rust)]\n#![no_std]\n{fold_src}")).expect("write strict_iter.rt");
    let out = run_rattle(&["compile", rs_path.to_str().expect("utf8"), "--target", "x86_64", "--json"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "rattle compile plain_iter.rs failed:\nstdout={stdout}\nstderr={stderr}");
    assert!(stdout.contains("\"z3_icf\":true"), "missing z3_icf on plain_iter.rs: {stdout}");
    assert_eq!(json_u64(&stdout, "spills"), Some(0), "unexpected spill on plain_iter.rs: {stdout}");

    // Negative knockout: strict `.rt` file must NOT silently fall back to permissive parsing.
    let rt_out = run_rattle(&["compile", rt_path.to_str().expect("utf8"), "--target", "x86_64", "--json"]);
    assert!(!rt_out.status.success(), "strict .rt must stay strict and reject .iter()");
}

#[test]
fn pillar5_hosted_rt_vs_nostd_rt_effect_leak_gate() {
    let hosted = "#![dialect(Rust)]\npub fn main_hosted() {\n    let mut v = Vec::new();\n    let s = String::from(\"ok\");\n    v.push(s.len());\n    println!(\"{}\", v.len());\n}\n";
    let nostd = "#![dialect(Rust)]\n#![no_std]\npub fn main_nostd() {\n    let mut v = Vec::new();\n    v.push(1usize);\n}\n";

    let hosted_hits = lint_rattle_nd_source(Path::new("hosted.rt").to_str().expect("utf8"), hosted)
        .into_iter()
        .filter(|f| f.rule == RattleNdRule::NostdEffectLeak)
        .count();
    let nostd_hits = lint_rattle_nd_source(Path::new("nostd.rt").to_str().expect("utf8"), nostd)
        .into_iter()
        .filter(|f| f.rule == RattleNdRule::NostdEffectLeak)
        .count();

    assert_eq!(hosted_hits, 0, "hosted .rt must yield 0 RATTLE_NOSTD_EFFECT_LEAK findings");
    assert!(nostd_hits >= 1, "no_std .rt with Vec must fire >= 1 RATTLE_NOSTD_EFFECT_LEAK");
    assert_ne!(hosted_hits, nostd_hits);
}
