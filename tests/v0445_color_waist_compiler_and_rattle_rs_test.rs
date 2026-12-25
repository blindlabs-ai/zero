// Copyright 2026 BlindLabs
//! v0.4.45 end-to-end tests: color-waist optimizer, dead `_zero_u` elimination,
//! dynamic `simd_shuffle` / `ldexp_f32` / `floor_f32` Z3 raw-byte TV + opcode knockout,
//! and `rattle compile` compiling plain generic `.rs` to x86-64 ELF and Metal/AGX.

use std::fs;
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use zero::asm::agx::{
    AGX_DEFAULT_FUEL, AGX_GRID_DEFAULT_SEED, AgxBuffer, AgxDevice, AgxDispatchConfig, AgxInsn,
    SIMD_OP_SHUFFLE_DYN, compile_grid_rvsdg_to_agx_g14x_opt, decode_agx_insn,
    inject_agx_code_in_place, locate_agx_code, verify_agx_grid_full, verify_agx_grid_z3_tv,
};
use zero::fe::parse_rust_module;

const ZERO_BIN: &str = env!("CARGO_BIN_EXE_zero-cli");
static TMP_ID: AtomicU64 = AtomicU64::new(1);

fn temp_file(name: &str) -> PathBuf {
    let seq = TMP_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("zero_v0445_test_{}_{seq}", std::process::id()));
    let _ = fs::create_dir_all(&dir);
    dir.join(name)
}

fn decode_all_agx(code: &[u8]) -> Vec<(usize, AgxInsn)> {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off < code.len() {
        let (len, insn) = decode_agx_insn(code, off);
        assert!(len > 0, "zero-length AGX instruction at {off}");
        out.push((off, insn));
        off += len;
    }
    out
}

fn json_u64(json: &str, key: &str) -> Option<u64> {
    let pat = format!("\"{key}\":");
    let start = json.find(&pat)? + pat.len();
    let rest = &json[start..];
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end].parse::<u64>().ok()
}

#[test]
fn v88_bg_fwd_eliminates_dead_buf_len_uniforms_and_fuses_fma() {
    let src = r#"
pub fn v88_bg_fwd_f32(
    inp_a: &[f32],
    inp_b: &[f32],
    inp_c: &[f32],
    inp_d: &[f32],
    bias: &[f32],
    scale: &[f32],
    out: &mut [f32],
    gid_x: u32,
) -> f32 {
    let a = inp_a[gid_x];
    let b = inp_b[gid_x];
    let c = inp_c[gid_x];
    let d = inp_d[gid_x];
    let bi = bias[gid_x];
    let sc = scale[gid_x];
    let t0 = a * b + bi;
    let t1 = c * d + t0;
    let t2 = t1 * sc + a;
    out[gid_x] = t2;
    t2
}
"#;
    let module = parse_rust_module(src).expect("parse v88_bg_fwd_f32");
    let func = &module.functions[0];
    assert_eq!(func.bufs.len(), 7, "expected 7 buffers in v88_bg_fwd_f32");

    let (strict_art, strict_plan) =
        compile_grid_rvsdg_to_agx_g14x_opt(func, false).expect("compile strict");
    assert_eq!(strict_plan.fma_fusions, 0, "strict mode must not fuse FMA");
    assert!(
        !strict_art.msl.contains("_zero_u"),
        "dead buf_len uniforms must not emit _zero_u parameter or loads:\n{}",
        strict_art.msl
    );
    let strict_rec = verify_agx_grid_full(
        &strict_plan.opt_func,
        &strict_art,
        src.as_bytes(),
        AGX_GRID_DEFAULT_SEED,
        true,
    )
    .expect("verify strict v88_bg_fwd_f32");
    assert!(strict_rec.z3_icf, "strict z3_icf must be true");
    assert!(strict_rec.parity_lanes >= 64, "strict parity_lanes >= 64");

    let (fma_art, fma_plan) =
        compile_grid_rvsdg_to_agx_g14x_opt(func, true).expect("compile tree-fma-bound");
    assert!(
        fma_plan.fma_fusions >= 2,
        "expected >= 2 FMA fusions, got {}",
        fma_plan.fma_fusions
    );
    assert!(
        !fma_art.msl.contains("_zero_u"),
        "FMA MSL must also omit dead _zero_u:\n{}",
        fma_art.msl
    );
    assert!(
        fma_art.msl.contains("fma("),
        "FMA MSL must contain fma(:\n{}",
        fma_art.msl
    );
    let strict_insns = decode_all_agx(&strict_art.agx_code);
    let fma_insns = decode_all_agx(&fma_art.agx_code);
    let has_ffma = fma_insns
        .iter()
        .any(|(_, insn)| matches!(insn, AgxInsn::FFma32 { .. }));
    assert!(has_ffma, "AGX bytecode must emit AgxInsn::FFma32");
    assert_ne!(
        strict_insns, fma_insns,
        "strict vs tree-fma-bound AGX instruction streams must differ"
    );
    let fma_rec = verify_agx_grid_full(
        &fma_plan.opt_func,
        &fma_art,
        src.as_bytes(),
        AGX_GRID_DEFAULT_SEED,
        true,
    )
    .expect("verify FMA v88_bg_fwd_f32");
    assert!(fma_rec.z3_icf, "FMA z3_icf must be true");
    assert!(fma_rec.parity_lanes >= 64, "FMA parity_lanes >= 64");
}

#[test]
fn pl88_kh_m8_and_pl91_pack_i4_dynamic_shuffle_ldexp_floor_z3_tv() {
    let src = r#"
pub fn pl88_pl91_probe(
    inp: &[f32],
    out: &mut [f32],
    lane_id: u32,
    tid_x: u32,
    gid_x: u32,
) -> f32 {
    let x = inp[gid_x];
    let c = lane_id;
    let src_c8 = (lane_id & 24u32) | ((c + 7u32) & 7u32);
    let inv = rsqrt(x * x + 1.0);
    let sh = simd_shuffle(inv, src_c8);
    let scaled = ldexp_f32(sh, 2);
    let q = floor_f32(scaled);
    tg_store_f32(tid_x, q);
    tg_barrier();
    let loaded = tg_load_f32(tid_x);
    out[gid_x] = loaded;
    loaded
}
"#;
    let module = parse_rust_module(src).expect("parse pl88_pl91_probe");
    let func = &module.functions[0];
    let (art, plan) = compile_grid_rvsdg_to_agx_g14x_opt(func, false).expect("compile pl88_pl91");

    assert!(
        art.msl.contains("simd_shuffle("),
        "MSL missing simd_shuffle(:\n{}",
        art.msl
    );
    assert!(
        art.msl.contains("ldexp("),
        "MSL missing ldexp(:\n{}",
        art.msl
    );
    assert!(
        art.msl.contains("floor("),
        "MSL missing floor(:\n{}",
        art.msl
    );

    let rec = verify_agx_grid_full(
        &plan.opt_func,
        &art,
        src.as_bytes(),
        AGX_GRID_DEFAULT_SEED,
        true,
    )
    .expect("verify pl88_pl91_probe");
    assert!(rec.z3_icf, "z3_icf must be true");
    assert!(rec.parity_lanes >= 64, "parity_lanes >= 64");

    // Live [2, 1, 1] x [32, 1, 1] AgxDevice dispatch + non-degeneracy check.
    let n = 64usize;
    let mut vals_a = Vec::with_capacity(n);
    let mut vals_b = Vec::with_capacity(n);
    for i in 0..n {
        let base = (i as f32) * 0.25 + 0.5;
        vals_a.push(base);
        vals_b.push(base + 3.0);
    }
    let cfg = AgxDispatchConfig {
        grid_tgs: [2, 1, 1],
        tg_threads: [32, 1, 1],
        grid_threads: [64, 1, 1],
        tg_sram_bytes: 8192,
        fuel_per_simdgroup: AGX_DEFAULT_FUEL,
    };
    let mut dev_a = AgxDevice::new();
    dev_a.bind_buffer(0, AgxBuffer::from_f32(&vals_a));
    dev_a.bind_buffer(1, AgxBuffer::zeroed(n * 4));
    let stats_a = dev_a
        .dispatch_binarch(&art.binarch_bytes, cfg)
        .expect("dispatch_binarch A");
    assert!(
        stats_a.simdgroups_executed.saturating_mul(32) >= 64,
        "expected >= 64 lanes executed, got {} simdgroups",
        stats_a.simdgroups_executed
    );
    let out_a = dev_a.buffers[&1].to_f32_vec();

    let mut dev_b = AgxDevice::new();
    dev_b.bind_buffer(0, AgxBuffer::from_f32(&vals_b));
    dev_b.bind_buffer(1, AgxBuffer::zeroed(n * 4));
    let _ = dev_b
        .dispatch_binarch(&art.binarch_bytes, cfg)
        .expect("dispatch_binarch B");
    let out_b = dev_b.buffers[&1].to_f32_vec();
    assert_ne!(out_a, out_b, "mutated input buffer must change GPU output");

    // 1-byte AGX opcode mutation knockout: flip SIMD_OP_SHUFFLE_DYN -> SIMD_OP_SUM_U32 (UNSAT -> SAT).
    let insns = decode_all_agx(&art.agx_code);
    let shuffle_off = insns
        .iter()
        .find_map(|(off, insn)| match insn {
            AgxInsn::SimdOp { op, .. } if *op == SIMD_OP_SHUFFLE_DYN => Some(*off),
            _ => None,
        })
        .expect("compiled AGX code must contain SIMD_OP_SHUFFLE_DYN");
    let mut tampered_code = art.agx_code.clone();
    tampered_code[shuffle_off + 1] ^= 0x01;
    assert_ne!(
        art.agx_code, tampered_code,
        "1-byte opcode flip must mutate AGX bytecode"
    );
    let tampered_binarch =
        inject_agx_code_in_place(&art.binarch_bytes, &tampered_code).expect("inject tampered AGX");
    let mut tampered_art = art.clone();
    tampered_art.agx_code = tampered_code;
    tampered_art.binarch_bytes = tampered_binarch;
    let ko = verify_agx_grid_z3_tv(&plan.opt_func, &tampered_art, src.as_bytes());
    assert!(
        ko.is_err(),
        "1-byte SIMD_OP_SHUFFLE_DYN mutation must flip Z3 TV from UNSAT to FAIL"
    );
}

#[test]
fn rattle_compiles_generic_plain_rust_rs_to_optimal_x86_64_elf() {
    let rs_path = temp_file("plain_scalar_opt.rs");
    let elf_path = temp_file("plain_scalar_opt.o");
    let src = r#"
pub fn branchless_mix(a: u64, b: u64, c: u64) -> u64 {
    let m = a ^ b;
    let r = m.wrapping_add(c);
    let out = if a < b { r } else { m };
    let unused_dead = a.wrapping_mul(3).wrapping_add(7);
    let _ = unused_dead;
    out
}
"#;
    fs::write(&rs_path, src).expect("write plain .rs");
    let out = Command::new(ZERO_BIN)
        .arg0("rattle")
        .args([
            "compile",
            rs_path.to_str().expect("rs path utf8"),
            "--target",
            "x86_64",
            "--emit-elf",
            elf_path.to_str().expect("elf path utf8"),
            "--json",
        ])
        .output()
        .expect("run rattle compile x86_64");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "rattle compile x86_64 failed:\nstdout={stdout}\nstderr={stderr}"
    );
    let elf = fs::read(&elf_path).expect("read emitted ELF");
    assert!(
        elf.len() > 64 && &elf[..4] == b"\x7fELF",
        "emitted file must be valid ELF64"
    );
    let spills = json_u64(&stdout, "spills").expect("spills in JSON");
    let code_bytes = json_u64(&stdout, "code_bytes").expect("code_bytes in JSON");
    assert_eq!(spills, 0, "expected spills == 0, got {spills}: {stdout}");
    assert!(
        code_bytes > 0 && code_bytes <= 32,
        "dead code must be stripped from emitted x86-64 code (got {code_bytes} B): {stdout}"
    );
    assert!(
        stdout.contains("\"z3_icf\":true"),
        "expected z3_icf:true in JSON: {stdout}"
    );
    assert!(
        stdout.contains("\"target\":\"x86_64\""),
        "expected target x86_64 in JSON: {stdout}"
    );

    // Also prove live color-waist FMA fusion + orphaned-Mul DCE on plain generic `.rs`.
    let fma_rs = temp_file("plain_scalar_fma.rs");
    let fma_elf = temp_file("plain_scalar_fma.o");
    fs::write(&fma_rs, "pub fn scalar_fma(a: f32, b: f32, c: f32) -> f32 { a * b + c }\n")
        .expect("write fma .rs");
    let fma_out = Command::new(ZERO_BIN)
        .arg0("rattle")
        .args([
            "compile",
            fma_rs.to_str().expect("fma rs utf8"),
            "--target",
            "x86_64",
            "--fp-contract=tree-fma-bound",
            "--emit-elf",
            fma_elf.to_str().expect("fma elf utf8"),
            "--no-tv",
            "--json",
        ])
        .output()
        .expect("run rattle compile scalar_fma");
    let fma_stdout = String::from_utf8_lossy(&fma_out.stdout);
    assert!(
        fma_out.status.success(),
        "rattle compile scalar_fma failed:\nstdout={fma_stdout}\nstderr={}",
        String::from_utf8_lossy(&fma_out.stderr)
    );
    let fma_fusions = json_u64(&fma_stdout, "fma_fusions").expect("fma_fusions");
    let fma_dce = json_u64(&fma_stdout, "dce_pruned").expect("dce_pruned");
    let before_l1 = json_u64(&fma_stdout, "before_l1").expect("before_l1");
    let after_l1 = json_u64(&fma_stdout, "after_l1").expect("after_l1");
    assert!(fma_fusions >= 1, "expected fma_fusions >= 1: {fma_stdout}");
    assert!(fma_dce >= 1, "expected dce_pruned >= 1: {fma_stdout}");
    assert!(after_l1 < before_l1, "expected after_l1 < before_l1: {fma_stdout}");

    let _ = fs::remove_dir_all(fma_rs.parent().expect("parent"));
    let _ = fs::remove_dir_all(fma_elf.parent().expect("parent"));
    let _ = fs::remove_dir_all(rs_path.parent().expect("parent"));
    let _ = fs::remove_dir_all(elf_path.parent().expect("parent"));
}

#[test]
fn rattle_compile_auto_routes_gpu_rs_and_fails_closed_on_bad_target() {
    let rs_path = temp_file("plain_gpu_fma.rs");
    let metal_path = temp_file("plain_gpu_fma.metal");
    let src = r#"
pub fn plain_gpu_fma(
    a_buf: &[f32],
    b_buf: &[f32],
    c_buf: &[f32],
    out: &mut [f32],
    gid_x: u32,
) -> f32 {
    let a = a_buf[gid_x];
    let b = b_buf[gid_x];
    let c = c_buf[gid_x];
    let y = a * b + c;
    out[gid_x] = y;
    y
}
"#;
    fs::write(&rs_path, src).expect("write plain gpu .rs");

    let ok_out = Command::new(ZERO_BIN)
        .arg0("rattle")
        .args([
            "compile",
            rs_path.to_str().expect("rs path utf8"),
            "--target",
            "auto",
            "--emit-agx",
            metal_path.to_str().expect("metal path utf8"),
            "--fp-contract=tree-fma-bound",
            "--json",
        ])
        .output()
        .expect("run rattle compile auto gpu");
    let stdout = String::from_utf8_lossy(&ok_out.stdout);
    let stderr = String::from_utf8_lossy(&ok_out.stderr);
    assert!(
        ok_out.status.success(),
        "rattle compile auto GPU failed:\nstdout={stdout}\nstderr={stderr}"
    );
    assert!(
        stdout.contains("\"target\":\"metal\""),
        "auto target must route GPU .rs to metal: {stdout}"
    );
    assert!(
        stdout.contains("\"z3_icf\":true"),
        "expected z3_icf:true in GPU JSON: {stdout}"
    );
    let msl = fs::read_to_string(&metal_path).expect("read emitted .metal");
    assert!(msl.contains("fma("), "emitted .metal must contain fma(:\n{msl}");
    assert!(
        !msl.contains("_zero_u"),
        "emitted .metal must have zero dead _zero_u:\n{msl}"
    );

    let bad_out = Command::new(ZERO_BIN)
        .arg0("rattle")
        .args([
            "compile",
            rs_path.to_str().expect("rs path utf8"),
            "--target",
            "bogus",
        ])
        .output()
        .expect("run rattle compile bogus target");
    assert!(
        !bad_out.status.success(),
        "unknown --target must fail closed"
    );

    let _ = fs::remove_dir_all(rs_path.parent().expect("parent"));
    let _ = fs::remove_dir_all(metal_path.parent().expect("parent"));
}

#[test]
fn rattle_run_executes_pure_rt_gpu_binarch_without_rust_host() {
    let rt_path = temp_file("standalone_gpu_prog.rt");
    let bin_path = temp_file("standalone_gpu_prog.binarch");
    let src = r#"#![dialect(Rust)]
pub fn standalone_gpu_fma(
    a_buf: &[f32],
    b_buf: &[f32],
    c_buf: &[f32],
    out: &mut [f32],
    gid_x: u32,
) -> f32 {
    let a = a_buf[gid_x];
    let b = b_buf[gid_x];
    let c = c_buf[gid_x];
    let y = a * b + c;
    out[gid_x] = y;
    y
}
"#;
    fs::write(&rt_path, src).expect("write standalone .rt");

    let run_a = Command::new(ZERO_BIN)
        .arg0("rattle")
        .args([
            "run",
            rt_path.to_str().expect("rt utf8"),
            "--target",
            "agx",
            "--fp-contract=fast-fma",
            "--emit-agx",
            bin_path.to_str().expect("bin utf8"),
            "--grid",
            "64",
            "--tg",
            "32",
            "--inputs",
            "2.0,3.0,4.0,5.0",
            "--json",
        ])
        .output()
        .expect("run rattle run A");
    let stdout_a = String::from_utf8_lossy(&run_a.stdout);
    let stderr_a = String::from_utf8_lossy(&run_a.stderr);
    assert!(
        run_a.status.success(),
        "rattle run A failed:\nstdout={stdout_a}\nstderr={stderr_a}"
    );
    assert!(
        stdout_a.contains("\"target\":\"agx\""),
        "expected target agx: {stdout_a}"
    );
    assert!(
        stdout_a.contains("\"z3_icf\":true"),
        "expected fail-closed z3_icf:true: {stdout_a}"
    );
    let lanes = json_u64(&stdout_a, "lanes_executed").expect("lanes_executed");
    assert!(lanes >= 64, "expected >= 64 lanes executed, got {lanes}");
    assert!(
        stdout_a.contains("\"outputs\":[6,12,20,30,"),
        "expected exact GPU FMA outputs [6,12,20,30,...]: {stdout_a}"
    );
    let binarch = fs::read(&bin_path).expect("read emitted .binarch");
    let span = locate_agx_code(&binarch).expect("emitted .binarch must be valid MTLBinaryArchive");
    assert!(span.size > 0, "emitted .binarch AGX code span must be non-empty");

    // Counterfactual knockout: switching --inputs must change live executed .binarch outputs.
    let run_b = Command::new(ZERO_BIN)
        .arg0("rattle")
        .args([
            "run",
            rt_path.to_str().expect("rt utf8"),
            "--target",
            "agx",
            "--fp-contract=fast-fma",
            "--grid",
            "64",
            "--tg",
            "32",
            "--inputs",
            "10.0,11.0,12.0,13.0",
            "--json",
        ])
        .output()
        .expect("run rattle run B");
    let stdout_b = String::from_utf8_lossy(&run_b.stdout);
    assert!(
        run_b.status.success(),
        "rattle run B failed:\nstdout={stdout_b}\nstderr={}",
        String::from_utf8_lossy(&run_b.stderr)
    );
    assert!(
        stdout_b.contains("\"outputs\":[110,132,156,182,"),
        "expected exact GPU FMA outputs [110,132,156,182,...]: {stdout_b}"
    );
    assert_ne!(
        stdout_a.as_ref(),
        stdout_b.as_ref(),
        "mutating --inputs must change executed .binarch output"
    );

    let _ = fs::remove_dir_all(rt_path.parent().expect("parent"));
    let _ = fs::remove_dir_all(bin_path.parent().expect("parent"));
}

#[test]
fn rattle_run_uniforms_bounds_guard_flags_before_path_and_knockouts() {
    let rt_path = temp_file("guarded_uniform_scale.rt");
    let src = r#"#![dialect(Rust)]
pub fn guarded_scale(
    inp: &[f32],
    out: &mut [f32],
    alpha: f32,
    gid_x: u32,
) -> f32 {
    if gid_x < out.len() as u32 {
        let x = inp[gid_x];
        let y = x * alpha + 0.0;
        out[gid_x] = y;
        y
    } else {
        0.0
    }
}
"#;
    fs::write(&rt_path, src).expect("write guarded uniform .rt");

    // Flags placed BEFORE <prog.rt> and AFTER <prog.rt>.
    let run_a = Command::new(ZERO_BIN)
        .arg0("rattle")
        .args([
            "run",
            "--target",
            "agx",
            "--fp-contract=fast-fma",
            "--uniforms",
            "alpha=2.5",
            "--inputs",
            "1,2,3,4",
            rt_path.to_str().expect("rt utf8"),
            "--json",
        ])
        .output()
        .expect("run alpha=2.5");
    let stdout_a = String::from_utf8_lossy(&run_a.stdout);
    let stderr_a = String::from_utf8_lossy(&run_a.stderr);
    assert!(
        run_a.status.success(),
        "rattle run alpha=2.5 failed:\nstdout={stdout_a}\nstderr={stderr_a}"
    );
    assert!(stdout_a.contains("\"z3_icf\":true"), "z3_icf missing: {stdout_a}");
    let u_bound = json_u64(&stdout_a, "uniforms_bound").expect("uniforms_bound");
    assert!(
        u_bound >= 2,
        "expected >= 2 uniforms (len_buf + alpha), got {u_bound}: {stdout_a}"
    );
    assert!(
        stdout_a.contains("\"outputs\":[2.5,5,7.5,10,"),
        "expected exact scaled outputs [2.5,5,7.5,10,...]: {stdout_a}"
    );

    // Counterfactual knockout 1: switching scalar uniform alpha=10.0 changes GPU output.
    let run_b = Command::new(ZERO_BIN)
        .arg0("rattle")
        .args([
            "run",
            "--target",
            "agx",
            "--fp-contract=fast-fma",
            "--uniforms",
            "alpha=10.0",
            "--inputs",
            "1,2,3,4",
            rt_path.to_str().expect("rt utf8"),
            "--json",
        ])
        .output()
        .expect("run alpha=10.0");
    let stdout_b = String::from_utf8_lossy(&run_b.stdout);
    assert!(
        run_b.status.success(),
        "rattle run alpha=10.0 failed:\nstdout={stdout_b}\nstderr={}",
        String::from_utf8_lossy(&run_b.stderr)
    );
    assert!(
        stdout_b.contains("\"outputs\":[10,20,30,40,"),
        "expected exact scaled outputs [10,20,30,40,...]: {stdout_b}"
    );
    assert_ne!(
        stdout_a.as_ref(),
        stdout_b.as_ref(),
        "mutating scalar uniform alpha must change executed .binarch output"
    );

    // Counterfactual knockout 2: omitting required scalar uniform alpha must fail closed.
    let run_missing = Command::new(ZERO_BIN)
        .arg0("rattle")
        .args([
            "run",
            "--target",
            "agx",
            "--fp-contract=fast-fma",
            "--inputs",
            "1,2,3,4",
            rt_path.to_str().expect("rt utf8"),
            "--json",
        ])
        .output()
        .expect("run missing alpha");
    assert!(
        !run_missing.status.success(),
        "missing required scalar uniform `alpha` must fail closed"
    );

    let _ = fs::remove_dir_all(rt_path.parent().expect("parent"));
}
