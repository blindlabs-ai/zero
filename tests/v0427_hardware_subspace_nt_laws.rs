#![forbid(unsafe_code)]

//! Gate `v0.4.27`: Commuting `Layout (NN/NT) x Hardware (11 Zen/Xeon + AArch64 + WASM32)`
//! subspace verification, zero-prep `Q * DB^T` (`NT`) live hardware `0`-ULP bit-exact
//! parity against `NN(DB^T)`, and `7/7` `--safe` Cubical Agda lock closure.

use std::env;
use std::path::PathBuf;
use std::process::Command;

use zero::asm::isle::{
    build_sgemm_f32_const_ir, build_sgemm_f32_nt_const_ir, select_function,
    select_function_for_target_cpu,
};
use zero::asm::target::{ALL_TARGET_CPUS, TargetCpu};
use zero::asm::{
    ExecSpec, compile_aarch64_object, compile_evex_object, compile_wasm32, compile_x86_64_exec,
    compile_x86_64_object, verify_wasm_module,
};
use zero::cli::run_elf_exec_atomic;
use zero::cli::scorecard::{AGDA_4_SHA256_LOCKS, verify_workspace_agda_digests};
use zero::fe::mir_bridge::compile_source_via_rustc_mir;
use zero::ir::{ArchProfile, RvsdgModule};
use zero::opt::fixpoint::analyze_function;
use zero::opt::optimize_module;
use zero::tcb::check_lowering;

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn gen_f32_vec(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            let u = (splitmix64(&mut s) >> 40) as f32 / ((1u64 << 24) as f32);
            u * 2.0 - 1.0
        })
        .collect()
}

fn transpose_f32(db: &[f32], n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; k * n];
    for j in 0..n {
        for kk in 0..k {
            out[kk * n + j] = db[j * k + kk];
        }
    }
    out
}

fn f32s_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn bytes_to_f32s(b: &[u8]) -> Vec<f32> {
    assert_eq!(b.len() % 4, 0, "output byte length must be multiple of 4");
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn exec_sgemm(
    func: &zero::ir::Function,
    a: &[f32],
    b: &[f32],
    c_len: usize,
    tag: &str,
) -> Vec<f32> {
    let fix = analyze_function(func).unwrap_or_else(|e| panic!("{tag}: analyze failed: {e:?}"));
    let lf = select_function_for_target_cpu(func, Some(&fix.witness), None, TargetCpu::Zen2)
        .unwrap_or_else(|e| panic!("{tag}: select Zen2 failed: {e:?}"));
    assert_eq!(
        lf.reg_map.stack_slots.len(),
        0,
        "{tag}: hot-loop spill stack_slots must be 0"
    );
    let obj = compile_x86_64_object(&lf)
        .unwrap_or_else(|e| panic!("{tag}: compile_x86_64_object failed: {e:?}"));
    let rmod = RvsdgModule {
        name: func.name.clone(),
        functions: vec![func.clone()],
        entry: 0,
    };
    check_lowering(&rmod, &obj.witness)
        .unwrap_or_else(|e| panic!("{tag}: TCB check_lowering failed: {e:?}"));

    let spec = ExecSpec {
        buf_inputs: vec![f32s_to_bytes(a), f32s_to_bytes(b), vec![0u8; c_len * 4]],
        scalar_args: Vec::new(),
        primary_out_buf: Some(2),
        bench_iters: 1,
        exit_checksum: false,
        batch_blocks: 0,
    };
    let exe = compile_x86_64_exec(&lf, &spec)
        .unwrap_or_else(|e| panic!("{tag}: compile_x86_64_exec failed: {e:?}"));
    let (raw, _dur) = run_elf_exec_atomic(tag, &exe.elf_bytes)
        .unwrap_or_else(|e| panic!("{tag}: live hardware exec failed: {e}"));
    bytes_to_f32s(&raw)
}

fn scalar_nt_ref(a: &[f32], db: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f64;
            for kk in 0..k {
                acc += f64::from(a[i * k + kk]) * f64::from(db[j * k + kk]);
            }
            out[i * n + j] = acc as f32;
        }
    }
    out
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
    let prof_dir = exe.parent().expect("deps").parent().expect("prof");
    let cand = prof_dir.join("zero-cli");
    if cand.is_file() {
        return cand;
    }
    prof_dir
        .parent()
        .expect("target")
        .join("release/zero-cli")
}

#[test]
fn law1_nt_matches_nn_transpose_0ulp_bitexact_live_zen2_across_all_shapes() {
    // Covers Goto 4x24 exact, Goto 4x24 with ALL tails (M%4, N%24, N%8, K%8),
    // 6x16 with ALL tails (M%6, N%16, K%8), and 6x16 fast_k8 exact.
    let shapes = [
        (48usize, 256usize, 64usize, "goto_4x24_exact"),
        (7, 265, 29, "goto_4x24_all_tails"),
        (11, 37, 19, "panel_6x16_all_tails"),
        (12, 32, 16, "panel_6x16_fast_k8"),
    ];

    for (m, n, k, tag) in shapes {
        let a1 = gen_f32_vec(0xA11C_E001 ^ (m as u64), m * k);
        let db1 = gen_f32_vec(0xB0B0_0002 ^ (n as u64), n * k);
        let db1_t = transpose_f32(&db1, n, k);

        let f_nt = build_sgemm_f32_nt_const_ir(m, n, k);
        let f_nn = build_sgemm_f32_const_ir(m, n, k);

        let out_nt = exec_sgemm(&f_nt, &a1, &db1, m * n, &format!("{tag}_nt"));
        let out_nn = exec_sgemm(&f_nn, &a1, &db1_t, m * n, &format!("{tag}_nn"));
        assert_eq!(out_nt.len(), m * n);
        assert_eq!(out_nn.len(), m * n);

        // Fundamental layout-pack commutation: Pack_NT(DB) == Pack_NN(DB^T) -> 0-ULP bit-exact!
        for idx in 0..(m * n) {
            assert_eq!(
                out_nt[idx].to_bits(),
                out_nn[idx].to_bits(),
                "{tag}: 0-ULP bit-exact commutation failed at idx={idx}: nt={} nn={}",
                out_nt[idx],
                out_nn[idx]
            );
        }

        // Verify against exact f64 scalar reference.
        let ref_f = scalar_nt_ref(&a1, &db1, m, n, k);
        let max_err = out_nt
            .iter()
            .zip(ref_f.iter())
            .map(|(x, r)| (x - r).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-3,
            "{tag}: max abs err vs f64 ref too high: {max_err}"
        );

        // Counterfactual non-degeneracy: distinct input produces distinct output.
        let a2 = gen_f32_vec(0xDEAD_BEEF ^ (k as u64), m * k);
        let out_nt_2 = exec_sgemm(&f_nt, &a2, &db1, m * n, &format!("{tag}_nt_cf"));
        assert_ne!(
            out_nt, out_nt_2,
            "{tag}: counterfactual non-degeneracy failed"
        );
    }

    // End-to-end Rust MIR source -> zero NT Goto 4x24 live parity (zero transpose prep!).
    let mir_src = r#"
pub fn score_f32_nt_mir(q: &[f32; 512], db: &[f32; 16384], out: &mut [f32; 2048]) {
    let mut i = 0usize;
    while i < 8usize {
        let mut j = 0usize;
        while j < 256usize {
            let mut acc = 0.0f32;
            let mut k = 0usize;
            while k < 64usize {
                acc += q[i.wrapping_mul(64usize).wrapping_add(k)]
                    * db[j.wrapping_mul(64usize).wrapping_add(k)];
                k = k.wrapping_add(1usize);
            }
            out[i.wrapping_mul(256usize).wrapping_add(j)] = acc;
            j = j.wrapping_add(1usize);
        }
        i = i.wrapping_add(1usize);
    }
}
"#;
    let raw_mir = compile_source_via_rustc_mir("nt_mir_test", mir_src).expect("rustc MIR compile");
    let raw_fixes: Vec<_> = raw_mir
        .functions
        .iter()
        .map(|f| analyze_function(f).expect("analyze MIR NT fn"))
        .collect();
    let opt_mir = optimize_module(&raw_mir, &raw_fixes).expect("optimize MIR NT module");
    let f_mir = opt_mir
        .module
        .functions
        .iter()
        .find(|f| f.name.ends_with("score_f32_nt_mir"))
        .expect("find score_f32_nt_mir");
    let q = gen_f32_vec(0xCAFE_1234, 8 * 64);
    let db = gen_f32_vec(0xFACE_5678, 256 * 64);
    let out_mir = exec_sgemm(f_mir, &q, &db, 8 * 256, "mir_nt_8x256x64");
    let ref_mir = scalar_nt_ref(&q, &db, 8, 256, 64);
    let max_err = out_mir
        .iter()
        .zip(ref_mir.iter())
        .map(|(x, r)| (x - r).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err < 1e-3, "MIR NT max_err={max_err}");
}

#[test]
fn law2_all_13_hardware_subspaces_compile_tcb_and_commute() {
    let f_goto = build_sgemm_f32_nt_const_ir(48, 256, 64);
    let f_tail = build_sgemm_f32_nt_const_ir(7, 265, 29);
    let fix_goto = analyze_function(&f_goto).expect("analyze goto NT");
    let fix_tail = analyze_function(&f_tail).expect("analyze tail NT");

    let mut zen2_bytes = Vec::new();
    let mut zen4_bytes = Vec::new();
    let mut zen1_bytes = Vec::new();

    // 1..11: All 11 x86-64 Zen and Xeon hardware subspaces (VEX + EVEX 512-bit)
    for &cpu in &ALL_TARGET_CPUS {
        for (func, fix, label) in [
            (&f_goto, &fix_goto, "48x256x64"),
            (&f_tail, &fix_tail, "7x265x29"),
        ] {
            let lf = select_function_for_target_cpu(func, Some(&fix.witness), None, cpu)
                .unwrap_or_else(|e| panic!("cpu={cpu:?} {label}: select failed: {e:?}"));
            assert_eq!(
                lf.reg_map.stack_slots.len(),
                0,
                "cpu={cpu:?} {label}: zero hot-loop spills violated"
            );
            let obj = if cpu.spec().evex_512 {
                compile_evex_object(&lf)
            } else {
                compile_x86_64_object(&lf)
            }
            .unwrap_or_else(|e| panic!("cpu={cpu:?} {label}: compile failed: {e:?}"));
            let rmod = RvsdgModule {
                name: func.name.clone(),
                functions: vec![func.clone()],
                entry: 0,
            };
            check_lowering(&rmod, &obj.witness)
                .unwrap_or_else(|e| panic!("cpu={cpu:?} {label}: TCB check_lowering failed: {e:?}"));
            assert_eq!(
                obj.uses_avx512,
                cpu.spec().evex_512,
                "cpu={cpu:?} {label}: EVEX 512-bit usage mismatch"
            );
            if label == "48x256x64" {
                match cpu {
                    TargetCpu::Zen1 => zen1_bytes = obj.code_bytes.clone(),
                    TargetCpu::Zen2 => zen2_bytes = obj.code_bytes.clone(),
                    TargetCpu::Zen4 => zen4_bytes = obj.code_bytes.clone(),
                    _ => {}
                }
            }
        }
    }
    // Counterfactual: hardware subspaces genuinely specialize machine code (Zen1 6x16 vs Zen2 4x24 vs Zen4 EVEX 8x32)
    assert_ne!(zen1_bytes, zen4_bytes, "Zen1 VEX must differ from Zen4 EVEX");
    assert_ne!(zen2_bytes, zen4_bytes, "Zen2 4x24 must differ from Zen4 EVEX");

    // 12: AArch64 NEON hardware subspace (EM_AARCH64 ELF64 + witness)
    let f_port = build_sgemm_f32_nt_const_ir(4, 16, 16);
    let fix_port = analyze_function(&f_port).expect("analyze portable NT");
    let lf_arm = select_function(
        &f_port,
        Some(&fix_port.witness),
        None,
        ArchProfile::Aarch64Neon,
    )
    .expect("select AArch64 NT");
    let arm_obj = compile_aarch64_object(&lf_arm).expect("compile_aarch64_object NT");
    assert!(arm_obj.direct_insns > 0 && !arm_obj.code_bytes.is_empty());
    assert_eq!(&arm_obj.elf_bytes[0..4], b"\x7fELF");
    let e_machine = u16::from_le_bytes([arm_obj.elf_bytes[18], arm_obj.elf_bytes[19]]);
    assert_eq!(e_machine, 183, "expected EM_AARCH64 (183)");

    // 13: WASM32 SIMD128 hardware subspace (structured module + verify_wasm_module)
    let lf_wasm = select_function(
        &f_port,
        Some(&fix_port.witness),
        None,
        ArchProfile::Wasm32Simd128,
    )
    .expect("select Wasm32 NT");
    let wasm_obj = compile_wasm32(&lf_wasm).expect("compile_wasm32 NT");
    assert_eq!(&wasm_obj.wasm_bytes[0..4], b"\0asm");
    let wsum = verify_wasm_module(&wasm_obj.wasm_bytes).expect("verify_wasm_module NT");
    assert!(wsum.function_count >= 1);
    assert_ne!(arm_obj.code_bytes, wasm_obj.wasm_bytes);
}

#[test]
fn law3_agda_hardware_subspace_locked_7_of_7_and_sync_passes() {
    let ws = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let n_locks = AGDA_4_SHA256_LOCKS.len();
    assert!(n_locks >= 7, "expected >= 7 locked Agda specs, got {n_locks}");
    assert!(
        AGDA_4_SHA256_LOCKS
            .iter()
            .any(|&(f, _)| f == "ZeroHardwareSubspace.agda"),
        "ZeroHardwareSubspace.agda must be SHA-256 locked"
    );
    let n_agda = verify_workspace_agda_digests(&ws).expect("Agda SHA-256 locks");
    assert_eq!(n_agda, n_locks);

    let out = Command::new(zero_cli_bin())
        .args(["agda-sync", "--check", "--root"])
        .arg(&ws)
        .output()
        .expect("run zero-cli agda-sync --check");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "agda-sync --check failed:\nstdout={stdout}\nstderr={stderr}"
    );
    let expected = format!("modules={n_locks} targets=3 updated=0 fuzz_pos=31/31 fuzz_adv=99/99");
    assert!(
        stdout.contains(&expected),
        "unexpected agda-sync output (expected {expected}): {stdout}"
    );
}
