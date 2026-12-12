//! Live hardware A/B benchmark suite comparing Rust reference kernels and
//! certified `zero` binaries (single-call and 16 KiB L1 batched) with bit-exact parity validation.

#![forbid(unsafe_code)]

mod live_bench_support;

use std::hint::black_box;
use std::time::Instant;

use live_bench_support::{
    hex_encode, kernel_exec_spec, measure_rustc_o3_baselines, measure_rustc_o3_multiblock,
    to_i32_le, to_i64_le, to_u32_le,
};
use zero::asm::ExecSpec;
use zero::cli::bench_h2h::execute_h2h_bench;
use zero::cli::bench_kernels::{
    BENCH_KERNELS, ref_backward_deque_idx, ref_byte_cmp_ct, ref_cyclic_slice_acc,
    ref_idct8_1d_combine, ref_rans_refill_branchless, ref_wtx_mask_xor8_u32, ref_zcc_paeth_pred8,
    ref_zcc_zigzag_u8_8,
};
use zero::cli::bench_multiblock::{
    MULTIBLOCK_LENS, build_byte_cmp_ct_128_ir, build_sgemm_f32_const_ir,
    build_strip_mined_slice_acc_ir, build_strip_mined_slice_xor_map_u32_ir,
    build_u8_theta_map_xor_ir, detect_zen2_ghz, gen_i32_inputs, gen_i64_inputs, gen_sgemm_a,
    gen_sgemm_b, gen_u32_inputs, ref_byte_cmp_ct_n, ref_sgemm_ikj, ref_slice_acc_i32,
    ref_slice_xor_map_u32, ref_u8_theta_map_xor,
};
use zero::cli::{
    CertifiedArtifact, CompileTarget, compile_and_verify_function, run_elf_exec_atomic,
};
use zero::ir::{ArchProfile, ElemTy, MachineOp};

fn median_ns(calls: u64, mut f: impl FnMut()) -> f64 {
    for _ in 0..3 {
        f();
    }
    let mut samples = [0.0f64; 9];
    for sample in &mut samples {
        let t0 = Instant::now();
        f();
        *sample = t0.elapsed().as_nanos() as f64 / calls as f64;
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[4]
}

fn is_avx2_array_kernel(name: &str) -> bool {
    matches!(
        name,
        "backward_deque_idx"
            | "byte_cmp_ct"
            | "idct8_1d_combine"
            | "zcc_paeth_pred8"
            | "zcc_zigzag_u8_8"
            | "wtx_mask_xor8_u32"
    )
}

fn kernel_batch_params(name: &str) -> (usize, u64) {
    // Size `batch_blocks` to ~16 KiB L1 data working set per kernel.
    match name {
        "backward_deque_idx" => (85, 24_576),
        "byte_cmp_ct" => (512, 4_096),
        "idct8_1d_combine" => (170, 16_384),
        "rans_refill_branchless" => (256, 8_192),
        "zcc_paeth_pred8" => (128, 16_384),
        "zcc_zigzag_u8_8" => (256, 8_192),
        "wtx_mask_xor8_u32" => (256, 8_192),
        "cyclic_slice_acc" => (256, 2_048),
        other => panic!("unknown kernel {other}"),
    }
}

#[test]
fn live_reference_baseline_and_parity_smoke() {
    const NBLK: usize = 128;
    const REPS: usize = 64;
    let calls = (NBLK * REPS) as u64;

    let a64 = vec![[1234u64; 8]; NBLK];
    let b64 = vec![[5678u64; 8]; NBLK];
    let mut o64 = vec![[0u64; 8]; NBLK];
    let t_bwd = median_ns(calls, || {
        for _ in 0..REPS {
            for i in 0..NBLK {
                ref_backward_deque_idx(
                    black_box(&a64[i]),
                    black_box(&b64[i]),
                    black_box(&mut o64[i]),
                );
            }
        }
    });

    let lhs8 = vec![[42u8; 8]; NBLK];
    let rhs8 = vec![[42u8; 8]; NBLK];
    let mut out8 = vec![[0u8; 8]; NBLK];
    let t_cmp = median_ns(calls, || {
        for _ in 0..REPS {
            for i in 0..NBLK {
                ref_byte_cmp_ct(
                    black_box(&lhs8[i]),
                    black_box(&rhs8[i]),
                    black_box(&mut out8[i]),
                );
            }
        }
    });

    let even = vec![[100_000i64; 4]; NBLK];
    let odd = vec![[50_000i64; 4]; NBLK];
    let mut o32 = vec![[0i32; 8]; NBLK];
    let t_idct = median_ns(calls, || {
        for _ in 0..REPS {
            for i in 0..NBLK {
                ref_idct8_1d_combine(
                    black_box(&even[i]),
                    black_box(&odd[i]),
                    black_box(&mut o32[i]),
                );
            }
        }
    });

    let mut rans_acc = 0u64;
    let t_rans = median_ns(calls, || {
        for _ in 0..REPS {
            for i in 0..NBLK {
                let (s, adv) =
                    ref_rans_refill_branchless(black_box(16_384 + i as u32), black_box(0xBEEFu16));
                rans_acc = rans_acc.wrapping_add(u64::from(s) ^ (adv as u64));
            }
        }
    });
    assert_ne!(rans_acc, 0);

    let w = vec![[100i32; 8]; NBLK];
    let n = vec![[110i32; 8]; NBLK];
    let nw = vec![[95i32; 8]; NBLK];
    let t_paeth = median_ns(calls, || {
        for _ in 0..REPS {
            for i in 0..NBLK {
                ref_zcc_paeth_pred8(
                    black_box(&w[i]),
                    black_box(&n[i]),
                    black_box(&nw[i]),
                    black_box(&mut o32[i]),
                );
            }
        }
    });

    let err = vec![[-17i32; 8]; NBLK];
    let t_zz = median_ns(calls, || {
        for _ in 0..REPS {
            for i in 0..NBLK {
                ref_zcc_zigzag_u8_8(black_box(&err[i]), black_box(&mut o32[i]));
            }
        }
    });

    let u32_src = vec![[0x1234_5678u32; 8]; NBLK];
    let mut u32_out = vec![[0u32; 8]; NBLK];
    let t_wtx = median_ns(calls, || {
        for _ in 0..REPS {
            for i in 0..NBLK {
                ref_wtx_mask_xor8_u32(
                    black_box(&u32_src[i]),
                    black_box(&mut u32_out[i]),
                    black_box(0xA5A5_5A5A),
                );
            }
        }
    });

    let xs = vec![7i64; 64];
    let t_cyc = median_ns((REPS * 8) as u64, || {
        for _ in 0..(REPS * 8) {
            black_box(ref_cyclic_slice_acc(black_box(&xs), black_box(64)));
        }
    });

    assert!(
        t_bwd > 0.0
            && t_cmp > 0.0
            && t_idct > 0.0
            && t_rans > 0.0
            && t_paeth > 0.0
            && t_zz > 0.0
            && t_wtx > 0.0
            && t_cyc > 0.0
    );
}

fn median_exec_ns(tag: &str, elf_bytes: &[u8], expected_bytes: Option<&[u8]>) -> f64 {
    let mut samples = [0.0f64; 5];
    for sample in &mut samples {
        let (out, dur) = run_elf_exec_atomic(tag, elf_bytes).expect("run elf exec");
        if let Some(exp) = expected_bytes {
            assert_eq!(out, exp, "parity mismatch vs Rust ref on {tag}");
        }
        *sample = dur.as_nanos() as f64;
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[2]
}

fn count_kernel_branches(compiled: &zero::asm::CompiledX86) -> usize {
    let mut branches = 0usize;
    let mut off = 0usize;
    for blk in &compiled.witness.blocks {
        for insn in &blk.instrs {
            let len = usize::from(insn.byte_len);
            let slice = &compiled.code_bytes[off..off + len];
            off += len;
            if matches!(
                insn.op,
                MachineOp::BranchIf { .. } | MachineOp::CmpBranch { .. } | MachineOp::Jump { .. }
            ) || (!slice.is_empty()
                && (matches!(slice[0], 0xE9 | 0xEB)
                    || (0x70..=0x7F).contains(&slice[0])
                    || (slice.len() >= 2 && slice[0] == 0x0F && (0x80..=0x8F).contains(&slice[1]))))
            {
                branches += 1;
            }
        }
    }
    branches
}

#[test]
fn live_zen2_certified_zero_vs_rustc_o3_benchmark() {
    let rustc_map = measure_rustc_o3_baselines();
    assert_eq!(rustc_map.len(), BENCH_KERNELS.len());

    println!(
        "\n| Kernel | rustc 1-call (ns) | zero 1-call (ns) | 1-call Speedup | rustc 16K (ns) | zero 16K (ns) | 16K Speedup | TCB (ms) | Insns | 0xC4 VEX | Parity |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|");

    for spec in BENCH_KERNELS {
        let single_iters: u64 = if spec.is_cyclic { 500_001 } else { 2_000_001 };
        let (batch_blocks, batch_outer) = kernel_batch_params(spec.name);
        let module = if spec.is_cyclic {
            zero::fe::compile_source_via_rustc_mir(spec.name, spec.source)
                .unwrap_or_else(|e| panic!("mir {}: {e}", spec.name))
        } else {
            zero::fe::parse_rust_module(spec.source)
                .unwrap_or_else(|e| panic!("fast {}: {e}", spec.name))
        };
        let func = &module.functions[0];
        let (spec_1, expected_bytes) = kernel_exec_spec(spec.name, 1, 1);
        let (spec_n, _) = kernel_exec_spec(spec.name, single_iters, 1);
        let (spec_b1, _) = kernel_exec_spec(spec.name, 1, batch_blocks);
        let (spec_bn, _) = kernel_exec_spec(spec.name, batch_outer + 1, batch_blocks);

        let b1 = compile_and_verify_function(
            func,
            ArchProfile::X86_64Avx2,
            &CompileTarget::X86Exec(spec_1),
        )
        .unwrap_or_else(|e| panic!("compile_and_verify 1 {}: {e}", spec.name));
        let tcb_ms = b1.tcb_check_ns as f64 / 1_000_000.0;
        let max_tcb_ms = if cfg!(debug_assertions) { 500.0 } else { 100.0 };
        assert!(
            tcb_ms < max_tcb_ms,
            "{} TCB check took {tcb_ms:.3} ms >= {max_tcb_ms} ms",
            spec.name
        );

        let bn = compile_and_verify_function(
            func,
            ArchProfile::X86_64Avx2,
            &CompileTarget::X86Exec(spec_n),
        )
        .unwrap_or_else(|e| panic!("compile_and_verify N {}: {e}", spec.name));
        let bb1 = compile_and_verify_function(
            func,
            ArchProfile::X86_64Avx2,
            &CompileTarget::X86Exec(spec_b1),
        )
        .unwrap_or_else(|e| panic!("compile_and_verify B1 {}: {e}", spec.name));
        let bbn = compile_and_verify_function(
            func,
            ArchProfile::X86_64Avx2,
            &CompileTarget::X86Exec(spec_bn),
        )
        .unwrap_or_else(|e| panic!("compile_and_verify BN {}: {e}", spec.name));

        let compiled_1 = match &b1.artifact {
            CertifiedArtifact::X86Exec(c) => c,
            _ => unreachable!(),
        };
        let klen = compiled_1
            .witness
            .layout
            .code_len
            .min(compiled_1.code_bytes.len());
        let kernel_bytes = &compiled_1.code_bytes[..klen];
        let has_vex_c4 = kernel_bytes.contains(&0xC4);
        let kernel_insns: usize = compiled_1
            .witness
            .blocks
            .iter()
            .map(|b| b.instrs.len())
            .sum();

        if is_avx2_array_kernel(spec.name) {
            assert!(
                has_vex_c4,
                "{} must emit real 0xC4 VEX AVX2 bytes (got {klen} bytes)",
                spec.name
            );
        }
        if spec.name == "rans_refill_branchless" {
            let branches = count_kernel_branches(compiled_1);
            assert_eq!(
                branches, 0,
                "rans_refill_branchless must have 0 branch opcodes, got {branches}"
            );
        }

        let elf_1 = &compiled_1.elf_bytes;
        let elf_n = match &bn.artifact {
            CertifiedArtifact::X86Exec(c) => &c.elf_bytes,
            _ => unreachable!(),
        };
        let elf_b1 = match &bb1.artifact {
            CertifiedArtifact::X86Exec(c) => &c.elf_bytes,
            _ => unreachable!(),
        };
        let elf_bn = match &bbn.artifact {
            CertifiedArtifact::X86Exec(c) => &c.elf_bytes,
            _ => unreachable!(),
        };

        let med_1 = median_exec_ns(spec.name, elf_1, Some(&expected_bytes));
        let med_n = median_exec_ns(spec.name, elf_n, None);
        let zero_single_ns = (med_n - med_1).max(1.0) / ((single_iters - 1) as f64);

        let med_b1 = median_exec_ns(spec.name, elf_b1, Some(&expected_bytes));
        let med_bn = median_exec_ns(spec.name, elf_bn, None);
        let batch_calls = (batch_outer * batch_blocks as u64) as f64;
        let zero_batch_ns = (med_bn - med_b1).max(1.0) / batch_calls;

        let rustc = &rustc_map[spec.name];
        assert_eq!(
            hex_encode(&expected_bytes),
            rustc.out_hex,
            "rustc -O3 vs Rust ref mismatch on {}",
            spec.name
        );
        let single_speedup = rustc.single_ns / zero_single_ns;
        let batch_speedup = rustc.batch_ns / zero_batch_ns;
        println!(
            "| `{}` | {:.3} | {:.3} | {:.2}x | {:.3} | {:.3} | {:.2}x | {:.3} | {} | {} | BIT-EXACT |",
            spec.name,
            rustc.single_ns,
            zero_single_ns,
            single_speedup,
            rustc.batch_ns,
            zero_batch_ns,
            batch_speedup,
            tcb_ms,
            kernel_insns,
            if has_vex_c4 { "YES" } else { "NO" },
        );
    }
}

fn multiblock_iters(n: usize) -> u64 {
    match n {
        64 => 200_000,
        256 => 100_000,
        1024 => 25_000,
        4096 => 10_000,
        _ => 10_000,
    }
}

#[test]
fn live_zen2_multiblock_strip_mined_benchmark() {
    let rustc_mb = measure_rustc_o3_multiblock();
    let ghz = detect_zen2_ghz();
    let kernels = [
        ("cyclic_slice_acc", 8usize),
        ("slice_acc_i32", 16usize),
        ("slice_xor_map_u32", 16usize),
    ];

    println!("\n[ZEN2-MULTIBLOCK] nominal_ghz={ghz:.2}");
    println!(
        "| Kernel | N | rustc -O3 (ns) | zero (ns) | Speedup | zero c/elem | rustc c/elem | 0xC4 VEX | Spills | Parity |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|:---:|---:|:---:|");

    for (name, _lanes) in kernels {
        for &n in MULTIBLOCK_LENS {
            let func = match name {
                "cyclic_slice_acc" => {
                    build_strip_mined_slice_acc_ir("cyclic_slice_acc", ElemTy::I64)
                }
                "slice_acc_i32" => build_strip_mined_slice_acc_ir("slice_acc_i32", ElemTy::I32),
                "slice_xor_map_u32" => build_strip_mined_slice_xor_map_u32_ir(Some(n)),
                other => panic!("unknown multiblock kernel {other}"),
            };
            func.validate()
                .unwrap_or_else(|e| panic!("validate {name}: {e}"));
            let iters = multiblock_iters(n);
            let (spec_1, expected, prefix_cmp) = match name {
                "cyclic_slice_acc" => {
                    let xs = gen_i64_inputs(n);
                    let exp = ref_cyclic_slice_acc(&xs, n).to_le_bytes().to_vec();
                    (
                        ExecSpec {
                            buf_inputs: vec![to_i64_le(&xs)],
                            scalar_args: vec![n as i64],
                            bench_iters: 1,
                            batch_blocks: 1,
                            ..ExecSpec::default()
                        },
                        exp,
                        false,
                    )
                }
                "slice_acc_i32" => {
                    let xs = gen_i32_inputs(n);
                    let exp = ref_slice_acc_i32(&xs, n).to_le_bytes().to_vec();
                    (
                        ExecSpec {
                            buf_inputs: vec![to_i32_le(&xs)],
                            scalar_args: vec![n as i64],
                            bench_iters: 1,
                            batch_blocks: 1,
                            ..ExecSpec::default()
                        },
                        exp,
                        true,
                    )
                }
                "slice_xor_map_u32" => {
                    let src_v = gen_u32_inputs(n);
                    let mask = 0xA5A5_5A5Au32;
                    let mut out_v = vec![0u32; n];
                    let wrote = ref_slice_xor_map_u32(&src_v, &mut out_v, n, mask);
                    assert_eq!(wrote, n);
                    (
                        ExecSpec {
                            buf_inputs: vec![to_u32_le(&src_v), vec![0u8; n * 4]],
                            scalar_args: vec![n as i64, i64::from(mask)],
                            primary_out_buf: Some(1),
                            bench_iters: 1,
                            batch_blocks: 1,
                            ..ExecSpec::default()
                        },
                        to_u32_le(&out_v),
                        false,
                    )
                }
                other => panic!("unknown multiblock kernel {other}"),
            };
            let mut spec_n = spec_1.clone();
            spec_n.bench_iters = iters + 1;

            let b1 = compile_and_verify_function(
                &func,
                ArchProfile::X86_64Avx2,
                &CompileTarget::X86Exec(spec_1),
            )
            .unwrap_or_else(|e| panic!("compile 1 {name} N={n}: {e}"));
            let bn = compile_and_verify_function(
                &func,
                ArchProfile::X86_64Avx2,
                &CompileTarget::X86Exec(spec_n),
            )
            .unwrap_or_else(|e| panic!("compile N {name} N={n}: {e}"));

            let c1 = match &b1.artifact {
                CertifiedArtifact::X86Exec(c) => c,
                _ => unreachable!(),
            };
            let cn = match &bn.artifact {
                CertifiedArtifact::X86Exec(c) => c,
                _ => unreachable!(),
            };
            let klen = c1.witness.layout.code_len.min(c1.code_bytes.len());
            let has_vex_c4 = c1.code_bytes[..klen].contains(&0xC4);
            assert!(
                has_vex_c4,
                "{name} N={n} must emit real 0xC4 VEX AVX2 bytes (got {klen} bytes)"
            );
            assert_eq!(b1.opt.reg_map.spills, 0, "{name} N={n} must have 0 spills");

            let (out1, _) = run_elf_exec_atomic(&format!("{name}_{n}"), &c1.elf_bytes)
                .unwrap_or_else(|e| panic!("exec {name} N={n}: {e}"));
            if prefix_cmp {
                assert_eq!(
                    &out1[..expected.len()],
                    expected.as_slice(),
                    "parity {name} N={n}"
                );
            } else {
                assert_eq!(out1, expected, "parity {name} N={n}");
            }

            let med_1 = median_exec_ns(&format!("{name}_{n}_1"), &c1.elf_bytes, None);
            let med_n = median_exec_ns(&format!("{name}_{n}_n"), &cn.elf_bytes, None);
            let zero_ns = (med_n - med_1).max(1.0) / (iters as f64);
            let rustc_ns = rustc_mb[&((*name).to_owned(), n)];
            let zero_cpe = (zero_ns * ghz) / (n as f64);
            let rustc_cpe = (rustc_ns * ghz) / (n as f64);
            let speedup = rustc_ns / zero_ns;
            println!(
                "| `{name}` | {n} | {rustc_ns:.3} | {zero_ns:.3} | {speedup:.2}x | {zero_cpe:.3} | {rustc_cpe:.3} | {} | {} | BIT-EXACT |",
                if has_vex_c4 { "YES" } else { "NO" },
                b1.opt.reg_map.spills,
            );
        }
    }
}

#[test]
fn live_zen2_wave6_1d_and_2d_sgemm_h2h_parity() {
    let mut u8_out = [0u8; 8];
    ref_u8_theta_map_xor(
        &[1, 2, 3, 4, 5, 6, 7, 8],
        &[8, 7, 6, 5, 4, 3, 2, 1],
        &mut u8_out,
        8,
    );
    assert_ne!(u8_out, [0u8; 8]);
    let mut ct_out = [0u8; 4];
    ref_byte_cmp_ct_n(&[1, 2, 3, 4], &[1, 9, 3, 4], &mut ct_out);
    assert_eq!(ct_out, [1, 0, 1, 1]);
    let a4 = gen_sgemm_a(4, 4);
    let b4 = gen_sgemm_b(4, 4);
    let mut c4 = vec![0.0f32; 16];
    ref_sgemm_ikj(&a4, &b4, &mut c4, 4, 4, 4);
    assert!(c4.iter().any(|&v| v.abs() > 0.0));
    build_u8_theta_map_xor_ir(Some(4096))
        .validate()
        .expect("u8_theta_map_xor ir");
    build_byte_cmp_ct_128_ir()
        .validate()
        .expect("byte_cmp_ct_128 ir");
    build_sgemm_f32_const_ir(64, 64, 64)
        .validate()
        .expect("sgemm_64 ir");

    let rep = execute_h2h_bench(None).expect("execute_h2h_bench");
    assert_eq!(rep.rows.len(), 26);
    for r in &rep.rows {
        assert_eq!(r.spills, 0, "spills on {}", r.key);
        assert!(r.insns > 0 && r.zero_ns > 0.0 && r.rustc_ns > 0.0);
    }
    let cyc = rep
        .rows
        .iter()
        .find(|r| r.key == "1d:cyclic_slice_acc_4096")
        .expect("cyc");
    let cyc_cpe = (cyc.zero_ns * rep.nominal_ghz) / (cyc.elems as f64);
    assert!(
        cyc_cpe < 0.30,
        "cyclic_slice_acc_4096 {cyc_cpe:.3} c/e >= 0.30"
    );
    for key in [
        "1d:u8_theta_map_xor_4096",
        "1d_batch:byte_cmp_ct_128",
        "2d:sgemm_f32_64x64x64",
        "2d:sgemm_f32_128x128x128",
        "2d:sgemm_f32_256x256x256",
    ] {
        let r = rep
            .rows
            .iter()
            .find(|r| r.key == key)
            .unwrap_or_else(|| panic!("missing {key}"));
        assert!(r.vex_c4, "{key} missing 0xC4 VEX");
        println!(
            "H2H {key}: rustc={:.2}ns zero={:.2}ns ({:.2}x)",
            r.rustc_ns,
            r.zero_ns,
            r.rustc_ns / r.zero_ns
        );
    }
}
