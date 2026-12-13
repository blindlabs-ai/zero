//! Gate `v0.4.28`:
//! - Exact IEEE-754 unsigned `u64 -> f64`/`f32` live Zen 2 hardware parity (`0`-ULP)
//! - System V AMD64 `HostBarrier` ABI (`GPR[0..6] + Stack[0..6] + XMM[0..8]` + `Vec` dst)
//!   with negative knockouts for oversubscribed GPR (`13`) and Vec (`9`) budgets
//! - Dead `Gamma` branch arg / sibling `Project` parallel-move disjointness (`0` duplicate dst)
//! - `8/8` `--safe` Cubical Agda SHA-256 locks including `ZeroSysvAbiSubspace.agda`

#![forbid(unsafe_code)]

use std::path::Path;

use zero::asm::isle::select_function;
use zero::asm::{
    ExecSpec, LoweredInstr, LoweredOp, compile_x86_64_exec, compile_x86_64_object,
};
use zero::cli::{
    CompileTarget, compile_and_verify_function, run_elf_exec_atomic,
    scorecard::{AGDA_4_SHA256_LOCKS, verify_workspace_agda_digests},
};
use zero::fe::mir_bridge::compile_source_via_rustc_mir;
use zero::ir::{ArchProfile, MachineOp, PhysReg, RegClass};
use zero::opt::fixpoint::analyze_function;

#[test]
fn law1_unsigned_u64_to_f64_and_f32_live_zen2_bit_exact_and_counterfactual() {
    let src = r#"
pub fn sum_u64_as_f64(a: &[u64; 8], out: &mut [f64; 8]) -> i64 {
    let mut i = 0usize;
    while i < 8 {
        out[i] = a[i] as f64;
        i += 1;
    }
    8
}
pub fn sum_u64_as_f32(a: &[u64; 8], out: &mut [f32; 8]) -> i64 {
    let mut i = 0usize;
    while i < 8 {
        out[i] = a[i] as f32;
        i += 1;
    }
    8
}
"#;
    let parsed = compile_source_via_rustc_mir("v0428_u64_fp", src).expect("rustc MIR u64->fp");
    let cases: [u64; 8] = [
        0,
        1,
        (1u64 << 53) + 1,
        (1u64 << 63) - 1,
        1u64 << 63,
        (1u64 << 63) + 1,
        (1u64 << 63) + 0x401,
        u64::MAX,
    ];
    let in_bytes: Vec<u8> = cases.iter().flat_map(|v| v.to_le_bytes()).collect();

    let mut f64_bits_out = Vec::new();
    let mut f32_bits_out = Vec::new();
    for (fname, is_f64) in [("sum_u64_as_f64", true), ("sum_u64_as_f32", false)] {
        let f = parsed
            .functions
            .iter()
            .find(|f| f.name.ends_with(fname))
            .expect(fname)
            .clone();
        let bundle = compile_and_verify_function(
            &f,
            ArchProfile::X86_64Avx2,
            &CompileTarget::X86Object,
        )
        .expect("compile_and_verify u64->fp");

        let out_size = if is_f64 { 8 * 8 } else { 8 * 4 };
        let spec = ExecSpec {
            buf_inputs: vec![in_bytes.clone(), vec![0u8; out_size]],
            scalar_args: vec![],
            primary_out_buf: Some(1),
            bench_iters: 1,
            exit_checksum: false,
            batch_blocks: 0,
        };
        let exe = compile_x86_64_exec(&bundle.lowered, &spec).expect("exec u64->fp");
        let (raw, _dur) = run_elf_exec_atomic(fname, &exe.elf_bytes).expect("run u64->fp");
        assert_eq!(raw.len(), out_size);
        for (i, &v) in cases.iter().enumerate() {
            if is_f64 {
                let got = u64::from_le_bytes(raw[i * 8..(i + 1) * 8].try_into().unwrap());
                let exp = (v as f64).to_bits();
                assert_eq!(got, exp, "u64->f64 mismatch at idx {i} val={v:#x}");
                f64_bits_out.push(got);
            } else {
                let got = u32::from_le_bytes(raw[i * 4..(i + 1) * 4].try_into().unwrap());
                let exp = (v as f32).to_bits();
                assert_eq!(got, exp, "u64->f32 mismatch at idx {i} val={v:#x}");
                f32_bits_out.push(got);
            }
        }
    }
    assert_ne!(f64_bits_out[0], f64_bits_out[4], "counterfactual 0 vs 2^63 f64");
    assert_ne!(f64_bits_out[4], f64_bits_out[7], "counterfactual 2^63 vs MAX f64");
    assert_ne!(f32_bits_out[0], f32_bits_out[4], "counterfactual 0 vs 2^63 f32");
    assert_ne!(f32_bits_out[4], f32_bits_out[7], "counterfactual 2^63 vs MAX f32");
}

#[test]
fn law2_host_barrier_sysv_vec_and_stack_abi_plus_negative_knockouts() {
    let base_src = "pub fn hb_base(x: i64) -> i64 { x.wrapping_add(1) }\n";
    let parsed = compile_source_via_rustc_mir("v0428_hb_base", base_src).expect("base mir");
    let fp = analyze_function(&parsed.functions[0]).expect("fp");
    let base_lf = select_function(
        &parsed.functions[0],
        Some(&fp.witness),
        None,
        ArchProfile::X86_64Avx2,
    )
    .expect("select base");

    let make_hb = |n_gpr: usize, n_vec: usize, vec_dst: bool| {
        let mut lf = base_lf.clone();
        lf.name = format!("hb_{n_gpr}g_{n_vec}v");
        let mut args = Vec::with_capacity(n_gpr + n_vec);
        for i in 0..n_gpr {
            args.push(PhysReg {
                class: RegClass::Gpr,
                index: (i % 6) as u8,
            });
        }
        for i in 0..n_vec {
            args.push(PhysReg {
                class: RegClass::Vec,
                index: (i % 8) as u8,
            });
        }
        let dst = Some(if vec_dst {
            PhysReg {
                class: RegClass::Vec,
                index: 2,
            }
        } else {
            PhysReg {
                class: RegClass::Gpr,
                index: 0,
            }
        });
        let pcls = lf.primary_class;
        lf.blocks[0].instrs.insert(
            0,
            LoweredInstr {
                op: LoweredOp::HostBarrier {
                    op_tag: 0,
                    args: args.clone(),
                    dst,
                },
                class: pcls,
                source_node: None,
                witness_op: MachineOp::HostBarrier {
                    op_tag: 0,
                    args,
                    dst,
                },
            },
        );
        lf
    };

    let ok_9g_4v = make_hb(9, 4, true);
    let obj_ok = compile_x86_64_object(&ok_9g_4v).expect("9 GPR + 4 XMM + Vec dst must compile");
    assert_ne!(obj_ok.elf_bytes.len(), 0);

    let ok_7g_0v = make_hb(7, 0, false);
    let obj_7g = compile_x86_64_object(&ok_7g_0v).expect("7 GPR stack-padded HostBarrier");
    assert_ne!(
        obj_ok.elf_bytes, obj_7g.elf_bytes,
        "counterfactual 9g4v vs 7g0v"
    );

    let bad_13g = make_hb(13, 0, false);
    assert!(
        compile_x86_64_object(&bad_13g).is_err(),
        "negative knockout: 13 GPR args must fail closed"
    );
    let bad_9v = make_hb(2, 9, false);
    assert!(
        compile_x86_64_object(&bad_9v).is_err(),
        "negative knockout: 9 Vec args must fail closed"
    );
}

#[test]
fn law3_dead_gamma_arg_parallel_move_and_8_agda_locks() {
    let src = r#"
pub fn gamma_branch_dead_arg(c: i64, a: i64, b: i64) -> i64 {
    let (x, y) = if c > 0 {
        (a.wrapping_add(1), a.wrapping_add(2))
    } else {
        (b.wrapping_sub(1), b.wrapping_sub(2))
    };
    x.wrapping_add(y)
}
"#;
    let parsed =
        compile_source_via_rustc_mir("v0428_gamma_dead", src).expect("rustc MIR gamma dead arg");
    let f = parsed
        .functions
        .iter()
        .find(|f| f.name.ends_with("gamma_branch_dead_arg"))
        .expect("gamma_branch_dead_arg")
        .clone();
    let bundle = compile_and_verify_function(
        &f,
        ArchProfile::X86_64Avx2,
        &CompileTarget::X86Object,
    )
    .expect("compile_and_verify gamma dead arg (0 duplicate dst)");
    assert_eq!(bundle.lowered.reg_map.stack_slots.len(), 0);

    let root_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    assert!(AGDA_4_SHA256_LOCKS.len() >= 8);
    let n = verify_workspace_agda_digests(root_dir).expect("Agda SHA-256 locks");
    assert_eq!(n, AGDA_4_SHA256_LOCKS.len());
}
