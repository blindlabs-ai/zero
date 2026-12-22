//! Executable [ADM] verification suite for:
//!   1. Parallel DAG multi-crate scheduling confluence (`par_digests == seq_digests`),
//!      build-override cone separation (dual-use retains release flags), and
//!      reverse critical-path height dominance.
//!   2. Real Solana sBPF backend (8-byte ISA encoder/decoder, disassembler,
//!      `ELF64` `EM_SBPF = 263` / `EM_BPF = 247` emitter/parser, IR lowering,
//!      Agave CU monotonicity, bounded loop verification, and exhaustive
//!      counterfactual rejection mutations).

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use zero::asm::sbpf::{
    OPC_EXIT, R10_FP, SbpfAluOp, SbpfJmpOp, SbpfMemSize, encode_sbpf_stream,
};
use zero::asm::{
    EM_BPF, EM_SBPF, SbpfInsn, disassemble_sbpf, emit_sbpf_elf, parse_sbpf_elf, verify_sbpf_elf,
    verify_sbpf_program,
};
use zero::cli::fp_contract::FpContractMode;
use zero::cli::native_build::build_script::resolve_rustc_toolchain;
use zero::cli::native_build::cache::cache_root_dir;
use zero::cli::native_build::cfg_eval::HostCfg;
use zero::cli::native_build::compile_waves::{
    compute_build_override_only, compute_cp_heights, execute_build_plan_with_workers,
};
use zero::cli::native_build::plan::plan_workspace_for_host;
use zero::cli::{CertifiedArtifact, CompileTarget, compile_and_verify_function};
use zero::ir::{AluKind, ArchProfile, ElemTy, Function, Op, ValueDomain};

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_ws(tag: &str) -> PathBuf {
    let n = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!("zero_v0432_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).expect("mkdir temp ws");
    p
}

fn write_crate(dir: &PathBuf, cargo_toml: &str, lib_rs: &str) {
    fs::create_dir_all(dir.join("src")).expect("mkdir src");
    fs::write(dir.join("Cargo.toml"), cargo_toml).expect("write Cargo.toml");
    fs::write(dir.join("src/lib.rs"), lib_rs).expect("write src/lib.rs");
}

fn build_arith_fn(name: &str, second_op: AluKind, c_imm: i64) -> Function {
    let mut f = Function::new(name);
    let r = f.root_region;
    let p0 = f.add_param("a", ElemTy::I64, ValueDomain::top());
    let p1 = f.add_param("b", ElemTy::I64, ValueDomain::top());
    let c = f.push_node(r, ElemTy::I64, Op::ConstInt(c_imm));
    let s1 = f.push_node(r, ElemTy::I64, Op::Add(p0, p1));
    let op2 = match second_op {
        AluKind::Mul => Op::Mul(s1, c),
        AluKind::Xor => Op::BitXor(s1, c),
        AluKind::Add => Op::Add(s1, c),
        AluKind::Sub => Op::Sub(s1, c),
        _ => panic!("unsupported op in test helper: {second_op:?}"),
    };
    let s2 = f.push_node(r, ElemTy::I64, op2);
    f.return_tys = vec![ElemTy::I64];
    f.regions[r].results = vec![s2];
    f
}

#[test]
fn adm_par_dag_confluence_override_cone_and_cp_dominance() {
    let ws = temp_ws("par_dag");
    let _cleanup = ws.clone();

    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nresolver = \"2\"\nmembers = [\"pm_helper\", \"dual_util\", \"my_pm\", \"leaf_a\", \"leaf_b\", \"app\"]\n",
    )
    .expect("ws Cargo.toml");

    write_crate(
        &ws.join("pm_helper"),
        "[package]\nname = \"pm_helper\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        "pub fn tag() -> &'static str { \"ok\" }\n",
    );
    write_crate(
        &ws.join("dual_util"),
        "[package]\nname = \"dual_util\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        "pub fn mix(x: u64) -> u64 { x.wrapping_mul(31).wrapping_add(7) }\n",
    );
    write_crate(
        &ws.join("my_pm"),
        "[package]\nname = \"my_pm\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\nproc-macro = true\n[dependencies]\npm_helper = { path = \"../pm_helper\" }\ndual_util = { path = \"../dual_util\" }\n",
        "extern crate proc_macro;\nuse proc_macro::TokenStream;\n#[proc_macro]\npub fn mk_val(_: TokenStream) -> TokenStream { let _ = pm_helper::tag(); let v = dual_util::mix(5); format!(\"{v}u64\").parse().unwrap() }\n",
    );
    write_crate(
        &ws.join("leaf_a"),
        "[package]\nname = \"leaf_a\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        "pub fn fa(x: u64) -> u64 { x ^ 0x55AA }\n",
    );
    write_crate(
        &ws.join("leaf_b"),
        "[package]\nname = \"leaf_b\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        "pub fn fb(x: u64) -> u64 { x.wrapping_add(19) }\n",
    );
    let app_dir = ws.join("app");
    fs::create_dir_all(app_dir.join("src")).expect("mkdir app/src");
    fs::write(
        app_dir.join("Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nmy_pm = { path = \"../my_pm\" }\ndual_util = { path = \"../dual_util\" }\nleaf_a = { path = \"../leaf_a\" }\nleaf_b = { path = \"../leaf_b\" }\n",
    )
    .expect("app Cargo.toml");
    fs::write(
        app_dir.join("src/main.rs"),
        "fn main() { let v = my_pm::mk_val!(); let y = leaf_a::fa(dual_util::mix(v)) + leaf_b::fb(v); println!(\"{y}\"); }\n",
    )
    .expect("app main.rs");

    let t_seq = ws.join("t_seq");
    let t_par = ws.join("t_par");
    let host_cfg = HostCfg::from_triple_fallback("x86_64-unknown-linux-gnu");
    let pkgs = vec!["app".to_owned()];
    let plan_seq = plan_workspace_for_host(
        Some(&ws.join("Cargo.toml")),
        Some(&t_seq),
        &pkgs,
        &[],
        false,
        false,
        &host_cfg,
    )
    .expect("plan seq");
    let plan_par = plan_workspace_for_host(
        Some(&ws.join("Cargo.toml")),
        Some(&t_par),
        &pkgs,
        &[],
        false,
        false,
        &host_cfg,
    )
    .expect("plan par");
    // Even when all workspace members are selected as roots, proc-macro crates stay host-override.
    let plan_all = plan_workspace_for_host(
        Some(&ws.join("Cargo.toml")),
        Some(&t_seq),
        &[],
        &[],
        false,
        false,
        &host_cfg,
    )
    .expect("plan all");
    assert!(
        compute_build_override_only(&plan_all)
            .iter()
            .any(|id| id.starts_with("my_pm@")),
        "proc-macro root member must remain in host override"
    );

    // 1. Verify exact build-override partition (dual_util keeps release flags!).
    let ho = compute_build_override_only(&plan_seq);
    assert!(
        ho.iter().any(|id| id.starts_with("my_pm@")),
        "proc-macro must be in host override: {ho:?}"
    );
    assert!(
        ho.iter().any(|id| id.starts_with("pm_helper@")),
        "proc-macro-only dep must be in host override: {ho:?}"
    );
    assert!(
        !ho.iter().any(|id| id.starts_with("dual_util@")),
        "dual-use crate MUST NOT be downgraded to host override: {ho:?}"
    );
    assert!(
        !ho.iter().any(|id| id.starts_with("leaf_a@") || id.starts_with("app@")),
        "target crates must stay release: {ho:?}"
    );

    // 2. Verify reverse critical-path height dominance across every edge.
    let cp = compute_cp_heights(&plan_seq);
    for (id, node) in &plan_seq.nodes {
        let h_node = cp.get(id).copied().unwrap_or(0);
        for e in node.deps.iter().chain(node.build_deps.iter()) {
            let h_dep = cp.get(&e.node_id).copied().unwrap_or(0);
            assert!(
                h_dep >= h_node + 1,
                "cp dominance violated: {id} ({h_node}) -> {} ({h_dep})",
                e.node_id
            );
        }
    }

    // 3. Execute sequential (workers=1) vs parallel (workers=4) and assert exact confluence.
    let tc = resolve_rustc_toolchain(None).expect("rustc");
    let (sum_seq, dig_seq) = execute_build_plan_with_workers(
        &plan_seq,
        &tc,
        true,
        None,
        FpContractMode::StrictIeee,
        None,
        false,
        false,
        &cache_root_dir(&t_seq, true),
        Some(1),
    )
    .expect("seq build");
    let (sum_par, dig_par) = execute_build_plan_with_workers(
        &plan_par,
        &tc,
        true,
        None,
        FpContractMode::StrictIeee,
        None,
        false,
        false,
        &cache_root_dir(&t_par, true),
        Some(4),
    )
    .expect("par build");

    assert_eq!(sum_seq.total_crates, sum_par.total_crates);
    assert_eq!(sum_seq.compiled_crates, sum_par.compiled_crates);
    assert_eq!(dig_seq, dig_par, "par DAG digests must equal seq DAG digests");

    let out_seq = Command::new(&sum_seq.built_binaries[0]).output().expect("run seq");
    let out_par = Command::new(&sum_par.built_binaries[0]).output().expect("run par");
    assert_eq!(out_seq.stdout, out_par.stdout);
    assert!(out_seq.status.success());

    // 4. Counterfactual: mutating leaf_a source produces a strictly distinct digest.
    fs::write(
        ws.join("leaf_a/src/lib.rs"),
        "pub fn fa(x: u64) -> u64 { x ^ 0x1234 }\n",
    )
    .expect("mutate leaf_a");
    let t_mut = ws.join("t_mut");
    let plan_mut = plan_workspace_for_host(
        Some(&ws.join("Cargo.toml")),
        Some(&t_mut),
        &pkgs,
        &[],
        false,
        false,
        &host_cfg,
    )
    .expect("plan mut");
    let (_, dig_mut) = execute_build_plan_with_workers(
        &plan_mut,
        &tc,
        true,
        None,
        FpContractMode::StrictIeee,
        None,
        false,
        false,
        &cache_root_dir(&t_mut, true),
        Some(4),
    )
    .expect("mut build");
    assert_ne!(dig_par, dig_mut, "mutated crate must change DAG artifact digest");

    let _ = fs::remove_dir_all(&ws);
}

#[test]
fn adm_sbpf_ir_lowering_elf64_disasm_and_cu_monotonicity() {
    let f1 = build_arith_fn("sol_add_mul", AluKind::Mul, 7);
    let f2 = build_arith_fn("sol_sub_xor", AluKind::Xor, 0x5A5A);

    let b1 = compile_and_verify_function(&f1, ArchProfile::X86_64Avx2, &CompileTarget::SbpfObject(EM_SBPF))
        .expect("compile f1 sbpf");
    let b2 = compile_and_verify_function(&f2, ArchProfile::X86_64Avx2, &CompileTarget::SbpfObject(EM_SBPF))
        .expect("compile f2 sbpf");
    let b1_bpf = compile_and_verify_function(&f1, ArchProfile::X86_64Avx2, &CompileTarget::SbpfObject(EM_BPF))
        .expect("compile f1 bpf");

    let (s1, s2, sb) = match (b1.artifact, b2.artifact, b1_bpf.artifact) {
        (
            CertifiedArtifact::SbpfObject(a),
            CertifiedArtifact::SbpfObject(b),
            CertifiedArtifact::SbpfObject(c),
        ) => (a, b, c),
        _ => panic!("expected SbpfObject artifacts"),
    };

    // Valid ELF64 magic, EM_SBPF=263, EM_BPF=247, W^X, entrypoint, 8B-aligned .text ending in EXIT.
    assert_eq!(&s1.elf_bytes[0..4], b"\x7fELF");
    assert_eq!(u16::from_le_bytes([s1.elf_bytes[18], s1.elf_bytes[19]]), EM_SBPF);
    assert_eq!(u16::from_le_bytes([sb.elf_bytes[18], sb.elf_bytes[19]]), EM_BPF);
    assert_eq!(s1.code_bytes.len() % 8, 0);
    assert_eq!(s1.code_bytes[s1.code_bytes.len() - 8], OPC_EXIT);

    let info = parse_sbpf_elf(&s1.elf_bytes).expect("parse s1 elf");
    assert_eq!(info.e_machine, EM_SBPF);
    assert!(info.wx_enforced);
    assert!(info.has_dynamic);
    assert!(info.has_rodata);
    assert_eq!(info.entrypoint_name, "entrypoint");
    assert_eq!(info.text_bytes, s1.code_bytes);

    let rep = verify_sbpf_elf(&s1.elf_bytes, s1.frame_bytes).expect("verify s1 elf");
    assert!(rep.cu_upper_bound >= rep.logical_insns.min(1) as u64);
    assert!(!s1.disassembly.is_empty() && s1.disassembly.contains("exit"));
    let d1 = disassemble_sbpf(&s1.code_bytes).expect("disasm");
    // `zero` strength-reduces `* 7` to `(x << 3) - x`; also verify `* 13` emits `mul64`.
    assert!(
        d1.contains("lsh64") && d1.contains("sub64"),
        "expected strength-reduced lsh64+sub64 for * 7:\n{d1}"
    );
    let f13 = build_arith_fn("sol_add_mul13", AluKind::Mul, 13);
    let b13 = compile_and_verify_function(&f13, ArchProfile::X86_64Avx2, &CompileTarget::SbpfObject(EM_SBPF))
        .expect("compile f13 sbpf");
    let CertifiedArtifact::SbpfObject(s13) = b13.artifact else {
        panic!("expected SbpfObject artifact");
    };
    let d13 = disassemble_sbpf(&s13.code_bytes).expect("disasm f13");
    assert!(d13.contains("mul64"), "expected mul64 for * 13:\n{d13}");
    assert_ne!(s1.code_bytes, s2.code_bytes, "distinct IR functions must emit distinct sBPF .text");

    // CU monotonicity: appending a syscall + instruction strictly raises cu_upper_bound.
    let short_p = encode_sbpf_stream(&[
        SbpfInsn::alu64_imm(SbpfAluOp::Mov, 0, 1),
        SbpfInsn::exit(),
    ]);
    let long_p = encode_sbpf_stream(&[
        SbpfInsn::alu64_imm(SbpfAluOp::Mov, 0, 1),
        SbpfInsn::call_syscall(0x207559bd),
        SbpfInsn::alu64_imm(SbpfAluOp::Add, 0, 5),
        SbpfInsn::exit(),
    ]);
    let r_short = verify_sbpf_program(&short_p, 0).expect("short ok");
    let r_long = verify_sbpf_program(&long_p, 0).expect("long ok");
    assert!(r_long.cu_upper_bound > r_short.cu_upper_bound);
    assert_eq!(r_long.syscall_count, 1);

    // Verified bounded countdown loop passes and charges trip_count * body_cu.
    let bounded_loop = encode_sbpf_stream(&[
        SbpfInsn::alu64_imm(SbpfAluOp::Mov, 0, 0),
        SbpfInsn::alu64_imm(SbpfAluOp::Mov, 2, 4),
        SbpfInsn::alu64_imm(SbpfAluOp::Add, 0, 1),
        SbpfInsn::alu64_imm(SbpfAluOp::Add, 2, -1),
        SbpfInsn::jcc_imm(SbpfJmpOp::Jgt, 2, 0, -3),
        SbpfInsn::exit(),
    ]);
    let r_loop = verify_sbpf_program(&bounded_loop, 0).expect("bounded loop ok");
    assert_eq!(r_loop.verified_bounded_loops, 1);
    assert!(r_loop.cu_upper_bound >= 12);
}

#[test]
fn adm_sbpf_verifier_counterfactual_rejections() {
    let pair = SbpfInsn::lddw_pair(2, 0x0102_0304_0506_0708);
    let good = encode_sbpf_stream(&[
        SbpfInsn::stx(SbpfMemSize::DW8, R10_FP, 1, -8),
        pair[0],
        pair[1],
        SbpfInsn::alu64_reg(SbpfAluOp::Mov, 0, 2),
        SbpfInsn::exit(),
    ]);
    let good_res = verify_sbpf_program(&good, 512);
    assert!(good_res.is_ok(), "clean program must verify: {good_res:?}");

    let bad_cases: Vec<(&str, Vec<u8>, u64)> = vec![
        (
            "write_r10_alu",
            encode_sbpf_stream(&[SbpfInsn::alu64_imm(SbpfAluOp::Mov, R10_FP, 0), SbpfInsn::exit()]),
            64,
        ),
        (
            "write_r10_lddw",
            {
                let p = SbpfInsn::lddw_pair(R10_FP, 42);
                encode_sbpf_stream(&[p[0], p[1], SbpfInsn::exit()])
            },
            64,
        ),
        (
            "reg_r11_oob",
            encode_sbpf_stream(&[SbpfInsn::alu64_imm(SbpfAluOp::Mov, 11, 0), SbpfInsn::exit()]),
            64,
        ),
        (
            "jump_past_text",
            encode_sbpf_stream(&[SbpfInsn::ja(10), SbpfInsn::exit()]),
            64,
        ),
        (
            "jump_into_lddw_hi",
            encode_sbpf_stream(&[SbpfInsn::ja(1), pair[0], pair[1], SbpfInsn::exit()]),
            64,
        ),
        (
            "stack_escape_r10_minus_4_dw",
            encode_sbpf_stream(&[SbpfInsn::stx(SbpfMemSize::DW8, R10_FP, 1, -4), SbpfInsn::exit()]),
            64,
        ),
        (
            "frame_gt_512",
            good.clone(),
            520,
        ),
        (
            "invalid_opcode_0xff",
            encode_sbpf_stream(&[SbpfInsn::new(0xFF, 0, 0, 0, 0), SbpfInsn::exit()]),
            64,
        ),
        (
            "div_by_zero_imm",
            encode_sbpf_stream(&[SbpfInsn::alu64_imm(SbpfAluOp::Div, 0, 0), SbpfInsn::exit()]),
            64,
        ),
        (
            "shift64_oob",
            encode_sbpf_stream(&[SbpfInsn::alu64_imm(SbpfAluOp::Lsh, 0, 64), SbpfInsn::exit()]),
            64,
        ),
        (
            "unguarded_backward_ja",
            encode_sbpf_stream(&[SbpfInsn::ja(-1), SbpfInsn::exit()]),
            64,
        ),
        (
            "unbounded_backward_jne",
            encode_sbpf_stream(&[
                SbpfInsn::alu64_imm(SbpfAluOp::Add, 0, 1),
                SbpfInsn::jcc_imm(SbpfJmpOp::Jne, 1, 0, -2),
                SbpfInsn::exit(),
            ]),
            64,
        ),
        (
            "missing_exit",
            encode_sbpf_stream(&[SbpfInsn::alu64_imm(SbpfAluOp::Mov, 0, 7)]),
            64,
        ),
        (
            "loop_counter_overwritten",
            encode_sbpf_stream(&[
                SbpfInsn::alu64_imm(SbpfAluOp::Mov, 2, 4),
                SbpfInsn::alu64_imm(SbpfAluOp::Mov, 2, 99),
                SbpfInsn::alu64_imm(SbpfAluOp::Add, 2, -1),
                SbpfInsn::jcc_imm(SbpfJmpOp::Jgt, 2, 0, -3),
                SbpfInsn::exit(),
            ]),
            64,
        ),
        (
            "loop_increment_plus_one",
            encode_sbpf_stream(&[
                SbpfInsn::alu64_imm(SbpfAluOp::Mov, 2, 4),
                SbpfInsn::alu64_imm(SbpfAluOp::Add, 0, 1),
                SbpfInsn::alu64_imm(SbpfAluOp::Add, 2, 1),
                SbpfInsn::jcc_imm(SbpfJmpOp::Jgt, 2, 0, -3),
                SbpfInsn::exit(),
            ]),
            64,
        ),
        (
            "loop_jump_into_header_skip_init",
            encode_sbpf_stream(&[
                SbpfInsn::ja(1),
                SbpfInsn::alu64_imm(SbpfAluOp::Mov, 2, 4),
                SbpfInsn::alu64_imm(SbpfAluOp::Add, 0, 1),
                SbpfInsn::alu64_imm(SbpfAluOp::Add, 2, -1),
                SbpfInsn::jcc_imm(SbpfJmpOp::Jgt, 2, 0, -3),
                SbpfInsn::exit(),
            ]),
            64,
        ),
        (
            "loop_jump_into_body_skip_dec",
            encode_sbpf_stream(&[
                SbpfInsn::alu64_imm(SbpfAluOp::Mov, 2, 4),
                SbpfInsn::jcc_imm(SbpfJmpOp::Jgt, 1, 0, 2),
                SbpfInsn::alu64_imm(SbpfAluOp::Add, 0, 1),
                SbpfInsn::alu64_imm(SbpfAluOp::Add, 2, -1),
                SbpfInsn::jcc_imm(SbpfJmpOp::Jgt, 2, 0, -3),
                SbpfInsn::exit(),
            ]),
            64,
        ),
        (
            "loop_caller_saved_clobber_in_body",
            encode_sbpf_stream(&[
                SbpfInsn::alu64_imm(SbpfAluOp::Mov, 2, 4),
                SbpfInsn::call_syscall(0x207559bd),
                SbpfInsn::alu64_imm(SbpfAluOp::Add, 2, -1),
                SbpfInsn::jcc_imm(SbpfJmpOp::Jgt, 2, 0, -3),
                SbpfInsn::exit(),
            ]),
            64,
        ),
        (
            "loop_caller_saved_clobber_after_init",
            encode_sbpf_stream(&[
                SbpfInsn::alu64_imm(SbpfAluOp::Mov, 2, 4),
                SbpfInsn::call_syscall(0x207559bd),
                SbpfInsn::alu64_imm(SbpfAluOp::Add, 0, 1),
                SbpfInsn::alu64_imm(SbpfAluOp::Add, 2, -1),
                SbpfInsn::jcc_imm(SbpfJmpOp::Jgt, 2, 0, -3),
                SbpfInsn::exit(),
            ]),
            64,
        ),
        (
            "loop_jump_between_init_and_header",
            encode_sbpf_stream(&[
                SbpfInsn::alu64_imm(SbpfAluOp::Mov, 6, 0),
                SbpfInsn::jcc_imm(SbpfJmpOp::Jeq, 1, 0, 1),
                SbpfInsn::alu64_imm(SbpfAluOp::Mov, 6, 5),
                SbpfInsn::alu64_imm(SbpfAluOp::Mov, 7, 1),
                SbpfInsn::alu64_imm(SbpfAluOp::Sub, 6, 1),
                SbpfInsn::jcc_imm(SbpfJmpOp::Jne, 6, 0, -2),
                SbpfInsn::exit(),
            ]),
            64,
        ),
        (
            "loop_internal_call_between_init_and_header",
            encode_sbpf_stream(&[
                SbpfInsn::new(0x85, 0, 1, 0, 1),
                SbpfInsn::alu64_imm(SbpfAluOp::Mov, 6, 5),
                SbpfInsn::alu64_imm(SbpfAluOp::Mov, 7, 1),
                SbpfInsn::alu64_imm(SbpfAluOp::Sub, 6, 1),
                SbpfInsn::jcc_imm(SbpfJmpOp::Jne, 6, 0, -2),
                SbpfInsn::exit(),
            ]),
            64,
        ),
    ];

    for (name, bytes, frame) in bad_cases {
        let res = verify_sbpf_program(&bytes, frame);
        assert!(res.is_err(), "counterfactual mutation `{name}` must be rejected");
        assert_ne!(good_res.is_ok(), res.is_ok(), "mutation `{name}` must flip verdict");
    }

    // Mutate emitted ELF W^X flag (`PF_R | PF_X` -> `PF_R | PF_W | PF_X`) and confirm rejection.
    let mut elf = emit_sbpf_elf(EM_SBPF, &good, b"ro", "entrypoint", &[]).expect("emit good elf");
    assert!(verify_sbpf_elf(&elf, 512).is_ok());
    elf[64 + 4] |= 0x02; // set PF_W on first PT_LOAD RX segment
    assert!(verify_sbpf_elf(&elf, 512).is_err(), "W^X violation must be rejected");
}
