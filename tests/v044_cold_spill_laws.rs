#![forbid(unsafe_code)]

//! V0.4.4 cold-only register spill and HostEffect scratch contract laws (`O_COLD_SPILL`).

#[path = "common/exec.rs"]
mod exec;
#[path = "common/read_u64.rs"]
mod read_u64_mod;
#[path = "common/rng.rs"]
mod rng;

use std::path::Path;
use std::process::Command;

use exec::run_live_elf_exec;
use read_u64_mod::read_u64;
use rng::splitmix64;
use zero::asm::{
    ExecSpec, compile_x86_64_exec, compile_x86_64_object, select_function, verify_elf64_object,
};
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, CmpKind, DangerSignal, ElemTy, Function, NodeId,
    ObligationKind, Op, RegionKind, RvsdgModule, ValueDomain, ZeroStubOracle,
};
use zero::opt::{allocate_registers, prove_and_optimize};
use zero::tcb::verify_all;
use zero::tv::{TvVerdict, verify_emitted_kernel_bytes};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;

fn make_exec_spec(bufs: Vec<Vec<u8>>, args: Vec<i64>) -> ExecSpec {
    ExecSpec {
        buf_inputs: bufs,
        scalar_args: args,
        ..ExecSpec::default()
    }
}

fn build_cold_15_gpr_with_clean_theta() -> Function {
    let mut f = Function::new("cold_15_gpr_clean_theta");
    f.return_tys = vec![ElemTy::U64];
    let buf = f.add_buf(BufDecl {
        id: 0,
        name: "xs".to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::U64,
        lanes: 0,
        static_len: Some(32),
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    });
    let n = f.add_param("n", ElemTy::U64, ValueDomain::range(1, 8));
    let x = f.add_param("x", ElemTy::U64, ValueDomain::top());
    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let len_n = f.push_node(r, ElemTy::U64, Op::SliceLen(buf));
    let idx_max = f.push_node(r, ElemTy::U64, Op::ConstInt(15));
    let in_b = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Ult, idx_max, len_n));
    let mem1 = f.push_node(
        r,
        ElemTy::MemToken,
        Op::SafetyAssert {
            mem: mem0,
            cond: in_b,
            kind: ObligationKind::BufferBounds { buf, k: 0 },
        },
    );

    let mut cold_vals: Vec<NodeId> = Vec::with_capacity(15);
    for i in 0..15i64 {
        let idx = f.push_node(r, ElemTy::U64, Op::ConstInt(i));
        let ld = f.push_node(
            r,
            ElemTy::U64,
            Op::Load {
                mem: mem1,
                buf,
                idx,
            },
        );
        let salt = f.push_node(r, ElemTy::U64, Op::ConstInt(i * 17 + 3));
        cold_vals.push(f.push_node(r, ElemTy::U64, Op::Add(ld, salt)));
    }

    let z0 = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
    let tb = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let ti = f.add_region_arg(tb, ElemTy::U64, None);
    let tn = f.add_region_arg(tb, ElemTy::U64, None);
    let tacc = f.add_region_arg(tb, ElemTy::U64, None);
    let c1 = f.push_node(tb, ElemTy::U64, Op::ConstInt(1));
    let c13 = f.push_node(tb, ElemTy::U64, Op::ConstInt(13));
    let ni = f.push_node(tb, ElemTy::U64, Op::Add(ti, c1));
    let step = f.push_node(tb, ElemTy::U64, Op::BitXor(tacc, c13));
    let nacc = f.push_node(tb, ElemTy::U64, Op::BitXor(step, ti));
    let cond = f.push_node(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ult, ni, tn));
    f.set_results(tb, vec![cond, ni, tn, nacc]);

    let theta = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Theta {
            inputs: vec![z0, n, x],
            body: tb,
            output_tys: vec![ElemTy::U64, ElemTy::U64, ElemTy::U64],
        },
    );
    f.regions[tb].kind = RegionKind::ThetaBody { theta_node: theta };
    let loop_acc = f.push_node(
        r,
        ElemTy::U64,
        Op::Project {
            owner: theta,
            index: 2,
        },
    );

    let mut total = loop_acc;
    for &cv in &cold_vals {
        total = f.push_node(r, ElemTy::U64, Op::Add(total, cv));
    }
    f.set_results(r, vec![total]);
    f.validate().expect("validate cold_15_gpr_clean_theta");
    f
}

fn build_single_region_host_effect_1imm() -> Function {
    let mut f = Function::new("single_region_host_effect_1imm");
    f.return_tys = vec![ElemTy::I64];
    let params: Vec<NodeId> = (0..10)
        .map(|i| f.add_param(format!("p{i}"), ElemTy::I64, ValueDomain::top()))
        .collect();
    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let c_imm = f.push_node(r, ElemTy::I64, Op::ConstInt(77));
    let hfx = f.push_node(
        r,
        ElemTy::I64,
        Op::HostEffect {
            mem: mem0,
            op_tag: 1,
            args: vec![params[0], c_imm],
        },
    );
    let mut acc = hfx;
    for &p in &params {
        acc = f.push_node(r, ElemTy::I64, Op::Add(acc, p));
    }
    f.set_results(r, vec![acc]);
    f.validate()
        .expect("validate single_region_host_effect_1imm");
    f
}

fn build_gamma_host_effect_n_imm(param_count: usize, imm_count: usize) -> Function {
    let mut f = Function::new("gamma_host_effect_n_imm");
    f.return_tys = vec![ElemTy::I64];
    let params: Vec<NodeId> = (0..param_count)
        .map(|i| f.add_param(format!("p{i}"), ElemTy::I64, ValueDomain::top()))
        .collect();
    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let c0 = f.push_node(r, ElemTy::I64, Op::ConstInt(0));
    let pred = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Lt, params[0], c0));

    let br0 = f.new_region(
        r,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let b0_x = f.add_region_arg(br0, ElemTy::I64, None);
    let b0_r = f.push_node(br0, ElemTy::I64, Op::Add(b0_x, b0_x));
    f.set_results(br0, vec![b0_r]);

    let br1 = f.new_region(
        r,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let b1_x = f.add_region_arg(br1, ElemTy::I64, None);
    let k1 = f.push_node(br1, ElemTy::I64, Op::ConstInt(9));
    let b1_r = f.push_node(br1, ElemTy::I64, Op::BitXor(b1_x, k1));
    f.set_results(br1, vec![b1_r]);

    let gamma = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Gamma {
            pred,
            inputs: vec![params[1]],
            branches: vec![br0, br1],
            output_tys: vec![ElemTy::I64],
        },
    );
    f.regions[br0].kind = RegionKind::GammaBranch {
        gamma_node: gamma,
        branch_idx: 0,
    };
    f.regions[br1].kind = RegionKind::GammaBranch {
        gamma_node: gamma,
        branch_idx: 1,
    };
    let g_out = f.push_node(
        r,
        ElemTy::I64,
        Op::Project {
            owner: gamma,
            index: 0,
        },
    );

    let mut fx_args = vec![g_out];
    for k in 0..imm_count {
        fx_args.push(f.push_node(r, ElemTy::I64, Op::ConstInt(100 + k as i64)));
    }
    let hfx = f.push_node(
        r,
        ElemTy::I64,
        Op::HostEffect {
            mem: mem0,
            op_tag: 2,
            args: fx_args,
        },
    );
    let mut acc = hfx;
    for &p in &params {
        acc = f.push_node(r, ElemTy::I64, Op::Add(acc, p));
    }
    f.set_results(r, vec![acc]);
    f.validate().expect("validate gamma_host_effect_n_imm");
    f
}

fn build_hot_theta_15_live_fn() -> Function {
    let mut f = Function::new("hot_theta_15_live");
    f.return_tys = vec![ElemTy::I64];
    let n = f.add_param("n", ElemTy::I64, ValueDomain::range(1, 8));
    let seed = f.add_param("seed", ElemTy::I64, ValueDomain::range(0, 100));
    let r = f.root_region;
    let z0 = f.push_node(r, ElemTy::I64, Op::ConstInt(0));
    let mut inits = vec![z0, n];
    for k in 0..14i64 {
        let ck = f.push_node(r, ElemTy::I64, Op::ConstInt(k + 1));
        inits.push(f.push_node(r, ElemTy::I64, Op::Add(seed, ck)));
    }
    let mut out_tys = vec![ElemTy::I64; inits.len()];
    let tb = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let targs: Vec<NodeId> = inits
        .iter()
        .map(|_| f.add_region_arg(tb, ElemTy::I64, None))
        .collect();
    let c1 = f.push_node(tb, ElemTy::I64, Op::ConstInt(1));
    let ni = f.push_node(tb, ElemTy::I64, Op::Add(targs[0], c1));
    let cond = f.push_node(tb, ElemTy::Bool, Op::Cmp(CmpKind::Lt, ni, targs[1]));
    let mut tres = vec![cond, ni, targs[1]];
    for s in 2..targs.len() {
        let prev = if s == 2 { targs.len() - 1 } else { s - 1 };
        let sum = f.push_node(tb, ElemTy::I64, Op::Add(targs[s], targs[prev]));
        tres.push(sum);
    }
    f.set_results(tb, tres);
    let theta = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Theta {
            inputs: inits,
            body: tb,
            output_tys: std::mem::take(&mut out_tys),
        },
    );
    f.regions[tb].kind = RegionKind::ThetaBody { theta_node: theta };
    let ret = f.push_node(
        r,
        ElemTy::I64,
        Op::Project {
            owner: theta,
            index: 2,
        },
    );
    f.set_results(r, vec![ret]);
    f.validate().expect("validate hot_theta_15_live");
    f
}

fn extract_json_u64(json: &str, key: &str) -> u64 {
    let needle = format!("\"{key}\":");
    let pos = json
        .find(&needle)
        .unwrap_or_else(|| panic!("missing JSON key {key}"));
    let rest = json[pos + needle.len()..].trim_start();
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end]
        .parse::<u64>()
        .unwrap_or_else(|e| panic!("invalid u64 for {key}: {e}"))
}

fn extract_json_bool(json: &str, key: &str) -> bool {
    let needle = format!("\"{key}\":");
    let pos = json
        .find(&needle)
        .unwrap_or_else(|| panic!("missing JSON key {key}"));
    let rest = json[pos + needle.len()..].trim_start();
    if rest.starts_with("true") {
        true
    } else if rest.starts_with("false") {
        false
    } else {
        panic!("invalid bool for {key}");
    }
}

fn count_reg_spill_blockers(json: &str) -> (usize, u64) {
    let mut count = 0usize;
    let mut weight = 0u64;
    let mut rest = json;
    while let Some(pos) = rest.find("\"kind\":\"REG-SPILL\"") {
        count += 1;
        let after = &rest[pos..];
        let w_key = "\"weight\":";
        let w_pos = after.find(w_key).expect("weight in REG-SPILL blocker");
        let num_str = after[w_pos + w_key.len()..].trim_start();
        let end = num_str
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(num_str.len());
        weight += num_str[..end].parse::<u64>().expect("parse weight");
        rest = &rest[pos + "\"kind\":\"REG-SPILL\"".len()..];
    }
    (count, weight)
}

#[test]
fn law1_cold_block_spill_with_clean_theta_passes_tcb_exec_and_z3() {
    let func = build_cold_15_gpr_with_clean_theta();
    let opt = prove_and_optimize(&func, PROF).expect("cold 15-GPR + clean Theta must optimize");
    assert_eq!(opt.reg_map.hot_spills, 0, "hot_spills must remain 0");
    assert!(
        opt.reg_map.spills > 0 && opt.reg_map.stack_slots.len() == opt.reg_map.spills,
        "expected cold spills > 0, got spills={} stack_slots={}",
        opt.reg_map.spills,
        opt.reg_map.stack_slots.len()
    );

    let lf = select_function(
        &opt.optimized.func,
        Some(&opt.witness),
        Some(&opt.reg_map),
        PROF,
    )
    .expect("select_function cold spill");
    let obj = compile_x86_64_object(&lf).expect("compile_x86_64_object");
    verify_elf64_object(&obj.elf_bytes).expect("verify_elf64_object");
    verify_all(
        &RvsdgModule::single(func.clone()),
        &RvsdgModule::single(opt.optimized.func.clone()),
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &obj.witness,
    )
    .expect("tcb::verify_all");

    let unsat = verify_emitted_kernel_bytes(
        &opt.optimized.func,
        &obj.witness,
        &obj.code_bytes,
        None,
        20_000,
    )
    .expect("z3 unsat");
    assert_eq!(unsat.verdict, TvVerdict::ProvenEquivalent);

    let flip_pos = obj
        .code_bytes
        .windows(2)
        .enumerate()
        .find_map(|(i, w)| {
            matches!(
                w,
                [0x48, 0x01] | [0x49, 0x01] | [0x4C, 0x01] | [0x4D, 0x01] | [0x48, 0x31]
            )
            .then_some(i + 1)
        })
        .expect("locate ALU opcode byte for 1-bit flip");
    let mut mutated = obj.code_bytes.clone();
    mutated[flip_pos] ^= 0x08;
    let sat =
        verify_emitted_kernel_bytes(&opt.optimized.func, &obj.witness, &mutated, None, 20_000)
            .expect("z3 sat");
    assert!(
        matches!(&sat.verdict, TvVerdict::Counterexample(m) if !m.is_empty()),
        "expected SAT counterexample after 1-bit flip, got {:?}",
        sat.verdict
    );

    let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
    let mut outs = Vec::new();
    for idx in 0..2 {
        let mut buf_i64 = Vec::with_capacity(32);
        let mut buf_bytes = Vec::with_capacity(32 * 8);
        for _ in 0..32 {
            let v = (splitmix64(&mut seed) & 0x0FFF_FFFF) as i64;
            buf_i64.push(v);
            buf_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let n_val = (1 + (splitmix64(&mut seed) % 6)) as i64;
        let x_val = (splitmix64(&mut seed) & 0xFFFF) as i64;
        let ev = func
            .eval_with_host(
                &[n_val, x_val],
                std::slice::from_mut(&mut buf_i64),
                &mut ZeroStubOracle,
            )
            .expect("eval_with_host")[0] as u64;
        let exec = compile_x86_64_exec(&lf, &make_exec_spec(vec![buf_bytes], vec![n_val, x_val]))
            .expect("compile_x86_64_exec");
        let got = read_u64(&run_live_elf_exec(
            &format!("v044_cold_{idx}"),
            &exec.elf_bytes,
        ));
        assert_eq!(got, ev, "live ET_EXEC parity mismatch at idx={idx}");
        outs.push(got);
    }
    assert_ne!(
        outs[0], outs[1],
        "SplitMix64 counterfactual outputs must differ"
    );

    // HostEffect scratch reservation contract: 1-Imm single-region & 2-Imm multi-region.
    for hfn in [
        build_single_region_host_effect_1imm(),
        build_gamma_host_effect_n_imm(8, 2),
    ] {
        let hopt = prove_and_optimize(&hfn, PROF).expect("HostEffect RA must reserve scratches");
        assert_eq!(hopt.reg_map.hot_spills, 0);
        assert!(hopt.reg_map.scratch_gpr.is_some());
        let hlf = select_function(
            &hopt.optimized.func,
            Some(&hopt.witness),
            Some(&hopt.reg_map),
            PROF,
        )
        .expect("HostEffect select_function must not spuriously fail");
        let hobj = compile_x86_64_object(&hlf).expect("HostEffect object");
        verify_elf64_object(&hobj.elf_bytes).expect("HostEffect ELF64");
        verify_all(
            &RvsdgModule::single(hfn.clone()),
            &RvsdgModule::single(hopt.optimized.func.clone()),
            &hopt.pre_fixpoint.witness,
            &hopt.trace,
            &hobj.witness,
        )
        .expect("HostEffect tcb::verify_all");
    }
}

#[test]
fn law2_hot_inner_loop_spill_still_rejected_fail_closed() {
    let cold_ok = prove_and_optimize(&build_cold_15_gpr_with_clean_theta(), PROF);
    let hot_fn = build_hot_theta_15_live_fn();
    let ra_err = allocate_registers(&hot_fn, PROF);
    let opt_err = prove_and_optimize(&hot_fn, PROF);
    assert!(
        matches!(ra_err, Err(DangerSignal::RegisterSpill { .. })),
        "hot Theta >12 live GPRs must fail closed in RA, got {ra_err:?}"
    );
    assert!(
        matches!(opt_err, Err(DangerSignal::RegisterSpill { .. })),
        "hot Theta >12 live GPRs must fail closed in prove_and_optimize, got {opt_err:?}"
    );
    assert_ne!(
        cold_ok.is_ok(),
        opt_err.is_ok(),
        "law1 cold spill must succeed while law2 hot inner-loop spill rejects"
    );

    // HostEffect with 3 distinct non-register operands (> 2 scratches) must fail closed, never clobber s1.
    let h3 = build_gamma_host_effect_n_imm(5, 3);
    let rm3 = allocate_registers(&h3, PROF).expect("RA");
    let sel3 = select_function(&h3, None, Some(&rm3), PROF);
    assert!(
        matches!(sel3, Err(DangerSignal::RegisterSpill { .. })),
        "HostEffect with >2 distinct non-reg operands must fail closed, got {sel3:?}"
    );
}

#[test]
fn law3_freya_reg_spill_reduction_and_zero_perf_regression() {
    let cli = env!("CARGO_BIN_EXE_zero-cli");
    let freya_dir = Path::new("/tmp/zero_v043_receipts/freya");
    assert!(freya_dir.is_dir(), "missing /tmp/zero_v043_receipts/freya");
    let freya_out = Command::new(cli)
        .args([
            "--catalyze",
            "/tmp/zero_v043_receipts/freya",
            "--audit-external",
            "--format",
            "json",
        ])
        .output()
        .expect("run zero-cli --catalyze freya");
    assert!(
        freya_out.status.success(),
        "zero-cli freya failed: {}",
        String::from_utf8_lossy(&freya_out.stderr)
    );
    let freya_json = String::from_utf8_lossy(&freya_out.stdout);
    assert_eq!(extract_json_u64(&freya_json, "safety_errors"), 0);
    assert_eq!(extract_json_u64(&freya_json, "hot_spills"), 0);

    let zipf_out = Command::new(cli)
        .args([
            "--zipf-profile",
            "/tmp/zero_v043_receipts/freya",
            "--audit-external",
            "--format",
            "json",
        ])
        .output()
        .expect("run zero-cli --zipf-profile freya");
    assert!(
        zipf_out.status.success(),
        "zero-cli zipf freya failed: {}",
        String::from_utf8_lossy(&zipf_out.stderr)
    );
    let zipf_json = String::from_utf8_lossy(&zipf_out.stdout);
    assert!(extract_json_bool(&zipf_json, "conserved"));

    let proven = extract_json_u64(&freya_json, "proven_fns");
    let compiled = extract_json_u64(&freya_json, "tcb_compiled_fns");
    let cold_spills = extract_json_u64(&freya_json, "cold_spills");
    let (reg_spill_fns, reg_spill_weight) = count_reg_spill_blockers(&freya_json);
    eprintln!(
        "freya: proven={proven} compiled={compiled} cold_spills={cold_spills} reg_spill_fns={reg_spill_fns} reg_spill_weight={reg_spill_weight}"
    );
    assert!(
        reg_spill_fns < 33 && reg_spill_weight < 4385,
        "expected freya REG-SPILL reduction below baseline (33 fns / 4385 weight), got {reg_spill_fns} fns / {reg_spill_weight} weight (proven={proven} compiled={compiled} cold_spills={cold_spills})"
    );

    let holdout_dir = Path::new("/tmp/holdout23");
    assert!(holdout_dir.is_dir(), "missing /tmp/holdout23");
    let run_closed_loop_h23 = || {
        let out = Command::new(cli)
            .args(["--closed-loop-audit", "/tmp/holdout23", "--format", "json"])
            .output()
            .expect("run zero-cli --closed-loop-audit holdout23");
        assert!(
            out.status.success(),
            "zero-cli --closed-loop-audit holdout23 failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let json = String::from_utf8_lossy(&out.stdout).into_owned();
        assert!(extract_json_u64(&json, "compiled_fns") > 0);
        assert!(extract_json_bool(&json, "l1i_cap_respected"));
        extract_json_u64(&json, "zero_compile_loc_per_sec")
    };
    let _warmup = run_closed_loop_h23();
    let mut loc_samples = [
        run_closed_loop_h23(),
        run_closed_loop_h23(),
        run_closed_loop_h23(),
    ];
    loc_samples.sort_unstable();
    let median_loc_per_sec = loc_samples[1];
    let best_loc_per_sec = loc_samples[2];
    eprintln!(
        "holdout23: median_loc_per_sec={median_loc_per_sec} best_loc_per_sec={best_loc_per_sec} samples={loc_samples:?}"
    );
    assert!(
        median_loc_per_sec >= 350_000,
        "holdout23 throughput regressed: median {median_loc_per_sec} LOC/s < 350000 (samples={loc_samples:?})"
    );
}
