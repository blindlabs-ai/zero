#![forbid(unsafe_code)]

//! V0.4.1 Lane T4: Wizard-SPC 0D constant tracking, multi-register aliasing,
//! inter-region coalescing, CFG jump-threading, and Z3 QF_BV verification laws.

#[path = "common/exec.rs"]
mod exec;
#[path = "common/read_u64.rs"]
mod read_u64_mod;
#[path = "common/rng.rs"]
mod rng;

use exec::run_live_elf_exec;
use read_u64_mod::read_u64;
use rng::splitmix64;
use zero::asm::{ExecSpec, compile_x86_64_exec, compile_x86_64_object, select_function};
use zero::fe::parse_rust_module;
use zero::ir::{
    ArchProfile, CmpKind, ElemTy, Function, MachineOp, Op, RegionKind, RewriteTrace, RvsdgModule,
    ValueDomain, ZeroStubOracle,
};
use zero::opt::{prove_and_optimize, verify_function};
use zero::tcb::verify_all;
use zero::tv::{TvVerdict, verify_emitted_kernel_bytes};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;

const DAACHORSE_SOG_PREFILTER_SRC: &str = r#"
pub fn daachorse_sog_prefilter(
    haystack: &[u8],
    table: &[u8],
    n: usize,
    hit_bit: u8,
) -> usize {
    let mut i = 0usize;
    let mut prev = 0u8;
    let mut state = 255u8;
    let mut found = n;
    while i < n && i < haystack.len() {
        let cur = haystack[i];
        if i > 0usize {
            let idx = ((prev as usize) << 8usize) | (cur as usize);
            if idx < table.len() {
                state = (state << 1u8) | table[idx];
                if (state & hit_bit) == 0u8 && found == n {
                    found = i;
                }
            }
        }
        prev = cur;
        i += 1usize;
    }
    found
}
"#;

const SCALAR_GAMMA_BOOL_THETA_SRC: &str = r#"
/// @domain n: 1..=8
pub fn scalar_bool_and_theta(data: &[u8], n: usize, mask: u8) -> usize {
    let mut i = 0usize;
    let mut acc = 0usize;
    while i < n && i < data.len() {
        let b = data[i];
        if (b & mask) != 0u8 && i > 0usize {
            acc = acc.wrapping_add((b as usize) ^ i);
        }
        i += 1usize;
    }
    acc
}
"#;

fn make_exec_spec(bufs: Vec<Vec<u8>>, args: Vec<i64>) -> ExecSpec {
    ExecSpec {
        buf_inputs: bufs,
        scalar_args: args,
        ..ExecSpec::default()
    }
}

#[test]
fn law1_daachorse_sog_prefilter_parity_budget_and_zero_hot_spills() {
    let f = parse_rust_module(DAACHORSE_SOG_PREFILTER_SRC)
        .expect("parse")
        .functions[0]
        .clone();
    let opt = prove_and_optimize(&f, PROF).expect("opt");
    assert_eq!(opt.reg_map.hot_spills, 0);

    let func = &opt.optimized.func;
    let lf = select_function(func, Some(&opt.witness), Some(&opt.reg_map), PROF).expect("lower");
    let obj = compile_x86_64_object(&lf).expect("obj");
    assert_eq!(obj.witness.reg_map.hot_spills, 0);

    let m0 = RvsdgModule::single(f.clone());
    let m1 = RvsdgModule::single(func.clone());
    verify_all(
        &m0,
        &m1,
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &obj.witness,
    )
    .expect("tcb");

    let total_insns: usize = obj.witness.blocks.iter().map(|b| b.instrs.len()).sum();
    let loop_insns: usize = obj
        .witness
        .blocks
        .iter()
        .filter(|b| {
            matches!(
                func.regions[b.region].kind,
                RegionKind::ThetaBody { .. } | RegionKind::GammaBranch { .. }
            ) && b.region != 1
        })
        .map(|b| b.instrs.len())
        .sum();
    assert!(
        total_insns <= 80 && total_insns < 108,
        "expected total insns <= 80 (< 108 baseline), got {total_insns}"
    );
    assert!(
        loop_insns <= 48 && loop_insns < 57,
        "expected loop insns <= 48 (< 57 baseline), got {loop_insns}"
    );
    assert!(
        obj.code_bytes.len() <= 280,
        "expected code_bytes <= 280 B (347 B baseline), got {}",
        obj.code_bytes.len()
    );

    let mut seed1 = 0x9E37_79B9_7F4A_7C15_u64;
    let mut seed2 = 0xD1B5_4A32_D192_ED03_u64;
    let mut table = vec![0xFFu8; 65536];
    table[(0x41usize << 8) | 0x42usize] = 0xFE;
    table[(0x21usize << 8) | 0x22usize] = 0xFE;

    let run_case = |seed: &mut u64, force_pair: (usize, u8, u8), n: usize, hit_bit: u8| -> u64 {
        let mut haystack = vec![0u8; 32];
        for b in &mut haystack {
            *b = (splitmix64(seed) & 0x7F) as u8;
        }
        haystack[force_pair.0] = force_pair.1;
        haystack[force_pair.0 + 1] = force_pair.2;

        let args = [n as i64, i64::from(hit_bit)];
        let mut eval_bufs = vec![
            haystack.iter().map(|&b| i64::from(b)).collect::<Vec<i64>>(),
            table.iter().map(|&b| i64::from(b)).collect::<Vec<i64>>(),
        ];
        let ev = func
            .eval_with_host(&args, &mut eval_bufs, &mut ZeroStubOracle)
            .expect("eval");
        let expected = ev[0] as u64;

        let byte_bufs = vec![haystack, table.clone()];
        let exec = compile_x86_64_exec(&lf, &make_exec_spec(byte_bufs, args.to_vec()))
            .expect("compile exec");
        let out = run_live_elf_exec("t4_daachorse", &exec.elf_bytes);
        let got = read_u64(&out);
        assert_eq!(got, expected, "ET_EXEC != eval_with_host");
        got
    };

    let s1 = run_case(&mut seed1, (5, 0x41, 0x42), 28, 0x01);
    let s2 = run_case(&mut seed2, (11, 0x21, 0x22), 28, 0x01);
    assert_eq!(s1, 6);
    assert_eq!(s2, 12);
    assert_ne!(s1, s2, "counterfactual SplitMix64 outputs must differ");
}

#[test]
fn law2_theta_multicarry_swap_cycle_parity_zero_clobber() {
    let mut f = Function::new("theta_swap_cycle_3carry");
    let r = f.root_region;
    let init_a = f.add_param("a0", ElemTy::U64, ValueDomain::top());
    let init_b = f.add_param("b0", ElemTy::U64, ValueDomain::top());
    let limit = f.add_param("n", ElemTy::U64, ValueDomain::range(1, 32));
    let zero = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
    let one = f.push_node(r, ElemTy::U64, Op::ConstInt(1));
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);

    let tb = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let t_i = f.add_region_arg(tb, ElemTy::U64, None);
    let t_a = f.add_region_arg(tb, ElemTy::U64, None);
    let t_b = f.add_region_arg(tb, ElemTy::U64, None);
    let t_acc = f.add_region_arg(tb, ElemTy::U64, None);
    let t_lim = f.add_region_arg(tb, ElemTy::U64, None);
    let t_mem = f.add_region_arg(tb, ElemTy::MemToken, None);

    let c1 = f.push_node(tb, ElemTy::U64, Op::ConstInt(1));
    let xab = f.push_node(tb, ElemTy::U64, Op::BitXor(t_a, t_b));
    let next_acc = f.push_node(tb, ElemTy::U64, Op::Add(t_acc, xab));
    let next_a = t_b;
    let next_b = f.push_node(tb, ElemTy::U64, Op::Add(t_a, t_i));
    let next_i = f.push_node(tb, ElemTy::U64, Op::Add(t_i, c1));
    let cont = f.push_node(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, t_lim));
    f.set_results(
        tb,
        vec![cont, next_i, next_a, next_b, next_acc, t_lim, t_mem],
    );

    let theta = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Theta {
            inputs: vec![zero, init_a, init_b, zero, limit, mem0],
            body: tb,
            output_tys: vec![
                ElemTy::U64,
                ElemTy::U64,
                ElemTy::U64,
                ElemTy::U64,
                ElemTy::U64,
                ElemTy::MemToken,
            ],
        },
    );
    f.regions[tb].kind = RegionKind::ThetaBody { theta_node: theta };
    let proj_a = f.push_node(
        r,
        ElemTy::U64,
        Op::Project {
            owner: theta,
            index: 1,
        },
    );
    let proj_acc = f.push_node(
        r,
        ElemTy::U64,
        Op::Project {
            owner: theta,
            index: 3,
        },
    );
    let res = f.push_node(r, ElemTy::U64, Op::Add(proj_acc, proj_a));
    let _ = one;
    f.set_results(r, vec![res]);
    f.return_tys = vec![ElemTy::U64];
    f.validate().expect("validate");

    let opt = prove_and_optimize(&f, PROF).expect("opt");
    let func = &opt.optimized.func;
    let lf = select_function(func, Some(&opt.witness), Some(&opt.reg_map), PROF).expect("lower");
    let obj = compile_x86_64_object(&lf).expect("obj");
    verify_all(
        &RvsdgModule::single(f.clone()),
        &RvsdgModule::single(func.clone()),
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &obj.witness,
    )
    .expect("tcb");

    let mut seed = 0x1357_9BDF_2468_ACE0_u64;
    let mut results = Vec::new();
    for k in 0..2u64 {
        let a0 = (splitmix64(&mut seed) & 0xFFFF) as i64;
        let b0 = (splitmix64(&mut seed) & 0xFFFF) as i64;
        let n = (5 + k * 7) as i64;
        let args = [a0, b0, n];
        let ev = func
            .eval_with_host(&args, &mut [], &mut ZeroStubOracle)
            .expect("eval");
        let exec =
            compile_x86_64_exec(&lf, &make_exec_spec(Vec::new(), args.to_vec())).expect("exec");
        let got = read_u64(&run_live_elf_exec("t4_swap_cycle", &exec.elf_bytes));
        assert_eq!(got, ev[0] as u64);
        results.push(got);
    }
    assert_ne!(results[0], results[1]);
}

#[test]
fn law3_hoisted_non_i32_const_absent_from_loop_body() {
    let big_const: i64 = 0x1234_5678_9ABC_DEF1_u64 as i64;
    let mut f = Function::new("hoist_big_const_theta");
    let r = f.root_region;
    let init_acc = f.add_param("acc0", ElemTy::U64, ValueDomain::top());
    let limit = f.add_param("n", ElemTy::U64, ValueDomain::range(1, 32));
    let zero = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);

    let tb = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let t_i = f.add_region_arg(tb, ElemTy::U64, None);
    let t_acc = f.add_region_arg(tb, ElemTy::U64, None);
    let t_lim = f.add_region_arg(tb, ElemTy::U64, None);
    let t_mem = f.add_region_arg(tb, ElemTy::MemToken, None);

    let c1 = f.push_node(tb, ElemTy::U64, Op::ConstInt(1));
    let c_big = f.push_node(tb, ElemTy::U64, Op::ConstInt(big_const));
    let mixed = f.push_node(tb, ElemTy::U64, Op::BitXor(t_acc, c_big));
    let next_acc = f.push_node(tb, ElemTy::U64, Op::Add(mixed, t_i));
    let next_i = f.push_node(tb, ElemTy::U64, Op::Add(t_i, c1));
    let cont = f.push_node(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, t_lim));
    f.set_results(tb, vec![cont, next_i, next_acc, t_lim, t_mem]);

    let theta = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Theta {
            inputs: vec![zero, init_acc, limit, mem0],
            body: tb,
            output_tys: vec![ElemTy::U64, ElemTy::U64, ElemTy::U64, ElemTy::MemToken],
        },
    );
    f.regions[tb].kind = RegionKind::ThetaBody { theta_node: theta };
    let proj_acc = f.push_node(
        r,
        ElemTy::U64,
        Op::Project {
            owner: theta,
            index: 1,
        },
    );
    f.set_results(r, vec![proj_acc]);
    f.return_tys = vec![ElemTy::U64];
    f.validate().expect("validate");

    let fx = verify_function(&f).expect("fixpoint");
    let lf = select_function(&f, None, None, PROF).expect("lower");
    let obj = compile_x86_64_object(&lf).expect("obj");
    assert!(
        !obj.witness.reg_map.hoisted_consts.is_empty(),
        "expected big non-i32 constant to be hoisted"
    );
    let m0 = RvsdgModule::single(f.clone());
    verify_all(
        &m0,
        &m0,
        &fx.witness,
        &RewriteTrace::default(),
        &obj.witness,
    )
    .expect("tcb");

    let loop_movabs = obj
        .witness
        .blocks
        .iter()
        .filter(|b| matches!(f.regions[b.region].kind, RegionKind::ThetaBody { .. }))
        .flat_map(|b| b.instrs.iter())
        .any(|ins| matches!(ins.op, MachineOp::Mov { src: zero::ir::MachineOperand::Imm(c), .. } if c == big_const));
    assert!(
        !loop_movabs,
        "non-i32 constant must not be materialized inside loop"
    );

    let mut seed = 0x5555_AAAA_3333_CCCC_u64;
    let mut vals = Vec::new();
    for n in [4i64, 7i64] {
        let acc0 = (splitmix64(&mut seed) & 0xFFFF_FFFF) as i64;
        let args = [acc0, n];
        let ev = f
            .eval_with_host(&args, &mut [], &mut ZeroStubOracle)
            .expect("eval");
        let exec =
            compile_x86_64_exec(&lf, &make_exec_spec(Vec::new(), args.to_vec())).expect("exec");
        let got = read_u64(&run_live_elf_exec("t4_hoist_const", &exec.elf_bytes));
        assert_eq!(got, ev[0] as u64);
        vals.push(got);
    }
    assert_ne!(vals[0], vals[1]);
}

#[test]
fn law4_live_z3_qf_bv_real_bytes_unsat_and_one_bit_flip_sat() {
    let f = parse_rust_module(SCALAR_GAMMA_BOOL_THETA_SRC)
        .expect("parse")
        .functions[0]
        .clone();
    let opt = prove_and_optimize(&f, PROF).expect("opt");
    let func = &opt.optimized.func;
    let lf = select_function(func, Some(&opt.witness), Some(&opt.reg_map), PROF).expect("lower");
    let obj = compile_x86_64_object(&lf).expect("obj");
    verify_all(
        &RvsdgModule::single(f.clone()),
        &RvsdgModule::single(func.clone()),
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &obj.witness,
    )
    .expect("tcb");

    let unsat = verify_emitted_kernel_bytes(func, &obj.witness, &obj.code_bytes, None, 20_000)
        .expect("z3 unsat query");
    assert_eq!(unsat.verdict, TvVerdict::ProvenEquivalent);

    let mut flip_pos = None;
    for (i, w) in obj.code_bytes.windows(2).enumerate() {
        if matches!(
            w,
            [0x48, 0x31] | [0x48, 0x01] | [0x49, 0x01] | [0x4C, 0x01] | [0x4D, 0x01]
        ) {
            flip_pos = Some(i + 1);
            break;
        }
    }
    let pos = flip_pos.expect("locate live ALU byte for 1-bit flip");
    let mut mutated = obj.code_bytes.clone();
    mutated[pos] ^= 0x08;
    let sat = verify_emitted_kernel_bytes(func, &obj.witness, &mutated, None, 20_000)
        .expect("z3 sat query");
    match &sat.verdict {
        TvVerdict::Counterexample(model) => assert!(!model.is_empty()),
        other => panic!("expected Counterexample SAT after 1-bit flip, got {other:?}"),
    }
    assert_ne!(unsat.verdict, sat.verdict);
}
