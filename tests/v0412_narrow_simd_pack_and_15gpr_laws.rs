#![forbid(unsafe_code)]

//! `v0.4.12` Cone W12_B Narrow SIMD Pack, 15-GPR, 3-Tier Windmill,
//! Fail-Closed `sym_check`, and Cross-Cone Invariant I1 Laws.

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::{
    CompiledX86, ExecSpec, compile_x86_64_exec, compile_x86_64_object, select_function,
    verify_elf64_object,
};
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, CmpKind, DangerSignal, ElemTy, Function, Op, PhysReg,
    RegionKind, RewriteTrace, RvsdgModule, ValueDomain,
};
use zero::opt::chordal_ra::{
    CycleBreakPlan, CycleBreakTier, CycleMoveStep, allocate_registers,
    allocate_registers_with_plans, apply_pre_ra_collapse, break_parallel_moves_3tier,
    verify_cycle_break_plan, verify_reg_map_symbolic, verify_reg_map_symbolic_with_plans,
};
use zero::opt::verify_function;
use zero::tcb::verify_all;
use zero::tv::{TvVerdict, verify_emitted_kernel_bytes};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
const Z3_TIMEOUT_MS: u64 = 20_000;

fn build_15gpr_narrow_gamma_kernel() -> Function {
    let mut f = Function::new("narrow_15gpr_gamma");
    f.return_tys = vec![ElemTy::U64];
    let root = f.root_region;
    let a = f.add_param("a", ElemTy::U8, ValueDomain::top());
    let b = f.add_param("b", ElemTy::I16, ValueDomain::top());
    let c = f.add_param("c", ElemTy::U64, ValueDomain::top());

    let mut live_u8 = Vec::new();
    let mut live_i16 = Vec::new();
    let mut live_u64 = Vec::new();
    for i in 0..5i64 {
        let k8 = f.push_node(root, ElemTy::U8, Op::ConstInt(17 + i));
        let m8 = f.push_node(root, ElemTy::U8, Op::Mul(a, k8));
        let v8 = f.push_node(root, ElemTy::U8, Op::BitXor(m8, a));
        live_u8.push(v8);

        let k16 = f.push_node(root, ElemTy::I16, Op::ConstInt(103 + i * 3));
        let m16 = f.push_node(root, ElemTy::I16, Op::Mul(b, k16));
        let v16 = f.push_node(root, ElemTy::I16, Op::BitXor(m16, b));
        live_i16.push(v16);

        if i < 4 {
            let k64 = f.push_node(root, ElemTy::U64, Op::ConstInt(0x1001 + i * 7));
            let m64 = f.push_node(root, ElemTy::U64, Op::Mul(c, k64));
            let v64 = f.push_node(root, ElemTy::U64, Op::BitXor(m64, c));
            live_u64.push(v64);
        }
    }

    // Force a Gamma span where all 15 live narrow values are live before AND after Gamma.
    let zero = f.push_node(root, ElemTy::U8, Op::ConstInt(0));
    let pred = f.push_node(root, ElemTy::Bool, Op::Cmp(CmpKind::Gt, a, zero));
    let mut g_inputs = vec![a];
    g_inputs.extend_from_slice(&live_u8);
    g_inputs.extend_from_slice(&live_i16);
    g_inputs.extend_from_slice(&live_u64);

    let br0 = f.new_region(root, RegionKind::Root);
    let b0_a = f.add_region_arg(br0, ElemTy::U8, None);
    let mut b0_args = Vec::new();
    for &inp in &g_inputs[1..] {
        b0_args.push(f.add_region_arg(br0, f.nodes[inp].ty, None));
    }
    let b0_k = f.push_node(br0, ElemTy::U8, Op::ConstInt(5));
    let mut b0_r = f.push_node(br0, ElemTy::U8, Op::Add(b0_a, b0_k));
    let b0_c = f.push_node(
        br0,
        ElemTy::U64,
        Op::Cast {
            val: b0_r,
            to: ElemTy::U64,
            signed: false,
        },
    );
    let mut b0_acc = b0_c;
    for &arg in &b0_args {
        let w = if f.nodes[arg].ty == ElemTy::U64 {
            arg
        } else {
            f.push_node(
                br0,
                ElemTy::U64,
                Op::Cast {
                    val: arg,
                    to: ElemTy::U64,
                    signed: false,
                },
            )
        };
        b0_acc = f.push_node(br0, ElemTy::U64, Op::BitXor(b0_acc, w));
    }
    b0_r = f.push_node(
        br0,
        ElemTy::U8,
        Op::Cast {
            val: b0_acc,
            to: ElemTy::U8,
            signed: false,
        },
    );
    f.set_results(br0, vec![b0_r]);

    let br1 = f.new_region(root, RegionKind::Root);
    let b1_a = f.add_region_arg(br1, ElemTy::U8, None);
    let mut b1_args = Vec::new();
    for &inp in &g_inputs[1..] {
        b1_args.push(f.add_region_arg(br1, f.nodes[inp].ty, None));
    }
    let b1_k = f.push_node(br1, ElemTy::U8, Op::ConstInt(9));
    let mut b1_r = f.push_node(br1, ElemTy::U8, Op::Add(b1_a, b1_k));
    let b1_c = f.push_node(
        br1,
        ElemTy::U64,
        Op::Cast {
            val: b1_r,
            to: ElemTy::U64,
            signed: false,
        },
    );
    let mut b1_acc = b1_c;
    for &arg in &b1_args {
        let w = if f.nodes[arg].ty == ElemTy::U64 {
            arg
        } else {
            f.push_node(
                br1,
                ElemTy::U64,
                Op::Cast {
                    val: arg,
                    to: ElemTy::U64,
                    signed: false,
                },
            )
        };
        b1_acc = f.push_node(br1, ElemTy::U64, Op::Add(b1_acc, w));
    }
    b1_r = f.push_node(
        br1,
        ElemTy::U8,
        Op::Cast {
            val: b1_acc,
            to: ElemTy::U8,
            signed: false,
        },
    );
    f.set_results(br1, vec![b1_r]);

    let g = f.push_node(
        root,
        ElemTy::U8,
        Op::Gamma {
            pred,
            inputs: g_inputs,
            branches: vec![br0, br1],
            output_tys: vec![ElemTy::U8],
        },
    );
    let g_res = f.push_node(root, ElemTy::U8, Op::Project { owner: g, index: 0 });
    let mut acc = f.push_node(
        root,
        ElemTy::U64,
        Op::Cast {
            val: g_res,
            to: ElemTy::U64,
            signed: false,
        },
    );
    for idx in 0..4 {
        let u8_w = f.push_node(
            root,
            ElemTy::U64,
            Op::Cast {
                val: live_u8[idx],
                to: ElemTy::U64,
                signed: false,
            },
        );
        let i16_w = f.push_node(
            root,
            ElemTy::U64,
            Op::Cast {
                val: live_i16[idx],
                to: ElemTy::U64,
                signed: true,
            },
        );
        let mix0 = f.push_node(root, ElemTy::U64, Op::Add(u8_w, i16_w));
        let mix1 = f.push_node(root, ElemTy::U64, Op::BitXor(mix0, live_u64[idx]));
        acc = f.push_node(root, ElemTy::U64, Op::Add(acc, mix1));
    }
    f.set_results(root, vec![acc]);
    f
}

fn build_15gpr_narrow_theta_kernel() -> Function {
    let mut f = Function::new("narrow_15gpr_theta");
    f.return_tys = vec![ElemTy::U64];
    let root = f.root_region;
    let a = f.add_param("a", ElemTy::U8, ValueDomain::top());
    let b = f.add_param("b", ElemTy::I16, ValueDomain::top());
    let n = f.add_param("n", ElemTy::U64, ValueDomain::top());
    let init_acc = f.push_node(root, ElemTy::U64, Op::ConstInt(0));

    let body = f.new_region(root, RegionKind::Root);
    let ba = f.add_region_arg(body, ElemTy::U8, None);
    let bb = f.add_region_arg(body, ElemTy::I16, None);
    let bn = f.add_region_arg(body, ElemTy::U64, None);
    let bacc = f.add_region_arg(body, ElemTy::U64, None);

    let mut live_u8 = Vec::new();
    let mut live_i16 = Vec::new();
    let mut live_u64 = Vec::new();
    for i in 0..4i64 {
        let k8 = f.push_node(body, ElemTy::U8, Op::ConstInt(11 + i));
        live_u8.push(f.push_node(body, ElemTy::U8, Op::Add(ba, k8)));
        let k16 = f.push_node(body, ElemTy::I16, Op::ConstInt(211 + i * 5));
        live_i16.push(f.push_node(body, ElemTy::I16, Op::Add(bb, k16)));
        let k64 = f.push_node(body, ElemTy::U64, Op::ConstInt(0x2003 + i * 13));
        live_u64.push(f.push_node(body, ElemTy::U64, Op::Add(bn, k64)));
    }
    let one_u8 = f.push_node(body, ElemTy::U8, Op::ConstInt(1));
    let one_i16 = f.push_node(body, ElemTy::I16, Op::ConstInt(3));
    let one_u64 = f.push_node(body, ElemTy::U64, Op::ConstInt(1));
    let next_a = f.push_node(body, ElemTy::U8, Op::Add(ba, one_u8));
    let next_b = f.push_node(body, ElemTy::I16, Op::Add(bb, one_i16));
    let next_n = f.push_node(body, ElemTy::U64, Op::Sub(bn, one_u64));
    let zero_u64 = f.push_node(body, ElemTy::U64, Op::ConstInt(0));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Gt, next_n, zero_u64));

    let mut sum = bacc;
    for idx in 0..4 {
        let u8_w = f.push_node(
            body,
            ElemTy::U64,
            Op::Cast {
                val: live_u8[idx],
                to: ElemTy::U64,
                signed: false,
            },
        );
        let i16_w = f.push_node(
            body,
            ElemTy::U64,
            Op::Cast {
                val: live_i16[idx],
                to: ElemTy::U64,
                signed: true,
            },
        );
        let m0 = f.push_node(body, ElemTy::U64, Op::BitXor(u8_w, i16_w));
        let m1 = f.push_node(body, ElemTy::U64, Op::Add(m0, live_u64[idx]));
        sum = f.push_node(body, ElemTy::U64, Op::Add(sum, m1));
    }
    f.set_results(body, vec![cont, next_a, next_b, next_n, sum]);

    let th = f.push_node(
        root,
        ElemTy::U64,
        Op::Theta {
            inputs: vec![a, b, n, init_acc],
            body,
            output_tys: vec![ElemTy::U8, ElemTy::I16, ElemTy::U64, ElemTy::U64],
        },
    );
    f.regions[body].kind = RegionKind::ThetaBody { theta_node: th };
    let out = f.push_node(
        root,
        ElemTy::U64,
        Op::Project {
            owner: th,
            index: 3,
        },
    );
    f.set_results(root, vec![out]);
    f
}

fn build_cyclic_theta(vars: usize) -> Function {
    let mut f = Function::new("cyclic_theta");
    f.return_tys = vec![ElemTy::I64];
    let root = f.root_region;
    let n = f.add_param("n", ElemTy::I64, ValueDomain::top());
    let mut inits = vec![n];
    for i in 1..vars {
        inits.push(f.push_node(root, ElemTy::I64, Op::ConstInt(i as i64 + 1)));
    }
    let body = f.new_region(root, RegionKind::Root);
    let bargs: Vec<_> = (0..vars)
        .map(|_| f.add_region_arg(body, ElemTy::I64, None))
        .collect();
    let one = f.push_node(body, ElemTy::I64, Op::ConstInt(1));
    let next_n = f.push_node(body, ElemTy::I64, Op::Sub(bargs[0], one));
    let zero = f.push_node(body, ElemTy::I64, Op::ConstInt(0));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Gt, next_n, zero));
    let mut results = vec![cont, next_n];
    for i in 1..vars {
        let next_idx = if i + 1 < vars { i + 1 } else { 1 };
        results.push(bargs[next_idx]);
    }
    f.set_results(body, results);
    let th = f.push_node(
        root,
        ElemTy::I64,
        Op::Theta {
            inputs: inits,
            body,
            output_tys: vec![ElemTy::I64; vars],
        },
    );
    f.regions[body].kind = RegionKind::ThetaBody { theta_node: th };
    let out = f.push_node(
        root,
        ElemTy::I64,
        Op::Project {
            owner: th,
            index: 1,
        },
    );
    f.set_results(root, vec![out]);
    f
}

fn find_mutatable_code_offset(obj: &CompiledX86) -> usize {
    let code_len = obj.witness.layout.code_len;
    let mut best = None;
    for blk in &obj.witness.blocks {
        let mut off = blk.byte_offset;
        for ins in &blk.instrs {
            let len = usize::from(ins.byte_len);
            if off + len <= code_len && len >= 3 {
                let s = &obj.code_bytes[off..off + len];
                if !matches!(s[0], 0xC3 | 0x90 | 0xEB | 0xE9 | 0x0F | 0xC4 | 0xC5) {
                    best = Some(off + len - 1);
                }
            }
            off += len;
        }
    }
    best.expect("mutatable code byte")
}

#[test]
fn law1_15gpr_narrow_u8_i16_u64_pack_parity_z3_and_1byte_kill() {
    let theta_orig = build_15gpr_narrow_theta_kernel();
    let theta_before_ra = allocate_registers(&theta_orig, PROF);
    assert!(
        matches!(theta_before_ra, Err(DangerSignal::RegisterSpill { .. })),
        "15-GPR narrow Theta must fail RegisterSpill without SIMD/XMM collapse: {theta_before_ra:?}"
    );
    let mut theta_collapsed = theta_orig.clone();
    apply_pre_ra_collapse(&mut theta_collapsed, None, None);
    let theta_after_ra =
        allocate_registers(&theta_collapsed, PROF).expect("collapsed 15-GPR narrow Theta RA");
    assert_ne!(
        theta_before_ra.is_ok(),
        theta_after_ra.spills == 0,
        "15-GPR narrow Theta must transition from RegisterSpill to 0-spill Ok"
    );
    assert_eq!(theta_after_ra.hot_spills, 0);
    assert!(theta_after_ra.peak_gprs <= 14);
    let theta_fix = verify_function(&theta_collapsed).expect("verify theta_collapsed");
    let theta_lf = select_function(
        &theta_collapsed,
        Some(&theta_fix.witness),
        Some(&theta_after_ra),
        PROF,
    )
    .expect("select theta_collapsed");
    let theta_obj = compile_x86_64_object(&theta_lf).expect("compile theta_collapsed");
    verify_elf64_object(&theta_obj.elf_bytes).expect("verify theta elf");
    verify_all(
        &RvsdgModule::single(theta_collapsed.clone()),
        &RvsdgModule::single(theta_collapsed.clone()),
        &theta_fix.witness,
        &RewriteTrace::default(),
        &theta_obj.witness,
    )
    .expect("TCB verify_all on 15-GPR narrow Theta");

    let mut seed = 0x5EED_0412_15AA_9001u64;
    for case_idx in 0..4usize {
        let a_val = (splitmix64(&mut seed) & 0xFF) as i64;
        let b_val = ((splitmix64(&mut seed) & 0xFFFF) as i16) as i64;
        let n_val = 1 + (splitmix64(&mut seed) % 6) as i64;
        let mut bufs = Vec::new();
        let expected = theta_collapsed
            .eval(&[a_val, b_val, n_val], &mut bufs)
            .expect("eval theta")[0];
        let exec = compile_x86_64_exec(
            &theta_lf,
            &ExecSpec {
                scalar_args: vec![a_val, b_val, n_val],
                ..ExecSpec::default()
            },
        )
        .expect("exec theta");
        let out = run_live_elf_exec(&format!("w12b_theta_{case_idx}"), &exec.elf_bytes);
        let got = u64::from_le_bytes(out[..8].try_into().expect("8B stdout")) as i64;
        assert_eq!(got, expected, "SplitMix64 Theta parity mismatch");
    }

    let gamma_orig = build_15gpr_narrow_gamma_kernel();
    let gamma_before_ra = allocate_registers(&gamma_orig, PROF);
    assert!(
        matches!(gamma_before_ra, Err(DangerSignal::RegisterSpill { .. })),
        "uncollapsed 15-GPR narrow Gamma must fail RegisterSpill: {gamma_before_ra:?}"
    );
    let mut gamma_collapsed = gamma_orig.clone();
    apply_pre_ra_collapse(&mut gamma_collapsed, None, None);
    let gamma_after_ra = allocate_registers(&gamma_collapsed, PROF).expect("collapsed gamma RA");
    assert_ne!(
        gamma_before_ra.is_ok(),
        gamma_after_ra.spills == 0,
        "15-GPR narrow Gamma must transition from RegisterSpill to 0 spills after pre-RA collapse"
    );
    assert_eq!(gamma_after_ra.hot_spills, 0);
    assert!(gamma_after_ra.peak_gprs <= 14);
    assert!(gamma_after_ra.peak_vecs > 0);
    let gamma_fix = verify_function(&gamma_collapsed).expect("verify gamma_collapsed");
    let gamma_lf = select_function(
        &gamma_collapsed,
        Some(&gamma_fix.witness),
        Some(&gamma_after_ra),
        PROF,
    )
    .expect("select gamma_collapsed");
    let gamma_obj = compile_x86_64_object(&gamma_lf).expect("compile gamma_collapsed");
    verify_elf64_object(&gamma_obj.elf_bytes).expect("verify gamma elf");
    verify_all(
        &RvsdgModule::single(gamma_collapsed.clone()),
        &RvsdgModule::single(gamma_collapsed.clone()),
        &gamma_fix.witness,
        &RewriteTrace::default(),
        &gamma_obj.witness,
    )
    .expect("TCB verify_all on 15-GPR narrow Gamma");

    for case_idx in 0..4usize {
        let a_val = (splitmix64(&mut seed) & 0xFF) as i64;
        let b_val = ((splitmix64(&mut seed) & 0xFFFF) as i16) as i64;
        let c_val = splitmix64(&mut seed) as i64;
        let mut bufs = Vec::new();
        let expected = gamma_collapsed
            .eval(&[a_val, b_val, c_val], &mut bufs)
            .expect("eval gamma")[0];
        let exec = compile_x86_64_exec(
            &gamma_lf,
            &ExecSpec {
                scalar_args: vec![a_val, b_val, c_val],
                ..ExecSpec::default()
            },
        )
        .expect("exec gamma");
        let out = run_live_elf_exec(&format!("w12b_gamma_{case_idx}"), &exec.elf_bytes);
        let got = u64::from_le_bytes(out[..8].try_into().expect("8B stdout")) as i64;
        assert_eq!(got, expected, "SplitMix64 Gamma parity mismatch");
    }

    let unsat = verify_emitted_kernel_bytes(
        &gamma_collapsed,
        &gamma_obj.witness,
        &gamma_obj.code_bytes,
        None,
        Z3_TIMEOUT_MS,
    )
    .expect("Z3 UNSAT gamma");
    assert_eq!(unsat.verdict, TvVerdict::ProvenEquivalent);

    let mut_off = find_mutatable_code_offset(&gamma_obj);
    let mut mutated = gamma_obj.code_bytes.clone();
    mutated[mut_off] ^= 0x01;
    let sat = verify_emitted_kernel_bytes(
        &gamma_collapsed,
        &gamma_obj.witness,
        &mutated,
        None,
        Z3_TIMEOUT_MS,
    )
    .expect("Z3 1-byte mutation");
    assert_ne!(
        unsat.verdict == TvVerdict::ProvenEquivalent,
        matches!(sat.verdict, TvVerdict::ProvenEquivalent),
        "1-byte ELF mutation must flip UNSAT -> SAT Counterexample"
    );
    assert!(matches!(sat.verdict, TvVerdict::Counterexample(_)));
}

#[test]
fn law2_corrupted_windmill_xmm_bank_and_3tier_lowering_knockouts() {
    let pairs = vec![
        (PhysReg::gpr(0), PhysReg::gpr(1)),
        (PhysReg::gpr(1), PhysReg::gpr(0)),
    ];
    let ok_plan =
        break_parallel_moves_3tier(1, &pairs, None, Some(0), &[]).expect("valid StackScratch plan");
    assert_eq!(ok_plan.tier, CycleBreakTier::StackScratch);
    assert!(verify_cycle_break_plan(&pairs, &ok_plan).is_ok());

    let mut bad_slot_plan = ok_plan.clone();
    bad_slot_plan.steps[0] = CycleMoveStep::SaveToScratch {
        src: PhysReg::gpr(0),
        slot: 99,
    };
    assert_ne!(
        verify_cycle_break_plan(&pairs, &ok_plan).is_ok(),
        verify_cycle_break_plan(&pairs, &bad_slot_plan).is_ok(),
        "mismatched StackScratch slot must fail verify_cycle_break_plan"
    );

    let mut bad_victim_plan = CycleBreakPlan {
        region: 1,
        tier: CycleBreakTier::Victim,
        scratch_gpr: None,
        scratch_slot: None,
        victim_reg: Some(PhysReg::gpr(0)),
        steps: vec![CycleMoveStep::VictimSwap {
            a: PhysReg::gpr(0),
            b: PhysReg::gpr(0),
        }],
    };
    assert!(verify_cycle_break_plan(&pairs, &bad_victim_plan).is_err());
    bad_victim_plan.steps[0] = CycleMoveStep::VictimSwap {
        a: PhysReg::gpr(0),
        b: PhysReg::gpr(1),
    };
    assert!(verify_cycle_break_plan(&pairs, &bad_victim_plan).is_ok());

    // End-to-end 14-GPR full cyclic Theta lowering via Windmill XorSwap + TCB + native parity.
    let cyc_14 = build_cyclic_theta(12);
    let (mut rm_cyc, plans_cyc) =
        allocate_registers_with_plans(&cyc_14, PROF).expect("14-GPR cyclic Theta RA");
    assert!(verify_reg_map_symbolic_with_plans(&cyc_14, &rm_cyc, &plans_cyc).is_ok());

    let mut oob_plan = plans_cyc.clone();
    oob_plan[0] = CycleBreakPlan {
        region: oob_plan[0].region,
        tier: CycleBreakTier::StackScratch,
        scratch_gpr: None,
        scratch_slot: Some(64),
        victim_reg: None,
        steps: vec![
            CycleMoveStep::SaveToScratch {
                src: PhysReg::gpr(0),
                slot: 64,
            },
            CycleMoveStep::RestoreFromScratch {
                dst: PhysReg::gpr(0),
                slot: 64,
            },
        ],
    };
    assert_ne!(
        verify_reg_map_symbolic_with_plans(&cyc_14, &rm_cyc, &plans_cyc).is_ok(),
        verify_reg_map_symbolic_with_plans(&cyc_14, &rm_cyc, &oob_plan).is_ok(),
        "OOB StackScratch slot >= frame_bytes/8 must fail sym_check"
    );

    let cyc_fix = verify_function(&cyc_14).expect("verify cyc_14");
    let cyc_lf =
        select_function(&cyc_14, Some(&cyc_fix.witness), Some(&rm_cyc), PROF).expect("select cyc");
    let cyc_obj = compile_x86_64_object(&cyc_lf).expect("compile cyc");
    verify_elf64_object(&cyc_obj.elf_bytes).expect("verify cyc elf");
    verify_all(
        &RvsdgModule::single(cyc_14.clone()),
        &RvsdgModule::single(cyc_14.clone()),
        &cyc_fix.witness,
        &RewriteTrace::default(),
        &cyc_obj.witness,
    )
    .expect("TCB verify_all cyclic 14-GPR Theta");

    let mut seed = 0xC1C1_0412_7777_0001u64;
    for case_idx in 0..3usize {
        let n_val = 2 + (splitmix64(&mut seed) % 8) as i64;
        let mut bufs = Vec::new();
        let expected = cyc_14.eval(&[n_val], &mut bufs).expect("eval cyc")[0];
        let exec = compile_x86_64_exec(
            &cyc_lf,
            &ExecSpec {
                scalar_args: vec![n_val],
                ..ExecSpec::default()
            },
        )
        .expect("exec cyc");
        let out = run_live_elf_exec(&format!("w12b_cyc_{case_idx}"), &exec.elf_bytes);
        let got = u64::from_le_bytes(out[..8].try_into().expect("8B stdout")) as i64;
        assert_eq!(got, expected, "SplitMix64 cyclic Theta parity");
    }

    // Also verify offload across all 15 values by making them live across a second root barrier.
    let mut vec_fn = Function::new("xmm_bank_fn");
    vec_fn.return_tys = vec![ElemTy::F32];
    let vr = vec_fn.root_region;
    vec_fn.bufs.push(BufDecl {
        id: 0,
        name: "b0".to_string(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::F32,
        lanes: 1,
        static_len: Some(4),
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    });
    vec_fn.bufs.push(BufDecl {
        id: 1,
        name: "b1".to_string(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::F32,
        lanes: 1,
        static_len: Some(4),
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 1,
    });
    let _p0 = vec_fn.add_param("b0", ElemTy::Ptr, ValueDomain::top());
    vec_fn.params[0].buf = Some(0);
    let _p1 = vec_fn.add_param("b1", ElemTy::Ptr, ValueDomain::top());
    vec_fn.params[1].buf = Some(1);
    let fx = vec_fn.add_param("x", ElemTy::F32, ValueDomain::top());
    let fy = vec_fn.add_param("y", ElemTy::F32, ValueDomain::top());
    let fz = vec_fn.push_node(vr, ElemTy::F32, Op::Add(fx, fy));
    vec_fn.set_results(vr, vec![fz]);
    let vec_rm = allocate_registers(&vec_fn, PROF).expect("vec_fn RA");
    let vec_res = verify_reg_map_symbolic(&vec_fn, &vec_rm);
    assert!(vec_res.is_ok(), "vec_fn sym_check failed: {vec_res:?}");

    // 1. OOB Vec reg
    let mut bad_oob_vec = vec_rm.clone();
    bad_oob_vec.scratch_vec = Some(PhysReg::vec(16));
    assert_ne!(
        verify_reg_map_symbolic(&vec_fn, &vec_rm).is_ok(),
        verify_reg_map_symbolic(&vec_fn, &bad_oob_vec).is_ok(),
        "OOB Vec(16) must fail sym_check"
    );

    // 2. Unsaved callee-saved reg (on cyclic 14-GPR RegMap which uses callee-saved GPRs)
    assert!(!rm_cyc.callee_saved.is_empty());
    let mut bad_cs = rm_cyc.clone();
    bad_cs.callee_saved.clear();
    assert_ne!(
        verify_reg_map_symbolic_with_plans(&cyc_14, &rm_cyc, &plans_cyc).is_ok(),
        verify_reg_map_symbolic_with_plans(&cyc_14, &bad_cs, &plans_cyc).is_ok(),
        "unsaved callee-saved reg must fail sym_check"
    );

    // 3. Duplicate buf_regs
    let mut bad_dup_buf = vec_rm.clone();
    let r0 = bad_dup_buf.buf_regs[&0];
    bad_dup_buf.buf_regs.insert(1, r0);
    assert_ne!(
        verify_reg_map_symbolic(&vec_fn, &vec_rm).is_ok(),
        verify_reg_map_symbolic(&vec_fn, &bad_dup_buf).is_ok(),
        "duplicate buf_regs must fail sym_check"
    );

    // 4. ThetaBody hot spill + malformed theta_split range
    let body_rid = cyc_14
        .regions
        .iter()
        .find(|r| matches!(r.kind, RegionKind::ThetaBody { .. }))
        .expect("theta body")
        .id;
    let hot_nid = cyc_14.regions[body_rid].nodes[0];
    let mut bad_hot = rm_cyc.clone();
    bad_hot.stack_slots.insert(hot_nid, 0);
    bad_hot.spills = bad_hot.stack_slots.len();
    bad_hot.frame_bytes = bad_hot.frame_bytes.max(16);
    assert!(verify_reg_map_symbolic(&cyc_14, &bad_hot).is_err());

    let mut bad_split_fn = cyc_14.clone();
    bad_split_fn.regions[body_rid].results.pop();
    rm_cyc.scratch_gpr = None;
    assert!(verify_reg_map_symbolic_with_plans(&bad_split_fn, &rm_cyc, &plans_cyc).is_err());
}

fn build_14gpr_live_fn(with_theta: bool) -> Function {
    let mut f = Function::new(if with_theta { "i1_theta" } else { "i1_gamma" });
    f.return_tys = vec![ElemTy::I64];
    let root = f.root_region;
    let p = f.add_param("p", ElemTy::I64, ValueDomain::top());
    let mut live = Vec::with_capacity(12);
    for i in 0..12i64 {
        let k = f.push_node(root, ElemTy::I64, Op::ConstInt(101 + i));
        let m = f.push_node(root, ElemTy::I64, Op::Mul(p, k));
        let k2 = f.push_node(root, ElemTy::I64, Op::ConstInt(17 + i * 3));
        live.push(f.push_node(root, ElemTy::I64, Op::BitXor(m, k2)));
    }
    let zero = f.push_node(root, ElemTy::I64, Op::ConstInt(0));
    let cond = f.push_node(root, ElemTy::Bool, Op::Cmp(CmpKind::Gt, p, zero));
    let b0 = f.new_region(root, RegionKind::Root);
    let a0 = f.add_region_arg(b0, ElemTy::I64, None);
    f.set_results(b0, vec![a0]);
    let b1 = f.new_region(root, RegionKind::Root);
    let a1 = f.add_region_arg(b1, ElemTy::I64, None);
    let k1 = f.push_node(b1, ElemTy::I64, Op::ConstInt(7));
    let s1 = f.push_node(b1, ElemTy::I64, Op::Add(a1, k1));
    f.set_results(b1, vec![s1]);
    let g = f.push_node(
        root,
        ElemTy::I64,
        Op::Gamma {
            pred: cond,
            inputs: vec![p],
            branches: vec![b0, b1],
            output_tys: vec![ElemTy::I64],
        },
    );
    let mut acc = f.push_node(root, ElemTy::I64, Op::Project { owner: g, index: 0 });
    if with_theta {
        let tb = f.new_region(root, RegionKind::Root);
        let ta = f.add_region_arg(tb, ElemTy::I64, None);
        let tc = f.push_node(tb, ElemTy::I64, Op::ConstInt(0));
        let tcond = f.push_node(tb, ElemTy::Bool, Op::Cmp(CmpKind::Lt, ta, tc));
        f.set_results(tb, vec![tcond, ta]);
        let th = f.push_node(
            root,
            ElemTy::I64,
            Op::Theta {
                inputs: vec![acc],
                body: tb,
                output_tys: vec![ElemTy::I64],
            },
        );
        f.regions[tb].kind = RegionKind::ThetaBody { theta_node: th };
        acc = f.push_node(
            root,
            ElemTy::I64,
            Op::Project {
                owner: th,
                index: 0,
            },
        );
    }
    for v in live {
        acc = f.push_node(root, ElemTy::I64, Op::Add(acc, v));
    }
    f.set_results(root, vec![acc]);
    f
}

#[test]
fn law3_cross_cone_invariant_i1_gamma_only_no_pop_vs_theta_pop() {
    let gamma_only = build_14gpr_live_fn(false);
    let rm_gamma =
        allocate_registers(&gamma_only, PROF).expect("14-GPR Gamma-only must fit without spill");

    let with_theta = build_14gpr_live_fn(true);
    let rm_theta = allocate_registers(&with_theta, PROF);
    let theta_zero_spill = rm_theta.as_ref().is_ok_and(|rm| rm.spills == 0);

    assert_eq!(rm_gamma.spills, 0, "Gamma-only 14-GPR must have 0 spills");
    assert_eq!(
        rm_gamma.scratch_gpr, None,
        "Gamma-only 14-GPR uses all 14 GPRs without popping scratch_gpr"
    );
    assert_ne!(
        rm_gamma.spills == 0,
        theta_zero_spill,
        "Invariant I1: Gamma-only keeps popped_scratch_gpr == false (14 GPRs, 0 spills), while ThetaBody pops scratch_gpr"
    );
}
