#![forbid(unsafe_code)]

//! V0.4.7 Wave-1 Gate G-RA: Fallin `Theta` live-range splitting, `SpillSet`
//! coalescing, 3-tier parallel-move cycle breaking, and symbolic RA verification.

use std::collections::BTreeSet;

use zero::asm::{compile_x86_64_object, select_function, verify_elf64_object};
use zero::ir::{
    ArchProfile, CmpKind, DangerSignal, ElemTy, Function, NodeId, Op, ParallelMove, PhysReg,
    RegionKind, RvsdgModule, ValueDomain,
};
use zero::opt::chordal_ra::{
    CycleBreakTier, SymVal, allocate_registers, allocate_registers_with_plans,
    allocate_registers_with_theta_split, break_parallel_moves_3tier,
    split_theta_boundary_live_ranges, verify_cycle_break_plan, verify_reg_map_symbolic,
    verify_reg_map_symbolic_with_plans, verify_spill_sets_disjoint,
};
use zero::tcb::check_lowering;

const PROF: ArchProfile = ArchProfile::X86_64Avx2;

fn build_20_live_theta_function() -> Function {
    let mut f = Function::new("theta_20_live_split");
    f.return_tys = vec![ElemTy::I64];
    let x = f.add_param("x", ElemTy::I64, ValueDomain::top());
    let n = f.add_param("n", ElemTy::I64, ValueDomain::range(1, 8));
    let r = f.root_region;

    let mut live_vals: Vec<NodeId> = Vec::with_capacity(20);
    for i in 0..20i64 {
        let c = f.push_node(r, ElemTy::I64, Op::ConstInt(i + 3));
        let v = f.push_node(r, ElemTy::I64, Op::Add(x, c));
        live_vals.push(v);
    }

    let c0 = f.push_node(r, ElemTy::I64, Op::ConstInt(0));
    let c1 = f.push_node(r, ElemTy::I64, Op::ConstInt(1));
    let mut acc = c0;

    for chunk in live_vals.chunks(4) {
        let tb = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
        let ti = f.add_region_arg(tb, ElemTy::I64, None);
        let tsum = f.add_region_arg(tb, ElemTy::I64, None);
        let next_i = f.push_node(tb, ElemTy::I64, Op::Add(ti, c1));
        let cond = f.push_node(tb, ElemTy::Bool, Op::Cmp(CmpKind::Lt, next_i, n));
        let mut s = tsum;
        for &outer_v in chunk {
            s = f.push_node(tb, ElemTy::I64, Op::Add(s, outer_v));
        }
        f.set_results(tb, vec![cond, next_i, s]);
        let theta = f.push_node(
            r,
            ElemTy::MemToken,
            Op::Theta {
                inputs: vec![c0, acc],
                body: tb,
                output_tys: vec![ElemTy::I64, ElemTy::I64],
            },
        );
        f.regions[tb].kind = RegionKind::ThetaBody { theta_node: theta };
        acc = f.push_node(
            r,
            ElemTy::I64,
            Op::Project {
                owner: theta,
                index: 1,
            },
        );
    }

    for &v in &live_vals {
        acc = f.push_node(r, ElemTy::I64, Op::Add(acc, v));
    }
    f.set_results(r, vec![acc]);
    f.validate().expect("validate 20-live-var Theta");
    f
}

fn build_sequential_cold_spill_function() -> Function {
    let mut f = Function::new("seq_cold_spill_sets");
    f.return_tys = vec![ElemTy::I64];
    let x = f.add_param("x", ElemTy::I64, ValueDomain::top());
    let r = f.root_region;
    let c1 = f.push_node(r, ElemTy::I64, Op::ConstInt(1));
    let mut phase_sums = Vec::new();
    let mut seed = x;

    for phase in 0..3i64 {
        let mut vals = Vec::with_capacity(18);
        for i in 0..18i64 {
            let k = f.push_node(r, ElemTy::I64, Op::ConstInt(phase * 31 + i + 5));
            let s = f.push_node(r, ElemTy::I64, Op::Add(seed, k));
            vals.push(s);
        }
        let mut sum = c1;
        for v in vals {
            sum = f.push_node(r, ElemTy::I64, Op::Add(sum, v));
        }
        seed = sum;
        phase_sums.push(sum);
    }
    let out = f.push_node(r, ElemTy::I64, Op::Add(phase_sums[0], phase_sums[2]));
    let out2 = f.push_node(r, ElemTy::I64, Op::Add(out, phase_sums[1]));
    f.set_results(r, vec![out2]);
    f.validate().expect("validate seq cold spill");
    f
}

fn build_cyclic_theta_function(num_state_vars: usize) -> Function {
    let mut f = Function::new("cyclic_theta");
    f.return_tys = vec![ElemTy::I64];
    let n = f.add_param("n", ElemTy::I64, ValueDomain::range(1, 8));
    let r = f.root_region;
    let c0 = f.push_node(r, ElemTy::I64, Op::ConstInt(0));
    let c1 = f.push_node(r, ElemTy::I64, Op::ConstInt(1));

    let mut inits = vec![c0];
    for i in 0..num_state_vars {
        let v = f.push_node(r, ElemTy::I64, Op::ConstInt(i as i64 + 10));
        inits.push(v);
    }
    let out_tys = vec![ElemTy::I64; inits.len()];
    let tb = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let mut targs = Vec::with_capacity(inits.len());
    for _ in 0..inits.len() {
        targs.push(f.add_region_arg(tb, ElemTy::I64, None));
    }
    let next_i = f.push_node(tb, ElemTy::I64, Op::Add(targs[0], c1));
    let cond = f.push_node(tb, ElemTy::Bool, Op::Cmp(CmpKind::Lt, next_i, n));
    let mut results = vec![cond, next_i];
    for idx in 0..num_state_vars {
        let next_idx = (idx + 1) % num_state_vars;
        results.push(targs[1 + next_idx]);
    }
    f.set_results(tb, results);
    let theta = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Theta {
            inputs: inits,
            body: tb,
            output_tys: out_tys,
        },
    );
    f.regions[tb].kind = RegionKind::ThetaBody { theta_node: theta };
    let proj = f.push_node(
        r,
        ElemTy::I64,
        Op::Project {
            owner: theta,
            index: 1,
        },
    );
    f.set_results(r, vec![proj]);
    f.validate().expect("validate cyclic theta");
    f
}

#[test]
fn gate_gra_theta_split_20_live_vars_good_vs_sin() {
    let func = build_20_live_theta_function();
    let unsplit_ra = allocate_registers(&func, PROF);
    assert!(
        matches!(unsplit_ra, Err(DangerSignal::RegisterSpill { .. })),
        "unsplit 20-live-var Theta must fail with RegisterSpill, got {unsplit_ra:?}"
    );

    let mut split_func = func.clone();
    let plans = split_theta_boundary_live_ranges(&mut split_func, PROF);
    assert!(
        !plans.is_empty(),
        "expected Theta SplitBoundaryPlan entries"
    );
    split_func.validate().expect("split func must validate");

    let split_ra = allocate_registers(&split_func, PROF);
    assert_ne!(
        unsplit_ra.is_ok(),
        split_ra.is_ok(),
        "SIN counterfactual: unsplit vs split RA status must diverge"
    );
    let reg_map = split_ra.expect("split RA must succeed");
    assert_eq!(reg_map.hot_spills, 0, "hot_spills must remain 0");
    assert!(reg_map.spills > 0, "outer cold live values should spill");
    assert_eq!(reg_map.spills, reg_map.stack_slots.len());
    verify_reg_map_symbolic(&split_func, &reg_map).expect("sym_check must accept split RA");

    let (helper_func, helper_map, helper_plans) =
        allocate_registers_with_theta_split(&func, PROF).expect("helper split+RA");
    assert_eq!(helper_map.hot_spills, 0);
    assert!(helper_plans.iter().any(|p| p.cold_slot.is_some()));

    let mut bufs_a: Vec<Vec<i64>> = Vec::new();
    let mut bufs_b: Vec<Vec<i64>> = Vec::new();
    let eval_orig = func.eval(&[11, 5], &mut bufs_a).expect("eval orig");
    let eval_split = helper_func.eval(&[11, 5], &mut bufs_b).expect("eval split");
    assert_eq!(eval_orig, eval_split, "eval parity across Theta SplitCopy");

    let lf = select_function(&split_func, None, Some(&reg_map), PROF)
        .expect("select_function on split Theta");
    let obj = compile_x86_64_object(&lf).expect("compile_x86_64_object on split Theta");
    verify_elf64_object(&obj.elf_bytes).expect("ELF64 W^X check");
    check_lowering(&RvsdgModule::single(split_func), &obj.witness)
        .expect("TCB check_lowering on split Theta");
}

#[test]
fn gate_gra_spill_set_coalescing_and_interference_knockout() {
    let func = build_sequential_cold_spill_function();
    let reg_map = allocate_registers(&func, PROF).expect("seq cold spill RA");
    assert_eq!(reg_map.hot_spills, 0);
    assert!(
        reg_map.spills >= 6,
        "expected >= 6 cold spills, got {}",
        reg_map.spills
    );
    assert_eq!(reg_map.spills, reg_map.stack_slots.len());

    let distinct_slots: BTreeSet<u16> = reg_map.stack_slots.values().copied().collect();
    assert!(
        distinct_slots.len() < reg_map.spills,
        "SpillSet coalescing must reduce slots: coalesced {} vs naive {}",
        distinct_slots.len(),
        reg_map.spills
    );
    let naive_frame = (((reg_map.spills as u32) * 8 + 15) / 16) * 16;
    assert!(reg_map.frame_bytes <= naive_frame);

    verify_spill_sets_disjoint(&func, &reg_map.stack_slots)
        .expect("coalesced SpillSets must be disjoint");
    verify_reg_map_symbolic(&func, &reg_map).expect("sym_check must accept coalesced SpillSets");

    let lf = select_function(&func, None, Some(&reg_map), PROF).expect("select_function SpillSet");
    let obj = compile_x86_64_object(&lf).expect("compile_x86_64_object SpillSet");
    verify_elf64_object(&obj.elf_bytes).expect("ELF64 W^X check");
    check_lowering(&RvsdgModule::single(func.clone()), &obj.witness)
        .expect("TCB check_lowering SpillSet");

    // SIN: force two interfering spilled nodes in phase 0 onto slot 0.
    let mut bad_map = reg_map.clone();
    let spilled_nodes: Vec<NodeId> = bad_map.stack_slots.keys().copied().collect();
    let first = spilled_nodes[0];
    let second = spilled_nodes[1];
    bad_map.stack_slots.insert(first, 0);
    bad_map.stack_slots.insert(second, 0);
    let good_ok = verify_reg_map_symbolic(&func, &reg_map).is_ok();
    let bad_ok = verify_reg_map_symbolic(&func, &bad_map).is_ok();
    assert_ne!(
        good_ok, bad_ok,
        "interfering SpillSet merge must fail sym_check"
    );
    assert!(verify_spill_sets_disjoint(&func, &bad_map.stack_slots).is_err());
}

#[test]
fn gate_gra_3tier_cycle_break_full_gpr_permutation() {
    let full_cycle: Vec<(PhysReg, PhysReg)> = (0..14u8)
        .map(|i| (PhysReg::gpr(i), PhysReg::gpr((i + 1) % 14)))
        .collect();

    let tier1 = break_parallel_moves_3tier(0, &full_cycle, Some(PhysReg::gpr(14)), Some(0), &[])
        .expect("Tier 1 free_gpr");
    assert_eq!(tier1.tier, CycleBreakTier::FreeGpr);
    verify_cycle_break_plan(&full_cycle, &tier1).expect("Tier 1 exact permutation");

    let tier2 = break_parallel_moves_3tier(0, &full_cycle, None, Some(0), &[])
        .expect("Tier 2 stack_scratch");
    assert_eq!(tier2.tier, CycleBreakTier::StackScratch);
    verify_cycle_break_plan(&full_cycle, &tier2).expect("Tier 2 exact permutation");

    let gprs: Vec<PhysReg> = (0..14u8).map(PhysReg::gpr).collect();
    let tier3 =
        break_parallel_moves_3tier(0, &full_cycle, None, None, &gprs).expect("Tier 3 victim");
    assert_eq!(tier3.tier, CycleBreakTier::Victim);
    verify_cycle_break_plan(&full_cycle, &tier3).expect("Tier 3 exact permutation");

    let multi_cycle = vec![
        (PhysReg::gpr(0), PhysReg::gpr(1)),
        (PhysReg::gpr(1), PhysReg::gpr(0)),
        (PhysReg::gpr(2), PhysReg::gpr(3)),
        (PhysReg::gpr(3), PhysReg::gpr(4)),
        (PhysReg::gpr(4), PhysReg::gpr(2)),
        (PhysReg::gpr(5), PhysReg::gpr(0)),
        (PhysReg::gpr(6), PhysReg::gpr(9)),
    ];
    for (free, slot, expected) in [
        (Some(PhysReg::gpr(7)), Some(0), CycleBreakTier::FreeGpr),
        (None, Some(0), CycleBreakTier::StackScratch),
        (None, None, CycleBreakTier::Victim),
    ] {
        let plan =
            break_parallel_moves_3tier(1, &multi_cycle, free, slot, &gprs).expect("multi-cycle");
        assert_eq!(plan.tier, expected);
        verify_cycle_break_plan(&multi_cycle, &plan).expect("multi-cycle exactness");
        if expected == CycleBreakTier::Victim {
            let mut clobber_plan = plan.clone();
            clobber_plan
                .steps
                .push(zero::opt::chordal_ra::CycleMoveStep::Reg(ParallelMove {
                    dst: PhysReg::gpr(10),
                    src: PhysReg::gpr(0),
                }));
            assert!(verify_cycle_break_plan(&multi_cycle, &clobber_plan).is_err());
        }
    }

    let full_theta = build_cyclic_theta_function(11);
    let (reg_map, plans) =
        allocate_registers_with_plans(&full_theta, PROF).expect("14-GPR cyclic Theta must pass");
    assert_eq!(reg_map.hot_spills, 0);
    assert!(
        !plans.is_empty(),
        "14-GPR cyclic Theta must produce CycleBreakPlan"
    );
    verify_reg_map_symbolic_with_plans(&full_theta, &reg_map, &plans)
        .expect("sym_check must accept 14-GPR 3-tier cycle plan");
}

#[test]
fn gate_gra_sym_check_corrupted_parallel_move_and_lattice_knockout() {
    assert_eq!(SymVal::Node(1).join(SymVal::Node(1)), SymVal::Node(1));
    assert_eq!(SymVal::Node(1).join(SymVal::Node(2)), SymVal::Conflicted);
    assert_eq!(SymVal::Unknown.join(SymVal::Node(1)), SymVal::Unknown);
    assert_eq!(SymVal::Conflicted.join(SymVal::Node(1)), SymVal::Conflicted);

    let func = build_cyclic_theta_function(4);
    let reg_map = allocate_registers(&func, PROF).expect("4-var cyclic Theta");
    verify_reg_map_symbolic(&func, &reg_map).expect("valid cyclic RegMap must pass");

    let mut bad_map = reg_map.clone();
    let (&theta_rid, moves) = bad_map
        .loop_back_edges
        .iter()
        .find(|(_, ms)| !ms.is_empty())
        .expect("non-empty Theta back-edge moves");
    let mut corrupted = moves.clone();
    corrupted[0] = ParallelMove {
        dst: corrupted[0].dst,
        src: corrupted[0].dst,
    };
    bad_map.loop_back_edges.insert(theta_rid, corrupted);

    assert_ne!(
        verify_reg_map_symbolic(&func, &reg_map).is_ok(),
        verify_reg_map_symbolic(&func, &bad_map).is_ok(),
        "corrupted ParallelMove must be rejected by sym_check"
    );
}
