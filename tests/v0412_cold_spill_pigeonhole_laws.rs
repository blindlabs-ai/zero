#![forbid(unsafe_code)]

//! V0.4.12 Cone W12_C cold-spill, demand-rematerialization, `SpillSet` coalescing,
//! Cross-Cone Invariant I1 scratch isolation, and Lean pigeonhole spec laws.

#[path = "common/exec.rs"]
mod exec;
#[path = "common/read_u64.rs"]
mod read_u64_mod;
#[path = "common/rng.rs"]
mod rng;
#[path = "common/workspace.rs"]
mod workspace;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;

use exec::run_live_elf_exec;
use read_u64_mod::read_u64;
use rng::splitmix64;
use zero::asm::{
    ExecSpec, compile_x86_64_exec, compile_x86_64_object, select_function, verify_elf64_object,
};
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, CmpKind, DangerSignal, ElemTy, Function, NodeId,
    ObligationKind, Op, PhysReg, RegClass, RegionId, RegionKind, RvsdgModule, ValueDomain,
    ZeroStubOracle,
};
use zero::opt::chordal_ra::verify_spill_sets_disjoint;
use zero::opt::{allocate_registers, prove_and_optimize};
use zero::tcb::{sha256_hex, verify_all};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
const ZERO_PIGEONHOLE_SPEC_SHA256: &str =
    "c2c40a1eb435dcd65ad246208cb121769ff6b930c148d7afed9baeacc5e45126";

fn make_exec_spec(bufs: Vec<Vec<u8>>, args: Vec<i64>) -> ExecSpec {
    ExecSpec {
        buf_inputs: bufs,
        scalar_args: args,
        ..ExecSpec::default()
    }
}

fn add_u64_ro_buf(f: &mut Function, name: &str, static_len: usize) -> u8 {
    let id = f.add_buf(BufDecl {
        id: 0,
        name: name.to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::U64,
        lanes: 0,
        static_len: Some(static_len),
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    });
    f.add_param(name, ElemTy::Ptr, ValueDomain::top());
    if let Some(p) = f.params.last_mut() {
        p.buf = Some(id);
    }
    id
}

fn push_bounds_guard(f: &mut Function, reg: RegionId, buf: u8, max_idx: i64) -> NodeId {
    let mem0 = f.push_node(reg, ElemTy::MemToken, Op::MemInit);
    let len_n = f.push_node(reg, ElemTy::U64, Op::SliceLen(buf));
    let idx_max = f.push_node(reg, ElemTy::U64, Op::ConstInt(max_idx));
    let in_b = f.push_node(reg, ElemTy::Bool, Op::Cmp(CmpKind::Ult, idx_max, len_n));
    f.push_node(
        reg,
        ElemTy::MemToken,
        Op::SafetyAssert {
            mem: mem0,
            cond: in_b,
            kind: ObligationKind::BufferBounds { buf, k: 0 },
        },
    )
}

fn build_remat_pressure_kernel(with_remat: bool) -> Function {
    let name = if with_remat {
        "w12c_carry_mask_with_remat"
    } else {
        "w12c_carry_mask_no_remat"
    };
    let mut f = Function::new(name);
    f.return_tys = vec![ElemTy::U64];
    let buf = add_u64_ro_buf(&mut f, "xs", 32);
    let salt_p = f.add_param("salt", ElemTy::U64, ValueDomain::top());
    let zero_p = if with_remat {
        None
    } else {
        Some(f.add_param("zero_p", ElemTy::U64, ValueDomain::top()))
    };

    let r = f.root_region;
    let mem1 = push_bounds_guard(&mut f, r, buf, 16);

    // 6 carry/offset/mask chains used both before and after the high-pressure load block.
    let mut mask_vals = Vec::with_capacity(6);
    for j in 0..6i64 {
        let ca = f.push_node(r, ElemTy::U64, Op::ConstInt(0x1000 + j * 131));
        let cb = f.push_node(r, ElemTy::U64, Op::ConstInt(0x00FF_u64 as i64 + j * 17));
        let cm = f.push_node(r, ElemTy::U64, Op::ConstInt(0x5A5A_0000 + j * 41));
        let base_a = match zero_p {
            None => ca,
            Some(zp) => f.push_node(r, ElemTy::U64, Op::Add(zp, ca)),
        };
        let carry_off = f.push_node(r, ElemTy::U64, Op::Add(base_a, cb));
        mask_vals.push(f.push_node(r, ElemTy::U64, Op::BitXor(carry_off, cm)));
    }

    let mut pre_tag = mask_vals[0];
    for &mv in &mask_vals[1..] {
        pre_tag = f.push_node(r, ElemTy::U64, Op::Add(pre_tag, mv));
    }

    // 11 non-rematerializable live values (loads mixed with runtime salt_p).
    let mut live_vals = Vec::with_capacity(11);
    for i in 0..11i64 {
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
        let k = f.push_node(r, ElemTy::U64, Op::ConstInt(i * 29 + 7));
        let mixed = f.push_node(r, ElemTy::U64, Op::Add(ld, k));
        live_vals.push(f.push_node(r, ElemTy::U64, Op::BitXor(mixed, salt_p)));
    }

    let mut acc = f.push_node(r, ElemTy::U64, Op::BitXor(live_vals[0], pre_tag));
    for &lv in &live_vals[1..] {
        acc = f.push_node(r, ElemTy::U64, Op::Add(acc, lv));
    }
    let p01 = f.push_node(r, ElemTy::U64, Op::BitXor(mask_vals[0], mask_vals[1]));
    let p23 = f.push_node(r, ElemTy::U64, Op::BitXor(mask_vals[2], mask_vals[3]));
    let p45 = f.push_node(r, ElemTy::U64, Op::BitXor(mask_vals[4], mask_vals[5]));
    let p0123 = f.push_node(r, ElemTy::U64, Op::Add(p01, p23));
    let post_tag = f.push_node(r, ElemTy::U64, Op::Add(p0123, p45));
    acc = f.push_node(r, ElemTy::U64, Op::BitXor(acc, post_tag));
    f.set_results(r, vec![acc]);
    f.validate().expect("validate remat pressure kernel");
    f
}

fn verify_and_run_parity(
    orig: &Function,
    opt_func: &Function,
    pre_witness: &zero::ir::SafetyWitness,
    post_witness: &zero::ir::SafetyWitness,
    trace: &zero::ir::RewriteTrace,
    reg_map: &zero::ir::RegMap,
    tag: &str,
    seeds: &[u64],
    extra_zero_arg: bool,
) -> Vec<u64> {
    let lf = select_function(opt_func, Some(post_witness), Some(reg_map), PROF)
        .expect("select_function");
    let obj = compile_x86_64_object(&lf).expect("compile_x86_64_object");
    verify_elf64_object(&obj.elf_bytes).expect("verify_elf64_object");
    verify_all(
        &RvsdgModule::single(orig.clone()),
        &RvsdgModule::single(opt_func.clone()),
        pre_witness,
        trace,
        &obj.witness,
    )
    .expect("tcb::verify_all");

    let mut outs = Vec::with_capacity(seeds.len());
    for (idx, &seed_init) in seeds.iter().enumerate() {
        let mut s = seed_init;
        let mut buf_i64 = Vec::with_capacity(32);
        let mut buf_bytes = Vec::with_capacity(32 * 8);
        for _ in 0..32 {
            let v = (splitmix64(&mut s) & 0x0FFF_FFFF) as i64;
            buf_i64.push(v);
            buf_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let salt = (splitmix64(&mut s) & 0xFFFF_FFFF) as i64;
        let mut args = vec![salt];
        if extra_zero_arg {
            args.push(0);
        }
        let ev = orig
            .eval_with_host(
                &args,
                std::slice::from_mut(&mut buf_i64),
                &mut ZeroStubOracle,
            )
            .expect("eval_with_host")[0] as u64;
        let exec = compile_x86_64_exec(&lf, &make_exec_spec(vec![buf_bytes], args))
            .expect("compile_x86_64_exec");
        let got = read_u64(&run_live_elf_exec(&format!("{tag}_{idx}"), &exec.elf_bytes));
        assert_eq!(got, ev, "live ELF parity mismatch at {tag}_{idx}");
        outs.push(got);
    }
    outs
}

#[test]
fn law_a_remat_carry_offset_mask_knockout_and_native_parity() {
    let fn_remat = build_remat_pressure_kernel(true);
    let fn_no_remat = build_remat_pressure_kernel(false);

    let ra_remat = allocate_registers(&fn_remat, PROF).expect("remat RA must succeed");
    let ra_no_remat = allocate_registers(&fn_no_remat, PROF).expect("no-remat RA must succeed");
    assert_eq!(ra_remat.hot_spills, 0);
    assert_eq!(ra_no_remat.hot_spills, 0);
    assert!(
        ra_remat.spills < ra_no_remat.spills,
        "expected remat spills ({}) < no-remat spills ({})",
        ra_remat.spills,
        ra_no_remat.spills
    );
    assert_ne!(ra_remat.spills, ra_no_remat.spills);

    let opt_remat = prove_and_optimize(&fn_remat, PROF).expect("prove_and_optimize remat");
    let opt_no_remat = prove_and_optimize(&fn_no_remat, PROF).expect("prove_and_optimize no_remat");
    assert!(
        opt_remat.reg_map.spills < opt_no_remat.reg_map.spills,
        "expected optimized remat spills ({}) < no-remat spills ({})",
        opt_remat.reg_map.spills,
        opt_no_remat.reg_map.spills
    );
    assert_ne!(opt_remat.reg_map.spills, opt_no_remat.reg_map.spills);

    let seeds = [0x1111_2222_3333_4444_u64, 0xDEAD_BEEF_CAFE_BABE_u64];
    let outs_remat = verify_and_run_parity(
        &fn_remat,
        &opt_remat.optimized.func,
        &opt_remat.pre_fixpoint.witness,
        &opt_remat.post_fixpoint.witness,
        &opt_remat.trace,
        &opt_remat.reg_map,
        "w12c_law_a_remat",
        &seeds,
        false,
    );
    let outs_no_remat = verify_and_run_parity(
        &fn_no_remat,
        &opt_no_remat.optimized.func,
        &opt_no_remat.pre_fixpoint.witness,
        &opt_no_remat.post_fixpoint.witness,
        &opt_no_remat.trace,
        &opt_no_remat.reg_map,
        "w12c_law_a_no_remat",
        &seeds,
        true,
    );
    assert_eq!(outs_remat, outs_no_remat);
    assert_ne!(outs_remat[0], outs_remat[1]);
}

fn build_gamma_branch_spill_coalesce_kernel() -> Function {
    let mut f = Function::new("w12c_gamma_spill_coalesce");
    f.return_tys = vec![ElemTy::U64];
    let buf = add_u64_ro_buf(&mut f, "xs", 40);
    let sel = f.add_param("sel", ElemTy::U64, ValueDomain::top());
    let r = f.root_region;
    let mem1 = push_bounds_guard(&mut f, r, buf, 33);
    let c0 = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
    let pred = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Eq, sel, c0));

    let mut build_branch = |branch_idx: usize, base_idx: i64, mult: i64| -> RegionId {
        let br = f.new_region(
            r,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx,
            },
        );
        let br_sel = f.add_region_arg(br, ElemTy::U64, None);
        let br_mem = f.add_region_arg(br, ElemTy::MemToken, None);
        let mut vals = Vec::with_capacity(15);
        for i in 0..15i64 {
            let idx = f.push_node(br, ElemTy::U64, Op::ConstInt(base_idx + i));
            let ld = f.push_node(
                br,
                ElemTy::U64,
                Op::Load {
                    mem: br_mem,
                    buf,
                    idx,
                },
            );
            let k = f.push_node(br, ElemTy::U64, Op::ConstInt((i + 1) * mult));
            let scaled = f.push_node(br, ElemTy::U64, Op::Add(ld, k));
            vals.push(f.push_node(br, ElemTy::U64, Op::BitXor(scaled, br_sel)));
        }
        let mut acc = vals[0];
        for &v in &vals[1..] {
            acc = f.push_node(br, ElemTy::U64, Op::Add(acc, v));
        }
        f.set_results(br, vec![acc]);
        br
    };

    let br0 = build_branch(0, 0, 13);
    let br1 = build_branch(1, 16, 37);
    let gamma = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Gamma {
            pred,
            inputs: vec![sel, mem1],
            branches: vec![br0, br1],
            output_tys: vec![ElemTy::U64],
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
        ElemTy::U64,
        Op::Project {
            owner: gamma,
            index: 0,
        },
    );
    f.set_results(r, vec![g_out]);
    f.validate().expect("validate gamma spill coalesce");
    f
}

#[test]
fn law_b_spill_set_gamma_coalescing_and_disjoint_tcb_knockout() {
    let func = build_gamma_branch_spill_coalesce_kernel();
    let opt = prove_and_optimize(&func, PROF).expect("prove_and_optimize gamma coalesce");
    assert_eq!(opt.reg_map.hot_spills, 0);

    let slots_naive = opt.reg_map.stack_slots.len();
    let unique_slots: BTreeSet<u16> = opt.reg_map.stack_slots.values().copied().collect();
    let slots_coalesced = unique_slots.len();
    assert!(
        slots_naive >= 4 && slots_coalesced > 0 && slots_coalesced < slots_naive,
        "expected Gamma SpillSet coalescing: slots_coalesced={slots_coalesced} < slots_naive={slots_naive}"
    );
    assert_ne!(slots_coalesced, slots_naive);

    let ok_disjoint = verify_spill_sets_disjoint(&opt.optimized.func, &opt.reg_map.stack_slots);
    assert!(
        ok_disjoint.is_ok(),
        "coalesced SpillSet must be disjoint: {ok_disjoint:?}"
    );

    // Negative counterfactual: force two interfering loads in the same branch onto slot 0.
    let br0_id = opt
        .optimized
        .func
        .regions
        .iter()
        .find(|reg| matches!(reg.kind, RegionKind::GammaBranch { branch_idx: 0, .. }))
        .expect("br0 region")
        .id;
    let br0_spilled: Vec<NodeId> = opt
        .reg_map
        .stack_slots
        .keys()
        .copied()
        .filter(|&nid| opt.optimized.func.nodes[nid].region == br0_id)
        .collect();
    assert!(
        br0_spilled.len() >= 2,
        "expected >= 2 spilled nodes in br0, got {}",
        br0_spilled.len()
    );
    let mut bad_slots: BTreeMap<NodeId, u16> = BTreeMap::new();
    bad_slots.insert(br0_spilled[0], 0);
    bad_slots.insert(br0_spilled[1], 0);
    let bad_disjoint = verify_spill_sets_disjoint(&opt.optimized.func, &bad_slots);
    assert_ne!(ok_disjoint.is_ok(), bad_disjoint.is_ok());
    assert!(matches!(
        bad_disjoint,
        Err(DangerSignal::TcbRefinementFailure { .. })
    ));

    let lf = select_function(
        &opt.optimized.func,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        PROF,
    )
    .expect("select_function");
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

    let mut s = 0xCAFE_BABE_1234_5678_u64;
    let mut buf_i64 = Vec::with_capacity(40);
    let mut buf_bytes = Vec::with_capacity(40 * 8);
    for _ in 0..40 {
        let v = (splitmix64(&mut s) & 0x0FFF_FFFF) as i64;
        buf_i64.push(v);
        buf_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut branch_outs = Vec::new();
    for sel in [0i64, 1i64] {
        let ev = func
            .eval_with_host(
                &[sel],
                std::slice::from_mut(&mut buf_i64),
                &mut ZeroStubOracle,
            )
            .expect("eval_with_host")[0] as u64;
        let exec = compile_x86_64_exec(&lf, &make_exec_spec(vec![buf_bytes.clone()], vec![sel]))
            .expect("compile_x86_64_exec");
        let got = read_u64(&run_live_elf_exec(
            &format!("w12c_law_b_sel_{sel}"),
            &exec.elf_bytes,
        ));
        assert_eq!(got, ev);
        branch_outs.push(got);
    }
    assert_ne!(branch_outs[0], branch_outs[1]);
}

fn build_cold_i1_kernel(gamma_only: bool, live_count: usize) -> Function {
    let mut f = Function::new(format!("w12c_i1_g{gamma_only}_n{live_count}"));
    f.return_tys = vec![ElemTy::U64];
    let buf = add_u64_ro_buf(&mut f, "xs", 32);
    let seed_p = f.add_param("seed_p", ElemTy::U64, ValueDomain::top());
    let r = f.root_region;
    let mem1 = push_bounds_guard(&mut f, r, buf, 24);

    let push_clique = |func: &mut Function, reg: RegionId, mem: NodeId, mix: NodeId| -> NodeId {
        let mut vals = Vec::with_capacity(live_count);
        for i in 0..live_count {
            let idx = func.push_node(reg, ElemTy::U64, Op::ConstInt(i as i64));
            let ld = func.push_node(reg, ElemTy::U64, Op::Load { mem, buf, idx });
            let k = func.push_node(reg, ElemTy::U64, Op::ConstInt((i as i64) * 19 + 5));
            let add_k = func.push_node(reg, ElemTy::U64, Op::Add(ld, k));
            vals.push(func.push_node(reg, ElemTy::U64, Op::BitXor(add_k, mix)));
        }
        let mut acc = vals[0];
        for &v in &vals[1..] {
            acc = func.push_node(reg, ElemTy::U64, Op::Add(acc, v));
        }
        acc
    };

    if gamma_only {
        // Exactly 1 GPR input and 1 GPR output so has_gamma_gpr_cycle_risk == false
        // and popped_scratch_gpr == false at entry to cold spilling.
        let c0 = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
        let pred = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Eq, seed_p, c0));

        let br0 = f.new_region(
            r,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 0,
            },
        );
        let b0_s = f.add_region_arg(br0, ElemTy::U64, None);
        let b0_m = f.add_region_arg(br0, ElemTy::MemToken, None);
        let b0_res = push_clique(&mut f, br0, b0_m, b0_s);
        f.set_results(br0, vec![b0_res]);

        let br1 = f.new_region(
            r,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 1,
            },
        );
        let b1_s = f.add_region_arg(br1, ElemTy::U64, None);
        let _b1_m = f.add_region_arg(br1, ElemTy::MemToken, None);
        let k9 = f.push_node(br1, ElemTy::U64, Op::ConstInt(9));
        let b1_res = f.push_node(br1, ElemTy::U64, Op::Add(b1_s, k9));
        f.set_results(br1, vec![b1_res]);

        let gamma = f.push_node(
            r,
            ElemTy::MemToken,
            Op::Gamma {
                pred,
                inputs: vec![seed_p, mem1],
                branches: vec![br0, br1],
                output_tys: vec![ElemTy::U64],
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
        let out = f.push_node(
            r,
            ElemTy::U64,
            Op::Project {
                owner: gamma,
                index: 0,
            },
        );
        f.set_results(r, vec![out]);
    } else {
        let out = push_clique(&mut f, r, mem1, seed_p);
        f.set_results(r, vec![out]);
    }
    f.validate().expect("validate cold i1 kernel");
    f
}

fn used_gpr_set(rm: &zero::ir::RegMap) -> BTreeSet<PhysReg> {
    let mut set: BTreeSet<PhysReg> = rm
        .assignments
        .values()
        .copied()
        .filter(|r| r.class == RegClass::Gpr)
        .collect();
    for r in rm.all_buf_regs() {
        if r.class == RegClass::Gpr {
            set.insert(r);
        }
    }
    set
}

#[test]
fn law_c_cross_cone_invariant_i1_pops_two_fresh_scratches_without_aliasing() {
    let max_gprs = PROF.budget().max_gprs;
    for gamma_only in [false, true] {
        let fn_fit = build_cold_i1_kernel(gamma_only, 12);
        let fn_spill = build_cold_i1_kernel(gamma_only, 15);

        let opt_fit = prove_and_optimize(&fn_fit, PROF).expect("12-GPR fit must optimize");
        let opt_spill = prove_and_optimize(&fn_spill, PROF).expect("15-GPR spill must optimize");

        assert_eq!(opt_fit.reg_map.spills, 0);
        assert_eq!(opt_fit.reg_map.hot_spills, 0);
        assert!(opt_spill.reg_map.spills > 0);
        assert_eq!(opt_spill.reg_map.hot_spills, 0);
        assert_ne!(opt_fit.reg_map.spills, opt_spill.reg_map.spills);

        let s0 = opt_spill
            .reg_map
            .scratch_gpr
            .expect("cold spill with popped_scratch_gpr == false must reserve scratch s0");
        assert!(
            !opt_spill.reg_map.assignments.values().any(|&r| r == s0),
            "scratch_gpr {s0:?} aliased assigned GPR"
        );
        assert!(
            !opt_spill.reg_map.all_buf_regs().any(|r| r == s0),
            "scratch_gpr {s0:?} aliased buf GPR"
        );

        let gprs_fit = used_gpr_set(&opt_fit.reg_map);
        let gprs_spill = used_gpr_set(&opt_spill.reg_map);
        assert!(
            gprs_spill.len() <= max_gprs - 2,
            "popped 2 scratches must leave <= {} alloc+buf GPRs, got {}",
            max_gprs - 2,
            gprs_spill.len()
        );
        assert!(
            gprs_fit.len() > gprs_spill.len(),
            "12-GPR fit ({}) should exceed 2-scratch-reserved ceiling ({})",
            gprs_fit.len(),
            gprs_spill.len()
        );
        assert_ne!(gprs_fit.len(), gprs_spill.len());

        let seeds = [0x0_u64, 0x7777_8888_9999_AAAA_u64];
        let mut outs = Vec::with_capacity(seeds.len());
        let lf = select_function(
            &opt_spill.optimized.func,
            Some(&opt_spill.post_fixpoint.witness),
            Some(&opt_spill.reg_map),
            PROF,
        )
        .expect("select_function");
        let obj = compile_x86_64_object(&lf).expect("compile_x86_64_object");
        verify_elf64_object(&obj.elf_bytes).expect("verify_elf64_object");
        verify_all(
            &RvsdgModule::single(fn_spill.clone()),
            &RvsdgModule::single(opt_spill.optimized.func.clone()),
            &opt_spill.pre_fixpoint.witness,
            &opt_spill.trace,
            &obj.witness,
        )
        .expect("tcb::verify_all");

        for (idx, &seed_val) in seeds.iter().enumerate() {
            let mut s = 0x1357_2468_ABCD_EF01_u64 ^ seed_val;
            let mut buf_i64 = Vec::with_capacity(32);
            let mut buf_bytes = Vec::with_capacity(32 * 8);
            for _ in 0..32 {
                let v = (splitmix64(&mut s) & 0x0FFF_FFFF) as i64;
                buf_i64.push(v);
                buf_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let arg = seed_val as i64;
            let ev = fn_spill
                .eval_with_host(
                    &[arg],
                    std::slice::from_mut(&mut buf_i64),
                    &mut ZeroStubOracle,
                )
                .expect("eval_with_host")[0] as u64;
            let exec = compile_x86_64_exec(&lf, &make_exec_spec(vec![buf_bytes], vec![arg]))
                .expect("compile_x86_64_exec");
            let got = read_u64(&run_live_elf_exec(
                &format!("w12c_law_c_g{gamma_only}_{idx}"),
                &exec.elf_bytes,
            ));
            assert_eq!(got, ev);
            outs.push(got);
        }
        assert_ne!(outs[0], outs[1]);
    }
}

fn strip_lean_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(bytes.len());
    let mut i = 0usize;
    let mut block_depth = 0usize;
    let mut in_line_comment = false;
    let mut in_string = false;

    while i < bytes.len() {
        let b = bytes[i];
        if in_line_comment {
            if b == b'\n' {
                in_line_comment = false;
                out.push('\n');
            }
            i += 1;
            continue;
        }
        if block_depth > 0 {
            if i + 1 < bytes.len() && b == b'/' && bytes[i + 1] == b'-' {
                block_depth += 1;
                i += 2;
                continue;
            }
            if i + 1 < bytes.len() && b == b'-' && bytes[i + 1] == b'/' {
                block_depth -= 1;
                i += 2;
                continue;
            }
            if b == b'\n' {
                out.push('\n');
            }
            i += 1;
            continue;
        }
        if in_string {
            out.push(b as char);
            if b == b'\\' && i + 1 < bytes.len() {
                out.push(bytes[i + 1] as char);
                i += 2;
                continue;
            }
            if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_string = true;
            out.push('"');
            i += 1;
            continue;
        }
        if i + 1 < bytes.len() && b == b'/' && bytes[i + 1] == b'-' {
            block_depth = 1;
            i += 2;
            continue;
        }
        if i + 1 < bytes.len() && b == b'-' && bytes[i + 1] == b'-' {
            in_line_comment = true;
            i += 2;
            continue;
        }
        out.push(b as char);
        i += 1;
    }
    out
}

fn find_banned_lean_token(stripped: &str) -> Option<&'static str> {
    let banned = [
        "sorry",
        "sorryAx",
        "axiom",
        "admit",
        "native_decide",
        "ofReduceBool",
        "ofReduceNat",
    ];
    for tok in banned {
        if stripped.contains(tok) {
            return Some(tok);
        }
    }
    None
}

#[test]
fn law_d_lean_pigeonhole_spec_sha256_and_comment_stripped_token_scan() {
    let path = workspace::workspace_root()
        .join("lean")
        .join("ZeroPigeonholeSpillSpec.lean");
    let bytes = fs::read(&path).expect("read lean/ZeroPigeonholeSpillSpec.lean");
    assert!(
        bytes.iter().all(|b| b.is_ascii()),
        "ZeroPigeonholeSpillSpec.lean must remain pure 7-bit ASCII"
    );

    let digest = sha256_hex(&bytes);
    assert_eq!(digest, ZERO_PIGEONHOLE_SPEC_SHA256);

    // Counterfactual: 1-byte tamper must break the SHA-256 lock.
    let mut tampered = bytes.clone();
    tampered[0] ^= 0x01;
    assert_ne!(sha256_hex(&tampered), ZERO_PIGEONHOLE_SPEC_SHA256);

    let raw = std::str::from_utf8(&bytes).expect("utf8 ZeroPigeonholeSpillSpec.lean");
    assert!(
        raw.contains("sorry") && raw.contains("axiom"),
        "expected header comment documentation of banned tokens"
    );

    let stripped = strip_lean_comments(raw);
    assert_eq!(find_banned_lean_token(&stripped), None);

    // Counterfactual: an un-commented banned token must be caught immediately.
    let injected = format!("{stripped}\ntheorem bogus_bypass : True := by sorry\n");
    let injected_hit = find_banned_lean_token(&strip_lean_comments(&injected));
    assert_ne!(injected_hit, None);
    assert_eq!(injected_hit, Some("sorry"));

    let required_decls = [
        "theorem fin_inj_le",
        "theorem pigeonhole_spill_lower_bound_sound",
        "theorem gpr14_clique15_requires_spill",
        "theorem zero_spill_15_into_14_knockout",
        "theorem zero_spill_schedule_15_14_knockout",
        "theorem remat_reduced_zero_spill_achievable",
        "theorem non_minimal_above_remat_clique_knockout",
        "theorem spill_set_disjoint_coalesce_sound",
        "theorem spill_set_interfering_coalesce_knockout",
    ];
    for decl in required_decls {
        assert!(
            stripped.contains(decl),
            "ZeroPigeonholeSpillSpec.lean missing required declaration '{decl}'"
        );
    }
}
