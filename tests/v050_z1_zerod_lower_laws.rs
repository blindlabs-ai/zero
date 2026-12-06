#![forbid(unsafe_code)]

#[path = "common/exec.rs"]
mod exec;
#[path = "common/read_u64.rs"]
mod read_u64_mod;
#[path = "common/rng.rs"]
mod rng;

use std::time::Instant;

use exec::run_live_elf_exec;
use read_u64_mod::read_u64;
use rng::splitmix64;
use zero::asm::{
    ExecSpec, compile_x86_64_exec, compile_x86_64_object, select_function, verify_elf64_object,
};
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, CmpKind, ElemTy, Function, ObligationKind, Op, ReducedState,
    RegionInvariant, RegionKind, RewriteTrace, RvsdgModule, SafetyWitness, ValueDomain,
    ZeroStubOracle,
};
use zero::opt::fixpoint::audit_fast::prove_audit_fast;
use zero::opt::{allocate_registers, prove_and_optimize, verify_function};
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

fn build_k_gamma_chain_fn(name: &str, num_gammas: usize) -> Function {
    let mut f = Function::new(name);
    f.return_tys = vec![ElemTy::U64];
    let buf = f.add_buf(BufDecl {
        id: 0,
        name: "data".to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::U64,
        lanes: 0,
        static_len: Some(8),
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    });
    let x = f.add_param("x", ElemTy::U64, ValueDomain::range(1, 10_000));
    let y = f.add_param("y", ElemTy::U64, ValueDomain::range(1, 10_000));
    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let len_n = f.push_node(r, ElemTy::U64, Op::SliceLen(buf));
    let idx0 = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
    let in_b = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Ult, idx0, len_n));
    let mem1 = f.push_node(
        r,
        ElemTy::MemToken,
        Op::SafetyAssert {
            mem: mem0,
            cond: in_b,
            kind: ObligationKind::BufferBounds { buf, k: 0 },
        },
    );
    let mut acc = x;
    let mut cur_mem = mem1;
    let c3 = f.push_node(r, ElemTy::U64, Op::ConstInt(3));
    for step in 0..num_gammas {
        let br0 = f.new_region(
            r,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 0,
            },
        );
        let a0 = f.add_region_arg(br0, ElemTy::U64, None);
        let y0 = f.add_region_arg(br0, ElemTy::U64, None);
        let m0 = f.add_region_arg(br0, ElemTy::MemToken, None);
        let l0 = f.add_region_arg(br0, ElemTy::U64, None);
        let i0 = f.push_node(br0, ElemTy::U64, Op::ConstInt(0));
        let bc0 = f.push_node(br0, ElemTy::U64, Op::BoundsCheck { idx: i0, len: l0 });
        let ld0 = f.push_node(
            br0,
            ElemTy::U64,
            Op::Load {
                mem: m0,
                buf,
                idx: bc0,
            },
        );
        let k0 = f.push_node(
            br0,
            ElemTy::U64,
            Op::ConstInt(((step * 13 + 5) & 0xff) as i64),
        );
        let t0 = f.push_node(br0, ElemTy::U64, Op::BitXor(a0, k0));
        let s0 = f.push_node(br0, ElemTy::U64, Op::Add(t0, ld0));
        let r0 = f.push_node(br0, ElemTy::U64, Op::Add(s0, y0));
        f.set_results(br0, vec![r0, m0]);

        let br1 = f.new_region(
            r,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 1,
            },
        );
        let a1 = f.add_region_arg(br1, ElemTy::U64, None);
        let _y1 = f.add_region_arg(br1, ElemTy::U64, None);
        let m1 = f.add_region_arg(br1, ElemTy::MemToken, None);
        let _l1 = f.add_region_arg(br1, ElemTy::U64, None);
        let k1 = f.push_node(
            br1,
            ElemTy::U64,
            Op::ConstInt(((step * 17 + 9) & 0xff) as i64),
        );
        let r1 = f.push_node(br1, ElemTy::U64, Op::Add(a1, k1));
        f.set_results(br1, vec![r1, m1]);

        let masked = f.push_node(r, ElemTy::U64, Op::BitAnd(acc, c3));
        let zero = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
        let pred = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Eq, masked, zero));
        let gamma = f.push_node(
            r,
            ElemTy::MemToken,
            Op::Gamma {
                pred,
                inputs: vec![acc, y, cur_mem, len_n],
                branches: vec![br0, br1],
                output_tys: vec![ElemTy::U64, ElemTy::MemToken],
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
        acc = f.push_node(
            r,
            ElemTy::U64,
            Op::Project {
                owner: gamma,
                index: 0,
            },
        );
        cur_mem = f.push_node(
            r,
            ElemTy::MemToken,
            Op::Project {
                owner: gamma,
                index: 1,
            },
        );
    }
    f.set_results(r, vec![acc]);
    f.validate().expect("validate k-gamma chain");
    f
}

fn build_nested_gamma_fn(arms: usize) -> Function {
    let mut gf = Function::new("g900");
    gf.return_tys = vec![ElemTy::I64];
    let tag = gf.add_param("tag", ElemTy::I64, ValueDomain::top());
    let base = gf.add_param("base", ElemTy::I64, ValueDomain::top());
    let root = gf.root_region;
    let mut cur_reg = root;
    let mut cur_tag = tag;
    let mut cur_base = base;
    for arm in 0..arms {
        let k_arm = gf.push_node(cur_reg, ElemTy::I64, Op::ConstInt(arm as i64));
        let pred = gf.push_node(cur_reg, ElemTy::Bool, Op::Cmp(CmpKind::Eq, cur_tag, k_arm));
        let else_br = gf.new_region(
            cur_reg,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 0,
            },
        );
        let e_tag = gf.add_region_arg(else_br, ElemTy::I64, None);
        let e_base = gf.add_region_arg(else_br, ElemTy::I64, None);
        let then_br = gf.new_region(
            cur_reg,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 1,
            },
        );
        let _t_tag = gf.add_region_arg(then_br, ElemTy::I64, None);
        let t_base = gf.add_region_arg(then_br, ElemTy::I64, None);
        let c_val = gf.push_node(then_br, ElemTy::I64, Op::ConstInt((arm as i64) * 131 + 7));
        let t_res = gf.push_node(then_br, ElemTy::I64, Op::Add(t_base, c_val));
        gf.set_results(then_br, vec![t_res]);
        let g = gf.push_node(
            cur_reg,
            ElemTy::I64,
            Op::Gamma {
                pred,
                inputs: vec![cur_tag, cur_base],
                branches: vec![else_br, then_br],
                output_tys: vec![ElemTy::I64],
            },
        );
        gf.regions[else_br].kind = RegionKind::GammaBranch {
            gamma_node: g,
            branch_idx: 0,
        };
        gf.regions[then_br].kind = RegionKind::GammaBranch {
            gamma_node: g,
            branch_idx: 1,
        };
        let proj = gf.push_node(cur_reg, ElemTy::I64, Op::Project { owner: g, index: 0 });
        gf.set_results(cur_reg, vec![proj]);
        cur_reg = else_br;
        cur_tag = e_tag;
        cur_base = e_base;
    }
    let fallback = gf.push_node(cur_reg, ElemTy::I64, Op::ConstInt(0x1234_5678));
    let e_res = gf.push_node(cur_reg, ElemTy::I64, Op::BitXor(cur_base, fallback));
    gf.set_results(cur_reg, vec![e_res]);
    gf.validate().expect("validate nested gamma");
    gf
}

#[test]
fn law1_30_and_200_region_sub_10ms_cliff_drop_tcb_and_parity() {
    let mut cliff_counts = Vec::new();
    for (label, num_gammas) in [("30reg", 16usize), ("200reg", 104usize)] {
        let f = build_k_gamma_chain_fn(label, num_gammas);
        assert!(
            (label == "30reg" && f.regions.len() >= 30)
                || (label == "200reg" && f.regions.len() >= 200)
        );
        let opt = prove_audit_fast(&f, PROF).expect("prove_audit_fast");
        assert_eq!(opt.reg_map.hot_spills, 0);
        let t1 = Instant::now();
        let lf = select_function(
            &opt.optimized.func,
            Some(&opt.post_fixpoint.witness),
            Some(&opt.reg_map),
            PROF,
        )
        .expect("select_function with zerod");
        let obj = compile_x86_64_object(&lf).expect("compile_x86_64_object");
        verify_elf64_object(&obj.elf_bytes).expect("verify_elf64_object");
        let lower_elapsed_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let budget_ms = if cfg!(debug_assertions) { 250.0 } else { 10.0 };
        assert!(
            lower_elapsed_ms < budget_ms,
            "{label} lowering+compile took {lower_elapsed_ms:.2}ms >= {budget_ms}ms"
        );

        verify_all(
            &RvsdgModule::single(f.clone()),
            &RvsdgModule::single(opt.optimized.func.clone()),
            &opt.pre_fixpoint.witness,
            &opt.trace,
            &obj.witness,
        )
        .expect("tcb");

        if label == "200reg" {
            let insns_with_zerod: usize = lf.blocks.iter().map(|b| b.instrs.len()).sum();
            let lf_without =
                select_function(&opt.optimized.func, None, None, PROF).expect("select without");
            let insns_without: usize = lf_without.blocks.iter().map(|b| b.instrs.len()).sum();
            assert_ne!(
                insns_with_zerod, insns_without,
                "200-region 0D lowering must drop instructions vs baseline"
            );
            assert!(
                insns_with_zerod < insns_without,
                "expected insns_with_zerod ({insns_with_zerod}) < insns_without ({insns_without})"
            );
            cliff_counts.push((insns_with_zerod, insns_without));
        }

        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        let mut outs = Vec::new();
        for k in 0..2 {
            let x = ((splitmix64(&mut seed) % 9000) + 1) as i64;
            let y = ((splitmix64(&mut seed) % 9000) + 1) as i64;
            let buf_vals: Vec<u64> = (0..8)
                .map(|j| splitmix64(&mut seed) ^ ((j as u64 + 1) * 0x101))
                .collect();
            let mut buf_bytes = Vec::with_capacity(64);
            for &v in &buf_vals {
                buf_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let buf_i64: Vec<i64> = buf_vals.iter().map(|&v| v as i64).collect();
            let ev = f
                .eval_with_host(&[x, y], &mut [buf_i64], &mut ZeroStubOracle)
                .expect("eval")[0] as u64;
            let exec = compile_x86_64_exec(&lf, &make_exec_spec(vec![buf_bytes], vec![x, y]))
                .expect("exec");
            let got = read_u64(&run_live_elf_exec(
                &format!("z1_{label}_{k}"),
                &exec.elf_bytes,
            ));
            assert_eq!(got, ev, "{label} parity mismatch on k={k}");
            outs.push(got);
        }
        assert_ne!(
            outs[0], outs[1],
            "{label} counterfactual inputs must diverge"
        );
    }
    assert_ne!(cliff_counts[0].0, cliff_counts[0].1);
}

#[test]
fn law2_gamma_900_arm_nested_sub_50ms_default_stack_tcb_and_parity() {
    let gf = build_nested_gamma_fn(900);

    let t0 = Instant::now();
    let rm = allocate_registers(&gf, PROF).expect("regalloc");
    let lf = select_function(&gf, None, Some(&rm), PROF).expect("select");
    let obj = compile_x86_64_object(&lf).expect("obj");
    verify_elf64_object(&obj.elf_bytes).expect("verify_elf64_object");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let budget_ms = if cfg!(debug_assertions) { 500.0 } else { 50.0 };
    assert!(
        elapsed_ms < budget_ms,
        "900-arm nested Gamma lowering took {elapsed_ms:.2}ms >= {budget_ms}ms"
    );

    let (gf_tcb, obj_witness) = (gf.clone(), obj.witness.clone());
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(move || {
            let mut wit = SafetyWitness {
                function_name: gf_tcb.name.clone(),
                ..SafetyWitness::default()
            };
            for reg in &gf_tcb.regions {
                wit.regions.insert(
                    reg.id,
                    RegionInvariant {
                        region: reg.id,
                        entry_state: ReducedState::top(),
                        exit_state: ReducedState::top(),
                        loop_invariant: None,
                    },
                );
            }
            verify_all(
                &RvsdgModule::single(gf_tcb.clone()),
                &RvsdgModule::single(gf_tcb),
                &wit,
                &RewriteTrace::default(),
                &obj_witness,
            )
            .expect("tcb");
        })
        .expect("spawn tcb thread")
        .join()
        .expect("join tcb thread");

    let mut seed = 0xA5A5_5A5A_1234_5678_u64;
    let mut outs = Vec::new();
    for (idx, tag) in [7i64, 892i64].into_iter().enumerate() {
        let base = (splitmix64(&mut seed) & 0x0FFF_FFFF) as i64;
        let gf_eval = gf.clone();
        let ev = std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(move || {
                gf_eval
                    .eval_with_host(&[tag, base], &mut [], &mut ZeroStubOracle)
                    .expect("eval")[0] as u64
            })
            .expect("spawn eval thread")
            .join()
            .expect("join eval thread");
        let exec =
            compile_x86_64_exec(&lf, &make_exec_spec(Vec::new(), vec![tag, base])).expect("exec");
        let got = read_u64(&run_live_elf_exec(
            &format!("z1_g900_{idx}"),
            &exec.elf_bytes,
        ));
        assert_eq!(got, ev, "900-arm gamma parity mismatch on tag={tag}");
        outs.push(got);
    }
    assert_ne!(outs[0], outs[1], "900-arm counterfactual tags must diverge");
}

#[test]
fn law3_safety_singleton_0d_imm_z3_unsat_flip_sat_and_class_catalog_back_mask() {
    // 1) SafetyWitness singleton (lo == hi) 0D Imm folding + Z3 QF_BV UNSAT / 1-bit flip SAT
    let mut sf = Function::new("singleton_imm_0d");
    sf.return_tys = vec![ElemTy::U64];
    let k = sf.add_param("k", ElemTy::U64, ValueDomain::range(42, 42));
    let x = sf.add_param("x", ElemTy::U64, ValueDomain::top());
    let y = sf.add_param("y", ElemTy::U64, ValueDomain::top());
    let r = sf.root_region;
    let c7 = sf.push_node(r, ElemTy::U64, Op::ConstInt(7));
    let k_plus_7 = sf.push_node(r, ElemTy::U64, Op::Add(k, c7));
    let x_mix = sf.push_node(r, ElemTy::U64, Op::BitXor(x, k_plus_7));
    let out = sf.push_node(r, ElemTy::U64, Op::Add(x_mix, y));
    sf.set_results(r, vec![out]);
    sf.validate().expect("validate singleton");

    let wit = verify_function(&sf).expect("verify singleton");
    let rm = allocate_registers(&sf, PROF).expect("regalloc singleton");
    let lf_with = select_function(&sf, Some(&wit.witness), Some(&rm), PROF).expect("lower with");
    let lf_without = select_function(&sf, None, Some(&rm), PROF).expect("lower without");
    let insns_with: usize = lf_with.blocks.iter().map(|b| b.instrs.len()).sum();
    let insns_without: usize = lf_without.blocks.iter().map(|b| b.instrs.len()).sum();
    assert_ne!(
        insns_with, insns_without,
        "SafetyWitness singleton lo==hi must fold 0D Imm"
    );
    assert!(
        insns_with < insns_without,
        "expected singleton Imm folding drop: with={insns_with} without={insns_without}"
    );

    let obj = compile_x86_64_object(&lf_with).expect("obj singleton");
    verify_all(
        &RvsdgModule::single(sf.clone()),
        &RvsdgModule::single(sf.clone()),
        &wit.witness,
        &RewriteTrace::default(),
        &obj.witness,
    )
    .expect("tcb singleton");

    let unsat = verify_emitted_kernel_bytes(&sf, &obj.witness, &obj.code_bytes, None, 20_000)
        .expect("z3 unsat");
    assert_eq!(unsat.verdict, TvVerdict::ProvenEquivalent);

    let flip_pos = obj
        .code_bytes
        .windows(2)
        .enumerate()
        .find_map(|(i, w)| {
            matches!(
                w,
                [0x48, 0x31] | [0x48, 0x01] | [0x49, 0x01] | [0x4C, 0x01] | [0x4D, 0x01]
            )
            .then_some(i + 1)
        })
        .expect("locate 3-byte ALU opcode byte for length-preserving 1-bit flip");
    let mut mutated = obj.code_bytes.clone();
    mutated[flip_pos] ^= 0x08;
    let sat =
        verify_emitted_kernel_bytes(&sf, &obj.witness, &mutated, None, 20_000).expect("z3 sat");
    assert!(
        matches!(&sat.verdict, TvVerdict::Counterexample(m) if !m.is_empty()),
        "expected SAT counterexample after 1-bit flip, got {:?}",
        sat.verdict
    );

    let mut seed = 0x517C_C1B7_2722_0A95_u64;
    let mut s_outs = Vec::new();
    for idx in 0..2 {
        let xv = (splitmix64(&mut seed) & 0xFFFF_FFFF) as i64;
        let yv = (splitmix64(&mut seed) & 0xFFFF_FFFF) as i64;
        let ev = sf
            .eval_with_host(&[42, xv, yv], &mut [], &mut ZeroStubOracle)
            .expect("eval")[0] as u64;
        let exec = compile_x86_64_exec(&lf_with, &make_exec_spec(Vec::new(), vec![42, xv, yv]))
            .expect("exec");
        let got = read_u64(&run_live_elf_exec(
            &format!("z1_sing_{idx}"),
            &exec.elf_bytes,
        ));
        assert_eq!(got, ev);
        s_outs.push(got);
    }
    assert_ne!(s_outs[0], s_outs[1]);

    // 2) ClassCatalog::new-style ThetaBody back_mask regression lock:
    // Multi-carry swap cycle + BitAnd(Cmp, Cmp) continuation predicate under high GPR pressure.
    let mut tf = Function::new("class_catalog_back_mask_theta");
    tf.return_tys = vec![ElemTy::U64];
    let buf = tf.add_buf(BufDecl {
        id: 0,
        name: "classes".to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::U64,
        lanes: 0,
        static_len: None,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    });
    let a0 = tf.add_param("a0", ElemTy::U64, ValueDomain::top());
    let b0 = tf.add_param("b0", ElemTy::U64, ValueDomain::top());
    let tr = tf.root_region;
    let mem0 = tf.push_node(tr, ElemTy::MemToken, Op::MemInit);
    let len_n = tf.push_node(tr, ElemTy::U64, Op::SliceLen(buf));
    let zero = tf.push_node(tr, ElemTy::U64, Op::ConstInt(0));
    let extra: Vec<_> = (0..5)
        .map(|k| tf.push_node(tr, ElemTy::U64, Op::ConstInt((k as i64) * 37 + 11)))
        .collect();

    let tb = tf.new_region(tr, RegionKind::ThetaBody { theta_node: 0 });
    let ti = tf.add_region_arg(tb, ElemTy::U64, None);
    let ta = tf.add_region_arg(tb, ElemTy::U64, None);
    let tb_arg = tf.add_region_arg(tb, ElemTy::U64, None);
    let tacc = tf.add_region_arg(tb, ElemTy::U64, None);
    let tmem = tf.add_region_arg(tb, ElemTy::MemToken, None);
    let textra: Vec<_> = extra
        .iter()
        .map(|_| tf.add_region_arg(tb, ElemTy::U64, None))
        .collect();

    let c1 = tf.push_node(tb, ElemTy::U64, Op::ConstInt(1));
    let c_stop = tf.push_node(tb, ElemTy::U64, Op::ConstInt(0xFFFF_FFFF));
    let next_i = tf.push_node(tb, ElemTy::U64, Op::Add(ti, c1));
    let next_a = tb_arg;
    let mixed = tf.push_node(tb, ElemTy::U64, Op::BitXor(ta, textra[0]));
    let next_b = tf.push_node(tb, ElemTy::U64, Op::Add(mixed, ti));
    let mut sum_extra = tacc;
    for &ex in &textra {
        sum_extra = tf.push_node(tb, ElemTy::U64, Op::Add(sum_extra, ex));
    }
    let next_acc = tf.push_node(tb, ElemTy::U64, Op::BitXor(sum_extra, next_b));
    let mut next_extra = textra.clone();
    next_extra.rotate_left(1);
    let c_lt = tf.push_node(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, len_n));
    let c_ne = tf.push_node(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ne, next_b, c_stop));
    let cont = tf.push_node(tb, ElemTy::Bool, Op::BitAnd(c_lt, c_ne));
    let mut tb_res = vec![cont, next_i, next_a, next_b, next_acc, tmem];
    tb_res.extend(next_extra);
    tf.set_results(tb, tb_res);

    let mut inputs = vec![zero, a0, b0, zero, mem0];
    inputs.extend(extra);
    let mut out_tys = vec![
        ElemTy::U64,
        ElemTy::U64,
        ElemTy::U64,
        ElemTy::U64,
        ElemTy::MemToken,
    ];
    out_tys.extend(std::iter::repeat_n(ElemTy::U64, 5));
    let theta = tf.push_node(
        tr,
        ElemTy::MemToken,
        Op::Theta {
            inputs,
            body: tb,
            output_tys: out_tys,
        },
    );
    tf.regions[tb].kind = RegionKind::ThetaBody { theta_node: theta };
    let p_a = tf.push_node(
        tr,
        ElemTy::U64,
        Op::Project {
            owner: theta,
            index: 1,
        },
    );
    let p_acc = tf.push_node(
        tr,
        ElemTy::U64,
        Op::Project {
            owner: theta,
            index: 3,
        },
    );
    let res = tf.push_node(tr, ElemTy::U64, Op::Add(p_acc, p_a));
    tf.set_results(tr, vec![res]);
    tf.validate().expect("validate back_mask theta");

    let topt = prove_and_optimize(&tf, PROF).expect("opt back_mask");
    let tfunc = &topt.optimized.func;
    let tlf =
        select_function(tfunc, Some(&topt.witness), Some(&topt.reg_map), PROF).expect("lower");
    let tobj = compile_x86_64_object(&tlf).expect("obj");
    verify_all(
        &RvsdgModule::single(tf.clone()),
        &RvsdgModule::single(tfunc.clone()),
        &topt.pre_fixpoint.witness,
        &topt.trace,
        &tobj.witness,
    )
    .expect("tcb back_mask");

    let mut t_outs = Vec::new();
    for idx in 0..2 {
        let av = (splitmix64(&mut seed) & 0xFFFF) as i64;
        let bv = (splitmix64(&mut seed) & 0xFFFF) as i64;
        let len_elems = if idx == 0 { 5 } else { 9 };
        let bvals: Vec<i64> = (0..len_elems).map(|j| (j as i64) + 1).collect();
        let mut bbytes = Vec::with_capacity(len_elems * 8);
        for &v in &bvals {
            bbytes.extend_from_slice(&(v as u64).to_le_bytes());
        }
        let ev = tfunc
            .eval_with_host(&[av, bv], &mut [bvals], &mut ZeroStubOracle)
            .expect("eval")[0] as u64;
        let exec =
            compile_x86_64_exec(&tlf, &make_exec_spec(vec![bbytes], vec![av, bv])).expect("exec");
        let got = read_u64(&run_live_elf_exec(&format!("z1_bm_{idx}"), &exec.elf_bytes));
        assert_eq!(got, ev, "back_mask parity mismatch idx={idx}");
        t_outs.push(got);
    }
    assert_ne!(t_outs[0], t_outs[1]);
}
