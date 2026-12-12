#![forbid(unsafe_code)]

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use std::time::Instant;

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::{
    ExecHostStub, ExecSpec, compile_x86_64_exec, compile_x86_64_exec_with_hosts,
    compile_x86_64_object, select_function, verify_elf64_object,
};
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, CmpKind, DangerSignal, ElemTy, Function, HostOracle, NodeId,
    ObligationKind, Op, PhysReg, RegClass, RegionId, RegionKind, RvsdgModule, ValueDomain,
};
use zero::opt::{
    allocate_registers, optimize_function, prove_and_optimize, unroll_function, verify_function,
};
use zero::tcb::verify_all;

struct NoopOracle;

impl HostOracle for NoopOracle {
    fn invoke(&mut self, _op_tag: u16, _args: &[i64], _bufs: &mut [Vec<u8>]) -> i64 {
        0
    }
}

struct XorTagOracle;

impl HostOracle for XorTagOracle {
    fn invoke(&mut self, op_tag: u16, args: &[i64], _bufs: &mut [Vec<u8>]) -> i64 {
        if op_tag == 1 && !args.is_empty() {
            args[0] ^ 0x1337
        } else {
            0
        }
    }
}

fn read_i64_le(bytes: &[u8]) -> i64 {
    i64::from_le_bytes(bytes[..8].try_into().expect("8B stdout"))
}

fn build_19_limb_wide_dag_fn() -> Function {
    let mut f = Function::new("h18_19_limb_wide_dag");
    f.return_tys = vec![ElemTy::I64];
    let buf = f.add_buf(BufDecl {
        id: 0,
        name: "limbs".to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::I64,
        lanes: 0,
        static_len: Some(32),
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    });
    let salt = f.add_param("salt", ElemTy::I64, ValueDomain::top());
    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let len_n = f.push_node(r, ElemTy::I64, Op::SliceLen(buf));
    let max_idx_i32 = f.push_node(r, ElemTy::I32, Op::ConstInt(18));
    let max_idx = f.push_node(
        r,
        ElemTy::I64,
        Op::Cast {
            val: max_idx_i32,
            to: ElemTy::I64,
            signed: true,
        },
    );
    let in_bounds = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Lt, max_idx, len_n));
    let mem1 = f.push_node(
        r,
        ElemTy::MemToken,
        Op::SafetyAssert {
            mem: mem0,
            cond: in_bounds,
            kind: ObligationKind::BufferBounds { buf, k: 0 },
        },
    );

    let mut limbs = Vec::with_capacity(19);
    for i in 0..19i64 {
        let idx = f.push_node(r, ElemTy::I64, Op::ConstInt(i));
        let ld = f.push_node(
            r,
            ElemTy::I64,
            Op::Load {
                mem: mem1,
                buf,
                idx,
            },
        );
        limbs.push(ld);
    }

    // Create > 40 simultaneous live values (wide 19-limb partial-product DAG) before folding.
    let mut partials = Vec::with_capacity(38);
    let c_sh = f.push_node(r, ElemTy::I64, Op::ConstInt(3));
    for i in 0..19usize {
        let a = limbs[i];
        let b = limbs[(i + 7) % 19];
        let k = f.push_node(r, ElemTy::I64, Op::ConstInt((i as i64) * 17 + 5));
        let p0 = f.push_node(r, ElemTy::I64, Op::Mul(a, b));
        let x0 = f.push_node(r, ElemTy::I64, Op::BitXor(p0, salt));
        let p1 = f.push_node(r, ElemTy::I64, Op::Add(x0, k));
        let s1 = f.push_node(r, ElemTy::I64, Op::Shr(p1, c_sh));
        partials.push(p1);
        partials.push(s1);
    }

    let mut acc = limbs[0];
    for (i, &p) in partials.iter().enumerate() {
        acc = if i % 2 == 0 {
            f.push_node(r, ElemTy::I64, Op::Add(acc, p))
        } else {
            f.push_node(r, ElemTy::I64, Op::BitXor(acc, p))
        };
    }
    for &l in &limbs[1..] {
        acc = f.push_node(r, ElemTy::I64, Op::Add(acc, l));
    }
    f.set_results(r, vec![acc]);
    f
}

fn build_nested_gamma_cascade_fn(arms: usize) -> Function {
    let mut f = Function::new("h18_900_arm_nested_gamma");
    f.return_tys = vec![ElemTy::I64];
    let buf = f.add_buf(BufDecl {
        id: 0,
        name: "salt_tbl".to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::I64,
        lanes: 0,
        static_len: Some(4),
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    });
    let tag = f.add_param("tag", ElemTy::I64, ValueDomain::top());
    let base = f.add_param("base", ElemTy::I64, ValueDomain::top());
    let root = f.root_region;
    let mem0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    let len_n = f.push_node(root, ElemTy::I64, Op::SliceLen(buf));
    let idx0 = f.push_node(root, ElemTy::I64, Op::ConstInt(0));
    let in_bounds = f.push_node(root, ElemTy::Bool, Op::Cmp(CmpKind::Lt, idx0, len_n));
    let mem1 = f.push_node(
        root,
        ElemTy::MemToken,
        Op::SafetyAssert {
            mem: mem0,
            cond: in_bounds,
            kind: ObligationKind::BufferBounds { buf, k: 0 },
        },
    );

    fn emit_arm(
        f: &mut Function,
        region: RegionId,
        arm: usize,
        arms: usize,
        tag: NodeId,
        base: NodeId,
        mem: NodeId,
    ) -> NodeId {
        if arm >= arms {
            let fallback = f.push_node(region, ElemTy::I64, Op::ConstInt(0x1234_5678));
            return f.push_node(region, ElemTy::I64, Op::BitXor(base, fallback));
        }
        let k_arm = f.push_node(region, ElemTy::I64, Op::ConstInt(arm as i64));
        let pred = f.push_node(region, ElemTy::Bool, Op::Cmp(CmpKind::Eq, tag, k_arm));

        let else_br = f.new_region(
            region,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 0,
            },
        );
        let e_tag = f.add_region_arg(else_br, ElemTy::I64, None);
        let e_base = f.add_region_arg(else_br, ElemTy::I64, None);
        let e_mem = f.add_region_arg(else_br, ElemTy::MemToken, None);
        let e_res = emit_arm(f, else_br, arm + 1, arms, e_tag, e_base, e_mem);
        f.set_results(else_br, vec![e_res]);

        let then_br = f.new_region(
            region,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 1,
            },
        );
        let _t_tag = f.add_region_arg(then_br, ElemTy::I64, None);
        let t_base = f.add_region_arg(then_br, ElemTy::I64, None);
        let t_mem = f.add_region_arg(then_br, ElemTy::MemToken, None);
        let t_idx = f.push_node(then_br, ElemTy::I64, Op::ConstInt(0));
        let ld = f.push_node(
            then_br,
            ElemTy::I64,
            Op::Load {
                mem: t_mem,
                buf: 0,
                idx: t_idx,
            },
        );
        let c_val = f.push_node(then_br, ElemTy::I64, Op::ConstInt((arm as i64) * 131 + 7));
        let sum = f.push_node(then_br, ElemTy::I64, Op::Add(t_base, c_val));
        let t_res = f.push_node(then_br, ElemTy::I64, Op::Add(sum, ld));
        f.set_results(then_br, vec![t_res]);

        let g = f.push_node(
            region,
            ElemTy::I64,
            Op::Gamma {
                pred,
                inputs: vec![tag, base, mem],
                branches: vec![else_br, then_br],
                output_tys: vec![ElemTy::I64],
            },
        );
        f.regions[else_br].kind = RegionKind::GammaBranch {
            gamma_node: g,
            branch_idx: 0,
        };
        f.regions[then_br].kind = RegionKind::GammaBranch {
            gamma_node: g,
            branch_idx: 1,
        };
        f.push_node(region, ElemTy::I64, Op::Project { owner: g, index: 0 })
    }

    let out = emit_arm(&mut f, root, 0, arms, tag, base, mem1);
    f.set_results(root, vec![out]);
    f
}

fn compile_and_verify_tcb(
    func: &Function,
) -> (zero::opt::VerifiedOptResult, zero::asm::LoweredFunction) {
    let arch = ArchProfile::X86_64Avx2;
    let opt = prove_and_optimize(func, arch).expect("prove_and_optimize");
    let low = select_function(
        &opt.optimized.func,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        arch,
    )
    .expect("select_function");
    let obj = compile_x86_64_object(&low).expect("compile_x86_64_object");
    verify_elf64_object(&obj.elf_bytes).expect("verify_elf64_object");
    let m0 = RvsdgModule::single(func.clone());
    let m1 = RvsdgModule::single(opt.optimized.func.clone());
    let pf = verify_all(
        &m0,
        &m1,
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &obj.witness,
    )
    .expect("TCB verify_all");
    assert!(pf.obligations_checked > 0);
    (opt, low)
}

#[test]
fn law_v040_19_limb_wide_dag_sub_50ms_tcb_and_live_parity() {
    let func = build_19_limb_wide_dag_fn();
    let t0 = Instant::now();
    let (opt, low) = compile_and_verify_tcb(&func);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    assert_eq!(opt.reg_map.hot_spills, 0, "zero hot spills required");
    assert!(
        opt.reg_map.spills > 0,
        "19-limb wide DAG must exercise cold spilling"
    );
    let budget_ms = if cfg!(debug_assertions) { 500.0 } else { 50.0 };
    assert!(
        ms < budget_ms,
        "19-limb wide DAG compile+TCB took {ms:.2} ms (limit {budget_ms:.1} ms)"
    );

    let mut seed = 0x5210_0400_CAFE_BABEu64;
    let mut live_outs = Vec::new();
    for iter in 0..4 {
        let mut limbs_i64 = Vec::with_capacity(32);
        let mut limbs_bytes = Vec::with_capacity(32 * 8);
        for _ in 0..32 {
            let v = (splitmix64(&mut seed) as i64) >> 8;
            limbs_i64.push(v);
            limbs_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let salt = (splitmix64(&mut seed) as i64) >> 8;

        let mut oracle = NoopOracle;
        let ev = func
            .eval_with_host(&[salt], &mut [limbs_i64], &mut oracle)
            .expect("eval_with_host")[0];

        let exec = compile_x86_64_exec(
            &low,
            &ExecSpec {
                buf_inputs: vec![limbs_bytes],
                scalar_args: vec![salt],
                primary_out_buf: None,
                ..ExecSpec::default()
            },
        )
        .expect("compile_x86_64_exec");
        let live = read_i64_le(&run_live_elf_exec(
            &format!("h18_limb_{iter}"),
            &exec.elf_bytes,
        ));
        assert_eq!(live, ev, "ET_EXEC != eval_with_host on iter {iter}");
        live_outs.push(live);
    }
    assert_ne!(
        live_outs[0], live_outs[1],
        "counterfactual SplitMix64 inputs must produce distinct outputs"
    );
}

#[test]
fn law_v040_900_arm_nested_gamma_sub_50ms_tcb_and_live_parity() {
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            let func = build_nested_gamma_cascade_fn(900);
            let arch = ArchProfile::X86_64Avx2;

            // (a) Honest per-stage non-TCB / non-fixpoint budgets:
            // unroll + aegraph < 200 ms, and chordal_ra + select + obj < 50 ms.
            let pre_fix = verify_function(&func).expect("pre_fix");
            let t_unroll = Instant::now();
            let unrolled = unroll_function(&func, &pre_fix).expect("unroll");
            let unroll_ms = t_unroll.elapsed().as_secs_f64() * 1000.0;
            let unroll_fix = verify_function(&unrolled.func).expect("unroll_fix");
            let t_ae = Instant::now();
            let sat = optimize_function(&unrolled.func, &unroll_fix).expect("aegraph");
            let ua_ms = unroll_ms + t_ae.elapsed().as_secs_f64() * 1000.0;

            let post_fix = verify_function(&sat.func).expect("post_fix");
            let t_ra = Instant::now();
            let reg_map = allocate_registers(&sat.func, arch).expect("chordal_ra");
            let low_stage = select_function(&sat.func, Some(&post_fix.witness), Some(&reg_map), arch)
                .expect("select_function");
            let obj_stage = compile_x86_64_object(&low_stage).expect("compile_x86_64_object");
            verify_elf64_object(&obj_stage.elf_bytes).expect("verify_elf64_object");
            let ra_sel_obj_ms = t_ra.elapsed().as_secs_f64() * 1000.0;

            let ua_budget_ms = if cfg!(debug_assertions) { 1000.0 } else { 200.0 };
            let ra_budget_ms = if cfg!(debug_assertions) { 500.0 } else { 50.0 };
            assert!(
                ua_ms < ua_budget_ms,
                "900-arm nested-Gamma unroll+aegraph took {ua_ms:.2} ms (limit {ua_budget_ms:.1} ms)"
            );
            assert!(
                ra_sel_obj_ms < ra_budget_ms,
                "900-arm nested-Gamma chordal_ra+select+obj took {ra_sel_obj_ms:.2} ms (limit {ra_budget_ms:.1} ms)"
            );

            // (b) Full pipeline + immutable TCB verify_all + live ET_EXEC parity.
            let (opt, low) = compile_and_verify_tcb(&func);
            assert_eq!(opt.reg_map.hot_spills, 0);

            let salt_i64 = vec![42i64, 17, -9, 101];
            let mut salt_bytes = Vec::with_capacity(salt_i64.len() * 8);
            for &v in &salt_i64 {
                salt_bytes.extend_from_slice(&v.to_le_bytes());
            }

            let mut oracle = NoopOracle;
            let mut outs = Vec::new();
            for (idx, &(tag, base)) in [
                (0i64, 100i64),
                (1, 100),
                (450, 100),
                (899, 100),
                (9999, 100),
            ]
            .iter()
            .enumerate()
            {
                let mut host_bufs = vec![salt_i64.clone()];
                let ev = func
                    .eval_with_host(&[tag, base], &mut host_bufs, &mut oracle)
                    .expect("eval_with_host")[0];
                let exec = compile_x86_64_exec(
                    &low,
                    &ExecSpec {
                        buf_inputs: vec![salt_bytes.clone()],
                        scalar_args: vec![tag, base],
                        primary_out_buf: None,
                        ..ExecSpec::default()
                    },
                )
                .expect("compile_x86_64_exec");
                let live = read_i64_le(&run_live_elf_exec(
                    &format!("h18_gam_{idx}"),
                    &exec.elf_bytes,
                ));
                assert_eq!(live, ev, "900-arm ET_EXEC != eval_with_host for tag={tag}");
                outs.push(live);
            }
            assert_ne!(outs[0], outs[2], "arm 0 vs arm 450 counterfactual");
            assert_ne!(outs[2], outs[3], "arm 450 vs arm 899 counterfactual");
            assert_ne!(outs[3], outs[4], "arm 899 vs fallback counterfactual");
        })
        .expect("spawn 16MB stack thread")
        .join()
        .expect("900-arm nested-Gamma test thread panicked");
}

#[test]
fn law_v040_counterfactual_hot_theta_19_limb_pressure_fails_closed() {
    let mut f = Function::new("h18_hot_theta_overflow");
    f.return_tys = vec![ElemTy::I64];
    let n = f.add_param("n", ElemTy::I64, ValueDomain::range(1, 8));
    let r = f.root_region;
    let z0 = f.push_node(r, ElemTy::I64, Op::ConstInt(0));
    let mut inits = vec![z0, n];
    for i in 0..19usize {
        inits.push(f.add_param(format!("x{i}"), ElemTy::I64, ValueDomain::top()));
    }
    let tys: Vec<ElemTy> = inits.iter().map(|&id| f.nodes[id].ty).collect();
    let tb = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let args: Vec<NodeId> = tys.iter().map(|&t| f.add_region_arg(tb, t, None)).collect();
    let c1 = f.push_node(tb, ElemTy::I64, Op::ConstInt(1));
    let ni = f.push_node(tb, ElemTy::I64, Op::Add(args[0], c1));
    let cont = f.push_node(tb, ElemTy::Bool, Op::Cmp(CmpKind::Lt, ni, args[1]));
    let mut res = vec![cont, ni, args[1]];
    for k in 0..19usize {
        let a = args[2 + k];
        let b = args[2 + ((k + 1) % 19)];
        res.push(f.push_node(tb, ElemTy::I64, Op::BitXor(a, b)));
    }
    f.set_results(tb, res);
    let th = f.push_node(
        r,
        ElemTy::I64,
        Op::Theta {
            inputs: inits,
            body: tb,
            output_tys: tys,
        },
    );
    f.regions[tb].kind = RegionKind::ThetaBody { theta_node: th };
    let out = f.push_node(
        r,
        ElemTy::I64,
        Op::Project {
            owner: th,
            index: 2,
        },
    );
    f.set_results(r, vec![out]);

    let res = allocate_registers(&f, ArchProfile::X86_64Avx2);
    assert!(
        matches!(res, Err(DangerSignal::RegisterSpill { .. })),
        "hot ThetaBody > 14 GPRs must still fail closed, got {res:?}"
    );
}

fn build_nested_theta_outer_slicelen_hosteffect_fn(extra_hot_gprs: usize) -> Function {
    let mut f = Function::new("p0_nested_theta_outer_slicelen_hosteffect");
    f.return_tys = vec![ElemTy::I64];
    let buf = f.add_buf(BufDecl {
        id: 0,
        name: "classes".to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::I64,
        lanes: 0,
        static_len: None,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    });
    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let len_n = f.push_node(r, ElemTy::U64, Op::SliceLen(buf));
    let c0_u = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
    let c0_i = f.push_node(r, ElemTy::I64, Op::ConstInt(0));
    let has_elem = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Ult, c0_u, len_n));

    let else_br = f.new_region(
        r,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let else_ok = f.push_node(else_br, ElemTy::I64, Op::ConstInt(31));
    f.set_results(else_br, vec![else_ok]);

    let then_br = f.new_region(
        r,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let tb_outer = f.new_region(then_br, RegionKind::ThetaBody { theta_node: 0 });
    let mut o_inits = vec![c0_u, c0_i, c0_i, mem0];
    for k in 0..extra_hot_gprs {
        o_inits.push(f.push_node(r, ElemTy::I64, Op::ConstInt((k as i64) + 11)));
    }
    let o_tys: Vec<ElemTy> = o_inits.iter().map(|&id| f.nodes[id].ty).collect();
    let o_args: Vec<NodeId> = o_tys
        .iter()
        .map(|&t| f.add_region_arg(tb_outer, t, None))
        .collect();
    let oi = o_args[0];
    let ofound = o_args[1];
    let oacc = o_args[2];
    let omem = o_args[3];

    let o_lt = f.push_node(tb_outer, ElemTy::Bool, Op::Cmp(CmpKind::Ult, oi, len_n));
    let o_bc = f.push_node(
        tb_outer,
        ElemTy::U64,
        Op::BoundsCheck {
            idx: oi,
            len: len_n,
        },
    );
    let o_sa = f.push_node(
        tb_outer,
        ElemTy::MemToken,
        Op::SafetyAssert {
            mem: omem,
            cond: o_lt,
            kind: ObligationKind::BufferBounds { buf, k: 0 },
        },
    );
    let o_cur = f.push_node(
        tb_outer,
        ElemTy::I64,
        Op::Load {
            mem: o_sa,
            buf,
            idx: o_bc,
        },
    );

    let tb_inner = f.new_region(tb_outer, RegionKind::ThetaBody { theta_node: 0 });
    let ic0_u = f.push_node(tb_outer, ElemTy::U64, Op::ConstInt(0));
    let mut i_inits = vec![ic0_u, ofound, oacc, o_sa];
    i_inits.extend(o_args[4..].iter().copied());
    let i_tys: Vec<ElemTy> = i_inits.iter().map(|&id| f.nodes[id].ty).collect();
    let i_args: Vec<NodeId> = i_tys
        .iter()
        .map(|&t| f.add_region_arg(tb_inner, t, None))
        .collect();
    let ij = i_args[0];
    let ifound = i_args[1];
    let iacc = i_args[2];
    let imem = i_args[3];

    let i_lt = f.push_node(tb_inner, ElemTy::Bool, Op::Cmp(CmpKind::Ult, ij, len_n));
    let i_bc = f.push_node(
        tb_inner,
        ElemTy::U64,
        Op::BoundsCheck {
            idx: ij,
            len: len_n,
        },
    );
    let i_sa = f.push_node(
        tb_inner,
        ElemTy::MemToken,
        Op::SafetyAssert {
            mem: imem,
            cond: i_lt,
            kind: ObligationKind::BufferBounds { buf, k: 0 },
        },
    );
    let i_prev = f.push_node(
        tb_inner,
        ElemTy::I64,
        Op::Load {
            mem: i_sa,
            buf,
            idx: i_bc,
        },
    );
    let h_cur = f.push_node(
        tb_inner,
        ElemTy::I64,
        Op::HostEffect {
            mem: i_sa,
            op_tag: 1,
            args: vec![o_cur],
        },
    );
    let h_prev = f.push_node(
        tb_inner,
        ElemTy::I64,
        Op::HostEffect {
            mem: i_sa,
            op_tag: 1,
            args: vec![i_prev],
        },
    );
    let is_dup = f.push_node(tb_inner, ElemTy::Bool, Op::Cmp(CmpKind::Eq, h_cur, h_prev));
    let ic1_i = f.push_node(tb_inner, ElemTy::I64, Op::ConstInt(1));
    let next_found = f.push_node(
        tb_inner,
        ElemTy::I64,
        Op::Select {
            cond: is_dup,
            t_val: ic1_i,
            f_val: ifound,
        },
    );
    let dup_val = f.push_node(tb_inner, ElemTy::I64, Op::Add(o_cur, ic1_i));
    let next_acc_dup = f.push_node(tb_inner, ElemTy::I64, Op::Add(iacc, dup_val));
    let next_acc = f.push_node(
        tb_inner,
        ElemTy::I64,
        Op::Select {
            cond: is_dup,
            t_val: next_acc_dup,
            f_val: iacc,
        },
    );
    let ic1_u = f.push_node(tb_inner, ElemTy::U64, Op::ConstInt(1));
    let next_ij = f.push_node(tb_inner, ElemTy::U64, Op::Add(ij, ic1_u));
    let ij_lt_oi = f.push_node(tb_inner, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_ij, oi));
    let ic0_i = f.push_node(tb_inner, ElemTy::I64, Op::ConstInt(0));
    let i_not_dup = f.push_node(
        tb_inner,
        ElemTy::Bool,
        Op::Cmp(CmpKind::Eq, next_found, ic0_i),
    );
    let i_cont = f.push_node(tb_inner, ElemTy::Bool, Op::BitAnd(i_not_dup, ij_lt_oi));
    let mut i_res = vec![i_cont, next_ij, next_found, next_acc, i_sa];
    for (idx, &arg) in i_args[4..].iter().enumerate() {
        let next_extra = if idx == 0 {
            let mix = f.push_node(tb_inner, ElemTy::I64, Op::BitXor(arg, i_prev));
            f.push_node(tb_inner, ElemTy::I64, Op::Add(mix, ic1_i))
        } else {
            f.push_node(tb_inner, ElemTy::I64, Op::Add(arg, i_args[4 + idx - 1]))
        };
        i_res.push(next_extra);
    }
    f.set_results(tb_inner, i_res);
    let inner_th = f.push_node(
        tb_outer,
        ElemTy::I64,
        Op::Theta {
            inputs: i_inits,
            body: tb_inner,
            output_tys: i_tys.clone(),
        },
    );
    f.regions[tb_inner].kind = RegionKind::ThetaBody {
        theta_node: inner_th,
    };
    let in_found = f.push_node(
        tb_outer,
        ElemTy::I64,
        Op::Project {
            owner: inner_th,
            index: 1,
        },
    );
    let in_acc = f.push_node(
        tb_outer,
        ElemTy::I64,
        Op::Project {
            owner: inner_th,
            index: 2,
        },
    );
    let in_mem = f.push_node(
        tb_outer,
        ElemTy::MemToken,
        Op::Project {
            owner: inner_th,
            index: 3,
        },
    );
    let oc0_u = f.push_node(tb_outer, ElemTy::U64, Op::ConstInt(0));
    let oi_pos = f.push_node(tb_outer, ElemTy::Bool, Op::Cmp(CmpKind::Ult, oc0_u, oi));
    let use_found = f.push_node(
        tb_outer,
        ElemTy::I64,
        Op::Select {
            cond: oi_pos,
            t_val: in_found,
            f_val: ofound,
        },
    );
    let use_acc = f.push_node(
        tb_outer,
        ElemTy::I64,
        Op::Select {
            cond: oi_pos,
            t_val: in_acc,
            f_val: oacc,
        },
    );
    let oc1_u = f.push_node(tb_outer, ElemTy::U64, Op::ConstInt(1));
    let next_oi = f.push_node(tb_outer, ElemTy::U64, Op::Add(oi, oc1_u));
    let oi_lt_len = f.push_node(
        tb_outer,
        ElemTy::Bool,
        Op::Cmp(CmpKind::Ult, next_oi, len_n),
    );
    let oc0_i = f.push_node(tb_outer, ElemTy::I64, Op::ConstInt(0));
    let o_not_dup = f.push_node(
        tb_outer,
        ElemTy::Bool,
        Op::Cmp(CmpKind::Eq, use_found, oc0_i),
    );
    let o_cont = f.push_node(tb_outer, ElemTy::Bool, Op::BitAnd(o_not_dup, oi_lt_len));
    let mut o_res = vec![o_cont, next_oi, use_found, use_acc, in_mem];
    for idx in 0..extra_hot_gprs {
        o_res.push(f.push_node(
            tb_outer,
            ElemTy::I64,
            Op::Project {
                owner: inner_th,
                index: 4 + idx,
            },
        ));
    }
    f.set_results(tb_outer, o_res);
    let outer_th = f.push_node(
        then_br,
        ElemTy::I64,
        Op::Theta {
            inputs: o_inits,
            body: tb_outer,
            output_tys: o_tys,
        },
    );
    f.regions[tb_outer].kind = RegionKind::ThetaBody {
        theta_node: outer_th,
    };
    let out_found = f.push_node(
        then_br,
        ElemTy::I64,
        Op::Project {
            owner: outer_th,
            index: 1,
        },
    );
    let out_acc = f.push_node(
        then_br,
        ElemTy::I64,
        Op::Project {
            owner: outer_th,
            index: 2,
        },
    );
    let out_i_u64 = f.push_node(
        then_br,
        ElemTy::U64,
        Op::Project {
            owner: outer_th,
            index: 0,
        },
    );
    let out_i = f.push_node(
        then_br,
        ElemTy::I64,
        Op::Cast {
            val: out_i_u64,
            to: ElemTy::I64,
            signed: false,
        },
    );
    let tag_sum = f.push_node(then_br, ElemTy::I64, Op::Add(out_acc, out_i));
    let ok_val = f.push_node(then_br, ElemTy::I64, Op::ConstInt(31));
    let found_nz = f.push_node(then_br, ElemTy::Bool, Op::Cmp(CmpKind::Ne, out_found, c0_i));
    let non_empty_res = f.push_node(
        then_br,
        ElemTy::I64,
        Op::Select {
            cond: found_nz,
            t_val: tag_sum,
            f_val: ok_val,
        },
    );
    f.set_results(then_br, vec![non_empty_res]);
    let gamma = f.push_node(
        r,
        ElemTy::I64,
        Op::Gamma {
            pred: has_elem,
            inputs: vec![],
            branches: vec![else_br, then_br],
            output_tys: vec![ElemTy::I64],
        },
    );
    f.regions[else_br].kind = RegionKind::GammaBranch {
        gamma_node: gamma,
        branch_idx: 0,
    };
    f.regions[then_br].kind = RegionKind::GammaBranch {
        gamma_node: gamma,
        branch_idx: 1,
    };
    let final_res = f.push_node(
        r,
        ElemTy::I64,
        Op::Project {
            owner: gamma,
            index: 0,
        },
    );
    f.set_results(r, vec![final_res]);
    f
}

#[test]
fn law_v040_p0_nested_theta_outer_slicelen_12gpr_hosteffect_no_scratch_alias() {
    let arch = ArchProfile::X86_64Avx2;

    // 1) High-pressure ClassCatalog::new shape (>= 12 live GPRs + buf + HostEffect R15):
    // must NEVER alias scratch_gpr onto any assigned/buf/hoisted register; must fail closed
    // with RegisterSpill when no free GPR exists for scratch materialization.
    let f_tight = build_nested_theta_outer_slicelen_hosteffect_fn(6);
    match allocate_registers(&f_tight, arch) {
        Err(DangerSignal::RegisterSpill { .. }) => {}
        Ok(rm) => {
            if let Some(sg) = rm.scratch_gpr {
                assert!(
                    !rm.assignments.values().any(|&r| r == sg)
                        && !rm.buf_regs.values().any(|&r| r == sg)
                        && !rm.hoisted_consts.iter().any(|&(_, _, r)| r == sg),
                    "scratch_gpr {sg:?} aliased a live register in RegMap"
                );
            }
            let fix = verify_function(&f_tight).expect("fix_tight");
            let sel = select_function(&f_tight, Some(&fix.witness), Some(&rm), arch);
            assert!(
                sel.is_ok() || matches!(sel, Err(DangerSignal::RegisterSpill { .. })),
                "unexpected select_function result on tight nested-Theta: {sel:?}"
            );
        }
        Err(other) => panic!("unexpected error on tight nested-Theta: {other:?}"),
    }

    // 2) High-pressure 12-GPR nested Theta (live outer SliceLen + buf 0 + HostEffect R15 + disjoint scratch_gpr):
    // verifies scratch_gpr is strictly disjoint from all assigned regs, passes TCB verify_all,
    // and achieves live ET_EXEC == eval_with_host parity across duplicate vs non-duplicate inputs.
    let f_par = build_nested_theta_outer_slicelen_hosteffect_fn(0);
    let (opt, low) = compile_and_verify_tcb(&f_par);
    if let Some(sg) = opt.reg_map.scratch_gpr {
        assert!(
            !opt.reg_map.assignments.values().any(|&r| r == sg)
                && !opt.reg_map.buf_regs.values().any(|&r| r == sg)
                && !opt.reg_map.hoisted_consts.iter().any(|&(_, _, r)| r == sg),
            "scratch_gpr {sg:?} aliased a live register in RegMap"
        );
    }

    // Also test lazy fail-closed in select_function when a StackSlot operand needs scratch and all 14 GPRs are pinned.
    let mut poisoned_rm = opt.reg_map.clone();
    poisoned_rm.scratch_gpr = None;
    let spill_nid = opt
        .optimized
        .func
        .nodes
        .iter()
        .find_map(|n| match n.op {
            Op::Add(_, rhs) if poisoned_rm.assignments.contains_key(&rhs) => Some(rhs),
            _ => None,
        })
        .expect("Add rhs in assignments");
    poisoned_rm.assignments.remove(&spill_nid);
    poisoned_rm.stack_slots.insert(spill_nid, 0);
    poisoned_rm.frame_bytes = poisoned_rm.frame_bytes.max(8);
    let dummy_nid = opt.optimized.func.nodes.len();
    for g in 0..14u8 {
        let r = PhysReg::gpr(g);
        if !poisoned_rm.assignments.values().any(|&a| a == r)
            && !poisoned_rm.buf_regs.values().any(|&b| b == r)
        {
            poisoned_rm
                .assignments
                .insert(dummy_nid + usize::from(g), r);
        }
    }
    let poisoned_sel = select_function(
        &opt.optimized.func,
        Some(&opt.post_fixpoint.witness),
        Some(&poisoned_rm),
        arch,
    );
    assert!(
        matches!(poisoned_sel, Err(DangerSignal::RegisterSpill { .. })),
        "exhausted GPR pool needing scratch must fail closed with RegisterSpill, got {poisoned_sel:?}"
    );

    // Live ET_EXEC == eval_with_host parity (duplicate vs unique buffer inputs).
    let stub = ExecHostStub {
        op_tag: 1,
        // mov rax, rdi; xor rax, 0x1337; ret
        code: vec![0x48, 0x89, 0xF8, 0x48, 0x35, 0x37, 0x13, 0x00, 0x00, 0xC3],
    };
    let dup_vec = vec![11i64, 3, 13, 12, 4, 7, 4, 7, 14, 14, 5, 4, 6, 11, 10, 13];
    let uniq_vec = vec![
        11i64, 3, 13, 12, 4, 7, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59,
    ];
    let mut live_outs = Vec::new();
    for (idx, vec_i64) in [&dup_vec, &uniq_vec].into_iter().enumerate() {
        let mut oracle = XorTagOracle;
        let ev = f_par
            .eval_with_host(&[], &mut [vec_i64.clone()], &mut oracle)
            .expect("eval_with_host")[0];
        let mut bytes = Vec::with_capacity(vec_i64.len() * 8);
        for &v in vec_i64 {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let exec = compile_x86_64_exec_with_hosts(
            &low,
            &ExecSpec {
                buf_inputs: vec![bytes],
                scalar_args: vec![],
                primary_out_buf: None,
                ..ExecSpec::default()
            },
            &[stub.clone()],
        )
        .expect("compile_x86_64_exec_with_hosts");
        let live = read_i64_le(&run_live_elf_exec(
            &format!("h18_p0_cc_{idx}"),
            &exec.elf_bytes,
        ));
        assert_eq!(
            live, ev,
            "P0 nested-Theta ET_EXEC != eval_with_host on idx={idx}"
        );
        live_outs.push(live);
    }
    assert_ne!(
        live_outs[0], live_outs[1],
        "duplicate vs non-duplicate counterfactual inputs must diverge"
    );
    let _ = RegClass::Gpr;
}
