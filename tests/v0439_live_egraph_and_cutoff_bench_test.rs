// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Matched-ruler regression and counterfactual law tests for Theta-loop
//! algebraic simplification (`a*k + b*k`, `(x^x)|(x&x)`, `z-z`, `t^0`,
//! `k*3 + k*5`) across `zero::opt::prove_and_optimize`, `zero::tcb::verify_all`,
//! `Function::eval`, and live `CompileTarget::X86Exec`.
//!
//! Uses only stable public APIs so it validates cleanly both pre- and post-wire.

use zero::asm::ExecSpec;
use zero::cli::{
    CertifiedArtifact, CompileTarget, compile_and_verify_function, run_elf_exec_atomic,
};
use zero::ir::{
    ArchProfile, CmpKind, ElemTy, Function, NodeId, Op, RegionId, RegionKind, RvsdgModule,
    ValueDomain,
};
use zero::opt::prove_and_optimize;
use zero::tcb::verify_all;

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn ref_theta_distributive_mix(a: i64, b: i64, c: i64, iters: i64) -> i64 {
    let mut i: i64 = 0;
    let mut acc: i64 = 0;
    let mut x: i64 = a;
    let mut y: i64 = b;
    let mut k: i64 = c;
    while i < iters {
        let t1 = x.wrapping_mul(k).wrapping_add(y.wrapping_mul(k));
        let z = (x ^ x) | (x & x);
        let t2 = z.wrapping_sub(z).wrapping_add(t1);
        let t3 = (t2 ^ 0).wrapping_add(k.wrapping_mul(3).wrapping_add(k.wrapping_mul(5)));
        acc = acc.wrapping_add(t3);
        x = x.wrapping_add(1);
        y = y.wrapping_add(3);
        k = k ^ (i & 7);
        i = i.wrapping_add(1);
    }
    acc
}

fn push_body_theta(
    f: &mut Function,
    parent: RegionId,
    in_i: NodeId,
    in_acc: NodeId,
    in_x: NodeId,
    in_y: NodeId,
    in_k: NodeId,
    in_iters: NodeId,
) -> NodeId {
    let state_tys = [
        ElemTy::I64,
        ElemTy::I64,
        ElemTy::I64,
        ElemTy::I64,
        ElemTy::I64,
        ElemTy::I64,
    ];
    let body = f.new_region(parent, RegionKind::ThetaBody { theta_node: 0 });
    let bi = f.add_region_arg(body, ElemTy::I64, None);
    let bacc = f.add_region_arg(body, ElemTy::I64, None);
    let bx = f.add_region_arg(body, ElemTy::I64, None);
    let by = f.add_region_arg(body, ElemTy::I64, None);
    let bk = f.add_region_arg(body, ElemTy::I64, None);
    let biters = f.add_region_arg(body, ElemTy::I64, None);

    let c0 = f.push_node(body, ElemTy::I64, Op::ConstInt(0));
    let c1 = f.push_node(body, ElemTy::I64, Op::ConstInt(1));
    let c3 = f.push_node(body, ElemTy::I64, Op::ConstInt(3));
    let c5 = f.push_node(body, ElemTy::I64, Op::ConstInt(5));
    let c7 = f.push_node(body, ElemTy::I64, Op::ConstInt(7));

    // Distributive and bitwise algebraic redundancies inside the hot loop.
    let xk = f.push_node(body, ElemTy::I64, Op::Mul(bx, bk));
    let yk = f.push_node(body, ElemTy::I64, Op::Mul(by, bk));
    let t1 = f.push_node(body, ElemTy::I64, Op::Add(xk, yk));

    let xx_xor = f.push_node(body, ElemTy::I64, Op::BitXor(bx, bx));
    let xx_and = f.push_node(body, ElemTy::I64, Op::BitAnd(bx, bx));
    let z = f.push_node(body, ElemTy::I64, Op::BitOr(xx_xor, xx_and));
    let zz = f.push_node(body, ElemTy::I64, Op::Sub(z, z));
    let t2 = f.push_node(body, ElemTy::I64, Op::Add(zz, t1));

    let t2_x0 = f.push_node(body, ElemTy::I64, Op::BitXor(t2, c0));
    let k3 = f.push_node(body, ElemTy::I64, Op::Mul(bk, c3));
    let k5 = f.push_node(body, ElemTy::I64, Op::Mul(bk, c5));
    let k8 = f.push_node(body, ElemTy::I64, Op::Add(k3, k5));
    let t3 = f.push_node(body, ElemTy::I64, Op::Add(t2_x0, k8));

    let next_acc = f.push_node(body, ElemTy::I64, Op::Add(bacc, t3));
    let next_x = f.push_node(body, ElemTy::I64, Op::Add(bx, c1));
    let next_y = f.push_node(body, ElemTy::I64, Op::Add(by, c3));
    let i_mask = f.push_node(body, ElemTy::I64, Op::BitAnd(bi, c7));
    let next_k = f.push_node(body, ElemTy::I64, Op::BitXor(bk, i_mask));
    let next_i = f.push_node(body, ElemTy::I64, Op::Add(bi, c1));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Lt, next_i, biters));

    f.set_results(
        body,
        vec![cont, next_i, next_acc, next_x, next_y, next_k, biters],
    );

    let th = f.push_node(
        parent,
        ElemTy::I64,
        Op::Theta {
            inputs: vec![in_i, in_acc, in_x, in_y, in_k, in_iters],
            body,
            output_tys: state_tys.to_vec(),
        },
    );
    f.regions[body].kind = RegionKind::ThetaBody { theta_node: th };
    f.push_node(parent, ElemTy::I64, Op::Project { owner: th, index: 1 })
}

fn build_theta_distributive_mix(with_zero_trip_gamma: bool) -> Function {
    let mut f = Function::new(if with_zero_trip_gamma {
        "theta_distributive_mix_guarded"
    } else {
        "theta_distributive_mix_dowhile"
    });
    let a = f.add_param("a", ElemTy::I64, ValueDomain::top());
    let b = f.add_param("b", ElemTy::I64, ValueDomain::top());
    let c = f.add_param("c", ElemTy::I64, ValueDomain::top());
    let iters = f.add_param("iters", ElemTy::I64, ValueDomain::top());

    let root = f.root_region;
    let c0 = f.push_node(root, ElemTy::I64, Op::ConstInt(0));

    let out = if !with_zero_trip_gamma {
        push_body_theta(&mut f, root, c0, c0, a, b, c, iters)
    } else {
        let pred = f.push_node(root, ElemTy::Bool, Op::Cmp(CmpKind::Gt, iters, c0));
        let br_false = f.new_region(
            root,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 0,
            },
        );
        let f_z = f.add_region_arg(br_false, ElemTy::I64, None);
        f.add_region_arg(br_false, ElemTy::I64, None);
        f.add_region_arg(br_false, ElemTy::I64, None);
        f.add_region_arg(br_false, ElemTy::I64, None);
        f.add_region_arg(br_false, ElemTy::I64, None);
        f.set_results(br_false, vec![f_z]);

        let br_true = f.new_region(
            root,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 1,
            },
        );
        let t_z = f.add_region_arg(br_true, ElemTy::I64, None);
        let t_a = f.add_region_arg(br_true, ElemTy::I64, None);
        let t_b = f.add_region_arg(br_true, ElemTy::I64, None);
        let t_c = f.add_region_arg(br_true, ElemTy::I64, None);
        let t_n = f.add_region_arg(br_true, ElemTy::I64, None);
        let acc = push_body_theta(&mut f, br_true, t_z, t_z, t_a, t_b, t_c, t_n);
        f.set_results(br_true, vec![acc]);

        let gm = f.push_node(
            root,
            ElemTy::I64,
            Op::Gamma {
                pred,
                inputs: vec![c0, a, b, c, iters],
                branches: vec![br_false, br_true],
                output_tys: vec![ElemTy::I64],
            },
        );
        f.regions[br_false].kind = RegionKind::GammaBranch {
            gamma_node: gm,
            branch_idx: 0,
        };
        f.regions[br_true].kind = RegionKind::GammaBranch {
            gamma_node: gm,
            branch_idx: 1,
        };
        f.push_node(
            root,
            ElemTy::I64,
            Op::Project {
                owner: gm,
                index: 0,
            },
        )
    };

    f.return_tys = vec![ElemTy::I64];
    f.set_results(root, vec![out]);
    f.validate().expect("constructed Theta RVSDG must validate");
    f
}

fn exec_x86_i64(tag: &str, func: &Function, args: &[i64]) -> i64 {
    let spec = ExecSpec {
        buf_inputs: Vec::new(),
        scalar_args: args.to_vec(),
        primary_out_buf: None,
        bench_iters: 1,
        exit_checksum: false,
        batch_blocks: 1,
    };
    let bundle = compile_and_verify_function(
        func,
        ArchProfile::X86_64Avx2,
        &CompileTarget::X86Exec(spec),
    )
    .expect("compile_and_verify_function X86Exec");
    let elf = match &bundle.artifact {
        CertifiedArtifact::X86Exec(c) => &c.elf_bytes,
        _ => panic!("expected X86Exec artifact"),
    };
    let (stdout, dur) = run_elf_exec_atomic(tag, elf).expect("run_elf_exec_atomic");
    assert!(
        dur.as_secs() < 5,
        "X86Exec exceeded 5s budget on {tag}: {dur:?}"
    );
    assert!(
        stdout.len() >= 8,
        "X86Exec stdout too short ({} bytes)",
        stdout.len()
    );
    i64::from_le_bytes(stdout[..8].try_into().expect("8-byte stdout"))
}

fn verify_object_and_tcb(func: &Function, max_bytes: usize, max_insns: usize) -> (usize, usize) {
    let opt = prove_and_optimize(func, ArchProfile::X86_64Avx2).expect("prove_and_optimize");
    assert_eq!(opt.reg_map.spills, 0, "expected 0 total spills");
    assert_eq!(opt.reg_map.hot_spills, 0, "expected 0 hot spills");

    let bundle =
        compile_and_verify_function(func, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)
            .expect("compile_and_verify_function X86Object");
    let compiled = match &bundle.artifact {
        CertifiedArtifact::X86Object(c) => c,
        _ => panic!("expected X86Object artifact"),
    };

    let in_mod = RvsdgModule::single(func.clone());
    let opt_mod = RvsdgModule::single(bundle.opt.optimized.func.clone());
    let proof = verify_all(
        &in_mod,
        &opt_mod,
        &bundle.opt.pre_fixpoint.witness,
        &bundle.opt.trace,
        &compiled.witness,
    )
    .expect("tcb::verify_all must pass");
    assert!(proof.blocks_checked > 0, "expected checked basic blocks");
    assert!(proof.code_bytes_checked > 0, "expected checked code bytes");

    let code_bytes = compiled.code_bytes.len();
    let direct_insns = compiled.direct_insns;
    eprintln!(
        "BENCH_LAW fn={} code_bytes={} direct_insns={} spills={} tcb_ns={}",
        func.name, code_bytes, direct_insns, bundle.opt.reg_map.spills, bundle.tcb_check_ns
    );
    assert!(
        code_bytes <= max_bytes,
        "code size regression on {}: {code_bytes} > {max_bytes}",
        func.name
    );
    assert!(
        direct_insns <= max_insns,
        "insn count regression on {}: {direct_insns} > {max_insns}",
        func.name
    );
    (code_bytes, direct_insns)
}

#[test]
fn theta_loop_distributive_and_bitwise_tcb_and_live_x86_exec_parity() {
    let func = build_theta_distributive_mix(false);
    let (bytes, insns) = verify_object_and_tcb(&func, 256, 72);
    assert!(bytes > 0 && insns > 0);

    let mut rng = SplitMix64::new(0xD1B5_4A32_D192_ED03);
    let mut prev_out: Option<i64> = None;
    let mut saw_distinct = false;

    for v in 0..12u32 {
        let a = rng.next_u64() as i64;
        let b = rng.next_u64() as i64;
        let c = rng.next_u64() as i64;
        let iters = match v {
            0 => 1,
            1 => 7,
            2 => 16,
            _ => 1 + (rng.next_u64() % 128) as i64,
        };
        let args = [a, b, c, iters];
        let eval_out = func.eval(&args, &mut []).expect("Function::eval")[0];
        let ref_out = ref_theta_distributive_mix(a, b, c, iters);
        let x86_out = exec_x86_i64("v0439_dowhile", &func, &args);

        assert_eq!(eval_out, ref_out, "eval vs ref mismatch on v={v}");
        assert_eq!(x86_out, eval_out, "X86Exec vs eval mismatch on v={v}");
        if let Some(prev) = prev_out
            && prev != x86_out
        {
            saw_distinct = true;
        }
        prev_out = Some(x86_out);
    }
    assert!(saw_distinct, "expected distinct SplitMix64 outputs");

    // Counterfactual sensitivity across input state and trip count.
    let s1 = exec_x86_i64("v0439_cf_s1", &func, &[13, 29, 7, 1024]);
    let s2 = exec_x86_i64("v0439_cf_s2", &func, &[14, 29, 7, 1024]);
    let s3 = exec_x86_i64("v0439_cf_s3", &func, &[13, 29, 7, 1022]);
    assert_ne!(s1, s2, "perturbing `a` must change Theta output");
    assert_ne!(s1, s3, "perturbing `iters` must change Theta output");
}

#[test]
fn theta_loop_guarded_zero_trip_and_boundary_parity() {
    let func = build_theta_distributive_mix(true);
    let (bytes, insns) = verify_object_and_tcb(&func, 320, 88);
    assert!(bytes > 0 && insns > 0);

    let cases: &[[i64; 4]] = &[
        [13, 29, 7, 0],
        [13, 29, 7, -5],
        [13, 29, 7, 1],
        [13, 29, 7, 7],
        [13, 29, 7, 64],
        [i64::MAX, i64::MIN, -1, 17],
        [0, 0, 0, 12],
    ];
    for (idx, args) in cases.iter().enumerate() {
        let eval_out = func.eval(args, &mut []).expect("Function::eval")[0];
        let ref_out = ref_theta_distributive_mix(args[0], args[1], args[2], args[3]);
        let x86_out = exec_x86_i64("v0439_guarded", &func, args);
        assert_eq!(eval_out, ref_out, "eval vs ref mismatch on case {idx}");
        assert_eq!(x86_out, eval_out, "X86Exec vs eval mismatch on case {idx}");
    }

    let zero_trip = exec_x86_i64("v0439_zero_trip", &func, &[13, 29, 7, 0]);
    let nonzero_trip = exec_x86_i64("v0439_nonzero_trip", &func, &[13, 29, 7, 1024]);
    assert_eq!(zero_trip, 0, "iters == 0 must return initial acc == 0");
    assert_ne!(zero_trip, nonzero_trip, "zero vs non-zero trip must differ");
}

#[test]
fn theta_loop_opt_eval_equivalence_over_splitmix64_and_counterfactuals() {
    let func = build_theta_distributive_mix(true);
    let opt = prove_and_optimize(&func, ArchProfile::X86_64Avx2).expect("prove_and_optimize");
    opt.optimized
        .func
        .validate()
        .expect("optimized IR must validate");

    let mut rng = SplitMix64::new(0x9E37_79B9_7F4A_7C15);
    for v in 0..32u32 {
        let a = rng.next_u64() as i64;
        let b = rng.next_u64() as i64;
        let c = rng.next_u64() as i64;
        let iters = match v {
            0 => 0,
            1 => -1,
            2 => 1,
            _ => (rng.next_u64() % 200) as i64,
        };
        let args = [a, b, c, iters];
        let orig = func.eval(&args, &mut []).expect("orig eval")[0];
        let opt_val = opt.optimized.func.eval(&args, &mut []).expect("opt eval")[0];
        let ref_val = ref_theta_distributive_mix(a, b, c, iters);
        assert_eq!(orig, ref_val, "orig vs ref mismatch on v={v}");
        assert_eq!(opt_val, orig, "opt vs orig mismatch on v={v}");
    }

    let base = opt
        .optimized
        .func
        .eval(&[13, 29, 7, 11], &mut [])
        .expect("base eval")[0];
    let flipped_k = opt
        .optimized
        .func
        .eval(&[13, 29, 6, 11], &mut [])
        .expect("flipped_k eval")[0];
    let shorter = opt
        .optimized
        .func
        .eval(&[13, 29, 7, 3], &mut [])
        .expect("shorter eval")[0];
    assert_ne!(base, flipped_k, "perturbing `k` must change optimized eval");
    assert_ne!(base, shorter, "perturbing `iters` must change optimized eval");
}
