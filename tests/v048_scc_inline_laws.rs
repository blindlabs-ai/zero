//! Gate `G-SCC`: `v0.4.8` Wave-1 Cone `V48-1` Pure-DAG Interprocedural SCC Fusion Laws.

#![forbid(unsafe_code)]

use zero::ir::host_effect::fnv1a_u16;
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, CmpKind, ElemTy, Function, HostOracle, Op, RegionKind,
    RvsdgModule, SideCondition, ValueDomain, ZeroStubOracle,
};
use zero::opt::prove_and_optimize;
use zero::opt::scc_inline::{InlineBudget, inline_pure_dag};
use zero::opt::verify_function;
use zero::tcb::check_rewrites;

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn mk_buf_decl(
    id: u8,
    name: &str,
    access: BufAccess,
    elem_ty: ElemTy,
    alias_group: u16,
) -> BufDecl {
    BufDecl {
        id,
        name: name.to_owned(),
        access,
        elem_ty,
        lanes: 0,
        static_len: Some(8),
        domain: elem_ty.natural_domain(),
        pre_init: true,
        alias_group,
    }
}

fn add_buf_param(
    f: &mut Function,
    name: &str,
    access: BufAccess,
    elem_ty: ElemTy,
    alias_group: u16,
) -> u8 {
    let bid = f.add_buf(mk_buf_decl(0, name, access, elem_ty, alias_group));
    let _p = f.add_param(name, ElemTy::Ptr, ValueDomain::top());
    if let Some(last) = f.params.last_mut() {
        last.buf = Some(bid);
    }
    bid
}

/// Callee `leaf_mix(x: u32) -> u32`: pure `Gamma` + arithmetic.
fn build_leaf_mix() -> Function {
    let mut f = Function::new("leaf_mix");
    f.return_tys = vec![ElemTy::U32];
    let root = f.root_region;
    let x = f.add_param(
        "x",
        ElemTy::U32,
        ValueDomain::range(0, i128::from(u32::MAX)),
    );
    let _m = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    let c10 = f.push_node(root, ElemTy::U32, Op::ConstInt(10));
    let pred = f.push_node(root, ElemTy::Bool, Op::Cmp(CmpKind::Ult, x, c10));

    let br0 = f.new_region(root, RegionKind::Root);
    let a0 = f.add_region_arg(br0, ElemTy::U32, None);
    let k3 = f.push_node(br0, ElemTy::U32, Op::ConstInt(3));
    let r0 = f.push_node(br0, ElemTy::U32, Op::Add(a0, k3));
    f.set_results(br0, vec![r0]);

    let br1 = f.new_region(root, RegionKind::Root);
    let a1 = f.add_region_arg(br1, ElemTy::U32, None);
    let k7 = f.push_node(br1, ElemTy::U32, Op::ConstInt(7));
    let r1 = f.push_node(br1, ElemTy::U32, Op::BitXor(a1, k7));
    f.set_results(br1, vec![r1]);

    let g = f.push_node(
        root,
        ElemTy::U32,
        Op::Gamma {
            pred,
            inputs: vec![x],
            branches: vec![br1, br0],
            output_tys: vec![ElemTy::U32],
        },
    );
    let proj = f.push_node(root, ElemTy::U32, Op::Project { owner: g, index: 0 });
    f.set_results(root, vec![proj]);
    f.validate().expect("valid leaf_mix");
    f
}

/// Depth-1 callee `mid_theta_accum(out: &mut [u32], inp: &[u32], seed: u32) -> u32`:
/// contains `Op::Theta`, `BufAccess::MutNoAlias` + `ReadOnly`, and calls `leaf_mix`.
fn build_mid_theta_accum() -> Function {
    let mut f = Function::new("mid_theta_accum");
    f.return_tys = vec![ElemTy::U32];
    let out_buf = add_buf_param(&mut f, "out", BufAccess::MutNoAlias, ElemTy::U32, 1);
    let in_buf = add_buf_param(&mut f, "inp", BufAccess::ReadOnly, ElemTy::U32, 0);
    let seed = f.add_param(
        "seed",
        ElemTy::U32,
        ValueDomain::range(0, i128::from(u32::MAX)),
    );

    let root = f.root_region;
    let mem0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    let c0 = f.push_node(root, ElemTy::U64, Op::ConstInt(0));
    let c8 = f.push_node(root, ElemTy::U64, Op::ConstInt(8));

    let body = f.new_region(root, RegionKind::ThetaBody { theta_node: 0 });
    let bi = f.add_region_arg(body, ElemTy::U64, None);
    let bn = f.add_region_arg(body, ElemTy::U64, None);
    let bacc = f.add_region_arg(body, ElemTy::U32, None);
    let bmem = f.add_region_arg(body, ElemTy::MemToken, None);

    let ld = f.push_node(
        body,
        ElemTy::U32,
        Op::Load {
            mem: bmem,
            buf: in_buf,
            idx: bi,
        },
    );
    let leaf_tag = fnv1a_u16("leaf_mix");
    let mixed = f.push_node(
        body,
        ElemTy::U32,
        Op::HostEffect {
            mem: bmem,
            op_tag: leaf_tag,
            args: vec![ld],
        },
    );
    let mixed_mem = f.push_node(
        body,
        ElemTy::MemToken,
        Op::HostEffect {
            mem: bmem,
            op_tag: leaf_tag,
            args: vec![mixed],
        },
    );
    let sum = f.push_node(body, ElemTy::U32, Op::Add(bacc, mixed));
    let st = f.push_node(
        body,
        ElemTy::MemToken,
        Op::Store {
            mem: mixed_mem,
            buf: out_buf,
            idx: bi,
            val: sum,
        },
    );
    let one = f.push_node(body, ElemTy::U64, Op::ConstInt(1));
    let next_i = f.push_node(body, ElemTy::U64, Op::Add(bi, one));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, bn));
    f.set_results(body, vec![cont, next_i, bn, sum, st]);

    let theta = f.push_node(
        root,
        ElemTy::U64,
        Op::Theta {
            inputs: vec![c0, c8, seed, mem0],
            body,
            output_tys: vec![ElemTy::U64, ElemTy::U64, ElemTy::U32, ElemTy::MemToken],
        },
    );
    f.regions[body].kind = RegionKind::ThetaBody { theta_node: theta };
    let res_sum = f.push_node(
        root,
        ElemTy::U32,
        Op::Project {
            owner: theta,
            index: 2,
        },
    );
    let _res_mem = f.push_node(
        root,
        ElemTy::MemToken,
        Op::Project {
            owner: theta,
            index: 3,
        },
    );
    f.set_results(root, vec![res_sum]);
    f.validate().expect("valid mid_theta_accum");
    f
}

/// Entry caller invoking `mid_theta_accum` via `Op::HostEffect` + companion `MemToken` barrier.
fn build_entry_caller() -> Function {
    let mut f = Function::new("entry_kernel");
    f.return_tys = vec![ElemTy::U32];
    let dst = add_buf_param(&mut f, "dst", BufAccess::MutNoAlias, ElemTy::U32, 2);
    let src = add_buf_param(&mut f, "src", BufAccess::ReadOnly, ElemTy::U32, 3);
    let seed = f.add_param(
        "seed",
        ElemTy::U32,
        ValueDomain::range(0, i128::from(u32::MAX)),
    );

    let root = f.root_region;
    let mem0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    let p_dst = f.push_node(root, ElemTy::Ptr, Op::BufPtr(dst));
    let p_src = f.push_node(root, ElemTy::Ptr, Op::BufPtr(src));
    let mid_tag = fnv1a_u16("mid_theta_accum");
    let call_val = f.push_node(
        root,
        ElemTy::U32,
        Op::HostEffect {
            mem: mem0,
            op_tag: mid_tag,
            args: vec![p_dst, p_src, seed],
        },
    );
    let call_mem = f.push_node(
        root,
        ElemTy::MemToken,
        Op::HostEffect {
            mem: mem0,
            op_tag: mid_tag,
            args: vec![call_val],
        },
    );
    let c0 = f.push_node(root, ElemTy::U64, Op::ConstInt(0));
    let ld0 = f.push_node(
        root,
        ElemTy::U32,
        Op::Load {
            mem: call_mem,
            buf: dst,
            idx: c0,
        },
    );
    let out = f.push_node(root, ElemTy::U32, Op::Add(call_val, ld0));
    f.set_results(root, vec![out]);
    f.validate().expect("valid entry_kernel");
    f
}

struct ModuleHostOracle {
    last_ret: i64,
}

impl HostOracle for ModuleHostOracle {
    fn invoke(&mut self, op_tag: u16, args: &[i64], bufs: &mut [Vec<u8>]) -> i64 {
        if op_tag == fnv1a_u16("mid_theta_accum") && args.len() == 3 {
            let mut acc = args[2] as u32;
            for i in 0..8usize {
                let off = i * 4;
                let v = u32::from_le_bytes(bufs[1][off..off + 4].try_into().unwrap());
                let mixed = if v < 10 { v.wrapping_add(3) } else { v ^ 7 };
                acc = acc.wrapping_add(mixed);
                bufs[0][off..off + 4].copy_from_slice(&acc.to_le_bytes());
            }
            self.last_ret = i64::from(acc);
            self.last_ret
        } else if op_tag == fnv1a_u16("mid_theta_accum") && args.len() == 1 {
            self.last_ret
        } else {
            0
        }
    }
}

fn build_two_mut_callee() -> Function {
    let mut f = Function::new("two_mut_copy");
    let b0 = add_buf_param(&mut f, "a", BufAccess::MutNoAlias, ElemTy::U32, 1);
    let b1 = add_buf_param(&mut f, "b", BufAccess::MutNoAlias, ElemTy::U32, 2);
    let root = f.root_region;
    let m0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    let c0 = f.push_node(root, ElemTy::U64, Op::ConstInt(0));
    let v0 = f.push_node(
        root,
        ElemTy::U32,
        Op::Load {
            mem: m0,
            buf: b0,
            idx: c0,
        },
    );
    let k1 = f.push_node(root, ElemTy::U32, Op::ConstInt(1));
    let v1 = f.push_node(root, ElemTy::U32, Op::Add(v0, k1));
    let _m1 = f.push_node(
        root,
        ElemTy::MemToken,
        Op::Store {
            mem: m0,
            buf: b1,
            idx: c0,
            val: v1,
        },
    );
    f.set_results(root, Vec::new());
    f.validate().expect("valid two_mut_copy");
    f
}

fn build_two_mut_caller(alias_group_b: u16, pass_same_buf: bool) -> Function {
    let mut f = Function::new("two_mut_caller");
    f.return_tys = vec![ElemTy::U32];
    let b0 = add_buf_param(&mut f, "x", BufAccess::MutNoAlias, ElemTy::U32, 1);
    let b1 = add_buf_param(
        &mut f,
        "y",
        BufAccess::MutNoAlias,
        ElemTy::U32,
        alias_group_b,
    );
    let root = f.root_region;
    let m0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    let p0 = f.push_node(root, ElemTy::Ptr, Op::BufPtr(b0));
    let p1 = f.push_node(
        root,
        ElemTy::Ptr,
        Op::BufPtr(if pass_same_buf { b0 } else { b1 }),
    );
    let tag = fnv1a_u16("two_mut_copy");
    let m1 = f.push_node(
        root,
        ElemTy::MemToken,
        Op::HostEffect {
            mem: m0,
            op_tag: tag,
            args: vec![p0, p1],
        },
    );
    let c0 = f.push_node(root, ElemTy::U64, Op::ConstInt(0));
    let out = f.push_node(
        root,
        ElemTy::U32,
        Op::Load {
            mem: m1,
            buf: b1,
            idx: c0,
        },
    );
    f.set_results(root, vec![out]);
    f.validate().expect("valid two_mut_caller");
    f
}

#[test]
fn good_pure_dag_buf_theta_inline_parity_and_tcb_isomorphism() {
    let in_mod = RvsdgModule {
        name: "wp_scc_test".to_owned(),
        functions: vec![
            build_leaf_mix(),
            build_mid_theta_accum(),
            build_entry_caller(),
        ],
        entry: 2,
    };
    let mut off_mod = in_mod.clone();
    let off_w = inline_pure_dag(
        &mut off_mod,
        2,
        InlineBudget {
            max_depth: 0,
            ..InlineBudget::default()
        },
    )
    .expect("ablation off");
    assert_eq!(off_w.calls_eliminated, 0);

    let mut opt_mod = in_mod.clone();
    let witness =
        inline_pure_dag(&mut opt_mod, 2, InlineBudget::default()).expect("inline_pure_dag");
    assert_ne!(off_w.calls_eliminated, witness.calls_eliminated);
    assert!(witness.calls_eliminated >= 2);
    assert!(witness.host_effects_dissolved >= 2);
    assert_eq!(witness.max_depth_used, 2);

    let entry_opt = &opt_mod.functions[2];
    assert!(
        !entry_opt
            .nodes
            .iter()
            .any(|n| matches!(n.op, Op::HostEffect { .. })),
        "all pure-DAG HostEffects dissolved in entry"
    );

    let pre_fix = verify_function(&in_mod.functions[2]).expect("verify_function entry");
    let tcb_ok = check_rewrites(&in_mod, &opt_mod, &pre_fix.witness, &witness.trace);
    assert!(
        tcb_ok.is_ok(),
        "full O(|V_g|) TCB isomorphism failed: {tcb_ok:?}"
    );

    let post_opt =
        prove_and_optimize(entry_opt, ArchProfile::X86_64Avx2).expect("post prove_and_optimize");
    assert!(!post_opt.optimized.func.nodes.is_empty());

    let mut rng = 0x5150_9911_CAFE_BEEFu64;
    let mut prev_out = None;
    for _ in 0..8 {
        let seed = (splitmix64(&mut rng) & 0xFFFF_FFFF) as i64;
        let src_vals: Vec<i64> = (0..8)
            .map(|_| i64::from((splitmix64(&mut rng) % 30) as u32))
            .collect();
        let mut orig_bufs = vec![vec![0i64; 8], src_vals.clone()];
        let mut opt_bufs = vec![vec![0i64; 8], src_vals];
        let mut oracle = ModuleHostOracle { last_ret: 0 };
        let orig_res = in_mod.functions[2]
            .eval_with_host(&[seed], &mut orig_bufs, &mut oracle)
            .expect("eval orig");
        let opt_res = entry_opt
            .eval_with_host(&[seed], &mut opt_bufs, &mut ZeroStubOracle)
            .expect("eval inlined");
        assert_eq!(orig_res, opt_res, "bit-exact scalar parity");
        assert_eq!(orig_bufs[0], opt_bufs[0], "bit-exact buffer parity");
        if let Some(p) = prev_out {
            assert_ne!(p, opt_res[0], "SplitMix64 counterfactual sensitivity");
        }
        prev_out = Some(opt_res[0]);
    }

    // L1i growth cap enforcement.
    let mut capped_mod = in_mod;
    let capped_w = inline_pure_dag(
        &mut capped_mod,
        2,
        InlineBudget {
            max_module_growth: 4,
            ..InlineBudget::default()
        },
    )
    .expect("capped inline");
    assert!(capped_w.nodes_added <= 4);
    assert_eq!(capped_w.calls_eliminated, 0);
}

#[test]
fn sin_mutated_callee_aliased_buf_map_and_recursive_scc_rejected() {
    // 1. Mutated 1-node callee splice rejected by full O(|V_g|) check_rewrites.
    let in_mod = RvsdgModule {
        name: "sin_test".to_owned(),
        functions: vec![build_two_mut_callee(), build_two_mut_caller(2, false)],
        entry: 1,
    };
    let mut opt_mod = in_mod.clone();
    let witness =
        inline_pure_dag(&mut opt_mod, 1, InlineBudget::default()).expect("inline two_mut");
    assert_eq!(witness.calls_eliminated, 1);
    let safety = verify_function(&in_mod.functions[1])
        .expect("safety")
        .witness;
    let good_res = check_rewrites(&in_mod, &opt_mod, &safety, &witness.trace);
    assert!(good_res.is_ok(), "GOOD check_rewrites failed: {good_res:?}");

    let mut mutated_opt = opt_mod.clone();
    let add_idx = mutated_opt.functions[1]
        .nodes
        .iter()
        .position(|n| matches!(n.op, Op::Add(..)))
        .expect("spliced Add node");
    if let Op::Add(a, b) = mutated_opt.functions[1].nodes[add_idx].op {
        mutated_opt.functions[1].nodes[add_idx].op = Op::Sub(a, b);
    }
    let mutated_res = check_rewrites(&in_mod, &mutated_opt, &safety, &witness.trace);
    assert!(
        mutated_res.is_err(),
        "1-node mutated splice must fail TCB check"
    );
    assert_ne!(good_res.is_ok(), mutated_res.is_ok());

    // 2. Aliased MutNoAlias buf_map rejected by both inliner and TCB checker.
    let mut alias_mod_same = RvsdgModule {
        name: "alias_same".to_owned(),
        functions: vec![build_two_mut_callee(), build_two_mut_caller(2, true)],
        entry: 1,
    };
    let alias_w =
        inline_pure_dag(&mut alias_mod_same, 1, InlineBudget::default()).expect("alias same");
    assert_eq!(alias_w.calls_eliminated, 0);
    assert_ne!(witness.calls_eliminated, alias_w.calls_eliminated);

    let mut forged_trace = witness.trace.clone();
    for sc in &mut forged_trace.steps[0].side_conditions {
        if let SideCondition::PureCalleeSite { buf_map, .. } = sc {
            *buf_map = vec![(0, 0), (1, 0)];
        }
    }
    let aliased_res = check_rewrites(&in_mod, &opt_mod, &safety, &forged_trace);
    assert!(
        aliased_res.is_err(),
        "aliased MutNoAlias buf_map must fail TCB check"
    );
    assert_ne!(good_res.is_ok(), aliased_res.is_ok());

    // 3. Recursive SCC rejected by both inliner and TCB checker.
    let mut rec = Function::new("rec_fn");
    rec.return_tys = vec![ElemTy::U32];
    let rx = rec.add_param(
        "x",
        ElemTy::U32,
        ValueDomain::range(0, i128::from(u32::MAX)),
    );
    let rm = rec.push_node(rec.root_region, ElemTy::MemToken, Op::MemInit);
    let rtag = fnv1a_u16("rec_fn");
    let rcall = rec.push_node(
        rec.root_region,
        ElemTy::U32,
        Op::HostEffect {
            mem: rm,
            op_tag: rtag,
            args: vec![rx],
        },
    );
    rec.set_results(rec.root_region, vec![rcall]);
    rec.validate().expect("valid rec_fn");

    let mut caller = Function::new("rec_caller");
    caller.return_tys = vec![ElemTy::U32];
    let cx = caller.add_param(
        "x",
        ElemTy::U32,
        ValueDomain::range(0, i128::from(u32::MAX)),
    );
    let cm = caller.push_node(caller.root_region, ElemTy::MemToken, Op::MemInit);
    let ccall = caller.push_node(
        caller.root_region,
        ElemTy::U32,
        Op::HostEffect {
            mem: cm,
            op_tag: rtag,
            args: vec![cx],
        },
    );
    caller.set_results(caller.root_region, vec![ccall]);
    caller.validate().expect("valid rec_caller");

    let mut rec_mod = RvsdgModule {
        name: "rec_mod".to_owned(),
        functions: vec![rec, caller],
        entry: 1,
    };
    let rec_w = inline_pure_dag(&mut rec_mod, 1, InlineBudget::default()).expect("rec_mod");
    assert_eq!(rec_w.calls_eliminated, 0);

    let mut forged_rec = witness.trace.clone();
    for sc in &mut forged_rec.steps[0].side_conditions {
        if let SideCondition::PureCalleeSite { callee_fid, .. } = sc {
            *callee_fid = 1;
        }
    }
    let rec_res = check_rewrites(&in_mod, &opt_mod, &safety, &forged_rec);
    assert!(
        rec_res.is_err(),
        "recursive callee_fid == caller_fid must fail TCB check"
    );
    assert_ne!(good_res.is_ok(), rec_res.is_ok());
}

#[test]
fn sin_one_field_op_attr_mutation_and_two_hop_mutual_cycle_rejected() {
    use zero::ir::closed_loop::function_structural_hash;

    // 1. 1-field Op mutation (CmpKind) and node attr mutation (checked_overflow) rejected.
    let in_mod = RvsdgModule {
        name: "attr_mut_test".to_owned(),
        functions: vec![
            build_leaf_mix(),
            build_mid_theta_accum(),
            build_entry_caller(),
        ],
        entry: 2,
    };
    let mut opt_mod = in_mod.clone();
    let witness = inline_pure_dag(&mut opt_mod, 2, InlineBudget::default()).expect("inline k2");
    let safety = verify_function(&in_mod.functions[2])
        .expect("safety")
        .witness;
    let good_res = check_rewrites(&in_mod, &opt_mod, &safety, &witness.trace);
    assert!(
        good_res.is_ok(),
        "GOOD K=2 check_rewrites failed: {good_res:?}"
    );

    let mut cmp_mut = opt_mod.clone();
    let cmp_idx = cmp_mut.functions[2]
        .nodes
        .iter()
        .position(|n| matches!(n.op, Op::Cmp(CmpKind::Ult, ..)))
        .expect("spliced Cmp(Ult)");
    if let Op::Cmp(_, a, b) = cmp_mut.functions[2].nodes[cmp_idx].op {
        cmp_mut.functions[2].nodes[cmp_idx].op = Op::Cmp(CmpKind::Ule, a, b);
    }
    let cmp_res = check_rewrites(&in_mod, &cmp_mut, &safety, &witness.trace);
    assert!(cmp_res.is_err(), "flipped CmpKind must fail TCB check");
    assert_ne!(good_res.is_ok(), cmp_res.is_ok());

    let mut ovf_mut = opt_mod.clone();
    let add_idx = ovf_mut.functions[2]
        .nodes
        .iter()
        .rposition(|n| matches!(n.op, Op::Add(..)))
        .expect("spliced Add");
    ovf_mut.functions[2].nodes[add_idx].checked_overflow =
        !ovf_mut.functions[2].nodes[add_idx].checked_overflow;
    let ovf_res = check_rewrites(&in_mod, &ovf_mut, &safety, &witness.trace);
    assert!(
        ovf_res.is_err(),
        "flipped checked_overflow must fail TCB check"
    );
    assert_ne!(good_res.is_ok(), ovf_res.is_ok());

    // 2. 2-hop mutual-recursion cycle A -> B -> C -> B rejected by both inliner and TCB checker.
    let mk_call_fn = |name: &str, callee: &str| {
        let mut f = Function::new(name);
        f.return_tys = vec![ElemTy::U32];
        let x = f.add_param(
            "x",
            ElemTy::U32,
            ValueDomain::range(0, i128::from(u32::MAX)),
        );
        let m = f.push_node(f.root_region, ElemTy::MemToken, Op::MemInit);
        let c = f.push_node(
            f.root_region,
            ElemTy::U32,
            Op::HostEffect {
                mem: m,
                op_tag: fnv1a_u16(callee),
                args: vec![x],
            },
        );
        f.set_results(f.root_region, vec![c]);
        f.validate().expect("valid call fn");
        f
    };
    let mut cyc_mod = RvsdgModule {
        name: "mutual_cycle".to_owned(),
        functions: vec![
            mk_call_fn("fn_c", "fn_b"),
            mk_call_fn("fn_b", "fn_c"),
            mk_call_fn("fn_a", "fn_b"),
        ],
        entry: 2,
    };
    let cyc_w = inline_pure_dag(&mut cyc_mod, 2, InlineBudget::default()).expect("mutual cycle");
    assert_eq!(cyc_w.calls_eliminated, 0);

    let mut opt_cyc = cyc_mod.clone();
    let a_mem0 = 1usize;
    let a_arg0 = 0usize;
    let a_call = 2usize;
    let root_r = opt_cyc.functions[2].root_region;
    let dummy_ret = opt_cyc.functions[2].push_node(root_r, ElemTy::U32, Op::ConstInt(1));
    opt_cyc.functions[2].set_results(root_r, vec![dummy_ret]);

    let b_hash = function_structural_hash(&cyc_mod.functions[1]);
    let c_hash = function_structural_hash(&cyc_mod.functions[0]);
    let mk_site = |fid: usize, hash: u64| SideCondition::PureCalleeSite {
        callee_fid: fid,
        callee_hash: hash,
        arg_count: 1,
        buf_count: 0,
        mem_in: a_mem0,
        mem_out: a_mem0,
        target_region: opt_cyc.functions[2].root_region,
        buf_map: Vec::new(),
        node_map: vec![(0, a_arg0), (1, a_mem0), (2, dummy_ret)],
    };
    let cyc_trace = zero::ir::RewriteTrace {
        steps: vec![zero::ir::RewriteStep {
            region: cyc_mod.functions[2].root_region,
            before_node: a_call,
            after_node: dummy_ret,
            axiom: zero::ir::AxiomId::PureDagInline,
            side_conditions: vec![mk_site(1, b_hash), mk_site(0, c_hash), mk_site(1, b_hash)],
        }],
    };
    let cyc_safety = verify_function(&cyc_mod.functions[2])
        .expect("cyc safety")
        .witness;
    let cyc_res = check_rewrites(&cyc_mod, &opt_cyc, &cyc_safety, &cyc_trace);
    assert!(
        cyc_res.is_err(),
        "2-hop mutual-recursion witness A->B->C->B must fail TCB check"
    );
    assert_ne!(good_res.is_ok(), cyc_res.is_ok());
}
