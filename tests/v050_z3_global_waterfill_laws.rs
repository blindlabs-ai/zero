//! Wave `v0.5.0` Lane Z3 Executable Laws:
//! - Law 1: True `arXiv:2609.40127` marginal-utility water-filling (`allocate_l1i_marginal_utility_budgets`)
//!   with exact 256-bit integer cross-multiplication outperforms static-weight `allocate_l1i_mv_budgets`,
//!   satisfies permutation invariance, respects `MODULE_MULTI_VERSION_L1I_CAP_BYTES` with zero Tier-0
//!   evictions, and prioritizes tiny hot callers over cold bloated callers in `inline_module_pure_leaves_scc_budgeted`.
//! - Law 2: Live top-down SCC `verified_arg_domains` + `verified_buf_min_lens` propagation discharges
//!   division/bounds obligations on internal callees (`Direct` vs `GuardedBailout`), while failing closed
//!   to conservative top/empty for externally exported (`m.entry`) or unbounded call sites (`assert_ne!`).
//! - Law 3: Zero-regression scalar-vs-SIMD competition in `lower_cand` picks `0D` scalar on tiny trip
//!   counts and packed SIMD on large trip counts (`assert_ne!`), while preserving `0%` CT rename evasion.

#![forbid(unsafe_code)]

use zero::asm::target::TargetCpu;
use zero::cli::closed_loop::{
    compile_function_with_context, compile_module_scc_closed_loop, is_crypto_or_ct_candidate,
};
use zero::fe::parse_rust_kernel;
use zero::ir::host_effect::fnv1a_u16;
use zero::ir::{
    BufAccess, BufDecl, CmpKind, DeterministicCounterProfile, ElemTy, Function, IrVariantId,
    MODULE_MULTI_VERSION_L1I_CAP_BYTES, MarginalUtilityPoint, MarginalUtilityReq, Op, RegionKind,
    RvsdgModule, SccCallContext, SccGroup, ValueDomain, allocate_l1i_marginal_utility_budgets,
    allocate_l1i_mv_budgets,
};
use zero::opt::leaf_inline::inline_module_pure_leaves_scc_budgeted;

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn eval_savings(reqs: &[MarginalUtilityReq], grants: &[(usize, usize)]) -> u128 {
    let mut total = 0u128;
    for req in reqs {
        let granted = grants
            .iter()
            .find(|&&(k, _)| k == req.key)
            .map_or(0, |&(_, b)| b);
        let tier0 = req
            .points
            .iter()
            .filter(|p| p.mv_delta == 0)
            .map(|p| p.expected_mc)
            .min()
            .unwrap_or(0);
        let best_mc = req
            .points
            .iter()
            .filter(|p| p.mv_delta <= granted)
            .map(|p| p.expected_mc)
            .min()
            .unwrap_or(tier0);
        total += u128::from(req.weight) * u128::from(tier0.saturating_sub(best_mc));
    }
    total
}

fn make_pure_mix(name: &str) -> Function {
    parse_rust_kernel(&format!(
        "pub fn {name}(x: u32) -> u32 {{ (x ^ 0x5Au32).wrapping_add(1u32) }}"
    ))
    .expect("mix")
}

fn make_cold_bloated_caller(name: &str, callee: &str) -> Function {
    let mut f = Function::new(name);
    f.return_tys = vec![ElemTy::U32];
    let root = f.root_region;
    let mut acc = f.add_param("x", ElemTy::U32, ValueDomain::top());
    let mem0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    let c1 = f.push_node(root, ElemTy::U32, Op::ConstInt(1));
    for _ in 0..80 {
        acc = f.push_node(root, ElemTy::U32, Op::Add(acc, c1));
    }
    let call_v = f.push_node(
        root,
        ElemTy::U32,
        Op::HostEffect {
            mem: mem0,
            op_tag: fnv1a_u16(callee),
            args: vec![acc],
        },
    );
    f.set_results(root, vec![call_v]);
    f.validate().expect("cold caller");
    f
}

fn make_hot_theta_caller(name: &str, callee: &str) -> Function {
    let mut f = Function::new(name);
    f.return_tys = vec![ElemTy::U32];
    let root = f.root_region;
    let x = f.add_param("x", ElemTy::U32, ValueDomain::top());
    let mem0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    let c0 = f.push_node(root, ElemTy::U64, Op::ConstInt(0));
    let c8 = f.push_node(root, ElemTy::U64, Op::ConstInt(8));

    let body = f.new_region(root, RegionKind::ThetaBody { theta_node: 0 });
    let b_i = f.add_region_arg(body, ElemTy::U64, None);
    let b_acc = f.add_region_arg(body, ElemTy::U32, None);
    let b_mem = f.add_region_arg(body, ElemTy::MemToken, None);
    let next_acc = f.push_node(
        body,
        ElemTy::U32,
        Op::HostEffect {
            mem: b_mem,
            op_tag: fnv1a_u16(callee),
            args: vec![b_acc],
        },
    );
    let one = f.push_node(body, ElemTy::U64, Op::ConstInt(1));
    let next_i = f.push_node(body, ElemTy::U64, Op::Add(b_i, one));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, c8));
    f.set_results(body, vec![cont, next_i, next_acc, b_mem]);

    let th = f.push_node(
        root,
        ElemTy::U32,
        Op::Theta {
            inputs: vec![c0, x, mem0],
            body,
            output_tys: vec![ElemTy::U64, ElemTy::U32, ElemTy::MemToken],
        },
    );
    f.regions[body].kind = RegionKind::ThetaBody { theta_node: th };
    let out_v = f.push_node(
        root,
        ElemTy::U32,
        Op::Project {
            owner: th,
            index: 1,
        },
    );
    f.set_results(root, vec![out_v]);
    f.validate().expect("hot caller");
    f
}

#[test]
fn law1_marginal_utility_waterfill_beats_static_weight_and_budgeted_leaf_inline() {
    let frontiers = vec![
        MarginalUtilityReq {
            key: 0,
            weight: 10,
            points: vec![
                MarginalUtilityPoint {
                    mv_delta: 0,
                    expected_mc: 1_000,
                },
                MarginalUtilityPoint {
                    mv_delta: 256,
                    expected_mc: 980,
                },
            ],
        },
        MarginalUtilityReq {
            key: 1,
            weight: 9,
            points: vec![
                MarginalUtilityPoint {
                    mv_delta: 0,
                    expected_mc: 10_000,
                },
                MarginalUtilityPoint {
                    mv_delta: 128,
                    expected_mc: 1_000,
                },
                MarginalUtilityPoint {
                    mv_delta: 256,
                    expected_mc: 800,
                },
            ],
        },
        MarginalUtilityReq {
            key: 2,
            weight: 8,
            points: vec![
                MarginalUtilityPoint {
                    mv_delta: 0,
                    expected_mc: 8_000,
                },
                MarginalUtilityPoint {
                    mv_delta: 128,
                    expected_mc: 1_200,
                },
            ],
        },
    ];

    let cap = 256usize;
    let mu_grants = allocate_l1i_marginal_utility_budgets(&frontiers, cap);
    let mu_savings = eval_savings(&frontiers, &mu_grants);

    let static_reqs = vec![(0usize, 10u32, 256usize), (1, 9, 256), (2, 8, 128)];
    let static_grants = allocate_l1i_mv_budgets(&static_reqs, cap);
    let static_savings = eval_savings(&frontiers, &static_grants);

    assert_ne!(
        mu_savings, static_savings,
        "marginal-utility waterfill must diverge from static-weight allocation"
    );
    assert!(
        mu_savings > static_savings,
        "expected mu_savings ({mu_savings}) > static_savings ({static_savings})"
    );
    assert_eq!(mu_grants, vec![(0, 0), (1, 128), (2, 128)]);
    let total_granted: usize = mu_grants.iter().map(|&(_, g)| g).sum();
    assert!(total_granted <= cap);

    // Exact permutation invariance over both frontier order and candidate point order.
    let mut rev_frontiers = frontiers.clone();
    rev_frontiers.reverse();
    for f in &mut rev_frontiers {
        f.points.reverse();
    }
    assert_eq!(
        allocate_l1i_marginal_utility_budgets(&rev_frontiers, cap),
        mu_grants
    );

    // Exact u128/u256 tie precision without float drift.
    let big_a = MarginalUtilityReq {
        key: 10,
        weight: 1,
        points: vec![
            MarginalUtilityPoint {
                mv_delta: 0,
                expected_mc: 1u64 << 60,
            },
            MarginalUtilityPoint {
                mv_delta: 64,
                expected_mc: (1u64 << 60) - 10_000_001,
            },
        ],
    };
    let big_b = MarginalUtilityReq {
        key: 11,
        weight: 1,
        points: vec![
            MarginalUtilityPoint {
                mv_delta: 0,
                expected_mc: 1u64 << 60,
            },
            MarginalUtilityPoint {
                mv_delta: 64,
                expected_mc: (1u64 << 60) - 10_000_000,
            },
        ],
    };
    assert_eq!(
        allocate_l1i_marginal_utility_budgets(&[big_b, big_a], 64),
        vec![(10, 64), (11, 0)]
    );

    // End-to-end compile_module_scc_closed_loop L1i cap + zero Tier-0 evictions.
    let mut mod_fns = Vec::new();
    for i in 0..8 {
        mod_fns.push(
            parse_rust_kernel(&format!(
                "pub fn wf_loop_{i}(buf: &mut [u32]) -> u32 {{
                    let mut s = 0u32;
                    let mut k = 0usize;
                    while k < buf.len() {{
                        s = s.wrapping_add(buf[k]).wrapping_add({i}u32);
                        k += 1;
                    }}
                    s
                }}"
            ))
            .expect("wf_loop"),
        );
    }
    let rep = compile_module_scc_closed_loop(
        &RvsdgModule {
            name: "wf_mod".to_owned(),
            functions: mod_fns,
            entry: 0,
        },
        None,
        TargetCpu::Zen2,
    )
    .expect("wf_mod compile");
    assert!(rep.l1i_cap_respected);
    assert!(rep.total_multi_version_bytes <= MODULE_MULTI_VERSION_L1I_CAP_BYTES);
    assert_eq!(rep.tier0_baseline_evictions, 0);

    // Budgeted pure-leaf SCC inlining prefers tiny hot Theta caller over cold bloated caller.
    let mix = make_pure_mix("mix");
    let cold = make_cold_bloated_caller("cold_big", "mix");
    let hot = make_hot_theta_caller("hot_small", "mix");
    let mut fns = vec![mix, cold, hot];
    let sccs = vec![
        SccGroup {
            func_ids: vec![0],
            is_recursive: false,
        },
        SccGroup {
            func_ids: vec![1],
            is_recursive: false,
        },
        SccGroup {
            func_ids: vec![2],
            is_recursive: false,
        },
    ];
    let has_fx = |func: &Function| {
        func.nodes
            .iter()
            .any(|n| matches!(n.op, Op::HostEffect { .. }))
    };
    let stats = inline_module_pure_leaves_scc_budgeted(&mut fns, &sccs, 128, 6, Some(&[1, 1, 8]));
    assert_eq!(stats.calls_inlined, 1);
    assert_eq!(stats.inlined_inside_theta, 1);
    assert!(has_fx(&fns[1]), "cold bloated caller must stay uninlined");
    assert!(!has_fx(&fns[2]), "hot Theta caller must win tight budget");
    assert_ne!(has_fx(&fns[1]), has_fx(&fns[2]));
}

fn make_scc_prop_callee(name: &str) -> Function {
    let mut f = Function::new(name);
    let out_buf = f.add_buf(BufDecl {
        id: 0,
        name: "out".to_owned(),
        access: BufAccess::MutNoAlias,
        elem_ty: ElemTy::U32,
        lanes: 0,
        static_len: None,
        domain: ElemTy::U32.natural_domain(),
        pre_init: true,
        alias_group: 1,
    });
    let _p_out = f.add_param("out", ElemTy::Ptr, ValueDomain::top());
    f.params[0].buf = Some(out_buf);
    let _p_n = f.add_param("n", ElemTy::U32, ValueDomain::top());
    f.return_tys = vec![ElemTy::U32];

    let root = f.root_region;
    let arg_n = f.regions[root].arguments[1];
    let mem0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    let c100 = f.push_node(root, ElemTy::U32, Op::ConstInt(100));
    let q32 = f.push_node(root, ElemTy::U32, Op::Div(c100, arg_n));
    let c0 = f.push_node(root, ElemTy::U32, Op::ConstInt(0));
    let ld_n = f.push_node(
        root,
        ElemTy::U32,
        Op::Load {
            mem: mem0,
            buf: out_buf,
            idx: arg_n,
        },
    );
    let seed_val = f.push_node(root, ElemTy::U32, Op::Add(ld_n, q32));

    let body = f.new_region(root, RegionKind::ThetaBody { theta_node: 0 });
    let bi = f.add_region_arg(body, ElemTy::U32, None);
    let bn = f.add_region_arg(body, ElemTy::U32, None);
    let bval = f.add_region_arg(body, ElemTy::U32, None);
    let bacc = f.add_region_arg(body, ElemTy::U32, None);
    let nacc = f.push_node(body, ElemTy::U32, Op::Add(bacc, bval));
    let one = f.push_node(body, ElemTy::U32, Op::ConstInt(1));
    let ni = f.push_node(body, ElemTy::U32, Op::Add(bi, one));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, ni, bn));
    f.set_results(body, vec![cont, ni, bn, bval, nacc]);

    let th = f.push_node(
        root,
        ElemTy::U32,
        Op::Theta {
            inputs: vec![c0, arg_n, seed_val, seed_val],
            body,
            output_tys: vec![ElemTy::U32, ElemTy::U32, ElemTy::U32, ElemTy::U32],
        },
    );
    f.regions[body].kind = RegionKind::ThetaBody { theta_node: th };
    let out_q = f.push_node(
        root,
        ElemTy::U32,
        Op::Project {
            owner: th,
            index: 3,
        },
    );
    let _st_n = f.push_node(
        root,
        ElemTy::MemToken,
        Op::Store {
            mem: mem0,
            buf: out_buf,
            idx: arg_n,
            val: out_q,
        },
    );
    f.set_results(root, vec![out_q]);
    f.validate().expect("callee valid");
    f
}

fn make_scc_prop_caller(
    name: &str,
    callee: &str,
    static_len: Option<usize>,
    n_val: Option<i128>,
) -> Function {
    let mut f = Function::new(name);
    let buf = f.add_buf(BufDecl {
        id: 0,
        name: "buf".to_owned(),
        access: BufAccess::MutNoAlias,
        elem_ty: ElemTy::U32,
        lanes: 0,
        static_len,
        domain: ElemTy::U32.natural_domain(),
        pre_init: true,
        alias_group: 1,
    });
    let _p_buf = f.add_param("buf", ElemTy::Ptr, ValueDomain::top());
    f.params[0].buf = Some(buf);
    let _p_dyn = f.add_param("dyn_n", ElemTy::U32, ValueDomain::top());
    f.return_tys = vec![ElemTy::U32];

    let root = f.root_region;
    let mem0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    let ptr = f.push_node(root, ElemTy::Ptr, Op::BufPtr(buf));
    let arg_n = match n_val {
        Some(c) => f.push_node(root, ElemTy::U32, Op::ConstInt(c as i64)),
        None => f.regions[root].arguments[1],
    };
    let ret = f.push_node(
        root,
        ElemTy::U32,
        Op::HostEffect {
            mem: mem0,
            op_tag: fnv1a_u16(callee),
            args: vec![ptr, arg_n],
        },
    );
    f.set_results(root, vec![ret]);
    f.validate().expect("caller valid");
    f
}

#[test]
fn law2_live_scc_domain_and_buf_min_len_propagation() {
    let callee = make_scc_prop_callee("scc_inner");
    let caller_tight = make_scc_prop_caller("scc_entry", "scc_inner", Some(32), Some(16));

    // Propagated module: caller (entry=0) proves buf len=32 and n=16 -> callee compiles Direct!
    let prop_mod = RvsdgModule {
        name: "scc_prop_ok".to_owned(),
        functions: vec![caller_tight.clone(), callee.clone()],
        entry: 0,
    };
    let prop_rep =
        compile_module_scc_closed_loop(&prop_mod, None, TargetCpu::Zen2).expect("prop compile");
    assert_eq!(prop_rep.receipts.len(), 2);
    assert_ne!(
        prop_rep.receipts[1].winning_ir_variant,
        IrVariantId::GuardedBailout,
        "propagated domain + buf min len must discharge inner div/oob checks"
    );
    assert!(
        !prop_rep.callee_summaries[1].verified_preconds.is_empty(),
        "callee_summary must record propagated verified_preconds"
    );

    // Counterfactual 1: exported entry (entry=1) has unknown external callers -> fails closed to GuardedBailout.
    let exported_mod = RvsdgModule {
        name: "scc_prop_exported".to_owned(),
        functions: vec![caller_tight, callee.clone()],
        entry: 1,
    };
    let exp_rep =
        compile_module_scc_closed_loop(&exported_mod, None, TargetCpu::Zen2).expect("exp compile");
    assert_eq!(
        exp_rep.receipts[1].winning_ir_variant,
        IrVariantId::GuardedBailout
    );
    assert!(exp_rep.callee_summaries[1].verified_preconds.is_empty());
    assert!(exp_rep.total_cold_bailout_bytes > prop_rep.total_cold_bailout_bytes);
    assert_ne!(
        prop_rep.receipts[1].encoded_bytes,
        exp_rep.receipts[1].encoded_bytes
    );
    assert_ne!(
        prop_rep.receipts[1].winning_ir_variant,
        exp_rep.receipts[1].winning_ir_variant
    );

    // Counterfactual 2: caller passes unbounded slice + unknown dyn_n -> fails closed to GuardedBailout.
    let caller_unknown = make_scc_prop_caller("scc_entry_unk", "scc_inner", None, None);
    let unk_mod = RvsdgModule {
        name: "scc_prop_unk".to_owned(),
        functions: vec![caller_unknown, callee.clone()],
        entry: 0,
    };
    let unk_rep =
        compile_module_scc_closed_loop(&unk_mod, None, TargetCpu::Zen2).expect("unk compile");
    assert_eq!(
        unk_rep.receipts[1].winning_ir_variant,
        IrVariantId::GuardedBailout
    );
    assert!(unk_rep.total_cold_bailout_bytes > prop_rep.total_cold_bailout_bytes);
    assert_ne!(
        prop_rep.receipts[1].winning_ir_variant,
        unk_rep.receipts[1].winning_ir_variant
    );

    // Counterfactual 3: caller passes n=16 but unbounded slice -> verified_buf_min_lens knockout!
    let caller_no_len = make_scc_prop_caller("scc_entry_nolen", "scc_inner", None, Some(16));
    let nolen_mod = RvsdgModule {
        name: "scc_prop_nolen".to_owned(),
        functions: vec![caller_no_len, callee],
        entry: 0,
    };
    let nolen_rep =
        compile_module_scc_closed_loop(&nolen_mod, None, TargetCpu::Zen2).expect("nolen compile");
    assert_eq!(
        nolen_rep.receipts[1].winning_ir_variant,
        IrVariantId::GuardedBailout
    );
    assert!(nolen_rep.total_cold_bailout_bytes > prop_rep.total_cold_bailout_bytes);
    assert_ne!(
        prop_rep.receipts[1].winning_ir_variant,
        nolen_rep.receipts[1].winning_ir_variant
    );
}

#[test]
fn law3_scalar_vs_simd_competition_and_ct_rename_invariance() {
    let loop_fn = parse_rust_kernel(
        "pub fn add_loop_u32(out: &mut [u32], inp: &[u32]) {
            let mut i = 0usize;
            while i < out.len() && i < inp.len() {
                out[i] = inp[i].wrapping_add(3u32);
                i += 1;
            }
        }",
    )
    .expect("parse add_loop_u32");

    let tiny_ctx = SccCallContext {
        trip_dist: [(1, 1_000), (1, 0), (1, 0), (1, 0), (1, 0)],
        ..SccCallContext::default_zipf()
    };
    let large_ctx = SccCallContext {
        trip_dist: [(4096, 1_000), (4096, 0), (4096, 0), (4096, 0), (4096, 0)],
        ..SccCallContext::default_zipf()
    };

    let (tiny_path, tiny_rec, _, _) =
        compile_function_with_context(&loop_fn, &tiny_ctx, TargetCpu::Zen2).expect("tiny compile");
    let (large_path, large_rec, _, _) =
        compile_function_with_context(&loop_fn, &large_ctx, TargetCpu::Zen2)
            .expect("large compile");

    assert!(tiny_rec.tcb_ok && large_rec.tcb_ok);
    assert!(
        tiny_rec.winning_selector.is_none(),
        "tiny trip count (N=1) must pick 0D scalar baseline over SIMD, got {:?} (est_mc={})",
        tiny_rec.winning_selector,
        tiny_rec.est_mc
    );
    assert!(
        large_rec.winning_selector.is_some(),
        "large trip count (N=4096) must pick packed SIMD, got None"
    );
    assert_ne!(tiny_rec.winning_selector, large_rec.winning_selector);
    assert_ne!(tiny_path.code_bytes, large_path.code_bytes);
    assert!(
        !tiny_path.code_bytes.contains(&0xC4),
        "0D scalar path must emit 0 VEX 0xC4 bytes, got {:?}",
        tiny_path.code_bytes
    );
    assert!(
        large_path.code_bytes.contains(&0xC4),
        "SIMD path must emit VEX 0xC4 bytes"
    );

    // CT rename invariance (0% evasion) with PGO blocked on CT functions.
    let mut seed = 0xCAFE_BABE_1234_5678u64;
    let c0 = (splitmix64(&mut seed) as u32) | 1;
    let src_orig = format!(
        "pub fn aes_mix_bytes(state: &mut [u32], n: usize) {{
            let mut i = 0usize;
            while i < n && i < state.len() {{
                state[i] = (state[i] ^ 0x{c0:08x}u32) >> 3;
                i += 1;
            }}
        }}"
    );
    let src_ren = src_orig.replace("aes_mix_bytes", "zfn_renamed_0");
    let f_orig = parse_rust_kernel(&src_orig).expect("orig");
    let f_ren = parse_rust_kernel(&src_ren).expect("ren");
    assert!(is_crypto_or_ct_candidate(&f_orig));
    assert_eq!(
        is_crypto_or_ct_candidate(&f_orig),
        is_crypto_or_ct_candidate(&f_ren)
    );
    let biased_prof =
        DeterministicCounterProfile::new([(1, 1000), (1, 0), (1, 0), (1, 0), (1, 0)], 100, 1)
            .expect("prof");
    let r_orig = compile_module_scc_closed_loop(
        &RvsdgModule::single(f_orig),
        Some(&biased_prof),
        TargetCpu::Zen2,
    )
    .expect("ct orig");
    let r_ren = compile_module_scc_closed_loop(
        &RvsdgModule::single(f_ren),
        Some(&biased_prof),
        TargetCpu::Zen2,
    )
    .expect("ct ren");
    assert_eq!(r_orig.ct_auto_audited, 1);
    assert_eq!(r_orig.ct_auto_audit_pass, 1);
    assert_eq!(r_orig.ct_auto_audited, r_ren.ct_auto_audited);
    assert_eq!(r_orig.ct_auto_audit_pass, r_ren.ct_auto_audit_pass);
    assert_eq!(r_orig.ct_pgo_blocked_count, 1);
    assert_eq!(r_orig.ct_pgo_blocked_count, r_ren.ct_pgo_blocked_count);
    assert_eq!(
        r_orig.receipts[0].winning_selector,
        r_ren.receipts[0].winning_selector
    );
}
