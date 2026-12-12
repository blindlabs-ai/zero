//! Wave `v0.4.1` Lane T5 Executable Laws:
//! - Law 1: Pure intra-crate leaf substitution dissolves `Op::HostEffect` (including `hfx_val`
//!   companion `MemToken` barriers) inside `Op::Theta`, unlocks AVX2 `theta_simd_loop`
//!   (`assert_ne!` vs disabled knockout), passes `validate()` + `zero::tcb::verify_all`,
//!   and satisfies SplitMix64 `ET_EXEC == eval_with_host` (`s1 != s2`), plus `Gamma`-bearing leaf cloning.
//! - Law 2: Negative knockouts fail closed: impure (`Op::HostEffect`) / `Op::Theta` / `> 48`-node
//!   callees, recursive SCCs / self-calls, ambiguous duplicate names, budget-exceeding callees,
//!   depth `> 2` chains, and type-mismatched calls.
//! - Law 3: `arXiv:2609.40127` utility-per-byte water-filling strictly prioritizes calls inside
//!   `Op::Theta` over outside-loop calls under a tight node budget.
//! - Law 4: CT rename invariance (`0%` evasion) and exact multi-crate sum additivity under
//!   bottom-up SCC pure-leaf inlining.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

#[path = "common/exec.rs"]
mod exec;

use zero::asm::target::TargetCpu;
use zero::asm::{ExecSpec, compile_x86_64_exec, select_function};
use zero::cli::closed_loop::{
    audit_crate_dir_closed_loop, audit_crate_dir_closed_loop_with_leaf_stats,
    compile_module_scc_closed_loop, is_crypto_or_ct_candidate,
};
use zero::fe::parse_rust_kernel;
use zero::ir::host_effect::fnv1a_u16;
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, CmpKind, ElemTy, Function, LoopSelectorId, Op, RegionKind,
    RvsdgModule, SccGroup, ValueDomain, ZeroStubOracle,
};
use zero::opt::leaf_inline::{inline_module_pure_leaves_scc, inline_pure_leaf_calls};
use zero::opt::prove_and_optimize;
use zero::tcb::verify_all;

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn make_pure_mix_u32(name: &str) -> Function {
    parse_rust_kernel(&format!(
        "pub fn {name}(x: u32) -> u32 {{ (x ^ 0x5Au32).wrapping_add(1u32) }}"
    ))
    .expect("parse mix_u32")
}

fn make_pure_clamp_byte_i32(name: &str) -> Function {
    let mut f = Function::new(name);
    f.return_tys = vec![ElemTy::I32];
    let root = f.root_region;
    let v = f.add_param("v", ElemTy::I32, ValueDomain::top());
    let _mem = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    let c0 = f.push_node(root, ElemTy::I32, Op::ConstInt(0));
    let is_neg = f.push_node(root, ElemTy::Bool, Op::Cmp(CmpKind::Lt, v, c0));

    let br0 = f.new_region(root, RegionKind::Root);
    let br0_v = f.add_region_arg(br0, ElemTy::I32, None);
    let br0_c255 = f.push_node(br0, ElemTy::I32, Op::ConstInt(255));
    let is_hi = f.push_node(br0, ElemTy::Bool, Op::Cmp(CmpKind::Gt, br0_v, br0_c255));
    let sub0 = f.new_region(br0, RegionKind::Root);
    let sub0_v = f.add_region_arg(sub0, ElemTy::I32, None);
    f.set_results(sub0, vec![sub0_v]);
    let sub1 = f.new_region(br0, RegionKind::Root);
    let _sub1_v = f.add_region_arg(sub1, ElemTy::I32, None);
    let sub1_c255 = f.push_node(sub1, ElemTy::I32, Op::ConstInt(255));
    f.set_results(sub1, vec![sub1_c255]);
    let inner_g = f.push_node(
        br0,
        ElemTy::I32,
        Op::Gamma {
            pred: is_hi,
            inputs: vec![br0_v],
            branches: vec![sub0, sub1],
            output_tys: vec![ElemTy::I32],
        },
    );
    let inner_p = f.push_node(
        br0,
        ElemTy::I32,
        Op::Project {
            owner: inner_g,
            index: 0,
        },
    );
    f.set_results(br0, vec![inner_p]);

    let br1 = f.new_region(root, RegionKind::Root);
    let _br1_v = f.add_region_arg(br1, ElemTy::I32, None);
    let br1_c0 = f.push_node(br1, ElemTy::I32, Op::ConstInt(0));
    f.set_results(br1, vec![br1_c0]);

    let outer_g = f.push_node(
        root,
        ElemTy::I32,
        Op::Gamma {
            pred: is_neg,
            inputs: vec![v],
            branches: vec![br0, br1],
            output_tys: vec![ElemTy::I32],
        },
    );
    let outer_p = f.push_node(
        root,
        ElemTy::I32,
        Op::Project {
            owner: outer_g,
            index: 0,
        },
    );
    f.set_results(root, vec![outer_p]);
    f.validate().expect("valid clamp_byte");
    f
}

fn make_theta_map_caller(name: &str, callee_name: &str, elem_ty: ElemTy) -> Function {
    let mut f = Function::new(name);
    let buf_decl = |id: u8, name: &str, access: BufAccess, alias_group: u16| BufDecl {
        id,
        name: name.to_owned(),
        access,
        elem_ty,
        lanes: 0,
        static_len: Some(16),
        domain: elem_ty.natural_domain(),
        pre_init: true,
        alias_group,
    };
    let out_buf = f.add_buf(buf_decl(0, "out", BufAccess::MutNoAlias, 1));
    let in_buf = f.add_buf(buf_decl(1, "inp", BufAccess::ReadOnly, 0));
    let _p_out = f.add_param("out", ElemTy::Ptr, ValueDomain::top());
    f.params[0].buf = Some(out_buf);
    let _p_in = f.add_param("inp", ElemTy::Ptr, ValueDomain::top());
    f.params[1].buf = Some(in_buf);

    let root = f.root_region;
    let mem0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    let c0 = f.push_node(root, ElemTy::U64, Op::ConstInt(0));
    let c16 = f.push_node(root, ElemTy::U64, Op::ConstInt(16));

    let body = f.new_region(root, RegionKind::ThetaBody { theta_node: 0 });
    let b_i = f.add_region_arg(body, ElemTy::U64, None);
    let b_n = f.add_region_arg(body, ElemTy::U64, None);
    let b_mem = f.add_region_arg(body, ElemTy::MemToken, None);

    let loaded = f.push_node(
        body,
        elem_ty,
        Op::Load {
            mem: b_mem,
            buf: in_buf,
            idx: b_i,
        },
    );
    let tag = fnv1a_u16(callee_name);
    let call_val = f.push_node(
        body,
        elem_ty,
        Op::HostEffect {
            mem: b_mem,
            op_tag: tag,
            args: vec![loaded],
        },
    );
    // Companion MemToken barrier matching `RvsdgEmit::hfx_val`.
    let call_mem = f.push_node(
        body,
        ElemTy::MemToken,
        Op::HostEffect {
            mem: b_mem,
            op_tag: tag,
            args: vec![call_val],
        },
    );
    let stored_mem = f.push_node(
        body,
        ElemTy::MemToken,
        Op::Store {
            mem: call_mem,
            buf: out_buf,
            idx: b_i,
            val: call_val,
        },
    );
    let one = f.push_node(body, ElemTy::U64, Op::ConstInt(1));
    let next_i = f.push_node(body, ElemTy::U64, Op::Add(b_i, one));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, b_n));
    f.set_results(body, vec![cont, next_i, b_n, stored_mem]);

    let theta = f.push_node(
        root,
        ElemTy::MemToken,
        Op::Theta {
            inputs: vec![c0, c16, mem0],
            body,
            output_tys: vec![ElemTy::U64, ElemTy::U64, ElemTy::MemToken],
        },
    );
    f.regions[body].kind = RegionKind::ThetaBody { theta_node: theta };
    f.set_results(root, Vec::new());
    f.validate().expect("valid theta caller");
    f
}

fn has_fx(func: &Function) -> bool {
    func.nodes
        .iter()
        .any(|n| matches!(n.op, Op::HostEffect { .. }))
}

fn verify_and_run_u32_parity(func_inlined: &Function, seed: u64, tag: &str) -> Vec<u8> {
    let opt =
        prove_and_optimize(func_inlined, ArchProfile::X86_64Avx2).expect("prove_and_optimize");
    let lf = select_function(
        &opt.optimized.func,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        ArchProfile::X86_64Avx2,
    )
    .expect("select_function");
    let obj = zero::asm::compile_x86_64_object(&lf).expect("compile_x86_64_object");
    let in_mod = RvsdgModule::single(func_inlined.clone());
    let opt_mod = RvsdgModule::single(opt.optimized.func.clone());
    verify_all(
        &in_mod,
        &opt_mod,
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &obj.witness,
    )
    .expect("zero_tcb::verify_all");

    let mut rng = seed;
    let mut in_u32 = Vec::with_capacity(16);
    let mut in_bytes = Vec::with_capacity(64);
    for _ in 0..16 {
        let v = (splitmix64(&mut rng) & 0xFFFF_FFFF) as u32;
        in_u32.push(v);
        in_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let out_bytes = vec![0u8; 64];

    let mut host_bufs = vec![
        vec![0i64; 16],
        in_u32.iter().map(|&v| i64::from(v)).collect(),
    ];
    let mut oracle = ZeroStubOracle;
    let ret = func_inlined
        .eval_with_host(&[], &mut host_bufs, &mut oracle)
        .expect("eval_with_host");
    assert!(ret.is_empty());
    let mut expected_bytes = Vec::with_capacity(64);
    for &v in &host_bufs[0] {
        expected_bytes.extend_from_slice(&(v as u32).to_le_bytes());
    }

    let spec = ExecSpec {
        buf_inputs: vec![out_bytes, in_bytes],
        primary_out_buf: Some(0),
        ..ExecSpec::default()
    };
    let exe = compile_x86_64_exec(&lf, &spec).expect("compile_x86_64_exec");
    let live = exec::run_live_elf_exec(tag, &exe.elf_bytes);
    assert_eq!(live, expected_bytes, "{tag}: ET_EXEC != eval_with_host");
    live
}

#[test]
fn law1_pure_leaf_dissolves_theta_host_effect_and_unlocks_avx2_simd() {
    let mix = make_pure_mix_u32("mix");
    let caller = make_theta_map_caller("map_with_mix", "mix", ElemTy::U32);
    assert!(has_fx(&caller));
    let no_inline_opt = prove_and_optimize(&caller, ArchProfile::X86_64Avx2).expect("opt raw");
    assert!(has_fx(&no_inline_opt.optimized.func));
    let no_inline_mod = RvsdgModule::single(caller.clone());
    let no_inline_rep =
        compile_module_scc_closed_loop(&no_inline_mod, None, TargetCpu::Zen2).expect("no-inline");
    let no_inline_simd = no_inline_rep
        .selector_win_counts
        .get(&LoopSelectorId::ThetaSimdLoop)
        .copied()
        .unwrap_or(0);
    assert_eq!(
        no_inline_simd, 0,
        "without pure-leaf inlining, Op::HostEffect must block theta_simd_loop"
    );

    // With pure-leaf inlining: dissolves BOTH value HostEffect and companion MemToken barrier.
    let mut leaves = BTreeMap::new();
    leaves.insert("mix".to_owned(), mix.clone());
    let (inlined, stats) = inline_pure_leaf_calls(&caller, &leaves, 128);
    assert_eq!(stats.calls_inlined, 1);
    assert_eq!(stats.host_effects_dissolved, 2);
    assert_eq!(stats.inlined_inside_theta, 1);
    assert!(!has_fx(&inlined));
    inlined.validate().expect("inlined validate");

    // Full closed-loop SCC module compile unlocks theta_simd_loop!
    let full_mod = RvsdgModule {
        name: "t5_simd_unlock".to_owned(),
        functions: vec![caller.clone(), mix],
        entry: 0,
    };
    let inlined_rep =
        compile_module_scc_closed_loop(&full_mod, None, TargetCpu::Zen2).expect("inlined compile");
    let inlined_simd = inlined_rep
        .selector_win_counts
        .get(&LoopSelectorId::ThetaSimdLoop)
        .copied()
        .unwrap_or(0);
    assert!(
        inlined_simd >= 1,
        "inlined pure leaf inside Theta must unlock theta_simd_loop: {inlined_rep:?}"
    );
    assert_ne!(
        no_inline_simd, inlined_simd,
        "theta_simd_loop wins must diverge between disabled vs enabled leaf inlining"
    );

    // Live ET_EXEC == eval_with_host parity across two distinct SplitMix64 seeds.
    let out1 = verify_and_run_u32_parity(&inlined, 0xA11C_E001_55AA_1234, "t5_mix_s1");
    let out2 = verify_and_run_u32_parity(&inlined, 0xB22D_F002_99CC_5678, "t5_mix_s2");
    assert_ne!(out1, out2, "SplitMix64 outputs must be non-degenerate");

    // Nested Gamma-bearing pure leaf (`clamp_byte`) cloning + validate + TCB + ET_EXEC parity.
    let clamp = make_pure_clamp_byte_i32("clamp_byte");
    let clamp_caller = make_theta_map_caller("map_with_clamp", "clamp_byte", ElemTy::I32);
    let mut clamp_leaves = BTreeMap::new();
    clamp_leaves.insert("clamp_byte".to_owned(), clamp);
    let (clamp_inlined, c_stats) = inline_pure_leaf_calls(&clamp_caller, &clamp_leaves, 128);
    assert_eq!(c_stats.calls_inlined, 1);
    assert_eq!(c_stats.host_effects_dissolved, 2);
    assert!(!has_fx(&clamp_inlined));
    clamp_inlined.validate().expect("clamp_inlined validate");
    let c1 = verify_and_run_u32_parity(&clamp_inlined, 0xCAFE_BABE_1111_2222, "t5_clamp_s1");
    let c2 = verify_and_run_u32_parity(&clamp_inlined, 0xDEAD_BEEF_3333_4444, "t5_clamp_s2");
    assert_ne!(c1, c2);
}

fn make_scalar_caller(name: &str, callee: &str, arg_ty: ElemTy, ret_ty: ElemTy) -> Function {
    let mut f = Function::new(name);
    f.return_tys = vec![ret_ty];
    let root = f.root_region;
    let p = f.add_param("x", arg_ty, ValueDomain::top());
    let mem = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    let tag = fnv1a_u16(callee);
    let v = f.push_node(
        root,
        ret_ty,
        Op::HostEffect {
            mem,
            op_tag: tag,
            args: vec![p],
        },
    );
    let _b = f.push_node(
        root,
        ElemTy::MemToken,
        Op::HostEffect {
            mem,
            op_tag: tag,
            args: vec![v],
        },
    );
    f.set_results(root, vec![v]);
    f.validate().expect("valid scalar caller");
    f
}

#[test]
fn law2_negative_knockouts_impure_recursive_ambiguous_budget_depth() {
    // (a) Impure callee containing Op::HostEffect fails closed.
    let impure = make_scalar_caller("impure_leaf", "external_io", ElemTy::U32, ElemTy::U32);
    let caller_imp = make_scalar_caller("caller_imp", "impure_leaf", ElemTy::U32, ElemTy::U32);
    let mut map_imp = BTreeMap::new();
    map_imp.insert("impure_leaf".to_owned(), impure);
    let (out_imp, st_imp) = inline_pure_leaf_calls(&caller_imp, &map_imp, 128);
    assert_eq!(st_imp.calls_inlined, 0);
    assert_eq!(st_imp.skipped_impure_or_theta, 1);
    assert!(has_fx(&out_imp));

    // (b) Self-recursive call & multi-fn recursive SCC never inline.
    let mix = make_pure_mix_u32("self_rec");
    let mut map_self = BTreeMap::new();
    map_self.insert("self_rec".to_owned(), mix);
    let self_caller = make_scalar_caller("self_rec", "self_rec", ElemTy::U32, ElemTy::U32);
    let (out_self, st_self) = inline_pure_leaf_calls(&self_caller, &map_self, 128);
    assert_eq!(st_self.calls_inlined, 0);
    assert!(has_fx(&out_self));

    let mut rec_fns = vec![
        make_pure_mix_u32("rec_a"),
        make_scalar_caller("rec_b", "rec_a", ElemTy::U32, ElemTy::U32),
    ];
    let rec_sccs = vec![SccGroup {
        func_ids: vec![0, 1],
        is_recursive: true,
    }];
    let st_rec = inline_module_pure_leaves_scc(&mut rec_fns, &rec_sccs, 128);
    assert_eq!(st_rec.calls_inlined, 0);
    assert!(has_fx(&rec_fns[1]));

    // (c) Ambiguous duplicate short names fail closed (never guess!).
    let mut amb_a = make_pure_mix_u32("dup_fn");
    amb_a.name = "mod_a::dup_fn".to_owned();
    let mut amb_b = make_pure_mix_u32("dup_fn");
    amb_b.name = "mod_b::dup_fn".to_owned();
    let mut amb_map = BTreeMap::new();
    amb_map.insert("mod_a::dup_fn".to_owned(), amb_a);
    amb_map.insert("mod_b::dup_fn".to_owned(), amb_b);
    let caller_amb = make_scalar_caller("caller_amb", "dup_fn", ElemTy::U32, ElemTy::U32);
    let (out_amb, st_amb) = inline_pure_leaf_calls(&caller_amb, &amb_map, 128);
    assert_eq!(st_amb.calls_inlined, 0);
    assert_eq!(st_amb.skipped_ambiguous, 1);
    assert!(has_fx(&out_amb));

    // (d) Tight budget & >48-node leaf & >2 depth chain fail closed.
    let pure_leaf = make_pure_mix_u32("mix");
    let caller_b = make_scalar_caller("caller_b", "mix", ElemTy::U32, ElemTy::U32);
    let mut map_b = BTreeMap::new();
    map_b.insert("mix".to_owned(), pure_leaf.clone());
    let (out_b, st_b) = inline_pure_leaf_calls(&caller_b, &map_b, 1);
    assert_eq!(st_b.calls_inlined, 0);
    assert_eq!(st_b.skipped_budget, 1);
    assert!(has_fx(&out_b));

    let mut big_leaf = Function::new("big_leaf");
    big_leaf.return_tys = vec![ElemTy::U32];
    let r = big_leaf.root_region;
    let mut acc = big_leaf.add_param("x", ElemTy::U32, ValueDomain::top());
    let c1 = big_leaf.push_node(r, ElemTy::U32, Op::ConstInt(1));
    for _ in 0..50 {
        acc = big_leaf.push_node(r, ElemTy::U32, Op::Add(acc, c1));
    }
    big_leaf.set_results(r, vec![acc]);
    let mut map_big = BTreeMap::new();
    map_big.insert("big_leaf".to_owned(), big_leaf);
    let caller_big = make_scalar_caller("caller_big", "big_leaf", ElemTy::U32, ElemTy::U32);
    let (_, st_big) = inline_pure_leaf_calls(&caller_big, &map_big, 128);
    assert_eq!(st_big.calls_inlined, 0);
    assert_eq!(st_big.skipped_impure_or_theta, 1);

    // Depth chain f0 -> f1 -> f2 -> f3: f0->f1 (depth 1) and f1->f2 (depth 2) succeed, f2->f3 stops.
    let mut chain = vec![
        make_pure_mix_u32("f0"),
        make_scalar_caller("f1", "f0", ElemTy::U32, ElemTy::U32),
        make_scalar_caller("f2", "f1", ElemTy::U32, ElemTy::U32),
        make_scalar_caller("f3", "f2", ElemTy::U32, ElemTy::U32),
    ];
    let chain_sccs: Vec<SccGroup> = (0..4)
        .map(|i| SccGroup {
            func_ids: vec![i],
            is_recursive: false,
        })
        .collect();
    let st_chain = inline_module_pure_leaves_scc(&mut chain, &chain_sccs, 128);
    assert_eq!(st_chain.calls_inlined, 2);
    assert_eq!(st_chain.skipped_depth, 1);
    assert!(!has_fx(&chain[1]));
    assert!(!has_fx(&chain[2]));
    assert!(has_fx(&chain[3]));

    // (e) Type mismatch fails closed.
    let caller_ty = make_scalar_caller("caller_ty", "mix", ElemTy::I64, ElemTy::I64);
    let (_, st_ty) = inline_pure_leaf_calls(&caller_ty, &map_b, 128);
    assert_eq!(st_ty.calls_inlined, 0);
    assert_eq!(st_ty.skipped_signature_mismatch, 1);
}

#[test]
fn law3_utility_per_byte_prioritizes_theta_calls_over_root_calls() {
    let mix = make_pure_mix_u32("mix");
    let tag = fnv1a_u16("mix");

    let mut f = Function::new("prio_caller");
    f.return_tys = vec![ElemTy::U32];
    let root = f.root_region;
    let x = f.add_param("x", ElemTy::U32, ValueDomain::top());
    let mem0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    let root_call = f.push_node(
        root,
        ElemTy::U32,
        Op::HostEffect {
            mem: mem0,
            op_tag: tag,
            args: vec![x],
        },
    );
    let c0 = f.push_node(root, ElemTy::U64, Op::ConstInt(0));
    let c4 = f.push_node(root, ElemTy::U64, Op::ConstInt(4));

    let body = f.new_region(root, RegionKind::ThetaBody { theta_node: 0 });
    let b_i = f.add_region_arg(body, ElemTy::U64, None);
    let b_n = f.add_region_arg(body, ElemTy::U64, None);
    let b_acc = f.add_region_arg(body, ElemTy::U32, None);
    let b_mem = f.add_region_arg(body, ElemTy::MemToken, None);
    let theta_call = f.push_node(
        body,
        ElemTy::U32,
        Op::HostEffect {
            mem: b_mem,
            op_tag: tag,
            args: vec![b_acc],
        },
    );
    let one = f.push_node(body, ElemTy::U64, Op::ConstInt(1));
    let next_i = f.push_node(body, ElemTy::U64, Op::Add(b_i, one));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, b_n));
    f.set_results(body, vec![cont, next_i, b_n, theta_call, b_mem]);

    let theta = f.push_node(
        root,
        ElemTy::U32,
        Op::Theta {
            inputs: vec![c0, c4, root_call, mem0],
            body,
            output_tys: vec![ElemTy::U64, ElemTy::U64, ElemTy::U32, ElemTy::MemToken],
        },
    );
    f.regions[body].kind = RegionKind::ThetaBody { theta_node: theta };
    let out_v = f.push_node(
        root,
        ElemTy::U32,
        Op::Project {
            owner: theta,
            index: 2,
        },
    );
    f.set_results(root, vec![out_v]);
    f.validate().expect("valid prio_caller");

    let mut leaves = BTreeMap::new();
    leaves.insert("mix".to_owned(), mix);
    // Budget 4 fits exactly 1 `mix` call (4 cloned nodes) but not 2 (8 nodes).
    let (out, stats) = inline_pure_leaf_calls(&f, &leaves, 4);
    assert_eq!(stats.calls_inlined, 1);
    assert_eq!(stats.inlined_inside_theta, 1);
    assert_eq!(stats.skipped_budget, 1);
    out.validate().expect("valid out");

    // Verify Theta body has zero HostEffect while root retains its outer call.
    let theta_body_id = out
        .nodes
        .iter()
        .find_map(|n| match n.op {
            Op::Theta { body, .. } => Some(body),
            _ => None,
        })
        .expect("theta exists");
    let theta_has_fx = out.regions[theta_body_id]
        .nodes
        .iter()
        .any(|&nid| matches!(out.nodes[nid].op, Op::HostEffect { .. }));
    assert!(!theta_has_fx, "Theta body call must be prioritized");
    let root_has_fx = out.regions[out.root_region]
        .nodes
        .iter()
        .any(|&nid| matches!(out.nodes[nid].op, Op::HostEffect { .. }));
    assert!(root_has_fx, "root call stays when budget fits only 1");
}

fn mk_crate(dir: &Path, name: &str, files: &[(&str, &str)]) {
    fs::create_dir_all(dir.join("src")).expect("mkdir src");
    fs::write(
        dir.join("Cargo.toml"),
        format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n"),
    )
    .expect("write Cargo.toml");
    for (rel, body) in files {
        let p = dir.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).expect("mkdir parent");
        }
        fs::write(p, body).expect("write src");
    }
}

#[test]
fn law4_ct_rename_invariance_and_multi_crate_additivity() {
    let base = std::env::temp_dir().join(format!("zero_v041_t5_law4_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let crate_a_orig = base.join("orig/crate_a");
    let crate_a_ren = base.join("ren/zpkg_a");
    let crate_b = base.join("orig/crate_b");

    let lib_a_orig = "pub mod helpers;\npub mod caller;\n";
    let helpers_orig =
        "pub fn ct_mix_step(x: u64) -> u64 { (x ^ 0x5a5a_5a5a_5a5a_5a5au64) >> 3 }\n";
    let caller_orig = "pub fn ct_loop_apply(buf: &mut [u64], n: usize) {\n\
        let mut i = 0usize;\n\
        while i < n && i < buf.len() {\n\
            buf[i] = (buf[i] ^ 0x1122_3344u64) >> 1;\n\
            i += 1usize;\n\
        }\n\
    }\n";

    let lib_a_ren = "pub mod zmod_h;\npub mod zmod_c;\n";
    let helpers_ren = helpers_orig.replace("ct_mix_step", "zfn_h0");
    let caller_ren = caller_orig.replace("ct_loop_apply", "zfn_c0");

    let lib_b = "pub fn plain_add(a: u64, b: u64) -> u64 { a.wrapping_add(b) }\n";

    mk_crate(
        &crate_a_orig,
        "crate_a",
        &[
            ("src/lib.rs", lib_a_orig),
            ("src/helpers.rs", helpers_orig),
            ("src/caller.rs", caller_orig),
        ],
    );
    mk_crate(
        &crate_a_ren,
        "zpkg_a",
        &[
            ("src/lib.rs", lib_a_ren),
            ("src/zmod_h.rs", &helpers_ren),
            ("src/zmod_c.rs", &caller_ren),
        ],
    );
    mk_crate(&crate_b, "crate_b", &[("src/lib.rs", lib_b)]);

    let rep_a = audit_crate_dir_closed_loop(&crate_a_orig, TargetCpu::Zen2).expect("rep_a");
    let rep_a_ren = audit_crate_dir_closed_loop(&crate_a_ren, TargetCpu::Zen2).expect("rep_a_ren");
    assert_eq!(rep_a.ct_auto_audited, rep_a_ren.ct_auto_audited);
    assert_eq!(rep_a.ct_auto_audit_pass, rep_a.ct_auto_audited);
    assert_eq!(rep_a_ren.ct_auto_audit_pass, rep_a_ren.ct_auto_audited);
    assert_eq!(rep_a.compiled_fns, rep_a_ren.compiled_fns);

    let (rep_b, _) =
        audit_crate_dir_closed_loop_with_leaf_stats(&crate_b, TargetCpu::Zen2).expect("rep_b");
    let rep_ab = audit_crate_dir_closed_loop(&base.join("orig"), TargetCpu::Zen2).expect("rep_ab");

    assert_eq!(rep_ab.crate_count, 2);
    assert!(rep_ab.l1i_cap_respected);
    assert_eq!(rep_ab.tier0_baseline_evictions, 0);
    assert_eq!(rep_ab.total_fns, rep_a.total_fns + rep_b.total_fns);
    assert_eq!(
        rep_ab.fe_lowered_fns,
        rep_a.fe_lowered_fns + rep_b.fe_lowered_fns
    );
    assert_eq!(rep_ab.compiled_fns, rep_a.compiled_fns + rep_b.compiled_fns);
    assert_eq!(rep_ab.rejected_fns, rep_a.rejected_fns + rep_b.rejected_fns);
    assert_eq!(
        rep_ab.ct_auto_audited,
        rep_a.ct_auto_audited + rep_b.ct_auto_audited
    );

    // Confirm pure IR CT classification reads 0 bytes of function name.
    let f_ct = parse_rust_kernel("pub fn aes_key(x: u64, y: u64) -> u64 { x ^ y }").unwrap();
    let f_ren = parse_rust_kernel("pub fn z_0(x: u64, y: u64) -> u64 { x ^ y }").unwrap();
    assert_eq!(
        is_crypto_or_ct_candidate(&f_ct),
        is_crypto_or_ct_candidate(&f_ren)
    );

    let _ = fs::remove_dir_all(&base);
}
