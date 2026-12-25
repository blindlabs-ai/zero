// Copyright 2026 BlindLabs
//! Full-GPU Rattle `.rt` frontend lowering tests for Apple G14X intrinsics.

use std::collections::BTreeSet;

use zero::fe::{parse_rust_fn_permissive, parse_rust_module};
use zero::ir::host_effect::{
    GPU_TAG_ATOMIC_ADD_F32, GPU_TAG_ATOMIC_ADD_U32, GPU_TAG_ATOMIC_MAX_U32,
    GPU_TAG_ATOMIC_MIN_U32, GPU_TAG_ATOMIC_SUB_U32, GPU_TAG_ATOMIC_XCHG_U32, GPU_TAG_FCOS32,
    GPU_TAG_FEXP32, GPU_TAG_FLOG32, GPU_TAG_FRSQRT32, GPU_TAG_FSIN32, GPU_TAG_SIMD_BALLOT,
    GPU_TAG_SIMD_BROADCAST, GPU_TAG_SIMD_MAX_F32, GPU_TAG_SIMD_MIN_F32,
    GPU_TAG_SIMD_PREFIX_SUM_U32, GPU_TAG_SIMD_SHUFFLE_XOR, GPU_TAG_SIMD_SUM_F32,
    GPU_TAG_SIMD_SUM_U32, GPU_TAG_TG_ATOMIC_ADD_F32, GPU_TAG_TG_ATOMIC_ADD_U32,
    GPU_TAG_TG_ATOMIC_MAX_U32, GPU_TAG_TG_ATOMIC_MIN_U32, GPU_TAG_TG_BARRIER,
    GPU_TAG_TG_LOAD_F32, GPU_TAG_TG_LOAD_U32, GPU_TAG_TG_STORE_F32, GPU_TAG_TG_STORE_U32,
    is_gpu_intrinsic_tag,
};
use zero::ir::{BufAccess, ElemTy, Function, NodeId, Op};

fn collect_gpu_tags(func: &Function) -> BTreeSet<u16> {
    func.nodes
        .iter()
        .filter_map(|n| match n.op {
            Op::HostEffect { op_tag, .. } if is_gpu_intrinsic_tag(op_tag) => Some(op_tag),
            _ => None,
        })
        .collect()
}

fn find_effect_nodes(func: &Function, tag: u16) -> Vec<(NodeId, NodeId, Vec<NodeId>, ElemTy)> {
    func.nodes
        .iter()
        .filter_map(|n| match &n.op {
            Op::HostEffect { mem, op_tag, args } if *op_tag == tag => {
                Some((n.id, *mem, args.clone(), n.ty))
            }
            _ => None,
        })
        .collect()
}

#[test]
fn strict_rmsnorm_walsh_born_kernel_lowers_and_validates() {
    let src = r#"
pub fn rmsnorm_walsh_born(
    inp: &[f32],
    out: &mut [f32],
    counters: &mut [u32],
    tid_x: u32,
    tgid_x: u32,
    gid_x: u32,
) -> f32 {
    let x = inp[gid_x];
    let s = fabs(x);
    let sq = fma(s, s, 0.0001);
    let inv = rsqrt(simd_sum_f32(sq));
    let normed = fmax(fmin(x * inv, 10.0), -10.0);
    let w = exp(normed) * cos(sqrt(s)) + log(s + 1.0) * sin(normed);
    let m = simd_max_f32(w);
    let sh = simd_shuffle_xor(m, 1);
    tg_store_f32(tid_x, sh);
    tg_barrier();
    let loaded = tg_load_f32(tid_x);
    let _prev = atomic_add_u32(counters, tgid_x, 1);
    out[gid_x] = loaded;
    loaded
}
"#;
    let m = parse_rust_module(src).expect("strict parse rmsnorm_walsh_born");
    assert!(m.validate().is_ok());
    let f = &m.functions[m.entry];
    let tags = collect_gpu_tags(f);
    for expected in [
        GPU_TAG_FRSQRT32,
        GPU_TAG_FEXP32,
        GPU_TAG_FLOG32,
        GPU_TAG_FSIN32,
        GPU_TAG_FCOS32,
        GPU_TAG_SIMD_SUM_F32,
        GPU_TAG_SIMD_MAX_F32,
        GPU_TAG_SIMD_SHUFFLE_XOR,
        GPU_TAG_TG_STORE_F32,
        GPU_TAG_TG_BARRIER,
        GPU_TAG_TG_LOAD_F32,
        GPU_TAG_ATOMIC_ADD_U32,
    ] {
        assert!(tags.contains(&expected), "missing GPU tag 0x{expected:04X}");
    }

    assert!(f.nodes.iter().any(|n| matches!(n.op, Op::FSqrt(_)) && n.ty == ElemTy::F32));
    assert!(f.nodes.iter().any(|n| matches!(n.op, Op::Abs(_)) && n.ty == ElemTy::F32));
    assert!(f.nodes.iter().any(|n| matches!(n.op, Op::Fma(..)) && n.ty == ElemTy::F32));
    assert!(f.nodes.iter().any(|n| matches!(n.op, Op::Min(..)) && n.ty == ElemTy::F32));
    assert!(f.nodes.iter().any(|n| matches!(n.op, Op::Max(..)) && n.ty == ElemTy::F32));

    // Verify MemToken threading: tg_store_f32 -> tg_barrier -> tg_load_f32.
    let stores = find_effect_nodes(f, GPU_TAG_TG_STORE_F32);
    let barriers = find_effect_nodes(f, GPU_TAG_TG_BARRIER);
    let loads = find_effect_nodes(f, GPU_TAG_TG_LOAD_F32);
    assert_eq!(stores.len(), 1);
    assert_eq!(barriers.len(), 1);
    assert_eq!(loads.len(), 1);
    assert_eq!(stores[0].3, ElemTy::MemToken);
    assert_eq!(barriers[0].3, ElemTy::MemToken);
    assert_eq!(loads[0].3, ElemTy::F32);
    assert_eq!(barriers[0].1, stores[0].0, "tg_barrier must consume tg_store_f32 mem token");
    assert_eq!(loads[0].1, barriers[0].0, "tg_load_f32 must consume tg_barrier mem token");

    // Verify simd_shuffle_xor(m, 1) emits direct Op::ConstInt(1) (never wrapped in Op::Cast).
    let shuffles = find_effect_nodes(f, GPU_TAG_SIMD_SHUFFLE_XOR);
    assert_eq!(shuffles.len(), 1);
    assert!(matches!(f.nodes[shuffles[0].2[1]].op, Op::ConstInt(1)));
    assert_eq!(f.nodes[shuffles[0].2[1]].ty, ElemTy::U32);

    // Verify atomic_add_u32 resolves mutable buffer `counters` (index 2) into ConstInt(2).
    let atomics = find_effect_nodes(f, GPU_TAG_ATOMIC_ADD_U32);
    assert_eq!(atomics.len(), 1);
    assert_eq!(atomics[0].3, ElemTy::U32);
    assert_eq!(atomics[0].2.len(), 3);
    assert!(matches!(f.nodes[atomics[0].2[0]].op, Op::ConstInt(2)));
    assert_eq!(f.bufs[2].access, BufAccess::MutNoAlias);
}

#[test]
fn all_gpu_intrinsics_strict_and_permissive_parity() {
    let src = r#"
pub fn all_gpu_ops(
    u_buf: &mut [u32],
    f_buf: &mut [f32],
    x: f32,
    y: f32,
    z: f32,
    k: u32,
    pred: u32,
) -> f32 {
    let m0 = x.sqrt() + x.abs() + x.mul_add(y, z);
    let m1 = x.rsqrt() + x.exp() + x.ln() + x.sin() + x.cos();
    let f0 = sqrt(x) + fabs(y) + fma(x, y, z) + fmin(x, y) + fmax(y, z);
    let f1 = rsqrt(x) + exp(x) + log(x) + ln(x) + sin(x) + cos(x);
    let su = simd_sum_u32(k);
    let pu = simd_prefix_sum_u32(su);
    let bl = simd_ballot(pred);
    let sf = simd_sum_f32(m0 + m1);
    let mx = simd_max_f32(f0 + f1);
    let mn = simd_min_f32(sf);
    let bf = simd_broadcast(mn, 0);
    let sx = simd_shuffle_xor(bf, 2u32);
    tg_store_u32(k, bl + pu);
    threadgroup_barrier();
    let lu = tg_load_u32(k);
    tg_store_f32(k, sx);
    tg_barrier();
    let lf = tg_load_f32(k);
    let a0 = atomic_add_u32(u_buf, k, lu);
    let a1 = atomic_sub_u32(u_buf, k, a0);
    let a2 = atomic_max_u32(u_buf, k, a1);
    let a3 = atomic_min_u32(u_buf, k, a2);
    let a4 = atomic_xchg_u32(u_buf, k, a3);
    let af = atomic_add_f32(f_buf, k, lf);
    let t0 = tg_atomic_add_u32(k, a4);
    let t1 = tg_atomic_max_u32(k, t0);
    let t2 = tg_atomic_min_u32(k, t1);
    let tf = tg_atomic_add_f32(k, af);
    let bu = simd_broadcast(t2, 1);
    let xu = simd_shuffle_xor(bu, 3 as u32);
    tf + (xu as f32)
}
"#;
    let strict_mod = parse_rust_module(src).expect("strict parse all_gpu_ops");
    assert!(strict_mod.validate().is_ok());
    let strict_fn = &strict_mod.functions[strict_mod.entry];
    let perm_fn = parse_rust_fn_permissive(src).expect("permissive parse all_gpu_ops");
    assert!(perm_fn.validate().is_ok());

    let expected_tags: BTreeSet<u16> = [
        GPU_TAG_FRSQRT32,
        GPU_TAG_FEXP32,
        GPU_TAG_FLOG32,
        GPU_TAG_FSIN32,
        GPU_TAG_FCOS32,
        GPU_TAG_SIMD_SUM_U32,
        GPU_TAG_SIMD_SUM_F32,
        GPU_TAG_SIMD_MAX_F32,
        GPU_TAG_SIMD_MIN_F32,
        GPU_TAG_SIMD_BROADCAST,
        GPU_TAG_SIMD_SHUFFLE_XOR,
        GPU_TAG_SIMD_PREFIX_SUM_U32,
        GPU_TAG_SIMD_BALLOT,
        GPU_TAG_TG_BARRIER,
        GPU_TAG_TG_LOAD_U32,
        GPU_TAG_TG_LOAD_F32,
        GPU_TAG_TG_STORE_U32,
        GPU_TAG_TG_STORE_F32,
        GPU_TAG_ATOMIC_ADD_U32,
        GPU_TAG_ATOMIC_SUB_U32,
        GPU_TAG_ATOMIC_MAX_U32,
        GPU_TAG_ATOMIC_MIN_U32,
        GPU_TAG_ATOMIC_XCHG_U32,
        GPU_TAG_ATOMIC_ADD_F32,
        GPU_TAG_TG_ATOMIC_ADD_U32,
        GPU_TAG_TG_ATOMIC_MAX_U32,
        GPU_TAG_TG_ATOMIC_MIN_U32,
        GPU_TAG_TG_ATOMIC_ADD_F32,
    ]
    .into_iter()
    .collect();

    assert_eq!(expected_tags.len(), 28);
    assert_eq!(collect_gpu_tags(strict_fn), expected_tags);
    assert_eq!(collect_gpu_tags(&perm_fn), expected_tags);

    // Check polymorphic simd_broadcast / simd_shuffle_xor preserve F32 + U32 and direct ConstInt.
    for f in [strict_fn, &perm_fn] {
        let bcs = find_effect_nodes(f, GPU_TAG_SIMD_BROADCAST);
        let sxs = find_effect_nodes(f, GPU_TAG_SIMD_SHUFFLE_XOR);
        let bc_tys: BTreeSet<ElemTy> = bcs.iter().map(|x| x.3).collect();
        let sx_tys: BTreeSet<ElemTy> = sxs.iter().map(|x| x.3).collect();
        assert!(bc_tys.contains(&ElemTy::F32) && bc_tys.contains(&ElemTy::U32));
        assert!(sx_tys.contains(&ElemTy::F32) && sx_tys.contains(&ElemTy::U32));
        for e in bcs.into_iter().chain(sxs) {
            assert!(matches!(f.nodes[e.2[1]].op, Op::ConstInt(0..=31)));
        }
        // Check u32 tg_store -> tg_barrier -> tg_load chain and f32 chain.
        let s_u32 = find_effect_nodes(f, GPU_TAG_TG_STORE_U32);
        let l_u32 = find_effect_nodes(f, GPU_TAG_TG_LOAD_U32);
        let s_f32 = find_effect_nodes(f, GPU_TAG_TG_STORE_F32);
        let l_f32 = find_effect_nodes(f, GPU_TAG_TG_LOAD_F32);
        let bars = find_effect_nodes(f, GPU_TAG_TG_BARRIER);
        assert_eq!(bars.len(), 2);
        assert_eq!(bars[0].1, s_u32[0].0);
        assert_eq!(l_u32[0].1, bars[0].0);
        assert_eq!(bars[1].1, s_f32[0].0);
        assert_eq!(l_f32[0].1, bars[1].0);
    }
}

#[test]
fn consecutive_atomics_and_short_circuit_guard_preserve_semantics() {
    let consec = r#"
pub fn consec_atomics(out: &mut [u32], idx: u32) -> u32 {
    let a = atomic_add_u32(out, idx, 1);
    let b = atomic_add_u32(out, idx, 2);
    out[idx] = a + b;
    a + b
}
"#;
    let cm = parse_rust_module(consec).expect("strict parse consec_atomics");
    assert!(cm.validate().is_ok());
    let cf = &cm.functions[cm.entry];
    let mem0 = cf
        .nodes
        .iter()
        .find(|n| matches!(n.op, Op::MemInit))
        .expect("MemInit")
        .id;
    let adds = find_effect_nodes(cf, GPU_TAG_ATOMIC_ADD_U32);
    assert_eq!(adds.len(), 2);
    assert!(find_effect_nodes(cf, GPU_TAG_TG_BARRIER).is_empty());
    assert_ne!(adds[0].0, adds[1].0);
    // Strict linear MemToken chaining: adds[0] consumes MemInit, emits a fresh
    // MemToken barrier consumed by adds[1], and Op::Store consumes adds[1]'s
    // fresh MemToken barrier (NOT MemInit and NOT adds[0]'s token).
    assert_eq!(adds[0].1, mem0);
    assert_ne!(adds[0].1, adds[1].1);
    assert_eq!(cf.nodes[adds[0].1].ty, ElemTy::MemToken);
    assert_eq!(cf.nodes[adds[1].1].ty, ElemTy::MemToken);
    match cf.nodes[adds[1].1].op {
        Op::SafetyAssert { mem, .. } => assert_eq!(mem, adds[0].1),
        ref other => panic!("expected MemToken barrier after adds[0], got {other:?}"),
    }
    let store_mem = cf
        .nodes
        .iter()
        .find_map(|n| match n.op {
            Op::Store { mem, .. } => Some(mem),
            _ => None,
        })
        .expect("Op::Store");
    assert_ne!(store_mem, mem0);
    assert_ne!(store_mem, adds[1].1);
    assert_eq!(cf.nodes[store_mem].ty, ElemTy::MemToken);
    match cf.nodes[store_mem].op {
        Op::SafetyAssert { mem, .. } => assert_eq!(mem, adds[1].1),
        ref other => panic!("expected MemToken barrier after adds[1], got {other:?}"),
    }

    // Verify tg_atomic_add_u32 advances MemToken before tg_barrier() and tg_load_u32().
    let tg_seq = r#"
pub fn tg_atomic_seq(idx: u32, val: u32) -> u32 {
    let _old = tg_atomic_add_u32(idx, val);
    tg_barrier();
    tg_load_u32(idx)
}
"#;
    let tm = parse_rust_module(tg_seq).expect("strict parse tg_atomic_seq");
    assert!(tm.validate().is_ok());
    let tf = &tm.functions[tm.entry];
    let t_mem0 = tf
        .nodes
        .iter()
        .find(|n| matches!(n.op, Op::MemInit))
        .expect("MemInit")
        .id;
    let t_at = find_effect_nodes(tf, GPU_TAG_TG_ATOMIC_ADD_U32);
    let t_bar = find_effect_nodes(tf, GPU_TAG_TG_BARRIER);
    let t_ld = find_effect_nodes(tf, GPU_TAG_TG_LOAD_U32);
    assert_eq!(t_at.len(), 1);
    assert_eq!(t_bar.len(), 1);
    assert_eq!(t_ld.len(), 1);
    assert_eq!(t_at[0].1, t_mem0);
    assert_ne!(t_bar[0].1, t_mem0);
    match tf.nodes[t_bar[0].1].op {
        Op::SafetyAssert { mem, .. } => assert_eq!(mem, t_mem0),
        ref other => panic!("expected MemToken barrier after tg_atomic_add_u32, got {other:?}"),
    }
    assert_eq!(t_ld[0].1, t_bar[0].0);

    // Verify atomic inside a Gamma branch threads MemToken cleanly and validates.
    let br_atomic = r#"
pub fn gamma_atomic(out: &mut [u32], idx: u32) {
    if idx < 4 {
        let a = atomic_add_u32(out, idx, 1);
        out[idx] = a;
    }
}
"#;
    let bm = parse_rust_module(br_atomic).expect("strict parse gamma_atomic");
    assert!(bm.validate().is_ok());
    let bperm = parse_rust_fn_permissive(br_atomic).expect("permissive parse gamma_atomic");
    assert!(bperm.validate().is_ok());
    assert!(bm.functions[bm.entry].nodes.iter().any(|n| matches!(n.op, Op::Gamma { .. })));

    // Effectful GPU calls in `cond && (atomic_add_u32(...) > 0)` must lower via Op::Gamma.
    let sc = r#"
pub fn guarded_atomic(out: &mut [u32], cond: bool) -> bool {
    cond && (atomic_add_u32(out, 0, 1) > 0)
}
"#;
    let sm = parse_rust_module(sc).expect("strict parse guarded_atomic");
    assert!(sm.validate().is_ok());
    let sf = &sm.functions[sm.entry];
    let pf = parse_rust_fn_permissive(sc).expect("permissive parse guarded_atomic");
    assert!(pf.validate().is_ok());
    for f in [sf, &pf] {
        assert!(
            f.nodes.iter().any(|n| matches!(n.op, Op::Gamma { .. })),
            "short-circuit atomic must not fold into branchless BitAnd"
        );
        assert_eq!(find_effect_nodes(f, GPU_TAG_ATOMIC_ADD_U32).len(), 1);
    }
}

#[test]
fn counterfactual_knockout_distinguishes_tags_buf_ids_lanes_and_fails_closed() {
    let exp_m = parse_rust_module("pub fn k(x: f32) -> f32 { exp(x) }").expect("parse exp");
    let log_m = parse_rust_module("pub fn k(x: f32) -> f32 { log(x) }").expect("parse log");
    let exp_tags = collect_gpu_tags(&exp_m.functions[exp_m.entry]);
    let log_tags = collect_gpu_tags(&log_m.functions[log_m.entry]);
    assert_ne!(exp_tags, log_tags);
    assert!(exp_tags.contains(&GPU_TAG_FEXP32) && !exp_tags.contains(&GPU_TAG_FLOG32));
    assert!(log_tags.contains(&GPU_TAG_FLOG32) && !log_tags.contains(&GPU_TAG_FEXP32));

    let sum_m =
        parse_rust_module("pub fn k(x: f32) -> f32 { simd_sum_f32(x) }").expect("parse simd_sum");
    let max_m =
        parse_rust_module("pub fn k(x: f32) -> f32 { simd_max_f32(x) }").expect("parse simd_max");
    let sum_tags = collect_gpu_tags(&sum_m.functions[sum_m.entry]);
    let max_tags = collect_gpu_tags(&max_m.functions[max_m.entry]);
    assert_ne!(sum_tags, max_tags);
    assert!(sum_tags.contains(&GPU_TAG_SIMD_SUM_F32));
    assert!(max_tags.contains(&GPU_TAG_SIMD_MAX_F32));

    let b0_m = parse_rust_module(
        "pub fn k(a: &mut [u32], b: &mut [u32], i: u32) -> u32 { atomic_add_u32(a, i, 1) }",
    )
    .expect("parse atomic buf 0");
    let b1_m = parse_rust_module(
        "pub fn k(a: &mut [u32], b: &mut [u32], i: u32) -> u32 { atomic_add_u32(b, i, 1) }",
    )
    .expect("parse atomic buf 1");
    let b0_f = &b0_m.functions[b0_m.entry];
    let b1_f = &b1_m.functions[b1_m.entry];
    let b0_arg = find_effect_nodes(b0_f, GPU_TAG_ATOMIC_ADD_U32)[0].2[0];
    let b1_arg = find_effect_nodes(b1_f, GPU_TAG_ATOMIC_ADD_U32)[0].2[0];
    assert_ne!(b0_f.nodes[b0_arg].op, b1_f.nodes[b1_arg].op);
    assert!(matches!(b0_f.nodes[b0_arg].op, Op::ConstInt(0)));
    assert!(matches!(b1_f.nodes[b1_arg].op, Op::ConstInt(1)));

    let sh1_m = parse_rust_module("pub fn k(x: f32) -> f32 { simd_shuffle_xor(x, 1) }")
        .expect("parse shuffle 1");
    let sh4_m = parse_rust_module("pub fn k(x: f32) -> f32 { simd_shuffle_xor(x, 4) }")
        .expect("parse shuffle 4");
    let sh1_f = &sh1_m.functions[sh1_m.entry];
    let sh4_f = &sh4_m.functions[sh4_m.entry];
    let l1 = find_effect_nodes(sh1_f, GPU_TAG_SIMD_SHUFFLE_XOR)[0].2[1];
    let l4 = find_effect_nodes(sh4_f, GPU_TAG_SIMD_SHUFFLE_XOR)[0].2[1];
    assert_ne!(sh1_f.nodes[l1].op, sh4_f.nodes[l4].op);
    assert!(matches!(sh1_f.nodes[l1].op, Op::ConstInt(1)));
    assert!(matches!(sh4_f.nodes[l4].op, Op::ConstInt(4)));

    // Fail closed in BOTH strict and permissive frontends.
    let bad_cases = [
        // Read-only &[T] buffer rejected on device atomics.
        "pub fn k(r: &[u32], i: u32) -> u32 { atomic_add_u32(r, i, 1) }",
        "pub fn k(r: &[f32], i: u32) -> f32 { atomic_add_f32(r, i, 1.0) }",
        // Non-buffer 1st arg rejected on device atomics.
        "pub fn k(x: u32) -> u32 { atomic_add_u32(x, 0, 1) }",
        // Non-constant and out-of-range SIMD lane/mask rejected.
        "pub fn k(x: f32, m: u32) -> f32 { simd_shuffle_xor(x, m) }",
        "pub fn k(x: f32, l: u32) -> f32 { simd_broadcast(x, l) }",
        "pub fn k(x: f32) -> f32 { simd_shuffle_xor(x, 32) }",
        "pub fn k(x: f32) -> f32 { simd_broadcast(x, 33) }",
        // Wrong arity rejected (free functions AND float methods).
        "pub fn k(x: f32) -> f32 { rsqrt(x, x) }",
        "pub fn k(x: f32) -> f32 { x.rsqrt(1.0) }",
        "pub fn k(x: f32) -> f32 { x.exp(1.0) }",
        "pub fn k(x: f32) -> f32 { x.ln(2.0) }",
        "pub fn k() { tg_barrier(1); }",
    ];
    for bad in bad_cases {
        assert!(parse_rust_module(bad).is_err(), "strict must reject: {bad}");
        assert!(parse_rust_fn_permissive(bad).is_err(), "permissive must reject: {bad}");
    }
}
