#![forbid(unsafe_code)]

//! Gate G-W2B (`v0.4.8` Wave-2 Lane B): Canonical whole-module closed-loop
//! wiring of `scc_inline -> aegraph_elab -> struct_soa -> adt_pack`, unified
//! TCB `verify_all` (`+0` TCB), and fail-closed `alive_slice` pass-boundary TV.

#[path = "common/rng.rs"]
mod rng;

use rng::splitmix64;
use zero::cli::closed_loop::{
    WholeModuleConfig, check_alive_verdict_fail_closed, run_whole_module_closed_loop,
    verify_pass_boundary_fail_closed, verify_whole_module_trace,
};
use zero::ir::host_effect::fnv1a_u16;
use zero::ir::{
    BufAccess, BufDecl, CmpKind, ElemTy, Function, HostOracle, Op, RegionKind, RvsdgModule,
    SideCondition, ValueDomain, ZeroStubOracle,
};
use zero::opt::adt_pack::{AdtSchema, FieldSchema, VariantSchema};
use zero::tv::TvVerdict;
use zero::tv::alive_slice::{AliveSliceConfig, PassSliceKind, TvStage};

fn mk_buf_decl(
    id: u8,
    name: &str,
    access: BufAccess,
    elem_ty: ElemTy,
    alias_group: u16,
    static_len: Option<usize>,
) -> BufDecl {
    BufDecl {
        id,
        name: name.to_owned(),
        access,
        elem_ty,
        lanes: 0,
        static_len,
        domain: ValueDomain::top(),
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
    static_len: Option<usize>,
) -> u8 {
    let bid = f.add_buf(mk_buf_decl(
        0,
        name,
        access,
        elem_ty,
        alias_group,
        static_len,
    ));
    let _p = f.add_param(name, ElemTy::Ptr, ValueDomain::top());
    if let Some(last) = f.params.last_mut() {
        last.buf = Some(bid);
    }
    bid
}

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

fn build_mid_theta_accum() -> Function {
    let mut f = Function::new("mid_theta_accum");
    f.return_tys = vec![ElemTy::U32];
    let out_buf = add_buf_param(
        &mut f,
        "out",
        BufAccess::MutNoAlias,
        ElemTy::U32,
        1,
        Some(8),
    );
    let in_buf = add_buf_param(&mut f, "inp", BufAccess::ReadOnly, ElemTy::U32, 0, Some(8));
    let seed = f.add_param(
        "seed",
        ElemTy::U32,
        ValueDomain::range(0, i128::from(u32::MAX)),
    );

    let root = f.root_region;
    let mem0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    let leaf_tag = fnv1a_u16("leaf_mix");
    let mixed_seed = f.push_node(
        root,
        ElemTy::U32,
        Op::HostEffect {
            mem: mem0,
            op_tag: leaf_tag,
            args: vec![seed],
        },
    );
    let mixed_mem = f.push_node(
        root,
        ElemTy::MemToken,
        Op::HostEffect {
            mem: mem0,
            op_tag: leaf_tag,
            args: vec![mixed_seed],
        },
    );
    let c0 = f.push_node(root, ElemTy::U64, Op::ConstInt(0));
    let c4 = f.push_node(root, ElemTy::U64, Op::ConstInt(4));

    let body = f.new_region(root, RegionKind::ThetaBody { theta_node: 0 });
    let bi = f.add_region_arg(body, ElemTy::U64, None);
    let bn = f.add_region_arg(body, ElemTy::U64, None);
    let bacc = f.add_region_arg(body, ElemTy::U32, None);
    let bseed = f.add_region_arg(body, ElemTy::U32, None);
    let bmem = f.add_region_arg(body, ElemTy::MemToken, None);

    let two = f.push_node(body, ElemTy::U64, Op::ConstInt(2));
    let one = f.push_node(body, ElemTy::U64, Op::ConstInt(1));
    let base_idx = f.push_node(body, ElemTy::U64, Op::Mul(bi, two));
    let dead_idx = f.push_node(body, ElemTy::U64, Op::Add(base_idx, one));

    let ld = f.push_node(
        body,
        ElemTy::U32,
        Op::Load {
            mem: bmem,
            buf: in_buf,
            idx: base_idx,
        },
    );
    let _ld_dead = f.push_node(
        body,
        ElemTy::U32,
        Op::Load {
            mem: bmem,
            buf: in_buf,
            idx: dead_idx,
        },
    );
    // Loop-invariant computation over `bseed` for aegraph_elab hoisting.
    let k13 = f.push_node(body, ElemTy::U32, Op::ConstInt(13));
    let k5 = f.push_node(body, ElemTy::U32, Op::ConstInt(5));
    let inv0 = f.push_node(body, ElemTy::U32, Op::BitXor(bseed, k13));
    let inv1 = f.push_node(body, ElemTy::U32, Op::Add(inv0, k5));

    let mix_inv = f.push_node(body, ElemTy::U32, Op::Add(ld, inv1));
    let sum = f.push_node(body, ElemTy::U32, Op::Add(bacc, mix_inv));
    let st = f.push_node(
        body,
        ElemTy::MemToken,
        Op::Store {
            mem: bmem,
            buf: out_buf,
            idx: bi,
            val: sum,
        },
    );
    let next_i = f.push_node(body, ElemTy::U64, Op::Add(bi, one));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, bn));
    f.set_results(body, vec![cont, next_i, bn, sum, bseed, st]);

    let theta = f.push_node(
        root,
        ElemTy::U64,
        Op::Theta {
            inputs: vec![c0, c4, mixed_seed, seed, mixed_mem],
            body,
            output_tys: vec![
                ElemTy::U64,
                ElemTy::U64,
                ElemTy::U32,
                ElemTy::U32,
                ElemTy::MemToken,
            ],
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
            index: 4,
        },
    );
    f.set_results(root, vec![res_sum]);
    f.validate().expect("valid mid_theta_accum");
    f
}

fn build_entry_kernel() -> Function {
    let mut f = Function::new("entry_kernel");
    f.return_tys = vec![ElemTy::U32];
    let dst = add_buf_param(
        &mut f,
        "dst",
        BufAccess::MutNoAlias,
        ElemTy::U32,
        2,
        Some(8),
    );
    let src = add_buf_param(&mut f, "src", BufAccess::ReadOnly, ElemTy::U32, 3, Some(8));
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

fn build_wp_module() -> RvsdgModule {
    RvsdgModule {
        name: "gw2b_wp_module".to_owned(),
        functions: vec![
            build_leaf_mix(),
            build_mid_theta_accum(),
            build_entry_kernel(),
        ],
        entry: 2,
    }
}

struct ModuleHostOracle {
    last_ret: i64,
}

impl HostOracle for ModuleHostOracle {
    fn invoke(&mut self, op_tag: u16, args: &[i64], bufs: &mut [Vec<u8>]) -> i64 {
        if op_tag == fnv1a_u16("mid_theta_accum") && args.len() == 3 {
            let seed = args[2] as u32;
            let inv = (seed ^ 13).wrapping_add(5);
            let mut acc = if seed < 10 {
                seed.wrapping_add(3)
            } else {
                seed ^ 7
            };
            for i in 0..4usize {
                let off = (i * 2) * 4;
                let v = u32::from_le_bytes(bufs[1][off..off + 4].try_into().unwrap());
                acc = acc.wrapping_add(v.wrapping_add(inv));
                bufs[0][i * 4..(i + 1) * 4].copy_from_slice(&acc.to_le_bytes());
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

#[test]
fn gate_gw2b_good_whole_module_pipeline_parity_and_all_passes_fire() {
    let in_mod = build_wp_module();
    let cfg = WholeModuleConfig {
        adt_schemas: vec![
            AdtSchema::from_variants(&[
                VariantSchema::unit(),
                VariantSchema::from_slice(1, &[FieldSchema::unsigned(16)]).unwrap(),
            ])
            .unwrap(),
        ],
        ..WholeModuleConfig::default()
    };

    let res = run_whole_module_closed_loop(&in_mod, &cfg).expect("whole_module GOOD");
    assert!(
        res.telemetry.calls_eliminated >= 2,
        "expected >= 2 inlined calls, got {}",
        res.telemetry.calls_eliminated
    );
    assert!(
        res.telemetry.aegraph_hoists >= 1,
        "expected >= 1 aegraph_elab hoist, got {}",
        res.telemetry.aegraph_hoists
    );
    assert!(
        res.telemetry.soa_fields_rewritten >= 1,
        "expected >= 1 struct_soa rewritten field, got {}",
        res.telemetry.soa_fields_rewritten
    );
    assert!(
        res.telemetry.adts_packed >= 2,
        "expected >= 2 adt_pack schemas solved, got {}",
        res.telemetry.adts_packed
    );
    assert!(res.telemetry.alive_slice_verified);
    assert!(res.telemetry.tcb_verified);
    assert!(res.telemetry.conserved);

    let entry_opt = &res.opt_module.functions[res.opt_module.entry];
    assert!(
        !entry_opt
            .nodes
            .iter()
            .any(|n| matches!(n.op, Op::HostEffect { .. })),
        "all pure-DAG HostEffects must be dissolved in entry"
    );

    let inlined_equiv = res
        .inlined_entry_equiv
        .as_ref()
        .expect("inlined entry equiv present");
    let tcb_proof = verify_whole_module_trace(
        &res.orig_module,
        &res.inlined_module,
        &res.orig_entry_safety,
        &res.module_trace,
        inlined_equiv,
    )
    .expect("unified verify_all on orig -> inlined");
    assert!(tcb_proof.rewrite_steps_checked >= 1);

    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut prev_out = None;
    for _ in 0..64 {
        let seed = (splitmix64(&mut rng) & 0xFFFF_FFFF) as i64;
        let src_vals: Vec<i64> = (0..8)
            .map(|_| i64::from((splitmix64(&mut rng) % 40) as u32))
            .collect();
        let mut orig_bufs = vec![vec![0i64; 8], src_vals.clone()];
        let mut opt_bufs = vec![vec![0i64; 8], src_vals];
        let mut oracle = ModuleHostOracle { last_ret: 0 };
        let orig_res = in_mod.functions[2]
            .eval_with_host(&[seed], &mut orig_bufs, &mut oracle)
            .expect("eval orig");
        let opt_res = entry_opt
            .eval_with_host(&[seed], &mut opt_bufs, &mut ZeroStubOracle)
            .expect("eval opt");
        assert_eq!(orig_res, opt_res, "bit-exact scalar parity");
        assert_eq!(orig_bufs[0], opt_bufs[0], "bit-exact buffer parity");
        if let Some(prev) = prev_out {
            assert_ne!(prev, opt_res[0], "SplitMix64 counterfactual sensitivity");
        }
        prev_out = Some(opt_res[0]);
    }
}

#[test]
fn gate_gw2b_sin_ablation_off_tampered_trace_and_alive_slice_fail_closed() {
    let in_mod = build_wp_module();
    let on_res = run_whole_module_closed_loop(&in_mod, &WholeModuleConfig::default())
        .expect("interproc_inline = true");

    // SIN (a): Ablation(interproc_inline = false) leaves calls_eliminated == 0.
    let off_cfg = WholeModuleConfig {
        interproc_inline: false,
        ..WholeModuleConfig::default()
    };
    let off_res =
        run_whole_module_closed_loop(&in_mod, &off_cfg).expect("interproc_inline = false");
    assert_eq!(off_res.telemetry.calls_eliminated, 0);
    assert_ne!(
        on_res.telemetry.calls_eliminated, off_res.telemetry.calls_eliminated,
        "Ablation(On vs Off) must diverge on calls_eliminated"
    );

    // SIN (b1): Tampered ModuleRewriteTrace rejected fail-closed by TCB verify_all.
    let inlined_equiv = on_res
        .inlined_entry_equiv
        .as_ref()
        .expect("inlined entry equiv");
    let clean_tcb = verify_whole_module_trace(
        &on_res.orig_module,
        &on_res.inlined_module,
        &on_res.orig_entry_safety,
        &on_res.module_trace,
        inlined_equiv,
    );
    assert!(clean_tcb.is_ok());

    let mut tampered_trace = on_res.module_trace.clone();
    for step in &mut tampered_trace.inline_trace.steps {
        for sc in &mut step.side_conditions {
            if let SideCondition::PureCalleeSite { callee_hash, .. } = sc {
                *callee_hash ^= 1;
            }
        }
    }
    let tampered_tcb = verify_whole_module_trace(
        &on_res.orig_module,
        &on_res.inlined_module,
        &on_res.orig_entry_safety,
        &tampered_trace,
        inlined_equiv,
    );
    assert!(
        tampered_tcb.is_err(),
        "tampered ModuleRewriteTrace must fail closed"
    );
    assert_ne!(clean_tcb.is_ok(), tampered_tcb.is_ok());

    // SIN (b2): alive_slice Unknown and mutated-pass counterexample fail closed (Err).
    let ok_verdict = check_alive_verdict_fail_closed(
        TvVerdict::ProvenEquivalent,
        PassSliceKind::ConstantFold,
        TvStage::FullWidth64,
    );
    let unknown_verdict = check_alive_verdict_fail_closed(
        TvVerdict::Unknown("z3 timeout".to_owned()),
        PassSliceKind::ConstantFold,
        TvStage::FullWidth64,
    );
    assert!(ok_verdict.is_ok());
    assert!(unknown_verdict.is_err());
    assert_ne!(ok_verdict.is_ok(), unknown_verdict.is_ok());

    let src_entry = &on_res.inlined_module.functions[on_res.inlined_module.entry];
    let tgt_entry = &on_res.opt_module.functions[on_res.opt_module.entry];
    let clean_tv =
        verify_pass_boundary_fail_closed(src_entry, tgt_entry, &AliveSliceConfig::default());
    assert!(clean_tv.is_ok());

    let mut mutated_tgt = tgt_entry.clone();
    let add_idx = mutated_tgt
        .nodes
        .iter()
        .position(|n| matches!(n.op, Op::Add(..)))
        .expect("Add node in optimized entry");
    if let Op::Add(a, b) = mutated_tgt.nodes[add_idx].op {
        mutated_tgt.nodes[add_idx].op = Op::Sub(a, b);
    }
    let mutated_tv =
        verify_pass_boundary_fail_closed(src_entry, &mutated_tgt, &AliveSliceConfig::default());
    assert!(
        mutated_tv.is_err(),
        "mutated pass output must fail closed in alive_slice TV"
    );
    assert_ne!(clean_tv.is_ok(), mutated_tv.is_ok());
}
