#![forbid(unsafe_code)]

//! Gate `G-W2G` (`v0.4.8` Wave-2 Lane G): Disjoint `+0` TCB fixes for
//! `f32` `Op::HostEffect` argument lowering (`place_host.rs:389`),
//! linear $O(|V|)$ `poison_smt` encoding (`slices.rs:395`), and bounded
//! fail-closed Z3 `:timeout` in `certify_partition_lemmas` (`feasibility.rs:321`).

use std::collections::BTreeMap;
use std::time::Instant;

use zero::asm::{compile_x86_64_object, select_function};
use zero::fe::parse_mir_module_permissive;
use zero::ir::host_effect::fnv1a_u16;
use zero::ir::{ArchProfile, CmpKind, ElemTy, Function, Op, RvsdgModule, ValueDomain};
use zero::opt::prove_and_optimize;
use zero::opt::scc_inline::{InlineBudget, inline_pure_dag};
use zero::tv::alive_slice::{
    AliveSliceConfig, SliceOutcome, allocate_alive_inputs, encode_alive_function,
    verify_pass_boundary,
};
use zero::tv::{SmtBuilder, TvVerdict, verify_emitted_kernel_bytes};

#[test]
fn law1_f32_host_effect_args_preserve_arity_and_inline_pure_dag() {
    let mut callee_bbs = String::from(
        "fn merge_area_f32(_1: f32, _2: f32) -> f32 {\n    let mut _0: f32;\n    let mut _3: bool;\n",
    );
    for i in 0..25usize {
        callee_bbs.push_str(&format!(
            "    bb{i}: {{\n        goto -> bb{};\n    }}\n",
            i + 1
        ));
    }
    callee_bbs.push_str(
        "    bb25: {\n        _3 = const true;\n        assert(move _3, \"pure\") -> [success: bb26, unwind continue];\n    }\n    bb26: {\n        _0 = Add(copy _1, copy _2);\n        return;\n    }\n}\n",
    );
    let caller_only_mir = r#"
fn caller_layout(_1: f32, _2: f32) -> f32 {
    let mut _0: f32;
    bb0: {
        _0 = merge_area_f32(copy _1, copy _2) -> [return: bb1, unwind continue];
    }
    bb1: {
        return;
    }
}
"#;
    let full_mir = format!("{caller_only_mir}\n{callee_bbs}");
    let parsed_mod = parse_mir_module_permissive(&full_mir).expect("parse caller+callee MIR");
    assert_eq!(parsed_mod.functions.len(), 2);
    let caller_fn = &parsed_mod.functions[0];
    let callee = &parsed_mod.functions[1];
    let host_args: Vec<usize> = caller_fn
        .nodes
        .iter()
        .find_map(|n| match &n.op {
            Op::HostEffect { op_tag, args, .. } if *op_tag == fnv1a_u16("merge_area_f32") => {
                Some(args.clone())
            }
            _ => None,
        })
        .expect("caller must contain Op::HostEffect for merge_area_f32");

    // Counterfactual against pre-fix bug where `.filter(|(_, ty)| !ty.is_float())` yielded 0 args.
    assert_ne!(host_args.len(), 0, "f32 args must not be stripped");
    assert_eq!(host_args.len(), 2, "expected exact 2 f32 HostEffect args");
    assert!(
        host_args
            .iter()
            .all(|&aid| caller_fn.nodes[aid].ty == ElemTy::F32),
        "all preserved HostEffect args must have ElemTy::F32"
    );

    let mut good_mod = parsed_mod.clone();
    good_mod.entry = 0;
    let good_w =
        inline_pure_dag(&mut good_mod, 0, InlineBudget::default()).expect("inline_pure_dag good");
    assert!(
        good_w.calls_eliminated >= 1,
        "expected merge_area_f32 call to inline, got {good_w:?}"
    );
    assert!(
        !good_mod.functions[0]
            .nodes
            .iter()
            .any(|n| matches!(n.op, Op::HostEffect { op_tag, .. } if op_tag == fnv1a_u16("merge_area_f32"))),
        "caller must have zero remaining merge_area_f32 HostEffect calls after inlining"
    );

    // Split-chunk path: parse caller_layout and merge_area_f32 in separate single-fn MIR modules
    // (`ctx.fn_index` in caller parse excludes `merge_area_f32`), then combine into RvsdgModule.
    let split_caller_mod =
        parse_mir_module_permissive(caller_only_mir).expect("parse caller-only MIR chunk");
    let split_callee_mod =
        parse_mir_module_permissive(&callee_bbs).expect("parse callee-only MIR chunk");
    assert_eq!(split_caller_mod.functions.len(), 1);
    assert_eq!(split_callee_mod.functions.len(), 1);
    let split_caller = split_caller_mod.functions[0].clone();
    let split_callee = split_callee_mod.functions[0].clone();
    let split_args: Vec<usize> = split_caller
        .nodes
        .iter()
        .find_map(|n| match &n.op {
            Op::HostEffect { op_tag, args, .. } if *op_tag == fnv1a_u16("merge_area_f32") => {
                Some(args.clone())
            }
            _ => None,
        })
        .expect("split caller must contain Op::HostEffect for merge_area_f32");
    assert_ne!(
        split_args.len(),
        0,
        "split-chunk bare callee f32 args must not be stripped"
    );
    assert_eq!(
        split_args.len(),
        2,
        "expected exact 2 f32 HostEffect args in split chunk"
    );
    assert!(
        split_args
            .iter()
            .all(|&aid| split_caller.nodes[aid].ty == ElemTy::F32),
        "all split-chunk preserved HostEffect args must have ElemTy::F32"
    );
    let mut split_mod = RvsdgModule {
        name: "torin_f32_split_chunk".to_owned(),
        functions: vec![split_caller, split_callee],
        entry: 0,
    };
    let split_w = inline_pure_dag(&mut split_mod, 0, InlineBudget::default())
        .expect("inline_pure_dag split_chunk");
    assert!(
        split_w.calls_eliminated >= 1,
        "expected split-chunk merge_area_f32 call to inline, got {split_w:?}"
    );
    assert!(
        !split_mod.functions[0]
            .nodes
            .iter()
            .any(|n| matches!(n.op, Op::HostEffect { op_tag, .. } if op_tag == fnv1a_u16("merge_area_f32"))),
        "split-chunk caller must have zero remaining merge_area_f32 HostEffect calls"
    );

    // Counterfactual qualified external call (`ext_crate::merge_area_f32`, absent from ctx.fn_index)
    // must still filter float args to 0.
    let ext_only_mir = caller_only_mir.replace("merge_area_f32(", "ext_crate::merge_area_f32(");
    let ext_mod =
        parse_mir_module_permissive(&ext_only_mir).expect("parse qualified external MIR chunk");
    assert_eq!(ext_mod.functions.len(), 1);
    let ext_args: Vec<usize> = ext_mod.functions[0]
        .nodes
        .iter()
        .find_map(|n| match &n.op {
            Op::HostEffect { op_tag, args, .. }
                if *op_tag == fnv1a_u16("ext_crate::merge_area_f32") =>
            {
                Some(args.clone())
            }
            _ => None,
        })
        .expect("ext caller must contain Op::HostEffect for ext_crate::merge_area_f32");
    assert_eq!(
        ext_args.len(),
        0,
        "qualified external call absent from ctx.fn_index must filter float args"
    );
    assert_ne!(split_args.len(), ext_args.len());

    // SIN counterfactual: stripping f32 args back to 0 blocks scc_inline on arity mismatch.
    let mut stripped_caller = caller_fn.clone();
    for node in &mut stripped_caller.nodes {
        if let Op::HostEffect { op_tag, args, .. } = &mut node.op
            && *op_tag == fnv1a_u16("merge_area_f32")
        {
            args.clear();
        }
    }
    let mut sin_mod = RvsdgModule {
        name: "torin_f32_sin".to_owned(),
        functions: vec![stripped_caller, callee.clone()],
        entry: 0,
    };
    let sin_w =
        inline_pure_dag(&mut sin_mod, 0, InlineBudget::default()).expect("inline_pure_dag sin");
    assert_eq!(sin_w.calls_eliminated, 0);
    assert_ne!(good_w.calls_eliminated, sin_w.calls_eliminated);
}

fn build_16_stage_select_arith_fn(name: &str, flip_last: bool, swap_cmp: bool) -> Function {
    let mut f = Function::new(name);
    let root = f.root_region;
    let d = ValueDomain::range(-1_000_000, 1_000_000);
    let mut acc = f.add_param("x", ElemTy::I64, d);
    let bound = f.add_param("y", ElemTy::I64, d);
    let c1 = f.push_node(root, ElemTy::I64, Op::ConstInt(1));
    let c2 = f.push_node(root, ElemTy::I64, Op::ConstInt(2));
    for stage in 0..16usize {
        let cmp_kind = if swap_cmp { CmpKind::Ge } else { CmpKind::Lt };
        let cond = f.push_node(root, ElemTy::Bool, Op::Cmp(cmp_kind, acc, bound));
        let doubled = f.push_node(root, ElemTy::I64, Op::Add(acc, acc));
        let inc_val = if flip_last && stage == 15 { c2 } else { c1 };
        let bumped = f.push_node(root, ElemTy::I64, Op::Add(acc, inc_val));
        let (t_val, f_val) = if swap_cmp {
            (bumped, doubled)
        } else {
            (doubled, bumped)
        };
        acc = f.push_node(root, ElemTy::I64, Op::Select { cond, t_val, f_val });
    }
    f.return_tys = vec![ElemTy::I64];
    f.set_results(root, vec![acc]);
    f
}

#[test]
fn law2_chained_16_stage_select_arith_alive_slice_linear_smt_and_refinement() {
    let src = build_16_stage_select_arith_fn("sel16_src", false, false);
    let good = build_16_stage_select_arith_fn("sel16_good", false, true);
    let sin = build_16_stage_select_arith_fn("sel16_sin", true, false);

    let mut builder = SmtBuilder::new();
    let inputs = allocate_alive_inputs(&mut builder, &src, 64).expect("allocate inputs");
    let summaries = BTreeMap::new();
    let enc_src = encode_alive_function(&mut builder, &src, "src", &inputs, 4, &summaries)
        .expect("encode src");
    let enc_good = encode_alive_function(&mut builder, &good, "good", &inputs, 4, &summaries)
        .expect("encode good");
    assert_eq!(enc_src.returns.len(), 1);
    assert_eq!(enc_good.returns.len(), 1);

    let smt_bytes = builder.render_body(4_000).len();
    assert!(
        smt_bytes < 64_000,
        "16-stage Select/arith Alive2 SMT must remain linear (< 64_000 B), got {smt_bytes} B"
    );

    let cfg = AliveSliceConfig::default();
    let good_res = verify_pass_boundary(&src, &good, &cfg).expect("verify good");
    let sin_res = verify_pass_boundary(&src, &sin, &cfg).expect("verify sin");
    assert!(
        matches!(good_res, SliceOutcome::ProvenEquivalent { .. }),
        "equivalent 16-stage Select/arith rewrite must prove UNSAT, got {good_res:?}"
    );
    assert!(
        matches!(sin_res, SliceOutcome::Counterexample { ref model, .. } if !model.is_empty()),
        "mutated 16-stage Select/arith pass must produce SAT counterexample, got {sin_res:?}"
    );
    assert_ne!(good_res, sin_res);
}

#[test]
fn law3_forced_1ms_z3_timeout_fails_closed_without_hanging() {
    let mut f = Function::new("theta_div_timeout");
    let root = f.root_region;
    let n = f.add_param("n", ElemTy::U64, ValueDomain::range(1, 3));
    let x = f.add_param("x", ElemTy::U64, ElemTy::U64.natural_domain());
    let y = f.add_param("y", ElemTy::U64, ElemTy::U64.natural_domain());

    let tb = f.new_region(root, zero::ir::RegionKind::ThetaBody { theta_node: 0 });
    let tb_i = f.add_region_arg(tb, ElemTy::U64, None);
    let tb_acc = f.add_region_arg(tb, ElemTy::U64, None);
    let tb_n = f.add_region_arg(tb, ElemTy::U64, None);
    let tb_x = f.add_region_arg(tb, ElemTy::U64, None);
    let tb_y = f.add_region_arg(tb, ElemTy::U64, None);
    let c1_tb = f.push_node(tb, ElemTy::U64, Op::ConstInt(1));
    let next_i = f.push_node(tb, ElemTy::U64, Op::Add(tb_i, c1_tb));
    let yp1 = f.push_node(tb, ElemTy::U64, Op::BitOr(tb_y, c1_tb));
    let q = f.push_node(tb, ElemTy::U64, Op::Div(tb_x, yp1));
    let p = f.push_node(tb, ElemTy::U64, Op::Mul(q, yp1));
    let next_acc = f.push_node(tb, ElemTy::U64, Op::Add(tb_acc, p));
    let cont = f.push_node(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, tb_n));
    f.set_results(tb, vec![cont, next_i, next_acc, tb_n, tb_x, tb_y]);

    let c0 = f.push_node(root, ElemTy::U64, Op::ConstInt(0));
    let theta = f.push_node(
        root,
        ElemTy::U64,
        Op::Theta {
            inputs: vec![c0, c0, n, x, y],
            body: tb,
            output_tys: vec![
                ElemTy::U64,
                ElemTy::U64,
                ElemTy::U64,
                ElemTy::U64,
                ElemTy::U64,
            ],
        },
    );
    f.regions[tb].kind = zero::ir::RegionKind::ThetaBody { theta_node: theta };
    let out = f.push_node(
        root,
        ElemTy::U64,
        Op::Project {
            owner: theta,
            index: 1,
        },
    );
    f.return_tys = vec![ElemTy::U64];
    f.set_results(root, vec![out]);

    let opt = prove_and_optimize(&f, ArchProfile::X86_64Avx2).expect("opt theta_div");
    let low = select_function(
        &opt.optimized.func,
        Some(&opt.witness),
        Some(&opt.reg_map),
        ArchProfile::X86_64Avx2,
    )
    .expect("select theta_div");
    let compiled = compile_x86_64_object(&low).expect("compile theta_div");

    let t0 = Instant::now();
    let res_1ms = verify_emitted_kernel_bytes(
        &opt.optimized.func,
        &compiled.witness,
        &compiled.code_bytes,
        None,
        1,
    );
    assert!(
        t0.elapsed().as_secs() < 5,
        "1ms Z3 timeout in byte/partition TV must not hang"
    );
    let is_proven_1ms = matches!(
        res_1ms,
        Ok(ref rep) if rep.verdict == TvVerdict::ProvenEquivalent
    );
    assert!(
        !is_proven_1ms,
        "1ms timeout must fail closed, got {res_1ms:?}"
    );

    let mut alive_1ms = AliveSliceConfig::default();
    alive_1ms.full_timeout_ms = 1;
    alive_1ms.enable_w8_prefilter = false;
    let mut div_src = Function::new("div_src_1ms");
    let ds_root = div_src.root_region;
    let dx = div_src.add_param("x", ElemTy::U64, ElemTy::U64.natural_domain());
    let dy = div_src.add_param("y", ElemTy::U64, ElemTy::U64.natural_domain());
    let dc1 = div_src.push_node(ds_root, ElemTy::U64, Op::ConstInt(1));
    let dyp1 = div_src.push_node(ds_root, ElemTy::U64, Op::BitOr(dy, dc1));
    let dq = div_src.push_node(ds_root, ElemTy::U64, Op::Div(dx, dyp1));
    let dr = div_src.push_node(ds_root, ElemTy::U64, Op::Rem(dx, dyp1));
    let dm = div_src.push_node(ds_root, ElemTy::U64, Op::Mul(dq, dyp1));
    let dsum = div_src.push_node(ds_root, ElemTy::U64, Op::Add(dm, dr));
    div_src.return_tys = vec![ElemTy::U64];
    div_src.set_results(ds_root, vec![dsum]);
    let mut div_tgt = Function::new("div_tgt_1ms");
    let dt_root = div_tgt.root_region;
    let tx = div_tgt.add_param("x", ElemTy::U64, ElemTy::U64.natural_domain());
    let _ty = div_tgt.add_param("y", ElemTy::U64, ElemTy::U64.natural_domain());
    div_tgt.return_tys = vec![ElemTy::U64];
    div_tgt.set_results(dt_root, vec![tx]);

    let alive_res_1ms = verify_pass_boundary(&div_src, &div_tgt, &alive_1ms);
    assert!(
        alive_res_1ms.is_err(),
        "1ms AliveSlice timeout on 64-bit div/mul must fail closed with Err, got {alive_res_1ms:?}"
    );
    let trivial_ok = verify_pass_boundary(&div_tgt, &div_tgt, &AliveSliceConfig::default());
    assert!(matches!(
        trivial_ok,
        Ok(SliceOutcome::ProvenEquivalent { .. })
    ));
    assert_ne!(
        is_proven_1ms,
        matches!(trivial_ok, Ok(SliceOutcome::ProvenEquivalent { .. }))
    );
}
