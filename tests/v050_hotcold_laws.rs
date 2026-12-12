#![forbid(unsafe_code)]

use zero::asm::x86_64::{
    ExecHostStub, ExecSpec, compile_x86_64_exec_with_hosts_and_layout,
    compile_x86_64_object_with_layout,
};
use zero::asm::{LoweredFunction, select_function};
use zero::cli::run_elf_exec_atomic;
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, CmpKind, ElemTy, Function, HostOracle, MachineOp, NodeId, Op,
    ParamDecl, RegionKind, RvsdgModule, ValueDomain,
};
use zero::monoid::{MonoidEpilogueOp, MonoidFoldOp, ThetaLoc, detect_fold_epilogue};
use zero::opt::hot_path_split::{
    ThetaHotPathClass, classify_theta_hot_path, split_pure_hot_path_cold_exit_thetas,
};
use zero::opt::{
    GUARDED_BAILOUT_HOST_TAG, VerificationRegime, prove_and_optimize, synthesize_guarded_bailout,
};
use zero::tcb::verify_all;

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[derive(Default)]
struct FixedTagOracle {
    calls: Vec<u16>,
}

impl HostOracle for FixedTagOracle {
    fn invoke(&mut self, op_tag: u16, _args: &[i64], _bufs: &mut [Vec<u8>]) -> i64 {
        self.calls.push(op_tag);
        match op_tag {
            GUARDED_BAILOUT_HOST_TAG => 0xBA11_0001,
            0x7101 => 0x11,
            0x7102 => 0x22,
            0x7103 => 0x33,
            _ => 0,
        }
    }
}

fn build_rfc1071_epilogue_fn(acc_ty: ElemTy) -> (Function, ThetaLoc, usize) {
    let mut f = Function::new("rfc1071_epilogue_probe");
    let root = f.root_region;
    let buf = f.add_buf(BufDecl {
        id: 0,
        name: "pkt".to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::U16,
        lanes: 1,
        static_len: Some(64),
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    });
    let bp = f.add_region_arg(root, ElemTy::Ptr, None);
    f.params.push(ParamDecl {
        name: "pkt".to_owned(),
        ty: ElemTy::Ptr,
        buf: Some(buf),
        domain: ValueDomain::top(),
    });
    f.return_tys = vec![ElemTy::U16];

    let mem0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    let c0_i64 = f.push_node(root, ElemTy::I64, Op::ConstInt(0));
    let c0_acc = f.push_node(root, acc_ty, Op::ConstInt(0));
    let _ = bp;

    let body = f.new_region(root, RegionKind::ThetaBody { theta_node: 0 });
    let bi = f.add_region_arg(body, ElemTy::I64, None);
    let bacc = f.add_region_arg(body, acc_ty, None);
    let bm = f.add_region_arg(body, ElemTy::MemToken, None);
    let c1 = f.push_node(body, ElemTy::I64, Op::ConstInt(1));
    let c64 = f.push_node(body, ElemTy::I64, Op::ConstInt(64));
    let ld = f.push_node(
        body,
        ElemTy::U16,
        Op::Load {
            mem: bm,
            buf,
            idx: bi,
        },
    );
    let ld_acc = f.push_node(
        body,
        acc_ty,
        Op::Cast {
            val: ld,
            to: acc_ty,
            signed: false,
        },
    );
    let nacc = f.push_node(body, acc_ty, Op::Add(bacc, ld_acc));
    let ni = f.push_node(body, ElemTy::I64, Op::Add(bi, c1));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Lt, ni, c64));
    f.set_results(body, vec![cont, ni, nacc, bm]);

    let th = f.push_node(
        root,
        ElemTy::I64,
        Op::Theta {
            inputs: vec![c0_i64, c0_acc, mem0],
            body,
            output_tys: vec![ElemTy::I64, acc_ty, ElemTy::MemToken],
        },
    );
    if let RegionKind::ThetaBody { theta_node } = &mut f.regions[body].kind {
        *theta_node = th;
    }
    let acc_out = f.push_node(
        root,
        acc_ty,
        Op::Project {
            owner: th,
            index: 1,
        },
    );
    let s16 = f.push_node(root, acc_ty, Op::ConstInt(16));
    let mffff = f.push_node(root, acc_ty, Op::ConstInt(0xFFFF));
    let hi = f.push_node(root, acc_ty, Op::Ushr(acc_out, s16));
    let lo = f.push_node(root, acc_ty, Op::BitAnd(acc_out, mffff));
    let fold1 = f.push_node(root, acc_ty, Op::Add(lo, hi));
    let hi2 = f.push_node(root, acc_ty, Op::Ushr(fold1, s16));
    let lo2 = f.push_node(root, acc_ty, Op::BitAnd(fold1, mffff));
    let fold2 = f.push_node(root, acc_ty, Op::Add(lo2, hi2));
    let inv = f.push_node(root, acc_ty, Op::BitNot(fold2));
    let ret16 = f.push_node(
        root,
        ElemTy::U16,
        Op::Cast {
            val: inv,
            to: ElemTy::U16,
            signed: false,
        },
    );
    f.set_results(root, vec![ret16]);
    f.validate().unwrap();
    let loc = ThetaLoc {
        theta_node: th,
        theta_body: body,
        theta_inputs: vec![c0_i64, c0_acc, mem0],
        outer_gamma: None,
        outer_gamma_chain: Vec::new(),
        post_exit_gammas: Vec::new(),
    };
    (f, loc, 1)
}

#[test]
fn law1_rfc1071_epilogue_acc_bits_32_vs_64_counterfactual() {
    let (f32, loc32, slot32) = build_rfc1071_epilogue_fn(ElemTy::U32);
    let (f64, loc64, slot64) = build_rfc1071_epilogue_fn(ElemTy::U64);
    let r32 = detect_fold_epilogue(&f32, &loc32, slot32, MonoidFoldOp::Add, ElemTy::U16);
    let r64 = detect_fold_epilogue(&f64, &loc64, slot64, MonoidFoldOp::Add, ElemTy::U16);
    assert_eq!(r32, Some((false, MonoidEpilogueOp::Rfc1071Fold16)));
    assert_eq!(r64, None);
    assert_ne!(r32, r64);
}

fn push_cold_trap_gamma(
    f: &mut Function,
    body: usize,
    mem: NodeId,
    idx: NodeId,
    lim: NodeId,
    op_tag: u16,
) -> (NodeId, NodeId) {
    let in_b = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, idx, lim));
    let br0 = f.new_region(
        body,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let m0 = f.add_region_arg(br0, ElemTy::MemToken, None);
    let fx = f.push_node(
        br0,
        ElemTy::MemToken,
        Op::HostEffect {
            mem: m0,
            op_tag,
            args: Vec::new(),
        },
    );
    let c0_b = f.push_node(br0, ElemTy::Bool, Op::ConstInt(0));
    f.set_results(br0, vec![c0_b, fx]);

    let br1 = f.new_region(
        body,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let m1 = f.add_region_arg(br1, ElemTy::MemToken, None);
    let c1_b = f.push_node(br1, ElemTy::Bool, Op::ConstInt(1));
    f.set_results(br1, vec![c1_b, m1]);

    let g = f.push_node(
        body,
        ElemTy::Bool,
        Op::Gamma {
            pred: in_b,
            inputs: vec![mem],
            branches: vec![br0, br1],
            output_tys: vec![ElemTy::Bool, ElemTy::MemToken],
        },
    );
    for (bi, br) in [br0, br1].into_iter().enumerate() {
        f.regions[br].kind = RegionKind::GammaBranch {
            gamma_node: g,
            branch_idx: bi,
        };
    }
    let ok = f.push_node(body, ElemTy::Bool, Op::Project { owner: g, index: 0 });
    let gm = f.push_node(body, ElemTy::MemToken, Op::Project { owner: g, index: 1 });
    (ok, gm)
}

fn build_two_slice_xor_multi_gamma_fn(impure_hot_path: bool) -> Function {
    let mut f = Function::new("two_slice_xor_multi_gamma");
    let root = f.root_region;
    let out_buf = f.add_buf(BufDecl {
        id: 0,
        name: "out".to_owned(),
        access: BufAccess::MutNoAlias,
        elem_ty: ElemTy::U8,
        lanes: 1,
        static_len: Some(16),
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 1,
    });
    let in_buf = f.add_buf(BufDecl {
        id: 1,
        name: "in_".to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::U8,
        lanes: 1,
        static_len: Some(16),
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 2,
    });
    let _p_out = f.add_region_arg(root, ElemTy::Ptr, None);
    f.params.push(ParamDecl {
        name: "out".to_owned(),
        ty: ElemTy::Ptr,
        buf: Some(out_buf),
        domain: ValueDomain::top(),
    });
    let _p_in = f.add_region_arg(root, ElemTy::Ptr, None);
    f.params.push(ParamDecl {
        name: "in_".to_owned(),
        ty: ElemTy::Ptr,
        buf: Some(in_buf),
        domain: ValueDomain::top(),
    });
    let n_param = f.add_param("n", ElemTy::I64, ValueDomain::top());
    f.return_tys = vec![ElemTy::I64];

    let mem0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    let c0 = f.push_node(root, ElemTy::I64, Op::ConstInt(0));
    let lim_out = f.push_node(root, ElemTy::I64, Op::ConstInt(14));
    let lim_in = f.push_node(root, ElemTy::I64, Op::ConstInt(12));
    let sl_out = f.push_node(root, ElemTy::I64, Op::SliceLen(out_buf));
    let sl_in = f.push_node(root, ElemTy::I64, Op::SliceLen(in_buf));

    let body = f.new_region(root, RegionKind::ThetaBody { theta_node: 0 });
    let bi = f.add_region_arg(body, ElemTy::I64, None);
    let bacc = f.add_region_arg(body, ElemTy::I64, None);
    let bm = f.add_region_arg(body, ElemTy::MemToken, None);

    let (ok1, m1) = push_cold_trap_gamma(&mut f, body, bm, bi, lim_out, 0x7101);
    let (ok2, m2) = push_cold_trap_gamma(&mut f, body, m1, bi, lim_in, 0x7102);

    let m_hot = if impure_hot_path {
        f.push_node(
            body,
            ElemTy::MemToken,
            Op::HostEffect {
                mem: m2,
                op_tag: 0x7103,
                args: Vec::new(),
            },
        )
    } else {
        m2
    };
    let chk_out = f.push_node(
        body,
        ElemTy::I64,
        Op::BoundsCheck {
            idx: bi,
            len: sl_out,
        },
    );
    let chk_in = f.push_node(
        body,
        ElemTy::I64,
        Op::BoundsCheck {
            idx: bi,
            len: sl_in,
        },
    );
    let ld_out = f.push_node(
        body,
        ElemTy::U8,
        Op::Load {
            mem: m_hot,
            buf: out_buf,
            idx: chk_out,
        },
    );
    f.bind_proof_guard(body, ld_out, chk_out);
    let ld_in = f.push_node(
        body,
        ElemTy::U8,
        Op::Load {
            mem: m_hot,
            buf: in_buf,
            idx: chk_in,
        },
    );
    f.bind_proof_guard(body, ld_in, chk_in);
    let xored = f.push_node(body, ElemTy::U8, Op::BitXor(ld_out, ld_in));
    let st = f.push_node(
        body,
        ElemTy::MemToken,
        Op::Store {
            mem: m_hot,
            buf: out_buf,
            idx: chk_out,
            val: xored,
        },
    );
    f.bind_proof_guard(body, st, chk_out);
    let x_i64 = f.push_node(
        body,
        ElemTy::I64,
        Op::Cast {
            val: xored,
            to: ElemTy::I64,
            signed: false,
        },
    );
    let nacc = f.push_node(body, ElemTy::I64, Op::Add(bacc, x_i64));
    let c1 = f.push_node(body, ElemTy::I64, Op::ConstInt(1));
    let ni = f.push_node(body, ElemTy::I64, Op::Add(bi, c1));
    let lt_n = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Lt, ni, n_param));
    let lt_16 = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Lt, ni, sl_out));
    let loop_cond = f.push_node(body, ElemTy::Bool, Op::BitAnd(lt_n, lt_16));
    let ok_both = f.push_node(body, ElemTy::Bool, Op::BitAnd(ok1, ok2));
    let cont = f.push_node(body, ElemTy::Bool, Op::BitAnd(ok_both, loop_cond));
    f.set_results(body, vec![cont, ni, nacc, st]);

    let th = f.push_node(
        root,
        ElemTy::I64,
        Op::Theta {
            inputs: vec![c0, c0, mem0],
            body,
            output_tys: vec![ElemTy::I64, ElemTy::I64, ElemTy::MemToken],
        },
    );
    if let RegionKind::ThetaBody { theta_node } = &mut f.regions[body].kind {
        *theta_node = th;
    }
    let acc_out = f.push_node(
        root,
        ElemTy::I64,
        Op::Project {
            owner: th,
            index: 1,
        },
    );
    f.set_results(root, vec![acc_out]);
    f.validate().unwrap();
    f
}

fn find_thetas(func: &Function) -> Vec<NodeId> {
    func.nodes
        .iter()
        .filter_map(|n| matches!(n.op, Op::Theta { .. }).then_some(n.id))
        .collect()
}

#[test]
fn law2_multi_gamma_hot_path_split_and_impure_counterfactual() {
    let clean = build_two_slice_xor_multi_gamma_fn(false);
    let impure = build_two_slice_xor_multi_gamma_fn(true);

    let cls_clean = classify_theta_hot_path(&clean, find_thetas(&clean)[0]);
    let cls_impure = classify_theta_hot_path(&impure, find_thetas(&impure)[0]);
    assert!(matches!(
        cls_clean,
        ThetaHotPathClass::PureHotPathColdExit { .. }
    ));
    assert_eq!(cls_impure, ThetaHotPathClass::ImpureHotPath);
    assert_ne!(cls_clean, cls_impure);

    let mut split = clean.clone();
    let rep = split_pure_hot_path_cold_exit_thetas(&mut split);
    assert_eq!(rep.split_hot_cold, 1);
    split.validate().unwrap();
    let split_thetas = find_thetas(&split);
    assert!(!split_thetas.is_empty());
    assert!(
        split_thetas
            .iter()
            .all(|&t| classify_theta_hot_path(&split, t) == ThetaHotPathClass::PureWhole)
    );

    let mut bad = impure.clone();
    assert_eq!(
        split_pure_hot_path_cold_exit_thetas(&mut bad).split_hot_cold,
        0
    );

    let opt = prove_and_optimize(&clean, ArchProfile::X86_64Avx2).unwrap();
    let lf = select_function(
        &opt.optimized.func,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        ArchProfile::X86_64Avx2,
    )
    .unwrap();
    let (compiled, layout) = compile_x86_64_object_with_layout(&lf).unwrap();
    assert_eq!(layout.first_cold_offset, layout.hot_code_bytes);
    assert_eq!(
        layout.hot_code_bytes + layout.cold_code_bytes,
        layout.total_code_bytes
    );
    verify_all(
        &RvsdgModule::single(clean.clone()),
        &RvsdgModule::single(opt.optimized.func.clone()),
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &compiled.witness,
    )
    .unwrap();

    let mut rng = 0x5EED_2026_CAFE_1234u64;
    for (idx, n_val) in [8i64, 16, 20].into_iter().enumerate() {
        let mut b_out0: Vec<i64> = (0..16)
            .map(|_| (splitmix64(&mut rng) & 0xFF) as i64)
            .collect();
        let b_in0: Vec<i64> = (0..16)
            .map(|_| (splitmix64(&mut rng) & 0xFF) as i64)
            .collect();
        let b_out1 = b_out0.clone();
        let mut o0 = FixedTagOracle::default();
        let mut o1 = FixedTagOracle::default();
        let r0 = clean
            .eval_with_host(&[n_val], &mut [b_out0.clone(), b_in0.clone()], &mut o0)
            .unwrap();
        let r1 = split
            .eval_with_host(&[n_val], &mut [b_out1, b_in0], &mut o1)
            .unwrap();
        assert_eq!(r0, r1, "case {idx} n={n_val}");
        assert_eq!(o0.calls, o1.calls, "case {idx} host calls");
        b_out0.clear();
    }
}

fn build_guard_bailout_candidate() -> Function {
    let mut f = Function::new("div_guard_bailout_kernel");
    let a = f.add_param("a", ElemTy::I64, ValueDomain::top());
    let b = f.add_param("b", ElemTy::I64, ValueDomain::top());
    f.return_tys = vec![ElemTy::I64];
    let r = f.root_region;
    let mem = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let q = f.push_node(r, ElemTy::I64, Op::Div(a, b));
    let _ = mem;
    f.set_results(r, vec![q]);
    f.validate().unwrap();
    f
}

fn verify_layout_and_exec_parity(
    tag: &str,
    orig: &Function,
    func: &Function,
    stubs: &[ExecHostStub],
    scalar_cases: &[Vec<i64>],
    buf_cases: &[Vec<Vec<u8>>],
) {
    let opt = prove_and_optimize(func, ArchProfile::X86_64Avx2).unwrap();
    let lf: LoweredFunction = select_function(
        &opt.optimized.func,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        ArchProfile::X86_64Avx2,
    )
    .unwrap();

    let (obj, obj_layout) = compile_x86_64_object_with_layout(&lf).unwrap();
    assert!(
        obj_layout.cold_code_bytes > 0,
        "{tag}: expected cold_code_bytes > 0"
    );
    assert_eq!(
        obj_layout.first_cold_offset, obj_layout.hot_code_bytes,
        "{tag}: first_cold_offset {} != hot_code_bytes {}",
        obj_layout.first_cold_offset, obj_layout.hot_code_bytes
    );
    assert_eq!(
        obj_layout.hot_code_bytes + obj_layout.cold_code_bytes,
        obj_layout.total_code_bytes
    );
    let blocks = &obj.witness.blocks;
    let first_cold_idx = blocks
        .iter()
        .position(|blk| blk.byte_offset >= obj_layout.first_cold_offset)
        .expect("expected at least one cold block");
    assert!(first_cold_idx > 0, "{tag}: entry block cannot be cold");
    for (idx, blk) in blocks.iter().enumerate() {
        assert_eq!(blk.block_id, idx);
        if idx < first_cold_idx {
            assert!(blk.byte_offset + blk.byte_len <= obj_layout.hot_code_bytes);
            assert!(
                !blk.instrs
                    .iter()
                    .any(|ins| matches!(ins.op, MachineOp::HostBarrier { .. })),
                "{tag}: HostBarrier leaked into hot block {idx}"
            );
        } else {
            assert!(blk.byte_offset >= obj_layout.first_cold_offset);
        }
    }
    verify_all(
        &RvsdgModule::single(orig.clone()),
        &RvsdgModule::single(opt.optimized.func.clone()),
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &obj.witness,
    )
    .unwrap();

    let mut outputs = Vec::new();
    for (case_idx, scalars) in scalar_cases.iter().enumerate() {
        let bufs_u8 = &buf_cases[case_idx];
        let mut bufs_i64: Vec<Vec<i64>> = bufs_u8
            .iter()
            .map(|b| b.iter().map(|&x| i64::from(x)).collect())
            .collect();
        let mut oracle = FixedTagOracle::default();
        let expected = opt
            .optimized
            .func
            .eval_with_host(scalars, &mut bufs_i64, &mut oracle)
            .unwrap();
        let (exec, exec_layout) = compile_x86_64_exec_with_hosts_and_layout(
            &lf,
            &ExecSpec {
                buf_inputs: bufs_u8.clone(),
                scalar_args: scalars.clone(),
                primary_out_buf: None,
                bench_iters: 1,
                exit_checksum: false,
                batch_blocks: 1,
            },
            stubs,
        )
        .unwrap();
        assert_eq!(exec_layout, obj_layout);
        let (stdout, _) =
            run_elf_exec_atomic(&format!("{tag}_{case_idx}"), &exec.elf_bytes).unwrap();
        let got = i64::from_le_bytes(stdout[..8].try_into().unwrap());
        assert_eq!(
            got, expected[0],
            "{tag} case {case_idx} ET_EXEC != eval_with_host"
        );
        outputs.push(got);
    }
    assert!(outputs.windows(2).any(|w| w[0] != w[1]));
}

#[test]
fn law3_x86_hot_cold_layout_non_interleaved() {
    let raw_div = build_guard_bailout_candidate();
    let gb = synthesize_guarded_bailout(&raw_div);
    assert_eq!(gb.regime, VerificationRegime::GuardedSafeBailout);
    let guarded = gb.guarded_fn.unwrap();
    let bail_stub = ExecHostStub {
        op_tag: GUARDED_BAILOUT_HOST_TAG,
        code: [
            &[0x48u8, 0xB8][..],
            &0xBA11_0001u64.to_le_bytes()[..],
            &[0xC3u8][..],
        ]
        .concat(),
    };
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let a1 = ((splitmix64(&mut rng) % 900) + 100) as i64;
    let b1 = ((splitmix64(&mut rng) % 19) + 2) as i64;
    verify_layout_and_exec_parity(
        "guarded_bailout_div",
        &guarded,
        &guarded,
        &[bail_stub],
        &[vec![a1, b1], vec![a1, 0]],
        &[vec![], vec![]],
    );

    let multi = build_two_slice_xor_multi_gamma_fn(false);
    let stubs = vec![
        ExecHostStub {
            op_tag: 0x7101,
            code: vec![0x48, 0xC7, 0xC0, 0x11, 0, 0, 0, 0xC3],
        },
        ExecHostStub {
            op_tag: 0x7102,
            code: vec![0x48, 0xC7, 0xC0, 0x22, 0, 0, 0, 0xC3],
        },
    ];
    let b_out: Vec<u8> = (0..16)
        .map(|_| (splitmix64(&mut rng) & 0xFF) as u8)
        .collect();
    let b_in: Vec<u8> = (0..16)
        .map(|_| (splitmix64(&mut rng) & 0xFF) as u8)
        .collect();
    verify_layout_and_exec_parity(
        "multi_gamma_hot_cold",
        &multi,
        &multi,
        &stubs,
        &[vec![8], vec![20]],
        &[vec![b_out.clone(), b_in.clone()], vec![b_out, b_in]],
    );
}
