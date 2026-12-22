#![forbid(unsafe_code)]

//! Gate G-SOA (`v0.4.7` Cone W2-C): Titzer affine strided AoS-to-SoA scalarization,
//! dead-field elimination, unit-stride splitting, SplitMix64 differential `Function::eval`
//! + native lowering parity, and fail-closed `assert_ne!` negative knockouts.

#[path = "common/rng.rs"]
mod rng;

use rng::splitmix64;
use zero::cli::{CertifiedArtifact, CompileTarget, compile_and_verify_function};
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, CmpKind, ElemTy, Function, Op, RvsdgModule, ValueDomain,
};
use zero::opt::struct_soa::{SoaRejectReason, detect_strided_aos, rewrite_aos_to_soa};
use zero::opt::{analyze_function, prove_and_optimize};
use zero::tcb::verify_all;

fn mk_aos_buf(
    id: u8,
    name: &str,
    access: BufAccess,
    alias_group: u16,
    len: Option<usize>,
) -> BufDecl {
    BufDecl {
        id,
        name: name.to_owned(),
        access,
        elem_ty: ElemTy::I64,
        lanes: 0,
        static_len: len,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group,
    }
}

/// Builds a counted `Op::Theta` AoS kernel over `stride` (`2`, `3`, `4`, or `8`),
/// reading live fields (`0` and `stride - 1`) plus an optional dead unused field `1`
/// (when `stride >= 3`), and optionally writing to `out_buf` or `aos_buf`.
fn build_aos_sum_kernel(
    stride: i64,
    n_limit: i64,
    with_dead_field: bool,
    with_host_barrier: bool,
    alias_write_group: Option<u16>,
    unbounded_n: bool,
) -> Function {
    let mut f = Function::new(format!("aos_stride_{stride}"));
    f.return_tys = vec![ElemTy::I64];

    let static_len = if unbounded_n {
        None
    } else {
        Some((n_limit as usize) * (stride as usize))
    };
    let b_aos = f.add_buf(mk_aos_buf(0, "aos", BufAccess::ReadOnly, 10, static_len));
    let b_alias = alias_write_group.map(|ag| {
        f.add_buf(mk_aos_buf(
            1,
            "alias_wr",
            BufAccess::MutNoAlias,
            ag,
            static_len,
        ))
    });
    let n_dom = if unbounded_n {
        ValueDomain::range(0, i128::from(i64::MAX))
    } else {
        ValueDomain::range(0, i128::from(n_limit))
    };
    let n_param = f.add_param("n", ElemTy::I64, n_dom);

    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let c0 = f.push_node(r, ElemTy::I64, Op::ConstInt(0));
    let c1 = f.push_node(r, ElemTy::I64, Op::ConstInt(1));
    let c_stride = f.push_node(r, ElemTy::I64, Op::ConstInt(stride));

    let body = f.new_region(r, zero::ir::RegionKind::ThetaBody { theta_node: 0 });
    let arg_mem = f.add_region_arg(body, ElemTy::MemToken, None);
    let arg_k = f.add_region_arg(body, ElemTy::I64, None);
    let arg_acc = f.add_region_arg(body, ElemTy::I64, None);
    let arg_lim = f.add_region_arg(body, ElemTy::I64, None);

    let mut cur_mem = arg_mem;
    if with_host_barrier {
        let he = f.push_node(
            body,
            ElemTy::MemToken,
            Op::HostEffect {
                mem: cur_mem,
                op_tag: 0x1001,
                args: vec![arg_k],
            },
        );
        cur_mem = he;
    }

    let base = f.push_node(body, ElemTy::I64, Op::Mul(arg_k, c_stride));
    let idx0 = base;
    let ld0 = f.push_node(
        body,
        ElemTy::I64,
        Op::Load {
            mem: cur_mem,
            buf: b_aos,
            idx: idx0,
        },
    );

    cur_mem = ld0;
    if with_dead_field && stride >= 3 {
        let cf1 = f.push_node(body, ElemTy::I64, Op::ConstInt(1));
        let idx1 = f.push_node(body, ElemTy::I64, Op::Add(base, cf1));
        let ld_dead = f.push_node(
            body,
            ElemTy::I64,
            Op::Load {
                mem: cur_mem,
                buf: b_aos,
                idx: idx1,
            },
        );
        cur_mem = ld_dead;
    }

    let last_off = f.push_node(body, ElemTy::I64, Op::ConstInt(stride - 1));
    let idx_last = f.push_node(body, ElemTy::I64, Op::Add(base, last_off));
    let ld_last = f.push_node(
        body,
        ElemTy::I64,
        Op::Load {
            mem: cur_mem,
            buf: b_aos,
            idx: idx_last,
        },
    );
    cur_mem = ld_last;

    if let Some(abuf) = b_alias {
        let st = f.push_node(
            body,
            ElemTy::MemToken,
            Op::Store {
                mem: cur_mem,
                buf: abuf,
                idx: arg_k,
                val: ld0,
            },
        );
        cur_mem = st;
    }

    let sum_pair = f.push_node(body, ElemTy::I64, Op::Add(ld0, ld_last));
    let next_acc = f.push_node(body, ElemTy::I64, Op::Add(arg_acc, sum_pair));
    let next_k = f.push_node(body, ElemTy::I64, Op::Add(arg_k, c1));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Lt, next_k, arg_lim));
    f.set_results(body, vec![cont, cur_mem, next_k, next_acc, arg_lim]);

    let theta = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Theta {
            inputs: vec![mem0, c0, c0, n_param],
            body,
            output_tys: vec![ElemTy::MemToken, ElemTy::I64, ElemTy::I64, ElemTy::I64],
        },
    );
    let out_acc = f.push_node(
        r,
        ElemTy::I64,
        Op::Project {
            owner: theta,
            index: 2,
        },
    );
    f.set_results(r, vec![out_acc]);
    f
}

/// Builds a mutable AoS read-modify-write kernel (`stride = 2`) with a forwarding
/// `Store(k * 2 + 0, v) -> Load(k * 2 + 0)` pair plus a unit-stride output buffer.
fn build_aos_rmw_kernel(n_limit: i64) -> Function {
    let mut f = Function::new("aos_rmw_stride2");
    f.return_tys = vec![ElemTy::I64];

    let b_aos = f.add_buf(mk_aos_buf(
        0,
        "aos_rw",
        BufAccess::MutNoAlias,
        20,
        Some((n_limit as usize) * 2),
    ));
    let n_param = f.add_param("n", ElemTy::I64, ValueDomain::range(0, i128::from(n_limit)));

    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let c0 = f.push_node(r, ElemTy::I64, Op::ConstInt(0));
    let c1 = f.push_node(r, ElemTy::I64, Op::ConstInt(1));
    let c2 = f.push_node(r, ElemTy::I64, Op::ConstInt(2));
    let c7 = f.push_node(r, ElemTy::I64, Op::ConstInt(7));

    let body = f.new_region(r, zero::ir::RegionKind::ThetaBody { theta_node: 0 });
    let arg_mem = f.add_region_arg(body, ElemTy::MemToken, None);
    let arg_k = f.add_region_arg(body, ElemTy::I64, None);
    let arg_acc = f.add_region_arg(body, ElemTy::I64, None);
    let arg_lim = f.add_region_arg(body, ElemTy::I64, None);

    let idx0 = f.push_node(body, ElemTy::I64, Op::Mul(arg_k, c2));
    let idx1 = f.push_node(body, ElemTy::I64, Op::Add(idx0, c1));
    let ld0 = f.push_node(
        body,
        ElemTy::I64,
        Op::Load {
            mem: arg_mem,
            buf: b_aos,
            idx: idx0,
        },
    );
    let ld1 = f.push_node(
        body,
        ElemTy::I64,
        Op::Load {
            mem: ld0,
            buf: b_aos,
            idx: idx1,
        },
    );
    let upd0 = f.push_node(body, ElemTy::I64, Op::Add(ld0, c7));
    let st0 = f.push_node(
        body,
        ElemTy::MemToken,
        Op::Store {
            mem: ld1,
            buf: b_aos,
            idx: idx0,
            val: upd0,
        },
    );
    // Redundant reload of field 0 right after storing upd0 to field 0.
    let ld0_again = f.push_node(
        body,
        ElemTy::I64,
        Op::Load {
            mem: st0,
            buf: b_aos,
            idx: idx0,
        },
    );
    let mix = f.push_node(body, ElemTy::I64, Op::Add(ld0_again, ld1));
    let next_acc = f.push_node(body, ElemTy::I64, Op::Add(arg_acc, mix));
    let next_k = f.push_node(body, ElemTy::I64, Op::Add(arg_k, c1));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Lt, next_k, arg_lim));
    f.set_results(body, vec![cont, ld0_again, next_k, next_acc, arg_lim]);

    let theta = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Theta {
            inputs: vec![mem0, c0, c0, n_param],
            body,
            output_tys: vec![ElemTy::MemToken, ElemTy::I64, ElemTy::I64, ElemTy::I64],
        },
    );
    let out_acc = f.push_node(
        r,
        ElemTy::I64,
        Op::Project {
            owner: theta,
            index: 2,
        },
    );
    f.set_results(r, vec![out_acc]);
    f
}

/// Builds an invalid AoS kernel with either dynamic stride or out-of-range field offset.
fn build_bad_index_aos_kernel(dynamic_stride: bool, out_of_range_off: i64) -> Function {
    let mut f = Function::new("aos_bad_index");
    f.return_tys = vec![ElemTy::I64];

    let b_aos = f.add_buf(mk_aos_buf(0, "aos", BufAccess::ReadOnly, 10, Some(128)));
    let n_param = f.add_param("n", ElemTy::I64, ValueDomain::range(0, 16));
    let dyn_s = f.add_param("dyn_stride", ElemTy::I64, ValueDomain::range(1, 4));

    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let c0 = f.push_node(r, ElemTy::I64, Op::ConstInt(0));
    let c1 = f.push_node(r, ElemTy::I64, Op::ConstInt(1));
    let c4 = f.push_node(r, ElemTy::I64, Op::ConstInt(4));
    let c_off = f.push_node(r, ElemTy::I64, Op::ConstInt(out_of_range_off));

    let body = f.new_region(r, zero::ir::RegionKind::ThetaBody { theta_node: 0 });
    let arg_mem = f.add_region_arg(body, ElemTy::MemToken, None);
    let arg_k = f.add_region_arg(body, ElemTy::I64, None);
    let arg_acc = f.add_region_arg(body, ElemTy::I64, None);
    let arg_lim = f.add_region_arg(body, ElemTy::I64, None);

    let stride_node = if dynamic_stride { dyn_s } else { c4 };
    let scaled = f.push_node(body, ElemTy::I64, Op::Mul(arg_k, stride_node));
    let idx = if dynamic_stride {
        scaled
    } else {
        f.push_node(body, ElemTy::I64, Op::Add(scaled, c_off))
    };
    let ld = f.push_node(
        body,
        ElemTy::I64,
        Op::Load {
            mem: arg_mem,
            buf: b_aos,
            idx,
        },
    );
    let next_acc = f.push_node(body, ElemTy::I64, Op::Add(arg_acc, ld));
    let next_k = f.push_node(body, ElemTy::I64, Op::Add(arg_k, c1));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Lt, next_k, arg_lim));
    f.set_results(body, vec![cont, ld, next_k, next_acc, arg_lim]);

    let theta = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Theta {
            inputs: vec![mem0, c0, c0, n_param],
            body,
            output_tys: vec![ElemTy::MemToken, ElemTy::I64, ElemTy::I64, ElemTy::I64],
        },
    );
    let out_acc = f.push_node(
        r,
        ElemTy::I64,
        Op::Project {
            owner: theta,
            index: 2,
        },
    );
    f.set_results(r, vec![out_acc]);
    f
}

#[test]
fn gate_g_soa_good_splitmix64_parity_and_native_lowering() {
    let mut seed = 0x50A0_0470_C0DE_0001u64;

    for &stride in &[2i64, 3, 4, 8] {
        let orig = build_aos_sum_kernel(stride, 32, true, false, None, false);
        orig.validate().expect("orig AoS valid");

        let res = rewrite_aos_to_soa(&orig).expect("rewrite AoS to SoA");
        assert!(res.report.changed, "stride {stride} must rewrite");
        assert!(
            res.report.rewritten_fields > 0,
            "stride {stride} rewritten_fields must be > 0"
        );
        assert_eq!(res.report.split_buffers, 1);
        let layout = res.layout.as_ref().expect("layout plan present");
        assert_eq!(layout.splits[0].field_to_col_buf.len(), 2);
        if stride >= 3 {
            assert_eq!(res.report.eliminated_dead_loads, 1);
        }

        // Verify all loads in rewritten Theta now use unit-stride `idx == tb_k`.
        for node in &res.func.nodes {
            if let Op::Theta { body, .. } = node.op {
                let tb_k = res.func.regions[body].arguments[1];
                for &bn in &res.func.regions[body].nodes {
                    if let Op::Load { idx, .. } = res.func.nodes[bn].op {
                        assert_eq!(idx, tb_k, "SoA load must be unit-stride idx == tb_k");
                    }
                }
            }
        }

        // SplitMix64 differential Function::eval parity (AoS_orig == SoA_opt).
        for trial in 0..16i64 {
            let n_structs = ((splitmix64(&mut seed) % 31) + 1) as i64;
            let mut aos_buf = Vec::with_capacity(32 * (stride as usize));
            for _ in 0..(32 * (stride as usize)) {
                aos_buf.push((splitmix64(&mut seed) & 0xFFFF) as i64 - 0x4000);
            }
            let mut bufs_orig = vec![aos_buf];
            let mut bufs_soa = layout.pack_aos_to_soa(&bufs_orig);

            let orig_out = orig
                .eval(&[n_structs], &mut bufs_orig)
                .unwrap_or_else(|e| panic!("orig eval trial {trial} failed: {e}"));
            let soa_out = res
                .func
                .eval(&[n_structs], &mut bufs_soa)
                .unwrap_or_else(|e| panic!("soa eval trial {trial} failed: {e}"));
            assert_eq!(
                orig_out, soa_out,
                "AoS vs SoA parity mismatch stride {stride}"
            );
        }

        // Full verified pipeline + TCB verify_all + native x86_64 compilation on SoA function.
        let bundle = compile_and_verify_function(
            &res.func,
            ArchProfile::X86_64Avx2,
            &CompileTarget::X86Object,
        )
        .expect("SoA function compiles and verifies natively");
        assert!(matches!(bundle.artifact, CertifiedArtifact::X86Object(_)));
        assert_eq!(bundle.opt.reg_map.spills, 0);
    }

    // Read-modify-write AoS stride=2 kernel: test BOTH pipeline hook (in-place forwarding + TCB)
    // AND standalone full AoS-to-SoA splitting + unpack parity.
    let rmw = build_aos_rmw_kernel(24);
    let rmw_opt = prove_and_optimize(&rmw, ArchProfile::X86_64Avx2).expect("pipeline RMW");
    let rmw_in_mod = RvsdgModule::single(rmw.clone());
    let rmw_opt_mod = RvsdgModule::single(rmw_opt.optimized.func.clone());
    let rmw_bundle =
        compile_and_verify_function(&rmw, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)
            .expect("native RMW compile + verify_all");
    assert_eq!(
        verify_all(
            &rmw_in_mod,
            &rmw_opt_mod,
            &rmw_opt.pre_fixpoint.witness,
            &rmw_opt.trace,
            match &rmw_bundle.artifact {
                CertifiedArtifact::X86Object(o) => &o.witness,
                _ => unreachable!(),
            }
        )
        .is_ok(),
        true
    );

    let rmw_soa = rewrite_aos_to_soa(&rmw).expect("RMW full SoA rewrite");
    assert!(rmw_soa.report.forwarded_field_loads >= 1);
    assert_eq!(rmw_soa.report.split_buffers, 1);
    let rmw_layout = rmw_soa.layout.as_ref().expect("RMW layout");

    for _ in 0..16 {
        let n_structs = ((splitmix64(&mut seed) % 23) + 1) as i64;
        let mut aos_buf = Vec::with_capacity(48);
        for _ in 0..48 {
            aos_buf.push((splitmix64(&mut seed) & 0xFFFF) as i64 - 0x4000);
        }
        let mut bufs_orig = vec![aos_buf.clone()];
        let mut bufs_pipe = vec![aos_buf.clone()];
        let mut bufs_soa = rmw_layout.pack_aos_to_soa(&bufs_orig);

        let r_orig = rmw
            .eval(&[n_structs], &mut bufs_orig)
            .expect("rmw orig eval");
        let r_pipe = rmw_opt
            .optimized
            .func
            .eval(&[n_structs], &mut bufs_pipe)
            .expect("rmw pipe eval");
        let r_soa = rmw_soa
            .func
            .eval(&[n_structs], &mut bufs_soa)
            .expect("rmw soa eval");

        let mut unpacked = vec![aos_buf];
        rmw_layout.unpack_soa_to_aos(&bufs_soa, &mut unpacked);
        assert_eq!(r_orig, r_pipe);
        assert_eq!(r_orig, r_soa);
        assert_eq!(bufs_orig, bufs_pipe);
        assert_eq!(bufs_orig, unpacked);
    }
}

#[test]
fn gate_g_soa_sin_negative_knockouts_and_ablation_identity() {
    let clean = build_aos_sum_kernel(4, 16, true, false, None, false);
    let clean_res = rewrite_aos_to_soa(&clean).expect("clean rewrite");
    let clean_rewritten = clean_res.report.rewritten_fields;
    assert!(clean_rewritten > 0);

    // SIN (a1): Dynamic non-affine stride refuses rewrite.
    let dyn_fn = build_bad_index_aos_kernel(true, 0);
    let dyn_res = rewrite_aos_to_soa(&dyn_fn).expect("dyn stride fail-closed");
    assert_eq!(dyn_res.report.rewritten_fields, 0);
    assert!(!dyn_res.report.changed);
    assert_eq!(dyn_res.func, dyn_fn);
    assert_ne!(clean_rewritten, dyn_res.report.rewritten_fields);
    let dyn_det = detect_strided_aos(&dyn_fn, None);
    assert_eq!(
        dyn_det.rejected[0].1,
        SoaRejectReason::NonAffineOrDynamicStride
    );

    // SIN (a2): Out-of-range field_off >= stride refuses rewrite.
    let oor_fn = build_bad_index_aos_kernel(false, 4);
    let oor_res = rewrite_aos_to_soa(&oor_fn).expect("oor offset fail-closed");
    assert_eq!(oor_res.report.rewritten_fields, 0);
    assert!(!oor_res.report.changed);
    assert_eq!(oor_res.func, oor_fn);
    assert_ne!(clean_rewritten, oor_res.report.rewritten_fields);
    let oor_det = detect_strided_aos(&oor_fn, None);
    assert_eq!(
        oor_det.rejected[0].1,
        SoaRejectReason::OutOfRangeFieldOffset
    );

    // SIN (b): Colliding alias_group write (10 == 10) refuses rewrite;
    // contrast with disjoint alias_group (11 != 10) which SUCCEEDS.
    let alias_bad = build_aos_sum_kernel(4, 16, true, false, Some(10), false);
    let alias_bad_res = rewrite_aos_to_soa(&alias_bad).expect("aliasing write fail-closed");
    assert_eq!(alias_bad_res.report.rewritten_fields, 0);
    assert!(!alias_bad_res.report.changed);
    assert_eq!(alias_bad_res.func, alias_bad);
    assert_ne!(clean_rewritten, alias_bad_res.report.rewritten_fields);
    let alias_det = detect_strided_aos(&alias_bad, None);
    assert_eq!(
        alias_det.rejected[0].1,
        SoaRejectReason::AliasingGroupHazard
    );

    let alias_disjoint = build_aos_sum_kernel(4, 16, true, false, Some(11), false);
    let alias_ok_res = rewrite_aos_to_soa(&alias_disjoint).expect("disjoint alias succeeds");
    assert!(alias_ok_res.report.rewritten_fields > 0);
    assert_ne!(
        alias_ok_res.report.rewritten_fields,
        alias_bad_res.report.rewritten_fields
    );

    // SIN (c): Op::HostEffect barrier inside Theta refuses rewrite.
    let barrier_fn = build_aos_sum_kernel(4, 16, true, true, None, false);
    let barrier_res = rewrite_aos_to_soa(&barrier_fn).expect("host barrier fail-closed");
    assert_eq!(barrier_res.report.rewritten_fields, 0);
    assert!(!barrier_res.report.changed);
    assert_eq!(barrier_res.func, barrier_fn);
    assert_ne!(clean_rewritten, barrier_res.report.rewritten_fields);
    let barrier_det = detect_strided_aos(&barrier_fn, None);
    assert_eq!(
        barrier_det.rejected[0].1,
        SoaRejectReason::HostEffectBarrier
    );

    // SIN (d): Unbounded trip count risking i64 overflow refuses rewrite.
    let ovf_fn = build_aos_sum_kernel(4, 16, true, false, None, true);
    let ovf_fix = analyze_function(&ovf_fn).ok();
    let ovf_det = detect_strided_aos(&ovf_fn, ovf_fix.as_ref());
    assert_eq!(
        ovf_det.rejected[0].1,
        SoaRejectReason::PossibleIndexOverflow
    );
    let ovf_res = rewrite_aos_to_soa(&ovf_fn).expect("overflow risk fail-closed");
    assert_eq!(ovf_res.report.rewritten_fields, 0);
    assert_eq!(ovf_res.func, ovf_fn);
    assert_ne!(clean_rewritten, ovf_res.report.rewritten_fields);

    // Ablation(StructSoa == Off) identity on non-AoS functions inside prove_and_optimize.
    let pipe_barrier = prove_and_optimize(&barrier_fn, ArchProfile::X86_64Avx2)
        .expect("pipeline on barrier_fn must fail-closed on SoA and preserve semantics");
    assert_eq!(
        pipe_barrier
            .optimized
            .func
            .eval(&[4], &mut [vec![1i64; 64]])
            .unwrap(),
        barrier_fn.eval(&[4], &mut [vec![1i64; 64]]).unwrap()
    );
}
