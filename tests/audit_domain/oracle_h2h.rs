use std::fs;
use std::path::Path;

use crate::helpers::{
    assert_x86_obj_bundle, build_zipf_exec_spec, ci, collect_rs_files, host_eff, ld_op, pn,
    proj_op, st_op,
};
use crate::rng::splitmix64;
use crate::workspace::workspace_root;
use zero::cli::bench_h2h::{H2hFormat, build_h2h_driver_sources_for_test, run_h2h_bench};
use zero::cli::bench_kernels::{
    BENCH_KERNELS, H2H_BENCH_KERNELS, build_cyclic_slice_acc_ir, ref_day_of_year_bits,
};
use zero::cli::bench_multiblock::{build_byte_cmp_ct_128_ir, build_sgemm_f32_const_ir};
use zero::cli::h2h_zipf::{
    ZIPF_BENCHMARKED_DOMAIN_FNS, ZIPF_CORPUS_TOTAL_FNS, ZIPF_H2H_KERNELS, ZipfDomain, ZipfH2hRow,
    ZipfKernelShape, compute_zipf_summary, execute_zipf_h2h_bench, run_zipf_h2h_bench,
};
use zero::cli::{
    CertifiedArtifact, CompileTarget, compile_and_verify_function, run_elf_exec_atomic,
};
use zero::ir::{
    ArchProfile, AuditedHostManifest, BufAccess, BufDecl, CmpKind, EffectClass, ElemTy, Function,
    HostEffectReplayTable, HostOracle, LoweredHostOp, MIR_DROP, MIR_OPAQUE_CONST, MIR_OPAQUE_DEREF,
    MIR_OPAQUE_DOWNCAST, MIR_OPAQUE_FIELD, MIR_OPAQUE_TOP_ADT, MIR_OPAQUE_TOP_BORROWED,
    MIR_OPAQUE_TOP_OPTION, MIR_OPAQUE_TOP_SCALAR, MIR_SHAPE_FOLD, MIR_UNSAFE_OBLIGATION, Op,
    ProofTier, RecordingOracle, RegionKind, ShadowMemDiff, ValueDomain, classify_host_effect_tag,
    classify_rvsdg_op, naive_purity_ratio_90, reduce_host_writes, tcb_credit,
};
use zero::opt::batch_lift_0d_to_1d;

struct ConstRetOracle(i64);

impl HostOracle for ConstRetOracle {
    fn invoke(&mut self, _op_tag: u16, _args: &[i64], _bufs: &mut [Vec<u8>]) -> i64 {
        self.0
    }
}

struct SplitMixStreamOracle {
    seed: u64,
    write_count: usize,
}

impl HostOracle for SplitMixStreamOracle {
    fn invoke(&mut self, op_tag: u16, args: &[i64], bufs: &mut [Vec<u8>]) -> i64 {
        let arg0 = args.first().copied().unwrap_or(0);
        if let Some(buf) = bufs.get_mut(0)
            && buf.len() >= 16
        {
            for idx in 0..8usize {
                buf[idx] = buf[idx];
                self.write_count += 1;
            }
            for idx in 8..16usize {
                let r = splitmix64(&mut self.seed);
                buf[idx] = (((r ^ (arg0 as u64) ^ u64::from(op_tag)) & 0xFF) as u8).max(1);
                self.write_count += 1;
            }
        }
        ((splitmix64(&mut self.seed) % 7) as i64) + 1
    }
}

struct ComputedAddrOracle {
    ret_addr: i64,
    payload: i64,
}

impl HostOracle for ComputedAddrOracle {
    fn invoke(&mut self, _op_tag: u16, _args: &[i64], bufs: &mut [Vec<u8>]) -> i64 {
        if let Some(buf) = bufs.get_mut(0) {
            let byte_off = usize::try_from(self.ret_addr).unwrap_or(0) * 8;
            if byte_off + 8 <= buf.len() {
                buf[byte_off..byte_off + 8].copy_from_slice(&self.payload.to_le_bytes());
            }
        }
        self.ret_addr
    }
}

fn add_mut_buf(f: &mut Function, name: &str, elem_ty: ElemTy, len: usize) -> u8 {
    f.add_buf(BufDecl {
        id: 0,
        name: name.to_owned(),
        access: BufAccess::MutNoAlias,
        elem_ty,
        lanes: 0,
        static_len: Some(len),
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    })
}

fn build_branch_steering_fn() -> Function {
    let mut f = Function::new("host_ret_branch_steering");
    let x = f.add_param("x", ElemTy::I64, ValueDomain::top());
    f.return_tys = vec![ElemTy::I64];
    let r = f.root_region;
    let mem0 = pn(&mut f, r, ElemTy::MemToken, Op::MemInit);
    let zero = ci(&mut f, r, ElemTy::I64, 0);
    let host_ret = host_eff(&mut f, r, ElemTy::I64, mem0, 1, vec![x]);
    let pred = pn(
        &mut f,
        r,
        ElemTy::Bool,
        Op::Cmp(CmpKind::Ne, host_ret, zero),
    );
    let mut branches = Vec::new();
    for (branch_idx, c) in [(0, 111), (1, 222)] {
        let br = f.new_region(
            r,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx,
            },
        );
        let v = ci(&mut f, br, ElemTy::I64, c);
        f.set_results(br, vec![v]);
        branches.push(br);
    }
    let gamma = pn(
        &mut f,
        r,
        ElemTy::I64,
        Op::Gamma {
            pred,
            inputs: vec![],
            branches,
            output_tys: vec![ElemTy::I64],
        },
    );
    let out = proj_op(&mut f, r, ElemTy::I64, gamma, 0);
    f.set_results(r, vec![out]);
    f
}

fn build_theta_and_computed_load_fn() -> Function {
    let mut f = Function::new("theta_and_shadow_replay");
    let seed = f.add_param("seed", ElemTy::I64, ValueDomain::top());
    let buf_id = add_mut_buf(&mut f, "mem", ElemTy::U8, 16);
    f.return_tys = vec![ElemTy::I64];
    let r = f.root_region;
    let mut mem = pn(&mut f, r, ElemTy::MemToken, Op::MemInit);
    for idx in 0..8i64 {
        let i_n = ci(&mut f, r, ElemTy::I64, idx);
        let v_n = ci(&mut f, r, ElemTy::U8, 10 + idx);
        mem = st_op(&mut f, r, mem, buf_id, i_n, v_n);
    }
    let trip = host_eff(&mut f, r, ElemTy::I64, mem, 0xD20F, vec![seed]);
    let zero = ci(&mut f, r, ElemTy::I64, 0);
    let one = ci(&mut f, r, ElemTy::I64, 1);
    let eight = ci(&mut f, r, ElemTy::I64, 8);
    let body = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let tys = [
        ElemTy::I64,
        ElemTy::I64,
        ElemTy::I64,
        ElemTy::I64,
        ElemTy::I64,
        ElemTy::MemToken,
    ];
    let args: Vec<_> = tys
        .iter()
        .map(|&t| f.add_region_arg(body, t, None))
        .collect();
    let (b_i, b_acc, b_trip, b_one, b_eight, b_mem) =
        (args[0], args[1], args[2], args[3], args[4], args[5]);
    let addr = pn(&mut f, body, ElemTy::I64, Op::Add(b_eight, b_i));
    let loaded = ld_op(&mut f, body, ElemTy::U8, b_mem, buf_id, addr);
    let loaded_i64 = pn(
        &mut f,
        body,
        ElemTy::I64,
        Op::Cast {
            val: loaded,
            to: ElemTy::I64,
            signed: false,
        },
    );
    let next_acc = pn(&mut f, body, ElemTy::I64, Op::Add(b_acc, loaded_i64));
    let next_i = pn(&mut f, body, ElemTy::I64, Op::Add(b_i, b_one));
    let cont = pn(
        &mut f,
        body,
        ElemTy::Bool,
        Op::Cmp(CmpKind::Lt, next_i, b_trip),
    );
    f.set_results(
        body,
        vec![cont, next_i, next_acc, b_trip, b_one, b_eight, b_mem],
    );
    let theta = pn(
        &mut f,
        r,
        ElemTy::I64,
        Op::Theta {
            inputs: vec![zero, zero, trip, one, eight, mem],
            body,
            output_tys: tys.to_vec(),
        },
    );
    let acc_out = proj_op(&mut f, r, ElemTy::I64, theta, 1);
    let final_sum = pn(&mut f, r, ElemTy::I64, Op::Add(acc_out, trip));
    f.set_results(r, vec![final_sum]);
    f
}

fn build_computed_addr_load_store_fn() -> Function {
    let mut f = Function::new("host_ret_computed_load_store");
    let buf_id = add_mut_buf(&mut f, "words", ElemTy::I64, 8);
    f.return_tys = vec![ElemTy::I64];
    let r = f.root_region;
    let mem0 = pn(&mut f, r, ElemTy::MemToken, Op::MemInit);
    let addr = host_eff(&mut f, r, ElemTy::I64, mem0, 3, vec![]);
    let loaded = ld_op(&mut f, r, ElemTy::I64, mem0, buf_id, addr);
    let ten = ci(&mut f, r, ElemTy::I64, 10);
    let updated = pn(&mut f, r, ElemTy::I64, Op::Add(loaded, ten));
    let mem1 = st_op(&mut f, r, mem0, buf_id, addr, updated);
    let reloaded = ld_op(&mut f, r, ElemTy::I64, mem1, buf_id, addr);
    f.set_results(r, vec![reloaded]);
    f
}

#[test]
fn host_ret_branch_steering_counterfactual_and_replay() {
    let f = build_branch_steering_fn();
    assert_eq!(f.eval(&[42], &mut []).unwrap(), vec![111]);
    let mut rec1 = RecordingOracle::new(ConstRetOracle(0));
    let mut rec2 = RecordingOracle::new(ConstRetOracle(7));
    let out1_live = f.eval_with_host(&[42], &mut [], &mut rec1).unwrap();
    let out2_live = f.eval_with_host(&[42], &mut [], &mut rec2).unwrap();
    assert_eq!(out1_live, vec![111]);
    assert_eq!(out2_live, vec![222]);
    assert_ne!(out1_live, out2_live);
    for (rec, live) in [(rec1, out1_live), (rec2, out2_live)] {
        let mut rep = rec.into_replay_table();
        let out_rep = f.eval_with_host(&[42], &mut [], &mut rep).unwrap();
        assert_eq!(out_rep, live);
        assert_eq!(rep.desync_count(), 0);
        assert_eq!(rep.remaining(), 0);
    }
}

#[test]
fn host_ret_computed_address_load_store_steering_and_replay() {
    let f = build_computed_addr_load_store_fn();
    let mut bufs1_live = vec![vec![0i64; 8]];
    let mut rec1 = RecordingOracle::new(ComputedAddrOracle {
        ret_addr: 2,
        payload: 55,
    });
    let out1 = f.eval_with_host(&[], &mut bufs1_live, &mut rec1).unwrap();
    assert_eq!((out1.as_slice(), bufs1_live[0][2]), (&[65][..], 65));
    let mut bufs2_live = vec![vec![0i64; 8]];
    let mut rec2 = RecordingOracle::new(ComputedAddrOracle {
        ret_addr: 5,
        payload: 90,
    });
    let out2 = f.eval_with_host(&[], &mut bufs2_live, &mut rec2).unwrap();
    assert_eq!((out2.as_slice(), bufs2_live[0][5]), (&[100][..], 100));
    assert_ne!(out1, out2);
    let mut rep1 = rec1.into_replay_table();
    let mut bufs1_rep = vec![vec![0i64; 8]];
    let out1_rep = f.eval_with_host(&[], &mut bufs1_rep, &mut rep1).unwrap();
    assert_eq!(
        (out1_rep, bufs1_rep, rep1.desync_count()),
        (out1, bufs1_live, 0)
    );
}

#[test]
fn wasm_r3_shadow_reduction_replay_bisim_and_negative_knockouts() {
    let f = build_theta_and_computed_load_fn();
    let mut prev_out: Option<Vec<i64>> = None;
    for seed in [
        0x1234_5678_9abc_def0u64,
        0xfeed_face_cafe_babe,
        0x0ddc_0ffe_e123_4567,
    ] {
        let mut live_bufs = vec![vec![0i64; 16]];
        let mut rec = RecordingOracle::new(SplitMixStreamOracle {
            seed,
            write_count: 0,
        });
        let live_out = f
            .eval_with_host(&[seed as i64], &mut live_bufs, &mut rec)
            .unwrap();
        assert!(rec.inner().write_count >= 16 && rec.redundant_bytes_dropped() >= 8);
        let mut replay = rec.into_replay_table();
        assert!(replay.total_diffs() > 0 && replay.total_diffs() <= 8);
        let mut replay_bufs = vec![vec![0i64; 16]];
        let replay_out = f
            .eval_with_host(&[seed as i64], &mut replay_bufs, &mut replay)
            .unwrap();
        assert_eq!((&replay_out, &replay_bufs), (&live_out, &live_bufs));
        assert_eq!((replay.desync_count(), replay.remaining()), (0, 0));
        let mut bad_replay = replay.clone();
        bad_replay.reset();
        bad_replay.entries_mut()[0].shadow_mem_diffs.pop().unwrap();
        let mut bad_bufs = vec![vec![0i64; 16]];
        let bad_out = f
            .eval_with_host(&[seed as i64], &mut bad_bufs, &mut bad_replay)
            .unwrap();
        assert_ne!(bad_bufs, live_bufs);
        assert!(bad_out != live_out || bad_bufs != live_bufs);
        let mut tag_bad = replay;
        tag_bad.reset();
        tag_bad.entries_mut()[0].op_tag ^= 1;
        let mut tag_bufs = vec![vec![0i64; 16]];
        let tag_out = f
            .eval_with_host(&[seed as i64], &mut tag_bufs, &mut tag_bad)
            .unwrap();
        assert_eq!(tag_bad.desync_count(), 1);
        assert_ne!(tag_out, live_out);
        if let Some(prev) = &prev_out {
            assert_ne!(&live_out, prev);
        }
        prev_out = Some(live_out);
    }
    let mut shadow = vec![vec![1, 2, 3, 4, 5, 6, 7, 8]];
    let diff = |offset, value| ShadowMemDiff {
        buf_idx: 0,
        offset,
        value,
    };
    let (reduced, dropped) = reduce_host_writes(
        &mut shadow,
        &[diff(0, 1), diff(3, 4), diff(5, 99), diff(5, 99)],
    );
    assert_eq!((dropped, reduced), (3, vec![diff(5, 99)]));
    assert_eq!(shadow[0], vec![1, 2, 3, 4, 5, 99, 7, 8]);
    let mut empty_replay = HostEffectReplayTable::default();
    let _ = build_computed_addr_load_store_fn()
        .eval_with_host(&[], &mut [vec![0i64; 8]], &mut empty_replay)
        .unwrap();
    assert_eq!(empty_replay.desync_count(), 1);
}

#[test]
fn tri_regime_ssot_classification_and_tcb_credit_laws() {
    for tag in [
        MIR_OPAQUE_TOP_ADT,
        MIR_OPAQUE_TOP_SCALAR,
        MIR_SHAPE_FOLD,
        MIR_OPAQUE_FIELD,
        MIR_OPAQUE_CONST,
        MIR_OPAQUE_DOWNCAST,
        MIR_OPAQUE_TOP_OPTION,
        MIR_OPAQUE_DEREF,
        MIR_OPAQUE_TOP_BORROWED,
    ] {
        assert_eq!(classify_host_effect_tag(tag), EffectClass::UnloweredPure);
        assert_eq!(
            classify_rvsdg_op(&Op::HostEffect {
                mem: 0,
                op_tag: tag,
                args: vec![],
            }),
            EffectClass::UnloweredPure
        );
    }
    assert_eq!(
        classify_host_effect_tag(MIR_DROP),
        EffectClass::CapabilityCall
    );
    assert_eq!(
        classify_host_effect_tag(MIR_UNSAFE_OBLIGATION),
        EffectClass::UnsafeObligation
    );
    assert_eq!(classify_host_effect_tag(1), EffectClass::CapabilityCall);
    assert_eq!(classify_rvsdg_op(&Op::ConstInt(7)), EffectClass::NativePure);
    let manifest = AuditedHostManifest::with_audited_tags(16, [1]);
    let mut padded = vec![LoweredHostOp::native_pure(); 1000];
    padded.push(LoweredHostOp::unlowered_pure(MIR_OPAQUE_TOP_ADT));
    assert!(naive_purity_ratio_90(&padded) && !tcb_credit(&manifest, &padded));
    let thin = [
        LoweredHostOp::native_pure(),
        LoweredHostOp::native_pure(),
        LoweredHostOp::capability_call(1, true),
    ];
    assert!(!naive_purity_ratio_90(&thin) && tcb_credit(&manifest, &thin));
    let credit_cases: &[(&[LoweredHostOp], bool)] = &[
        (&[], false),
        (&[LoweredHostOp::capability_call(2, true)], false),
        (&[LoweredHostOp::capability_call(16, true)], false),
        (&[LoweredHostOp::capability_call(1, false)], false),
        (
            &[LoweredHostOp::unsafe_obligation(
                MIR_UNSAFE_OBLIGATION,
                false,
            )],
            false,
        ),
        (
            &[LoweredHostOp::unsafe_obligation(
                MIR_UNSAFE_OBLIGATION,
                true,
            )],
            true,
        ),
    ];
    for &(ops, expected) in credit_cases {
        assert_eq!(tcb_credit(&manifest, ops), expected);
    }
}

#[test]
fn ks4_zero_legacy_bypass_anywhere_in_crates() {
    let crates_dir = workspace_root().join("src");
    let mut rs_files = Vec::new();
    collect_rs_files(&crates_dir, &mut rs_files);
    assert!(!rs_files.is_empty());
    let needle = concat!("direct_verify", "_only");
    let hits: Vec<_> = rs_files
        .into_iter()
        .filter(|p| fs::read_to_string(p).unwrap().contains(needle))
        .collect();
    assert!(hits.is_empty());
}

#[test]
fn ks4_sgemm_f32_64_unified_pipeline_float_approx_safety() {
    let func = build_sgemm_f32_const_ir(64, 64, 64);
    let bundle =
        compile_and_verify_function(&func, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)
            .unwrap();
    let _ = assert_x86_obj_bundle(&bundle, ProofTier::FloatApproxSafety, true);
    assert_ne!(
        bundle.proof.trust_boundary.proof_tier,
        ProofTier::BitExactQFBV
    );
    assert!(bundle.proof.trust_boundary.float_ops_present);
}

#[test]
fn ks4_byte_cmp_ct_128_unified_pipeline_bit_exact_and_sub_2ms_tcb() {
    let func = build_byte_cmp_ct_128_ir();
    let bundle =
        compile_and_verify_function(&func, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)
            .unwrap();
    let _ = assert_x86_obj_bundle(&bundle, ProofTier::BitExactQFBV, false);
    assert!(!bundle.proof.trust_boundary.float_ops_present);
    let tcb_us = bundle.tcb_check_ns as f64 / 1_000.0;
    #[cfg(not(debug_assertions))]
    assert!(tcb_us < 2000.0);
    let _ = tcb_us;
}

#[test]
fn w8_h2h_version_and_kernel_catalog_laws() {
    let ver = env!("CARGO_PKG_VERSION");
    assert_eq!(ver, "0.4.47");
    for old in [
        "0.4.46", "0.4.45", "0.4.44", "0.4.43", "0.4.42", "0.4.41", "0.4.40", "0.4.39", "0.4.38", "0.4.37", "0.4.36", "0.4.31", "0.4.30", "0.4.23",
        "0.4.22", "0.4.21", "0.4.20", "0.4.19", "0.4.18", "0.4.17", "0.4.16", "0.4.15", "0.4.14",
        "0.4.13", "0.4.12", "0.4.11", "0.4.10", "0.4.9", "0.4.8", "0.4.7", "0.4.6", "0.4.5",
        "0.4.0", "0.3.1", "0.3.0", "0.2.0", "0.1.0", "0.0.4", "0.0.3",
    ] {
        assert_ne!(ver, old);
    }
    assert_eq!((H2H_BENCH_KERNELS.len(), BENCH_KERNELS.len()), (9, 8));
    assert_ne!(H2H_BENCH_KERNELS.len(), BENCH_KERNELS.len());
    assert!(
        H2H_BENCH_KERNELS
            .iter()
            .any(|s| s.name == "day_of_year_bits" && !s.is_cyclic)
    );
    let mut base_out = [0u16; 8];
    ref_day_of_year_bits(&[0u64; 8], &mut base_out);
    assert_eq!(base_out, [0u16; 8]);
    for &(lane, word, exp_val, differs) in &[
        (0usize, 1u64 << 47, 1u16, true),
        (3usize, 1u64 << 55, 256u16, true),
        (0usize, (1u64 << 46) | (1u64 << 56), 0u16, false),
    ] {
        let mut inp = [0u64; 8];
        inp[lane] = word;
        let mut out = [0u16; 8];
        ref_day_of_year_bits(&inp, &mut out);
        assert_eq!(out[lane], exp_val);
        assert_eq!(out != base_out, differs);
    }
}

#[test]
fn w8_symmetric_batch_symbol_emission_all_9_kernels() {
    let (mut pure_count, mut cyclic_count) = (0usize, 0usize);
    for spec in H2H_BENCH_KERNELS {
        if spec.is_cyclic {
            cyclic_count += 1;
            let cyclic = build_cyclic_slice_acc_ir();
            let b = compile_and_verify_function(
                &cyclic,
                ArchProfile::X86_64Avx2,
                &CompileTarget::X86Object,
            )
            .unwrap();
            assert_eq!(b.opt.reg_map.spills, 0);
            assert_eq!(b.proof.trust_boundary.proof_tier, ProofTier::BitExactQFBV);
            assert!(batch_lift_0d_to_1d(&cyclic).is_err());
            continue;
        }
        pure_count += 1;
        let module = zero::fe::parse_rust_module(spec.source).unwrap();
        let func = &module.functions[0];
        let unbatched =
            compile_and_verify_function(func, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)
                .unwrap();
        let lifted = batch_lift_0d_to_1d(&unbatched.opt.optimized.func).unwrap();
        assert_ne!(lifted.name, func.name);
        assert_ne!(lifted.nodes.len(), func.nodes.len());
        let batch = compile_and_verify_function(
            &lifted,
            ArchProfile::X86_64Avx2,
            &CompileTarget::X86Object,
        )
        .unwrap();
        let _ = assert_x86_obj_bundle(&batch, ProofTier::BitExactQFBV, false);
        let (CertifiedArtifact::X86Object(b_obj), CertifiedArtifact::X86Object(u_obj)) =
            (&batch.artifact, &unbatched.artifact)
        else {
            panic!("expected X86Object");
        };
        let sym = format!("{}_batch", spec.name);
        assert!(
            b_obj
                .elf_bytes
                .windows(sym.len())
                .any(|w| w == sym.as_bytes())
        );
        assert_ne!(b_obj.code_bytes, u_obj.code_bytes);
    }
    assert_eq!((pure_count, cyclic_count), (8, 1));
}

#[test]
fn w8_sgemm_openblas_driver_and_512_wiring_laws() {
    let sgemm512 = build_sgemm_f32_const_ir(512, 512, 512);
    let bundle = compile_and_verify_function(
        &sgemm512,
        ArchProfile::X86_64Avx2,
        &CompileTarget::X86Object,
    )
    .unwrap();
    let _ = assert_x86_obj_bundle(&bundle, ProofTier::FloatApproxSafety, true);
    let (rustc_src, c_full) =
        build_h2h_driver_sources_for_test(true, Some("/tmp/fake_openblas.so"), true);
    let (_, c_no_ob) = build_h2h_driver_sources_for_test(true, None, true);
    let (_, c_no_zcc) =
        build_h2h_driver_sources_for_test(false, Some("/tmp/fake_openblas.so"), true);
    let (_, c_no_w8) =
        build_h2h_driver_sources_for_test(true, Some("/tmp/fake_openblas.so"), false);
    assert!(c_full != c_no_ob && c_full != c_no_zcc && c_full != c_no_w8);
    for spec in H2H_BENCH_KERNELS.iter().filter(|k| !k.is_cyclic) {
        for prefix in ["zero_", "rustc_", "zero_cc_"] {
            assert!(c_full.contains(&format!("{prefix}{}_batch", spec.name)));
        }
        assert!(rustc_src.contains(&format!("rustc_{}_batch", spec.name)));
    }
    for tok in [
        "scipy_cblas_sgemm",
        "scipy_openblas_set_num_threads",
        "r % 2 == 0",
        "1e-4f",
        "512x512x512",
        "#define HAS_OPENBLAS 1",
        "#define HAS_ZCC 1",
        "#define HAS_W8 1",
    ] {
        assert!(c_full.contains(tok));
    }
    assert!(c_no_ob.contains("#define HAS_OPENBLAS 0"));
    assert!(c_no_zcc.contains("#define HAS_ZCC 0"));
    assert!(c_no_w8.contains("#define HAS_W8 0"));
}

#[test]
fn v044_zipf_catalog_and_weight_conservation_laws() {
    assert_eq!(
        (ZIPF_H2H_KERNELS.len(), ZIPF_CORPUS_TOTAL_FNS),
        (10, 12_538)
    );
    let domain_sum = ZipfDomain::Soma.corpus_fns()
        + ZipfDomain::ZeroRans.corpus_fns()
        + ZipfDomain::ZeroProxy.corpus_fns()
        + ZipfDomain::NostdCore.corpus_fns();
    assert_eq!(domain_sum, ZIPF_BENCHMARKED_DOMAIN_FNS);
    assert!(domain_sum <= ZIPF_CORPUS_TOTAL_FNS);
    assert_eq!(
        ZIPF_H2H_KERNELS
            .iter()
            .map(|k| k.weight_permille)
            .sum::<u32>(),
        1000
    );
    assert!((ZIPF_H2H_KERNELS.iter().map(|k| k.weight).sum::<f64>() - 1.0).abs() < 1e-9);
    for spec in ZIPF_H2H_KERNELS {
        let (_, exp1) = build_zipf_exec_spec(spec.name, 0x1111_2222_3333_4444);
        let (_, exp2) = build_zipf_exec_spec(spec.name, 0x9999_AAAA_BBBB_CCCD);
        assert_ne!(exp1, exp2);
    }
}

#[test]
fn v044_zipf_all_10_kernels_unified_pipeline_zero_spills_and_live_exec() {
    for spec in ZIPF_H2H_KERNELS {
        let module = zero::fe::parse_rust_module(spec.source).unwrap();
        let func = &module.functions[0];
        let obj =
            compile_and_verify_function(func, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)
                .unwrap();
        assert_eq!(obj.opt.reg_map.spills, 0);
        assert_eq!(obj.proof.trust_boundary.proof_tier, ProofTier::BitExactQFBV);
        if spec.shape == ZipfKernelShape::Batch8 {
            let lifted = batch_lift_0d_to_1d(&obj.opt.optimized.func).unwrap();
            let b_obj = compile_and_verify_function(
                &lifted,
                ArchProfile::X86_64Avx2,
                &CompileTarget::X86Object,
            )
            .unwrap();
            assert_eq!(b_obj.opt.reg_map.spills, 0);
            assert_eq!(
                b_obj.proof.trust_boundary.proof_tier,
                ProofTier::BitExactQFBV
            );
        }
        let (spec1, exp1) = build_zipf_exec_spec(spec.name, 0x1234_5678_9ABC_DEF0);
        let (spec2, exp2) = build_zipf_exec_spec(spec.name, 0x0FED_CBA9_8765_4321);
        assert_ne!(exp1, exp2);
        let b1 = compile_and_verify_function(
            func,
            ArchProfile::X86_64Avx2,
            &CompileTarget::X86Exec(spec1),
        )
        .unwrap();
        let b2 = compile_and_verify_function(
            func,
            ArchProfile::X86_64Avx2,
            &CompileTarget::X86Exec(spec2),
        )
        .unwrap();
        let (CertifiedArtifact::X86Exec(c1), CertifiedArtifact::X86Exec(c2)) =
            (&b1.artifact, &b2.artifact)
        else {
            panic!("expected X86Exec");
        };
        let (out1, _) =
            run_elf_exec_atomic(&format!("zipf_1_{}", spec.name), &c1.elf_bytes).unwrap();
        let (out2, _) =
            run_elf_exec_atomic(&format!("zipf_2_{}", spec.name), &c2.elf_bytes).unwrap();
        assert_eq!(&out1[..exp1.len()], exp1.as_slice());
        assert_eq!(&out2[..exp2.len()], exp2.as_slice());
        assert_ne!(&out1[..exp1.len()], &out2[..exp2.len()]);
    }
}

fn synth_zipf_row(
    domain: &str,
    kernel: &str,
    wp: u32,
    rustc_ns: f64,
    zcc_ns: Option<f64>,
    outcome: &str,
) -> ZipfH2hRow {
    ZipfH2hRow {
        domain: domain.to_owned(),
        kernel: kernel.to_owned(),
        weight_permille: wp,
        weight: f64::from(wp) / 1000.0,
        elems: 8,
        rustc_ns,
        zero_ns: 2.0,
        speedup_vs_rustc: rustc_ns / 2.0,
        zero_cc_ns: zcc_ns,
        zero_cc_note: if zcc_ns.is_some() { "zen2_rome" } else { "N/A" }.to_owned(),
        zero_compile_us: 1200.0,
        zero_cc_compile_us: zcc_ns.map(|_| 900.0),
        tcb_us: 100.0,
        insns: 10,
        vex_c4: true,
        spills: 0,
        proof_tier: ProofTier::BitExactQFBV,
        outcome: outcome.to_owned(),
    }
}

fn resolve_zero_cc_bin() -> Option<std::path::PathBuf> {
    if let Some(val) = std::env::var_os("ZERO_CC_BIN").filter(|v| !v.is_empty()) {
        let p = std::path::PathBuf::from(val);
        if p.exists() {
            return Some(p);
        }
    }
    let sibling = Path::new(env!("CARGO_MANIFEST_DIR")).join("../zero-cc/target/release/zero-cc");
    sibling.exists().then_some(sibling)
}

#[test]
fn v044_zipf_h2h_live_benchmark_parity_and_geomean_laws() {
    let zcc_opt = resolve_zero_cc_bin();
    let require_zcc =
        std::env::var_os("ZERO_REQUIRE_ZERO_CC").is_some_and(|v| v == "1" || v == "true");
    if require_zcc {
        assert!(
            zcc_opt.is_some(),
            "ZERO_REQUIRE_ZERO_CC set but zero-cc binary not found"
        );
    }
    if let Some(zcc_default) = zcc_opt.as_deref() {
        let rep = execute_zipf_h2h_bench(Some(zcc_default)).unwrap();
        assert_eq!(
            (rep.rows.len(), rep.summary.total_weight_permille),
            (10, 1000)
        );
        assert_eq!(rep.summary.wins + rep.summary.ties + rep.summary.losses, 10);
        assert!(rep.summary.geomean_vs_rustc > 0.0 && rep.zero_cc_available);
        assert_eq!(rep.summary.zcc_supported_count, 4);
        assert!(rep.summary.geomean_vs_zcc.is_some());
        assert!(
            rep.summary.zero_total_compile_us > 0.0 && rep.summary.rustc_total_compile_us > 0.0
        );
        assert!(
            rep.summary
                .zero_cc_total_compile_us
                .is_some_and(|v| v > 0.0)
        );
        for r in &rep.rows {
            assert_eq!((r.spills, r.proof_tier), (0, ProofTier::BitExactQFBV));
            assert!(r.insns > 0 && r.rustc_ns > 0.0 && r.zero_ns > 0.0 && r.zero_compile_us > 0.0);
            if r.zero_cc_ns.is_some() {
                assert_eq!(r.zero_cc_note, "zen2_rome");
                assert!(r.zero_cc_compile_us.is_some_and(|v| v > 0.0));
            } else {
                assert!(r.zero_cc_note.starts_with("N/A") && r.zero_cc_compile_us.is_none());
            }
        }
    } else {
        eprintln!(
            "[audit_domain/oracle_h2h] sibling zero-cc binary absent; skipping optional zero-cc parity assertions"
        );
    }
    let rep_no_zcc = execute_zipf_h2h_bench(None).unwrap();
    assert!(!rep_no_zcc.zero_cc_available && rep_no_zcc.summary.zcc_supported_count == 0);
    assert!(rep_no_zcc.summary.geomean_vs_zcc.is_none());
    assert!(rep_no_zcc.summary.zero_cc_total_compile_us.is_none());
    for r in &rep_no_zcc.rows {
        assert!(r.zero_cc_ns.is_none() && r.zero_cc_compile_us.is_none());
    }
    let synth = vec![
        synth_zipf_row("soma", "k1", 200, 4.0, Some(8.0), "WIN"),
        synth_zipf_row("zero-rans", "k2", 800, 2.0, None, "TIE"),
    ];
    let gm_zcc = compute_zipf_summary(&synth).geomean_vs_zcc.unwrap();
    assert!((gm_zcc - 4.0).abs() < 1e-6);
}

#[test]
fn v044_zipf_cli_h2h_bench_preserves_v4_and_formats_zipf() {
    let zcc_opt = resolve_zero_cc_bin();
    let zipf_md = run_zipf_h2h_bench(zcc_opt.as_deref(), H2hFormat::Md).unwrap();
    assert!(zipf_md.contains("Zipfian-weighted `no_std`/systems microkernels modeled on audited SOMA/`zero-rans`/`zero-proxy`/`zero` domains"));
    assert!(zipf_md.contains("2D SQ-Space Setup S:"));
    let md = run_h2h_bench(None, H2hFormat::Md).unwrap();
    for needle in [
        "backward_deque_idx",
        "sgemm_f32 (512x512x512)",
        "2D SGEMM vs 1T OpenBLAS",
        "Zipfian-Weighted no_std/Systems Suite",
        "zipf_geomean_vs_rustc=",
    ] {
        assert!(md.contains(needle));
    }
    for spec in ZIPF_H2H_KERNELS {
        assert!(md.contains(spec.name) && md.contains(spec.domain.as_str()));
    }
    let json = run_h2h_bench(None, H2hFormat::Json).unwrap();
    for needle in [
        "\"rows\":[",
        "\"zipf_rows\":[",
        "\"zipf_summary\":{",
        "\"zipf_corpus_fns\":12538",
        "\"zero_total_compile_us\":",
    ] {
        assert!(json.contains(needle));
    }
}
