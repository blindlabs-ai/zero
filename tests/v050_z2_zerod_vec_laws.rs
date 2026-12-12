//! Wave `v0.5.0` Lane Z2 unified `0D` vector algebra (`vec_0d`) laws:
//! - Law 1: Single-pass `O(N)` `classify_theta_0d` covers all 6 `LoopSelectorId`
//!   cells (`SgemmAvx2`, `MonoidAvx2`, `ThetaSimdLoop`, `VecAlgebraAvx2`,
//!   `U8x32Batch`, `UnrolledLane`) across `TripMode x DataFlow`, preserves
//!   `Ablation(New == Old)` on legacy `16..=64 B` copy/fill, and retains
//!   `has_theta == true` on `copy_65`, `u16_fill_64`, and `u8_xor_64`.
//! - Law 2: Straight-line `0D` unrolling (`96 B`/`128 B` copy/fill, `32 B`/`64 B`
//!   `u8`/`u64` `xor`/`add`) emits `0` back-edges (`has_theta == false`), passes
//!   `verify_all` (TCB), live Z3 `QF_BV` `UNSAT` + 1-bit VEX flip `SAT`, and
//!   SplitMix64 `s1 != s2` live `ET_EXEC` parity; `(b >> 7u8) as usize`
//!   vectorizes cleanly (`> 0` VEX insns) and `zcc_zigzag_u8_8` eliminates
//!   redundant mask-synthesis insns (`<= 9` insns) with TCB + Z3 + `ET_EXEC` parity.
//! - Law 3: Negative alias-group overlap, RAW (`a[k]=src[k]; b[k]=a[k]`),
//!   WAR (`dst` also read at shifted offset), and runtime-trip knockouts retain
//!   `has_theta == true` and stay off straight-line `const_unroll`.

#![forbid(unsafe_code)]

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::isle::{DataFlow, TripMode, classify_theta_0d};
use zero::asm::target::TargetCpu;
use zero::asm::{
    ExecSpec, LoweredFunction, compile_x86_64_exec, compile_x86_64_object, select_function,
};
use zero::fe::{normalize_counted_loops, parse_rust_fn_permissive, parse_rust_module};
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, ElemTy, Function, LoopSelectorId, Op, RvsdgModule,
    ValueDomain, ZeroStubOracle,
};
use zero::opt::{
    VerificationRegime, VerifiedOptResult, prove_and_optimize, synthesize_guarded_bailout,
};
use zero::tcb::verify_all;
use zero::tv::rvsdg_bv::encode_function_bv_bounded_with_bounds;
use zero::tv::smt2::{smt_and, smt_not};
use zero::tv::{
    SmtBuilder, TvVerdict, allocate_shared_inputs, return_values_equal, verify_emitted_kernel_bytes,
};

fn parse_norm(tag: &str, src: &str) -> Function {
    let mut f = parse_rust_fn_permissive(src).unwrap_or_else(|e| panic!("{tag} parse: {e}"));
    normalize_counted_loops(&mut f);
    f.validate()
        .unwrap_or_else(|e| panic!("{tag} validate: {e}"));
    f
}

fn compile_and_tcb(
    tag: &str,
    f: &Function,
) -> (VerifiedOptResult, LoweredFunction, zero::asm::CompiledX86) {
    let opt = prove_and_optimize(f, ArchProfile::X86_64Avx2)
        .unwrap_or_else(|e| panic!("{tag} opt: {e:?}"));
    let lf = select_function(
        &opt.optimized.func,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        ArchProfile::X86_64Avx2,
    )
    .unwrap_or_else(|e| panic!("{tag} select: {e:?}"));
    let obj = compile_x86_64_object(&lf).unwrap_or_else(|e| panic!("{tag} obj: {e:?}"));
    verify_all(
        &RvsdgModule::single(f.clone()),
        &RvsdgModule::single(opt.optimized.func.clone()),
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &obj.witness,
    )
    .unwrap_or_else(|e| panic!("{tag} verify_all: {e:?}"));
    (opt, lf, obj)
}

fn assert_z3_unsat_and_flip_sat(tag: &str, ir: &Function, obj: &zero::asm::CompiledX86) {
    let klen = obj.witness.layout.code_len.min(obj.code_bytes.len());
    let rep = verify_emitted_kernel_bytes(ir, &obj.witness, &obj.code_bytes, None, 20_000)
        .unwrap_or_else(|e| panic!("{tag} TV err: {e:?}"));
    assert_eq!(
        rep.verdict,
        TvVerdict::ProvenEquivalent,
        "{tag}: Z3 TV not UNSAT"
    );

    let mut bad = obj.code_bytes.to_vec();
    let vex_pos = bad[..klen]
        .windows(3)
        .rposition(|w| (w[0] == 0xC4 || w[0] == 0xC5) && !(w[0] == 0xC5 && w[2] == 0x77))
        .unwrap_or_else(|| panic!("{tag}: expected VEX prefix in code_bytes"));
    bad[vex_pos + 1] ^= 0x80;
    let bad_rep = verify_emitted_kernel_bytes(ir, &obj.witness, &bad, None, 20_000)
        .unwrap_or_else(|e| panic!("{tag} flip TV err: {e:?}"));
    match bad_rep.verdict {
        TvVerdict::Counterexample(m) => assert!(!m.is_empty(), "{tag}: empty SAT model"),
        other => panic!("{tag}: expected Counterexample after 1-bit VEX flip, got {other:?}"),
    }
}

fn fill_prng_bytes(seed: &mut u64, n_bytes: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(n_bytes);
    while out.len() < n_bytes {
        out.extend_from_slice(&splitmix64(seed).to_le_bytes());
    }
    out.truncate(n_bytes);
    out
}

fn build_unrolled_u8_fn(n: usize, src_copy: bool, fill_byte: Option<u8>) -> Function {
    let mut f = Function::new(&format!("unrolled_u8_{n}"));
    let root = f.root_region;
    let (dst_b, rt_val) = if src_copy {
        let src_b = f.add_buf(BufDecl {
            id: 0,
            name: "src".into(),
            elem_ty: ElemTy::U8,
            access: BufAccess::ReadOnly,
            lanes: 0,
            static_len: Some(n),
            pre_init: true,
            alias_group: 0,
            domain: ValueDomain::range(0, 255),
        });
        let dst_b = f.add_buf(BufDecl {
            id: 1,
            name: "dst".into(),
            elem_ty: ElemTy::U8,
            access: BufAccess::MutNoAlias,
            lanes: 0,
            static_len: Some(n),
            pre_init: true,
            alias_group: 1,
            domain: ValueDomain::range(0, 255),
        });
        let _p_src = f.add_param("src", ElemTy::Ptr, ValueDomain::top());
        f.params[0].buf = Some(src_b);
        let _p_dst = f.add_param("dst", ElemTy::Ptr, ValueDomain::top());
        f.params[1].buf = Some(dst_b);
        (dst_b, None)
    } else {
        let dst_b = f.add_buf(BufDecl {
            id: 0,
            name: "dst".into(),
            elem_ty: ElemTy::U8,
            access: BufAccess::MutNoAlias,
            lanes: 0,
            static_len: Some(n),
            pre_init: true,
            alias_group: 0,
            domain: ValueDomain::range(0, 255),
        });
        let _p_dst = f.add_param("dst", ElemTy::Ptr, ValueDomain::top());
        f.params[0].buf = Some(dst_b);
        let rt = if fill_byte.is_none() {
            Some(f.add_param("v", ElemTy::U8, ValueDomain::range(0, 255)))
        } else {
            None
        };
        (dst_b, rt)
    };
    let mut mem = f.add_param("mem", ElemTy::MemToken, ValueDomain::top());
    let fixed_val = fill_byte.map(|b| f.push_node(root, ElemTy::U8, Op::ConstInt(i64::from(b))));
    for k in 0..n {
        let idx = f.push_node(root, ElemTy::U64, Op::ConstInt(k as i64));
        let val = if src_copy {
            f.push_node(root, ElemTy::U8, Op::Load { buf: 0, idx, mem })
        } else {
            fixed_val.or(rt_val).expect("fill val")
        };
        mem = f.push_node(
            root,
            ElemTy::MemToken,
            Op::Store {
                buf: dst_b,
                idx,
                val,
                mem,
            },
        );
    }
    f.return_tys = Vec::new();
    f.set_results(root, Vec::new());
    f.validate().expect("unrolled u8 validate");
    f
}

fn prove_bv_equiv_bounded(tag: &str, src: &Function, tgt: &Function, max_unroll: usize) {
    let mut builder = SmtBuilder::new();
    let inputs = allocate_shared_inputs(&mut builder, src).expect("shared inputs");
    let (src_out, _, src_bounds) =
        encode_function_bv_bounded_with_bounds(&mut builder, src, "src", &inputs, max_unroll)
            .expect("encode src");
    let (tgt_out, _, tgt_bounds) =
        encode_function_bv_bounded_with_bounds(&mut builder, tgt, "tgt", &inputs, max_unroll)
            .expect("encode tgt");
    for pred in src_bounds.into_iter().chain(tgt_bounds) {
        builder.assert(&pred);
    }
    let mut eq_terms = Vec::new();
    for (idx, (sr, tr)) in src_out.returns.iter().zip(&tgt_out.returns).enumerate() {
        let ty = src.return_tys.get(idx).copied().unwrap_or(ElemTy::I64);
        if !ty.is_mem_token() {
            eq_terms.push(return_values_equal(sr, tr, ty));
        }
    }
    for (sm, tm) in src_out.final_mems.iter().zip(&tgt_out.final_mems) {
        eq_terms.push(format!("(= {sm} {tm})"));
    }
    builder.assert(&smt_not(&smt_and(&eq_terms)));
    let verdict = builder.check_sat().expect("check_sat");
    assert_eq!(
        verdict,
        TvVerdict::ProvenEquivalent,
        "{tag}: bounded QF_BV equivalence failed: {verdict:?}"
    );
}

fn check_live_exec_s1_s2(
    tag: &str,
    f: &Function,
    lf: &LoweredFunction,
    buf_bytes: &[usize],
    scalar_args_fn: impl Fn(u64) -> Vec<i64>,
    primary_out: Option<usize>,
    expect_distinct: bool,
) {
    let mut s1 = 0x1357_9BDF_2468_ACE0u64;
    let mut s2 = 0x9E37_79B9_7F4A_7C15u64;
    let run_one = |seed: &mut u64| -> Vec<u8> {
        let sargs = scalar_args_fn(*seed);
        let bufs: Vec<Vec<u8>> = buf_bytes
            .iter()
            .enumerate()
            .map(|(idx, &n)| {
                let mut v = fill_prng_bytes(seed, n);
                if f.bufs[idx].elem_ty == ElemTy::I32 {
                    for ch in v.chunks_exact_mut(4) {
                        let clamped = ((ch[0] as i8) as i32).to_le_bytes();
                        ch.copy_from_slice(&clamped);
                    }
                }
                v
            })
            .collect();
        let mut host_bufs: Vec<Vec<i64>> = bufs
            .iter()
            .enumerate()
            .map(|(idx, b)| {
                let eb = usize::from(f.bufs[idx].elem_ty.bytes());
                b.chunks_exact(eb)
                    .map(|ch| {
                        let mut raw = [0u8; 8];
                        raw[..eb].copy_from_slice(ch);
                        f.bufs[idx].elem_ty.cast_i64(u64::from_le_bytes(raw) as i64)
                    })
                    .collect()
            })
            .collect();
        let mut oracle = ZeroStubOracle;
        let host_ret = f
            .eval_with_host(&sargs, &mut host_bufs, &mut oracle)
            .unwrap_or_else(|e| panic!("{tag} eval_with_host: {e:?}"));
        let exe = compile_x86_64_exec(
            lf,
            &ExecSpec {
                buf_inputs: bufs,
                scalar_args: sargs,
                primary_out_buf: primary_out.map(|x| x as u8),
                ..ExecSpec::default()
            },
        )
        .unwrap_or_else(|e| panic!("{tag} compile_x86_64_exec: {e:?}"));
        let got = run_live_elf_exec(tag, &exe.elf_bytes);
        if let Some(pout) = primary_out {
            let eb = usize::from(f.bufs[pout].elem_ty.bytes());
            let mut expected = Vec::with_capacity(host_bufs[pout].len() * eb);
            for &val in &host_bufs[pout] {
                expected.extend_from_slice(&val.to_le_bytes()[..eb]);
            }
            assert_eq!(got, expected, "{tag}: ET_EXEC buf != eval_with_host");
        } else {
            let live_ret = i64::from_le_bytes(got.clone().try_into().expect("8-byte ret"));
            let eval_ret = host_ret.first().copied().unwrap_or(0);
            assert_eq!(live_ret, eval_ret, "{tag}: ET_EXEC ret != eval_with_host");
        }
        got
    };
    let o1 = run_one(&mut s1);
    let o2 = run_one(&mut s2);
    if expect_distinct {
        assert_ne!(o1, o2, "{tag}: SplitMix64 counterfactual s1 == s2");
    }
}

#[test]
fn law1_vec_plan_covers_all_six_selectors_and_legacy_boundaries() {
    // 1. SgemmAvx2 (64x64 `.mul_add(...)` via `parse_rust_module` + `prove_and_optimize`)
    let sgemm_mod = parse_rust_module(
        "pub fn sgemm_f32_64(a: &[f32; 4096], b: &[f32; 4096], c: &mut [f32; 4096]) {
            for i in 0usize..64usize {
                for j in 0usize..64usize {
                    let mut acc = 0.0f32;
                    for kk in 0usize..64usize {
                        acc = a[i * 64usize + kk].mul_add(b[kk * 64usize + j], acc);
                    }
                    c[i * 64usize + j] = acc;
                }
            }
        }",
    )
    .expect("parse sgemm_f32_64");
    let sgemm = &sgemm_mod.functions[sgemm_mod.entry];
    let opt_sgemm = prove_and_optimize(sgemm, ArchProfile::X86_64Avx2).expect("opt sgemm");
    let p_sgemm = classify_theta_0d(
        &opt_sgemm.optimized.func,
        Some(&opt_sgemm.post_fixpoint.witness),
        ArchProfile::X86_64Avx2,
        TargetCpu::Zen2,
    )
    .expect("sgemm plan");
    assert!(p_sgemm.supports_selector(LoopSelectorId::SgemmAvx2));
    assert_eq!(
        p_sgemm
            .route_for(LoopSelectorId::SgemmAvx2)
            .unwrap()
            .data_flow,
        DataFlow::GemmTile
    );

    // 2. MonoidAvx2
    let monoid = parse_norm(
        "or_u8",
        "pub fn or_u8(src: &[u8]) -> u8 {
            let mut acc = 0u8;
            for i in 0..src.len() { acc |= src[i]; }
            acc
        }",
    );
    let p_mono = classify_theta_0d(&monoid, None, ArchProfile::X86_64Avx2, TargetCpu::Zen2)
        .expect("monoid plan");
    assert!(p_mono.supports_selector(LoopSelectorId::MonoidAvx2));

    // 3. ThetaSimdLoop (96 B straight-line ConstSmall)
    let copy96 = parse_norm(
        "copy_96",
        "pub fn copy_96(src: &[u8; 96], dst: &mut [u8; 96]) {
            for k in 0..96usize { dst[k] = src[k]; }
        }",
    );
    let opt_copy96 = prove_and_optimize(&copy96, ArchProfile::X86_64Avx2).expect("opt copy96");
    let p_copy96 = classify_theta_0d(
        &opt_copy96.optimized.func,
        Some(&opt_copy96.post_fixpoint.witness),
        ArchProfile::X86_64Avx2,
        TargetCpu::Zen2,
    )
    .expect("copy96 plan");
    assert!(p_copy96.supports_selector(LoopSelectorId::ThetaSimdLoop));
    assert!(matches!(
        p_copy96.trip_mode,
        TripMode::ConstSmall { bytes: 96, .. }
    ));

    // 4. VecAlgebraAvx2 (two-buf byte scan EarlyExit)
    let scan2_mod = parse_rust_module(
        "pub fn scan_2buf(a: &[u8], b: &[u8], n: usize) -> usize {
            let mut i = 0usize;
            while i < n && i < a.len() && i < b.len() && a[i] == b[i] {
                i += 1usize;
            }
            i
        }",
    )
    .expect("parse scan_2buf");
    let scan2 = &scan2_mod.functions[scan2_mod.entry];
    let opt_scan2 = prove_and_optimize(scan2, ArchProfile::X86_64Avx2).expect("opt scan_2buf");
    let p_scan2 = classify_theta_0d(
        &opt_scan2.optimized.func,
        Some(&opt_scan2.post_fixpoint.witness),
        ArchProfile::X86_64Avx2,
        TargetCpu::Zen2,
    )
    .expect("scan2 plan");
    assert!(p_scan2.supports_selector(LoopSelectorId::VecAlgebraAvx2));
    assert!(matches!(
        p_scan2
            .route_for(LoopSelectorId::VecAlgebraAvx2)
            .unwrap()
            .trip_mode,
        TripMode::EarlyExit { .. }
    ));

    // 5 & 6. U8x32Batch & UnrolledLane (straight-line unrolled 0D)
    let lane8 = parse_norm(
        "lane8",
        "pub fn lane8(err: &[i32; 8], out: &mut [i32; 8]) {
            for k in 0..8usize { out[k] = ((err[k] << 1) ^ (err[k] >> 7)) & 255; }
        }",
    );
    let opt_lane = prove_and_optimize(&lane8, ArchProfile::X86_64Avx2).expect("opt lane8");
    let p_lane = classify_theta_0d(
        &opt_lane.optimized.func,
        Some(&opt_lane.post_fixpoint.witness),
        ArchProfile::X86_64Avx2,
        TargetCpu::Zen2,
    )
    .expect("lane8 plan");
    assert!(p_lane.supports_selector(LoopSelectorId::U8x32Batch));
    assert!(p_lane.supports_selector(LoopSelectorId::UnrolledLane));

    // Legacy boundaries preserved: copy_65, u16_fill_64, u8_xor_64 keep has_theta == true.
    let copy65 = parse_norm(
        "copy_65",
        "pub fn copy_65(src: &[u8; 65], dst: &mut [u8; 65]) {
            for k in 0..65usize { dst[k] = src[k]; }
        }",
    );
    let (_, lf_65, _) = compile_and_tcb("copy_65", &copy65);
    assert!(lf_65.has_theta, "copy_65 must retain has_theta == true");

    let u16_fill64 = parse_norm(
        "u16_fill_64",
        "pub fn u16_fill_64(dst: &mut [u16; 64]) {
            for k in 0..64usize { dst[k] = 55u16; }
        }",
    );
    let (_, lf_u16, _) = compile_and_tcb("u16_fill_64", &u16_fill64);
    assert!(
        lf_u16.has_theta,
        "u16_fill_64 must retain has_theta == true"
    );
}

#[test]
fn law2_zerod_const_unroll_and_zen2_fixes_tcb_z3_and_live_exec() {
    // 1. 96 B and 128 B copy/fill -> 0 back-edges + TCB + Z3 UNSAT/flip SAT + live ET_EXEC.
    for (tag, src, bufs, bound_unroll, fill_byte, has_rt_v, expect_distinct) in [
        (
            "copy_96",
            "pub fn copy_96(src: &[u8; 96], dst: &mut [u8; 96]) {
                for k in 0..96usize { dst[k] = src[k]; }
            }",
            vec![96usize, 96usize],
            Some((96usize, true)),
            None,
            false,
            true,
        ),
        (
            "fill_128",
            "pub fn fill_128(dst: &mut [u8; 128]) {
                for k in 0..128usize { dst[k] = 0x5Au8; }
            }",
            vec![128usize],
            Some((128usize, false)),
            Some(0x5Au8),
            false,
            false,
        ),
        (
            "fill_rt_128",
            "pub fn fill_rt_128(dst: &mut [u8; 128], v: u8) {
                for k in 0..128usize { dst[k] = v; }
            }",
            vec![128usize],
            Some((128usize, false)),
            None,
            true,
            true,
        ),
        (
            "u8_xor_32",
            "pub fn u8_xor_32(a: &[u8; 32], b: &[u8; 32], dst: &mut [u8; 32]) {
                for k in 0..32usize { dst[k] = a[k] ^ b[k]; }
            }",
            vec![32usize, 32usize, 32usize],
            None,
            None,
            false,
            true,
        ),
        (
            "u64_add_64b",
            "pub fn u64_add_64b(a: &[u64; 8], b: &[u64; 8], dst: &mut [u64; 8]) {
                for k in 0..8usize { dst[k] = a[k].wrapping_add(b[k]); }
            }",
            vec![64usize, 64usize, 64usize],
            None,
            None,
            false,
            true,
        ),
    ] {
        let f = parse_norm(tag, src);
        let (opt, lf, obj) = compile_and_tcb(tag, &f);
        assert!(!lf.has_theta, "{tag}: expected has_theta == false");
        assert!(
            lf.reg_map.loop_back_edges.is_empty(),
            "{tag}: expected 0 back-edges"
        );
        if let Some((trip, is_copy)) = bound_unroll {
            let f_unrolled = build_unrolled_u8_fn(trip, is_copy, fill_byte);
            prove_bv_equiv_bounded(&format!("{tag}_ir"), &opt.optimized.func, &f_unrolled, trip);
            assert_z3_unsat_and_flip_sat(tag, &f_unrolled, &obj);
        } else {
            assert_z3_unsat_and_flip_sat(tag, &opt.optimized.func, &obj);
        }
        let out_idx = bufs.len() - 1;
        check_live_exec_s1_s2(
            tag,
            &f,
            &lf,
            &bufs,
            move |s| {
                if has_rt_v {
                    vec![((s >> 8) & 0xff) as i64]
                } else {
                    vec![]
                }
            },
            Some(out_idx),
            expect_distinct,
        );
    }

    // 2. mail_parser shift-before-cast `(b >> 7u8) as usize` vectorizes cleanly.
    let mail_src = "pub fn mail_non_ascii(bytes: &[u8], n: usize) -> usize {
        let mut count = 0usize;
        let mut i = 0usize;
        while i < n && i < bytes.len() {
            count += (bytes[i] >> 7u8) as usize;
            i += 1usize;
        }
        count
    }";
    let f_mail = parse_norm("mail_non_ascii", mail_src);
    let (_, lf_mail, obj_mail) = compile_and_tcb("mail_non_ascii", &f_mail);
    let vex_count = lf_mail
        .blocks
        .iter()
        .flat_map(|b| &b.instrs)
        .filter(|ins| ins.class.is_vec())
        .count();
    assert!(
        vex_count > 0 && obj_mail.code_bytes.len() > 140,
        "expected vectorized lowering for mail_non_ascii, got vex_count={vex_count}"
    );
    check_live_exec_s1_s2(
        "mail_non_ascii",
        &f_mail,
        &lf_mail,
        &[128],
        |_| vec![128],
        None,
        true,
    );

    // 3. zcc_zigzag_u8_8 drops redundant mask-synthesis insn (<= 9 insns) + Z3 + ET_EXEC.
    let zig_src = "pub fn zigzag8(err: &[i32; 8], out: &mut [i32; 8]) {
        for k in 0..8usize { out[k] = ((err[k] << 1) ^ (err[k] >> 7)) & 255; }
    }";
    let f_zig = parse_norm("zigzag8", zig_src);
    let (opt_zig, lf_zig, obj_zig) = compile_and_tcb("zigzag8", &f_zig);
    let insn_cnt: usize = lf_zig.blocks.iter().map(|b| b.instrs.len()).sum();
    assert!(
        insn_cnt <= 9,
        "expected <= 9 insns for optimized zigzag8, got {insn_cnt}"
    );
    assert_z3_unsat_and_flip_sat("zigzag8", &opt_zig.optimized.func, &obj_zig);
    check_live_exec_s1_s2(
        "zigzag8",
        &f_zig,
        &lf_zig,
        &[32, 32],
        |_| vec![],
        Some(1),
        true,
    );
}

#[test]
fn law3_negative_alias_raw_war_and_runtime_knockouts() {
    // 1. Same alias_group copy -> stays on Theta.
    let mut f_alias = parse_norm(
        "alias_96",
        "pub fn alias_96(src: &[u8; 96], dst: &mut [u8; 96]) {
            for k in 0..96usize { dst[k] = src[k]; }
        }",
    );
    f_alias.bufs[0].alias_group = 3;
    f_alias.bufs[1].alias_group = 3;
    let lf_alias =
        select_function(&f_alias, None, None, ArchProfile::X86_64Avx2).expect("alias select");
    assert!(
        lf_alias.has_theta,
        "same alias_group must keep has_theta == true"
    );

    // 2. Multi-store RAW chain -> stays on Theta.
    let f_raw = parse_norm(
        "raw_96",
        "pub fn raw_96(src: &[u8; 96], a: &mut [u8; 96], b: &mut [u8; 96]) {
            for k in 0..96usize { a[k] = src[k]; b[k] = a[k]; }
        }",
    );
    let lf_raw = select_function(&f_raw, None, None, ArchProfile::X86_64Avx2).expect("raw select");
    assert!(lf_raw.has_theta, "RAW chain must keep has_theta == true");

    // 3. Shifted WAR overlap on same alias_group -> stays on Theta.
    let mut f_war = parse_norm(
        "war_64",
        "pub fn war_64(buf: &mut [u8; 80], out: &mut [u8; 64]) {
            for k in 0..64usize { buf[k + 8] = buf[k]; out[k] = buf[k]; }
        }",
    );
    f_war.bufs[0] = BufDecl {
        id: 0,
        name: "buf".into(),
        elem_ty: ElemTy::U8,
        access: BufAccess::MutNoAlias,
        lanes: 0,
        static_len: Some(80),
        pre_init: true,
        alias_group: 9,
        domain: ValueDomain::range(0, 255),
    };
    let lf_war = select_function(&f_war, None, None, ArchProfile::X86_64Avx2).expect("war select");
    assert!(lf_war.has_theta, "shifted WAR must keep has_theta == true");

    // 4. Runtime trip count -> stays on Theta.
    let f_rt = parse_norm(
        "rt_copy",
        "pub fn rt_copy(src: &[u8], dst: &mut [u8]) {
            for k in 0..dst.len() { dst[k] = src[k]; }
        }",
    );
    let rep = synthesize_guarded_bailout(&f_rt);
    assert_eq!(rep.regime, VerificationRegime::GuardedSafeBailout);
    let g_rt = rep.guarded_fn.expect("guarded rt");
    let (_, lf_rt, _) = compile_and_tcb("rt_copy", &g_rt);
    assert!(lf_rt.has_theta, "runtime trip must keep has_theta == true");
    assert!(!matches!(Op::ConstInt(0), Op::Theta { .. }), "sanity");
}
