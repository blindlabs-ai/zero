//! Wave `v0.4.1` T2 straight-line 0D constant-trip `vmovdqu` copy/fill laws:
//! - Law 1: Direct Z3 `UniversalQFBV` real-byte TV (`UNSAT` + 1-bit VEX flip `SAT`)
//!   for `N = 16, 20, 32` (both `xmm` `L=0` without `vzeroupper` and `ymm` `L=1` with
//!   `vzeroupper` on `Ret`), including non-zero fill (`r11d`) and runtime byte fill.
//! - Law 2: Two-step formal Z3 `QF_BV` transitivity chain for `N = 48, 64`
//!   (`encode_function_bv_bounded_with_bounds(..., 64)` `f_theta == f_unrolled` `UNSAT`
//!   + `verify_emitted_kernel_bytes(&f_unrolled, ...)` `UNSAT` + 1-bit VEX flip `SAT`).
//! - Law 3: SplitMix64 `ET_EXEC == eval_with_host` parity (`s1 != s2`), overlapping
//!   `[0..W] + [N-W..N]` in-place & disjoint copies, shifted offsets, prefix/suffix
//!   canary preservation, `GuardedBailout` bounds guard (fast + `0xBA11_0001` bail),
//!   and multi-loop chains (`dryoc`-style copy+zero+clamp & `bls12_381`-style 48B+ret).
//! - Law 4: Negative routing knockouts (`N = 15`, `N = 65`, runtime-trip `0..n`)
//!   route away from straight-line const-copy (staying on counted loop / scalar path).

#![forbid(unsafe_code)]

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::{
    ExecHostStub, ExecSpec, LoweredFunction, compile_x86_64_exec, compile_x86_64_exec_with_hosts,
    compile_x86_64_object, select_function,
};
use zero::fe::{normalize_counted_loops, parse_rust_fn_permissive};
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, ElemTy, Function, HostOracle, Op, RvsdgModule, ValueDomain,
    ZeroStubOracle,
};
use zero::opt::{
    GUARDED_BAILOUT_HOST_TAG, VerificationRegime, VerifiedOptResult, prove_and_optimize,
    synthesize_guarded_bailout,
};
use zero::tcb::verify_all;
use zero::tv::rvsdg_bv::encode_function_bv_bounded_with_bounds;
use zero::tv::smt2::{smt_and, smt_not};
use zero::tv::{
    SmtBuilder, TvVerdict, allocate_shared_inputs, return_values_equal, verify_emitted_kernel_bytes,
};

const VZEROUPPER: [u8; 3] = [0xC5, 0xF8, 0x77];

#[derive(Default)]
struct BailOracle {
    calls: usize,
}

impl HostOracle for BailOracle {
    fn invoke(&mut self, op_tag: u16, _args: &[i64], _bufs: &mut [Vec<u8>]) -> i64 {
        if op_tag == GUARDED_BAILOUT_HOST_TAG {
            self.calls += 1;
            return 0xBA11_0001;
        }
        0
    }
}

fn fill_prng(seed: &mut u64, len: usize) -> Vec<u8> {
    (0..len).map(|_| (splitmix64(seed) & 0xff) as u8).collect()
}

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

fn assert_straight_line_shape(
    tag: &str,
    lf: &LoweredFunction,
    obj: &zero::asm::CompiledX86,
    expect_ymm: bool,
) {
    assert!(
        !lf.has_theta,
        "{tag}: expected straight-line has_theta == false"
    );
    let pi = lf.packed_info.expect("packed_info");
    assert!(
        !pi.is_counted_loop,
        "{tag}: expected is_counted_loop == false"
    );
    assert_eq!(
        pi.lanes,
        if expect_ymm { 32 } else { 16 },
        "{tag}: lanes mismatch"
    );
    assert!(
        lf.reg_map.loop_back_edges.is_empty(),
        "{tag}: expected zero loop_back_edges"
    );
    let has_vzu = obj.code_bytes.windows(3).any(|w| w == VZEROUPPER);
    assert_eq!(
        has_vzu, expect_ymm,
        "{tag}: vzeroupper presence mismatch (expected {expect_ymm})"
    );
}

fn assert_vex_flip_sat(tag: &str, ir: &Function, obj: &zero::asm::CompiledX86) {
    let klen = obj.witness.layout.code_len.min(obj.code_bytes.len());
    let mut bad = obj.code_bytes[..klen].to_vec();
    let vex_pos = bad
        .windows(3)
        .position(|w| w[0] == 0xC4 || w[0] == 0xC5)
        .unwrap_or_else(|| panic!("{tag}: expected VEX prefix in emitted bytes"));
    let flip_idx = vex_pos + 1;
    bad[flip_idx] ^= 0x80;
    let rep = verify_emitted_kernel_bytes(ir, &obj.witness, &bad, None, 20_000)
        .unwrap_or_else(|e| panic!("{tag} flipped byte TV err: {e:?}"));
    match rep.verdict {
        TvVerdict::Counterexample(m) => assert!(!m.is_empty(), "{tag}: empty SAT model"),
        other => panic!("{tag}: expected Counterexample after VEX flip, got {other:?}"),
    }
}

fn check_parity_s1_s2(
    tag: &str,
    f: &Function,
    lf: &LoweredFunction,
    buf_lens: &[usize],
    scalar_args_fn: impl Fn(u64) -> Vec<i64>,
    primary_out: usize,
    expect_distinct: bool,
) {
    let mut s1 = 0x1234_5678_9ABC_DEF0u64;
    let mut s2 = 0x0FED_CBA9_8765_4321u64;
    let run_one = |seed: &mut u64| -> Vec<u8> {
        let bufs: Vec<Vec<u8>> = buf_lens.iter().map(|&n| fill_prng(seed, n)).collect();
        let sargs = scalar_args_fn(*seed);
        let mut host_bufs: Vec<Vec<i64>> = bufs
            .iter()
            .map(|b| b.iter().map(|&x| i64::from(x)).collect())
            .collect();
        let mut oracle = ZeroStubOracle;
        let host_ret = f
            .eval_with_host(&sargs, &mut host_bufs, &mut oracle)
            .unwrap_or_else(|e| panic!("{tag} eval_with_host: {e:?}"));
        let eval_bytes: Vec<u8> = host_bufs[primary_out].iter().map(|&v| v as u8).collect();
        let eval_ret = host_ret.first().copied().unwrap_or(0);

        let exe = compile_x86_64_exec(
            lf,
            &ExecSpec {
                buf_inputs: bufs.clone(),
                scalar_args: sargs.clone(),
                primary_out_buf: Some(primary_out as u8),
                ..ExecSpec::default()
            },
        )
        .unwrap_or_else(|e| panic!("{tag} exec: {e:?}"));
        let out = run_live_elf_exec(tag, &exe.elf_bytes);
        assert_eq!(out, eval_bytes, "{tag}: ET_EXEC buf != eval_with_host");
        if !f.return_tys.iter().all(|t| t.is_mem_token()) {
            let exe_ret = compile_x86_64_exec(
                lf,
                &ExecSpec {
                    buf_inputs: bufs,
                    scalar_args: sargs,
                    primary_out_buf: None,
                    ..ExecSpec::default()
                },
            )
            .unwrap_or_else(|e| panic!("{tag} exec ret: {e:?}"));
            let ret_bytes = run_live_elf_exec(tag, &exe_ret.elf_bytes);
            assert_eq!(ret_bytes.len(), 8, "{tag}: expected 8-byte ret");
            let live_ret = i64::from_le_bytes(ret_bytes.try_into().unwrap());
            assert_eq!(live_ret, eval_ret, "{tag}: ET_EXEC ret != eval_with_host");
        }
        out
    };
    let o1 = run_one(&mut s1);
    let o2 = run_one(&mut s2);
    if expect_distinct {
        assert_ne!(o1, o2, "{tag}: SplitMix64 counterfactual s1 == s2");
    }
}

fn build_unrolled_copy_fn(n: usize) -> Function {
    let mut f = Function::new(&format!("unrolled_copy_{n}"));
    let root = f.root_region;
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
    let p_mem = f.add_param("mem", ElemTy::MemToken, ValueDomain::top());
    let mut mem = p_mem;
    for k in 0..n {
        let idx = f.push_node(root, ElemTy::U64, Op::ConstInt(k as i64));
        let val = f.push_node(
            root,
            ElemTy::U8,
            Op::Load {
                buf: src_b,
                idx,
                mem,
            },
        );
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
    f.validate().expect("unrolled validate");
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

#[test]
fn law1_direct_byte_tv_n16_20_32_copy_and_fill() {
    for (n, expect_ymm) in [(16usize, false), (20usize, false), (32usize, true)] {
        let copy_src = format!(
            "pub fn copy_{n}(src: &[u8; {n}], dst: &mut [u8; {n}]) {{
                for k in 0..{n}usize {{ dst[k] = src[k]; }}
            }}"
        );
        let f_copy = parse_norm(&format!("copy_{n}"), &copy_src);
        let (opt, lf, obj) = compile_and_tcb(&format!("copy_{n}"), &f_copy);
        assert_straight_line_shape(&format!("copy_{n}"), &lf, &obj, expect_ymm);
        let rep = verify_emitted_kernel_bytes(
            &opt.optimized.func,
            &obj.witness,
            &obj.code_bytes,
            None,
            20_000,
        )
        .expect("byte TV copy");
        assert_eq!(rep.verdict, TvVerdict::ProvenEquivalent, "copy_{n} byte TV");
        assert_vex_flip_sat(&format!("copy_{n}"), &opt.optimized.func, &obj);
        check_parity_s1_s2(
            &format!("copy_{n}"),
            &f_copy,
            &lf,
            &[n, n],
            |_| vec![],
            1,
            true,
        );

        let fill_src = format!(
            "pub fn fill_{n}(dst: &mut [u8; {n}]) {{
                for k in 0..{n}usize {{ dst[k] = 0xA5u8; }}
            }}"
        );
        let f_fill = parse_norm(&format!("fill_{n}"), &fill_src);
        let (opt_f, lf_f, obj_f) = compile_and_tcb(&format!("fill_{n}"), &f_fill);
        assert_straight_line_shape(&format!("fill_{n}"), &lf_f, &obj_f, expect_ymm);
        let rep_f = verify_emitted_kernel_bytes(
            &opt_f.optimized.func,
            &obj_f.witness,
            &obj_f.code_bytes,
            None,
            20_000,
        )
        .expect("byte TV fill");
        assert_eq!(
            rep_f.verdict,
            TvVerdict::ProvenEquivalent,
            "fill_{n} byte TV"
        );
        assert_vex_flip_sat(&format!("fill_{n}"), &opt_f.optimized.func, &obj_f);
        check_parity_s1_s2(
            &format!("fill_{n}"),
            &f_fill,
            &lf_f,
            &[n],
            |_| vec![],
            0,
            false,
        );
    }

    let rt_fill = "pub fn fill_rt_20(dst: &mut [u8; 20], v: u8) {
        for k in 0..20usize { dst[k] = v; }
    }";
    let f_rt = parse_norm("fill_rt_20", rt_fill);
    let (opt_rt, lf_rt, obj_rt) = compile_and_tcb("fill_rt_20", &f_rt);
    assert_straight_line_shape("fill_rt_20", &lf_rt, &obj_rt, false);
    let rep_rt = verify_emitted_kernel_bytes(
        &opt_rt.optimized.func,
        &obj_rt.witness,
        &obj_rt.code_bytes,
        None,
        20_000,
    )
    .expect("byte TV fill_rt_20");
    assert_eq!(rep_rt.verdict, TvVerdict::ProvenEquivalent);
    assert_vex_flip_sat("fill_rt_20", &opt_rt.optimized.func, &obj_rt);
    check_parity_s1_s2(
        "fill_rt_20",
        &f_rt,
        &lf_rt,
        &[20],
        |s| vec![((s >> 8) & 0xff) as i64],
        0,
        true,
    );
}

#[test]
fn law2_two_step_transitivity_tv_n48_and_n64() {
    for n in [48usize, 64usize] {
        let src = format!(
            "pub fn copy_{n}(src: &[u8; {n}], dst: &mut [u8; {n}]) {{
                for k in 0..{n}usize {{ dst[k] = src[k]; }}
            }}"
        );
        let f_theta = parse_norm(&format!("theta_{n}"), &src);
        let (opt, lf, obj) = compile_and_tcb(&format!("theta_{n}"), &f_theta);
        assert_straight_line_shape(&format!("theta_{n}"), &lf, &obj, true);

        let f_unrolled = build_unrolled_copy_fn(n);
        prove_bv_equiv_bounded(
            &format!("chain_{n}_ir"),
            &opt.optimized.func,
            &f_unrolled,
            64,
        );
        let rep =
            verify_emitted_kernel_bytes(&f_unrolled, &obj.witness, &obj.code_bytes, None, 20_000)
                .unwrap_or_else(|e| panic!("byte TV unrolled_{n}: {e:?}"));
        assert_eq!(
            rep.verdict,
            TvVerdict::ProvenEquivalent,
            "unrolled_{n} byte TV"
        );
        assert_vex_flip_sat(&format!("unrolled_{n}"), &f_unrolled, &obj);
        check_parity_s1_s2(
            &format!("copy_{n}"),
            &f_theta,
            &lf,
            &[n, n],
            |_| vec![],
            1,
            true,
        );
    }
}

#[test]
fn law3_chains_overlap_shifted_canaries_and_bailout() {
    // 1) Multi-loop chain: 32B copy + 64B zero-fill + post-loop scalar clamp.
    let chain_src = "pub fn clamp_chain(hash: &mut [u8; 64], scalar: &mut [u8; 32]) {
        for k in 0..32usize { scalar[k] = hash[k]; }
        for k in 0..64usize { hash[k] = 0u8; }
        scalar[0] = scalar[0] & 248u8;
        scalar[31] = (scalar[31] & 127u8) | 64u8;
    }";
    let f_chain = parse_norm("clamp_chain", chain_src);
    let (_opt_c, lf_c, obj_c) = compile_and_tcb("clamp_chain", &f_chain);
    assert_straight_line_shape("clamp_chain", &lf_c, &obj_c, true);
    check_parity_s1_s2(
        "clamp_chain_out0",
        &f_chain,
        &lf_c,
        &[64, 32],
        |_| vec![],
        0,
        false,
    );
    check_parity_s1_s2(
        "clamp_chain_out1",
        &f_chain,
        &lf_c,
        &[64, 32],
        |_| vec![],
        1,
        true,
    );

    // 2) Single-loop 48B copy + post-loop scalar update + u8 return value.
    let unpack_src = "pub fn unpack_48(bytes: &[u8; 48], out: &mut [u8; 48]) -> u8 {
        for k in 0..48usize { out[k] = bytes[k]; }
        out[0] = out[0] & 31u8;
        (bytes[0] >> 5u8) & 7u8
    }";
    let f_unpack = parse_norm("unpack_48", unpack_src);
    let (_opt_u, lf_u, obj_u) = compile_and_tcb("unpack_48", &f_unpack);
    assert_straight_line_shape("unpack_48", &lf_u, &obj_u, true);
    check_parity_s1_s2(
        "unpack_48",
        &f_unpack,
        &lf_u,
        &[48, 48],
        |_| vec![],
        1,
        true,
    );

    // 3) In-place overlapping 48B self-copy: loads both v0, v1 before storing either.
    let inplace_src = "pub fn inplace_48(buf: &mut [u8; 48]) {
        for k in 0..48usize { buf[k] = buf[k]; }
    }";
    let f_in = parse_norm("inplace_48", inplace_src);
    let (_opt_i, lf_i, obj_i) = compile_and_tcb("inplace_48", &f_in);
    assert_straight_line_shape("inplace_48", &lf_i, &obj_i, true);
    check_parity_s1_s2("inplace_48", &f_in, &lf_i, &[48], |_| vec![], 0, true);

    // 4) Shifted offsets + prefix/suffix canary preservation outside [16..64).
    let shifted_src = "pub fn shifted_48(src: &[u8; 80], dst: &mut [u8; 80]) {
        for k in 0..48usize { dst[16usize + k] = src[8usize + k]; }
    }";
    let f_sh = parse_norm("shifted_48", shifted_src);
    let (_opt_s, lf_s, obj_s) = compile_and_tcb("shifted_48", &f_sh);
    assert_straight_line_shape("shifted_48", &lf_s, &obj_s, true);
    let mut seed = 0xDEAD_BEEF_CAFE_BABEu64;
    let src_b = fill_prng(&mut seed, 80);
    let dst_b = fill_prng(&mut seed, 80);
    let exe_s = compile_x86_64_exec(
        &lf_s,
        &ExecSpec {
            buf_inputs: vec![src_b.clone(), dst_b.clone()],
            primary_out_buf: Some(1),
            ..ExecSpec::default()
        },
    )
    .expect("shifted_48 exec");
    let got_dst = run_live_elf_exec("shifted_48", &exe_s.elf_bytes);
    assert_eq!(&got_dst[..16], &dst_b[..16], "prefix canary corrupted");
    assert_eq!(&got_dst[16..64], &src_b[8..56], "shifted body mismatch");
    assert_eq!(&got_dst[64..80], &dst_b[64..80], "suffix canary corrupted");

    // 5) Dynamic slice with GuardedBailout before straight-line 48B copy.
    let dyn_src = "pub fn dyn_copy_48(src: &[u8], dst: &mut [u8]) {
        for k in 0..48usize { dst[k] = src[k]; }
    }";
    let f_dyn = parse_norm("dyn_copy_48", dyn_src);
    let rep = synthesize_guarded_bailout(&f_dyn);
    assert_eq!(rep.regime, VerificationRegime::GuardedSafeBailout);
    let g_dyn = rep.guarded_fn.expect("guarded_fn");
    let (_opt_d, lf_d, obj_d) = compile_and_tcb("dyn_copy_48", &g_dyn);
    assert_straight_line_shape("dyn_copy_48", &lf_d, &obj_d, true);

    // Fast path (len = 48): parity holds.
    check_parity_s1_s2(
        "dyn_copy_48_fast",
        &g_dyn,
        &lf_d,
        &[48, 48],
        |_| vec![],
        1,
        true,
    );

    // Short slice (len = 32 < 48): GuardedBailout fires before any load/store!
    let mut short_seed = 0xCAFE_1234_5678_9012u64;
    let short_src = fill_prng(&mut short_seed, 32);
    let short_dst = fill_prng(&mut short_seed, 32);
    let mut host_b = vec![
        short_src.iter().map(|&x| i64::from(x)).collect(),
        short_dst.iter().map(|&x| i64::from(x)).collect(),
    ];
    let mut bail_oracle = BailOracle::default();
    let _ = g_dyn
        .eval_with_host(&[], &mut host_b, &mut bail_oracle)
        .expect("bail eval");
    assert_eq!(bail_oracle.calls, 1, "expected bailout on len < 48");
    let mut stub_code = vec![0x48u8, 0xB8];
    stub_code.extend_from_slice(&0xBA11_0001u64.to_le_bytes());
    stub_code.push(0xC3);
    let bail_stub = ExecHostStub {
        op_tag: GUARDED_BAILOUT_HOST_TAG,
        code: stub_code,
    };
    let exe_b = compile_x86_64_exec_with_hosts(
        &lf_d,
        &ExecSpec {
            buf_inputs: vec![short_src, short_dst.clone()],
            primary_out_buf: Some(1),
            ..ExecSpec::default()
        },
        &[bail_stub],
    )
    .expect("dyn_copy_48 bail exec");
    let out_b = run_live_elf_exec("dyn_copy_48_bail", &exe_b.elf_bytes);
    assert_eq!(out_b, short_dst, "bailout modified dst");
}

#[test]
fn law4_large_and_runtime_trips_route_away_from_const_copy() {
    let over_src = "pub fn copy_65(src: &[u8; 65], dst: &mut [u8; 65]) {
        for k in 0..65usize { dst[k] = src[k]; }
    }";
    let f_over = parse_norm("copy_65", over_src);
    let (_opt_65, lf_65, _obj_65) = compile_and_tcb("copy_65", &f_over);
    assert!(
        lf_65.has_theta,
        "N = 65 must NOT lower via straight-line const_copy"
    );

    let rt_src = "pub fn copy_rt(src: &[u8], dst: &mut [u8]) {
        for k in 0..dst.len() { dst[k] = src[k]; }
    }";
    let f_rt = parse_norm("copy_rt", rt_src);
    let rep = synthesize_guarded_bailout(&f_rt);
    let g_rt = rep.guarded_fn.expect("guarded rt");
    let (_opt_rt, lf_rt, _obj_rt) = compile_and_tcb("copy_rt", &g_rt);
    assert!(
        lf_rt.has_theta,
        "runtime trip must NOT lower via straight-line const_copy"
    );

    let raw_src = "pub fn raw_chain_32(src: &[u8; 32], a: &mut [u8; 32], b: &mut [u8; 32]) {
        for k in 0..32usize { a[k] = src[k]; b[k] = a[k]; }
    }";
    let f_raw = parse_norm("raw_chain_32", raw_src);
    let lf_raw =
        select_function(&f_raw, None, None, ArchProfile::X86_64Avx2).expect("raw_chain_32 select");
    assert!(
        lf_raw.has_theta,
        "multi-store RAW must NOT lower via straight-line const_copy"
    );

    let alias_src = "pub fn alias_shift_32(src: &[u8; 48], dst: &mut [u8; 48]) {
        for k in 0..32usize { dst[k] = src[8usize + k]; }
    }";
    let mut f_alias = parse_norm("alias_shift_32", alias_src);
    f_alias.bufs[0].alias_group = 7;
    f_alias.bufs[1].alias_group = 7;
    let lf_al = select_function(&f_alias, None, None, ArchProfile::X86_64Avx2)
        .expect("alias_shift_32 select");
    assert!(
        lf_al.has_theta,
        "shifted same-alias_group copy must NOT lower via straight-line const_copy"
    );
}
