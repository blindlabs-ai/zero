//! Wave `v0.5.0` PA3 byte-copy/mask ABI and `u8_gprs` elision laws:
//! - Law 1: `bls12_381_unpack_compressed_g1` (48 B non-overlapping `32 B + 16 B`
//!   copy + pre-store `SimdConstMask` `vpand ymm0, ymm0, [rip+mask32]`) passes
//!   TCB `verify_all`, `verify_elf64_object`, live `ET_EXEC` SplitMix64 `s1 != s2`,
//!   and two-step Z3 `QF_BV` `UNSAT` + 1-bit code/const-pool flip `SAT`.
//! - Law 2: `dryoc_clamp_hash` (32 B copy + pre-store `SimdConstMask`
//!   `vpand` + `vpor [rip+mask32]` + 64 B zeroize) passes TCB `verify_all`,
//!   `verify_elf64_object`, live `ET_EXEC` SplitMix64 `s1 != s2`, and two-step
//!   Z3 `QF_BV` `UNSAT` + 1-bit code/const-pool flip `SAT`.
//! - Law 3: `u8_gprs` elision handles `0xF8`/`0x7F`/`0x40`/`0x1F` bit-exact across
//!   edge bytes and does NOT elide unsafe `Or(Imm(0x80))` or un-proven high-bit
//!   scalar inputs.
//! - Law 4: Negative TCB knockouts reject tampered/ungrounded `SimdConstMask`
//!   witness bytes and non-`0xCC` uncovered const-pool padding fail-closed.

#![forbid(unsafe_code)]

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::{
    CompiledX86, ExecSpec, LoweredFunction, compile_x86_64_exec, compile_x86_64_object,
    select_function, verify_elf64_object,
};
use zero::fe::{normalize_counted_loops, parse_rust_fn_permissive};
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, ElemTy, Function, MachineOp, Op, RvsdgModule, ValueDomain,
    ZeroStubOracle,
};
use zero::opt::{VerifiedOptResult, prove_and_optimize};
use zero::tcb::verify_all;
use zero::tv::rvsdg_bv::encode_function_bv_bounded_with_bounds;
use zero::tv::smt2::{smt_and, smt_not};
use zero::tv::{
    SmtBuilder, TvVerdict, allocate_shared_inputs, return_values_equal, verify_emitted_kernel_bytes,
};

const VZEROUPPER: [u8; 3] = [0xC5, 0xF8, 0x77];
const VEX3_VMOVDQU_XMM_LD: [u8; 4] = [0xC4, 0xE1, 0x7A, 0x6F];
const VEX3_VMOVDQU_XMM_ST: [u8; 4] = [0xC4, 0xE1, 0x7A, 0x7F];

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

fn compile_tcb_and_elf(
    tag: &str,
    f: &Function,
) -> (VerifiedOptResult, LoweredFunction, CompiledX86) {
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
    verify_elf64_object(&obj.elf_bytes)
        .unwrap_or_else(|e| panic!("{tag} verify_elf64_object: {e}"));
    (opt, lf, obj)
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

fn has_vex_rip_mask_opc(code: &[u8], opc: u8) -> bool {
    code.windows(5)
        .any(|w| w[0] == 0xC4 && w[3] == opc && (w[4] & 0xC7) == 0x05)
        || code
            .windows(4)
            .any(|w| w[0] == 0xC5 && w[2] == opc && (w[3] & 0xC7) == 0x05)
}

fn assert_qfbv_unsat_and_flip_sat(tag: &str, ir: &Function, obj: &CompiledX86) {
    let rep = verify_emitted_kernel_bytes(ir, &obj.witness, &obj.code_bytes, None, 20_000)
        .unwrap_or_else(|e| panic!("{tag} z3 qf_bv: {e:?}"));
    assert_eq!(
        rep.verdict,
        TvVerdict::ProvenEquivalent,
        "{tag}: expected UNSAT ProvenEquivalent"
    );

    let full_len =
        (obj.witness.layout.code_len + obj.witness.layout.const_pool_len).min(obj.code_bytes.len());
    let mut bad = obj.code_bytes[..full_len].to_vec();
    let flip_pos = bad[..obj.witness.layout.code_len.min(bad.len())]
        .windows(3)
        .position(|w| w[0] == 0xC4 || w[0] == 0xC5)
        .map(|p| p + 1)
        .unwrap_or(0);
    bad[flip_pos] ^= 0x80;
    let sat_rep = verify_emitted_kernel_bytes(ir, &obj.witness, &bad, None, 20_000)
        .unwrap_or_else(|e| panic!("{tag} 1-bit flip TV err: {e:?}"));
    match sat_rep.verdict {
        TvVerdict::Counterexample(m) => assert!(!m.is_empty(), "{tag}: empty SAT model"),
        other => panic!("{tag}: expected Counterexample after 1-bit flip, got {other:?}"),
    }

    if obj.witness.layout.const_pool_len >= 32 {
        let mut bad_pool = obj.code_bytes[..full_len].to_vec();
        bad_pool[full_len - 32] ^= 0x01;
        let pool_rep = verify_emitted_kernel_bytes(ir, &obj.witness, &bad_pool, None, 20_000)
            .unwrap_or_else(|e| panic!("{tag} const_pool 1-bit flip TV err: {e:?}"));
        match pool_rep.verdict {
            TvVerdict::Counterexample(m) => {
                assert!(!m.is_empty(), "{tag}: empty SAT model on const_pool flip");
            }
            other => {
                panic!("{tag}: expected Counterexample after const_pool 1-bit flip, got {other:?}")
            }
        }
    }
}

fn build_unrolled_bls12_381() -> Function {
    let mut f = Function::new("unrolled_bls12_381_unpack_compressed_g1");
    let root = f.root_region;
    let b_in = f.add_buf(BufDecl {
        id: 0,
        name: "bytes".into(),
        elem_ty: ElemTy::U8,
        access: BufAccess::ReadOnly,
        lanes: 0,
        static_len: Some(48),
        pre_init: true,
        alias_group: 0,
        domain: ValueDomain::range(0, 255),
    });
    let b_out = f.add_buf(BufDecl {
        id: 1,
        name: "out".into(),
        elem_ty: ElemTy::U8,
        access: BufAccess::MutNoAlias,
        lanes: 0,
        static_len: Some(48),
        pre_init: true,
        alias_group: 1,
        domain: ValueDomain::range(0, 255),
    });
    f.add_param("bytes", ElemTy::Ptr, ValueDomain::top());
    f.params[0].buf = Some(b_in);
    f.add_param("out", ElemTy::Ptr, ValueDomain::top());
    f.params[1].buf = Some(b_out);
    let mut mem = f.add_param("mem", ElemTy::MemToken, ValueDomain::top());
    for k in 0..48usize {
        let idx = f.push_node(root, ElemTy::U64, Op::ConstInt(k as i64));
        let val = f.push_node(
            root,
            ElemTy::U8,
            Op::Load {
                buf: b_in,
                idx,
                mem,
            },
        );
        mem = f.push_node(
            root,
            ElemTy::MemToken,
            Op::Store {
                buf: b_out,
                idx,
                val,
                mem,
            },
        );
    }
    let idx0 = f.push_node(root, ElemTy::U64, Op::ConstInt(0));
    let out0 = f.push_node(
        root,
        ElemTy::U8,
        Op::Load {
            buf: b_out,
            idx: idx0,
            mem,
        },
    );
    let c31 = f.push_node(root, ElemTy::U8, Op::ConstInt(31));
    let masked = f.push_node(root, ElemTy::U8, Op::BitAnd(out0, c31));
    mem = f.push_node(
        root,
        ElemTy::MemToken,
        Op::Store {
            buf: b_out,
            idx: idx0,
            val: masked,
            mem,
        },
    );
    let in0 = f.push_node(
        root,
        ElemTy::U8,
        Op::Load {
            buf: b_in,
            idx: idx0,
            mem,
        },
    );
    let c5 = f.push_node(root, ElemTy::U8, Op::ConstInt(5));
    let shr = f.push_node(root, ElemTy::U8, Op::Shr(in0, c5));
    let c7 = f.push_node(root, ElemTy::U8, Op::ConstInt(7));
    let ret = f.push_node(root, ElemTy::U8, Op::BitAnd(shr, c7));
    f.return_tys = vec![ElemTy::U8];
    f.set_results(root, vec![ret]);
    f.validate().expect("unrolled bls validate");
    f
}

fn build_unrolled_dryoc() -> Function {
    let mut f = Function::new("unrolled_dryoc_clamp_hash");
    let root = f.root_region;
    let b_hash = f.add_buf(BufDecl {
        id: 0,
        name: "hash".into(),
        elem_ty: ElemTy::U8,
        access: BufAccess::MutNoAlias,
        lanes: 0,
        static_len: Some(64),
        pre_init: true,
        alias_group: 0,
        domain: ValueDomain::range(0, 255),
    });
    let b_scalar = f.add_buf(BufDecl {
        id: 1,
        name: "scalar".into(),
        elem_ty: ElemTy::U8,
        access: BufAccess::MutNoAlias,
        lanes: 0,
        static_len: Some(32),
        pre_init: true,
        alias_group: 1,
        domain: ValueDomain::range(0, 255),
    });
    f.add_param("hash", ElemTy::Ptr, ValueDomain::top());
    f.params[0].buf = Some(b_hash);
    f.add_param("scalar", ElemTy::Ptr, ValueDomain::top());
    f.params[1].buf = Some(b_scalar);
    let mut mem = f.add_param("mem", ElemTy::MemToken, ValueDomain::top());
    for k in 0..32usize {
        let idx = f.push_node(root, ElemTy::U64, Op::ConstInt(k as i64));
        let val = f.push_node(
            root,
            ElemTy::U8,
            Op::Load {
                buf: b_hash,
                idx,
                mem,
            },
        );
        mem = f.push_node(
            root,
            ElemTy::MemToken,
            Op::Store {
                buf: b_scalar,
                idx,
                val,
                mem,
            },
        );
    }
    let zero = f.push_node(root, ElemTy::U8, Op::ConstInt(0));
    for k in 0..64usize {
        let idx = f.push_node(root, ElemTy::U64, Op::ConstInt(k as i64));
        mem = f.push_node(
            root,
            ElemTy::MemToken,
            Op::Store {
                buf: b_hash,
                idx,
                val: zero,
                mem,
            },
        );
    }
    let idx0 = f.push_node(root, ElemTy::U64, Op::ConstInt(0));
    let s0 = f.push_node(
        root,
        ElemTy::U8,
        Op::Load {
            buf: b_scalar,
            idx: idx0,
            mem,
        },
    );
    let c248 = f.push_node(root, ElemTy::U8, Op::ConstInt(248));
    let s0_clamped = f.push_node(root, ElemTy::U8, Op::BitAnd(s0, c248));
    mem = f.push_node(
        root,
        ElemTy::MemToken,
        Op::Store {
            buf: b_scalar,
            idx: idx0,
            val: s0_clamped,
            mem,
        },
    );
    let idx31 = f.push_node(root, ElemTy::U64, Op::ConstInt(31));
    let s31 = f.push_node(
        root,
        ElemTy::U8,
        Op::Load {
            buf: b_scalar,
            idx: idx31,
            mem,
        },
    );
    let c127 = f.push_node(root, ElemTy::U8, Op::ConstInt(127));
    let s31_and = f.push_node(root, ElemTy::U8, Op::BitAnd(s31, c127));
    let c64 = f.push_node(root, ElemTy::U8, Op::ConstInt(64));
    let s31_or = f.push_node(root, ElemTy::U8, Op::BitOr(s31_and, c64));
    let _mem = f.push_node(
        root,
        ElemTy::MemToken,
        Op::Store {
            buf: b_scalar,
            idx: idx31,
            val: s31_or,
            mem,
        },
    );
    f.return_tys = Vec::new();
    f.set_results(root, Vec::new());
    f.validate().expect("unrolled dryoc validate");
    f
}

fn eval_and_exec_parity(
    tag: &str,
    f: &Function,
    lf: &LoweredFunction,
    bufs: &[Vec<u8>],
    sargs: &[i64],
    primary_out: usize,
) -> (Vec<u8>, Option<i64>) {
    let mut host_bufs: Vec<Vec<i64>> = bufs
        .iter()
        .map(|b| b.iter().map(|&x| i64::from(x)).collect())
        .collect();
    let mut oracle = ZeroStubOracle;
    let host_ret = f
        .eval_with_host(sargs, &mut host_bufs, &mut oracle)
        .unwrap_or_else(|e| panic!("{tag} eval_with_host: {e:?}"));
    let eval_bytes: Vec<u8> = host_bufs[primary_out].iter().map(|&v| v as u8).collect();

    let exe = compile_x86_64_exec(
        lf,
        &ExecSpec {
            buf_inputs: bufs.to_vec(),
            scalar_args: sargs.to_vec(),
            primary_out_buf: Some(primary_out as u8),
            ..ExecSpec::default()
        },
    )
    .unwrap_or_else(|e| panic!("{tag} exec: {e:?}"));
    let out = run_live_elf_exec(tag, &exe.elf_bytes);
    assert_eq!(out, eval_bytes, "{tag}: ET_EXEC buf != eval_with_host");

    let ret_val = if !f.return_tys.iter().all(|t| t.is_mem_token()) {
        let exe_ret = compile_x86_64_exec(
            lf,
            &ExecSpec {
                buf_inputs: bufs.to_vec(),
                scalar_args: sargs.to_vec(),
                primary_out_buf: None,
                ..ExecSpec::default()
            },
        )
        .unwrap_or_else(|e| panic!("{tag} exec ret: {e:?}"));
        let ret_bytes = run_live_elf_exec(tag, &exe_ret.elf_bytes);
        assert_eq!(ret_bytes.len(), 8, "{tag}: expected 8-byte ret");
        let live_ret = i64::from_le_bytes(ret_bytes.try_into().unwrap());
        let eval_ret = host_ret.first().copied().unwrap_or(0);
        assert_eq!(live_ret, eval_ret, "{tag}: ET_EXEC ret != eval_with_host");
        Some(live_ret)
    } else {
        None
    };
    (out, ret_val)
}

#[test]
fn law1_bls12_381_unpack_tcb_elf_live_exec_and_z3_qfbv() {
    let src = "pub fn bls12_381_unpack_compressed_g1(bytes: &[u8; 48], out: &mut [u8; 48]) -> u8 {
        for k in 0..48usize {
            out[k] = bytes[k];
        }
        out[0] = out[0] & 31u8;
        (bytes[0] >> 5u8) & 7u8
    }";
    let f = parse_norm("bls12_381_unpack", src);
    let (opt, lf, obj) = compile_tcb_and_elf("bls12_381_unpack", &f);
    assert!(!lf.has_theta, "expected straight-line codegen");
    assert!(
        obj.code_bytes.windows(3).any(|w| w == VZEROUPPER),
        "expected vzeroupper for 32B ymm copy"
    );
    let xmm_ld_pos = obj
        .code_bytes
        .windows(4)
        .position(|w| w == VEX3_VMOVDQU_XMM_LD)
        .expect("expected 16B xmm tail load for 48B copy");
    let xmm_st_pos = obj
        .code_bytes
        .windows(4)
        .position(|w| w == VEX3_VMOVDQU_XMM_ST)
        .expect("expected 16B xmm tail store for 48B copy");
    assert!(xmm_ld_pos < xmm_st_pos);
    let klen = obj.witness.layout.code_len.min(obj.code_bytes.len());
    let exec_code = &obj.code_bytes[..klen];
    assert!(
        obj.witness.layout.const_pool_len >= 32,
        "expected trailing 32B const_pool for SimdConstMask, got {}",
        obj.witness.layout.const_pool_len
    );
    assert!(
        has_vex_rip_mask_opc(&exec_code[..xmm_st_pos], 0xDB),
        "expected vpand ymm0, ymm0, [rip+mask32] before 16B xmm tail store"
    );
    assert!(
        !exec_code.windows(2).any(|w| w == [0x88, 0x0E]),
        "expected 0 scalar mov [rsi], cl stores"
    );
    assert!(
        !exec_code
            .windows(3)
            .any(|w| w == [0xC5, 0xF9, 0x7E] || w == [0xC4, 0xE1, 0x79]),
        "expected 0 vmovd GPR<-XMM transfers"
    );

    let f_unrolled = build_unrolled_bls12_381();
    prove_bv_equiv_bounded("bls12_381_ir", &opt.optimized.func, &f_unrolled, 64);
    assert_qfbv_unsat_and_flip_sat("bls12_381_unpack", &f_unrolled, &obj);

    let mut s1 = 0x6666_7777_8888_9999u64;
    let mut s2 = 0xAAAA_BBBB_CCCC_DDDDu64;
    let b1 = fill_prng(&mut s1, 48);
    let b2 = fill_prng(&mut s2, 48);
    assert!(b1.iter().any(|&x| x != 0) && b2.iter().any(|&x| x != 0));
    let (o1, r1) = eval_and_exec_parity("bls_s1", &f, &lf, &[b1.clone(), vec![0u8; 48]], &[], 1);
    let (o2, r2) = eval_and_exec_parity("bls_s2", &f, &lf, &[b2.clone(), vec![0u8; 48]], &[], 1);
    assert_ne!(o1, o2, "SplitMix64 counterfactual s1 == s2");
    assert!(o1.iter().any(|&x| x != 0), "output bytes must be non-zero");
    assert_eq!(r1, Some(i64::from(b1[0] >> 5)));
    assert_eq!(r2, Some(i64::from(b2[0] >> 5)));
    assert_eq!(o1[0], b1[0] & 0x1F);
}

#[test]
fn law2_dryoc_clamp_hash_tcb_elf_live_exec_and_z3_qfbv() {
    let src = "pub fn dryoc_clamp_hash(hash: &mut [u8; 64], scalar: &mut [u8; 32]) {
        for k in 0..32usize {
            scalar[k] = hash[k];
        }
        for k in 0..64usize {
            hash[k] = 0u8;
        }
        scalar[0] = scalar[0] & 248u8;
        scalar[31] = (scalar[31] & 127u8) | 64u8;
    }";
    let f = parse_norm("dryoc_clamp_hash", src);
    let (opt, lf, obj) = compile_tcb_and_elf("dryoc_clamp_hash", &f);
    assert!(!lf.has_theta, "expected straight-line codegen");
    assert!(
        obj.code_bytes.windows(3).any(|w| w == VZEROUPPER),
        "expected vzeroupper for 32B ymm copy/zeroize"
    );
    let klen = obj.witness.layout.code_len.min(obj.code_bytes.len());
    let exec_code = &obj.code_bytes[..klen];
    let vpxor_pos = exec_code
        .windows(4)
        .position(|w| w == [0xC5, 0xFD, 0xEF, 0xC0])
        .expect("expected vpxor ymm0 zeroize");
    assert!(
        obj.witness.layout.const_pool_len >= 64,
        "expected trailing >=64B const_pool for vpand+vpor masks, got {}",
        obj.witness.layout.const_pool_len
    );
    assert!(
        has_vex_rip_mask_opc(&exec_code[..vpxor_pos], 0xDB)
            && has_vex_rip_mask_opc(&exec_code[..vpxor_pos], 0xEB),
        "expected pre-store vpand (0xDB) + vpor (0xEB) [rip+mask32] before hash zeroize"
    );
    assert!(
        !exec_code[..vpxor_pos]
            .windows(2)
            .any(|w| w == [0x88, 0x0E] || w == [0x88, 0x4E]),
        "expected 0 post-store scalar clamp stores before hash zeroize"
    );

    let f_unrolled = build_unrolled_dryoc();
    prove_bv_equiv_bounded("dryoc_ir", &opt.optimized.func, &f_unrolled, 64);
    assert_qfbv_unsat_and_flip_sat("dryoc_clamp_hash", &f_unrolled, &obj);

    let mut s1 = 0x1111_2222_3333_4444u64;
    let mut s2 = 0x9999_AAAA_BBBB_CCCCu64;
    let h1 = fill_prng(&mut s1, 64);
    let h2 = fill_prng(&mut s2, 64);
    assert!(h1.iter().any(|&x| x != 0) && h2.iter().any(|&x| x != 0));
    let (zh1, _) = eval_and_exec_parity("dryoc_h1", &f, &lf, &[h1.clone(), vec![0u8; 32]], &[], 0);
    assert!(zh1.iter().all(|&b| b == 0), "hash must be zeroized");
    let (sc1, _) = eval_and_exec_parity("dryoc_sc1", &f, &lf, &[h1, vec![0u8; 32]], &[], 1);
    let (sc2, _) = eval_and_exec_parity("dryoc_sc2", &f, &lf, &[h2, vec![0u8; 32]], &[], 1);
    assert_ne!(sc1, sc2, "SplitMix64 counterfactual s1 == s2");
    assert!(sc1.iter().any(|&x| x != 0), "scalar must be non-zero");
    assert_eq!(sc1[0] & 7, 0);
    assert_eq!(sc1[31] & 0xC0, 0x40);
}

#[test]
fn law3_u8_gprs_elision_and_negative_knockouts() {
    let clamp_src = "pub fn edge_clamps(src: &[u8; 32], dst: &mut [u8; 32]) -> u8 {
        for k in 0..32usize {
            dst[k] = src[k];
        }
        dst[0] = dst[0] & 248u8;
        dst[1] = (dst[1] & 127u8) | 64u8;
        dst[2] = dst[2] & 31u8;
        (src[3] >> 5u8) & 7u8
    }";
    let f_ok = parse_norm("edge_clamps", clamp_src);
    let (opt_ok, lf_ok, obj_ok) = compile_tcb_and_elf("edge_clamps", &f_ok);
    assert_qfbv_unsat_and_flip_sat("edge_clamps", &opt_ok.optimized.func, &obj_ok);
    for &b in &[0x00u8, 0x1F, 0x20, 0x40, 0x7F, 0x80, 0xBF, 0xE0, 0xFF] {
        let mut inp = vec![b; 32];
        inp[0] = b;
        inp[1] = b ^ 0x55;
        inp[2] = b;
        inp[3] = b;
        eval_and_exec_parity(
            &format!("edge_{b:02x}"),
            &f_ok,
            &lf_ok,
            &[inp, vec![0u8; 32]],
            &[],
            1,
        );
    }

    // Negative knockout A: Or(Imm(0x80)) must NOT elide movzbl.
    let or80_src = "pub fn or_high_bit_u8(src: &[u8; 32], dst: &mut [u8; 32]) -> u8 {
        for k in 0..32usize {
            dst[k] = src[k];
        }
        (dst[0] | 128u8) >> 1u8
    }";
    let f_or80 = parse_norm("or_high_bit_u8", or80_src);
    let (opt_or80, lf_or80, obj_or80) = compile_tcb_and_elf("or_high_bit_u8", &f_or80);
    assert_qfbv_unsat_and_flip_sat("or_high_bit_u8", &opt_or80.optimized.func, &obj_or80);
    let movzbl_count = obj_or80
        .code_bytes
        .windows(2)
        .filter(|w| *w == [0x0F, 0xB6])
        .count();
    assert!(
        movzbl_count >= 2,
        "Or(Imm(0x80)) must preserve movzbl (found {movzbl_count})"
    );
    for &b in &[0x00u8, 0x01, 0x7F, 0x80, 0xFF] {
        let mut inp = vec![0u8; 32];
        inp[0] = b;
        let (_, ret) = eval_and_exec_parity(
            &format!("or80_{b:02x}"),
            &f_or80,
            &lf_or80,
            &[inp, vec![0u8; 32]],
            &[],
            1,
        );
        assert_eq!(ret, Some(i64::from((b | 0x80) >> 1)));
    }

    // Negative knockout B: un-proven high-bit scalar input (`x: u64` cast to `u8`)
    // must NOT elide u8 masking/movzbl on `((x as u8) >> 5u8)`.
    let unproven_src = "pub fn unproven_hi_u8(x: u64, src: &[u8; 32], dst: &mut [u8; 32]) -> u8 {
        for k in 0..32usize {
            dst[k] = src[k];
        }
        ((x as u8) >> 5u8) ^ (dst[0] & 31u8)
    }";
    let f_unp = parse_norm("unproven_hi_u8", unproven_src);
    let (opt_unp, lf_unp, obj_unp) = compile_tcb_and_elf("unproven_hi_u8", &f_unp);
    assert_qfbv_unsat_and_flip_sat("unproven_hi_u8", &opt_unp.optimized.func, &obj_unp);
    for &x in &[0x0000_00E0i64, 0x01E0, -1i64, 0x1234_5678_9ABC_DFE0] {
        let inp = vec![0xAAu8; 32];
        let (_, ret) = eval_and_exec_parity(
            &format!("unproven_{x:#x}"),
            &f_unp,
            &lf_unp,
            &[inp, vec![0u8; 32]],
            &[x],
            1,
        );
        let expected = (((x as u8) >> 5) ^ (0xAAu8 & 31)) as i64;
        assert_eq!(ret, Some(expected));
    }
}

#[test]
fn law4_const_mask_tcb_negative_knockouts() {
    let src = "pub fn bls12_381_unpack_compressed_g1(bytes: &[u8; 48], out: &mut [u8; 48]) -> u8 {
        for k in 0..48usize {
            out[k] = bytes[k];
        }
        out[0] = out[0] & 31u8;
        (bytes[0] >> 5u8) & 7u8
    }";
    let f = parse_norm("bls12_381_knockout", src);
    let (opt, _, obj) = compile_tcb_and_elf("bls12_381_knockout", &f);
    let src_mod = RvsdgModule::single(f);
    let opt_mod = RvsdgModule::single(opt.optimized.func);

    // Knockout A: ungrounded non-neutral mask byte in both witness and ELF const_pool.
    let mut bad_ungrounded = obj.witness.clone();
    let mut patched_witness = false;
    for blk in &mut bad_ungrounded.blocks {
        for ins in &mut blk.instrs {
            if let MachineOp::SimdConstMask { mask, .. } = &mut ins.op {
                mask[1] = 0xFE;
                patched_witness = true;
            }
        }
    }
    assert!(patched_witness, "expected SimdConstMask in witness");
    let pool_end = bad_ungrounded.layout.code_offset
        + bad_ungrounded.layout.code_len
        + bad_ungrounded.layout.const_pool_len;
    bad_ungrounded.bytes[pool_end - 32 + 1] = 0xFE;
    assert!(
        verify_all(
            &src_mod,
            &opt_mod,
            &opt.pre_fixpoint.witness,
            &opt.trace,
            &bad_ungrounded,
        )
        .is_err(),
        "TCB must reject ungrounded SimdConstMask byte fail-closed"
    );

    // Knockout B: witness-only mask byte mismatch against ELF const_pool.
    let mut bad_mismatch = obj.witness.clone();
    for blk in &mut bad_mismatch.blocks {
        for ins in &mut blk.instrs {
            if let MachineOp::SimdConstMask { mask, .. } = &mut ins.op {
                mask[0] = 0x1E;
            }
        }
    }
    assert!(
        verify_all(
            &src_mod,
            &opt_mod,
            &opt.pre_fixpoint.witness,
            &opt.trace,
            &bad_mismatch,
        )
        .is_err(),
        "TCB must reject witness/binary SimdConstMask mismatch fail-closed"
    );

    // Knockout C: non-0xCC uncovered const_pool alignment padding byte.
    let mut bad_pad = obj.witness.clone();
    let pad_off = bad_pad.layout.code_offset + bad_pad.layout.code_len;
    assert!(
        bad_pad.layout.const_pool_len > 32 && bad_pad.bytes[pad_off] == 0xCC,
        "expected uncovered 0xCC padding before aligned 32B pool entry"
    );
    bad_pad.bytes[pad_off] = 0x90;
    assert!(
        verify_all(
            &src_mod,
            &opt_mod,
            &opt.pre_fixpoint.witness,
            &opt.trace,
            &bad_pad,
        )
        .is_err(),
        "TCB must reject non-0xCC uncovered const_pool padding fail-closed"
    );
}
