//! Wave `v0.4.5` Lane `O_2A` (`v045_f32_scalar_laws`):
//! Live `ET_EXEC` IEEE-754 bit-exactness, `QF_FP` translation validation,
//! FMA-contraction distinguishing triples, `f32` edge matrix, flat `Size2D`
//! `XMM0` return, `f64` fail-closed rejection, and `crc32fast::combine`
//! (`len2 == 0`, `mut` params, zero-trip `while`, `u64::leading_zeros`).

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
use zero::fe::parse_rust_module;
use zero::ir::{ArchProfile, Function, Op, RvsdgModule, ZeroStubOracle};
use zero::opt::{VerifiedOptResult, prove_and_optimize};
use zero::tcb::verify_all;
use zero::tv::smt2_fp::verify_ir_fp_against_bytes;
use zero::tv::{TvError, TvVerdict, verify_emitted_kernel_bytes};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;

const LERP_SRC: &str = r#"
pub fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + t * (b - a)
}
"#;

const ORIGIN_RESOLVE_SRC: &str = r#"
pub fn origin_resolve(is_percent: u32, val: f32, length: f32) -> f32 {
    if is_percent != 0u32 {
        length * (val / 100.0f32)
    } else {
        val
    }
}
"#;

const ORIGIN_DIV_SRC: &str = r#"
pub fn origin_div(val: f32, denom: f32) -> f32 {
    val / denom
}
"#;

const SUB_SELF_SRC: &str = r#"
pub fn sub_self(a: f32) -> f32 {
    a - a
}
"#;

const ABS_NEG_SRC: &str = r#"
pub fn abs_neg_f32(a: f32, take_abs: u32) -> f32 {
    if take_abs != 0u32 {
        a.abs()
    } else {
        -a
    }
}
"#;

const ABS_ONLY_SRC: &str = r#"
pub fn abs_f32(a: f32) -> f32 {
    a.abs()
}
"#;

const NEG_ONLY_SRC: &str = r#"
pub fn neg_f32(a: f32) -> f32 {
    -a
}
"#;

const FMA_ONLY_SRC: &str = r#"
pub fn fma_f32(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}
"#;

const SELECT_BOOL_UNIT_F32_SRC: &str = r#"
pub fn select_bool_unit_f32(flag: u32) -> f32 {
    if flag != 0u32 {
        1.0f32
    } else {
        0.0f32
    }
}
"#;

const SELECT_ZERO_OR_X_F32_SRC: &str = r#"
pub fn select_zero_or_x_f32(flag: u32, x: f32) -> f32 {
    if flag != 0u32 {
        0.0f32
    } else {
        x
    }
}
"#;

const SELECT_X_OR_ZERO_F32_SRC: &str = r#"
pub fn select_x_or_zero_f32(flag: u32, x: f32) -> f32 {
    if flag != 0u32 {
        x
    } else {
        0.0f32
    }
}
"#;

const OVERFLOW_OFFSET_W1_SRC: &str = r#"
pub fn freya_overflow_offset_w1(overflow: f32, origin: f32) -> f32 {
    if overflow > 0.0f32 {
        -overflow.min(origin)
    } else {
        0.0f32
    }
}
"#;

const NOT_CAST_U64_W3_SRC: &str = r#"
pub fn not_cast_u64_w3(x: u32) -> u64 {
    !x as u64
}
"#;

const F32_CMP_KILLSWITCH_SRC: &str = r#"
pub fn f32_cmp_killswitch(a: f32, b: f32) -> u32 {
    let gt = if a > b { 1u32 } else { 0u32 };
    let eq = if a == b { 2u32 } else { 0u32 };
    gt | eq
}
"#;

const SIZE2D_RET_SRC: &str = r#"
#[repr(C)]
struct Size2D {
    width: f32,
    height: f32,
}

pub fn scale_size2d(w: f32, h: f32, s: f32) -> Size2D {
    Size2D {
        width: w * s,
        height: h + s,
    }
}
"#;

const CRC32_COMBINE_SRC: &str = r#"
const POLY: u32 = 0xedb88320u32;

pub fn crc32_combine(x2n_table: &[u32; 32], mut crc1: u32, crc2: u32, len2: u64) -> u32 {
    if len2 == 0u64 {
        return crc1;
    }
    let mut p = crc1;
    let n = 64u32 - len2.leading_zeros();
    let mut i = 0u32;
    while i < n {
        if ((len2 >> i) & 1u64) != 0u64 {
            let idx = (i & 31u32) as usize;
            let a = x2n_table[idx];
            let mut b = p;
            let mut res = 0u32;
            let mut k = 0u32;
            while k < 32u32 {
                let bit = (a >> (31u32 - k)) & 1u32;
                let mask = 0u32.wrapping_sub(bit);
                res = res ^ (b & mask);
                let lsb = b & 1u32;
                let lmask = 0u32.wrapping_sub(lsb);
                b = (b >> 1u32) ^ (lmask & POLY);
                k = k + 1u32;
            }
            p = res;
        }
        i = i + 1u32;
    }
    p ^ crc2
}
"#;

const CRC32_LEADING_ZEROS_SUBKERNEL_SRC: &str = r#"
pub fn crc32_leading_zeros_subkernel(
    x2n_table: &[u32; 32],
    crc1: u32,
    crc2: u32,
    len2: u64,
) -> u32 {
    if len2 == 0u64 {
        return crc1;
    }
    let mut p = crc1;
    let n = 64u32 - len2.leading_zeros();
    let bound = if n < 4u32 { n } else { 4u32 };
    let mut i = 0u32;
    while i < bound {
        if ((len2 >> i) & 1u64) != 0u64 {
            let idx = (i & 3u32) as usize;
            p = p ^ x2n_table[idx];
        }
        i = i + 1u32;
    }
    p ^ crc2
}
"#;

const X2N_TABLE: [u32; 32] = [
    0x0080_0000,
    0x0000_8000,
    0xedb8_8320,
    0xb1e6_b092,
    0xa06a_2517,
    0xed62_7dae,
    0x88d1_4467,
    0xd7bb_fe6a,
    0xec44_7f11,
    0x8e7e_a170,
    0x6427_800e,
    0x4d47_bae0,
    0x09fe_548f,
    0x8385_2d0f,
    0x3036_2f1a,
    0x7b5a_9cc3,
    0x31fe_c169,
    0x9fec_022a,
    0x6c8d_edc4,
    0x15d6_874d,
    0x5fde_7a4e,
    0xbad9_0e37,
    0x2e4e_5eef,
    0x4eab_a214,
    0xa8a4_72c0,
    0x429a_969e,
    0x148d_302a,
    0xc40b_a6d0,
    0xc4e2_2c3c,
    0x4000_0000,
    0x2000_0000,
    0x0800_0000,
];

fn compile_tcb(
    tag: &str,
    src: &str,
) -> (Function, VerifiedOptResult, LoweredFunction, CompiledX86) {
    let m = parse_rust_module(src).unwrap_or_else(|e| panic!("{tag} parse: {e:?}"));
    let f = m.functions[m.entry].clone();
    let opt = prove_and_optimize(&f, PROF).unwrap_or_else(|e| panic!("{tag} opt: {e:?}"));
    assert!(opt.reg_map.stack_slots.is_empty(), "{tag}: 0 spills");
    assert_eq!(
        opt.optimized
            .func
            .nodes
            .iter()
            .filter(|n| matches!(n.op, Op::HostEffect { .. }))
            .count(),
        0,
        "{tag}: 0 host effects"
    );
    let lf = select_function(
        &opt.optimized.func,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        PROF,
    )
    .unwrap_or_else(|e| panic!("{tag} select: {e:?}"));
    let obj = compile_x86_64_object(&lf).unwrap_or_else(|e| panic!("{tag} obj: {e:?}"));
    verify_elf64_object(&obj.elf_bytes).unwrap_or_else(|e| panic!("{tag} elf obj: {e:?}"));
    verify_all(
        &RvsdgModule::single(f.clone()),
        &RvsdgModule::single(opt.optimized.func.clone()),
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &obj.witness,
    )
    .unwrap_or_else(|e| panic!("{tag} verify_all: {e:?}"));
    (f, opt, lf, obj)
}

fn verify_qf_fp_and_flip(tag: &str, f: &Function, obj: &CompiledX86) {
    let verdict = verify_ir_fp_against_bytes(f, &obj.code_bytes, 20_000)
        .unwrap_or_else(|e| panic!("{tag} QF_FP: {e:?}"));
    assert_eq!(verdict, TvVerdict::ProvenEquivalent, "{tag}: QF_FP UNSAT");

    let mut flipped_sat = false;
    for pos in (0..obj.code_bytes.len()).rev() {
        for mask in [0x01u8, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80] {
            let mut bad = obj.code_bytes.clone();
            bad[pos] ^= mask;
            if let Ok(TvVerdict::Counterexample(m)) = verify_ir_fp_against_bytes(f, &bad, 20_000) {
                assert!(!m.is_empty());
                flipped_sat = true;
                break;
            }
        }
        if flipped_sat {
            break;
        }
    }
    assert!(
        flipped_sat,
        "{tag}: expected 1-bit flip to trigger QF_FP SAT"
    );
}

fn exec_scalar_f32(tag: &str, lf: &LoweredFunction, args: &[i64]) -> f32 {
    let exe = compile_x86_64_exec(
        lf,
        &ExecSpec {
            buf_inputs: Vec::new(),
            scalar_args: args.to_vec(),
            primary_out_buf: None,
            ..ExecSpec::default()
        },
    )
    .unwrap_or_else(|e| panic!("{tag} exec: {e:?}"));
    let out = run_live_elf_exec(tag, &exe.elf_bytes);
    assert!(out.len() >= 8, "{tag}: expected >= 8 stdout bytes");
    f32::from_le_bytes(out[0..4].try_into().unwrap())
}

fn rand_f32(seed: &mut u64) -> f32 {
    let v = (splitmix64(seed) & 0xFFFF) as i32 - 32768;
    (v as f32) * 0.03125f32
}

#[test]
fn law1_lerp_f32_zero_ulp_fma_contraction_guard_edge_matrix_and_qf_fp() {
    let (_, opt, lf, obj) = compile_tcb("lerp_f32", LERP_SRC);
    verify_qf_fp_and_flip("lerp_f32", &opt.optimized.func, &obj);

    // Self-proving FMA-contraction distinguishing triples:
    // Verify a + t * (b - a) != t.mul_add(b - a, a) in bit pattern, and live ET_EXEC matches 2-rounding!
    let mut s1 = 0x1234_5678_9ABC_DEF0u64;
    let mut s2 = 0xF0ED_CBA9_8765_4321u64;
    let mut triples = Vec::new();
    for _ in 0..50_000 {
        let a = f32::from_bits((splitmix64(&mut s1) as u32 & 0x00FF_FFFF) | 0x3F80_0000);
        let b = f32::from_bits((splitmix64(&mut s1) as u32 & 0x00FF_FFFF) | 0x4000_0000);
        let t = f32::from_bits((splitmix64(&mut s1) as u32 & 0x00FF_FFFF) | 0x3E80_0000);
        let two_rnd = a + t * (b - a);
        let fma_rnd = t.mul_add(b - a, a);
        if two_rnd.to_bits() != fma_rnd.to_bits() {
            triples.push((a, b, t));
            if triples.len() == 6 {
                break;
            }
        }
    }
    assert_eq!(triples.len(), 6, "must find 6 FMA-distinguishing triples");
    for (i, &(a, b, t)) in triples.iter().enumerate() {
        let two_rnd = a + t * (b - a);
        let fma_rnd = t.mul_add(b - a, a);
        assert_ne!(two_rnd.to_bits(), fma_rnd.to_bits());
        let live = exec_scalar_f32(
            "lerp_fma_triple",
            &lf,
            &[
                i64::from(a.to_bits()),
                i64::from(b.to_bits()),
                i64::from(t.to_bits()),
            ],
        );
        assert_eq!(live.to_bits(), two_rnd.to_bits(), "triple {i} contracted!");
        assert_ne!(live.to_bits(), fma_rnd.to_bits(), "triple {i} matched FMA!");
    }

    // SplitMix64 counterfactual s1 != s2
    let run_seq = |seed: &mut u64| -> Vec<u32> {
        (0..16)
            .map(|_| {
                let a = rand_f32(seed);
                let b = rand_f32(seed);
                let t = rand_f32(seed);
                let live = exec_scalar_f32(
                    "lerp_rand",
                    &lf,
                    &[
                        i64::from(a.to_bits()),
                        i64::from(b.to_bits()),
                        i64::from(t.to_bits()),
                    ],
                );
                let ref_v = a + t * (b - a);
                assert_eq!(live.to_bits(), ref_v.to_bits());
                live.to_bits()
            })
            .collect()
    };
    let r1 = run_seq(&mut s1);
    let r2 = run_seq(&mut s2);
    assert_ne!(r1, r2, "lerp_f32 SplitMix64 counterfactual s1 == s2");

    // Full IEEE-754 edge matrix: +0.0, -0.0, +Inf, -Inf, qNaN, payload NaN, subnormal
    let edges = [
        0.0f32,
        -0.0f32,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7FC0_0000),
        f32::from_bits(0x7FC0_1234),
        f32::from_bits(1),
        1.5f32,
    ];
    for &a in &edges {
        for &b in &[0.0f32, -0.0f32, f32::from_bits(1), 2.5f32] {
            for &t in &[0.0f32, -0.0f32, 0.5f32, f32::INFINITY] {
                let ref_v = a + t * (b - a);
                let live = exec_scalar_f32(
                    "lerp_edge",
                    &lf,
                    &[
                        i64::from(a.to_bits()),
                        i64::from(b.to_bits()),
                        i64::from(t.to_bits()),
                    ],
                );
                assert_eq!(
                    live.to_bits(),
                    ref_v.to_bits(),
                    "edge mismatch a={:#x} b={:#x} t={:#x}",
                    a.to_bits(),
                    b.to_bits(),
                    t.to_bits()
                );
            }
        }
    }
}

#[test]
fn law2_scalar_ops_vdivss_sub_self_abs_neg_fma_size2d_f64_reject() {
    // 1. vdivss: OriginValue::resolve + QF_FP origin_div
    let (_, _, res_lf, _) = compile_tcb("origin_resolve", ORIGIN_RESOLVE_SRC);
    for (pct, val, len) in [
        (1u32, 50.0f32, 240.0f32),
        (1, 33.3f32, 99.0f32),
        (0, 12.5f32, 240.0f32),
    ] {
        let ref_v = if pct != 0 {
            len * (val / 100.0f32)
        } else {
            val
        };
        let live = exec_scalar_f32(
            "origin_resolve",
            &res_lf,
            &[
                i64::from(pct),
                i64::from(val.to_bits()),
                i64::from(len.to_bits()),
            ],
        );
        assert_eq!(live.to_bits(), ref_v.to_bits());
    }
    let (_, div_opt, div_lf, div_obj) = compile_tcb("origin_div", ORIGIN_DIV_SRC);
    verify_qf_fp_and_flip("origin_div", &div_opt.optimized.func, &div_obj);
    for (v, d) in [
        (1.0f32, 3.0f32),
        (-7.0f32, 0.0f32),
        (1.0f32, -0.0f32),
        (0.0f32, 0.0f32),
    ] {
        let live = exec_scalar_f32(
            "origin_div",
            &div_lf,
            &[i64::from(v.to_bits()), i64::from(d.to_bits())],
        );
        let ref_v = std::hint::black_box(v) / std::hint::black_box(d);
        assert_eq!(live.to_bits(), ref_v.to_bits());
    }

    // 2. Sub(a, a) on {qNaN, payload NaN, +Inf, -Inf, +0.0, -0.0}
    let (_, sub_opt, sub_lf, sub_obj) = compile_tcb("sub_self", SUB_SELF_SRC);
    verify_qf_fp_and_flip("sub_self", &sub_opt.optimized.func, &sub_obj);
    for a in [
        f32::from_bits(0x7FC0_0000),
        f32::from_bits(0x7FC0_1234),
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0f32,
        -0.0f32,
    ] {
        let live = exec_scalar_f32("sub_self", &sub_lf, &[i64::from(a.to_bits())]);
        let ref_v = std::hint::black_box(a) - std::hint::black_box(a);
        assert_eq!(
            live.to_bits(),
            ref_v.to_bits(),
            "sub_self bits={:#x}",
            a.to_bits()
        );
    }

    // 3. f32::abs and -x bit parity + QF_FP
    let (_, abs_opt, abs_lf, abs_obj) = compile_tcb("abs_f32", ABS_ONLY_SRC);
    verify_qf_fp_and_flip("abs_f32", &abs_opt.optimized.func, &abs_obj);
    let (_, neg_opt, neg_lf, neg_obj) = compile_tcb("neg_f32", NEG_ONLY_SRC);
    verify_qf_fp_and_flip("neg_f32", &neg_opt.optimized.func, &neg_obj);
    let (_, _, branch_abs_neg_lf, _) = compile_tcb("abs_neg_f32", ABS_NEG_SRC);
    for x in [
        0.0f32,
        -0.0f32,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7FC0_0000),
        f32::from_bits(0x7FC0_1234),
        -3.5f32,
        3.5f32,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
    ] {
        let la = exec_scalar_f32("abs", &abs_lf, &[i64::from(x.to_bits())]);
        let ln = exec_scalar_f32("neg", &neg_lf, &[i64::from(x.to_bits())]);
        let ba = exec_scalar_f32(
            "branch_abs",
            &branch_abs_neg_lf,
            &[i64::from(x.to_bits()), 1],
        );
        let bn = exec_scalar_f32(
            "branch_neg",
            &branch_abs_neg_lf,
            &[i64::from(x.to_bits()), 0],
        );
        assert_eq!(la.to_bits(), x.abs().to_bits());
        assert_eq!(ba.to_bits(), x.abs().to_bits());
        assert_eq!(ln.to_bits(), (-x).to_bits());
        assert_eq!(bn.to_bits(), (-x).to_bits());
    }

    // 4. Explicit mul_add (vfmadd231ss l=0) + QF_FP + distinguishing triple
    let (_, fma_opt, fma_lf, fma_obj) = compile_tcb("fma_f32", FMA_ONLY_SRC);
    verify_qf_fp_and_flip("fma_f32", &fma_opt.optimized.func, &fma_obj);
    let (fa, fb, fc) = (1.000_000_1f32, 1.000_000_2f32, -1.0f32);
    assert_ne!(fa.mul_add(fb, fc).to_bits(), (fa * fb + fc).to_bits());
    let live_fma = exec_scalar_f32(
        "fma_f32",
        &fma_lf,
        &[
            i64::from(fa.to_bits()),
            i64::from(fb.to_bits()),
            i64::from(fc.to_bits()),
        ],
    );
    assert_eq!(live_fma.to_bits(), fa.mul_add(fb, fc).to_bits());

    // 5. 2-f32 flat struct return (Size2D SysV XMM0 packed low 64 bits)
    let (_, _, s2d_lf, _) = compile_tcb("scale_size2d", SIZE2D_RET_SRC);
    let mut s = 0x55AA_1234_9876_0001u64;
    let mut prev = None;
    for _ in 0..4 {
        let (w, h, sc) = (rand_f32(&mut s), rand_f32(&mut s), rand_f32(&mut s));
        let exe = compile_x86_64_exec(
            &s2d_lf,
            &ExecSpec {
                buf_inputs: Vec::new(),
                scalar_args: vec![
                    i64::from(w.to_bits()),
                    i64::from(h.to_bits()),
                    i64::from(sc.to_bits()),
                ],
                primary_out_buf: None,
                ..ExecSpec::default()
            },
        )
        .expect("size2d exec");
        let out = run_live_elf_exec("scale_size2d", &exe.elf_bytes);
        assert_eq!(out.len(), 16);
        let got_w = f32::from_le_bytes(out[0..4].try_into().unwrap());
        let got_h = f32::from_le_bytes(out[8..12].try_into().unwrap());
        assert_eq!(got_w.to_bits(), (w * sc).to_bits());
        assert_eq!(got_h.to_bits(), (h + sc).to_bits());
        let cur = (got_w.to_bits(), got_h.to_bits());
        if let Some(p) = prev {
            assert_ne!(p, cur);
        }
        prev = Some(cur);
    }

    // 6. f64 fail-closed rejection
    let f64_res = parse_rust_module("pub fn bad_f64(x: f64) -> f64 { x + 1.0f64 }");
    assert!(f64_res.is_err(), "f64 must fail closed");
}

#[test]
fn law4_f32_select_equivalence_class_bool_unit_and_zero_arm_parity() {
    let (_, _, unit_lf, _) = compile_tcb("select_bool_unit_f32", SELECT_BOOL_UNIT_F32_SRC);
    for flag in [0u32, 1, 2, 0xFFFF_FFFF] {
        let ref_v = if flag != 0 { 1.0f32 } else { 0.0f32 };
        let live = exec_scalar_f32("select_bool_unit_f32", &unit_lf, &[i64::from(flag)]);
        assert_eq!(live.to_bits(), ref_v.to_bits(), "unit flag={flag:#x}");
    }
    let mut s1 = 0x1357_9BDF_2468_ACE0u64;
    let mut s2 = 0xFDB9_7531_ECA8_6420u64;
    let run_unit_seq = |seed: &mut u64| -> Vec<u32> {
        (0..16)
            .map(|_| {
                let flag = (splitmix64(seed) & 1) as u32;
                let ref_v = if flag != 0 { 1.0f32 } else { 0.0f32 };
                let live = exec_scalar_f32("select_bool_unit_rand", &unit_lf, &[i64::from(flag)]);
                assert_eq!(live.to_bits(), ref_v.to_bits());
                live.to_bits()
            })
            .collect()
    };
    let u1 = run_unit_seq(&mut s1);
    let u2 = run_unit_seq(&mut s2);
    assert_ne!(u1, u2, "select_bool_unit_f32 SplitMix64 s1 == s2");

    let (_, _, zx_lf, _) = compile_tcb("select_zero_or_x_f32", SELECT_ZERO_OR_X_F32_SRC);
    let (_, _, xz_lf, _) = compile_tcb("select_x_or_zero_f32", SELECT_X_OR_ZERO_F32_SRC);
    let edge_vals = [
        0.0f32,
        -0.0f32,
        1.0f32,
        -3.5f32,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7FC0_0000),
        f32::from_bits(0x7FC0_1234),
        f32::from_bits(1),
    ];
    for &x in &edge_vals {
        for flag in [0u32, 1, 0x8000_0001] {
            let ref_zx = if flag != 0 { 0.0f32 } else { x };
            let live_zx = exec_scalar_f32(
                "select_zero_or_x_edge",
                &zx_lf,
                &[i64::from(flag), i64::from(x.to_bits())],
            );
            assert_eq!(
                live_zx.to_bits(),
                ref_zx.to_bits(),
                "zero_or_x flag={flag:#x} x={:#x}",
                x.to_bits()
            );

            let ref_xz = if flag != 0 { x } else { 0.0f32 };
            let live_xz = exec_scalar_f32(
                "select_x_or_zero_edge",
                &xz_lf,
                &[i64::from(flag), i64::from(x.to_bits())],
            );
            assert_eq!(
                live_xz.to_bits(),
                ref_xz.to_bits(),
                "x_or_zero flag={flag:#x} x={:#x}",
                x.to_bits()
            );
        }
    }
    let run_zero_arm_seq = |seed: &mut u64| -> Vec<u32> {
        (0..16)
            .map(|_| {
                let flag = (splitmix64(seed) & 1) as u32;
                let x = rand_f32(seed);
                let live_zx = exec_scalar_f32(
                    "select_zero_or_x_rand",
                    &zx_lf,
                    &[i64::from(flag), i64::from(x.to_bits())],
                );
                let live_xz = exec_scalar_f32(
                    "select_x_or_zero_rand",
                    &xz_lf,
                    &[i64::from(flag), i64::from(x.to_bits())],
                );
                assert_eq!(
                    live_zx.to_bits(),
                    (if flag != 0 { 0.0f32 } else { x }).to_bits()
                );
                assert_eq!(
                    live_xz.to_bits(),
                    (if flag != 0 { x } else { 0.0f32 }).to_bits()
                );
                live_zx.to_bits() ^ live_xz.to_bits()
            })
            .collect()
    };
    let z1 = run_zero_arm_seq(&mut s1);
    let z2 = run_zero_arm_seq(&mut s2);
    assert_ne!(z1, z2, "select zero-arm SplitMix64 s1 == s2");

    // Precedence W1: -overflow.min(origin) == -(overflow.min(origin))
    let (_, _, w1_lf, _) = compile_tcb("freya_overflow_offset_w1", OVERFLOW_OFFSET_W1_SRC);
    for (ov, orig) in [
        (5.0f32, 2.0f32),
        (1.0f32, 4.0f32),
        (-2.0f32, 3.0f32),
        (0.0f32, 1.0f32),
    ] {
        let ref_w1 = if ov > 0.0f32 { -(ov.min(orig)) } else { 0.0f32 };
        let live_w1 = exec_scalar_f32(
            "freya_overflow_offset_w1",
            &w1_lf,
            &[i64::from(ov.to_bits()), i64::from(orig.to_bits())],
        );
        assert_eq!(
            live_w1.to_bits(),
            ref_w1.to_bits(),
            "w1 ov={ov} orig={orig}"
        );
    }
    let w1_dist = exec_scalar_f32(
        "freya_overflow_offset_w1_dist",
        &w1_lf,
        &[i64::from(5.0f32.to_bits()), i64::from(2.0f32.to_bits())],
    );
    assert_ne!(w1_dist.to_bits(), ((-5.0f32).min(2.0f32)).to_bits());

    // Precedence W3: !x as u64 == (!x) as u64 (not !(x as u64))
    let (_, _, w3_lf, _) = compile_tcb("not_cast_u64_w3", NOT_CAST_U64_W3_SRC);
    for x in [0u32, 1u32, 0x1234_5678u32, u32::MAX] {
        let exe = compile_x86_64_exec(
            &w3_lf,
            &ExecSpec {
                buf_inputs: Vec::new(),
                scalar_args: vec![i64::from(x)],
                primary_out_buf: None,
                ..ExecSpec::default()
            },
        )
        .expect("w3 exec");
        let out = run_live_elf_exec("not_cast_u64_w3", &exe.elf_bytes);
        let got = u64::from_le_bytes(out[0..8].try_into().unwrap());
        assert_eq!(got, u64::from(!x), "w3 x={x:#x}");
        assert_ne!(got, !u64::from(x), "w3 misparsed as !(x as u64)");
    }

    // #2821 RVSDG host-interpreter IEEE-754 falsification kill-switch (Div, Neg, Cmp):
    // -1.0f32 > 0.0f32 == false, -0.0f32 == 0.0f32 == true, NaN == NaN == false,
    // Neg(-0.0f32) == +0.0f32 (0x0000_0000), Neg(+0.0f32) == -0.0f32 (0x8000_0000),
    // 1.0f32 / 0.0f32 == +Inf, 0.0f32 / 0.0f32 == NaN.
    let (cmp_fn, _, _, _) = compile_tcb("f32_cmp_killswitch", F32_CMP_KILLSWITCH_SRC);
    let eval_cmp = |a: f32, b: f32| -> u32 {
        let mut oracle = ZeroStubOracle;
        let mut bufs: Vec<Vec<i64>> = Vec::new();
        let ret = cmp_fn
            .eval_with_host(
                &[i64::from(a.to_bits()), i64::from(b.to_bits())],
                &mut bufs,
                &mut oracle,
            )
            .expect("cmp_fn eval_with_host");
        ret[0] as u32
    };
    assert_eq!(eval_cmp(-1.0f32, 0.0f32), 0);
    assert_eq!(eval_cmp(-0.0f32, 0.0f32), 2);
    assert_eq!(eval_cmp(f32::NAN, f32::NAN), 0);
    assert_eq!(eval_cmp(2.5f32, -1.0f32), 1);

    let (neg_fn, _, _, _) = compile_tcb("neg_f32_host", NEG_ONLY_SRC);
    let mut oracle = ZeroStubOracle;
    let mut bufs: Vec<Vec<i64>> = Vec::new();
    let neg_pos0 = neg_fn
        .eval_with_host(&[i64::from(0.0f32.to_bits())], &mut bufs, &mut oracle)
        .expect("neg +0.0")[0] as u32;
    assert_eq!(neg_pos0, (-0.0f32).to_bits());
    let neg_neg0 = neg_fn
        .eval_with_host(&[i64::from((-0.0f32).to_bits())], &mut bufs, &mut oracle)
        .expect("neg -0.0")[0] as u32;
    assert_eq!(neg_neg0, 0.0f32.to_bits());

    let (div_fn, _, _, _) = compile_tcb("div_f32_host", ORIGIN_DIV_SRC);
    let div_inf = div_fn
        .eval_with_host(
            &[i64::from(1.0f32.to_bits()), i64::from(0.0f32.to_bits())],
            &mut bufs,
            &mut oracle,
        )
        .expect("1.0 / 0.0")[0] as u32;
    assert_eq!(div_inf, f32::INFINITY.to_bits());
    let div_nan = div_fn
        .eval_with_host(
            &[i64::from(0.0f32.to_bits()), i64::from(0.0f32.to_bits())],
            &mut bufs,
            &mut oracle,
        )
        .expect("0.0 / 0.0")[0] as u32;
    assert!(f32::from_bits(div_nan).is_nan());
}

fn ref_crc32_combine(crc1: u32, crc2: u32, len2: u64) -> u32 {
    if len2 == 0 {
        return crc1;
    }
    let mut p = crc1;
    let n = 64 - len2.leading_zeros();
    for i in 0..n {
        if ((len2 >> i) & 1) != 0 {
            let mut b = p;
            let a = X2N_TABLE[(i & 31) as usize];
            let mut res = 0u32;
            for k in 0..32 {
                let bit = (a >> (31 - k)) & 1;
                let mask = 0u32.wrapping_sub(bit);
                res ^= b & mask;
                let lsb = b & 1;
                let lmask = 0u32.wrapping_sub(lsb);
                b = (b >> 1) ^ (lmask & 0xedb8_8320);
            }
            p = res;
        }
    }
    p ^ crc2
}

#[test]
fn law3_crc32fast_combine_len2_zero_and_u64_leading_zeros_soundness() {
    let (_, sub_opt, sub_lf, sub_obj) = compile_tcb(
        "crc32_leading_zeros_subkernel",
        CRC32_LEADING_ZEROS_SUBKERNEL_SRC,
    );
    let sub_tv = verify_emitted_kernel_bytes(
        &sub_opt.optimized.func,
        &sub_obj.witness,
        &sub_obj.code_bytes,
        None,
        20_000,
    )
    .expect("crc32_leading_zeros_subkernel QF_BV");
    assert_eq!(sub_tv.verdict, TvVerdict::ProvenEquivalent);

    let x2n_bytes: Vec<u8> = X2N_TABLE.iter().flat_map(|v| v.to_le_bytes()).collect();
    let sub_exe = compile_x86_64_exec(
        &sub_lf,
        &ExecSpec {
            buf_inputs: vec![x2n_bytes.clone()],
            scalar_args: vec![i64::from(0x1234_5678u32), i64::from(0x9ABC_DEF0u32), 0],
            primary_out_buf: None,
            ..ExecSpec::default()
        },
    )
    .expect("subkernel zero exec");
    let sub_out = run_live_elf_exec("crc32_sub_zero", &sub_exe.elf_bytes);
    assert_eq!(
        u32::from_le_bytes(sub_out[0..4].try_into().unwrap()),
        0x1234_5678
    );

    let (f, opt, lf, obj) = compile_tcb("crc32_combine", CRC32_COMBINE_SRC);
    // Full 64x32 nested loop exceeds DEFAULT_BYTE_MAX_UNROLL (32) and must fail closed.
    let tv_full = verify_emitted_kernel_bytes(
        &opt.optimized.func,
        &obj.witness,
        &obj.code_bytes,
        None,
        20_000,
    );
    assert!(
        matches!(tv_full, Err(TvError::UnsupportedIr(_))),
        "expected fail-closed bounded-unroll UnsupportedIr, got {tv_full:?}"
    );
    let x2n_host: Vec<i64> = X2N_TABLE.iter().map(|&v| i64::from(v)).collect();

    let run_one = |crc1: u32, crc2: u32, len2: u64| -> u32 {
        let mut hbufs = vec![x2n_host.clone()];
        let mut oracle = ZeroStubOracle;
        let hret = f
            .eval_with_host(
                &[i64::from(crc1), i64::from(crc2), len2 as i64],
                &mut hbufs,
                &mut oracle,
            )
            .expect("crc32 eval_with_host");
        let exe = compile_x86_64_exec(
            &lf,
            &ExecSpec {
                buf_inputs: vec![x2n_bytes.clone()],
                scalar_args: vec![i64::from(crc1), i64::from(crc2), len2 as i64],
                primary_out_buf: None,
                ..ExecSpec::default()
            },
        )
        .expect("crc32 exec");
        let out = run_live_elf_exec("crc32_combine", &exe.elf_bytes);
        let live = u32::from_le_bytes(out[0..4].try_into().unwrap());
        let expected = ref_crc32_combine(crc1, crc2, len2);
        assert_eq!(live, hret[0] as u32, "live != host len2={len2}");
        assert_eq!(live, expected, "live != ref len2={len2}");
        live
    };

    // Critical zero-trip early return: combine(crc1, crc2, 0) == crc1
    assert_eq!(run_one(0x1234_5678, 0x9ABC_DEF0, 0), 0x1234_5678);
    assert_eq!(run_one(0xDEAD_BEEF, 0xCAFE_BABE, 0), 0xDEAD_BEEF);

    let mut s1 = 0xC3C3_2222_1111_0001u64;
    let mut s2 = 0x9E37_79B9_7F4A_7C15u64;
    for len2 in [1u64, 7, 64, 1024, 0x1_0000_0005] {
        let c1a = splitmix64(&mut s1) as u32;
        let c2a = splitmix64(&mut s1) as u32;
        let c1b = splitmix64(&mut s2) as u32;
        let c2b = splitmix64(&mut s2) as u32;
        assert_ne!(run_one(c1a, c2a, len2), run_one(c1b, c2b, len2));
    }
}
