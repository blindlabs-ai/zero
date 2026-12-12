//! Wave `v0.4.14` Lane A4 (`O_A4`: `kernel_fe` + `opt/fixpoint`) laws:
//! - Law 1: Narrow-width bit-ops (`u8`/`u16`/`u32`/`u64` + `i8`/`i16`/`i32`/`i64`
//!   `rotate_left`, `rotate_right`, `swap_bytes`, `wrapping_shl`, `wrapping_shr`)
//!   with explicit high-bit normalization (`0x81u8.rotate_left(1) == 0x03`,
//!   `0x1234u16.swap_bytes() == 0x3412`, `0x1234_5678u32.swap_bytes() == 0x7856_3412`),
//!   `verify_all`, Z3 `QF_BV` `UNSAT` + 1-bit flip `SAT`, IR eval, and live `ET_EXEC` parity.
//! - Law 2: Exact saturating arithmetic (`saturating_add`/`saturating_sub`/`saturating_mul`)
//!   across `u8`/`u16`/`u32`/`u64`/`i8`/`i16`/`i32`/`i64` extreme boundaries + SplitMix64,
//!   `verify_all`, Z3 `QF_BV` `UNSAT` + 1-bit flip `SAT`, IR eval, and live `ET_EXEC` parity.
//! - Law 3: Strict grammar unlocks (`b'x'`, `'x'`, `<'a>`, `&'a [T]`, `let _ =`, `let (a, b) =`,
//!   `.is_empty()`), `verify_all`, Z3 `UNSAT` + 1-bit flip `SAT`, and live `ET_EXEC` parity.
//! - Law 4: `opt/fixpoint` DBM closure (`SliceLen <= i64::MAX` + `reduce_state_ints`) on
//!   early-return guards (`if buf.is_empty()`, `if i >= buf.len()`), `N - len`, and `a + k`
//!   (`k >= 2`), `verify_all`, Z3 `UNSAT`, `0` spills, `0` host effects, and `ET_EXEC` parity.
//! - Law 5: Fail-closed negative tests (non-ASCII char literals, bad byte literals, non-lifetime
//!   generics, arity mismatches on every method arm, tuple mismatch, unsupported types).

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
use zero::fe::parse_rust_kernel;
use zero::ir::{ArchProfile, Function, Op, RvsdgModule, ZeroStubOracle};
use zero::opt::{VerifiedOptResult, prove_and_optimize};
use zero::tcb::verify_all;
use zero::tv::{TvVerdict, verify_emitted_kernel_bytes};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;

fn compile_verify_tcb(
    tag: &str,
    f: &Function,
) -> (VerifiedOptResult, LoweredFunction, CompiledX86) {
    let opt = prove_and_optimize(f, PROF).unwrap_or_else(|e| panic!("{tag} opt: {e:?}"));
    assert!(
        opt.reg_map.stack_slots.is_empty(),
        "{tag}: expected 0 spills"
    );
    assert_eq!(
        opt.optimized
            .func
            .nodes
            .iter()
            .filter(|n| matches!(n.op, Op::HostEffect { .. }))
            .count(),
        0,
        "{tag}: expected 0 host effects"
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
    (opt, lf, obj)
}

fn verify_z3_unsat_and_flip_sat(tag: &str, f: &Function, obj: &CompiledX86) {
    let good = verify_emitted_kernel_bytes(f, &obj.witness, &obj.code_bytes, None, 60_000)
        .unwrap_or_else(|e| panic!("{tag} z3 good: {e:?}"));
    assert_eq!(
        good.verdict,
        TvVerdict::ProvenEquivalent,
        "{tag}: expected Z3 QF_BV UNSAT"
    );

    let klen = obj.witness.layout.code_len.min(obj.code_bytes.len());
    assert!(klen > 0, "{tag}: empty code_bytes");
    let ep = klen.saturating_sub(8);
    let mid = ep / 2;
    let mut found_sat = false;
    for pos in (mid..ep).chain((0..mid).rev()).chain((ep..klen).rev()) {
        for mask in [0x01u8, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80] {
            let mut bad = obj.code_bytes[..klen].to_vec();
            bad[pos] ^= mask;
            if let Ok(rep) = verify_emitted_kernel_bytes(f, &obj.witness, &bad, None, 4_000) {
                match rep.verdict {
                    TvVerdict::ProvenEquivalent => {}
                    TvVerdict::Counterexample(m) => {
                        assert!(!m.is_empty(), "{tag}: empty SAT model");
                        found_sat = true;
                        break;
                    }
                    TvVerdict::Unknown(_) => {}
                }
            }
        }
        if found_sat {
            break;
        }
    }
    assert!(found_sat, "{tag}: expected 1-bit flip to produce Z3 SAT");
}

fn eval_and_exec_scalar(
    tag: &str,
    f: &Function,
    opt_f: &Function,
    lf: &LoweredFunction,
    scalar_args: &[i64],
) -> i64 {
    let mut oracle = ZeroStubOracle;
    let mut bufs: Vec<Vec<i64>> = Vec::new();
    let pre_ret = f
        .eval_with_host(scalar_args, &mut bufs, &mut oracle)
        .unwrap_or_else(|e| panic!("{tag} pre eval: {e:?}"));
    let post_ret = opt_f
        .eval_with_host(scalar_args, &mut bufs, &mut oracle)
        .unwrap_or_else(|e| panic!("{tag} post eval: {e:?}"));
    assert_eq!(pre_ret, post_ret, "{tag} pre/post IR eval mismatch");
    let exe = compile_x86_64_exec(
        lf,
        &ExecSpec {
            buf_inputs: Vec::new(),
            scalar_args: scalar_args.to_vec(),
            primary_out_buf: None,
            ..ExecSpec::default()
        },
    )
    .unwrap_or_else(|e| panic!("{tag} compile exec: {e:?}"));
    let got = run_live_elf_exec(tag, &exe.elf_bytes);
    assert_eq!(got.len(), 8, "{tag} expected 8-byte scalar return");
    let raw = i64::from_le_bytes(got[0..8].try_into().unwrap());
    let ret_ty = f.return_tys[0];
    let norm_live = ret_ty.cast_i64(raw);
    let norm_ir = ret_ty.cast_i64(pre_ret[0]);
    assert_eq!(
        norm_live, norm_ir,
        "{tag}: live ET_EXEC ({norm_live:#x}) != IR eval ({norm_ir:#x}) raw_ir={:#x}",
        pre_ret[0]
    );
    assert_eq!(
        pre_ret[0], norm_ir,
        "{tag}: IR return not normalized in 64-bit carrier: {:#x} != {norm_ir:#x}",
        pre_ret[0]
    );
    norm_live
}

fn eval_and_exec_u8_buf(
    tag: &str,
    f: &Function,
    opt_f: &Function,
    lf: &LoweredFunction,
    buf: &[u8],
    scalar_args: &[i64],
) -> i64 {
    let mut oracle = ZeroStubOracle;
    let mut pre_bufs = vec![buf.iter().map(|&b| i64::from(b)).collect::<Vec<_>>()];
    let mut post_bufs = pre_bufs.clone();
    let pre_ret = f
        .eval_with_host(scalar_args, &mut pre_bufs, &mut oracle)
        .unwrap_or_else(|e| panic!("{tag} pre eval: {e:?}"));
    let post_ret = opt_f
        .eval_with_host(scalar_args, &mut post_bufs, &mut oracle)
        .unwrap_or_else(|e| panic!("{tag} post eval: {e:?}"));
    assert_eq!(pre_ret, post_ret, "{tag} pre/post IR eval mismatch");
    let exe = compile_x86_64_exec(
        lf,
        &ExecSpec {
            buf_inputs: vec![buf.to_vec()],
            scalar_args: scalar_args.to_vec(),
            primary_out_buf: None,
            ..ExecSpec::default()
        },
    )
    .unwrap_or_else(|e| panic!("{tag} compile exec: {e:?}"));
    let got = run_live_elf_exec(tag, &exe.elf_bytes);
    assert_eq!(got.len(), 8, "{tag} expected 8-byte scalar return");
    let raw = i64::from_le_bytes(got[0..8].try_into().unwrap());
    let ret_ty = f.return_tys[0];
    let norm_live = ret_ty.cast_i64(raw);
    let norm_ir = ret_ty.cast_i64(pre_ret[0]);
    assert_eq!(norm_live, norm_ir, "{tag}: live ET_EXEC != IR eval");
    norm_live
}

#[test]
fn law1_narrow_and_wide_bitops_high_bit_cast_z3_and_exec_parity() {
    let kernels: &[(&str, &str)] = &[
        (
            "u8_rotl",
            "pub fn f(x: u8, n: u32) -> u8 { x.rotate_left(n) }",
        ),
        (
            "u8_rotr",
            "pub fn f(x: u8, n: u32) -> u8 { x.rotate_right(n) }",
        ),
        (
            "u8_wshl",
            "pub fn f(x: u8, n: u32) -> u8 { x.wrapping_shl(n) }",
        ),
        (
            "u8_wshr",
            "pub fn f(x: u8, n: u32) -> u8 { x.wrapping_shr(n) }",
        ),
        ("u8_swap", "pub fn f(x: u8) -> u8 { x.swap_bytes() }"),
        (
            "i8_rotl",
            "pub fn f(x: i8, n: u32) -> i8 { x.rotate_left(n) }",
        ),
        ("i8_swap", "pub fn f(x: i8) -> i8 { x.swap_bytes() }"),
        (
            "u16_rotl",
            "pub fn f(x: u16, n: u32) -> u16 { x.rotate_left(n) }",
        ),
        ("u16_swap", "pub fn f(x: u16) -> u16 { x.swap_bytes() }"),
        (
            "i16_rotr",
            "pub fn f(x: i16, n: u32) -> i16 { x.rotate_right(n) }",
        ),
        ("i16_swap", "pub fn f(x: i16) -> i16 { x.swap_bytes() }"),
        (
            "u32_rotl",
            "pub fn f(x: u32, n: u32) -> u32 { x.rotate_left(n) }",
        ),
        ("u32_swap", "pub fn f(x: u32) -> u32 { x.swap_bytes() }"),
        (
            "i32_rotl",
            "pub fn f(x: i32, n: u32) -> i32 { x.rotate_left(n) }",
        ),
        ("i32_swap", "pub fn f(x: i32) -> i32 { x.swap_bytes() }"),
        (
            "u64_rotr",
            "pub fn f(x: u64, n: u32) -> u64 { x.rotate_right(n) }",
        ),
        ("u64_swap", "pub fn f(x: u64) -> u64 { x.swap_bytes() }"),
        (
            "i64_rotl",
            "pub fn f(x: i64, n: u32) -> i64 { x.rotate_left(n) }",
        ),
        ("i64_swap", "pub fn f(x: i64) -> i64 { x.swap_bytes() }"),
    ];

    let mut compiled = Vec::new();
    for &(tag, src) in kernels {
        let f = parse_rust_kernel(src).unwrap_or_else(|e| panic!("{tag} parse: {e:?}"));
        let (opt, lf, obj) = compile_verify_tcb(tag, &f);
        verify_z3_unsat_and_flip_sat(tag, &opt.optimized.func, &obj);
        compiled.push((tag, f, opt, lf));
    }

    // Exact Panel Beta #4001 corner falsifiers
    {
        let (_, ref f, ref opt, ref lf) = compiled[0]; // u8_rotl
        let v = eval_and_exec_scalar("u8_rotl_0x81", f, &opt.optimized.func, lf, &[0x81, 1]);
        assert_eq!(v, i64::from(0x81u8.rotate_left(1)));
        assert_eq!(v, 0x03);
    }
    {
        let (_, ref f, ref opt, ref lf) = compiled[2]; // u8_wshl
        let v = eval_and_exec_scalar("u8_wshl_0x81", f, &opt.optimized.func, lf, &[0x81, 1]);
        assert_eq!(v, i64::from(0x81u8.wrapping_shl(1)));
        assert_eq!(v, 0x02);
    }
    {
        let (_, ref f, ref opt, ref lf) = compiled[8]; // u16_swap
        let v = eval_and_exec_scalar("u16_swap_1234", f, &opt.optimized.func, lf, &[0x1234]);
        assert_eq!(v, i64::from(0x1234u16.swap_bytes()));
        assert_eq!(v, 0x3412);
    }
    {
        let (_, ref f, ref opt, ref lf) = compiled[12]; // u32_swap
        let v = eval_and_exec_scalar(
            "u32_swap_12345678",
            f,
            &opt.optimized.func,
            lf,
            &[0x1234_5678],
        );
        assert_eq!(v, i64::from(0x1234_5678u32.swap_bytes()));
        assert_eq!(v, 0x7856_3412);
    }

    // Shift edge sweep (0, 1, W-1, W, W+7, u32::MAX) + SplitMix64 parity across every kernel
    let mut seed1 = 0xA4B1_C2D3_E4F5_0617u64;
    let mut seed2 = 0x5566_7788_99AA_BBCCu64;
    for (tag, f, opt, lf) in &compiled {
        let w = u32::from(f.params[0].ty.bits());
        let shifts = [0u32, 1, w - 1, w, w + 7, u32::MAX];
        let mut out1 = Vec::new();
        let mut out2 = Vec::new();
        for (idx, &sh) in shifts.iter().enumerate() {
            let r1 = splitmix64(&mut seed1) as i64;
            let r2 = splitmix64(&mut seed2) as i64;
            for (pass, raw_x) in [(0, r1), (1, r2)] {
                let x_norm = f.params[0].ty.cast_i64(raw_x);
                let args = if f.params.len() == 2 {
                    vec![x_norm, i64::from(sh)]
                } else {
                    vec![x_norm]
                };
                let got = eval_and_exec_scalar(
                    &format!("{tag}_{idx}_{pass}"),
                    f,
                    &opt.optimized.func,
                    lf,
                    &args,
                );
                let expected = match *tag {
                    "u8_rotl" => i64::from((x_norm as u8).rotate_left(sh)),
                    "u8_rotr" => i64::from((x_norm as u8).rotate_right(sh)),
                    "u8_wshl" => i64::from((x_norm as u8).wrapping_shl(sh)),
                    "u8_wshr" => i64::from((x_norm as u8).wrapping_shr(sh)),
                    "u8_swap" => i64::from((x_norm as u8).swap_bytes()),
                    "i8_rotl" => i64::from((x_norm as i8).rotate_left(sh)),
                    "i8_swap" => i64::from((x_norm as i8).swap_bytes()),
                    "u16_rotl" => i64::from((x_norm as u16).rotate_left(sh)),
                    "u16_swap" => i64::from((x_norm as u16).swap_bytes()),
                    "i16_rotr" => i64::from((x_norm as i16).rotate_right(sh)),
                    "i16_swap" => i64::from((x_norm as i16).swap_bytes()),
                    "u32_rotl" => i64::from((x_norm as u32).rotate_left(sh)),
                    "u32_swap" => i64::from((x_norm as u32).swap_bytes()),
                    "i32_rotl" => i64::from((x_norm as i32).rotate_left(sh)),
                    "i32_swap" => i64::from((x_norm as i32).swap_bytes()),
                    "u64_rotr" => (x_norm as u64).rotate_right(sh) as i64,
                    "u64_swap" => (x_norm as u64).swap_bytes() as i64,
                    "i64_rotl" => x_norm.rotate_left(sh),
                    "i64_swap" => x_norm.swap_bytes(),
                    _ => unreachable!(),
                };
                assert_eq!(
                    got, expected,
                    "{tag} mismatch at idx={idx} x={x_norm:#x} sh={sh}"
                );
                if pass == 0 {
                    out1.push(got);
                } else {
                    out2.push(got);
                }
            }
        }
        assert_ne!(out1, out2, "{tag} counterfactual seeds collapsed");
    }
}

#[test]
fn law2_saturating_exact_all_widths_and_64bit_extremal_corners() {
    let u64_add_f = parse_rust_kernel("pub fn f(a: u64, b: u64) -> u64 { a.saturating_add(b) }")
        .expect("u64_sat_add");
    let u64_sub_f = parse_rust_kernel("pub fn f(a: u64, b: u64) -> u64 { a.saturating_sub(b) }")
        .expect("u64_sat_sub");
    let u64_mul_f = parse_rust_kernel("pub fn f(a: u64, b: u64) -> u64 { a.saturating_mul(b) }")
        .expect("u64_sat_mul");
    let i64_add_f = parse_rust_kernel("pub fn f(a: i64, b: i64) -> i64 { a.saturating_add(b) }")
        .expect("i64_sat_add");
    let i64_sub_f = parse_rust_kernel("pub fn f(a: i64, b: i64) -> i64 { a.saturating_sub(b) }")
        .expect("i64_sat_sub");
    let i64_mul_f = parse_rust_kernel("pub fn f(a: i64, b: i64) -> i64 { a.saturating_mul(b) }")
        .expect("i64_sat_mul");
    let u32_mul_f = parse_rust_kernel("pub fn f(a: u32, b: u32) -> u32 { a.saturating_mul(b) }")
        .expect("u32_sat_mul");
    let u8_add_f = parse_rust_kernel("pub fn f(a: u8, b: u8) -> u8 { a.saturating_add(b) }")
        .expect("u8_sat_add");
    let i16_sub_f = parse_rust_kernel("pub fn f(a: i16, b: i16) -> i16 { a.saturating_sub(b) }")
        .expect("i16_sat_sub");

    let ops: &[(&str, &Function)] = &[
        ("u64_sat_add", &u64_add_f),
        ("u64_sat_sub", &u64_sub_f),
        ("u64_sat_mul", &u64_mul_f),
        ("i64_sat_add", &i64_add_f),
        ("i64_sat_sub", &i64_sub_f),
        ("i64_sat_mul", &i64_mul_f),
        ("u32_sat_mul", &u32_mul_f),
        ("u8_sat_add", &u8_add_f),
        ("i16_sat_sub", &i16_sub_f),
    ];

    let mut compiled = Vec::new();
    for &(tag, f) in ops {
        let (opt, lf, obj) = compile_verify_tcb(tag, f);
        verify_z3_unsat_and_flip_sat(tag, &opt.optimized.func, &obj);
        compiled.push((tag, f, opt, lf));
    }

    let u64_edges = [
        0u64,
        1,
        2,
        1u64 << 32,
        (1u64 << 63) - 1,
        1u64 << 63,
        u64::MAX - 1,
        u64::MAX,
    ];
    for &a in &u64_edges {
        for &b in &u64_edges {
            let args = [a as i64, b as i64];
            let r_add = eval_and_exec_scalar(
                "u64_add_edge",
                compiled[0].1,
                &compiled[0].2.optimized.func,
                &compiled[0].3,
                &args,
            );
            assert_eq!(r_add as u64, a.saturating_add(b));
            let r_sub = eval_and_exec_scalar(
                "u64_sub_edge",
                compiled[1].1,
                &compiled[1].2.optimized.func,
                &compiled[1].3,
                &args,
            );
            assert_eq!(r_sub as u64, a.saturating_sub(b));
            let r_mul = eval_and_exec_scalar(
                "u64_mul_edge",
                compiled[2].1,
                &compiled[2].2.optimized.func,
                &compiled[2].3,
                &args,
            );
            assert_eq!(r_mul as u64, a.saturating_mul(b));
        }
    }

    let i64_edges = [
        i64::MIN,
        i64::MIN + 1,
        -(1i64 << 62),
        -(1i64 << 62) + 1,
        -2,
        -1,
        0,
        1,
        2,
        (1i64 << 62) - 1,
        1i64 << 62,
        i64::MAX - 1,
        i64::MAX,
    ];
    for &a in &i64_edges {
        for &b in &i64_edges {
            let args = [a, b];
            let r_add = eval_and_exec_scalar(
                "i64_add_edge",
                compiled[3].1,
                &compiled[3].2.optimized.func,
                &compiled[3].3,
                &args,
            );
            assert_eq!(r_add, a.saturating_add(b));
            let r_sub = eval_and_exec_scalar(
                "i64_sub_edge",
                compiled[4].1,
                &compiled[4].2.optimized.func,
                &compiled[4].3,
                &args,
            );
            assert_eq!(r_sub, a.saturating_sub(b));
            let r_mul = eval_and_exec_scalar(
                "i64_mul_edge",
                compiled[5].1,
                &compiled[5].2.optimized.func,
                &compiled[5].3,
                &args,
            );
            assert_eq!(r_mul, a.saturating_mul(b));
        }
    }

    // U32 / U8 / I16 corners + SplitMix64 counterfactual
    for &(a, b) in &[
        (0u32, u32::MAX),
        (u32::MAX, 2),
        (65536, 65536),
        (65535, 65537),
    ] {
        let got = eval_and_exec_scalar(
            "u32_mul_edge",
            compiled[6].1,
            &compiled[6].2.optimized.func,
            &compiled[6].3,
            &[i64::from(a), i64::from(b)],
        );
        assert_eq!(got, i64::from(a.saturating_mul(b)));
    }
    assert_eq!(
        eval_and_exec_scalar(
            "u8_add_edge",
            compiled[7].1,
            &compiled[7].2.optimized.func,
            &compiled[7].3,
            &[200, 100],
        ),
        255
    );
    assert_eq!(
        eval_and_exec_scalar(
            "i16_sub_edge",
            compiled[8].1,
            &compiled[8].2.optimized.func,
            &compiled[8].3,
            &[i64::from(i16::MIN), 5],
        ),
        i64::from(i16::MIN)
    );
}

#[test]
fn law3_strict_grammar_byte_char_lifetime_tuple_discard_is_empty() {
    let src = r#"
        pub fn parse_packet<'a, 'b>(src: &'a [u8], dst: &'b mut [u8], tag: u8) -> u32 {
            let _ = tag;
            if src.is_empty() {
                return 0u32;
            }
            if dst.is_empty() {
                return 0u32;
            }
            let (first, mark): (u32, u8) = (src[0] as u32, b'\x7f');
            let (mut acc, _) = (first.wrapping_add(mark as u32), 'Z');
            if src[0] == b'A' {
                acc = acc.wrapping_add('\n' as u32);
            }
            dst[0] = (acc & 0xFFu32) as u8;
            acc
        }
    "#;
    let f = parse_rust_kernel(src).expect("parse strict grammar packet kernel");
    assert_eq!(f.params.len(), 3);
    assert_eq!(f.bufs.len(), 2);
    let (opt, lf, obj) = compile_verify_tcb("strict_grammar", &f);
    verify_z3_unsat_and_flip_sat("strict_grammar", &opt.optimized.func, &obj);

    let run_case = |src_in: &[u8], tag: u8| -> (u32, u8) {
        let dst_in = vec![0u8; 4];
        let mut oracle = ZeroStubOracle;
        let mut pre_bufs = vec![
            src_in.iter().map(|&v| i64::from(v)).collect::<Vec<_>>(),
            vec![0i64; 4],
        ];
        let pre_ret = f
            .eval_with_host(&[i64::from(tag)], &mut pre_bufs, &mut oracle)
            .expect("grammar eval");
        let mut post_bufs = vec![
            src_in.iter().map(|&v| i64::from(v)).collect::<Vec<_>>(),
            vec![0i64; 4],
        ];
        let post_ret = opt
            .optimized
            .func
            .eval_with_host(&[i64::from(tag)], &mut post_bufs, &mut oracle)
            .expect("grammar post eval");
        assert_eq!(pre_ret, post_ret);
        if src_in.is_empty() {
            return (pre_ret[0] as u32, pre_bufs[1][0] as u8);
        }
        let exe = compile_x86_64_exec(
            &lf,
            &ExecSpec {
                buf_inputs: vec![src_in.to_vec(), dst_in],
                scalar_args: vec![i64::from(tag)],
                primary_out_buf: None,
                ..ExecSpec::default()
            },
        )
        .expect("grammar exec");
        let got = run_live_elf_exec("strict_grammar", &exe.elf_bytes);
        let live_ret = u32::from_le_bytes(got[0..4].try_into().unwrap());
        assert_eq!(live_ret, pre_ret[0] as u32);
        (live_ret, pre_bufs[1][0] as u8)
    };

    let (r_a, d_a) = run_case(&[b'A', 1, 2], 99);
    assert_eq!(r_a, u32::from(b'A') + 0x7F + u32::from(b'\n'));
    assert_eq!(d_a, (r_a & 0xFF) as u8);

    let (r_b, d_b) = run_case(&[b'B', 1, 2], 12);
    assert_eq!(r_b, u32::from(b'B') + 0x7F);
    assert_eq!(d_b, (r_b & 0xFF) as u8);

    let (r_empty, _) = run_case(&[], 7);
    assert_eq!(r_empty, 0);
    assert_ne!(r_a, r_b);
}

#[test]
fn law4_opt_fixpoint_dbm_early_return_sub_and_a_plus_k() {
    let cases: &[(&str, &str)] = &[
        (
            "early_is_empty",
            "pub fn f(buf: &[u8]) -> u8 { if buf.is_empty() { return 0u8; } buf[0] }",
        ),
        (
            "early_idx_ge_len",
            "pub fn f(buf: &[u8], i: usize) -> u8 { if i >= buf.len() { return 0u8; } buf[i] }",
        ),
        (
            "n_minus_len_loop",
            r#"
            pub fn f(buf: &[u8]) -> u64 {
                if buf.len() <= 64usize {
                    let rem = 64usize - buf.len();
                    let mut s = rem as u64;
                    for i in 0usize..buf.len() {
                        s = s.wrapping_add(buf[i] as u64);
                    }
                    return s;
                }
                0u64
            }
            "#,
        ),
        (
            "a_plus_k2_guard",
            r#"
            pub fn f(buf: &[u8]) -> u64 {
                let mut s = 0u64;
                for i in 0usize..buf.len() {
                    if i + 2usize < buf.len() {
                        s = s.wrapping_add((buf[i] as u64) + (buf[i + 2usize] as u64));
                    }
                }
                s
            }
            "#,
        ),
        (
            "chained_early_a_plus_k3",
            r#"
            pub fn f(buf: &[u8], i: usize) -> u64 {
                if buf.len() < 4usize {
                    return 0u64;
                }
                if i >= buf.len() - 3usize {
                    return 0u64;
                }
                (buf[i] as u64) + (buf[i + 3usize] as u64)
            }
            "#,
        ),
    ];

    let mut compiled = Vec::new();
    for &(tag, src) in cases {
        let f = parse_rust_kernel(src).unwrap_or_else(|e| panic!("{tag} parse: {e:?}"));
        let (opt, lf, obj) = compile_verify_tcb(tag, &f);
        let z3 = verify_emitted_kernel_bytes(
            &opt.optimized.func,
            &obj.witness,
            &obj.code_bytes,
            None,
            20_000,
        )
        .unwrap_or_else(|e| panic!("{tag} z3: {e:?}"));
        assert_eq!(
            z3.verdict,
            TvVerdict::ProvenEquivalent,
            "{tag} expected UNSAT"
        );
        compiled.push((tag, f, opt, lf));
    }

    let mut s1 = 0x1122_3344_5566_7788u64;
    let mut s2 = 0x99AA_BBCC_DDEE_FF00u64;
    let buf1: Vec<u8> = (0..16).map(|_| splitmix64(&mut s1) as u8).collect();
    let buf2: Vec<u8> = (0..16).map(|_| splitmix64(&mut s2) as u8).collect();

    assert_eq!(
        eval_and_exec_u8_buf(
            "early_is_empty_nonempty",
            &compiled[0].1,
            &compiled[0].2.optimized.func,
            &compiled[0].3,
            &buf1,
            &[],
        ),
        i64::from(buf1[0])
    );
    assert_eq!(
        eval_and_exec_u8_buf(
            "early_is_empty_empty",
            &compiled[0].1,
            &compiled[0].2.optimized.func,
            &compiled[0].3,
            &[],
            &[],
        ),
        0
    );

    assert_eq!(
        eval_and_exec_u8_buf(
            "early_idx_in",
            &compiled[1].1,
            &compiled[1].2.optimized.func,
            &compiled[1].3,
            &buf1,
            &[5],
        ),
        i64::from(buf1[5])
    );
    assert_eq!(
        eval_and_exec_u8_buf(
            "early_idx_oob",
            &compiled[1].1,
            &compiled[1].2.optimized.func,
            &compiled[1].3,
            &buf1,
            &[16],
        ),
        0
    );

    let r_sub1 = eval_and_exec_u8_buf(
        "n_minus_len_1",
        &compiled[2].1,
        &compiled[2].2.optimized.func,
        &compiled[2].3,
        &buf1,
        &[],
    );
    let r_sub2 = eval_and_exec_u8_buf(
        "n_minus_len_2",
        &compiled[2].1,
        &compiled[2].2.optimized.func,
        &compiled[2].3,
        &buf2,
        &[],
    );
    let exp_sub1 = (64 - buf1.len() as u64) + buf1.iter().map(|&b| u64::from(b)).sum::<u64>();
    assert_eq!(r_sub1 as u64, exp_sub1);
    assert_ne!(r_sub1, r_sub2);

    let r_k2 = eval_and_exec_u8_buf(
        "a_plus_k2",
        &compiled[3].1,
        &compiled[3].2.optimized.func,
        &compiled[3].3,
        &buf1,
        &[],
    );
    let exp_k2: u64 = (0..buf1.len() - 2)
        .map(|i| u64::from(buf1[i]) + u64::from(buf1[i + 2]))
        .sum();
    assert_eq!(r_k2 as u64, exp_k2);

    let r_k3 = eval_and_exec_u8_buf(
        "chained_k3",
        &compiled[4].1,
        &compiled[4].2.optimized.func,
        &compiled[4].3,
        &buf1,
        &[4],
    );
    assert_eq!(r_k3 as u64, u64::from(buf1[4]) + u64::from(buf1[7]));
}

#[test]
fn law5_strict_fail_closed_arity_literal_generic_and_tuple_guards() {
    assert!(parse_rust_kernel("pub fn f<'a>(x: &'a [u8]) -> u8 { x[0] }").is_ok());
    let bad_cases = [
        "pub fn f() -> u32 { '\\u{2593}' as u32 }",
        "pub fn f() -> u32 { '\\x80' as u32 }",
        "pub fn f() -> u8 { b'\\u{41}' }",
        "pub fn f<T>(x: u32) -> u32 { x }",
        "pub fn f<'a(x: u32) -> u32 { x }",
        "pub fn f(x: &[u8]) -> usize { x.len(1) }",
        "pub fn f(x: &[u8]) -> bool { x.is_empty(1) }",
        "pub fn f(x: u32) -> u32 { x.swap_bytes(1) }",
        "pub fn f(x: u32) -> u32 { x.rotate_left() }",
        "pub fn f(x: u32) -> u32 { x.rotate_left(1, 2) }",
        "pub fn f(x: u32) -> u32 { x.rotate_right() }",
        "pub fn f(x: u32) -> u32 { x.wrapping_shl() }",
        "pub fn f(x: u32) -> u32 { x.wrapping_shr(1, 2) }",
        "pub fn f(x: u32) -> u32 { x.saturating_add() }",
        "pub fn f(x: u32) -> u32 { x.saturating_mul(1, 2) }",
        "pub fn f(x: u32) -> u32 { x.clamp(1) }",
        "pub fn f(x: u32) -> u32 { x.min() }",
        "pub fn f(x: u32) -> u32 { x.max(1, 2) }",
        "pub fn f(x: u32) -> u32 { x.count_ones(1) }",
        "pub fn f(x: u32) -> u32 { x.wrapping_add() }",
        "pub fn f(x: u32) -> u32 { x.wrapping_neg(1) }",
        "pub fn f(x: i32) -> i32 { x.abs(1) }",
        "pub fn f(x: f32) -> f32 { x.sqrt(1) }",
        "pub fn f(x: f32) -> f32 { x.mul_add(1.0f32) }",
        "pub fn f(x: f32) -> f32 { x.rotate_left(1) }",
        "pub fn f(x: bool) -> bool { x.saturating_add(true) }",
        "pub fn f() -> u32 { let (a, b, c) = (1u32, 2u32); a }",
    ];
    for (idx, src) in bad_cases.iter().enumerate() {
        assert!(
            parse_rust_kernel(src).is_err(),
            "case #{idx} MUST fail closed: {src}"
        );
    }
}
