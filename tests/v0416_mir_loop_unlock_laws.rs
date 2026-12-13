//! Permanent `v0.4.16` Lane C1 (`O_C1`) MIR loop-unlock soundness & counterfactual laws.

#![forbid(unsafe_code)]

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::{ExecSpec, compile_x86_64_exec, compile_x86_64_object, select_function};
use zero::fe::{compile_source_via_rustc_mir, parse_mir_module};
use zero::ir::host_effect::MIR_OPAQUE_MISSING_RET;
use zero::ir::{ArchProfile, ElemTy, Function, Op};
use zero::opt::prove_and_optimize;
use zero::tv::TvVerdict;
use zero::tv::witness_bisim::{emit_untrusted_witness, verify_with_witness};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
const Z3_TIMEOUT_MS: u64 = 15_000;

fn read_u64_le(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes[..8].try_into().expect("8-byte stdout result"))
}

fn verify_mir_fn_z3_and_exec(
    tag: &str,
    orig: Function,
    scalar_args: &[i64],
    buf_inputs: &[Vec<u8>],
) -> i64 {
    orig.validate()
        .unwrap_or_else(|e| panic!("{tag}: validate IR failed: {e}"));
    let opt = prove_and_optimize(&orig, PROF)
        .unwrap_or_else(|e| panic!("{tag}: prove_and_optimize failed: {e:?}"));
    let ir = opt.optimized.func;
    let low = select_function(&ir, Some(&opt.witness), Some(&opt.reg_map), PROF)
        .unwrap_or_else(|e| panic!("{tag}: select_function failed: {e:?}"));
    let obj = compile_x86_64_object(&low)
        .unwrap_or_else(|e| panic!("{tag}: compile_x86_64_object failed: {e:?}"));
    let witness = emit_untrusted_witness(&ir, &low, &obj.witness)
        .unwrap_or_else(|e| panic!("{tag}: emit_untrusted_witness failed: {e:?}"));
    let receipt = verify_with_witness(&ir, &obj.elf_bytes, &witness, Z3_TIMEOUT_MS)
        .unwrap_or_else(|e| panic!("{tag}: verify_with_witness failed: {e}"));
    assert_eq!(
        receipt.verdict,
        TvVerdict::ProvenEquivalent,
        "{tag}: Z3 witness_bisim must prove ProvenEquivalent"
    );
    assert!(
        receipt.total_z3_ms < 5_000,
        "{tag}: unexpected Z3 latency {}ms",
        receipt.total_z3_ms
    );

    let mut eval_bufs: Vec<Vec<i64>> = buf_inputs
        .iter()
        .map(|b| b.iter().map(|&x| i64::from(x)).collect())
        .collect();
    while eval_bufs.len() < orig.bufs.len() {
        let len = orig.bufs[eval_bufs.len()].static_len.unwrap_or(0);
        eval_bufs.push(vec![0i64; len]);
    }
    let eval_ret = orig
        .eval(scalar_args, &mut eval_bufs)
        .unwrap_or_else(|e| panic!("{tag}: IR eval failed: {e}"));
    let spec = ExecSpec {
        buf_inputs: buf_inputs.to_vec(),
        scalar_args: scalar_args.to_vec(),
        primary_out_buf: None,
        ..ExecSpec::default()
    };
    let exe = compile_x86_64_exec(&low, &spec)
        .unwrap_or_else(|e| panic!("{tag}: compile_x86_64_exec failed: {e:?}"));
    let live = run_live_elf_exec(tag, &exe.elf_bytes);
    let live_u64 = read_u64_le(&live);
    let exp = eval_ret[0];
    if orig.return_tys[0] == ElemTy::F32 {
        assert_eq!(
            live_u64 as u32, exp as u32,
            "{tag}: ET_EXEC f32 0-ULP mismatch"
        );
    } else {
        assert_eq!(live_u64, exp as u64, "{tag}: ET_EXEC return mismatch");
    }
    exp
}

#[test]
fn law_a_f32_bits_transmute_pass_vs_float_to_int_rejected() {
    let bits_src = r#"
pub fn f32_to_bits_arith(x: f32, mask: u32) -> u32 {
    (x + 1.5f32).to_bits() ^ (mask & 0x000F_FFFFu32)
}
"#;
    let m = compile_source_via_rustc_mir("f32_to_bits_arith", bits_src)
        .expect("f32::to_bits + f32 arithmetic must lower cleanly");
    let f = &m.functions[m.entry];
    assert!(
        !f.nodes
            .iter()
            .any(|n| matches!(n.op, Op::HostEffect { .. })),
        "f32::to_bits + f32 arithmetic must not emit HostEffect"
    );

    let mut outs = Vec::new();
    let mut seed = 0xA11C_E001u64;
    for i in 0..4u64 {
        let r = splitmix64(&mut seed);
        let x = f32::from_bits(((r as u32) & 0x007F_FFFF) | 0x3F80_0000);
        let mask = ((r >> 32) as u32) & 0x000F_FFFF;
        let expected = (x + 1.5f32).to_bits() ^ mask;
        let live = verify_mir_fn_z3_and_exec(
            &format!("f32_to_bits_{i}"),
            f.clone(),
            &[i64::from(x.to_bits()), i64::from(mask)],
            &[],
        );
        assert_eq!(live as u32, expected);
        outs.push(live as u32);
    }
    assert_ne!(outs[0], outs[1]);

    // Also verify raw core::mem::transmute::<f32, u32> end-to-end via Z3 + ET_EXEC.
    let transmute_src = r#"
pub fn f32_transmute_u32(x: f32, y: f32) -> u32 {
    let sum = x * 2.0f32 + y;
    let bits: u32 = unsafe { core::mem::transmute(sum) };
    bits ^ 0x1234_5678u32
}
"#;
    let mt = compile_source_via_rustc_mir("f32_transmute_u32", transmute_src)
        .expect("transmute::<f32, u32> must lower cleanly");
    let ft = &mt.functions[mt.entry];
    let t0 = verify_mir_fn_z3_and_exec(
        "f32_transmute_0",
        ft.clone(),
        &[i64::from(1.25f32.to_bits()), i64::from(0.5f32.to_bits())],
        &[],
    );
    let t1 = verify_mir_fn_z3_and_exec(
        "f32_transmute_1",
        ft.clone(),
        &[i64::from(2.5f32.to_bits()), i64::from(0.75f32.to_bits())],
        &[],
    );
    assert_eq!(
        t0 as u32,
        (1.25f32 * 2.0f32 + 0.5f32).to_bits() ^ 0x1234_5678u32
    );
    assert_eq!(
        t1 as u32,
        (2.5f32 * 2.0f32 + 0.75f32).to_bits() ^ 0x1234_5678u32
    );
    assert_ne!(t0, t1);

    // Counterfactual negative: float-to-int / non-transmute u64->f64 / float-to-float / Gpr->Vec remain fail-closed,
    // while signed i64 as f32 lowers cleanly to ElemTy::F32 via vcvtsi2ss.
    let f2i_src = "pub fn bad_f32_as_i64(x: f32) -> i64 { x as i64 }";
    let f2i_err = compile_source_via_rustc_mir("bad_f32_i64", f2i_src)
        .expect_err("FloatToInt cast must fail closed");
    assert!(!f2i_err.to_string().is_empty());

    let u64_f64_src = "pub fn bad_u64_as_f64(x: u64) -> f64 { x as f64 }";
    let u64_f64_err = compile_source_via_rustc_mir("bad_u64_f64", u64_f64_src)
        .expect_err("non-transmute u64 as f64 cast must fail closed");
    assert!(!u64_f64_err.to_string().is_empty());

    let i2f_src = "pub fn ok_i64_as_f32(x: i64) -> f32 { x as f32 }";
    let i2f_mod = compile_source_via_rustc_mir("ok_i64_f32", i2f_src)
        .expect("signed i64 as f32 must lower cleanly to ElemTy::F32");
    assert_eq!(
        i2f_mod.functions[i2f_mod.entry].return_tys,
        vec![ElemTy::F32]
    );

    let from_bits_src = "pub fn ok_from_bits(x: u32) -> f32 { f32::from_bits(x) }";
    let fb_mod = compile_source_via_rustc_mir("ok_from_bits", from_bits_src)
        .expect("f32::from_bits (U32 -> F32 vmovd bitcast) must lower cleanly in v0.4.24");
    assert_eq!(fb_mod.functions[fb_mod.entry].return_tys, vec![ElemTy::F32]);

    let u32_transmute_src =
        "pub fn ok_u32_to_f32(x: u32) -> f32 { unsafe { core::mem::transmute(x) } }";
    let ut_mod = compile_source_via_rustc_mir("ok_u32_to_f32", u32_transmute_src)
        .expect("U32 -> F32 transmute must lower cleanly in v0.4.24");
    assert_eq!(ut_mod.functions[ut_mod.entry].return_tys, vec![ElemTy::F32]);

    let bad_transmute_src =
        "pub fn bad_u64_to_f32(x: u64) -> f32 { unsafe { core::mem::transmute(x) } }";
    let bt_err = compile_source_via_rustc_mir("bad_u64_to_f32", bad_transmute_src)
        .expect_err("mismatched-width U64 -> F32 transmute must fail closed");
    assert!(!bt_err.to_string().is_empty());

    let bool_f32_mir = r#"
fn bad_bool_f32(_1: bool) -> f32 {
    let mut _0: f32;
    bb0: {
        _0 = copy _1 as f32 (IntToFloat);
        return;
    }
}
"#;
    assert!(
        parse_mir_module(bool_f32_mir).is_err(),
        "Bool -> F32 IntToFloat cast must fail closed"
    );

    let f2f_mir = r#"
fn bad_f2f(_1: f32) -> f32 {
    let mut _0: f32;
    bb0: {
        _0 = copy _1 as f64 (FloatToFloat);
        return;
    }
}
"#;
    assert!(parse_mir_module(f2f_mir).is_err());
}

#[test]
fn law_b_f64_mul_add_not_mislowered_to_f32() {
    let fma_src = r#"
pub fn f64_fma_probe(a: f64, b: f64, c: f64) -> f64 {
    a.mul_add(b, c)
}
"#;
    let m = compile_source_via_rustc_mir("f64_fma_strict", fma_src)
        .expect("f64::mul_add must lower cleanly in v0.4.24");
    let f = &m.functions[m.entry];
    let f32_nodes = f.nodes.iter().filter(|n| n.ty == ElemTy::F32).count();
    let f64_fma_nodes = f
        .nodes
        .iter()
        .filter(|n| n.ty == ElemTy::F64 && matches!(n.op, Op::Fma(_, _, _)))
        .count();
    let non_f64_fma_nodes = f
        .nodes
        .iter()
        .filter(|n| n.ty != ElemTy::F64 && matches!(n.op, Op::Fma(_, _, _)))
        .count();
    assert_eq!(f32_nodes, 0, "f64::mul_add must never create F32 nodes");
    assert_eq!(
        non_f64_fma_nodes, 0,
        "f64::mul_add must never lower to non-F64 Fma"
    );
    assert!(
        f64_fma_nodes >= 1,
        "f64::mul_add must lower to at least one ElemTy::F64 Op::Fma node"
    );

    let f128_mir = r#"
fn bad_f128(_1: f128) -> f128 {
    let mut _0: f128;
    bb0: {
        _0 = copy _1;
        return;
    }
}
"#;
    assert!(
        parse_mir_module(f128_mir).is_err(),
        "f128 must fail closed in MIR parser"
    );
}

#[test]
fn law_c_signed_i64_and_unsigned_u64_36arm_balanced_switch_loops() {
    // 36-arm signed i64 switch inside a loop with inter-run gaps -> default_bb,
    // an early return arm (MultiExit), and a panic arm (unreachable/Guard).
    let signed_src = r#"
pub fn signed_36arm_loop(n: i64, step: i64) -> i64 {
    let mut acc = 17i64;
    let mut i = 0i64;
    while i < n {
        let k = i.wrapping_add(step);
        let delta = match k {
            -20 | -19 | -18 | -17 | -16 | -15 | -14 | -13 | -12 | -11 | -10 | -9 => 3,
            0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 => 5,
            20 | 21 | 22 | 23 | 24 | 25 | 26 | 27 | 28 | 29 | 30 => 7,
            777 => return acc.wrapping_add(999),
            _ => 1,
        };
        acc = acc.wrapping_add(delta);
        i += 1;
    }
    acc
}
"#;
    let ms = compile_source_via_rustc_mir("signed_36arm", signed_src)
        .expect("36-arm signed i64 switch loop must lower cleanly");
    let fs = &ms.functions[ms.entry];
    assert!(
        !fs.nodes
            .iter()
            .any(|n| matches!(n.op, Op::HostEffect { .. })),
        "signed 36-arm switch loop must lower without HostEffect"
    );
    let r_gap = verify_mir_fn_z3_and_exec("signed_36_gap", fs.clone(), &[40, -22], &[]);
    let r_early = verify_mir_fn_z3_and_exec("signed_36_early", fs.clone(), &[4, 776], &[]);
    assert_ne!(r_gap, r_early);

    // 36-arm unsigned u64 >= 2^63 switch inside a loop with inter-run gaps + early return.
    let unsigned_src = r#"
pub fn unsigned_hi_36arm_loop(n: u64, base: u64) -> u64 {
    let mut acc = 5u64;
    let mut i = 0u64;
    while i < n {
        let k = base.wrapping_add(i);
        let v = match k {
            0x8000_0000_0000_0000
            | 0x8000_0000_0000_0001
            | 0x8000_0000_0000_0002
            | 0x8000_0000_0000_0003
            | 0x8000_0000_0000_0004
            | 0x8000_0000_0000_0005
            | 0x8000_0000_0000_0006
            | 0x8000_0000_0000_0007
            | 0x8000_0000_0000_0008
            | 0x8000_0000_0000_0009
            | 0x8000_0000_0000_000a
            | 0x8000_0000_0000_000b => 11,
            0x9000_0000_0000_0000
            | 0x9000_0000_0000_0001
            | 0x9000_0000_0000_0002
            | 0x9000_0000_0000_0003
            | 0x9000_0000_0000_0004
            | 0x9000_0000_0000_0005
            | 0x9000_0000_0000_0006
            | 0x9000_0000_0000_0007
            | 0x9000_0000_0000_0008
            | 0x9000_0000_0000_0009
            | 0x9000_0000_0000_000a
            | 0x9000_0000_0000_000b => 17,
            0xa000_0000_0000_0000
            | 0xa000_0000_0000_0001
            | 0xa000_0000_0000_0002
            | 0xa000_0000_0000_0003
            | 0xa000_0000_0000_0004
            | 0xa000_0000_0000_0005
            | 0xa000_0000_0000_0006
            | 0xa000_0000_0000_0007
            | 0xa000_0000_0000_0008
            | 0xa000_0000_0000_0009
            | 0xa000_0000_0000_000a => 19,
            0xffff_ffff_ffff_fffe => return acc.wrapping_add(777),
            _ => 3,
        };
        acc = acc.wrapping_add(v);
        i += 1;
    }
    acc
}
"#;
    let mu = compile_source_via_rustc_mir("unsigned_36arm", unsigned_src)
        .expect("36-arm unsigned u64 >= 2^63 switch loop must lower cleanly");
    let fu = &mu.functions[mu.entry];
    assert!(
        !fu.nodes
            .iter()
            .any(|n| matches!(n.op, Op::HostEffect { .. })),
        "unsigned 36-arm switch loop must lower without HostEffect"
    );
    let u_arms = verify_mir_fn_z3_and_exec(
        "unsigned_hi_arms_gap",
        fu.clone(),
        &[12, 0x8000_0000_0000_0000u64 as i64],
        &[],
    );
    let u_early = verify_mir_fn_z3_and_exec(
        "unsigned_hi_early",
        fu.clone(),
        &[4, 0xffff_ffff_ffff_fffcu64 as i64],
        &[],
    );
    assert_ne!(u_arms, u_early);

    // Explicit MIR switch with assert panic-arm sentinel:
    // (a) reachable `assert(false)` parses cleanly with 0 HostEffects and fails closed in TCB;
    // (b) arm-guarded `assert(_1 == 2)` discharges and passes full Z3 witness_bisim + ET_EXEC.
    let panic_mir_uncond = r#"
fn mir_switch_panic_arm(_1: i64) -> i64 {
    let mut _0: i64;
    let mut _2: bool;
    bb0: {
        switchInt(copy _1) -> [0: bb1, 1: bb2, 2: bb3, otherwise: bb4];
    }
    bb1: {
        _0 = const 101_i64;
        return;
    }
    bb2: {
        _0 = const 202_i64;
        return;
    }
    bb3: {
        _2 = const false;
        assert(move _2, "panic arm sentinel") -> [success: bb5, unwind continue];
    }
    bb4: {
        _0 = Add(copy _1, const 7_i64);
        return;
    }
    bb5: {
        _0 = const 0_i64;
        return;
    }
}
"#;
    let mp_uncond =
        parse_mir_module(panic_mir_uncond).expect("MIR switch with panic arm must parse cleanly");
    let fp_uncond = &mp_uncond.functions[mp_uncond.entry];
    assert!(
        !fp_uncond
            .nodes
            .iter()
            .any(|n| matches!(n.op, Op::HostEffect { .. })),
        "MIR switch panic arm must lower without HostEffect"
    );
    assert!(
        prove_and_optimize(fp_uncond, PROF).is_err(),
        "reachable assert(false) panic arm must fail closed in prove_and_optimize"
    );

    let panic_mir_guarded = r#"
fn mir_switch_guarded_panic_arm(_1: i64) -> i64 {
    let mut _0: i64;
    let mut _2: bool;
    bb0: {
        switchInt(copy _1) -> [0: bb1, 1: bb2, 2: bb3, otherwise: bb4];
    }
    bb1: {
        _0 = const 101_i64;
        return;
    }
    bb2: {
        _0 = const 202_i64;
        return;
    }
    bb3: {
        _2 = Eq(copy _1, const 2_i64);
        assert(move _2, "panic arm sentinel") -> [success: bb5, unwind continue];
    }
    bb4: {
        _0 = Add(copy _1, const 7_i64);
        return;
    }
    bb5: {
        _0 = const 303_i64;
        return;
    }
}
"#;
    let mp = parse_mir_module(panic_mir_guarded)
        .expect("MIR switch with guarded panic arm must parse cleanly");
    let fp = &mp.functions[mp.entry];
    let p0 = verify_mir_fn_z3_and_exec("mir_switch_arm0", fp.clone(), &[0], &[]);
    let p2 = verify_mir_fn_z3_and_exec("mir_switch_arm2", fp.clone(), &[2], &[]);
    let p_def = verify_mir_fn_z3_and_exec("mir_switch_def", fp.clone(), &[9], &[]);
    assert_eq!(p0, 101);
    assert_eq!(p2, 303);
    assert_eq!(p_def, 16);
}

#[test]
fn law_d_struct_field_array_lexical_scope_and_u64_packed_const_tables() {
    // 1. Struct-field array loop + fixed-array return without MIR_OPAQUE_MISSING_RET.
    let struct_arr_src = r#"
pub struct AccBox {
    pub arr: [u32; 8],
    pub bias: u32,
}

pub fn struct_field_array_loop(seed: u32, n: usize) -> u32 {
    let mut b = AccBox {
        arr: [0u32; 8],
        bias: seed,
    };
    let mut k = 0usize;
    while k < 8 {
        b.arr[k] = (k as u32).wrapping_add(1);
        k += 1;
    }
    let mut i = 0usize;
    let lim = if n < 8 { n } else { 8 };
    while i < lim {
        b.arr[i] = b.arr[i].wrapping_add(b.bias).wrapping_add(i as u32);
        i += 1;
    }
    let mut sum = 0u32;
    let mut j = 0usize;
    while j < 8 {
        sum = sum.wrapping_add(b.arr[j]);
        j += 1;
    }
    sum
}
"#;
    let ms = compile_source_via_rustc_mir("struct_arr", struct_arr_src)
        .expect("struct field array loop must lower cleanly");
    let fs = &ms.functions[ms.entry];
    assert!(
        !fs.nodes
            .iter()
            .any(|n| matches!(n.op, Op::HostEffect { .. })),
        "struct field array loop must have 0 HostEffects"
    );
    let sa0 = verify_mir_fn_z3_and_exec("struct_arr_0", fs.clone(), &[10, 5], &[]);
    let sa1 = verify_mir_fn_z3_and_exec("struct_arr_1", fs.clone(), &[25, 8], &[]);
    assert_ne!(sa0, sa1);

    // Fixed-array return function must emit 0 MIR_OPAQUE_MISSING_RET.
    let fixed_ret_src = r#"
pub fn make_fixed_table(seed: u32) -> [u32; 8] {
    let mut t = [0u32; 8];
    let mut i = 0usize;
    while i < 8 {
        t[i] = seed.wrapping_add((i as u32).wrapping_mul(17));
        i += 1;
    }
    t
}
"#;
    let mr = compile_source_via_rustc_mir("fixed_ret", fixed_ret_src)
        .expect("fixed array return must lower cleanly");
    let fr = &mr.functions[mr.entry];
    assert_eq!(fr.return_tys, vec![ElemTy::U32; 8]);
    assert!(
        !fr.nodes.iter().any(|n| matches!(
            n.op,
            Op::HostEffect {
                op_tag: MIR_OPAQUE_MISSING_RET,
                ..
            }
        )),
        "fixed array return must not emit MIR_OPAQUE_MISSING_RET"
    );
    let mut eval_bufs: Vec<Vec<i64>> = fr
        .bufs
        .iter()
        .map(|b| vec![0i64; b.static_len.unwrap_or(0)])
        .collect();
    let r_arr = fr
        .eval(&[100], &mut eval_bufs)
        .expect("eval fixed array ret");
    assert_eq!(r_arr, vec![100, 117, 134, 151, 168, 185, 202, 219]);

    // 2. Lexical-scope regression: reused/shadowed local across switch arms & loop.
    let lex_src = r#"
pub fn lexical_scope_reg(x: i64, n: i64) -> i64 {
    let mut acc = 0i64;
    let mut i = 0i64;
    while i < n {
        let tmp = x.wrapping_add(i);
        let inner = if (tmp & 1) == 0 {
            let tmp = tmp.wrapping_mul(3);
            tmp.wrapping_add(7)
        } else {
            let tmp = tmp.wrapping_mul(5);
            tmp ^ 0x55
        };
        acc = acc.wrapping_add(inner);
        i += 1;
    }
    acc
}
"#;
    let ml = compile_source_via_rustc_mir("lex_scope", lex_src)
        .expect("lexical scope regression must lower cleanly");
    let fl = &ml.functions[ml.entry];
    let lx0 = verify_mir_fn_z3_and_exec("lex_scope_0", fl.clone(), &[7, 9], &[]);
    let lx1 = verify_mir_fn_z3_and_exec("lex_scope_1", fl.clone(), &[12, 9], &[]);
    assert_ne!(lx0, lx1);

    // 3. u64-packed const_table loops (<= 16 u64 words):
    //    split into separate single-table loop fns so none spills GPRs,
    //    plus [bool; 320] (5 u64 words) proving Bug #1 [bool; 257..=1024] fix.
    let tbl_u8_src = r#"
const LUT_U8: [u8; 96] = [
    3, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61,
    67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139,
    149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227, 229,
    233, 239, 241, 251, 1, 2, 4, 8, 16, 32, 64, 128, 5, 9, 12, 15,
    18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54, 57, 60, 63,
    66, 69, 72, 75, 78, 81, 84, 87, 90, 93, 96, 99, 102, 105, 108, 111,
];
pub fn packed_const_u8_loop(n: usize, stride: usize) -> u64 {
    let mut acc = 0u64;
    let mut i = 0usize;
    while i < n {
        let idx = (i.wrapping_mul(stride)) % 96;
        acc = acc.wrapping_add(LUT_U8[idx] as u64);
        i += 1;
    }
    acc
}
"#;
    let tbl_u16_src = r#"
const LUT_U16: [u16; 48] = [
    1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008,
    1009, 1010, 1011, 1012, 1013, 1014, 1015, 1016,
    2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008,
    2009, 2010, 2011, 2012, 2013, 2014, 2015, 2016,
    3001, 3002, 3003, 3004, 3005, 3006, 3007, 3008,
    3009, 3010, 3011, 3012, 3013, 3014, 3015, 3016,
];
pub fn packed_const_u16_loop(n: usize, stride: usize) -> u64 {
    let mut acc = 0u64;
    let mut i = 0usize;
    while i < n {
        let idx = (i.wrapping_mul(stride)) % 48;
        acc = acc.wrapping_add(LUT_U16[idx] as u64);
        i += 1;
    }
    acc
}
"#;
    let tbl_u32_src = r#"
const LUT_U32: [u32; 24] = [
    0x1111_0001, 0x1111_0002, 0x1111_0003, 0x1111_0004,
    0x1111_0005, 0x1111_0006, 0x1111_0007, 0x1111_0008,
    0x2222_0001, 0x2222_0002, 0x2222_0003, 0x2222_0004,
    0x2222_0005, 0x2222_0006, 0x2222_0007, 0x2222_0008,
    0x3333_0001, 0x3333_0002, 0x3333_0003, 0x3333_0004,
    0x3333_0005, 0x3333_0006, 0x3333_0007, 0x3333_0008,
];
pub fn packed_const_u32_loop(n: usize, stride: usize) -> u64 {
    let mut acc = 0u64;
    let mut i = 0usize;
    while i < n {
        let idx = (i.wrapping_mul(stride)) % 24;
        acc = acc.wrapping_add(LUT_U32[idx] as u64);
        i += 1;
    }
    acc
}
"#;
    let tbl_bool_src = r#"
const LUT_BOOL: [bool; 320] = [
    true, false, true, true, false, false, true, false,
    false, true, false, true, true, false, false, true,
    true, false, true, true, false, false, true, false,
    false, true, false, true, true, false, false, true,
    true, false, true, true, false, false, true, false,
    false, true, false, true, true, false, false, true,
    true, false, true, true, false, false, true, false,
    false, true, false, true, true, false, false, true,
    true, true, false, false, true, false, true, false,
    false, false, true, true, false, true, false, true,
    true, true, false, false, true, false, true, false,
    false, false, true, true, false, true, false, true,
    true, true, false, false, true, false, true, false,
    false, false, true, true, false, true, false, true,
    true, true, false, false, true, false, true, false,
    false, false, true, true, false, true, false, true,
    true, false, false, true, true, true, false, false,
    false, true, true, false, false, false, true, true,
    true, false, false, true, true, true, false, false,
    false, true, true, false, false, false, true, true,
    true, false, false, true, true, true, false, false,
    false, true, true, false, false, false, true, true,
    true, false, false, true, true, true, false, false,
    false, true, true, false, false, false, true, true,
    false, true, true, true, false, false, true, true,
    true, false, false, false, true, true, false, false,
    false, true, true, true, false, false, true, true,
    true, false, false, false, true, true, false, false,
    false, true, true, true, false, false, true, true,
    true, false, false, false, true, true, false, false,
    false, true, true, true, false, false, true, true,
    true, false, false, false, true, true, false, false,
    true, true, true, false, true, false, false, true,
    false, false, false, true, false, true, true, false,
    true, true, true, false, true, false, false, true,
    false, false, false, true, false, true, true, false,
    true, true, true, false, true, false, false, true,
    false, false, false, true, false, true, true, false,
    true, true, true, false, true, false, false, true,
    false, false, false, true, false, true, true, false,
];
pub fn packed_const_bool_320_loop(n: usize, stride: usize) -> u64 {
    let mut acc = 0u64;
    let mut i = 0usize;
    while i < n {
        let idx = (i.wrapping_mul(stride)) % 320;
        if LUT_BOOL[idx] {
            acc = acc.wrapping_add((i as u64).wrapping_add(1));
        }
        i += 1;
    }
    acc
}
"#;
    for (tag, src) in [
        ("packed_u8", tbl_u8_src),
        ("packed_u16", tbl_u16_src),
        ("packed_u32", tbl_u32_src),
        ("packed_bool_320", tbl_bool_src),
    ] {
        let mt = compile_source_via_rustc_mir(tag, src)
            .unwrap_or_else(|e| panic!("{tag}: must lower cleanly: {e}"));
        let ft = &mt.functions[mt.entry];
        assert!(
            !ft.nodes
                .iter()
                .any(|n| matches!(n.op, Op::HostEffect { .. })),
            "{tag}: u64-packed const_table loop must have 0 HostEffects"
        );
        let t0 = verify_mir_fn_z3_and_exec(&format!("{tag}_0"), ft.clone(), &[20, 7], &[]);
        let t1 = verify_mir_fn_z3_and_exec(&format!("{tag}_1"), ft.clone(), &[20, 11], &[]);
        assert_ne!(t0, t1, "{tag}: outputs must vary with stride");
    }

    // Negative counterfactual: [u32; 64] (= 32 u64 words > 16 word cap) must NOT inline-expand.
    let big_tbl_src = r#"
const BIG_U32: [u32; 64] = [12345u32; 64];
pub fn big_const_table(i: usize) -> u32 {
    BIG_U32[i % 64]
}
"#;
    let big_err = compile_source_via_rustc_mir("big_const_tbl", big_tbl_src)
        .expect_err("[u32; 64] (> 16 u64 words) must fail closed in strict mode");
    assert!(!big_err.to_string().is_empty());
}
