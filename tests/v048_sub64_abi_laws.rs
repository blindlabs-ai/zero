#![forbid(unsafe_code)]

//! Gate G-W2E (`v0.4.8` Wave-2 Lane E): Real x86-64 System V AMD64 sub-64-bit
//! ABI parameter normalization for `{I8, U8, I16, U16, I32, U32, Bool}` in
//! `emit_abi_arg_setup` at `+0` TCB, with dirty upper-bit `extern "C"` ELF
//! execution, stack-loaded args, scratch-frame parity, and Z3 `QF_BV` byte TV.

#[path = "common/exec.rs"]
mod exec;

use std::fs;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use exec::run_live_elf_exec;
use zero::asm::{
    CompiledX86, ExecSpec, LoweredBlock, LoweredFunction, LoweredInstr, LoweredOp, SelectedClass,
    compile_x86_64_exec, compile_x86_64_object, select_function, verify_elf64_object,
};
use zero::fe::parse_rust_module;
use zero::ir::{
    AluKind, ArchProfile, ElemTy, Function, MachineOp, MachineOperand, Op, PhysReg, ReducedState,
    RegMap, RegionInvariant, RvsdgModule, SafetyWitness, ValueDomain,
};
use zero::opt::{VerifiedOptResult, prove_and_optimize};
use zero::tcb::verify_all;
use zero::tv::{TvVerdict, verify_emitted_kernel_bytes};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

fn compile_src(src: &str) -> (Function, VerifiedOptResult, LoweredFunction, CompiledX86) {
    let func = parse_rust_module(src)
        .unwrap_or_else(|e| panic!("parse failed: {e}"))
        .functions
        .into_iter()
        .next()
        .expect("expected function");
    func.validate().expect("validate IR");
    let opt = prove_and_optimize(&func, PROF).expect("prove_and_optimize");
    let lf = select_function(
        &opt.optimized.func,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        PROF,
    )
    .expect("select_function");
    let obj = compile_x86_64_object(&lf).expect("compile_x86_64_object");
    verify_elf64_object(&obj.elf_bytes).expect("verify_elf64_object");
    verify_all(
        &RvsdgModule::single(func.clone()),
        &RvsdgModule::single(opt.optimized.func.clone()),
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &obj.witness,
    )
    .expect("tcb::verify_all");
    (func, opt, lf, obj)
}

fn check_z3_tv(opt: &VerifiedOptResult, obj: &CompiledX86) {
    let rep = verify_emitted_kernel_bytes(
        &opt.optimized.func,
        &obj.witness,
        &obj.code_bytes,
        None,
        20_000,
    )
    .expect("verify_emitted_kernel_bytes");
    assert_eq!(
        rep.verdict,
        TvVerdict::ProvenEquivalent,
        "Z3 QF_BV byte TV failed for {}",
        opt.optimized.func.name
    );
}

fn exec_scalar(lf: &LoweredFunction, args: &[i64]) -> i64 {
    let spec = ExecSpec {
        scalar_args: args.to_vec(),
        ..ExecSpec::default()
    };
    let ex = compile_x86_64_exec(lf, &spec).expect("compile_x86_64_exec");
    let out = run_live_elf_exec(&lf.name, &ex.elf_bytes);
    assert_eq!(
        out.len(),
        8,
        "expected 8-byte scalar stdout for {}",
        lf.name
    );
    i64::from_le_bytes(out.try_into().unwrap())
}

fn run_c_elf_harness(objs: &[&CompiledX86], c_main: &str) -> String {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("zero_g_w2e_{pid}_{seq}"));
    fs::create_dir_all(&dir).expect("create temp dir");
    let mut cmd = Command::new("cc");
    cmd.arg("-O2");
    for (idx, obj) in objs.iter().enumerate() {
        let obj_path = dir.join(format!("k_{idx}.o"));
        fs::write(&obj_path, &obj.elf_bytes).expect("write .o");
        cmd.arg(obj_path);
    }
    let c_path = dir.join("driver.c");
    let bin_path = dir.join("driver_bin");
    fs::write(&c_path, c_main).expect("write driver.c");
    cmd.arg(&c_path).arg("-o").arg(&bin_path);
    let cc_out = cmd.output().expect("invoke cc");
    assert!(
        cc_out.status.success(),
        "cc failed: {}",
        String::from_utf8_lossy(&cc_out.stderr)
    );
    let run_out = Command::new(&bin_path).output().expect("run driver_bin");
    let _ = fs::remove_dir_all(&dir);
    assert!(
        run_out.status.success(),
        "driver_bin failed ({:?}): {}",
        run_out.status,
        String::from_utf8_lossy(&run_out.stderr)
    );
    String::from_utf8(run_out.stdout).expect("utf8 stdout")
}

#[test]
fn g_w2e_all_seven_sub64_widths_dirty_upper_bits_and_negative_knockouts() {
    let (_, opt_i8, lf_i8, obj_i8) =
        compile_src("pub fn widen_i8(x: i8) -> i64 { (x as i64) + 10 }");
    let (_, opt_u8, lf_u8, obj_u8) =
        compile_src("pub fn widen_u8(x: u8) -> i64 { (x as i64) + 10 }");
    let (_, opt_i16, lf_i16, obj_i16) =
        compile_src("pub fn widen_i16(x: i16) -> i64 { (x as i64) + 10 }");
    let (_, opt_u16, lf_u16, obj_u16) =
        compile_src("pub fn widen_u16(x: u16) -> i64 { (x as i64) + 10 }");
    let (_, opt_i32, lf_i32, obj_i32) =
        compile_src("pub fn widen_i32(x: i32) -> i64 { (x as i64) + 10 }");
    let (_, opt_u32, lf_u32, obj_u32) =
        compile_src("pub fn widen_u32(x: u32) -> i64 { (x as i64) + 10 }");
    let (_, opt_b, lf_b, obj_b) =
        compile_src("pub fn widen_bool(b: bool) -> i64 { if b { 1 } else { 0 } }");
    let (_, opt_i16_id, lf_i16_id, obj_i16_id) =
        compile_src("pub fn id_i16_to_i64(x: i16) -> i64 { x as i64 }");

    for (opt, obj) in [
        (&opt_i8, &obj_i8),
        (&opt_u8, &obj_u8),
        (&opt_i16, &obj_i16),
        (&opt_u16, &obj_u16),
        (&opt_i32, &obj_i32),
        (&opt_u32, &obj_u32),
        (&opt_b, &obj_b),
        (&opt_i16_id, &obj_i16_id),
    ] {
        check_z3_tv(opt, obj);
    }

    assert_eq!(exec_scalar(&lf_i8, &[0xDEAD_BEEF_FFFF_FFFFu64 as i64]), 9);
    assert_eq!(exec_scalar(&lf_i8, &[0xDEAD_BEEF_0000_00FFu64 as i64]), 9);
    assert_eq!(exec_scalar(&lf_u8, &[0xDEAD_BEEF_0000_0001u64 as i64]), 11);
    assert_eq!(exec_scalar(&lf_u8, &[0xDEAD_BEEF_0000_00FFu64 as i64]), 265);
    assert_eq!(exec_scalar(&lf_i16, &[0xDEAD_BEEF_FFFF_FFFFu64 as i64]), 9);
    assert_eq!(exec_scalar(&lf_i16, &[0xDEAD_BEEF_0000_FFFFu64 as i64]), 9);
    assert_eq!(exec_scalar(&lf_u16, &[0xDEAD_BEEF_0000_0001u64 as i64]), 11);
    assert_eq!(
        exec_scalar(&lf_u16, &[0xDEAD_BEEF_0000_FFFFu64 as i64]),
        65545
    );
    assert_eq!(exec_scalar(&lf_i32, &[0xDEAD_BEEF_FFFF_FFFFu64 as i64]), 9);
    assert_eq!(exec_scalar(&lf_i32, &[0x0000_0000_FFFF_FFFFu64 as i64]), 9);
    assert_eq!(exec_scalar(&lf_u32, &[0xDEAD_BEEF_0000_0001u64 as i64]), 11);
    assert_eq!(exec_scalar(&lf_b, &[0xDEAD_BEEF_0000_0001u64 as i64]), 1);
    assert_eq!(exec_scalar(&lf_b, &[0xDEAD_BEEF_0000_0042u64 as i64]), 1);
    assert_eq!(exec_scalar(&lf_b, &[0xDEAD_BEEF_0000_0000u64 as i64]), 0);

    // Negative knockouts: dirty upper bits must NOT leak into 64-bit values or Bool truthiness.
    let dirty_i16_neg1 = exec_scalar(&lf_i16_id, &[0xDEAD_BEEF_0000_FFFFu64 as i64]);
    let clean_i16_neg1 = exec_scalar(&lf_i16_id, &[-1]);
    assert_eq!(dirty_i16_neg1, -1);
    assert_eq!(dirty_i16_neg1, clean_i16_neg1);
    assert_ne!(dirty_i16_neg1 as u64, 0xDEAD_BEEF_0000_FFFFu64);
    assert_ne!(exec_scalar(&lf_b, &[0xDEAD_BEEF_0000_0000u64 as i64]), 1);

    let c_src = r#"
#include <stdint.h>
#include <stdio.h>

typedef int64_t (*u64_fn)(uint64_t);
extern int64_t zero_widen_i8(int8_t);
extern int64_t zero_widen_u8(uint8_t);
extern int64_t zero_widen_i16(int16_t);
extern int64_t zero_widen_u16(uint16_t);
extern int64_t zero_widen_i32(int32_t);
extern int64_t zero_widen_u32(uint32_t);
extern int64_t zero_widen_bool(_Bool);
extern int64_t zero_id_i16_to_i64(int16_t);

int main(void) {
    int64_t r0 = ((u64_fn)(void*)zero_widen_i8)(0xDEADBEEFFFFFFFFFULL);
    int64_t r1 = ((u64_fn)(void*)zero_widen_u8)(0xDEADBEEF00000001ULL);
    int64_t r2 = ((u64_fn)(void*)zero_widen_i16)(0xDEADBEEF0000FFFFULL);
    int64_t r3 = ((u64_fn)(void*)zero_widen_u16)(0xDEADBEEF00000001ULL);
    int64_t r4 = ((u64_fn)(void*)zero_widen_i32)(0x00000000FFFFFFFFULL);
    int64_t r5 = ((u64_fn)(void*)zero_widen_u32)(0xDEADBEEF00000001ULL);
    int64_t r6 = ((u64_fn)(void*)zero_widen_bool)(0xDEADBEEF00000001ULL);
    int64_t r7 = ((u64_fn)(void*)zero_widen_bool)(0xDEADBEEF00000000ULL);
    int64_t r8 = ((u64_fn)(void*)zero_id_i16_to_i64)(0xDEADBEEF0000FFFFULL);
    int64_t c0 = zero_widen_i16((int16_t)-1);
    int64_t c1 = zero_widen_bool((_Bool)0);
    printf("%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld\n",
           (long long)r0, (long long)r1, (long long)r2, (long long)r3,
           (long long)r4, (long long)r5, (long long)r6, (long long)r7,
           (long long)r8, (long long)c0, (long long)c1);
    return 0;
}
"#;
    let out = run_c_elf_harness(
        &[
            &obj_i8,
            &obj_u8,
            &obj_i16,
            &obj_u16,
            &obj_i32,
            &obj_u32,
            &obj_b,
            &obj_i16_id,
        ],
        c_src,
    );
    assert_eq!(out.trim(), "9,11,9,11,9,11,1,0,-1,9,0");
}

#[test]
fn g_w2e_harvest_reproducers_is_leap_year_and_write_sleb128_5_and_extern_c_elf() {
    let leap_src = r#"
pub fn is_leap_year(year: i16) -> bool {
    let y: i32 = year as i32;
    let rem4: i32 = y - (y / 4) * 4;
    let rem100: i32 = y - (y / 100) * 100;
    let rem400: i32 = y - (y / 400) * 400;
    if rem4 != 0 {
        false
    } else if rem100 != 0 {
        true
    } else {
        rem400 == 0
    }
}
"#;
    let sleb_src = r#"
pub fn write_sleb128_5(val: i32) -> i64 {
    let mut v: i64 = val as i64;
    let mut acc: i64 = 0;
    let mut i: i64 = 0;
    while i < 5 {
        let byte_lo: i64 = v & 127;
        let more: i64 = if i < 4 { 128 } else { 0 };
        acc = (acc << 8) | (byte_lo | more);
        v = v >> 7;
        i = i + 1;
    }
    acc
}
"#;
    let (_, opt_leap, lf_leap, obj_leap) = compile_src(leap_src);
    let (_, opt_sleb, lf_sleb, obj_sleb) = compile_src(sleb_src);
    check_z3_tv(&opt_leap, &obj_leap);
    check_z3_tv(&opt_sleb, &obj_sleb);

    assert_eq!(exec_scalar(&lf_leap, &[0xDEAD_BEEF_0000_07D0u64 as i64]), 1);
    assert_eq!(exec_scalar(&lf_leap, &[0xDEAD_BEEF_0000_076Cu64 as i64]), 0);
    assert_eq!(exec_scalar(&lf_leap, &[0xDEAD_BEEF_0000_FFFFu64 as i64]), 0);
    assert_eq!(exec_scalar(&lf_leap, &[0xDEAD_BEEF_0000_FFF8u64 as i64]), 1);

    let sleb_clean = exec_scalar(&lf_sleb, &[-1]);
    let sleb_dirty = exec_scalar(&lf_sleb, &[0xDEAD_BEEF_FFFF_FFFFu64 as i64]);
    let sleb_zero_hi = exec_scalar(&lf_sleb, &[0x0000_0000_FFFF_FFFFu64 as i64]);
    assert_eq!(sleb_dirty, sleb_clean);
    assert_eq!(sleb_zero_hi, sleb_clean);
    assert_ne!(sleb_clean, exec_scalar(&lf_sleb, &[0x1234_5678u64 as i64]));

    let c_src = r#"
#include <stdint.h>
#include <stdio.h>

typedef uint8_t (*leap_u64_fn)(uint64_t);
typedef int64_t (*sleb_u64_fn)(uint64_t);
extern uint8_t zero_is_leap_year(int16_t);
extern int64_t zero_write_sleb128_5(int32_t);

int main(void) {
    uint8_t l0 = ((leap_u64_fn)(void*)zero_is_leap_year)(0xDEADBEEF000007D0ULL);
    uint8_t l1 = ((leap_u64_fn)(void*)zero_is_leap_year)(0xDEADBEEF0000076CULL);
    uint8_t l2 = ((leap_u64_fn)(void*)zero_is_leap_year)(0xDEADBEEF0000FFFFULL);
    uint8_t l3 = zero_is_leap_year((int16_t)2024);
    int64_t s0 = zero_write_sleb128_5((int32_t)-1);
    int64_t s1 = ((sleb_u64_fn)(void*)zero_write_sleb128_5)(0x00000000FFFFFFFFULL);
    int64_t s2 = ((sleb_u64_fn)(void*)zero_write_sleb128_5)(0xDEADBEEFFFFFFFFFULL);
    printf("%u,%u,%u,%u,%lld,%lld,%lld\n",
           (unsigned)l0, (unsigned)l1, (unsigned)l2, (unsigned)l3,
           (long long)s0, (long long)s1, (long long)s2);
    return 0;
}
"#;
    let out = run_c_elf_harness(&[&obj_leap, &obj_sleb], c_src);
    let expected = format!("1,0,0,1,{sleb_clean},{sleb_clean},{sleb_clean}");
    assert_eq!(out.trim(), expected);
}

#[test]
fn g_w2e_stack_loaded_sub64_args_and_scratch_frame_and_i64_zero_overhead() {
    let stack8_src = r#"
pub fn sum_8_sub64(
    a0: i8,
    a1: u8,
    a2: i16,
    a3: u16,
    a4: i32,
    a5: u32,
    a6: bool,
    a7: i16,
) -> i64 {
    let b6: i64 = if a6 { 1000 } else { 0 };
    (a0 as i64)
        + (a1 as i64)
        + (a2 as i64)
        + (a3 as i64)
        + (a4 as i64)
        + (a5 as i64)
        + b6
        + (a7 as i64)
}
"#;
    let (_, opt_s8, lf_s8, obj_s8) = compile_src(stack8_src);
    check_z3_tv(&opt_s8, &obj_s8);

    let dirty_args = [
        0xDEAD_BEEF_0000_00FFu64 as i64, // i8(-1) = -1
        0xDEAD_BEEF_0000_0001u64 as i64, // u8(1) = +1
        0xDEAD_BEEF_0000_FFFFu64 as i64, // i16(-1) = -1
        0xDEAD_BEEF_0000_0002u64 as i64, // u16(2) = +2
        0x0000_0000_FFFF_FFFEu64 as i64, // i32(-2) = -2
        0xDEAD_BEEF_0000_0005u64 as i64, // u32(5) = +5
        0xDEAD_BEEF_0000_0000u64 as i64, // stack arg 6: bool(false) = 0
        0xDEAD_BEEF_0000_FFF6u64 as i64, // stack arg 7: i16(-10) = -10
    ];
    let sum_false = exec_scalar(&lf_s8, &dirty_args);
    assert_eq!(sum_false, -1 + 1 - 1 + 2 - 2 + 5 + 0 - 10);
    assert_ne!(sum_false, 994);

    let mut dirty_true = dirty_args;
    dirty_true[6] = 0xDEAD_BEEF_0000_0001u64 as i64;
    let sum_true = exec_scalar(&lf_s8, &dirty_true);
    assert_eq!(sum_true, -1 + 1 - 1 + 2 - 2 + 5 + 1000 - 10);

    let c_src = r#"
#include <stdint.h>
#include <stdio.h>

typedef int64_t (*s8_u64_fn)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
extern int64_t zero_sum_8_sub64(int8_t, uint8_t, int16_t, uint16_t, int32_t, uint32_t, _Bool, int16_t);

int main(void) {
    int64_t d0 = ((s8_u64_fn)(void*)zero_sum_8_sub64)(
        0xDEADBEEF000000FFULL, 0xDEADBEEF00000001ULL,
        0xDEADBEEF0000FFFFULL, 0xDEADBEEF00000002ULL,
        0x00000000FFFFFFFEULL, 0xDEADBEEF00000005ULL,
        0xDEADBEEF00000000ULL, 0xDEADBEEF0000FFF6ULL);
    int64_t d1 = ((s8_u64_fn)(void*)zero_sum_8_sub64)(
        0xDEADBEEF000000FFULL, 0xDEADBEEF00000001ULL,
        0xDEADBEEF0000FFFFULL, 0xDEADBEEF00000002ULL,
        0x00000000FFFFFFFEULL, 0xDEADBEEF00000005ULL,
        0xDEADBEEF00000001ULL, 0xDEADBEEF0000FFF6ULL);
    int64_t c0 = zero_sum_8_sub64(-1, 1, -1, 2, -2, 5, 1, -10);
    printf("%lld,%lld,%lld\n", (long long)d0, (long long)d1, (long long)c0);
    return 0;
}
"#;
    let out = run_c_elf_harness(&[&obj_s8], c_src);
    assert_eq!(out.trim(), "-6,994,994");

    // Scratch-frame function with sub-64-bit i16 and bool params: passes TCB + dirty upper bits.
    let mut f_sf = Function::new("scratch_sub64_norm");
    let r = f_sf.root_region;
    let p_x = f_sf.add_param("x", ElemTy::I16, ElemTy::I16.natural_domain());
    let p_b = f_sf.add_param("b", ElemTy::Bool, ElemTy::Bool.natural_domain());
    let cast_x = f_sf.push_node(
        r,
        ElemTy::I64,
        Op::Cast {
            val: p_x,
            to: ElemTy::I64,
            signed: true,
        },
    );
    let c100 = f_sf.push_node(r, ElemTy::I64, Op::ConstInt(100));
    let c0 = f_sf.push_node(r, ElemTy::I64, Op::ConstInt(0));
    let bonus = f_sf.push_node(
        r,
        ElemTy::I64,
        Op::Select {
            cond: p_b,
            t_val: c100,
            f_val: c0,
        },
    );
    let sum = f_sf.push_node(r, ElemTy::I64, Op::Add(cast_x, bonus));
    f_sf.return_tys = vec![ElemTy::I64];
    f_sf.set_results(r, vec![sum]);
    f_sf.validate().expect("validate scratch ir");

    let mut rm = RegMap {
        profile: PROF,
        frame_bytes: 64,
        peak_gprs: 5,
        peak_vecs: 1,
        ..RegMap::default()
    };
    let rx = PhysReg::gpr(4); // RDI (matches ABI arg 0 via pin_scratch_abi_reg_map)
    let rb = PhysReg::gpr(3); // RSI (matches ABI arg 1 via pin_scratch_abi_reg_map)
    let rc = PhysReg::gpr(2);
    let rd = PhysReg::gpr(1);
    let rret = PhysReg::gpr(0); // RAX (no body NopMarker move in emit_ret_vals)
    rm.assignments.insert(p_x, rx);
    rm.assignments.insert(p_b, rb);
    rm.assignments.insert(cast_x, rx);
    rm.assignments.insert(c100, rc);
    rm.assignments.insert(c0, rd);
    rm.assignments.insert(bonus, rc);
    rm.assignments.insert(sum, rret);

    let lf_sf = LoweredFunction {
        name: f_sf.name.clone(),
        profile: PROF,
        primary_class: SelectedClass::Scalar64,
        reg_map: rm,
        blocks: vec![LoweredBlock {
            id: 0,
            region: r,
            align16: false,
            is_loop_header: false,
            instrs: vec![
                LoweredInstr {
                    op: LoweredOp::Store {
                        buf: u8::MAX,
                        idx: None,
                        disp: 0,
                        src: rx,
                        elem_ty: ElemTy::I64,
                        vec_lanes: 0,
                    },
                    class: SelectedClass::Scalar64,
                    source_node: None,
                    witness_op: MachineOp::Store {
                        buf: u8::MAX,
                        idx: MachineOperand::Imm(0),
                        src: rx,
                        elem_ty: ElemTy::I64,
                    },
                },
                LoweredInstr {
                    op: LoweredOp::Load {
                        dst: rx,
                        buf: u8::MAX,
                        idx: None,
                        disp: 0,
                        elem_ty: ElemTy::I64,
                        vec_lanes: 0,
                    },
                    class: SelectedClass::Scalar64,
                    source_node: None,
                    witness_op: MachineOp::Load {
                        dst: rx,
                        buf: u8::MAX,
                        idx: MachineOperand::Imm(0),
                        elem_ty: ElemTy::I64,
                    },
                },
                LoweredInstr {
                    op: LoweredOp::Mov {
                        dst: rc,
                        src: MachineOperand::Imm(100),
                    },
                    class: SelectedClass::Scalar64,
                    source_node: Some(c100),
                    witness_op: MachineOp::Mov {
                        dst: rc,
                        src: MachineOperand::Imm(100),
                    },
                },
                LoweredInstr {
                    op: LoweredOp::Mov {
                        dst: rd,
                        src: MachineOperand::Imm(0),
                    },
                    class: SelectedClass::Scalar64,
                    source_node: Some(c0),
                    witness_op: MachineOp::Mov {
                        dst: rd,
                        src: MachineOperand::Imm(0),
                    },
                },
                LoweredInstr {
                    op: LoweredOp::Select {
                        dst: rc,
                        cond: rb,
                        t_val: rc,
                        f_val: rd,
                        elem_ty: ElemTy::I64,
                        cond_is_mask: false,
                    },
                    class: SelectedClass::Scalar64,
                    source_node: Some(bonus),
                    witness_op: MachineOp::Select {
                        dst: rc,
                        cond: rb,
                        t_val: rc,
                        f_val: rd,
                    },
                },
                LoweredInstr {
                    op: LoweredOp::Alu {
                        kind: AluKind::Add,
                        dst: rret,
                        lhs: rx,
                        rhs: MachineOperand::Reg(rc),
                        elem_ty: ElemTy::I64,
                    },
                    class: SelectedClass::Scalar64,
                    source_node: Some(sum),
                    witness_op: MachineOp::Alu {
                        kind: AluKind::Add,
                        dst: rret,
                        lhs: rx,
                        rhs: MachineOperand::Reg(rc),
                        width_bits: 64,
                    },
                },
                LoweredInstr {
                    op: LoweredOp::Ret { vals: vec![rret] },
                    class: SelectedClass::Scalar64,
                    source_node: None,
                    witness_op: MachineOp::Ret { vals: vec![rret] },
                },
            ],
        }],
        scalar_param_regs: vec![rx, rb],
        scalar_param_tys: vec![ElemTy::I16, ElemTy::Bool],
        buf_count: 0,
        buf_elems: vec![],
        buf_lanes: vec![],
        buf_block_bytes: vec![],
        buf_readonly: vec![],
        buf_dyn_len: vec![],
        return_tys: vec![ElemTy::I64],
        packed_info: None,
        has_theta: false,
    };
    let obj_sf = compile_x86_64_object(&lf_sf).expect("compile scratch object");
    verify_elf64_object(&obj_sf.elf_bytes).expect("verify scratch elf");
    let mut sw_sf = SafetyWitness {
        function_name: f_sf.name.clone(),
        ..SafetyWitness::default()
    };
    sw_sf.regions.insert(
        r,
        RegionInvariant {
            region: r,
            entry_state: ReducedState::top(),
            exit_state: ReducedState::top(),
            loop_invariant: None,
        },
    );
    let m_sf = RvsdgModule::single(f_sf.clone());
    verify_all(
        &m_sf,
        &m_sf,
        &sw_sf,
        &zero::ir::RewriteTrace::default(),
        &obj_sf.witness,
    )
    .expect("tcb::verify_all on scratch-frame sub64 function");
    assert_eq!(
        exec_scalar(
            &lf_sf,
            &[
                0xDEAD_BEEF_0000_FFFFu64 as i64,
                0xDEAD_BEEF_0000_0000u64 as i64
            ]
        ),
        -1
    );
    assert_eq!(
        exec_scalar(
            &lf_sf,
            &[
                0xDEAD_BEEF_0000_FFFFu64 as i64,
                0xDEAD_BEEF_0000_0001u64 as i64
            ]
        ),
        99
    );

    // 64-bit leaf kernel must emit ZERO movsx/movsxd/movzx instructions.
    let (_, _, _, obj_u64) =
        compile_src("pub fn leaf_i64_u64(a: u64, b: i64) -> i64 { (a as i64) + b }");
    let has_sub64_ext = obj_u64
        .code_bytes
        .windows(2)
        .any(|w| matches!(w, [0x0F, 0xB6] | [0x0F, 0xB7] | [0x0F, 0xBE] | [0x0F, 0xBF]))
        || obj_u64.code_bytes.contains(&0x63);
    assert!(
        !has_sub64_ext,
        "64-bit leaf kernel must emit 0 movsx/movzx/movsxd opcodes, got {:02x?}",
        obj_u64.code_bytes
    );
    let _ = ValueDomain::top();
}
