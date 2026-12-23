// Copyright 2026 BlindLabs
//! End-to-end tests for the native Apple M2 Max G14X AGX GPU target (`src/asm/agx/`),
//! Rattle `.rt` AGX compilation/interpretation, and unified `zero` CLI routing.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use zero::asm::agx::{
    AGX_SR_GID_X, AGX_SR_LANE_ID, AGX_SR_TG_ID_X, AgxInsn, BITOP_LUT_AND, BITOP_LUT_OR,
    BITOP_LUT_XOR, FAT_MAGIC_BE, SHIFT_MODE_IMM_LEFT, build_agx_binarch,
    compile_rvsdg_to_agx_g14x, decode_agx_insn, disassemble_agx_code, encode_agx_bitop,
    encode_agx_device_load, encode_agx_device_store, encode_agx_fadd32, encode_agx_ffma32,
    encode_agx_fmul32, encode_agx_get_sr, encode_agx_iadd, encode_agx_imad, encode_agx_imul,
    encode_agx_ishl, encode_agx_isub, encode_agx_stop, encode_agx_trap, encode_agx_wait,
    encode_g14x_alu8, eval_agx_binarch_vec2, eval_agx_g14x, eval_agx_g14x_buffers,
    eval_agx_g14x_vec2, format_agx_disasm, locate_agx_code, lower_zmtl_to_agx_g14x,
    patch_agx_binarch_op, splitmix64_next, verify_agx_single_axiom_parity,
};
use zero::cli::icf_cli::verify_icf_bytes;
use zero::fe::rattle::{
    compile_rattle_to_agx, eval_rattle_on_agx, is_agx_target,
};
use zero::ir::{ElemTy, Function, Op, ValueDomain};
use zero::tv::universal_compiler::eval_rvsdg_scalar_i64;

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "zero_agx_target_test_{tag}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).expect("create temp dir");
        Self(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn hex_to_bytes(hex: &str) -> Vec<u8> {
    assert_eq!(hex.len() % 2, 0);
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("valid hex"))
        .collect()
}

fn build_mobius_peak6_rvsdg() -> Function {
    // mobiusPeak6(r) = let r2 = r * r in r2 * (r2 * r2)
    let mut f = Function::new("mobiusPeak6");
    let root = f.root_region;
    f.return_tys.push(ElemTy::I64);
    let r = f.add_param("r", ElemTy::I64, ValueDomain::top());
    let r2 = f.push_node(root, ElemTy::I64, Op::Mul(r, r));
    let r4 = f.push_node(root, ElemTy::I64, Op::Mul(r2, r2));
    let r6 = f.push_node(root, ElemTy::I64, Op::Mul(r2, r4));
    f.set_results(root, vec![r6]);
    f.validate().expect("mobiusPeak6 valid");
    f
}

fn build_q12_max_sum_rvsdg() -> Function {
    // q12MaxSum(k) = k * (8192 * 2)
    let mut f = Function::new("q12MaxSum");
    let root = f.root_region;
    f.return_tys.push(ElemTy::I64);
    let k = f.add_param("k", ElemTy::I64, ValueDomain::top());
    let c8192 = f.push_node(root, ElemTy::I64, Op::ConstInt(8192));
    let c2 = f.push_node(root, ElemTy::I64, Op::ConstInt(2));
    let scale = f.push_node(root, ElemTy::I64, Op::Mul(c8192, c2));
    let prod = f.push_node(root, ElemTy::I64, Op::Mul(k, scale));
    f.set_results(root, vec![prod]);
    f.validate().expect("q12MaxSum valid");
    f
}

fn build_mixed_arith_rvsdg() -> Function {
    // mix(a, b) = ((a + b) ^ (a - b)) * 3 + (a & b)
    let mut f = Function::new("mix_arith");
    let root = f.root_region;
    f.return_tys.push(ElemTy::I64);
    let a = f.add_param("a", ElemTy::I64, ValueDomain::top());
    let b = f.add_param("b", ElemTy::I64, ValueDomain::top());
    let s = f.push_node(root, ElemTy::I64, Op::Add(a, b));
    let d = f.push_node(root, ElemTy::I64, Op::Sub(a, b));
    let x = f.push_node(root, ElemTy::I64, Op::BitXor(s, d));
    let c3 = f.push_node(root, ElemTy::I64, Op::ConstInt(3));
    let m = f.push_node(root, ElemTy::I64, Op::Mul(x, c3));
    let n = f.push_node(root, ElemTy::I64, Op::BitAnd(a, b));
    let o = f.push_node(root, ElemTy::I64, Op::Add(m, n));
    f.set_results(root, vec![o]);
    f.validate().expect("mix_arith valid");
    f
}

#[test]
fn replay_all_five_m2_max_hardware_verified_vectors() {
    let a = [100u32, 200, 300, 400];
    let b = [30u32, 50, 70, 90];

    // 1. agx_add_u32: raw hardware word 0e01c4022c000000
    let mut add_code = hex_to_bytes("0e01c4022c000000");
    assert_eq!(add_code.as_slice(), &encode_g14x_alu8("iadd").expect("iadd"));
    add_code.extend_from_slice(&encode_agx_stop());
    let add_out = eval_agx_g14x_vec2(&add_code, &a, &b).expect("eval agx_add_u32");
    assert_eq!(add_out, vec![130, 250, 370, 490]);

    // 2. agx_isub_u32: raw hardware word 0e01c04a2c000000
    let mut sub_code = hex_to_bytes("0e01c04a2c000000");
    assert_eq!(sub_code.as_slice(), &encode_g14x_alu8("isub").expect("isub"));
    sub_code.extend_from_slice(&encode_agx_stop());
    let sub_out = eval_agx_g14x_vec2(&sub_code, &a, &b).expect("eval agx_isub_u32");
    assert_eq!(sub_out, vec![70, 150, 230, 310]);
    assert_ne!(add_out, sub_out);

    // 3. agx_xor_u32: raw hardware word 7e01c40a6c003800
    let mut xor_code = hex_to_bytes("7e01c40a6c003800");
    assert_eq!(xor_code.as_slice(), &encode_g14x_alu8("xor").expect("xor"));
    xor_code.extend_from_slice(&encode_agx_stop());
    let xor_out = eval_agx_g14x_vec2(&xor_code, &a, &b).expect("eval agx_xor_u32");
    assert_eq!(xor_out, vec![122, 250, 362, 458]);
    assert_ne!(xor_out, add_out);

    // Verify MTLBinaryArchive build -> locate -> patch -> eval round-trip
    let add_binarch = build_agx_binarch(&add_code);
    assert_eq!(u32::from_be_bytes(add_binarch[0..4].try_into().unwrap()), FAT_MAGIC_BE);
    let span = locate_agx_code(&add_binarch).expect("locate binarch");
    assert_eq!(span.size, add_code.len());
    assert_eq!(eval_agx_binarch_vec2(&add_binarch, &a, &b).expect("eval add binarch"), add_out);

    let (sub_binarch, patch_off, patch_bytes) =
        patch_agx_binarch_op(&add_binarch, "isub").expect("patch isub");
    assert_eq!(patch_off, span.file_off);
    assert_eq!(patch_bytes, encode_g14x_alu8("isub").unwrap());
    assert_eq!(eval_agx_binarch_vec2(&sub_binarch, &a, &b).expect("eval sub binarch"), sub_out);

    let (xor_binarch, _, _) = patch_agx_binarch_op(&add_binarch, "xor").expect("patch xor");
    assert_eq!(eval_agx_binarch_vec2(&xor_binarch, &a, &b).expect("eval xor binarch"), xor_out);

    // 4. mobiusPeak6 (ZMTL0001 + ZICF0001 -> G14X)
    let mobius = build_mobius_peak6_rvsdg();
    let mob_art = compile_rvsdg_to_agx_g14x(&mobius, b"mobiusPeak6", true)
        .expect("compile mobiusPeak6 with Z3 ICF");
    assert!(mob_art.z3_certified);
    verify_icf_bytes(&mob_art.zmtl_bundled, Some(b"mobiusPeak6")).expect("verify mobiusPeak6 ICF");
    let (mob_g14x, mob_binarch, mob_insns) =
        lower_zmtl_to_agx_g14x(&mob_art.zmtl_bundled).expect("lower mobiusPeak6 ZMTL->G14X");
    assert_eq!(mob_g14x, mob_art.agx_code);
    assert!(mob_insns > 0);
    assert!(locate_agx_code(&mob_binarch).is_ok());
    let mob_inputs = [1u32, 2, 17, 33];
    let mob_got: Vec<u32> = mob_inputs
        .iter()
        .map(|&r| eval_agx_g14x(&mob_g14x, &[r]).expect("eval mobiusPeak6"))
        .collect();
    assert_eq!(mob_got, vec![1, 64, 24_137_569, 1_291_467_969]);

    // 5. q12MaxSum (ZMTL0001 + ZICF0001 -> G14X)
    let q12 = build_q12_max_sum_rvsdg();
    let q12_art = compile_rvsdg_to_agx_g14x(&q12, b"q12MaxSum", true)
        .expect("compile q12MaxSum with Z3 ICF");
    assert!(q12_art.z3_certified);
    verify_icf_bytes(&q12_art.zmtl_bundled, Some(b"q12MaxSum")).expect("verify q12MaxSum ICF");
    let (q12_g14x, _, q12_insns) =
        lower_zmtl_to_agx_g14x(&q12_art.zmtl_bundled).expect("lower q12MaxSum ZMTL->G14X");
    assert_eq!(q12_g14x, q12_art.agx_code);
    assert!(q12_insns > 0);
    let q12_inputs = [0u32, 256, 512, 1024];
    let q12_got: Vec<u32> = q12_inputs
        .iter()
        .map(|&k| eval_agx_g14x(&q12_g14x, &[k]).expect("eval q12MaxSum"))
        .collect();
    assert_eq!(q12_got, vec![0, 4_194_304, 8_388_608, 16_777_216]);
}

#[test]
fn agx_isa_full_opcode_encoding_and_buffer_eval() {
    let mut prog = Vec::new();
    prog.extend_from_slice(&encode_agx_get_sr(1, AGX_SR_GID_X).unwrap());
    prog.extend_from_slice(&encode_agx_get_sr(6, AGX_SR_LANE_ID).unwrap());
    prog.extend_from_slice(&encode_agx_get_sr(7, AGX_SR_TG_ID_X).unwrap());
    prog.extend_from_slice(&encode_agx_device_load(2, 0, 0, 1).unwrap());
    prog.extend_from_slice(&encode_agx_device_load(3, 1, 0, 1).unwrap());
    prog.extend_from_slice(&encode_agx_wait(0));
    prog.extend_from_slice(&encode_agx_iadd(4, 2, 3).unwrap());
    prog.extend_from_slice(&encode_agx_isub(5, 4, 3).unwrap());
    prog.extend_from_slice(&encode_agx_imul(8, 2, 3).unwrap());
    prog.extend_from_slice(&encode_agx_imad(9, 2, 3, 5).unwrap());
    prog.extend_from_slice(&encode_agx_ishl(10, 2, 0, SHIFT_MODE_IMM_LEFT, 2).unwrap());
    prog.extend_from_slice(&encode_agx_bitop(11, 2, 3, BITOP_LUT_AND).unwrap());
    prog.extend_from_slice(&encode_agx_bitop(12, 2, 3, BITOP_LUT_OR).unwrap());
    prog.extend_from_slice(&encode_agx_bitop(13, 2, 3, BITOP_LUT_XOR).unwrap());
    prog.extend_from_slice(&encode_agx_device_store(9, 2, 0, 1).unwrap());
    prog.extend_from_slice(&encode_agx_stop());

    let decoded = disassemble_agx_code(&prog);
    assert_eq!(decoded.len(), 16);
    let text = format_agx_disasm(&prog);
    for kw in ["get_sr", "device_load", "wait", "iadd", "isub", "imul", "imad", "ishl", "bitop", "device_store", "stop"] {
        assert!(text.contains(kw), "disasm missing {kw}:\n{text}");
    }

    let in0 = [1u32, 2, 3, 4, 5];
    let in1 = [10u32, 20, 30, 40, 50];
    let out = eval_agx_g14x_buffers(&prog, &[(0, &in0), (1, &in1)], 2, 5).expect("buffer eval");
    assert_eq!(out, vec![11, 42, 93, 164, 255]);

    // FP32 G14X instructions: fadd32, fmul32, ffma32
    let mut fp_prog = Vec::new();
    fp_prog.extend_from_slice(&encode_agx_fadd32(3, 0, 1).unwrap());
    fp_prog.extend_from_slice(&encode_agx_fmul32(4, 3, 2).unwrap());
    fp_prog.extend_from_slice(&encode_agx_ffma32(0, 0, 1, 4).unwrap());
    fp_prog.extend_from_slice(&encode_agx_stop());
    let (a, b, c) = (1.5f32, 2.5f32, 3.0f32);
    let bits = eval_agx_g14x(&fp_prog, &[a.to_bits(), b.to_bits(), c.to_bits()]).expect("fp eval");
    let expected = a.mul_add(b, (a + b) * c);
    assert_eq!(bits, expected.to_bits());
}

#[test]
fn rattle_end_to_end_agx_single_axiom_law_64_vectors() {
    let dir = TempDir::new("rattle_e2e");
    let rt_path = dir.path().join("kernel.rt");
    let rt_src = "\
#![dialect(Rust)]
pub fn agx_mix(a: u64, b: u64) -> u64 {
    let s = a + b;
    let d = a - b;
    ((s ^ d) * 3) + (a & b)
}
";
    fs::write(&rt_path, rt_src).expect("write kernel.rt");
    assert!(is_agx_target("agx"));
    assert!(is_agx_target("metal-agx"));
    assert!(is_agx_target("apple-m2-max-agx"));
    assert!(!is_agx_target("x86_64-unknown-linux-musl"));

    let out_agx = dir.path().join("kernel.agx");
    let art = compile_rattle_to_agx(&rt_path, Some(&out_agx), true)
        .expect("compile .rt to AGX with Z3 ICF");
    assert!(art.staged.directive_stripped);
    assert!(art.agx.z3_certified);
    assert_eq!(art.output_bytes, art.agx.agx_code.len());
    assert_eq!(fs::read(&out_agx).unwrap(), art.agx.agx_code);
    verify_icf_bytes(&art.agx.zmtl_bundled, Some(rt_src.as_bytes())).expect("ZICF0001 verified");

    // Verify original .rt file untouched
    assert_eq!(fs::read_to_string(&rt_path).unwrap(), rt_src);

    // 64 SplitMix64 vectors verifying Single Axiom Law parity across RVSDG, Metal, and AGX
    let rvsdg = build_mixed_arith_rvsdg();
    let mut rng = 0xDEAD_BEEF_1234_5678u64;
    let mut samples = Vec::with_capacity(64);
    for _ in 0..64 {
        samples.push(vec![splitmix64_next(&mut rng) as u32, splitmix64_next(&mut rng) as u32]);
    }
    verify_agx_single_axiom_parity(&rvsdg, &art.agx.agx_code, &art.agx.zmtl_bytes, &samples)
        .expect("64-vector Single Axiom Law parity");

    let r1 = eval_rattle_on_agx(&rt_path, &[101, 29]).expect("eval s1");
    let r2 = eval_rattle_on_agx(&rt_path, &[102, 29]).expect("eval s2");
    assert_ne!(r1, r2, "counterfactual input must change output");
    assert_eq!(r1, eval_rvsdg_scalar_i64(&rvsdg, &[101, 29]).unwrap() as u32);
    assert_eq!(r2, eval_rvsdg_scalar_i64(&rvsdg, &[102, 29]).unwrap() as u32);
}

#[test]
fn native_zero_cli_routes_rs_and_rt_to_agx_target() {
    let dir = TempDir::new("cli_routes");
    let rt_path = dir.path().join("mix.rt");
    let rs_path = dir.path().join("mix.rs");
    let out_agx = dir.path().join("mix.agx");
    let out_bin = dir.path().join("mix.binarch");
    let src_body = "\
pub fn mix_cli(a: u64, b: u64) -> u64 {
    let r2 = a * b;
    (r2 + a) ^ b
}
";
    fs::write(&rt_path, format!("#![dialect(Rust)]\n{src_body}")).expect("write mix.rt");
    fs::write(&rs_path, src_body).expect("write mix.rs");

    let zero_bin = env!("CARGO_BIN_EXE_zero-cli");

    // 1. zero compile <file.rs> --target agx --emit-agx <out.agx> --tv
    let c_rs = Command::new(zero_bin)
        .args(["compile", rs_path.to_str().unwrap(), "--target", "agx", "--emit-agx", out_agx.to_str().unwrap(), "--tv"])
        .output()
        .expect("run zero compile rs");
    assert!(c_rs.status.success(), "stderr: {}", String::from_utf8_lossy(&c_rs.stderr));
    let rs_stdout = String::from_utf8_lossy(&c_rs.stdout);
    assert!(rs_stdout.contains("COMPILED_AGX") && rs_stdout.contains("z3_icf=true"), "stdout: {rs_stdout}");
    let raw_agx = fs::read(&out_agx).expect("read mix.agx");
    assert_eq!(eval_agx_g14x(&raw_agx, &[7, 11]).expect("exec emitted agx"), ((7 * 11) + 7) ^ 11);

    // 2. zero compile <file.rt> --target metal-agx --emit-agx <out.binarch> --tv
    let c_rt = Command::new(zero_bin)
        .args(["compile", rt_path.to_str().unwrap(), "--target", "metal-agx", "--emit-agx", out_bin.to_str().unwrap(), "--tv"])
        .output()
        .expect("run zero compile rt");
    assert!(c_rt.status.success(), "stderr: {}", String::from_utf8_lossy(&c_rt.stderr));
    let rt_stdout = String::from_utf8_lossy(&c_rt.stdout);
    assert!(rt_stdout.contains("format=binarch") && rt_stdout.contains("z3_icf=true"), "stdout: {rt_stdout}");
    let binarch = fs::read(&out_bin).expect("read mix.binarch");
    assert!(locate_agx_code(&binarch).is_ok());

    // 3. zero verify <file.rt> --target apple-m2-max-agx --tv
    let v_rt = Command::new(zero_bin)
        .args(["verify", rt_path.to_str().unwrap(), "--target", "apple-m2-max-agx", "--tv"])
        .output()
        .expect("run zero verify rt");
    assert!(v_rt.status.success(), "stderr: {}", String::from_utf8_lossy(&v_rt.stderr));
    let v_stdout = String::from_utf8_lossy(&v_rt.stdout);
    assert!(v_stdout.contains("VERIFIED_AGX") && v_stdout.contains("parity_samples=32"), "stdout: {v_stdout}");
}

#[test]
fn fail_closed_negative_knockouts() {
    // 1. Truncated / bad MTLBinaryArchive magic
    assert!(locate_agx_code(&[]).is_err());
    assert!(locate_agx_code(b"NOT_FAT!").is_err());
    let valid_bin = build_agx_binarch(&encode_agx_stop());
    assert!(locate_agx_code(&valid_bin[..valid_bin.len() / 2]).is_err());

    // 2. Bad / unbundled / tampered ZMTL0001
    assert!(lower_zmtl_to_agx_g14x(b"BADMAGIC00000000").is_err());
    let q12 = build_q12_max_sum_rvsdg();
    let unbundled = compile_rvsdg_to_agx_g14x(&q12, b"q12", false).expect("unbundled");
    assert!(!unbundled.z3_certified);
    assert!(lower_zmtl_to_agx_g14x(&unbundled.zmtl_bundled).is_err(), "unbundled ZMTL must fail closed");

    let bundled = compile_rvsdg_to_agx_g14x(&q12, b"q12", true).expect("bundled");
    let mut tampered = bundled.zmtl_bundled.clone();
    tampered[20] ^= 0x01;
    assert!(lower_zmtl_to_agx_g14x(&tampered).is_err(), "tampered ZICF0001 must fail closed");

    // 3. 1-bit mutated G14X ALU word changes execution output (or fails closed)
    let mut orig = hex_to_bytes("0e01c4022c000000");
    orig.extend_from_slice(&encode_agx_stop());
    let orig_out = eval_agx_g14x_vec2(&orig, &[100, 200], &[30, 50]).expect("orig add");
    let mut mutated = orig.clone();
    mutated[3] ^= 0x40; // flip sub bit
    let mut_out = eval_agx_g14x_vec2(&mutated, &[100, 200], &[30, 50]).expect("mutated");
    assert_ne!(mut_out, orig_out, "1-bit ALU mutation must change output");

    // 4. Trap instruction halts fail-closed
    let trap = encode_agx_trap();
    assert!(matches!(decode_agx_insn(&trap, 0), (2, AgxInsn::Trap)));
    assert!(eval_agx_g14x(&trap, &[1, 2]).is_err());

    // 5. Missing stop / unmapped opcode fails closed
    assert!(eval_agx_g14x(&hex_to_bytes("0e01c4022c000000"), &[1, 2]).is_err());
    assert!(eval_agx_g14x(&[0xff, 0xff], &[1, 2]).is_err());
}
