// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! End-to-end tests for the mechanical RVSDG -> multi-target `IsCompiledFrom`
//! certification pipeline (`AArch64` `ELF64` `.note.zero.icf` + `Wasm32`
//! `"zero.icf"` with production local declarations), including Kill-Switch K2
//! hardening tests (strict ELF64 `.text` extraction, Trojan-ELF knockout, and
//! linear-size `let`-bound doubling DAG).

use zero::cli::icf_cli::{IcfContainer, verify_icf_bytes, verify_icf_bytes_with_cert};
use zero::ir::{CmpKind, ElemTy, Function, Op, ValueDomain};
use zero::tv::aarch64_tv::{
    emit_a64_add, emit_a64_add_imm, emit_a64_add_sp_imm, emit_a64_eor, emit_a64_ldp_sp_off,
    emit_a64_movz, emit_a64_mul, emit_a64_ret, emit_a64_stp_sp_off, emit_a64_sub,
    emit_a64_sub_sp_imm,
};
use zero::tv::arm64_machine::build_minimal_macho_arm64;
use zero::tv::formal_isa::{
    AppleMetal4Isa, Arm64NeonIsa, FormalTargetIsa, Wasm32SimdIsa, X86_64Avx2Isa,
};
use zero::tv::icf_pipeline::{
    certify_aarch64_from_rvsdg, certify_rvsdg_all_formal_isas, certify_rvsdg_on_formal_isa,
    certify_wasm32_from_rvsdg, extract_elf64_text_and_machine, lower_rvsdg_to_canonical_spec,
    verify_bundled_container,
};
use zero::tv::is_compiled_from::{
    ELF64_CLASS_64, ELF64_DATA_LSB, ELF64_ICF_TOTAL_LEN, ELF64_MAGIC, ELF64_MIN_HDR_LEN,
    IcfTarget, IsCompiledFromCert, append_elf64_icf_note, append_macho_icf_trailer,
    append_wasm_icf_section, append_zmtl_icf_trailer,
};
use zero::tv::metal_machine::{MetalOp, build_zmtl_container};
use zero::tv::wasm32_tv::{
    build_wasm32_i64_module_with_locals, decode_uleb128, encode_sleb128_i64, encode_uleb128,
};

/// Exact production local header from `src/asm/wasm32/verify.rs:74`.
const PROD_LOCALS: [u8; 9] = [0x04, 32, 0x7E, 32, 0x7B, 2, 0x7F, 64, 0x7E];

/// ELF64 `e_machine` constants.
const EM_X86_64: u16 = 62;
const EM_AARCH64: u16 = 183;

/// ELF64 section header constants.
const SHT_PROGBITS: u32 = 1;
const SHT_STRTAB: u32 = 3;
const SHF_ALLOC: u64 = 0x2;
const SHF_EXECINSTR: u64 = 0x4;

fn concat_words(words: &[[u8; 4]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for word in words {
        out.extend_from_slice(word);
    }
    out
}

fn push_shdr(
    out: &mut Vec<u8>,
    sh_name: u32,
    sh_type: u32,
    sh_flags: u64,
    sh_offset: u64,
    sh_size: u64,
    sh_addralign: u64,
) {
    let mut sh = [0u8; 64];
    sh[0..4].copy_from_slice(&sh_name.to_le_bytes());
    sh[4..8].copy_from_slice(&sh_type.to_le_bytes());
    sh[8..16].copy_from_slice(&sh_flags.to_le_bytes());
    sh[24..32].copy_from_slice(&sh_offset.to_le_bytes());
    sh[32..40].copy_from_slice(&sh_size.to_le_bytes());
    sh[48..56].copy_from_slice(&sh_addralign.to_le_bytes());
    out.extend_from_slice(&sh);
}

fn push_cstr(strtab: &mut Vec<u8>, name: &str) -> u32 {
    let off = strtab.len() as u32;
    strtab.extend_from_slice(name.as_bytes());
    strtab.push(0);
    off
}

fn build_elf64_sections(e_machine: u16, sections: &[(&str, u32, u64, &[u8])]) -> Vec<u8> {
    let mut buf = vec![0u8; ELF64_MIN_HDR_LEN];
    let mut strtab = vec![0u8];
    let mut meta: Vec<(u32, u32, u64, u64, u64)> = Vec::with_capacity(sections.len());

    for &(name, sh_type, sh_flags, data) in sections {
        let name_off = push_cstr(&mut strtab, name);
        let off = buf.len() as u64;
        buf.extend_from_slice(data);
        meta.push((name_off, sh_type, sh_flags, off, data.len() as u64));
    }

    let shstr_name = push_cstr(&mut strtab, ".shstrtab");
    let shstr_off = buf.len() as u64;
    let shstr_size = strtab.len() as u64;
    buf.extend_from_slice(&strtab);

    while buf.len() % 8 != 0 {
        buf.push(0);
    }
    let shoff = buf.len() as u64;
    let shnum = (1 + sections.len() + 1) as u16;
    let shstrndx = shnum - 1;

    // Section 0: SHT_NULL
    push_shdr(&mut buf, 0, 0, 0, 0, 0, 0);
    for (name_off, sh_type, sh_flags, off, size) in meta {
        push_shdr(&mut buf, name_off, sh_type, sh_flags, off, size, 4);
    }
    push_shdr(&mut buf, shstr_name, SHT_STRTAB, 0, shstr_off, shstr_size, 1);

    buf[0..4].copy_from_slice(&ELF64_MAGIC);
    buf[4] = ELF64_CLASS_64;
    buf[5] = ELF64_DATA_LSB;
    buf[6] = 1; // EV_CURRENT
    buf[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL
    buf[18..20].copy_from_slice(&e_machine.to_le_bytes());
    buf[20..24].copy_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
    buf[40..48].copy_from_slice(&shoff.to_le_bytes());
    buf[52..54].copy_from_slice(&(ELF64_MIN_HDR_LEN as u16).to_le_bytes());
    buf[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
    buf[60..62].copy_from_slice(&shnum.to_le_bytes());
    buf[62..64].copy_from_slice(&shstrndx.to_le_bytes());
    buf
}

fn build_aarch64_elf64(code_bytes: &[u8]) -> Vec<u8> {
    build_elf64_sections(
        EM_AARCH64,
        &[(".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, code_bytes)],
    )
}

fn push_local_get(body: &mut Vec<u8>, idx: u32) {
    body.push(0x20);
    encode_uleb128(idx, body);
}

fn push_local_set(body: &mut Vec<u8>, idx: u32) {
    body.push(0x21);
    encode_uleb128(idx, body);
}

fn push_i64_const(body: &mut Vec<u8>, val: i64) {
    body.push(0x42);
    encode_sleb128_i64(val, body);
}

fn mutate_first_wasm_opcode(wasm: &[u8], from_op: u8, to_op: u8) -> Vec<u8> {
    let mut out = wasm.to_vec();
    let mut pos = 8usize;
    while pos < out.len() {
        let sec_id = out[pos];
        pos += 1;
        let sec_len = decode_uleb128(&out, &mut pos).expect("valid section length") as usize;
        let sec_end = pos + sec_len;
        if sec_id == 10 {
            let mut spos = pos;
            let func_count = decode_uleb128(&out, &mut spos).expect("func count");
            let body_size = decode_uleb128(&out, &mut spos).expect("body size") as usize;
            let local_groups = decode_uleb128(&out, &mut spos).expect("local groups");
            assert_eq!(func_count, 1);
            assert!(body_size > 1);
            for _ in 0..local_groups {
                let run_len = decode_uleb128(&out, &mut spos).expect("local run len");
                assert!(run_len <= 1024);
                spos += 1;
            }
            let idx = out[spos..sec_end]
                .iter()
                .position(|&b| b == from_op)
                .expect("target opcode must exist");
            out[spos + idx] = to_op;
            return out;
        }
        pos = sec_end;
    }
    panic!("Wasm32 Code section not found");
}

/// Build RVSDG for `(p0 + p1) ^ p2`.
fn build_add_xor_rvsdg() -> Function {
    let mut func = Function::new("add_xor");
    let root = func.root_region;
    let p0 = func.add_param("p0", ElemTy::I64, ValueDomain::top());
    let p1 = func.add_param("p1", ElemTy::I64, ValueDomain::top());
    let p2 = func.add_param("p2", ElemTy::I64, ValueDomain::top());
    let sum = func.push_node(root, ElemTy::I64, Op::Add(p0, p1));
    let out = func.push_node(root, ElemTy::I64, Op::BitXor(sum, p2));
    func.return_tys = vec![ElemTy::I64];
    func.set_results(root, vec![out]);
    func
}

/// Build RVSDG for `p0 * p1 + 7`.
fn build_mul_add7_rvsdg() -> Function {
    let mut func = Function::new("mul_add7");
    let root = func.root_region;
    let p0 = func.add_param("p0", ElemTy::I64, ValueDomain::top());
    let p1 = func.add_param("p1", ElemTy::I64, ValueDomain::top());
    let prod = func.push_node(root, ElemTy::I64, Op::Mul(p0, p1));
    let c7 = func.push_node(root, ElemTy::I64, Op::ConstInt(7));
    let out = func.push_node(root, ElemTy::I64, Op::Add(prod, c7));
    func.return_tys = vec![ElemTy::I64];
    func.set_results(root, vec![out]);
    func
}

/// Build RVSDG for `(p0 - p1) * (p0 + p1)`.
fn build_diff_squares_rvsdg() -> Function {
    let mut func = Function::new("diff_squares");
    let root = func.root_region;
    let p0 = func.add_param("p0", ElemTy::I64, ValueDomain::top());
    let p1 = func.add_param("p1", ElemTy::I64, ValueDomain::top());
    let diff = func.push_node(root, ElemTy::I64, Op::Sub(p0, p1));
    let sum = func.push_node(root, ElemTy::I64, Op::Add(p0, p1));
    let out = func.push_node(root, ElemTy::I64, Op::Mul(diff, sum));
    func.return_tys = vec![ElemTy::I64];
    func.set_results(root, vec![out]);
    func
}

/// Build RVSDG exercising `BitAnd`, `BitOr`, `Shl`, `Ushr`, and negative `ConstInt`.
fn build_bitwise_shift_rvsdg() -> Function {
    let mut func = Function::new("bitwise_shift");
    let root = func.root_region;
    let p0 = func.add_param("p0", ElemTy::I64, ValueDomain::top());
    let p1 = func.add_param("p1", ElemTy::I64, ValueDomain::top());
    let and_n = func.push_node(root, ElemTy::I64, Op::BitAnd(p0, p1));
    let shr_n = func.push_node(root, ElemTy::I64, Op::Ushr(p0, p1));
    let or_n = func.push_node(root, ElemTy::I64, Op::BitOr(and_n, shr_n));
    let c3 = func.push_node(root, ElemTy::I64, Op::ConstInt(3));
    let shl_n = func.push_node(root, ElemTy::I64, Op::Shl(or_n, c3));
    let cm5 = func.push_node(root, ElemTy::I64, Op::ConstInt(-5));
    let out = func.push_node(root, ElemTy::I64, Op::Add(shl_n, cm5));
    func.return_tys = vec![ElemTy::I64];
    func.set_results(root, vec![out]);
    func
}

/// Build a 20-step doubling DAG: `v0 = p0; v_{k+1} = v_k + v_k`.
fn build_doubling_dag_rvsdg(steps: usize) -> Function {
    let mut func = Function::new("doubling_dag");
    let root = func.root_region;
    let mut cur = func.add_param("p0", ElemTy::I64, ValueDomain::top());
    for _ in 0..steps {
        cur = func.push_node(root, ElemTy::I64, Op::Add(cur, cur));
    }
    func.return_tys = vec![ElemTy::I64];
    func.set_results(root, vec![cur]);
    func
}

#[test]
fn test_mechanical_rvsdg_lowering_linear_let_specs() {
    assert_eq!(
        lower_rvsdg_to_canonical_spec(&build_add_xor_rvsdg()).expect("add_xor spec"),
        "(let ((rv0 (bvadd p0 p1))) (let ((rv1 (bvxor rv0 p2))) rv1))"
    );
    assert_eq!(
        lower_rvsdg_to_canonical_spec(&build_mul_add7_rvsdg()).expect("mul_add7 spec"),
        "(let ((rv0 (bvmul p0 p1))) (let ((rv1 #x0000000000000007)) (let ((rv2 (bvadd rv0 rv1))) rv2)))"
    );
    assert_eq!(
        lower_rvsdg_to_canonical_spec(&build_diff_squares_rvsdg()).expect("diff_squares spec"),
        "(let ((rv0 (bvsub p0 p1))) (let ((rv1 (bvadd p0 p1))) (let ((rv2 (bvmul rv0 rv1))) rv2)))"
    );
    assert_eq!(
        lower_rvsdg_to_canonical_spec(&build_bitwise_shift_rvsdg()).expect("bitwise_shift spec"),
        "(let ((rv0 (bvand p0 p1))) (let ((rv1 (bvlshr p0 (bvand p1 #x000000000000003f)))) (let ((rv2 (bvor rv0 rv1))) (let ((rv3 #x0000000000000003)) (let ((rv4 (bvshl rv2 (bvand rv3 #x000000000000003f)))) (let ((rv5 #xfffffffffffffffb)) (let ((rv6 (bvadd rv4 rv5))) rv6)))))))"
    );

    // 20-step doubling DAG stays strictly linear O(|V|) (< 4096 B vs > 7 MiB inline).
    let dag_spec = lower_rvsdg_to_canonical_spec(&build_doubling_dag_rvsdg(20))
        .expect("20-node doubling DAG must lower without exponential blowup");
    assert!(
        dag_spec.len() < 4096,
        "doubling DAG spec must stay < 4096 B, got {}",
        dag_spec.len()
    );
    assert!(dag_spec.contains("(let ((rv0 (bvadd p0 p0)))"));
    assert!(dag_spec.contains("(let ((rv19 (bvadd rv18 rv18))) rv19)"));

    // Identity function (0 op nodes) returns bare parameter symbol.
    let mut id_fn = Function::new("id");
    let id_root = id_fn.root_region;
    let id_p0 = id_fn.add_param("p0", ElemTy::I64, ValueDomain::top());
    id_fn.return_tys = vec![ElemTy::I64];
    id_fn.set_results(id_root, vec![id_p0]);
    assert_eq!(lower_rvsdg_to_canonical_spec(&id_fn).expect("id spec"), "p0");

    // Reject unsupported ops and non-i64 types fail-closed.
    let mut bad_op = Function::new("bad_op");
    let root = bad_op.root_region;
    let p0 = bad_op.add_param("p0", ElemTy::I64, ValueDomain::top());
    let neg = bad_op.push_node(root, ElemTy::I64, Op::Neg(p0));
    bad_op.return_tys = vec![ElemTy::I64];
    bad_op.set_results(root, vec![neg]);
    assert!(lower_rvsdg_to_canonical_spec(&bad_op).is_err());

    let mut bad_ty = Function::new("bad_ty");
    let r2 = bad_ty.root_region;
    let q0 = bad_ty.add_param("p0", ElemTy::I32, ValueDomain::top());
    bad_ty.return_tys = vec![ElemTy::I32];
    bad_ty.set_results(r2, vec![q0]);
    assert!(lower_rvsdg_to_canonical_spec(&bad_ty).is_err());
}

#[test]
fn test_cross_target_parity_add_xor() {
    let source = b"pub fn add_xor(p0: i64, p1: i64, p2: i64) -> i64 { (p0 + p1) ^ p2 }";
    let func = build_add_xor_rvsdg();

    let a64_code = concat_words(&[
        emit_a64_add(9, 0, 1),
        emit_a64_eor(0, 9, 2),
        emit_a64_ret(),
    ]);
    let a64_elf = build_aarch64_elf64(&a64_code);
    let (mach, text) = extract_elf64_text_and_machine(&a64_elf).expect("extract .text");
    assert_eq!(mach, EM_AARCH64);
    assert_eq!(text, a64_code.as_slice());

    let a64_receipt = certify_aarch64_from_rvsdg(&func, source, &a64_elf, &a64_code)
        .expect("AArch64 add_xor certification must succeed");
    assert!(a64_receipt.z3_unsat);
    assert!(a64_receipt.smt2_bytes > 200);
    assert_eq!(a64_receipt.cert.target, IcfTarget::Aarch64Neon);
    assert_eq!(a64_receipt.cert.smt2_bytes as usize, a64_receipt.smt2_bytes);
    assert_eq!(a64_receipt.bundled_bytes.len(), a64_elf.len() + ELF64_ICF_TOTAL_LEN);
    let a64_verified = verify_bundled_container(source, &a64_receipt.bundled_bytes)
        .expect("AArch64 bundled container must verify");
    assert_eq!(a64_verified, a64_receipt.cert);

    // Wasm32 using production LOCALS and scratch local index 3 (first declared i64 local).
    let mut wasm_body = Vec::new();
    push_local_get(&mut wasm_body, 0);
    push_local_get(&mut wasm_body, 1);
    wasm_body.push(0x7C); // i64.add
    push_local_set(&mut wasm_body, 3);
    push_local_get(&mut wasm_body, 3);
    push_local_get(&mut wasm_body, 2);
    wasm_body.push(0x85); // i64.xor
    wasm_body.push(0x0B); // end
    let wasm = build_wasm32_i64_module_with_locals(3, &PROD_LOCALS, &wasm_body);
    let wasm_receipt = certify_wasm32_from_rvsdg(&func, source, &wasm)
        .expect("Wasm32 add_xor certification must succeed");
    assert!(wasm_receipt.z3_unsat);
    assert!(wasm_receipt.smt2_bytes > 150);
    assert_eq!(wasm_receipt.cert.target, IcfTarget::Wasm32Simd128);
    assert_eq!(wasm_receipt.cert.smt2_bytes as usize, wasm_receipt.smt2_bytes);
    let wasm_verified = verify_bundled_container(source, &wasm_receipt.bundled_bytes)
        .expect("Wasm32 bundled container must verify");
    assert_eq!(wasm_verified, wasm_receipt.cert);

    // Same RVSDG source hash across both targets, distinct binary/target certs.
    assert_eq!(a64_verified.source_sha256, wasm_verified.source_sha256);
    assert_ne!(a64_verified.target, wasm_verified.target);
    assert_ne!(a64_verified.binary_sha256, wasm_verified.binary_sha256);
    assert_ne!(a64_verified.cert_sha256, wasm_verified.cert_sha256);
}

#[test]
fn test_cross_target_parity_mul_add7_and_diff_squares() {
    // 1. p0 * p1 + 7
    let src_mul = b"pub fn mul_add7(p0: i64, p1: i64) -> i64 { p0 * p1 + 7 }";
    let fn_mul = build_mul_add7_rvsdg();

    let a64_mul_code = concat_words(&[
        emit_a64_mul(10, 0, 1),
        emit_a64_add_imm(0, 10, 7),
        emit_a64_ret(),
    ]);
    let a64_mul_elf = build_aarch64_elf64(&a64_mul_code);
    let a64_mul_r = certify_aarch64_from_rvsdg(&fn_mul, src_mul, &a64_mul_elf, &a64_mul_code)
        .expect("AArch64 mul_add7 cert");
    assert_eq!(
        verify_bundled_container(src_mul, &a64_mul_r.bundled_bytes).expect("verify a64 mul_add7"),
        a64_mul_r.cert
    );

    let mut wasm_mul_body = Vec::new();
    push_local_get(&mut wasm_mul_body, 0);
    push_local_get(&mut wasm_mul_body, 1);
    wasm_mul_body.push(0x7E); // i64.mul
    push_local_set(&mut wasm_mul_body, 2);
    push_local_get(&mut wasm_mul_body, 2);
    push_i64_const(&mut wasm_mul_body, 7);
    wasm_mul_body.push(0x7C); // i64.add
    wasm_mul_body.push(0x0B);
    let wasm_mul = build_wasm32_i64_module_with_locals(2, &PROD_LOCALS, &wasm_mul_body);
    let wasm_mul_r = certify_wasm32_from_rvsdg(&fn_mul, src_mul, &wasm_mul)
        .expect("Wasm32 mul_add7 cert");
    assert_eq!(
        verify_bundled_container(src_mul, &wasm_mul_r.bundled_bytes).expect("verify wasm mul_add7"),
        wasm_mul_r.cert
    );
    assert_eq!(a64_mul_r.cert.source_sha256, wasm_mul_r.cert.source_sha256);
    assert_ne!(a64_mul_r.cert.cert_sha256, wasm_mul_r.cert.cert_sha256);

    // 2. (p0 - p1) * (p0 + p1), with AArch64 production-style prologue/epilogue frame.
    let src_sq = b"pub fn diff_squares(p0: i64, p1: i64) -> i64 { (p0 - p1) * (p0 + p1) }";
    let fn_sq = build_diff_squares_rvsdg();

    let a64_sq_code = concat_words(&[
        emit_a64_sub_sp_imm(16),
        emit_a64_stp_sp_off(29, 30, 0),
        emit_a64_sub(9, 0, 1),
        emit_a64_add(10, 0, 1),
        emit_a64_mul(0, 9, 10),
        emit_a64_ldp_sp_off(29, 30, 0),
        emit_a64_add_sp_imm(16),
        emit_a64_ret(),
    ]);
    let a64_sq_elf = build_aarch64_elf64(&a64_sq_code);
    let a64_sq_r = certify_aarch64_from_rvsdg(&fn_sq, src_sq, &a64_sq_elf, &a64_sq_code)
        .expect("AArch64 diff_squares cert");
    assert_eq!(
        verify_bundled_container(src_sq, &a64_sq_r.bundled_bytes).expect("verify a64 diff_squares"),
        a64_sq_r.cert
    );

    let mut wasm_sq_body = Vec::new();
    push_local_get(&mut wasm_sq_body, 0);
    push_local_get(&mut wasm_sq_body, 1);
    wasm_sq_body.push(0x7D); // i64.sub
    push_local_get(&mut wasm_sq_body, 0);
    push_local_get(&mut wasm_sq_body, 1);
    wasm_sq_body.push(0x7C); // i64.add
    wasm_sq_body.push(0x7E); // i64.mul
    wasm_sq_body.push(0x0B);
    let wasm_sq = build_wasm32_i64_module_with_locals(2, &PROD_LOCALS, &wasm_sq_body);
    let wasm_sq_r = certify_wasm32_from_rvsdg(&fn_sq, src_sq, &wasm_sq)
        .expect("Wasm32 diff_squares cert");
    assert_eq!(
        verify_bundled_container(src_sq, &wasm_sq_r.bundled_bytes).expect("verify wasm diff_squares"),
        wasm_sq_r.cert
    );
    assert_eq!(a64_sq_r.cert.source_sha256, wasm_sq_r.cert.source_sha256);
    assert_ne!(a64_sq_r.cert.binary_sha256, wasm_sq_r.cert.binary_sha256);

    // 3. Bitwise + mod-64 shifts + negative constant on Wasm32 with PROD_LOCALS.
    let src_bs = b"pub fn bitwise_shift(p0: i64, p1: i64) -> i64 { (((p0 & p1) | (p0 >> p1)) << 3) - 5 }";
    let fn_bs = build_bitwise_shift_rvsdg();
    let mut wasm_bs_body = Vec::new();
    push_local_get(&mut wasm_bs_body, 0);
    push_local_get(&mut wasm_bs_body, 1);
    wasm_bs_body.push(0x83); // i64.and
    push_local_get(&mut wasm_bs_body, 0);
    push_local_get(&mut wasm_bs_body, 1);
    wasm_bs_body.push(0x88); // i64.shr_u
    wasm_bs_body.push(0x84); // i64.or
    push_i64_const(&mut wasm_bs_body, 3);
    wasm_bs_body.push(0x86); // i64.shl
    push_i64_const(&mut wasm_bs_body, -5);
    wasm_bs_body.push(0x7C); // i64.add
    wasm_bs_body.push(0x0B);
    let wasm_bs = build_wasm32_i64_module_with_locals(2, &PROD_LOCALS, &wasm_bs_body);
    let wasm_bs_r = certify_wasm32_from_rvsdg(&fn_bs, src_bs, &wasm_bs)
        .expect("Wasm32 bitwise_shift cert");
    assert_eq!(
        verify_bundled_container(src_bs, &wasm_bs_r.bundled_bytes).expect("verify wasm bitwise_shift"),
        wasm_bs_r.cert
    );
}

#[test]
fn test_trojan_elf_and_header_validation_knockouts() {
    let source = b"pub fn add_xor(p0: i64, p1: i64, p2: i64) -> i64 { (p0 + p1) ^ p2 }";
    let func = build_add_xor_rvsdg();

    let real_code = concat_words(&[
        emit_a64_add(9, 0, 1),
        emit_a64_eor(0, 9, 2),
        emit_a64_ret(),
    ]);
    let trojan_text = concat_words(&[emit_a64_movz(0, 0), emit_a64_ret()]);

    // Real .text returns 0 while valid code_bytes are smuggled inside .rodata.
    let trojan_elf = build_elf64_sections(
        EM_AARCH64,
        &[
            (".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, &trojan_text),
            (".rodata", SHT_PROGBITS, SHF_ALLOC, &real_code),
        ],
    );
    assert!(trojan_elf.windows(real_code.len()).any(|w| w == real_code.as_slice()));
    let (mach, extracted_text) = extract_elf64_text_and_machine(&trojan_elf)
        .expect("Trojan ELF64 has syntactically valid .text");
    assert_eq!(mach, EM_AARCH64);
    assert_eq!(extracted_text, trojan_text.as_slice());
    assert_ne!(extracted_text, real_code.as_slice());
    assert!(
        certify_aarch64_from_rvsdg(&func, source, &trojan_elf, &real_code).is_err(),
        "Trojan ELF with valid code hidden in .rodata must fail closed"
    );

    // Duplicate .text section must fail closed.
    let dup_text_elf = build_elf64_sections(
        EM_AARCH64,
        &[
            (".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, &real_code),
            (".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, &trojan_text),
        ],
    );
    assert!(extract_elf64_text_and_machine(&dup_text_elf).is_err());
    assert!(certify_aarch64_from_rvsdg(&func, source, &dup_text_elf, &real_code).is_err());

    // Wrong e_machine (EM_X86_64) must fail closed even with matching .text bytes.
    let x86_elf = build_elf64_sections(
        EM_X86_64,
        &[(".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, &real_code)],
    );
    assert!(certify_aarch64_from_rvsdg(&func, source, &x86_elf, &real_code).is_err());
}

#[test]
fn test_counterfactual_one_bit_mutant_knockouts() {
    let source = b"pub fn add_xor(p0: i64, p1: i64, p2: i64) -> i64 { (p0 + p1) ^ p2 }";
    let func = build_add_xor_rvsdg();

    // AArch64 baseline vs 1-bit mutant (ADD -> SUB, bit 30 of word 0).
    let a64_code = concat_words(&[
        emit_a64_add(9, 0, 1),
        emit_a64_eor(0, 9, 2),
        emit_a64_ret(),
    ]);
    let a64_elf = build_aarch64_elf64(&a64_code);
    let a64_receipt = certify_aarch64_from_rvsdg(&func, source, &a64_elf, &a64_code)
        .expect("baseline AArch64 cert must succeed");

    let mut a64_mutant_code = a64_code.clone();
    a64_mutant_code[3] ^= 0x40;
    assert_ne!(a64_mutant_code, a64_code);
    let a64_mutant_elf = build_aarch64_elf64(&a64_mutant_code);
    assert!(
        certify_aarch64_from_rvsdg(&func, source, &a64_mutant_elf, &a64_mutant_code).is_err(),
        "1-bit AArch64 mutant must fail live Z3 certification"
    );
    assert!(
        certify_aarch64_from_rvsdg(&func, source, &a64_mutant_elf, &a64_code).is_err(),
        "unmatched code_bytes vs ELF64 .text must fail closed"
    );

    // 1-bit tamper in bundled AArch64 .text must fail verify_bundled_container.
    let mut bad_a64_bundled = a64_receipt.bundled_bytes.clone();
    bad_a64_bundled[ELF64_MIN_HDR_LEN + 3] ^= 0x40;
    assert_ne!(bad_a64_bundled, a64_receipt.bundled_bytes);
    assert!(verify_bundled_container(source, &bad_a64_bundled).is_err());

    // 1-bit tamper in source bytes must fail verify_bundled_container.
    let mut bad_source = source.to_vec();
    bad_source[0] ^= 0x01;
    assert_ne!(bad_source.as_slice(), source.as_slice());
    assert!(verify_bundled_container(&bad_source, &a64_receipt.bundled_bytes).is_err());

    // Wasm32 baseline vs 1-bit mutant (i64.add 0x7C -> i64.sub 0x7D).
    let mut wasm_body = Vec::new();
    push_local_get(&mut wasm_body, 0);
    push_local_get(&mut wasm_body, 1);
    wasm_body.push(0x7C); // i64.add
    push_local_get(&mut wasm_body, 2);
    wasm_body.push(0x85); // i64.xor
    wasm_body.push(0x0B); // end
    let wasm = build_wasm32_i64_module_with_locals(3, &PROD_LOCALS, &wasm_body);
    let wasm_receipt = certify_wasm32_from_rvsdg(&func, source, &wasm)
        .expect("baseline Wasm32 cert must succeed");

    let wasm_mutant = mutate_first_wasm_opcode(&wasm, 0x7C, 0x7D);
    assert_ne!(wasm_mutant, wasm);
    assert!(
        certify_wasm32_from_rvsdg(&func, source, &wasm_mutant).is_err(),
        "1-bit Wasm32 mutant must fail live Z3 certification"
    );

    // 1-bit tamper inside bundled Wasm32 payload must fail verify_bundled_container.
    let mut bad_wasm_bundled = wasm_receipt.bundled_bytes.clone();
    let wasm_code_flip = wasm.len() - 2;
    bad_wasm_bundled[wasm_code_flip] ^= 0x01;
    assert_ne!(bad_wasm_bundled, wasm_receipt.bundled_bytes);
    assert!(verify_bundled_container(source, &bad_wasm_bundled).is_err());
    assert!(verify_bundled_container(&bad_source, &wasm_receipt.bundled_bytes).is_err());

    // Wrong container magic fails closed.
    assert!(verify_bundled_container(source, b"BADMAGIC1234").is_err());
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn build_pure_ring_kernel() -> Function {
    let mut f = Function::new("pipeline_pure_ring");
    let root = f.root_region;
    let p0 = f.add_param("p0", ElemTy::I64, ValueDomain::top());
    let p1 = f.add_param("p1", ElemTy::I64, ValueDomain::top());
    let c = f.push_node(root, ElemTy::I64, Op::ConstInt(0x5A3C));
    let s = f.push_node(root, ElemTy::I64, Op::Add(p0, p1));
    let x = f.push_node(root, ElemTy::I64, Op::BitXor(p0, c));
    let m = f.push_node(root, ElemTy::I64, Op::Mul(s, x));
    let d = f.push_node(root, ElemTy::I64, Op::Sub(m, p1));
    let a = f.push_node(root, ElemTy::I64, Op::BitAnd(p0, p1));
    let res = f.push_node(root, ElemTy::I64, Op::BitOr(d, a));
    f.return_tys = vec![ElemTy::I64];
    f.set_results(root, vec![res]);
    f
}

fn build_cmp_eq_64bit_kernel() -> Function {
    let mut f = Function::new("pipeline_cmp_eq_64");
    let root = f.root_region;
    let p0 = f.add_param("p0", ElemTy::I64, ValueDomain::top());
    let p1 = f.add_param("p1", ElemTy::I64, ValueDomain::top());
    let p2 = f.add_param("p2", ElemTy::I64, ValueDomain::top());
    let sum = f.push_node(root, ElemTy::I64, Op::Add(p0, p2));
    let diff = f.push_node(root, ElemTy::I64, Op::Sub(p1, p2));
    let eq = f.push_node(root, ElemTy::I64, Op::Cmp(CmpKind::Eq, p0, p1));
    let sel = f.push_node(
        root,
        ElemTy::I64,
        Op::Select {
            cond: eq,
            t_val: sum,
            f_val: diff,
        },
    );
    f.return_tys = vec![ElemTy::I64];
    f.set_results(root, vec![sel]);
    f
}

#[test]
fn test_formal_isa_all_four_targets_and_ssot_verifier_parity() {
    let func = build_pure_ring_kernel();
    let source = b"pub fn pure_ring(p0: i64, p1: i64) -> i64 { ((p0+p1)*(p0^0x5a3c)-p1)|(p0&p1) }";
    let mut rng = 0x2026_1222_ABCD_1234u64;
    let mut probes = vec![
        vec![0u64, 0u64],
        vec![1u64, 2u64],
        vec![u64::MAX, 1u64],
        vec![0xFFFF_FFFF_0000_0001u64, 0x0000_0001_FFFF_FFFFu64],
    ];
    for _ in 0..8 {
        probes.push(vec![splitmix64(&mut rng), splitmix64(&mut rng)]);
    }

    let results = certify_rvsdg_all_formal_isas(&func, source, &probes);
    assert_eq!(results.len(), 4);

    let expected_layout = [
        (IcfTarget::X86_64Avx2, IcfContainer::Elf64, 64u32),
        (IcfTarget::MachoArm64, IcfContainer::MachoArm64, 64u32),
        (IcfTarget::MetalAir, IcfContainer::MetalZmtl, 32u32),
        (IcfTarget::Wasm32Simd128, IcfContainer::Wasm32, 64u32),
    ];

    let mut outs_64 = Vec::new();
    let mut metal_out = 0u64;
    for ((target, res), (exp_target, exp_container, exp_bits)) in
        results.into_iter().zip(expected_layout.into_iter())
    {
        assert_eq!(target, exp_target);
        let receipt = res.unwrap_or_else(|e| panic!("target {target:?} must certify: {e}"));
        assert_eq!(receipt.target, exp_target);
        assert_eq!(receipt.carrier_bits, exp_bits);
        assert_eq!(receipt.icf_summary.container, exp_container);
        assert!(receipt.smt2_bytes_len > 0);
        assert!(receipt.icf_summary.z3_unsat);
        assert!(receipt.icf_summary.source_checked);

        // SSOT verifier parity: verify_bundled_container == verify_icf_bytes_with_cert == verify_icf_bytes.
        let cert_pipeline = verify_bundled_container(source, &receipt.sealed_bytes)
            .expect("verify_bundled_container must accept all 4 sealed containers");
        let (summary_cli, cert_cli) =
            verify_icf_bytes_with_cert(&receipt.sealed_bytes, Some(source))
                .expect("verify_icf_bytes_with_cert must accept all 4 sealed containers");
        let summary_only = verify_icf_bytes(&receipt.sealed_bytes, Some(source))
            .expect("verify_icf_bytes must accept all 4 sealed containers");
        assert_eq!(cert_pipeline, cert_cli);
        assert_eq!(summary_cli, summary_only);
        assert_eq!(summary_cli.container, exp_container);
        assert_eq!(summary_cli.target, exp_target);
        assert_eq!(summary_cli.smt2_bytes, cert_pipeline.smt2_bytes);
        assert_eq!(summary_cli.binary_sha256, cert_pipeline.binary_sha256);
        assert_eq!(summary_cli.source_sha256, cert_pipeline.source_sha256);
        assert_eq!(summary_cli.cert_sha256, cert_pipeline.cert_sha256);

        // Counterfactual 1-byte tamper knockout on start, mid, and tail bytes.
        let mid = receipt.sealed_bytes.len() >> 1;
        let tail = receipt.sealed_bytes.len().saturating_sub(16);
        for (tag, off) in [("head", 0usize), ("mid", mid), ("tail", tail)] {
            let mut tampered = receipt.sealed_bytes.clone();
            tampered[off] ^= 0x01;
            assert!(
                verify_bundled_container(source, &tampered).is_err(),
                "{target:?}: 1-byte tamper at {tag} ({off}) must fail verify_bundled_container"
            );
            assert!(
                verify_icf_bytes(&tampered, Some(source)).is_err(),
                "{target:?}: 1-byte tamper at {tag} ({off}) must fail verify_icf_bytes"
            );
        }

        // Cross-ISA probe consistency.
        let sample = match target {
            IcfTarget::X86_64Avx2 => X86_64Avx2Isa.eval_artifact(&receipt.artifact, &probes[3]),
            IcfTarget::MachoArm64 => Arm64NeonIsa.eval_artifact(&receipt.artifact, &probes[3]),
            IcfTarget::MetalAir => AppleMetal4Isa.eval_artifact(&receipt.artifact, &probes[3]),
            IcfTarget::Wasm32Simd128 => Wasm32SimdIsa.eval_artifact(&receipt.artifact, &probes[3]),
            other => panic!("unexpected target {other:?}"),
        }
        .expect("eval artifact");
        if target == IcfTarget::MetalAir {
            metal_out = sample;
        } else {
            outs_64.push(sample);
        }
    }
    assert_eq!(outs_64[0], outs_64[1]);
    assert_eq!(outs_64[1], outs_64[2]);
    assert_eq!(metal_out, outs_64[0] & 0xFFFF_FFFF);
    let alt_arm = {
        let arm_r = certify_rvsdg_on_formal_isa(&Arm64NeonIsa, &func, source, &probes)
            .expect("single-target Arm64NeonIsa certification");
        Arm64NeonIsa
            .eval_artifact(&arm_r.artifact, &probes[2])
            .expect("alt probe eval")
    };
    assert_ne!(outs_64[0], alt_arm);

    // Cross-ISA container/target mismatch knockout across all 4 container formats.
    let smt2 = b"(set-logic QF_BV)(assert (not (= #x00 #x00)))(check-sat)";
    let elf_x86 = build_elf64_sections(
        EM_X86_64,
        &[(".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, &[0xC3])],
    );
    let macho_arm = build_minimal_macho_arm64(&emit_a64_ret());
    let zmtl = build_zmtl_container(64, &[MetalOp::Ret]).expect("build zmtl");
    let mut wasm_body = Vec::new();
    push_i64_const(&mut wasm_body, 0);
    wasm_body.push(0x0B);
    let wasm = build_wasm32_i64_module_with_locals(0, &PROD_LOCALS, &wasm_body);

    for bad_target in [
        IcfTarget::Aarch64Neon,
        IcfTarget::MachoArm64,
        IcfTarget::MetalAir,
        IcfTarget::Wasm32Simd128,
    ] {
        let c = IsCompiledFromCert::from_artifacts(bad_target, source, &elf_x86, smt2, true)
            .expect("seal forged elf");
        let b = append_elf64_icf_note(&elf_x86, &c).expect("bundle forged elf");
        assert!(verify_bundled_container(source, &b).is_err());
        assert!(verify_icf_bytes(&b, Some(source)).is_err());
    }
    for bad_target in [
        IcfTarget::X86_64Avx2,
        IcfTarget::Aarch64Neon,
        IcfTarget::MetalAir,
        IcfTarget::Wasm32Simd128,
    ] {
        let c = IsCompiledFromCert::from_artifacts(bad_target, source, &macho_arm, smt2, true)
            .expect("seal forged macho");
        let b = append_macho_icf_trailer(&macho_arm, &c).expect("bundle forged macho");
        assert!(verify_bundled_container(source, &b).is_err());
        assert!(verify_icf_bytes(&b, Some(source)).is_err());
    }
    for bad_target in [
        IcfTarget::X86_64Avx2,
        IcfTarget::Aarch64Neon,
        IcfTarget::MachoArm64,
        IcfTarget::Wasm32Simd128,
    ] {
        let c = IsCompiledFromCert::from_artifacts(bad_target, source, &zmtl, smt2, true)
            .expect("seal forged zmtl");
        let b = append_zmtl_icf_trailer(&zmtl, &c).expect("bundle forged zmtl");
        assert!(verify_bundled_container(source, &b).is_err());
        assert!(verify_icf_bytes(&b, Some(source)).is_err());
    }
    for bad_target in [IcfTarget::X86_64Avx2, IcfTarget::MachoArm64, IcfTarget::MetalAir] {
        let c = IsCompiledFromCert::from_artifacts(bad_target, source, &wasm, smt2, true)
            .expect("seal forged wasm");
        let b = append_wasm_icf_section(&wasm, &c).expect("bundle forged wasm");
        assert!(verify_bundled_container(source, &b).is_err());
        assert!(verify_icf_bytes(&b, Some(source)).is_err());
    }
}

#[test]
fn test_formal_isa_cmp_eq_64bit_metal_carrier_knockout() {
    let func = build_cmp_eq_64bit_kernel();
    let source = b"pub fn cmp_eq_64(p0: i64, p1: i64, p2: i64) -> i64 { if p0 == p1 { p0 + p2 } else { p1 - p2 } }";
    let probes = vec![
        vec![7u64, 7u64, 100u64],
        vec![7u64, 8u64, 100u64],
        vec![1u64 << 32, 0u64, 99u64],
    ];

    let results = certify_rvsdg_all_formal_isas(&func, source, &probes);
    assert_eq!(results.len(), 4);

    for (target, res) in results {
        match target {
            IcfTarget::X86_64Avx2 | IcfTarget::MachoArm64 | IcfTarget::Wasm32Simd128 => {
                let receipt = res.unwrap_or_else(|e| panic!("64-bit target {target:?} must pass: {e}"));
                let cert = verify_bundled_container(source, &receipt.sealed_bytes)
                    .expect("verify_bundled_container must pass on 64-bit Cmp(Eq)");
                assert_eq!(cert.target, target);
                assert!(cert.z3_unsat);
            }
            IcfTarget::MetalAir => {
                assert!(
                    res.is_err(),
                    "AppleMetal4Isa (Z/2^32Z) must fail closed on 64-bit Cmp(Eq)"
                );
            }
            other => panic!("unexpected target {other:?}"),
        }
    }

    assert!(
        certify_rvsdg_on_formal_isa(&AppleMetal4Isa, &func, source, &probes).is_err(),
        "direct certify_rvsdg_on_formal_isa(&AppleMetal4Isa, ...) must reject 64-bit Cmp(Eq)"
    );
}
