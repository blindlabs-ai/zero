// Copyright 2026 BlindLabs
//! Standalone tests for Wasm32 MVP bytecode-decoded live Z3 QF_BV validation.

use zero::tv::wasm32_tv::{
    TvVerdict, WASM_MAGIC_VERSION, WasmOp, WasmValType, build_wasm32_i64_module,
    build_wasm32_i64_module_with_locals, decode_sleb128_i64, decode_uleb128, decode_wasm32_body,
    emit_wasm32_tv_smt2, encode_sleb128_i64, encode_uleb128, verify_wasm32_bytes_z3,
};

fn push_local_get(body: &mut Vec<u8>, idx: u32) {
    body.push(0x20);
    encode_uleb128(idx, body);
}

fn push_local_set(body: &mut Vec<u8>, idx: u32) {
    body.push(0x21);
    encode_uleb128(idx, body);
}

fn push_local_tee(body: &mut Vec<u8>, idx: u32) {
    body.push(0x22);
    encode_uleb128(idx, body);
}

fn push_i64_const(body: &mut Vec<u8>, val: i64) {
    body.push(0x42);
    encode_sleb128_i64(val, body);
}

/// Exact production local header from `src/asm/wasm32/verify.rs:74`.
const PROD_LOCALS: [u8; 9] = [0x04, 32, 0x7E, 32, 0x7B, 2, 0x7F, 64, 0x7E];

fn mutate_first_opcode_after_locals(wasm: &[u8], from_op: u8, to_op: u8) -> Vec<u8> {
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
                spos += 1; // valtype
            }
            let idx = out[spos..sec_end]
                .iter()
                .position(|&b| b == from_op)
                .expect("target opcode present in Code section");
            out[spos + idx] = to_op;
            return out;
        }
        pos = sec_end;
    }
    panic!("Code section not found");
}

#[test]
fn leb128_roundtrips_boundary_values() {
    for val in [0u32, 1, 127, 128, 16_384, u32::MAX] {
        let mut buf = Vec::new();
        encode_uleb128(val, &mut buf);
        let mut pos = 0;
        assert_eq!(decode_uleb128(&buf, &mut pos).unwrap(), val);
        assert_eq!(pos, buf.len());
    }
    for val in [0i64, 1, -1, 7, -5, 63, -64, i64::MAX, i64::MIN] {
        let mut buf = Vec::new();
        encode_sleb128_i64(val, &mut buf);
        let mut pos = 0;
        assert_eq!(decode_sleb128_i64(&buf, &mut pos).unwrap(), val);
        assert_eq!(pos, buf.len());
    }
}

#[test]
fn valid_modules_prove_unsat_via_live_z3() {
    // 1. (p0 + p1) ^ p2
    let mut b1 = Vec::new();
    push_local_get(&mut b1, 0);
    push_local_get(&mut b1, 1);
    b1.push(0x7C); // i64.add
    push_local_get(&mut b1, 2);
    b1.push(0x85); // i64.xor
    b1.push(0x0B); // end
    let m1 = build_wasm32_i64_module(3, &b1);
    assert_eq!(&m1[..8], &WASM_MAGIC_VERSION);
    let r1 = verify_wasm32_bytes_z3(&m1, "(bvxor (bvadd p0 p1) p2)").unwrap();
    assert_eq!(r1.verdict, TvVerdict::Unsat);
    assert!(r1.smt2_bytes > 150, "smt2_bytes={}", r1.smt2_bytes);
    assert_eq!(r1.arity, 3);
    assert_eq!(r1.op_count, 6);
    assert!(!r1.raw_output.trim().is_empty());
    assert!(!r1.z3_bin.trim().is_empty());
    println!(
        "PASS case1 (p0+p1)^p2: verdict={:?} smt2_bytes={} ops={} z3={}",
        r1.verdict, r1.smt2_bytes, r1.op_count, r1.z3_bin
    );

    // 2. p0 * p1 + 7
    let mut b2 = Vec::new();
    push_local_get(&mut b2, 0);
    push_local_get(&mut b2, 1);
    b2.push(0x7E); // i64.mul
    push_i64_const(&mut b2, 7);
    b2.push(0x7C); // i64.add
    b2.push(0x0B); // end
    let m2 = build_wasm32_i64_module(2, &b2);
    let r2 = verify_wasm32_bytes_z3(&m2, "(bvadd (bvmul p0 p1) #x0000000000000007)").unwrap();
    assert_eq!(r2.verdict, TvVerdict::Unsat);
    assert!(r2.smt2_bytes > 150, "smt2_bytes={}", r2.smt2_bytes);
    assert_eq!(r2.arity, 2);
    assert_eq!(r2.op_count, 6);
    println!(
        "PASS case2 p0*p1+7: verdict={:?} smt2_bytes={} ops={}",
        r2.verdict, r2.smt2_bytes, r2.op_count
    );

    // 3. (p0 - p1) * (p0 + p1) == p0*p0 - p1*p1 (non-trivial algebraic identity in Z/2^64Z)
    let mut b3 = Vec::new();
    push_local_get(&mut b3, 0);
    push_local_get(&mut b3, 1);
    b3.push(0x7D); // i64.sub
    push_local_get(&mut b3, 0);
    push_local_get(&mut b3, 1);
    b3.push(0x7C); // i64.add
    b3.push(0x7E); // i64.mul
    b3.push(0x0B); // end
    let m3 = build_wasm32_i64_module(2, &b3);
    let r3 = verify_wasm32_bytes_z3(&m3, "(bvsub (bvmul p0 p0) (bvmul p1 p1))").unwrap();
    assert_eq!(r3.verdict, TvVerdict::Unsat);
    assert!(r3.smt2_bytes > 150, "smt2_bytes={}", r3.smt2_bytes);
    println!(
        "PASS case3 (p0-p1)*(p0+p1)==p0^2-p1^2: verdict={:?} smt2_bytes={} ops={}",
        r3.verdict, r3.smt2_bytes, r3.op_count
    );

    // 4. Bitwise + mod-64 shifts + negative constant: (((p0 & p1) | (p0 >> p1)) << 3) + (-5)
    let mut b4 = Vec::new();
    push_local_get(&mut b4, 0);
    push_local_get(&mut b4, 1);
    b4.push(0x83); // i64.and
    push_local_get(&mut b4, 0);
    push_local_get(&mut b4, 1);
    b4.push(0x88); // i64.shr_u
    b4.push(0x84); // i64.or
    push_i64_const(&mut b4, 3);
    b4.push(0x86); // i64.shl
    push_i64_const(&mut b4, -5);
    b4.push(0x7C); // i64.add
    b4.push(0x0B); // end
    let m4 = build_wasm32_i64_module(2, &b4);
    let spec4 = "(bvadd (bvshl (bvor (bvand p0 p1) (bvlshr p0 (bvand p1 #x000000000000003f))) (bvand #x0000000000000003 #x000000000000003f)) #xfffffffffffffffb)";
    let r4 = verify_wasm32_bytes_z3(&m4, spec4).unwrap();
    assert_eq!(r4.verdict, TvVerdict::Unsat);
    assert!(r4.smt2_bytes > 150, "smt2_bytes={}", r4.smt2_bytes);
    let decoded4 = decode_wasm32_body(&m4).unwrap();
    assert!(decoded4.ops.contains(&WasmOp::I64And));
    assert!(decoded4.ops.contains(&WasmOp::I64Or));
    assert!(decoded4.ops.contains(&WasmOp::I64Shl));
    assert!(decoded4.ops.contains(&WasmOp::I64ShrU));
    assert!(decoded4.ops.contains(&WasmOp::I64Const(-5)));
    println!(
        "PASS case4 bitwise+shift+negconst: verdict={:?} smt2_bytes={} ops={}",
        r4.verdict, r4.smt2_bytes, r4.op_count
    );
}

#[test]
fn counterfactual_mutant_opcodes_return_sat() {
    let mut body = Vec::new();
    push_local_get(&mut body, 0);
    push_local_get(&mut body, 1);
    body.push(0x7C); // i64.add
    push_local_get(&mut body, 2);
    body.push(0x85); // i64.xor
    body.push(0x0B); // end
    let orig_wasm = build_wasm32_i64_module(3, &body);
    let spec = "(bvxor (bvadd p0 p1) p2)";

    let orig_receipt = verify_wasm32_bytes_z3(&orig_wasm, spec).unwrap();
    assert_eq!(orig_receipt.verdict, TvVerdict::Unsat);

    // Mutant A: 0x7C (i64.add) -> 0x7D (i64.sub)
    let mut_add_to_sub = mutate_first_opcode_after_locals(&orig_wasm, 0x7C, 0x7D);
    let r_sub = verify_wasm32_bytes_z3(&mut_add_to_sub, spec).unwrap();
    assert_eq!(r_sub.verdict, TvVerdict::Sat);
    assert_ne!(orig_receipt.verdict, r_sub.verdict);
    println!(
        "KNOCKOUT add->sub: verdict={:?} smt2_bytes={}",
        r_sub.verdict, r_sub.smt2_bytes
    );

    // Mutant B: 0x85 (i64.xor) -> 0x84 (i64.or)
    let mut_xor_to_or = mutate_first_opcode_after_locals(&orig_wasm, 0x85, 0x84);
    let r_or = verify_wasm32_bytes_z3(&mut_xor_to_or, spec).unwrap();
    assert_eq!(r_or.verdict, TvVerdict::Sat);
    assert_ne!(orig_receipt.verdict, r_or.verdict);
    println!(
        "KNOCKOUT xor->or: verdict={:?} smt2_bytes={}",
        r_or.verdict, r_or.smt2_bytes
    );

    // Mutant C: 0x7E (i64.mul) -> 0x7C (i64.add) on p0 * p1 + 7
    let mut mul_body = Vec::new();
    push_local_get(&mut mul_body, 0);
    push_local_get(&mut mul_body, 1);
    mul_body.push(0x7E);
    push_i64_const(&mut mul_body, 7);
    mul_body.push(0x7C);
    mul_body.push(0x0B);
    let mul_wasm = build_wasm32_i64_module(2, &mul_body);
    let mul_spec = "(bvadd (bvmul p0 p1) #x0000000000000007)";
    let mul_orig = verify_wasm32_bytes_z3(&mul_wasm, mul_spec).unwrap();
    assert_eq!(mul_orig.verdict, TvVerdict::Unsat);
    let mul_mut = mutate_first_opcode_after_locals(&mul_wasm, 0x7E, 0x7C);
    let mul_mut_r = verify_wasm32_bytes_z3(&mul_mut, mul_spec).unwrap();
    assert_eq!(mul_mut_r.verdict, TvVerdict::Sat);
    assert_ne!(mul_orig.verdict, mul_mut_r.verdict);
    println!(
        "KNOCKOUT mul->add: verdict={:?} smt2_bytes={}",
        mul_mut_r.verdict, mul_mut_r.smt2_bytes
    );
}

#[test]
fn fail_closed_on_malformed_wasm_and_bytecode() {
    // Bad magic / version
    assert!(decode_wasm32_body(b"bad!").is_err());
    assert!(decode_wasm32_body(b"\0asm\x02\0\0\0").is_err());
    assert!(decode_wasm32_body(b"notwasm!").is_err());

    // Missing Code section
    assert!(decode_wasm32_body(&WASM_MAGIC_VERSION).is_err());

    // Stack underflow: only 1 operand before i64.add
    let underflow = build_wasm32_i64_module(1, &[0x20, 0x00, 0x7C, 0x0B]);
    assert!(emit_wasm32_tv_smt2(&underflow, "p0").is_err());

    // Leftover operand on stack (depth 2 at end)
    let leftover = build_wasm32_i64_module(2, &[0x20, 0x00, 0x20, 0x01, 0x0B]);
    assert!(emit_wasm32_tv_smt2(&leftover, "p0").is_err());

    // Missing 0x0B end opcode
    let no_end = build_wasm32_i64_module(2, &[0x20, 0x00, 0x20, 0x01, 0x7C]);
    assert!(decode_wasm32_body(&no_end).is_err());

    // Unknown opcode 0xFF
    let unknown_op = build_wasm32_i64_module(1, &[0x20, 0x00, 0xFF, 0x0B]);
    assert!(decode_wasm32_body(&unknown_op).is_err());

    // Trailing byte after 0x0B
    let trailing = build_wasm32_i64_module(1, &[0x20, 0x00, 0x0B, 0x01]);
    assert!(decode_wasm32_body(&trailing).is_err());

    // Out-of-bounds local.get index
    let oob_local = build_wasm32_i64_module(1, &[0x20, 0x01, 0x0B]);
    assert!(decode_wasm32_body(&oob_local).is_err());

    // Empty spec rejected
    let ok = build_wasm32_i64_module(1, &[0x20, 0x00, 0x0B]);
    assert!(emit_wasm32_tv_smt2(&ok, "   ").is_err());
}

#[test]
fn code_only_module_without_type_or_func_sections_decodes() {
    let mut mod_bytes = WASM_MAGIC_VERSION.to_vec();
    let body = [0x00u8, 0x20, 0x00, 0x20, 0x01, 0x7C, 0x0B];
    let mut code = vec![0x01, body.len() as u8];
    code.extend_from_slice(&body);
    mod_bytes.push(10);
    mod_bytes.push(code.len() as u8);
    mod_bytes.extend_from_slice(&code);

    let r = verify_wasm32_bytes_z3(&mod_bytes, "(bvadd p1 p0)").unwrap();
    assert_eq!(r.verdict, TvVerdict::Unsat);
    assert_eq!(r.arity, 2);
}

#[test]
fn prod_locals_register_style_set_tee_get_verifies_and_catches_mutant() {
    // Layout for arity=3 with PROD_LOCALS:
    //   0..3   : params p0, p1, p2 (i64)
    //   3..35  : 32 GPR locals     (i64, zero-initialized)
    //   35..67 : 32 SIMD locals    (v128)
    //   67..69 : 2 flag locals     (i32)
    //   69..133: 64 stack slots    (i64, zero-initialized)
    let mut body = Vec::new();
    // local[3] = p0 + p1  (GPR i64 local via local.set)
    push_local_get(&mut body, 0);
    push_local_get(&mut body, 1);
    body.push(0x7C); // i64.add (1-bit mutant target: 0x7C -> 0x7D)
    push_local_set(&mut body, 3);
    // local[69] = local[3] ^ p2  (stack-slot i64 local via local.tee, stays on stack)
    push_local_get(&mut body, 3);
    push_local_get(&mut body, 2);
    body.push(0x85); // i64.xor
    push_local_tee(&mut body, 69);
    // stack = (local[69] + local[5]) * (local[69] - local[4])
    // where local[5] is unwritten zero-initialized i64, local[4] = p1
    push_local_get(&mut body, 5);
    body.push(0x7C); // i64.add
    push_local_get(&mut body, 1);
    push_local_set(&mut body, 4);
    push_local_get(&mut body, 69);
    push_local_get(&mut body, 4);
    body.push(0x7D); // i64.sub
    body.push(0x7E); // i64.mul
    body.push(0x0B); // end

    let wasm = build_wasm32_i64_module_with_locals(3, &PROD_LOCALS, &body);
    let decoded = decode_wasm32_body(&wasm).unwrap();
    assert_eq!(decoded.arity, 3);
    assert_eq!(decoded.declared_locals.len(), 130);
    assert_eq!(decoded.declared_locals[0], WasmValType::I64);
    assert_eq!(decoded.declared_locals[32], WasmValType::V128);
    assert_eq!(decoded.declared_locals[64], WasmValType::I32);
    assert_eq!(decoded.declared_locals[66], WasmValType::I64);
    assert!(decoded.ops.contains(&WasmOp::LocalSet(3)));
    assert!(decoded.ops.contains(&WasmOp::LocalTee(69)));

    // Spec: t = (p0 + p1) ^ p2; result = t * (t - p1)
    let spec = "(bvmul (bvxor (bvadd p0 p1) p2) (bvsub (bvxor (bvadd p0 p1) p2) p1))";
    let ok = verify_wasm32_bytes_z3(&wasm, spec).unwrap();
    assert_eq!(ok.verdict, TvVerdict::Unsat);
    assert!(ok.smt2_bytes > 200, "smt2_bytes={}", ok.smt2_bytes);
    println!(
        "PASS prod_locals: verdict={:?} smt2_bytes={} ops={} locals={}",
        ok.verdict,
        ok.smt2_bytes,
        ok.op_count,
        decoded.declared_locals.len()
    );

    // 1-bit mutant: 0x7C (i64.add) -> 0x7D (i64.sub) inside prod-LOCALS body
    let mutant = mutate_first_opcode_after_locals(&wasm, 0x7C, 0x7D);
    let mut_r = verify_wasm32_bytes_z3(&mutant, spec).unwrap();
    assert_eq!(mut_r.verdict, TvVerdict::Sat);
    assert_ne!(ok.verdict, mut_r.verdict);
    println!(
        "KNOCKOUT prod_locals 1-bit (0x7C->0x7D): verdict={:?} smt2_bytes={}",
        mut_r.verdict, mut_r.smt2_bytes
    );

    // Verify Node v22 WebAssembly.Instance execution parity directly on this module bytes
    let node_script = format!(
        "const m=new Uint8Array([{}]);const f=new WebAssembly.Instance(new WebAssembly.Module(m)).exports.f;const g=BigInt.asUintN(64,f(11n,7n,5n));const t=(11n+7n)^5n;const e=BigInt.asUintN(64,t*(t-7n));if(g!==e)process.exit(2);console.log('NODE_PROD_LOCALS_OK',g.toString());",
        wasm.iter()
            .map(|b| b.to_string())
            .collect::<Vec<_>>()
            .join(",")
    );
    let out = std::process::Command::new("node")
        .args(["-e", &node_script])
        .output()
        .expect("node available for live Wasm32 execution parity");
    assert!(
        out.status.success(),
        "node parity failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("NODE_PROD_LOCALS_OK"), "stdout={}", stdout);
    println!("{}", stdout.trim());

    // Fail-closed: reject non-i64 local access (v128 local 35, i32 local 67)
    let bad_v128 = build_wasm32_i64_module_with_locals(3, &PROD_LOCALS, &[0x20, 35, 0x0B]);
    assert!(decode_wasm32_body(&bad_v128).is_err());
    let bad_i32 = build_wasm32_i64_module_with_locals(3, &PROD_LOCALS, &[0x20, 67, 0x0B]);
    assert!(decode_wasm32_body(&bad_i32).is_err());
    let bad_v128_set = build_wasm32_i64_module_with_locals(
        3,
        &PROD_LOCALS,
        &[0x20, 0x00, 0x21, 35, 0x20, 0x00, 0x0B],
    );
    assert!(decode_wasm32_body(&bad_v128_set).is_err());

    // Fail-closed: reject unknown local valtype 0x55
    let bad_vt = build_wasm32_i64_module_with_locals(1, &[0x01, 1, 0x55], &[0x20, 0x00, 0x0B]);
    assert!(decode_wasm32_body(&bad_vt).is_err());

    // Fail-closed: reject total declared locals > 1024
    let mut too_many = vec![0x01];
    encode_uleb128(1025, &mut too_many);
    too_many.push(0x7E);
    let bad_cap = build_wasm32_i64_module_with_locals(1, &too_many, &[0x20, 0x00, 0x0B]);
    assert!(decode_wasm32_body(&bad_cap).is_err());
}
