// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Formal Z3 `QF_BV` translation-validation and `ZICF0001` sealing laws for
//! WebAssembly `wide-arithmetic` (`i64.add128`, `i64.sub128`, `i64.mul_wide_s`,
//! `i64.mul_wide_u`).

use zero::asm::wasm32::{
    WASM_OP_I64_ADD128, WASM_OP_I64_MUL_WIDE_S, WASM_OP_I64_MUL_WIDE_U, WASM_OP_I64_SUB128,
    WasmWideOp, decode_wasm_wide_body, emit_wasm32_wide_arith_module, eval_wasm_wide_body,
    verify_wasm32_wide_arith_z3,
};
use zero::tv::is_compiled_from::{
    ICF_CERT_LEN, ICF_MAGIC, IcfTarget, IsCompiledFromCert, extract_wasm_icf_section,
    sha256_bytes, strip_wasm_icf_section, verify_binary_against_cert,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn ref_eval(op: WasmWideOp, args: &[u64]) -> (u64, u64) {
    match op {
        WasmWideOp::Add128 => {
            let x = (u128::from(args[1]) << 64) | u128::from(args[0]);
            let y = (u128::from(args[3]) << 64) | u128::from(args[2]);
            let r = x.wrapping_add(y);
            (r as u64, (r >> 64) as u64)
        }
        WasmWideOp::Sub128 => {
            let x = (u128::from(args[1]) << 64) | u128::from(args[0]);
            let y = (u128::from(args[3]) << 64) | u128::from(args[2]);
            let r = x.wrapping_sub(y);
            (r as u64, (r >> 64) as u64)
        }
        WasmWideOp::MulWideS => {
            let r = i128::from(args[0] as i64).wrapping_mul(i128::from(args[1] as i64)) as u128;
            (r as u64, (r >> 64) as u64)
        }
        WasmWideOp::MulWideU => {
            let r = u128::from(args[0]).wrapping_mul(u128::from(args[1]));
            (r as u64, (r >> 64) as u64)
        }
    }
}

fn find_unique_subseq(haystack: &[u8], needle: &[u8]) -> usize {
    let matches: Vec<usize> = haystack
        .windows(needle.len())
        .enumerate()
        .filter_map(|(idx, win)| (win == needle).then_some(idx))
        .collect();
    assert_eq!(
        matches.len(),
        1,
        "expected unique occurrence of {needle:02X?}, found {matches:?}"
    );
    matches[0]
}

#[test]
fn law_wasm_wide_opcodes_match_spec() {
    assert_eq!(WASM_OP_I64_ADD128, [0xFC, 0x13]);
    assert_eq!(WASM_OP_I64_SUB128, [0xFC, 0x14]);
    assert_eq!(WASM_OP_I64_MUL_WIDE_S, [0xFC, 0x15]);
    assert_eq!(WASM_OP_I64_MUL_WIDE_U, [0xFC, 0x16]);
    for op in WasmWideOp::ALL {
        assert_eq!(WasmWideOp::from_sub_opcode(op.sub_opcode()), Some(op));
    }
    assert_eq!(WasmWideOp::from_sub_opcode(0x12), None);
    assert_eq!(WasmWideOp::from_sub_opcode(0x17), None);
    assert_eq!(WasmWideOp::from_sub_opcode(0x7F), None);
}

#[test]
fn law_wasm_wide_z3_tv_and_icf_seal_all_four_ops() {
    for op in WasmWideOp::ALL {
        let compiled = emit_wasm32_wide_arith_module(op);
        assert_eq!(&compiled.wasm_bytes[0..8], b"\0asm\x01\0\0\0");
        assert_eq!(compiled.arity, op.arity());
        assert!(
            compiled
                .body_bytes
                .windows(2)
                .any(|w| w == op.opcode_bytes()),
            "body missing exact opcode bytes for {op:?}"
        );

        let raw_src = format!("fn {}(..) -> (i64, i64)", op.export_name());
        let receipt = verify_wasm32_wide_arith_z3(op, &compiled.wasm_bytes, raw_src.as_bytes())
            .unwrap_or_else(|e| panic!("Z3 TV failed for {op:?}: {e}"));

        assert!(receipt.z3_unsat);
        assert_eq!(receipt.op, op);
        assert_eq!(receipt.export_name, op.export_name());
        assert_eq!(receipt.cert.magic, ICF_MAGIC);
        assert_eq!(receipt.cert.target, IcfTarget::Wasm32Simd128);
        assert_eq!(receipt.cert.smt2_sha256, sha256_bytes(receipt.smt2.as_bytes()));

        let encoded = receipt.cert.encode();
        assert_eq!(encoded.len(), ICF_CERT_LEN);
        let decoded = IsCompiledFromCert::decode(&encoded).expect("ZICF0001 decode");
        assert_eq!(decoded, receipt.cert);

        verify_binary_against_cert(raw_src.as_bytes(), &compiled.wasm_bytes, &decoded)
            .expect("verify_binary_against_cert");

        let extracted = extract_wasm_icf_section(&receipt.sealed_wasm).expect("extract zero.icf");
        assert_eq!(extracted, receipt.cert);
        let stripped = strip_wasm_icf_section(&receipt.sealed_wasm).expect("strip zero.icf");
        assert_eq!(stripped, compiled.wasm_bytes);

        // Tampering with a single sealed-cert byte must break decode integrity.
        let mut bad_cert = encoded.clone();
        bad_cert[ICF_CERT_LEN - 1] ^= 0x01;
        assert!(IsCompiledFromCert::decode(&bad_cert).is_err());
    }
}

#[test]
fn law_wasm_wide_eval_64_vectors_and_boundaries_exact() {
    let extremes: [u64; 5] = [0, 1, u64::MAX, i64::MIN as u64, i64::MAX as u64];
    let mut rng = SplitMix64(0x5EED_2026_1225_0042);

    for op in WasmWideOp::ALL {
        let compiled = emit_wasm32_wide_arith_module(op);
        let mut checked = 0usize;

        // Deterministic boundary matrix (25 pairs for 2-arg ops, 625 for 4-arg ops -> keep all extremes).
        match op.arity() {
            2 => {
                for &a in &extremes {
                    for &b in &extremes {
                        let args = [a, b];
                        let got = eval_wasm_wide_body(&compiled.body_bytes, &args).expect("eval");
                        assert_eq!(got, ref_eval(op, &args), "{op:?} boundary {args:?}");
                        checked += 1;
                    }
                }
            }
            4 => {
                for &a in &extremes {
                    for &b in &extremes {
                        let args = [a, b, b, a];
                        let got = eval_wasm_wide_body(&compiled.body_bytes, &args).expect("eval");
                        assert_eq!(got, ref_eval(op, &args), "{op:?} boundary {args:?}");
                        checked += 1;
                    }
                }
            }
            other => panic!("unexpected arity {other}"),
        }

        // 64 SplitMix64 pseudo-random vectors.
        for _ in 0..64 {
            let mut args = vec![0u64; op.arity()];
            for slot in &mut args {
                *slot = rng.next_u64();
            }
            let got = eval_wasm_wide_body(&compiled.body_bytes, &args).expect("eval");
            assert_eq!(got, ref_eval(op, &args), "{op:?} prng {args:?}");
            checked += 1;
        }
        assert!(checked >= 89);
    }
}

#[test]
fn law_wasm_wide_one_byte_opcode_mutation_sat_knockout() {
    let cases: [(WasmWideOp, u8, Vec<u64>); 4] = [
        (
            WasmWideOp::Add128,
            0x14,
            vec![u64::MAX, 0, 1, 0],
        ),
        (
            WasmWideOp::Sub128,
            0x13,
            vec![0, 0, 1, 0],
        ),
        (
            WasmWideOp::MulWideS,
            0x16,
            vec![i64::MIN as u64, 2],
        ),
        (
            WasmWideOp::MulWideU,
            0x15,
            vec![u64::MAX, 2],
        ),
    ];

    for (op, mutated_sub, witness_args) in cases {
        let compiled = emit_wasm32_wide_arith_module(op);
        let opc = op.opcode_bytes();

        let mut mutated_body = compiled.body_bytes.clone();
        let body_pos = find_unique_subseq(&mutated_body, &opc);
        mutated_body[body_pos + 1] = mutated_sub;

        let mut mutated_wasm = compiled.wasm_bytes.clone();
        let wasm_pos = find_unique_subseq(&mutated_wasm, &opc);
        mutated_wasm[wasm_pos + 1] = mutated_sub;

        let orig_val = eval_wasm_wide_body(&compiled.body_bytes, &witness_args).expect("orig eval");
        let mut_val = eval_wasm_wide_body(&mutated_body, &witness_args).expect("mut eval");
        assert_ne!(
            orig_val, mut_val,
            "counterfactual mutation must diverge on witness args for {op:?}"
        );

        let err = verify_wasm32_wide_arith_z3(op, &mutated_wasm, b"mutated_src")
            .expect_err("mutated opcode must fail Z3 TV");
        assert!(
            err.contains("SAT"),
            "expected SAT verdict error for {op:?} -> 0x{mutated_sub:02X}, got: {err}"
        );
    }
}

#[test]
fn law_wasm_wide_operand_swap_sat_knockout() {
    let op = WasmWideOp::Sub128;
    let compiled = emit_wasm32_wide_arith_module(op);
    let mut swapped_wasm = compiled.wasm_bytes.clone();
    let seq_pos = find_unique_subseq(&swapped_wasm, &compiled.body_bytes);
    // Body layout: [0x20, 0x00, 0x20, 0x01, 0x20, 0x02, 0x20, 0x03, 0xFC, 0x14, 0x0B]
    // Swap local.get 0 and local.get 2 (breaks non-commutative sub128).
    swapped_wasm[seq_pos + 1] = 0x02;
    swapped_wasm[seq_pos + 5] = 0x00;

    let mut swapped_body = compiled.body_bytes.clone();
    swapped_body[1] = 0x02;
    swapped_body[5] = 0x00;
    assert_ne!(
        eval_wasm_wide_body(&compiled.body_bytes, &[10, 0, 3, 0]).expect("orig"),
        eval_wasm_wide_body(&swapped_body, &[10, 0, 3, 0]).expect("swapped")
    );

    let err = verify_wasm32_wide_arith_z3(op, &swapped_wasm, b"swapped_sub")
        .expect_err("operand swap must fail Z3 TV");
    assert!(err.contains("SAT"), "expected SAT error, got: {err}");
}

#[test]
fn law_wasm_wide_invalid_opcode_and_malformed_body_fail_closed() {
    let compiled = emit_wasm32_wide_arith_module(WasmWideOp::Add128);
    let opc = WASM_OP_I64_ADD128;

    let mut bad_body = compiled.body_bytes.clone();
    let body_pos = find_unique_subseq(&bad_body, &opc);
    bad_body[body_pos + 1] = 0x7F;
    assert!(decode_wasm_wide_body(&bad_body).is_err());
    assert!(eval_wasm_wide_body(&bad_body, &[1, 2, 3, 4]).is_err());

    let mut bad_wasm = compiled.wasm_bytes.clone();
    let wasm_pos = find_unique_subseq(&bad_wasm, &opc);
    bad_wasm[wasm_pos + 1] = 0x7F;
    let err = verify_wasm32_wide_arith_z3(WasmWideOp::Add128, &bad_wasm, b"bad_opc")
        .expect_err("0xFC 0x7F must fail closed");
    assert!(
        err.contains("0xFC") && err.contains("7F"),
        "unexpected error for 0xFC 0x7F: {err}"
    );

    // Additional malformed body knockouts.
    assert!(decode_wasm_wide_body(&[]).is_err());
    assert!(decode_wasm_wide_body(&[0xFC]).is_err());
    assert!(decode_wasm_wide_body(&[0xFC, 0x13]).is_err());
    assert!(decode_wasm_wide_body(&[0xFC, 0x93, 0x00, 0x0B]).is_err());
    assert!(decode_wasm_wide_body(&[0xFC, 0x13, 0x0B, 0x01]).is_err());
    assert!(decode_wasm_wide_body(&[0xFF, 0x0B]).is_err());
}
