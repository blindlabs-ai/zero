// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

use zero::tv::aarch64_tv::{
    Aarch64Insn, decode_aarch64_insn, decode_aarch64_program, emit_a64_add, emit_a64_add_imm,
    emit_a64_add_sp_imm, emit_a64_and, emit_a64_eor, emit_a64_ldp_sp_off, emit_a64_ldp_sp_post,
    emit_a64_movk, emit_a64_movz, emit_a64_movz_hw, emit_a64_mul, emit_a64_orr, emit_a64_ret,
    emit_a64_stp_sp_off, emit_a64_stp_sp_pre, emit_a64_sub, emit_a64_sub_sp_imm,
    emit_aarch64_tv_smt2, verify_aarch64_bytes_z3,
};

fn concat_words(words: &[[u8; 4]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words {
        out.extend_from_slice(w);
    }
    out
}

#[test]
fn valid_add_xor_kernel_unsat_and_mutant_sat() {
    // x0 = (x0 + x1) ^ x2
    let code = concat_words(&[
        emit_a64_add(9, 0, 1),
        emit_a64_eor(0, 9, 2),
        emit_a64_ret(),
    ]);
    let spec = "(bvxor (bvadd x0 x1) x2)";
    let smt2 = emit_aarch64_tv_smt2(&code, spec).expect("emit SMT2");
    assert!(smt2.len() > 200, "smt2_bytes too small: {}", smt2.len());
    assert!(smt2.contains("(define-fun p0 () (_ BitVec 64) x0)"));
    assert!(smt2.contains("(define-fun p7 () (_ BitVec 64) x7)"));

    let receipt = verify_aarch64_bytes_z3(&code, spec).expect("live Z3 unsat");
    assert_eq!(receipt.verdict, "unsat");
    assert_eq!(receipt.insn_count, 3);
    assert!(receipt.smt2_bytes > 200);
    assert!(!receipt.z3_bin.is_empty());
    assert_eq!(receipt.raw_output, "unsat");
    println!(
        "PASS add_xor: verdict={} smt2_bytes={} insns={} z3={}",
        receipt.verdict, receipt.smt2_bytes, receipt.insn_count, receipt.z3_bin
    );

    // Counterfactual mutant: flip ADD -> SUB bit (bit 30 of word 0)
    let mut mutant = code.clone();
    mutant[3] ^= 0x40;
    let mutant_receipt = verify_aarch64_bytes_z3(&mutant, spec).expect("live Z3 mutant");
    assert_ne!(mutant_receipt.verdict, receipt.verdict);
    assert_eq!(mutant_receipt.verdict, "sat");
    println!(
        "PASS add_xor_mutant: verdict={} smt2_bytes={}",
        mutant_receipt.verdict, mutant_receipt.smt2_bytes
    );
}

#[test]
fn valid_mul_add_imm_kernel_unsat_and_mutant_sat() {
    // x0 = x0 * x1 + 7
    let code = concat_words(&[
        emit_a64_mul(10, 0, 1),
        emit_a64_add_imm(0, 10, 7),
        emit_a64_ret(),
    ]);
    let spec = "(bvadd (bvmul x0 x1) (_ bv7 64))";
    let receipt = verify_aarch64_bytes_z3(&code, spec).expect("live Z3 unsat");
    assert_eq!(receipt.verdict, "unsat");
    assert_eq!(receipt.insn_count, 3);
    assert!(receipt.smt2_bytes > 200);
    println!(
        "PASS mul_add_imm: verdict={} smt2_bytes={} insns={}",
        receipt.verdict, receipt.smt2_bytes, receipt.insn_count
    );

    // Counterfactual mutant: flip 1 bit in imm12 (7 -> 6, bit 10 of word 1 -> byte 5 bit 2)
    let mut mutant = code.clone();
    mutant[5] ^= 0x04;
    let mutant_receipt = verify_aarch64_bytes_z3(&mutant, spec).expect("live Z3 mutant");
    assert_ne!(mutant_receipt.verdict, receipt.verdict);
    assert_eq!(mutant_receipt.verdict, "sat");
    println!(
        "PASS mul_add_imm_mutant: verdict={} smt2_bytes={}",
        mutant_receipt.verdict, mutant_receipt.smt2_bytes
    );
}

#[test]
fn valid_diff_of_squares_kernel_unsat_and_mutant_sat() {
    // x0 = (x0 - x1) * (x0 + x1) == x0*x0 - x1*x1 in mod 2^64 arithmetic
    let code = concat_words(&[
        emit_a64_sub(9, 0, 1),
        emit_a64_add(10, 0, 1),
        emit_a64_mul(0, 9, 10),
        emit_a64_ret(),
    ]);
    let spec = "(bvsub (bvmul x0 x0) (bvmul x1 x1))";
    let receipt = verify_aarch64_bytes_z3(&code, spec).expect("live Z3 unsat");
    assert_eq!(receipt.verdict, "unsat");
    assert_eq!(receipt.insn_count, 4);
    assert!(receipt.smt2_bytes > 200);
    println!(
        "PASS diff_of_squares: verdict={} smt2_bytes={} insns={}",
        receipt.verdict, receipt.smt2_bytes, receipt.insn_count
    );

    // Counterfactual mutant: flip SUB -> ADD (bit 30 of word 0)
    let mut mutant = code.clone();
    mutant[3] ^= 0x40;
    let mutant_receipt = verify_aarch64_bytes_z3(&mutant, spec).expect("live Z3 mutant");
    assert_ne!(mutant_receipt.verdict, receipt.verdict);
    assert_eq!(mutant_receipt.verdict, "sat");
    println!(
        "PASS diff_of_squares_mutant: verdict={} smt2_bytes={}",
        mutant_receipt.verdict, mutant_receipt.smt2_bytes
    );
}

#[test]
fn valid_movz_and_orr_kernel_unsat_and_mutant_sat() {
    // x0 = (x0 & 0x00ff) | x1
    let code = concat_words(&[
        emit_a64_movz(11, 0x00FF),
        emit_a64_and(12, 0, 11),
        emit_a64_orr(0, 12, 1),
        emit_a64_ret(),
    ]);
    let spec = "(bvor (bvand x0 (_ bv255 64)) x1)";
    let receipt = verify_aarch64_bytes_z3(&code, spec).expect("live Z3 unsat");
    assert_eq!(receipt.verdict, "unsat");
    assert_eq!(receipt.insn_count, 4);
    assert!(receipt.smt2_bytes > 200);
    println!(
        "PASS movz_and_orr: verdict={} smt2_bytes={} insns={}",
        receipt.verdict, receipt.smt2_bytes, receipt.insn_count
    );

    // Counterfactual mutant: flip ORR -> AND (bit 29 of word 2)
    let mut mutant = code.clone();
    mutant[11] ^= 0x20;
    let mutant_receipt = verify_aarch64_bytes_z3(&mutant, spec).expect("live Z3 mutant");
    assert_ne!(mutant_receipt.verdict, receipt.verdict);
    assert_eq!(mutant_receipt.verdict, "sat");
    println!(
        "PASS movz_and_orr_mutant: verdict={} smt2_bytes={}",
        mutant_receipt.verdict, mutant_receipt.smt2_bytes
    );
}

#[test]
fn production_frame_movz_movk_p0_spec_and_knockouts() {
    // Production-shaped function using signed-offset frame prologue/epilogue:
    //   SUB SP, SP, #16
    //   STP X29, X30, [SP, #0]
    //   MOVZ X9, #0xBEEF, LSL #0
    //   MOVK X9, #0xDEAD, LSL #16
    //   ADD X0, X0, X9
    //   LDP X29, X30, [SP, #0]
    //   ADD SP, SP, #16
    //   RET
    // Canonical ABI spec in p0: p0 + 0xDEAD_BEEF (3_735_928_559)
    let code = concat_words(&[
        emit_a64_sub_sp_imm(16),
        emit_a64_stp_sp_off(29, 30, 0),
        emit_a64_movz_hw(9, 0xBEEF, 0),
        emit_a64_movk(9, 0xDEAD, 1),
        emit_a64_add(0, 0, 9),
        emit_a64_ldp_sp_off(29, 30, 0),
        emit_a64_add_sp_imm(16),
        emit_a64_ret(),
    ]);
    let spec = "(bvadd p0 (_ bv3735928559 64))";
    let receipt = verify_aarch64_bytes_z3(&code, spec).expect("live Z3 production frame");
    assert_eq!(receipt.verdict, "unsat");
    assert_eq!(receipt.insn_count, 8);
    assert!(receipt.smt2_bytes > 200);
    println!(
        "PASS prod_frame_off_p0: verdict={} smt2_bytes={} insns={} z3={}",
        receipt.verdict, receipt.smt2_bytes, receipt.insn_count, receipt.z3_bin
    );

    // 1-bit MOVK mutant: flip LSB of imm16 (bit 5 of word 3 -> byte 12 bit 5)
    let mut movk_mutant = code.clone();
    movk_mutant[12] ^= 0x20;
    let mutant_receipt = verify_aarch64_bytes_z3(&movk_mutant, spec).expect("live Z3 movk mutant");
    assert_ne!(mutant_receipt.verdict, receipt.verdict);
    assert_eq!(mutant_receipt.verdict, "sat");
    println!(
        "PASS prod_frame_movk_mutant: verdict={} smt2_bytes={}",
        mutant_receipt.verdict, mutant_receipt.smt2_bytes
    );

    // CompiledAarch64 pre/post-index frame + all hw=0..3 MOVZ/MOVK lanes:
    //   STP X29, X30, [SP, #-16]!
    //   SUB SP, SP, #16
    //   MOVZ X9, #0x4444, LSL #48
    //   MOVK X9, #0x3333, LSL #32
    //   MOVK X9, #0x2222, LSL #16
    //   MOVK X9, #0x1111, LSL #0
    //   ADD X0, X0, X9
    //   ADD SP, SP, #16
    //   LDP X29, X30, [SP], #16
    //   RET
    let code_prepost = concat_words(&[
        emit_a64_stp_sp_pre(29, 30, -16),
        emit_a64_sub_sp_imm(16),
        emit_a64_movz_hw(9, 0x4444, 3),
        emit_a64_movk(9, 0x3333, 2),
        emit_a64_movk(9, 0x2222, 1),
        emit_a64_movk(9, 0x1111, 0),
        emit_a64_add(0, 0, 9),
        emit_a64_add_sp_imm(16),
        emit_a64_ldp_sp_post(29, 30, 16),
        emit_a64_ret(),
    ]);
    let expected: u64 = 0x4444_3333_2222_1111;
    let spec_full = format!("(bvadd p0 (_ bv{expected} 64))");
    let full_receipt =
        verify_aarch64_bytes_z3(&code_prepost, &spec_full).expect("live Z3 pre/post full movk");
    assert_eq!(full_receipt.verdict, "unsat");
    assert_eq!(full_receipt.insn_count, 10);
    println!(
        "PASS prod_frame_prepost_hw0_3: verdict={} smt2_bytes={} insns={}",
        full_receipt.verdict, full_receipt.smt2_bytes, full_receipt.insn_count
    );

    // Fail-closed: unbalanced SP delta at RET
    let unbalanced = concat_words(&[
        emit_a64_sub_sp_imm(16),
        emit_a64_stp_sp_off(29, 30, 0),
        emit_a64_ldp_sp_off(29, 30, 0),
        emit_a64_ret(),
    ]);
    let unbal_err = emit_aarch64_tv_smt2(&unbalanced, "p0").expect_err("unbalanced SP must fail");
    assert!(unbal_err.contains("unbalanced stack pointer delta"), "err={unbal_err}");

    // Fail-closed: LDP from uninitialized stack slot
    let uninit_ldp = concat_words(&[
        emit_a64_sub_sp_imm(16),
        emit_a64_ldp_sp_off(29, 30, 0),
        emit_a64_add_sp_imm(16),
        emit_a64_ret(),
    ]);
    assert!(emit_aarch64_tv_smt2(&uninit_ldp, "p0").is_err());
    println!("PASS unbalanced_sp_and_uninit_ldp_rejected");
}

#[test]
fn xzr_reads_zero_and_discards_writes() {
    // Write to XZR is discarded; x0 = x0 + XZR == x0
    let code = concat_words(&[
        emit_a64_movz(31, 1234),
        emit_a64_add(0, 0, 31),
        emit_a64_ret(),
    ]);
    let receipt = verify_aarch64_bytes_z3(&code, "x0").expect("live Z3 xzr");
    assert_eq!(receipt.verdict, "unsat");
    assert_eq!(receipt.insn_count, 3);
}

#[test]
fn fail_closed_decoder_rejections() {
    assert!(decode_aarch64_program(&[]).is_err());
    assert!(decode_aarch64_program(&[0xC0, 0x03, 0x5F]).is_err());
    assert!(decode_aarch64_program(&emit_a64_add(0, 0, 1)).is_err());
    assert!(decode_aarch64_insn(0x0000_0000).is_err());

    let unknown = concat_words(&[0x0000_0000u32.to_le_bytes(), emit_a64_ret()]);
    assert!(decode_aarch64_program(&unknown).is_err());
    assert!(verify_aarch64_bytes_z3(&unknown, "x0").is_err());

    let early_ret = concat_words(&[emit_a64_ret(), emit_a64_add(0, 0, 1), emit_a64_ret()]);
    assert!(decode_aarch64_program(&early_ret).is_err());

    // Mixed SP operand in ADD imm (Rd=0, Rn=31) rejected fail-closed
    let add_imm_mixed_sp = (0x9100_0000u32 | (1 << 10) | (31 << 5) | 0).to_le_bytes();
    assert!(decode_aarch64_program(&concat_words(&[add_imm_mixed_sp, emit_a64_ret()])).is_err());

    assert!(emit_aarch64_tv_smt2(&emit_a64_ret(), "   ").is_err());

    let decoded = decode_aarch64_program(&concat_words(&[
        emit_a64_add(0, 1, 2),
        emit_a64_ret(),
    ]))
    .expect("valid decode");
    assert_eq!(
        decoded,
        vec![
            Aarch64Insn::AddReg {
                rd: 0,
                rn: 1,
                rm: 2,
            },
            Aarch64Insn::Ret,
        ]
    );
}
