// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

use zero::tv::sbpf_tv::{
    SBPF_OP_ADD64_IMM, SBPF_OP_ADD64_REG, SBPF_OP_AND64_IMM, SBPF_OP_AND64_REG,
    SBPF_OP_ARSH64_IMM, SBPF_OP_ARSH64_REG, SBPF_OP_EXIT, SBPF_OP_LDDW, SBPF_OP_LDXDW,
    SBPF_OP_LSH64_IMM, SBPF_OP_LSH64_REG, SBPF_OP_MOV64_IMM, SBPF_OP_MOV64_REG, SBPF_OP_MUL64_IMM,
    SBPF_OP_MUL64_REG, SBPF_OP_NEG64, SBPF_OP_OR64_IMM, SBPF_OP_OR64_REG, SBPF_OP_RSH64_IMM,
    SBPF_OP_RSH64_REG, SBPF_OP_STXDW, SBPF_OP_SUB64_IMM, SBPF_OP_SUB64_REG, SBPF_OP_XOR64_IMM,
    SBPF_OP_XOR64_REG, SbpfTvAluOp, SbpfTvInsn, decode_sbpf_program, emit_sbpf_alu64_imm,
    emit_sbpf_alu64_reg, emit_sbpf_exit, emit_sbpf_lddw, emit_sbpf_ldxdw_fp, emit_sbpf_neg64,
    emit_sbpf_stxdw_fp, emit_sbpf_tv_smt2, verify_sbpf_bytes_z3,
};

fn raw_slot(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
    let regs = (src << 4) | (dst & 0x0F);
    let ob = off.to_le_bytes();
    let ib = imm.to_le_bytes();
    [opc, regs, ob[0], ob[1], ib[0], ib[1], ib[2], ib[3]]
}

fn concat_bytes(slices: &[&[u8]]) -> Vec<u8> {
    let total: usize = slices.iter().map(|s| s.len()).sum();
    let mut out = Vec::with_capacity(total);
    for s in slices {
        out.extend_from_slice(s);
    }
    out
}

#[test]
fn opcode_constants_match_sbpf_v2_isa() {
    assert_eq!(SBPF_OP_ADD64_IMM, 0x07);
    assert_eq!(SBPF_OP_ADD64_REG, 0x0F);
    assert_eq!(SBPF_OP_SUB64_IMM, 0x17);
    assert_eq!(SBPF_OP_SUB64_REG, 0x1F);
    assert_eq!(SBPF_OP_MUL64_IMM, 0x27);
    assert_eq!(SBPF_OP_MUL64_REG, 0x2F);
    assert_eq!(SBPF_OP_OR64_IMM, 0x47);
    assert_eq!(SBPF_OP_OR64_REG, 0x4F);
    assert_eq!(SBPF_OP_AND64_IMM, 0x57);
    assert_eq!(SBPF_OP_AND64_REG, 0x5F);
    assert_eq!(SBPF_OP_LSH64_IMM, 0x67);
    assert_eq!(SBPF_OP_LSH64_REG, 0x6F);
    assert_eq!(SBPF_OP_RSH64_IMM, 0x77);
    assert_eq!(SBPF_OP_RSH64_REG, 0x7F);
    assert_eq!(SBPF_OP_NEG64, 0x87);
    assert_eq!(SBPF_OP_XOR64_IMM, 0xA7);
    assert_eq!(SBPF_OP_XOR64_REG, 0xAF);
    assert_eq!(SBPF_OP_MOV64_IMM, 0xB7);
    assert_eq!(SBPF_OP_MOV64_REG, 0xBF);
    assert_eq!(SBPF_OP_ARSH64_IMM, 0xC7);
    assert_eq!(SBPF_OP_ARSH64_REG, 0xCF);
    assert_eq!(SBPF_OP_LDDW, 0x18);
    assert_eq!(SBPF_OP_LDXDW, 0x79);
    assert_eq!(SBPF_OP_STXDW, 0x7B);
    assert_eq!(SBPF_OP_EXIT, 0x95);
}

#[test]
fn kernel_add_xor_unsat_and_mutant_sat() {
    // r0 = (p0 + p1) ^ p2   (ABI: p0=r1, p1=r2, p2=r3)
    let i0 = emit_sbpf_alu64_reg(SbpfTvAluOp::Mov, 0, 1).expect("mov");
    let i1 = emit_sbpf_alu64_reg(SbpfTvAluOp::Add, 0, 2).expect("add");
    let i2 = emit_sbpf_alu64_reg(SbpfTvAluOp::Xor, 0, 3).expect("xor");
    let i3 = emit_sbpf_exit();
    let code = concat_bytes(&[&i0, &i1, &i2, &i3]);
    let spec = "(bvxor (bvadd p0 p1) p2)";

    let smt2 = emit_sbpf_tv_smt2(&code, spec).expect("emit SMT2");
    assert!(smt2.contains("(set-logic QF_BV)"));
    assert!(smt2.contains("(declare-const r0 (_ BitVec 64))"));
    assert!(smt2.contains("(declare-const r10 (_ BitVec 64))"));
    assert!(smt2.contains("(define-fun p0 () (_ BitVec 64) r1)"));
    assert!(smt2.contains("(define-fun p4 () (_ BitVec 64) r5)"));

    let receipt = verify_sbpf_bytes_z3(&code, spec).expect("live Z3 unsat");
    assert_eq!(receipt.verdict, "unsat");
    assert_eq!(receipt.insn_count, 4);
    assert!(receipt.smt2_bytes > 200);
    assert!(!receipt.z3_bin.is_empty());
    assert_eq!(receipt.raw_output, "unsat");
    println!(
        "PASS add_xor: verdict={} insns={} smt2_bytes={} z3={}",
        receipt.verdict, receipt.insn_count, receipt.smt2_bytes, receipt.z3_bin
    );

    // 1-bit mutant: flip ADD64_REG (0x0f) -> SUB64_REG (0x1f) at byte 8 (bit 4)
    let mut mutant = code.clone();
    mutant[8] ^= 0x10;
    let m_receipt = verify_sbpf_bytes_z3(&mutant, spec).expect("live Z3 mutant");
    assert_ne!(m_receipt.verdict, receipt.verdict);
    assert_eq!(m_receipt.verdict, "sat");
    println!(
        "PASS add_xor_mutant: verdict={} smt2_bytes={}",
        m_receipt.verdict, m_receipt.smt2_bytes
    );
}

#[test]
fn kernel_mul_add_imm_unsat_and_mutant_sat() {
    // r0 = p0 * p1 + 7
    let i0 = emit_sbpf_alu64_reg(SbpfTvAluOp::Mov, 0, 1).expect("mov");
    let i1 = emit_sbpf_alu64_reg(SbpfTvAluOp::Mul, 0, 2).expect("mul");
    let i2 = emit_sbpf_alu64_imm(SbpfTvAluOp::Add, 0, 7).expect("add imm");
    let i3 = emit_sbpf_exit();
    let code = concat_bytes(&[&i0, &i1, &i2, &i3]);
    let spec = "(bvadd (bvmul p0 p1) (_ bv7 64))";

    let receipt = verify_sbpf_bytes_z3(&code, spec).expect("live Z3 unsat");
    assert_eq!(receipt.verdict, "unsat");
    assert_eq!(receipt.insn_count, 4);
    println!(
        "PASS mul_add_imm: verdict={} insns={} smt2_bytes={} z3={}",
        receipt.verdict, receipt.insn_count, receipt.smt2_bytes, receipt.z3_bin
    );

    // 1-bit mutant: flip LSB of imm 7 -> 6 at slot 2 byte 4 (overall byte 20)
    let mut mutant = code.clone();
    mutant[20] ^= 0x01;
    let m_receipt = verify_sbpf_bytes_z3(&mutant, spec).expect("live Z3 mutant");
    assert_ne!(m_receipt.verdict, receipt.verdict);
    assert_eq!(m_receipt.verdict, "sat");
    println!(
        "PASS mul_add_imm_mutant: verdict={} smt2_bytes={}",
        m_receipt.verdict, m_receipt.smt2_bytes
    );
}

#[test]
fn kernel_diff_of_squares_unsat_and_mutant_sat() {
    // r0 = (p0 - p1) * (p0 + p1) == p0*p0 - p1*p1 mod 2^64
    let i0 = emit_sbpf_alu64_reg(SbpfTvAluOp::Mov, 6, 1).expect("mov");
    let i1 = emit_sbpf_alu64_reg(SbpfTvAluOp::Sub, 6, 2).expect("sub");
    let i2 = emit_sbpf_alu64_reg(SbpfTvAluOp::Mov, 7, 1).expect("mov");
    let i3 = emit_sbpf_alu64_reg(SbpfTvAluOp::Add, 7, 2).expect("add");
    let i4 = emit_sbpf_alu64_reg(SbpfTvAluOp::Mov, 0, 6).expect("mov");
    let i5 = emit_sbpf_alu64_reg(SbpfTvAluOp::Mul, 0, 7).expect("mul");
    let i6 = emit_sbpf_exit();
    let code = concat_bytes(&[&i0, &i1, &i2, &i3, &i4, &i5, &i6]);
    let spec = "(bvsub (bvmul p0 p0) (bvmul p1 p1))";

    let receipt = verify_sbpf_bytes_z3(&code, spec).expect("live Z3 unsat");
    assert_eq!(receipt.verdict, "unsat");
    assert_eq!(receipt.insn_count, 7);
    println!(
        "PASS diff_of_squares: verdict={} insns={} smt2_bytes={} z3={}",
        receipt.verdict, receipt.insn_count, receipt.smt2_bytes, receipt.z3_bin
    );

    // 1-bit mutant: flip SUB64_REG (0x1f) -> ADD64_REG (0x0f) at byte 8 (bit 4)
    let mut mutant = code.clone();
    mutant[8] ^= 0x10;
    let m_receipt = verify_sbpf_bytes_z3(&mutant, spec).expect("live Z3 mutant");
    assert_ne!(m_receipt.verdict, receipt.verdict);
    assert_eq!(m_receipt.verdict, "sat");
    println!(
        "PASS diff_of_squares_mutant: verdict={} smt2_bytes={}",
        m_receipt.verdict, m_receipt.smt2_bytes
    );
}

#[test]
fn kernel_lddw_shift_xor_unsat_and_mutant_sat() {
    // r6 = 0x0123_4567_89AB_CDEF
    // r0 = ((p0 << 5) ^ r6) >> 3
    let c: u64 = 0x0123_4567_89AB_CDEF;
    let i0 = emit_sbpf_lddw(6, c).expect("lddw");
    let i1 = emit_sbpf_alu64_reg(SbpfTvAluOp::Mov, 0, 1).expect("mov");
    let i2 = emit_sbpf_alu64_imm(SbpfTvAluOp::Lsh, 0, 5).expect("lsh");
    let i3 = emit_sbpf_alu64_reg(SbpfTvAluOp::Xor, 0, 6).expect("xor");
    let i4 = emit_sbpf_alu64_imm(SbpfTvAluOp::Rsh, 0, 3).expect("rsh");
    let i5 = emit_sbpf_exit();
    let code = concat_bytes(&[&i0, &i1, &i2, &i3, &i4, &i5]);
    let spec = format!("(bvlshr (bvxor (bvshl p0 (_ bv5 64)) (_ bv{c} 64)) (_ bv3 64))");

    let smt2 = emit_sbpf_tv_smt2(&code, &spec).expect("emit SMT2");
    assert!(smt2.contains("#x000000000000003f"));

    let receipt = verify_sbpf_bytes_z3(&code, &spec).expect("live Z3 unsat");
    assert_eq!(receipt.verdict, "unsat");
    assert_eq!(receipt.insn_count, 6);
    println!(
        "PASS lddw_shift_xor: verdict={} insns={} smt2_bytes={} z3={}",
        receipt.verdict, receipt.insn_count, receipt.smt2_bytes, receipt.z3_bin
    );

    // 1-bit mutant in LDDW upper 32-bit immediate slot (slot 1 byte 4 -> overall byte 12)
    let mut mutant = code.clone();
    mutant[12] ^= 0x01;
    let m_receipt = verify_sbpf_bytes_z3(&mutant, &spec).expect("live Z3 mutant");
    assert_ne!(m_receipt.verdict, receipt.verdict);
    assert_eq!(m_receipt.verdict, "sat");
    println!(
        "PASS lddw_shift_xor_mutant: verdict={} smt2_bytes={}",
        m_receipt.verdict, m_receipt.smt2_bytes
    );
}

#[test]
fn kernel_or_and_sext_mov_and_reg_shift_masking() {
    // Sign-extended MOV64_IMM (-1 -> u64::MAX), AND/OR, dynamic reg shift masking (67 & 63 == 3)
    let i0 = emit_sbpf_alu64_imm(SbpfTvAluOp::Mov, 6, -1).expect("mov -1");
    let i1 = emit_sbpf_alu64_imm(SbpfTvAluOp::Mov, 7, 67).expect("mov 67");
    let i2 = emit_sbpf_alu64_reg(SbpfTvAluOp::Mov, 0, 1).expect("mov");
    let i3 = emit_sbpf_alu64_reg(SbpfTvAluOp::And, 0, 6).expect("and");
    let i4 = emit_sbpf_alu64_reg(SbpfTvAluOp::Lsh, 0, 7).expect("lsh reg");
    let i5 = emit_sbpf_alu64_reg(SbpfTvAluOp::Rsh, 0, 7).expect("rsh reg");
    let i6 = emit_sbpf_alu64_reg(SbpfTvAluOp::Or, 0, 10).expect("or r10");
    let i7 = emit_sbpf_exit();
    let code = concat_bytes(&[&i0, &i1, &i2, &i3, &i4, &i5, &i6, &i7]);
    let spec = "(bvor (bvlshr (bvshl p0 (_ bv3 64)) (_ bv3 64)) r10)";

    let receipt = verify_sbpf_bytes_z3(&code, spec).expect("live Z3 unsat");
    assert_eq!(receipt.verdict, "unsat");
    assert_eq!(receipt.insn_count, 8);
    println!(
        "PASS sext_and_or_reg_shift_mask_r10read: verdict={} insns={} smt2_bytes={}",
        receipt.verdict, receipt.insn_count, receipt.smt2_bytes
    );

    // Flip OR64_REG (0x4f) -> AND64_REG (0x5f) at slot 6 (byte 48)
    let mut mutant = code.clone();
    mutant[48] ^= 0x10;
    let m_receipt = verify_sbpf_bytes_z3(&mutant, spec).expect("live Z3 mutant");
    assert_ne!(m_receipt.verdict, receipt.verdict);
    assert_eq!(m_receipt.verdict, "sat");
}

#[test]
fn kernel_frame_spill_prologue_unsat_and_mutants_sat() {
    // Production compile_sbpf_so shape:
    //   STXDW [r10-8], r1
    //   STXDW [r10-16], r2
    //   LDXDW r0, [r10-8]
    //   LDXDW r6, [r10-16]
    //   ADD64 r0, r6
    //   EXIT
    let i0 = emit_sbpf_stxdw_fp(-8, 1).expect("stxdw -8");
    let i1 = emit_sbpf_stxdw_fp(-16, 2).expect("stxdw -16");
    let i2 = emit_sbpf_ldxdw_fp(0, -8).expect("ldxdw -8");
    let i3 = emit_sbpf_ldxdw_fp(6, -16).expect("ldxdw -16");
    let i4 = emit_sbpf_alu64_reg(SbpfTvAluOp::Add, 0, 6).expect("add");
    let i5 = emit_sbpf_exit();
    let code = concat_bytes(&[&i0, &i1, &i2, &i3, &i4, &i5]);
    let spec = "(bvadd p0 p1)";

    let receipt = verify_sbpf_bytes_z3(&code, spec).expect("live Z3 frame spill unsat");
    assert_eq!(receipt.verdict, "unsat");
    assert_eq!(receipt.insn_count, 6);
    println!(
        "PASS frame_spill_prologue: verdict={} insns={} smt2_bytes={} z3={}",
        receipt.verdict, receipt.insn_count, receipt.smt2_bytes, receipt.z3_bin
    );

    // 1-bit ALU mutant: flip ADD64_REG (0x0f) -> SUB64_REG (0x1f) at slot 4 (byte 32)
    let mut alu_mutant = code.clone();
    alu_mutant[32] ^= 0x10;
    let m1 = verify_sbpf_bytes_z3(&alu_mutant, spec).expect("live Z3 frame ALU mutant");
    assert_ne!(m1.verdict, receipt.verdict);
    assert_eq!(m1.verdict, "sat");

    // 1-bit stack-offset mutant: flip [r10-16] (0xf0) -> [r10-8] (0xf8) in slot 3 (byte 26 bit 3)
    let mut off_mutant = code.clone();
    off_mutant[26] ^= 0x08;
    let m2 = verify_sbpf_bytes_z3(&off_mutant, spec).expect("live Z3 frame offset mutant");
    assert_ne!(m2.verdict, receipt.verdict);
    assert_eq!(m2.verdict, "sat");
    println!(
        "PASS frame_spill_mutants: alu_verdict={} off_verdict={}",
        m1.verdict, m2.verdict
    );
}

#[test]
fn kernel_arsh64_and_neg64_unsat_and_mutant_sat() {
    // r0 = (-(p0 >>a 4)) >>a (p1 & 63)
    let i0 = emit_sbpf_alu64_reg(SbpfTvAluOp::Mov, 0, 1).expect("mov");
    let i1 = emit_sbpf_alu64_imm(SbpfTvAluOp::Arsh, 0, 4).expect("arsh imm");
    let i2 = emit_sbpf_neg64(0).expect("neg64");
    let i3 = emit_sbpf_alu64_reg(SbpfTvAluOp::Arsh, 0, 2).expect("arsh reg");
    let i4 = emit_sbpf_exit();
    let code = concat_bytes(&[&i0, &i1, &i2, &i3, &i4]);
    let spec = "(bvashr (bvneg (bvashr p0 (_ bv4 64))) (bvand p1 #x000000000000003f))";

    let receipt = verify_sbpf_bytes_z3(&code, spec).expect("live Z3 arsh/neg unsat");
    assert_eq!(receipt.verdict, "unsat");
    assert_eq!(receipt.insn_count, 5);
    println!(
        "PASS arsh64_neg64: verdict={} insns={} smt2_bytes={} z3={}",
        receipt.verdict, receipt.insn_count, receipt.smt2_bytes, receipt.z3_bin
    );

    // 1-bit mutant: flip ARSH64_IMM (0xc7) -> RSH64_IMM? No, 0xc7 ^ 0x80 = 0x47 (OR64_IMM)
    let mut mutant = code.clone();
    mutant[8] ^= 0x80;
    let m_receipt = verify_sbpf_bytes_z3(&mutant, spec).expect("live Z3 arsh mutant");
    assert_ne!(m_receipt.verdict, receipt.verdict);
    assert_eq!(m_receipt.verdict, "sat");
    println!(
        "PASS arsh64_neg64_mutant: verdict={} smt2_bytes={}",
        m_receipt.verdict, m_receipt.smt2_bytes
    );
}

#[test]
fn fail_closed_decoder_verifier_and_emitter_rejections() {
    let exit = emit_sbpf_exit();

    // Empty and unaligned buffers
    assert!(decode_sbpf_program(&[]).is_err());
    assert!(decode_sbpf_program(&[0x95, 0x00, 0x00]).is_err());

    // Shift immediate bounds: reject imm < 0 and imm >= 64 for LSH64/RSH64/ARSH64
    for opc in [SBPF_OP_LSH64_IMM, SBPF_OP_RSH64_IMM, SBPF_OP_ARSH64_IMM] {
        for bad_imm in [-1i32, 64i32, 128i32] {
            let slot = raw_slot(opc, 0, 0, 0, bad_imm);
            assert!(
                decode_sbpf_program(&concat_bytes(&[&slot, &exit])).is_err(),
                "expected Err for opc=0x{opc:02x} imm={bad_imm}"
            );
        }
    }
    assert!(emit_sbpf_alu64_imm(SbpfTvAluOp::Lsh, 0, 64).is_err());
    assert!(emit_sbpf_alu64_imm(SbpfTvAluOp::Rsh, 0, -1).is_err());
    assert!(emit_sbpf_alu64_imm(SbpfTvAluOp::Arsh, 0, 64).is_err());

    // Uninitialized stack slot read [r10 - 24] must fail closed
    let ld_uninit = emit_sbpf_ldxdw_fp(0, -24).expect("ldxdw -24");
    let uninit_err =
        verify_sbpf_bytes_z3(&concat_bytes(&[&ld_uninit, &exit]), "p0").expect_err("must fail");
    assert!(uninit_err.contains("uninitialized"), "err={uninit_err}");

    // Out-of-range, unaligned, non-r10 base, or non-zero imm LDXDW/STXDW rejected
    for bad_off in [0i16, 8i16, -4i16, -12i16, -520i16] {
        let bad_ld = raw_slot(SBPF_OP_LDXDW, 0, 10, bad_off, 0);
        let bad_st = raw_slot(SBPF_OP_STXDW, 10, 1, bad_off, 0);
        assert!(decode_sbpf_program(&concat_bytes(&[&bad_ld, &exit])).is_err());
        assert!(decode_sbpf_program(&concat_bytes(&[&bad_st, &exit])).is_err());
        assert!(emit_sbpf_ldxdw_fp(0, bad_off).is_err());
        assert!(emit_sbpf_stxdw_fp(bad_off, 1).is_err());
    }
    let bad_ld_base = raw_slot(SBPF_OP_LDXDW, 0, 1, -8, 0);
    let bad_st_base = raw_slot(SBPF_OP_STXDW, 1, 2, -8, 0);
    let bad_ld_dst10 = raw_slot(SBPF_OP_LDXDW, 10, 10, -8, 0);
    let bad_ld_imm = raw_slot(SBPF_OP_LDXDW, 0, 10, -8, 1);
    let bad_st_imm = raw_slot(SBPF_OP_STXDW, 10, 1, -8, 1);
    for slot in [bad_ld_base, bad_st_base, bad_ld_dst10, bad_ld_imm, bad_st_imm] {
        assert!(decode_sbpf_program(&concat_bytes(&[&slot, &exit])).is_err());
    }

    // Malformed NEG64
    for slot in [
        raw_slot(0x8F, 0, 1, 0, 0),
        raw_slot(SBPF_OP_NEG64, 0, 1, 0, 0),
        raw_slot(SBPF_OP_NEG64, 0, 0, 4, 0),
        raw_slot(SBPF_OP_NEG64, 0, 0, 0, 1),
        raw_slot(SBPF_OP_NEG64, 10, 0, 0, 0),
    ] {
        assert!(decode_sbpf_program(&concat_bytes(&[&slot, &exit])).is_err());
    }

    // Writing to read-only r10 via ALU64 reg, ALU64 imm, NEG64, LDDW, LDXDW
    assert!(emit_sbpf_alu64_reg(SbpfTvAluOp::Mov, 10, 1).is_err());
    assert!(emit_sbpf_alu64_imm(SbpfTvAluOp::Add, 10, 8).is_err());
    assert!(emit_sbpf_neg64(10).is_err());
    assert!(emit_sbpf_lddw(10, 42).is_err());
    assert!(emit_sbpf_ldxdw_fp(10, -8).is_err());
    assert!(emit_sbpf_alu64_reg(SbpfTvAluOp::Mov, 11, 1).is_err());
    assert!(emit_sbpf_stxdw_fp(-8, 11).is_err());

    let wr_r10_imm = raw_slot(SBPF_OP_ADD64_IMM, 10, 0, 0, 8);
    assert!(verify_sbpf_bytes_z3(&concat_bytes(&[&wr_r10_imm, &exit]), "p0").is_err());

    // Truncated and malformed LDDW
    let lddw_lo_only = raw_slot(SBPF_OP_LDDW, 1, 0, 0, 1);
    assert!(decode_sbpf_program(&lddw_lo_only).is_err());
    assert!(decode_sbpf_program(&concat_bytes(&[&lddw_lo_only, &exit])).is_err());
    let lddw_bad_hi = raw_slot(0x00, 1, 0, 0, 0);
    assert!(decode_sbpf_program(&concat_bytes(&[&lddw_lo_only, &lddw_bad_hi, &exit])).is_err());
    let lddw_bad_src = raw_slot(SBPF_OP_LDDW, 1, 2, 0, 0);
    let lddw_ok_hi = raw_slot(0x00, 0, 0, 0, 0);
    assert!(decode_sbpf_program(&concat_bytes(&[&lddw_bad_src, &lddw_ok_hi, &exit])).is_err());

    // Missing EXIT, early EXIT, non-canonical EXIT
    let mov_r0_p0 = emit_sbpf_alu64_reg(SbpfTvAluOp::Mov, 0, 1).expect("mov");
    assert!(decode_sbpf_program(&mov_r0_p0).is_err());
    assert!(decode_sbpf_program(&concat_bytes(&[&exit, &mov_r0_p0, &exit])).is_err());
    let bad_exit = raw_slot(SBPF_OP_EXIT, 0, 0, 0, 1);
    assert!(decode_sbpf_program(&bad_exit).is_err());

    // Unknown opcodes (DIV64_IMM 0x37, CALL 0x85, zero 0x00)
    for bad_opc in [0x37u8, 0x85u8, 0x00u8] {
        let bad = raw_slot(bad_opc, 0, 0, 0, 1);
        assert!(decode_sbpf_program(&concat_bytes(&[&bad, &exit])).is_err());
    }

    // Out-of-bounds registers (dst=11, src=11), non-zero src in K-mode, non-zero off in ALU64
    for slot in [
        raw_slot(SBPF_OP_MOV64_IMM, 11, 0, 0, 1),
        raw_slot(SBPF_OP_MOV64_REG, 0, 11, 0, 0),
        raw_slot(SBPF_OP_ADD64_IMM, 0, 1, 0, 1),
        raw_slot(SBPF_OP_ADD64_REG, 0, 1, 4, 0),
    ] {
        assert!(decode_sbpf_program(&concat_bytes(&[&slot, &exit])).is_err());
    }

    // Empty spec_expr rejected
    assert!(emit_sbpf_tv_smt2(&exit, "   ").is_err());
    assert!(verify_sbpf_bytes_z3(&exit, "").is_err());

    // Roundtrip decode check
    let decoded = decode_sbpf_program(&concat_bytes(&[&mov_r0_p0, &exit])).expect("valid decode");
    assert_eq!(
        decoded,
        vec![
            SbpfTvInsn::Alu64Reg {
                op: SbpfTvAluOp::Mov,
                dst: 0,
                src: 1,
            },
            SbpfTvInsn::Exit,
        ]
    );
    println!("PASS fail_closed_decoder_verifier_and_emitter_rejections");
}
