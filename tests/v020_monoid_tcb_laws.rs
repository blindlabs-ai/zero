#![forbid(unsafe_code)]

#[path = "common/elf_rel.rs"]
mod elf_rel;

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use zero::ir::{
    AluKind, ArchProfile, BinaryFormat, BinaryLayout, BlockLoweringWitness, BufAccess, BufDecl,
    ElemTy, EquivWitness, Function, MachineInstr, MachineOp, MachineOperand, PhysReg, RegMap,
    RvsdgModule, ValueDomain,
};
use zero::tcb::{
    ZERO_AXIOMS_SHA256, ZERO_TCB_SPEC_SHA256, check_lowering, sha256_hex, verify_zero_axioms_digest,
};

fn insn(op: MachineOp, bytes: Vec<u8>) -> (MachineInstr, Vec<u8>) {
    (
        MachineInstr {
            op,
            source_node: None,
            byte_len: bytes.len() as u8,
        },
        bytes,
    )
}

fn build_monoid_module_and_equiv(
    pairs: Vec<(MachineInstr, Vec<u8>)>,
) -> (RvsdgModule, EquivWitness) {
    let mut f = Function::new("v020_monoid_tcb_kernel");
    f.bufs.push(BufDecl {
        id: 0,
        name: "src".to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::U8,
        lanes: 1,
        static_len: Some(64),
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    });
    f.return_tys = vec![];
    f.set_results(f.root_region, vec![]);
    let root = f.root_region;
    let module = RvsdgModule::single(f);

    let mut reg_map = RegMap {
        profile: ArchProfile::X86_64Avx2,
        buf_regs: BTreeMap::from([(0u8, PhysReg::gpr(4))]), // RDI
        peak_gprs: 5,
        peak_vecs: 4,
        ..Default::default()
    };
    reg_map.callee_saved.clear();

    let mut text = Vec::new();
    let mut instrs = Vec::with_capacity(pairs.len());
    for (mi, bytes) in pairs {
        text.extend_from_slice(&bytes);
        instrs.push(mi);
    }
    let code_len = text.len();
    let (elf_bytes, code_offset) = elf_rel::build_elf64_rel_x86(&text);
    let equiv = EquivWitness {
        profile: ArchProfile::X86_64Avx2,
        reg_map,
        blocks: vec![BlockLoweringWitness {
            block_id: 0,
            region: root,
            byte_offset: 0,
            byte_len: code_len,
            instrs,
        }],
        layout: BinaryLayout {
            format: BinaryFormat::Elf64Rel,
            entry_offset: 0,
            code_offset,
            code_len,
            const_pool_len: 0,
            stack_nx: true,
            wx_enforced: true,
        },
        bytes: elf_bytes,
    };
    (module, equiv)
}

fn load_ymm(dst_vec: u8) -> (MachineInstr, Vec<u8>) {
    // vmovdqu ymm{dst_vec}, [rdi]
    let modrm = (dst_vec << 3) | 7;
    insn(
        MachineOp::Load {
            dst: PhysReg::vec(dst_vec),
            buf: 0,
            idx: MachineOperand::Imm(0),
            elem_ty: ElemTy::U8,
        },
        vec![0xC5, 0xFE, 0x6F, modrm],
    )
}

fn check_case(
    pairs: Vec<(MachineInstr, Vec<u8>)>,
) -> Result<(usize, usize), zero::ir::DangerSignal> {
    let (module, equiv) = build_monoid_module_and_equiv(pairs);
    check_lowering(&module, &equiv)
}

#[test]
fn vpmovmskb_exact_gpr_vec_and_tamper_knockout() {
    // vpmovmskb eax, ymm0 (RAX = gpr(0), hw=0) and vpmovmskb esi, ymm1 (RSI = gpr(3), hw=6)
    let ok_rax = check_case(vec![
        load_ymm(0),
        insn(
            MachineOp::Mov {
                dst: PhysReg::gpr(0),
                src: MachineOperand::Reg(PhysReg::vec(0)),
            },
            vec![0xC5, 0xFD, 0xD7, 0xC0],
        ),
        insn(MachineOp::NopMarker, vec![0xC5, 0xF8, 0x77]),
        insn(MachineOp::Ret { vals: vec![] }, vec![0xC3]),
    ]);
    assert!(ok_rax.is_ok(), "vpmovmskb eax, ymm0 must pass: {ok_rax:?}");

    let ok_rsi = check_case(vec![
        load_ymm(1),
        insn(
            MachineOp::Mov {
                dst: PhysReg::gpr(3),
                src: MachineOperand::Reg(PhysReg::vec(1)),
            },
            vec![0xC5, 0xFD, 0xD7, 0xF1],
        ),
        insn(MachineOp::NopMarker, vec![0xC5, 0xF8, 0x77]),
        insn(MachineOp::Ret { vals: vec![] }, vec![0xC3]),
    ]);
    assert!(ok_rsi.is_ok(), "vpmovmskb esi, ymm1 must pass: {ok_rsi:?}");

    let bad_cases: [(&str, Vec<u8>); 6] = [
        ("1-bit opc pun 0xD7 -> 0xD6", vec![0xC5, 0xFD, 0xD6, 0xC0]),
        ("pp tampering 66 -> None", vec![0xC5, 0xFC, 0xD7, 0xC0]),
        ("W=1 tampering", vec![0xC4, 0xE1, 0xFD, 0xD7, 0xC0]),
        ("vvvv != 0 tampering", vec![0xC5, 0xF5, 0xD7, 0xC0]),
        (
            "dst GPR tampering (RCX instead of RAX)",
            vec![0xC5, 0xFD, 0xD7, 0xC8],
        ),
        (
            "src Vec tampering (YMM1 instead of YMM0)",
            vec![0xC5, 0xFD, 0xD7, 0xC1],
        ),
    ];
    for (label, bytes) in bad_cases {
        let bad = check_case(vec![
            load_ymm(0),
            load_ymm(1),
            insn(
                MachineOp::Mov {
                    dst: PhysReg::gpr(0),
                    src: MachineOperand::Reg(PhysReg::vec(0)),
                },
                bytes,
            ),
            insn(MachineOp::Ret { vals: vec![] }, vec![0xC3]),
        ]);
        assert_ne!(bad.is_ok(), ok_rax.is_ok(), "{label}");
        assert!(bad.is_err(), "{label} must be rejected");
    }
}

#[test]
fn vpshufb_exact_lut_shuffle_and_tamper_knockout() {
    // vpshufb ymm2, ymm1, ymm0: C4 E2 75 00 D0
    let ok_shuf = check_case(vec![
        load_ymm(0),
        load_ymm(1),
        insn(
            MachineOp::SimdShuffle {
                dst: PhysReg::vec(2),
                lhs: PhysReg::vec(1),
                rhs: PhysReg::vec(0),
                lanes: 32,
            },
            vec![0xC4, 0xE2, 0x75, 0x00, 0xD0],
        ),
        insn(MachineOp::NopMarker, vec![0xC5, 0xF8, 0x77]),
        insn(MachineOp::Ret { vals: vec![] }, vec![0xC3]),
    ]);
    assert!(ok_shuf.is_ok(), "vpshufb must pass: {ok_shuf:?}");

    // vinserti128 ymm2, ymm1, xmm0, 1: C4 E3 75 38 D0 01
    let ok_ins = check_case(vec![
        load_ymm(0),
        load_ymm(1),
        insn(
            MachineOp::SimdShuffle {
                dst: PhysReg::vec(2),
                lhs: PhysReg::vec(1),
                rhs: PhysReg::vec(0),
                lanes: 2,
            },
            vec![0xC4, 0xE3, 0x75, 0x38, 0xD0, 0x01],
        ),
        insn(MachineOp::NopMarker, vec![0xC5, 0xF8, 0x77]),
        insn(MachineOp::Ret { vals: vec![] }, vec![0xC3]),
    ]);
    assert!(ok_ins.is_ok(), "vinserti128 must pass: {ok_ins:?}");

    let bad_cases: [(&str, Vec<u8>); 6] = [
        (
            "1-bit opc pun 0x00 -> 0x01",
            vec![0xC4, 0xE2, 0x75, 0x01, 0xD0],
        ),
        (
            "map=2 -> map=1 tampering",
            vec![0xC4, 0xE1, 0x75, 0x00, 0xD0],
        ),
        ("W=1 tampering", vec![0xC4, 0xE2, 0xF5, 0x00, 0xD0]),
        (
            "dst reg tampering (YMM3 vs YMM2)",
            vec![0xC4, 0xE2, 0x75, 0x00, 0xD8],
        ),
        (
            "vvvv tampering (YMM0 vs YMM1)",
            vec![0xC4, 0xE2, 0x7D, 0x00, 0xD0],
        ),
        (
            "rm tampering (YMM3 vs YMM0)",
            vec![0xC4, 0xE2, 0x75, 0x00, 0xD3],
        ),
    ];
    for (label, bytes) in bad_cases {
        let bad = check_case(vec![
            load_ymm(0),
            load_ymm(1),
            insn(
                MachineOp::SimdShuffle {
                    dst: PhysReg::vec(2),
                    lhs: PhysReg::vec(1),
                    rhs: PhysReg::vec(0),
                    lanes: 32,
                },
                bytes,
            ),
            insn(MachineOp::Ret { vals: vec![] }, vec![0xC3]),
        ]);
        assert_ne!(bad.is_ok(), ok_shuf.is_ok(), "{label}");
        assert!(bad.is_err(), "{label} must be rejected");
    }
}

#[test]
fn vpunpck_and_vpsadbw_exact_and_tamper_knockout() {
    let valid_opcs = [
        ("vpunpcklbw", 0x60u8),
        ("vpunpcklwd", 0x61),
        ("vpunpckhbw", 0x68),
        ("vpunpckhwd", 0x69),
        ("vpunpcklqdq", 0x6C),
        ("vpsadbw", 0xF6),
    ];
    for (name, opc) in valid_opcs {
        let ok = check_case(vec![
            load_ymm(0),
            load_ymm(1),
            insn(
                MachineOp::SimdPack {
                    dst: PhysReg::vec(2),
                    lhs: PhysReg::vec(1),
                    rhs: PhysReg::vec(0),
                    src_ty: ElemTy::U8,
                    dst_ty: ElemTy::U16,
                    saturating: false,
                },
                vec![0xC5, 0xF5, opc, 0xD0],
            ),
            insn(MachineOp::NopMarker, vec![0xC5, 0xF8, 0x77]),
            insn(MachineOp::Ret { vals: vec![] }, vec![0xC3]),
        ]);
        assert!(ok.is_ok(), "{name} ({opc:#04x}) must pass: {ok:?}");
    }

    let bad_cases: [(&str, Vec<u8>); 7] = [
        ("opc pun 0x60 -> 0x62", vec![0xC5, 0xF5, 0x62, 0xD0]),
        ("opc pun 0x68 -> 0x6A", vec![0xC5, 0xF5, 0x6A, 0xD0]),
        ("opc pun 0xF6 -> 0xF7", vec![0xC5, 0xF5, 0xF7, 0xD0]),
        (
            "pp tampering 66 -> None on vpsadbw",
            vec![0xC5, 0xF4, 0xF6, 0xD0],
        ),
        (
            "W=1 tampering on vpsadbw",
            vec![0xC4, 0xE1, 0xF5, 0xF6, 0xD0],
        ),
        (
            "dst reg tampering (YMM3 vs YMM2)",
            vec![0xC5, 0xF5, 0xF6, 0xD8],
        ),
        ("rm tampering (YMM3 vs YMM0)", vec![0xC5, 0xF5, 0x60, 0xD3]),
    ];
    for (label, bytes) in bad_cases {
        let bad = check_case(vec![
            load_ymm(0),
            load_ymm(1),
            insn(
                MachineOp::SimdPack {
                    dst: PhysReg::vec(2),
                    lhs: PhysReg::vec(1),
                    rhs: PhysReg::vec(0),
                    src_ty: ElemTy::U8,
                    dst_ty: ElemTy::U16,
                    saturating: false,
                },
                bytes,
            ),
            insn(MachineOp::Ret { vals: vec![] }, vec![0xC3]),
        ]);
        assert!(bad.is_err(), "{label} must be rejected");
    }
}

#[test]
fn scalar_popcnt_tzcnt_and_monoid_loop_end_to_end() {
    // Combines vmovdqu + vpor + vpaddd + vpmovmskb + scalar popcnt/tzcnt + vzeroupper + ret
    let ok = check_case(vec![
        load_ymm(0),
        load_ymm(1),
        // vpor ymm1, ymm1, ymm0
        insn(
            MachineOp::Alu {
                kind: AluKind::Or,
                dst: PhysReg::vec(1),
                lhs: PhysReg::vec(1),
                rhs: MachineOperand::Reg(PhysReg::vec(0)),
                width_bits: 8,
            },
            vec![0xC5, 0xF5, 0xEB, 0xC8],
        ),
        // vpaddd ymm2, ymm1, ymm0
        insn(
            MachineOp::Alu {
                kind: AluKind::Add,
                dst: PhysReg::vec(2),
                lhs: PhysReg::vec(1),
                rhs: MachineOperand::Reg(PhysReg::vec(0)),
                width_bits: 32,
            },
            vec![0xC5, 0xF5, 0xFE, 0xD0],
        ),
        // vpmovmskb eax, ymm1
        insn(
            MachineOp::Mov {
                dst: PhysReg::gpr(0),
                src: MachineOperand::Reg(PhysReg::vec(1)),
            },
            vec![0xC5, 0xFD, 0xD7, 0xC1],
        ),
        // popcnt rcx, rax (F3 48 0F B8 C8)
        insn(
            MachineOp::Alu {
                kind: AluKind::Add,
                dst: PhysReg::gpr(1),
                lhs: PhysReg::gpr(0),
                rhs: MachineOperand::Imm(0),
                width_bits: 64,
            },
            vec![0xF3, 0x48, 0x0F, 0xB8, 0xC8],
        ),
        // tzcnt rdx, rcx (F3 48 0F BC D1)
        insn(
            MachineOp::Alu {
                kind: AluKind::Add,
                dst: PhysReg::gpr(2),
                lhs: PhysReg::gpr(1),
                rhs: MachineOperand::Imm(0),
                width_bits: 64,
            },
            vec![0xF3, 0x48, 0x0F, 0xBC, 0xD1],
        ),
        insn(MachineOp::NopMarker, vec![0xC5, 0xF8, 0x77]),
        insn(MachineOp::Ret { vals: vec![] }, vec![0xC3]),
    ]);
    assert!(ok.is_ok(), "monoid opcode combo must pass: {ok:?}");

    // Negative knockout: truncated popcnt missing ModRM must be rejected.
    let bad_trunc = check_case(vec![
        insn(MachineOp::NopMarker, vec![0xF3, 0x48, 0x0F, 0xB8]),
        insn(MachineOp::Ret { vals: vec![] }, vec![0xC3]),
    ]);
    assert_ne!(bad_trunc.is_ok(), ok.is_ok());
    assert!(bad_trunc.is_err());
}

#[test]
fn lean_v020_monoid_theorems_and_digests_locked() {
    let lean_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("lean");
    let axioms_bytes = fs::read(lean_dir.join("ZeroAxioms.lean")).expect("read ZeroAxioms.lean");
    let axioms_src = std::str::from_utf8(&axioms_bytes).expect("utf8 ZeroAxioms.lean");
    assert_eq!(verify_zero_axioms_digest(&axioms_bytes), Ok(()));
    assert_eq!(sha256_hex(&axioms_bytes), ZERO_AXIOMS_SHA256);

    for thm in [
        "theorem assoc_monoid_chunk_fold_eq",
        "theorem assoc_monoid_sub_knockout",
        "theorem branchless_ascii_or_sound",
    ] {
        assert!(axioms_src.contains(thm), "ZeroAxioms missing '{thm}'");
    }
    for tok in [
        "sorry",
        "admit",
        "native_decide",
        "ofReduceBool",
        "ofReduceNat",
    ] {
        assert!(!axioms_src.contains(tok), "ZeroAxioms contains '{tok}'");
    }

    let spec_bytes = fs::read(lean_dir.join("ZeroTcbSpec.lean")).expect("read ZeroTcbSpec.lean");
    let spec_src = std::str::from_utf8(&spec_bytes).expect("utf8 ZeroTcbSpec.lean");
    assert_eq!(sha256_hex(&spec_bytes), ZERO_TCB_SPEC_SHA256);

    for thm in [
        "theorem branchless_monoid_tcb_invariant",
        "theorem branchless_inner_zero_branches",
    ] {
        assert!(spec_src.contains(thm), "ZeroTcbSpec missing '{thm}'");
    }
    for tok in [
        "sorry",
        "axiom",
        "admit",
        "native_decide",
        "ofReduceBool",
        "ofReduceNat",
    ] {
        assert!(!spec_src.contains(tok), "ZeroTcbSpec contains '{tok}'");
    }
}
