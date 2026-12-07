#![forbid(unsafe_code)]

#[path = "common/elf_rel.rs"]
mod elf_rel;
#[path = "common/workspace.rs"]
mod workspace;

use std::collections::BTreeMap;
use std::fs;

use elf_rel::build_elf64_rel_x86;
use zero::ir::{
    AluKind, ArchProfile, BinaryFormat, BinaryLayout, BlockLoweringWitness, BufAccess, BufDecl,
    ElemTy, EquivWitness, Function, MachineInstr, MachineOp, MachineOperand, PhysReg, RegMap,
    RvsdgModule, ValueDomain,
};
use zero::tcb::{ZERO_AXIOMS_SHA256, check_lowering, sha256_hex, verify_zero_axioms_digest};

fn build_tcb_test_witness(ops: Vec<(MachineOp, Vec<u8>)>) -> (RvsdgModule, EquivWitness) {
    let mut f = Function::new("o4_tcb_probe");
    f.bufs.push(BufDecl {
        id: 0,
        name: "src".to_owned(),
        elem_ty: ElemTy::I64,
        access: BufAccess::ReadOnly,
        lanes: 1,
        static_len: Some(64),
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    });
    let root = f.root_region;
    f.set_results(root, vec![]);

    let mut code = Vec::new();
    let mut instrs = Vec::new();
    for (op, bytes) in ops {
        instrs.push(MachineInstr {
            op,
            source_node: None,
            byte_len: u8::try_from(bytes.len()).expect("insn byte_len <= 255"),
        });
        code.extend_from_slice(&bytes);
    }

    let rm = RegMap {
        profile: ArchProfile::X86_64Avx2,
        assignments: BTreeMap::new(),
        buf_regs: BTreeMap::from([(0u8, PhysReg::gpr(4))]),
        peak_gprs: 14,
        peak_vecs: 16,
        ..Default::default()
    };

    let code_len = code.len();
    let (bytes, code_offset) = build_elf64_rel_x86(&code);
    let equiv = EquivWitness {
        profile: ArchProfile::X86_64Avx2,
        reg_map: rm,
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
        bytes,
    };
    (RvsdgModule::single(f), equiv)
}

#[test]
fn gate_o4_lean_sections_19_to_21_sha256_and_hygiene_locked() {
    let path = workspace::workspace_root()
        .join("lean")
        .join("ZeroAxioms.lean");
    let bytes = fs::read(&path).expect("read lean/ZeroAxioms.lean");
    assert!(
        bytes.iter().all(|b| b.is_ascii()),
        "ZeroAxioms.lean must remain pure 7-bit ASCII"
    );

    let src = std::str::from_utf8(&bytes).expect("utf8 ZeroAxioms.lean");
    assert_eq!(sha256_hex(&bytes), ZERO_AXIOMS_SHA256);
    assert_eq!(verify_zero_axioms_digest(&bytes), Ok(()));

    // Counterfactual: 1-byte tamper must break the SHA-256 lock.
    let mut tampered = bytes.clone();
    tampered[0] ^= 0x01;
    let tampered_digest = sha256_hex(&tampered);
    assert_ne!(tampered_digest, ZERO_AXIOMS_SHA256);
    assert!(verify_zero_axioms_digest(&tampered).is_err());

    let banned = [
        "sorry",
        "sorryAx",
        "admit",
        "native_decide",
        "ofReduceBool",
        "ofReduceNat",
    ];
    for tok in banned {
        assert!(
            !src.contains(tok),
            "banned Lean token '{tok}' found in ZeroAxioms.lean"
        );
    }
    assert!(
        !src.lines().any(|l| {
            let t = l.trim_start();
            t == "axiom" || t.starts_with("axiom ") || t.starts_with("axiom\t")
        }),
        "banned Lean 'axiom' declaration found in ZeroAxioms.lean"
    );

    let required_decls = [
        // Section 19
        "def IsClique",
        "def ValidColoring",
        "theorem pigeonhole_spill_lower_bound",
        "def SimplicialWidthLe",
        "theorem chordal_simplicial_zero_spill",
        "theorem pigeonhole_k3_two_regs_knockout",
        // Section 20
        "inductive ExprTree",
        "def ershov",
        "def peakRegs",
        "def evalScheduled",
        "theorem ershov_schedule_optimal_and_sound",
        "theorem pure_remat_sound",
        "theorem naive_dfs_suboptimal_and_impure_remat_knockout",
        // Section 21
        "structure CostSummary",
        "inductive PhiPlan",
        "def evalPlan",
        "def planCost",
        "def planLiveGpr",
        "def composeLocal",
        "def phiSelect",
        "theorem phi_semantic_and_cost_dominance",
        "theorem phi_compose_assoc",
        "theorem phi_fused_spill_guard_sound",
        "theorem unchecked_fusion_regression_knockout",
    ];
    for decl in required_decls {
        assert!(
            src.contains(decl),
            "ZeroAxioms.lean missing required Sections 19-21 declaration '{decl}'"
        );
    }
}

#[test]
fn gate_o4_tcb_multibyte_nop_and_i64x4_vex_mem_decode() {
    // 10-byte NOP: 66 2E 0F 1F 84 00 00 00 00 00, plus 6-byte NOP: 66 0F 1F 44 00 00
    // and VecI64x4 vpaddq/vpsubq memory operands (0xD4 / 0xFB) on [rdi + 0x20].
    let zero_ymm0 = (
        MachineOp::SimdBroadcastConst {
            dst: PhysReg::vec(0),
            lanes: 32,
        },
        vec![0xC5, 0xFD, 0xEF, 0xC0],
    );
    let vpaddq_mem = vec![0xC5, 0xFD, 0xD4, 0x47, 0x20];
    let vpsubq_mem = vec![0xC5, 0xFD, 0xFB, 0x47, 0x20];
    let ok_ops = vec![
        zero_ymm0.clone(),
        (
            MachineOp::NopMarker,
            vec![0x66, 0x2E, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
        ),
        (
            MachineOp::NopMarker,
            vec![0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00],
        ),
        (
            MachineOp::Alu {
                kind: AluKind::Add,
                dst: PhysReg::vec(0),
                lhs: PhysReg::vec(0),
                rhs: MachineOperand::Mem {
                    buf: 0,
                    index: None,
                    disp: 32,
                    elem_bytes: 8,
                },
                width_bits: 64,
            },
            vpaddq_mem,
        ),
        (
            MachineOp::Alu {
                kind: AluKind::Sub,
                dst: PhysReg::vec(0),
                lhs: PhysReg::vec(0),
                rhs: MachineOperand::Mem {
                    buf: 0,
                    index: None,
                    disp: 32,
                    elem_bytes: 8,
                },
                width_bits: 64,
            },
            vpsubq_mem,
        ),
        (MachineOp::NopMarker, vec![0xC5, 0xF8, 0x77]),
        (MachineOp::Ret { vals: vec![] }, vec![0xC3]),
    ];
    let (m_ok, eq_ok) = build_tcb_test_witness(ok_ops);
    let ok_res = check_lowering(&m_ok, &eq_ok);
    assert!(
        ok_res.is_ok(),
        "O4 TCB check_lowering must pass: {ok_res:?}"
    );

    // Counterfactual 1: 0x2E segment prefix must remain rejected on non-NOP instructions.
    let (m_bad_nop, eq_bad_nop) = build_tcb_test_witness(vec![
        (
            MachineOp::Mov {
                dst: PhysReg::gpr(0),
                src: MachineOperand::Imm(0),
            },
            vec![0x2E, 0x31, 0xC0],
        ),
        (MachineOp::Ret { vals: vec![] }, vec![0xC3]),
    ]);
    let bad_nop_res = check_lowering(&m_bad_nop, &eq_bad_nop);
    assert_ne!(ok_res.is_ok(), bad_nop_res.is_ok());
    assert!(bad_nop_res.is_err());

    // Counterfactual 2: mismatched vpaddd (0xFE) with elem_bytes=8 must be rejected.
    let (m_bad_mem, eq_bad_mem) = build_tcb_test_witness(vec![
        zero_ymm0.clone(),
        (
            MachineOp::Alu {
                kind: AluKind::Add,
                dst: PhysReg::vec(0),
                lhs: PhysReg::vec(0),
                rhs: MachineOperand::Mem {
                    buf: 0,
                    index: None,
                    disp: 32,
                    elem_bytes: 8,
                },
                width_bits: 64,
            },
            vec![0xC5, 0xFD, 0xFE, 0x47, 0x20],
        ),
        (MachineOp::NopMarker, vec![0xC5, 0xF8, 0x77]),
        (MachineOp::Ret { vals: vec![] }, vec![0xC3]),
    ]);
    let bad_mem_res = check_lowering(&m_bad_mem, &eq_bad_mem);
    assert_ne!(ok_res.is_ok(), bad_mem_res.is_ok());
    assert!(bad_mem_res.is_err());

    // Counterfactual 3: vpaddd (0xFE) passes with elem_bytes=4, but must be rejected with elem_bytes=2.
    let vpaddd_mem_ops = |elem_bytes: u8, width_bits: u8| {
        vec![
            zero_ymm0.clone(),
            (
                MachineOp::Alu {
                    kind: AluKind::Add,
                    dst: PhysReg::vec(0),
                    lhs: PhysReg::vec(0),
                    rhs: MachineOperand::Mem {
                        buf: 0,
                        index: None,
                        disp: 32,
                        elem_bytes,
                    },
                    width_bits,
                },
                vec![0xC5, 0xFD, 0xFE, 0x47, 0x20],
            ),
            (MachineOp::NopMarker, vec![0xC5, 0xF8, 0x77]),
            (MachineOp::Ret { vals: vec![] }, vec![0xC3]),
        ]
    };
    let (m_vpaddd_ok, eq_vpaddd_ok) = build_tcb_test_witness(vpaddd_mem_ops(4, 32));
    let vpaddd_ok_res = check_lowering(&m_vpaddd_ok, &eq_vpaddd_ok);
    assert!(
        vpaddd_ok_res.is_ok(),
        "vpaddd 0xFE with elem_bytes=4 must pass: {vpaddd_ok_res:?}"
    );
    let (m_vpaddd_elem2, eq_vpaddd_elem2) = build_tcb_test_witness(vpaddd_mem_ops(2, 16));
    let vpaddd_elem2_res = check_lowering(&m_vpaddd_elem2, &eq_vpaddd_elem2);
    assert_ne!(vpaddd_ok_res.is_ok(), vpaddd_elem2_res.is_ok());
    assert!(vpaddd_elem2_res.is_err());
}
