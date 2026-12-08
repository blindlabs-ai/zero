#![forbid(unsafe_code)]

#[path = "common/elf_rel.rs"]
mod elf_rel;
#[path = "common/rng.rs"]
mod rng;
#[path = "common/workspace.rs"]
mod workspace;

use std::collections::BTreeMap;
use std::fs;

use elf_rel::build_elf64_rel_x86;
use rng::splitmix64;
use zero::cli::scorecard::dudect::{LEAN_6_SHA256_LOCKS, verify_workspace_lean_digests};
use zero::ir::util::{
    ELF_CLASS_64, ELF_DATA_LSB, EM_X86_64, ET_EXEC, PF_R, PF_W, PF_X, PT_GNU_STACK, PT_LOAD,
    SHF_ALLOC, SHF_EXECINSTR, SHF_WRITE, SHT_PROGBITS, WASM_MAGIC, WASM_VERSION,
};
use zero::ir::{
    AluKind, ArchProfile, BinaryFormat, BinaryLayout, BlockLoweringWitness, BufAccess, BufDecl,
    DangerSignal, ElemTy, EquivWitness, Function, MachineInstr, MachineOp, MachineOperand, NodeId,
    Op, PhysReg, RegMap, RvsdgModule, ValueDomain,
};
use zero::tcb::{check_lowering, sha256_hex};

const PA1_VEX_MEM_SHA256: &str = "f2e31f1f92b1b917b5b8fe101e7355533814450434de27d2dbe7f6902ac2dc09";

fn v(i: u8) -> PhysReg {
    PhysReg::vec(i)
}
fn g(i: u8) -> PhysReg {
    PhysReg::gpr(i)
}
fn mi(op: MachineOp, source_node: Option<NodeId>, bytes: Vec<u8>) -> (MachineInstr, Vec<u8>) {
    let byte_len = u8::try_from(bytes.len()).expect("insn byte len");
    (
        MachineInstr {
            op,
            source_node,
            byte_len,
        },
        bytes,
    )
}
fn zero_ymm(vr: u8) -> (MachineInstr, Vec<u8>) {
    let m = 0xC0 | ((vr & 7) << 3) | (vr & 7);
    let b = if vr < 8 {
        vec![0xC5, 0x80 | ((!vr & 0x0F) << 3) | 5, 0xEF, m]
    } else {
        vec![0xC4, 0x41, ((!vr & 0x0F) << 3) | 5, 0xEF, m]
    };
    mi(
        MachineOp::SimdBroadcastConst {
            dst: v(vr),
            lanes: 8,
        },
        None,
        b,
    )
}
fn enc_vex3(
    map: u8,
    pp: u8,
    w: u8,
    l: u8,
    opc: u8,
    r: u8,
    vvvv: u8,
    md: u8,
    rm: u8,
    extra: &[u8],
) -> Vec<u8> {
    let rh = (r >> 3) & 1;
    let bh = (rm >> 3) & 1;
    let b1 = ((!rh & 1) << 7) | 0x40 | ((!bh & 1) << 5) | (map & 0x1F);
    let b2 = ((w & 1) << 7) | ((!vvvv & 0x0F) << 3) | ((l & 1) << 2) | (pp & 3);
    let modrm = ((md & 3) << 6) | ((r & 7) << 3) | (rm & 7);
    let mut out = vec![0xC4, b1, b2, opc, modrm];
    out.extend_from_slice(extra);
    out
}
fn enc_rip_disp_placeholder(map: u8, pp: u8, w: u8, l: u8, opc: u8, r: u8, vvvv: u8) -> Vec<u8> {
    enc_vex3(map, pp, w, l, opc, r, vvvv, 0, 5, &[0, 0, 0, 0])
}
fn build_elf64_exec_x86(
    code_and_pool: &[u8],
    code_len: usize,
    writable_rx: bool,
) -> (Vec<u8>, usize) {
    let (off, base, end) = (0x100usize, 0x0040_0000u64, 0x100 + code_and_pool.len());
    let mut out = vec![0u8; end];
    out[0..7].copy_from_slice(&[0x7F, b'E', b'L', b'F', ELF_CLASS_64, ELF_DATA_LSB, 1]);
    let h2 = [(16, ET_EXEC), (18, EM_X86_64), (52, 64), (54, 56), (56, 2)];
    for &(o, val) in &h2 {
        out[o..o + 2].copy_from_slice(&val.to_le_bytes());
    }
    out[20..24].copy_from_slice(&1u32.to_le_bytes());
    let ent = base + off as u64;
    let ce = end as u64;
    let flags = PF_R | PF_X | if writable_rx { PF_W } else { 0 };
    out[64..68].copy_from_slice(&PT_LOAD.to_le_bytes());
    out[68..72].copy_from_slice(&flags.to_le_bytes());
    out[120..124].copy_from_slice(&PT_GNU_STACK.to_le_bytes());
    out[124..128].copy_from_slice(&PF_R.to_le_bytes());
    let p8 = [
        (24, ent),
        (32, 64),
        (72, 0),
        (80, base),
        (88, base),
        (96, ce),
        (104, ce),
        (112, 0x1000),
        (160, 16),
    ];
    for &(o, val) in &p8 {
        out[o..o + 8].copy_from_slice(&val.to_le_bytes());
    }
    let _ = code_len;
    out[off..end].copy_from_slice(code_and_pool);
    (out, off)
}
fn build_elf64_rel_custom(
    text: &[u8],
    writable: bool,
    sh_size_override: Option<usize>,
) -> (Vec<u8>, usize) {
    let (mut bytes, off) = build_elf64_rel_x86(text);
    let shoff = u64::from_le_bytes(bytes[40..48].try_into().expect("shoff")) as usize;
    let sh1 = shoff + 64;
    let mut flags = SHF_ALLOC | SHF_EXECINSTR;
    if writable {
        flags |= SHF_WRITE;
    }
    bytes[sh1 + 8..sh1 + 16].copy_from_slice(&flags.to_le_bytes());
    if let Some(sz) = sh_size_override {
        bytes[sh1 + 32..sh1 + 40].copy_from_slice(&(sz as u64).to_le_bytes());
    }
    let _ = SHT_PROGBITS;
    (bytes, off)
}

fn base_rm(buf_regs: BTreeMap<u8, PhysReg>, assignments: BTreeMap<NodeId, PhysReg>) -> RegMap {
    RegMap {
        profile: ArchProfile::X86_64Avx2,
        assignments,
        buf_regs,
        buf_len_regs: BTreeMap::new(),
        scratch_gpr: Some(g(11)),
        scratch_vec: Some(v(15)),
        hoisted_consts: Vec::new(),
        loop_back_edges: BTreeMap::new(),
        callee_saved: Vec::new(),
        peak_gprs: 2,
        peak_vecs: 6,
        spills: 0,
        stack_slots: BTreeMap::new(),
        frame_bytes: 0,
        hot_spills: 0,
    }
}

fn check_rel_with_pool(
    f: Function,
    rm: RegMap,
    insns: Vec<(MachineInstr, Vec<u8>)>,
    pool_bytes: &[u8],
    rip_patches: &[(usize, usize)],
) -> Result<(usize, usize), DangerSignal> {
    let mut code = Vec::new();
    let mut instrs = Vec::with_capacity(insns.len());
    let mut insn_ends = Vec::with_capacity(insns.len());
    for (mi_item, bytes) in insns {
        code.extend_from_slice(&bytes);
        insn_ends.push(code.len());
        instrs.push(mi_item);
    }
    let code_len = code.len();
    for &(idx, target_rel) in rip_patches {
        let end_rel = insn_ends[idx];
        let disp = i32::try_from(target_rel as isize - end_rel as isize).expect("disp32");
        code[end_rel - 4..end_rel].copy_from_slice(&disp.to_le_bytes());
    }
    let mut full = code.clone();
    full.extend_from_slice(pool_bytes);
    let (elf, code_offset) = build_elf64_rel_x86(&full);
    let equiv = EquivWitness {
        profile: ArchProfile::X86_64Avx2,
        reg_map: rm,
        blocks: vec![BlockLoweringWitness {
            block_id: 0,
            region: f.root_region,
            byte_offset: 0,
            byte_len: code_len,
            instrs,
        }],
        layout: BinaryLayout {
            format: BinaryFormat::Elf64Rel,
            entry_offset: 0,
            code_offset,
            code_len,
            const_pool_len: pool_bytes.len(),
            stack_nx: true,
            wx_enforced: true,
        },
        bytes: elf,
    };
    check_lowering(&RvsdgModule::single(f), &equiv)
}

#[test]
fn pa1_lean_zero_vex_mem_spec_sha256_and_theorems_locked() {
    let root = workspace::workspace_root();
    assert_eq!(verify_workspace_lean_digests(&root), Ok(7));
    let spec_path = root.join("lean").join("ZeroVexMemSpec.lean");
    let bytes = fs::read(&spec_path).expect("read ZeroVexMemSpec.lean");
    assert!(
        bytes.iter().all(|&b| b < 128),
        "non-ASCII in ZeroVexMemSpec.lean"
    );
    let digest = sha256_hex(&bytes);
    assert_eq!(digest, PA1_VEX_MEM_SHA256);
    assert_eq!(
        LEAN_6_SHA256_LOCKS
            .iter()
            .find(|&&(n, _)| n == "ZeroVexMemSpec.lean")
            .map(|&(_, d)| d),
        Some(PA1_VEX_MEM_SHA256)
    );
    let src = std::str::from_utf8(&bytes).expect("utf8");
    for tok in [
        "sorry",
        "axiom ",
        "admit",
        "native_decide",
        "ofReduceBool",
        "ofReduceNat",
    ] {
        assert!(!src.contains(tok), "forbidden Lean token {tok}");
    }
    for thm in [
        "theorem vex_alu_mem_sound",
        "theorem vex_modrm_base_knockouts",
        "theorem vex_alu_mem_knockouts",
        "theorem vex_blendvps_sound",
        "theorem vex_blendvps_knockouts",
        "theorem vpblendw_sound",
        "theorem vpblendw_knockouts",
        "theorem rip_const_pool_sound",
        "theorem rip_const_pool_knockouts",
    ] {
        assert!(src.contains(thm), "missing {thm}");
    }
}

#[test]
fn pa1_vblendvps_0x4a_positive_and_negative_knockouts() {
    let mut f = Function::new("pa1_vblendvps_kernel");
    let r = f.root_region;
    f.set_results(r, vec![]);
    let sel_op = MachineOp::Select {
        dst: v(2),
        cond: v(5),
        t_val: v(4),
        f_val: v(3),
    };
    let end_insns = || {
        vec![
            mi(MachineOp::NopMarker, None, vec![0xC5, 0xF8, 0x77]),
            mi(MachineOp::Ret { vals: vec![] }, None, vec![0xC3]),
        ]
    };
    let run_seq = |seq: Vec<(MachineInstr, Vec<u8>)>| {
        let mut insns = vec![zero_ymm(3), zero_ymm(4), zero_ymm(5)];
        insns.extend(seq);
        insns.extend(end_insns());
        check_rel_with_pool(
            f.clone(),
            base_rm(BTreeMap::new(), BTreeMap::new()),
            insns,
            &[],
            &[],
        )
    };

    // 1. Direct mask: vblendvps ymm2, ymm3(f), ymm4(t), ymm5(cond), imm8=0x50
    let ok_direct = run_seq(vec![mi(
        sel_op.clone(),
        None,
        enc_vex3(3, 1, 0, 1, 0x4A, 2, 3, 3, 4, &[0x50]),
    )]);
    assert!(
        ok_direct.is_ok(),
        "direct vblendvps must pass: {ok_direct:?}"
    );

    // 2. Group-compare mask: vpxor ymm15,ymm15,ymm15; vpcmpeqd ymm15,ymm5,ymm15; vblendvps ymm2,ymm4(t),ymm3(f),ymm15
    let ok_cmp_group = run_seq(vec![
        mi(
            sel_op.clone(),
            None,
            enc_vex3(1, 1, 0, 1, 0xEF, 15, 15, 3, 15, &[]),
        ),
        mi(
            sel_op.clone(),
            None,
            enc_vex3(1, 1, 0, 1, 0x76, 15, 5, 3, 15, &[]),
        ),
        mi(
            sel_op.clone(),
            None,
            enc_vex3(3, 1, 0, 1, 0x4A, 2, 4, 3, 3, &[0xF0]),
        ),
    ]);
    assert!(
        ok_cmp_group.is_ok(),
        "group-cmp vblendvps must pass: {ok_cmp_group:?}"
    );

    // Negative knockouts
    let bad_cases = [
        (
            "wrong imm8[7:4] mask reg",
            enc_vex3(3, 1, 0, 1, 0x4A, 2, 3, 3, 4, &[0x60]),
        ),
        (
            "non-zero imm8[3:0]",
            enc_vex3(3, 1, 0, 1, 0x4A, 2, 3, 3, 4, &[0x51]),
        ),
        (
            "wrong opcode 0x4B",
            enc_vex3(3, 1, 0, 1, 0x4B, 2, 3, 3, 4, &[0x50]),
        ),
        (
            "wrong map=2",
            enc_vex3(2, 1, 0, 1, 0x4A, 2, 3, 3, 4, &[0x50]),
        ),
        (
            "wrong pp=0",
            enc_vex3(3, 0, 0, 1, 0x4A, 2, 3, 3, 4, &[0x50]),
        ),
        ("wrong W=1", enc_vex3(3, 1, 1, 1, 0x4A, 2, 3, 3, 4, &[0x50])),
        (
            "swapped t_val/f_val on direct mask",
            enc_vex3(3, 1, 0, 1, 0x4A, 2, 4, 3, 3, &[0x50]),
        ),
        (
            "wrong dst reg",
            enc_vex3(3, 1, 0, 1, 0x4A, 1, 3, 3, 4, &[0x50]),
        ),
    ];
    for (label, bytes) in bad_cases {
        let res = run_seq(vec![mi(sel_op.clone(), None, bytes)]);
        assert!(res.is_err(), "vblendvps knockout '{label}' must fail");
    }
    // Mem mod!=3 on vblendvps
    let mut mem_bytes = enc_vex3(3, 1, 0, 1, 0x4A, 2, 3, 0, 7, &[]);
    mem_bytes.push(0x50);
    assert!(run_seq(vec![mi(sel_op, None, mem_bytes)]).is_err());
}

#[test]
fn pa1_vpblendw_0x0e_reg_and_mem_positive_and_knockouts() {
    let mut f = Function::new("pa1_vpblendw_kernel");
    f.bufs.push(BufDecl {
        id: 0,
        name: "rw".to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::U16,
        lanes: 1,
        static_len: Some(32),
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    });
    let r = f.root_region;
    let c0 = f.push_node(r, ElemTy::U16, Op::ConstInt(0));
    let mut mask = [0u8; 32];
    mask[0] = 0x55;
    let shuf_node = f.push_node(
        r,
        ElemTy::U16,
        Op::Shuffle {
            lhs: c0,
            rhs: c0,
            mask,
            lanes: 8,
        },
    );
    f.set_results(r, vec![]);
    let rm = base_rm(BTreeMap::from([(0u8, g(2))]), BTreeMap::new()); // rdx = hw 2

    // 1. Reg mode (md=3) with standalone lanes=0x55 and Op::Shuffle node mask[0]=0x55
    let ok_reg = check_rel_with_pool(
        f.clone(),
        rm.clone(),
        vec![
            zero_ymm(1),
            zero_ymm(3),
            mi(
                MachineOp::SimdShuffle {
                    dst: v(2),
                    lhs: v(1),
                    rhs: v(3),
                    lanes: 0x55,
                },
                None,
                enc_vex3(3, 1, 0, 1, 0x0E, 2, 1, 3, 3, &[0x55]),
            ),
            mi(MachineOp::NopMarker, None, vec![0xC5, 0xF8, 0x77]),
            mi(MachineOp::Ret { vals: vec![] }, None, vec![0xC3]),
        ],
        &[],
        &[],
    );
    assert!(ok_reg.is_ok(), "vpblendw reg must pass: {ok_reg:?}");

    // 2. Mem mode [rdx + 32] (static_len=32 U16 = 64B, disp=32 + width=32 == 64) with source_node=shuf_node
    let ok_mem = check_rel_with_pool(
        f.clone(),
        rm.clone(),
        vec![
            zero_ymm(1),
            mi(
                MachineOp::SimdShuffle {
                    dst: v(2),
                    lhs: v(1),
                    rhs: g(2),
                    lanes: 8,
                },
                Some(shuf_node),
                enc_vex3(3, 1, 0, 1, 0x0E, 2, 1, 1, 2, &[32, 0x55]),
            ),
            mi(MachineOp::NopMarker, None, vec![0xC5, 0xF8, 0x77]),
            mi(MachineOp::Ret { vals: vec![] }, None, vec![0xC3]),
        ],
        &[],
        &[],
    );
    assert!(
        ok_mem.is_ok(),
        "vpblendw mem [rdx+32] must pass: {ok_mem:?}"
    );

    // 2b. SIB bounded index [rdx + rax*2] with rax <= 16 (16*2 + 32 == 64) PASS vs rax <= 17 (66 > 64) FAIL
    let run_sib = |bound: i64| {
        check_rel_with_pool(
            f.clone(),
            rm.clone(),
            vec![
                zero_ymm(1),
                mi(
                    MachineOp::Mov {
                        dst: g(0),
                        src: MachineOperand::Imm(bound),
                    },
                    None,
                    [&[0xB8u8][..], &(bound as u32).to_le_bytes()].concat(),
                ),
                mi(
                    MachineOp::SimdShuffle {
                        dst: v(2),
                        lhs: v(1),
                        rhs: g(2),
                        lanes: 8,
                    },
                    Some(shuf_node),
                    enc_vex3(3, 1, 0, 1, 0x0E, 2, 1, 0, 4, &[0x42, 0x55]),
                ),
                mi(MachineOp::NopMarker, None, vec![0xC5, 0xF8, 0x77]),
                mi(MachineOp::Ret { vals: vec![] }, None, vec![0xC3]),
            ],
            &[],
            &[],
        )
    };
    assert!(
        run_sib(16).is_ok(),
        "vpblendw SIB [rdx+rax*2] bound=16 must pass"
    );
    assert!(
        run_sib(17).is_err(),
        "vpblendw SIB [rdx+rax*2] bound=17 OOB must fail"
    );

    // Negative knockouts
    let mut bad_cases: Vec<(&str, PhysReg, Option<NodeId>, Vec<u8>)> = vec![
        (
            "mismatched imm8 vs lanes",
            v(3),
            None,
            enc_vex3(3, 1, 0, 1, 0x0E, 2, 1, 3, 3, &[0xAA]),
        ),
        (
            "mismatched imm8 vs Op::Shuffle mask",
            g(2),
            Some(shuf_node),
            enc_vex3(3, 1, 0, 1, 0x0E, 2, 1, 0, 2, &[0x5A]),
        ),
        (
            "wrong W=1",
            v(3),
            None,
            enc_vex3(3, 1, 1, 1, 0x0E, 2, 1, 3, 3, &[0x55]),
        ),
        (
            "md=3 with GPR rhs witness",
            g(2),
            None,
            enc_vex3(3, 1, 0, 1, 0x0E, 2, 1, 3, 2, &[0x55]),
        ),
        (
            "md!=3 with Vec rhs witness",
            v(3),
            None,
            enc_vex3(3, 1, 0, 1, 0x0E, 2, 1, 0, 2, &[0x55]),
        ),
        (
            "unverified GPR base rdi(hw=7)",
            g(4),
            None,
            enc_vex3(3, 1, 0, 1, 0x0E, 2, 1, 0, 7, &[0x55]),
        ),
        (
            "vpblendw forbids RSP base (hw=4)",
            g(2),
            None,
            enc_vex3(3, 1, 0, 1, 0x0E, 2, 1, 0, 4, &[0x24, 0x55]),
        ),
        (
            "vpblendw forbids RBP base (hw=5)",
            g(9),
            None,
            enc_vex3(3, 1, 0, 1, 0x0E, 2, 1, 1, 5, &[0, 0x55]),
        ),
        (
            "RIP-rel disallowed on vpblendw",
            g(2),
            None,
            enc_vex3(3, 1, 0, 1, 0x0E, 2, 1, 0, 5, &[0, 0, 0, 0, 0x55]),
        ),
        (
            "negative disp on vpblendw mem",
            g(2),
            Some(shuf_node),
            enc_vex3(3, 1, 0, 1, 0x0E, 2, 1, 1, 2, &[0xFF, 0x55]),
        ),
        (
            "OOB disp=33 + width=32 > 64",
            g(2),
            Some(shuf_node),
            enc_vex3(3, 1, 0, 1, 0x0E, 2, 1, 1, 2, &[33, 0x55]),
        ),
    ];
    // SIB no-base on vpblendw
    bad_cases.push((
        "SIB no-base on vpblendw",
        g(2),
        None,
        enc_vex3(3, 1, 0, 1, 0x0E, 2, 1, 0, 4, &[0x25, 0, 0, 0, 0, 0x55]),
    ));
    for (label, rhs, sn, bytes) in bad_cases {
        let res = check_rel_with_pool(
            f.clone(),
            rm.clone(),
            vec![
                zero_ymm(1),
                zero_ymm(3),
                mi(
                    MachineOp::SimdShuffle {
                        dst: v(2),
                        lhs: v(1),
                        rhs,
                        lanes: 0x55,
                    },
                    sn,
                    bytes,
                ),
                mi(MachineOp::NopMarker, None, vec![0xC5, 0xF8, 0x77]),
                mi(MachineOp::Ret { vals: vec![] }, None, vec![0xC3]),
            ],
            &[],
            &[],
        );
        assert!(res.is_err(), "vpblendw knockout '{label}' must fail");
    }
}

#[test]
fn pa1_rip_const_pool_splitmix64_and_hostile_knockouts() {
    let mut state = 0x5041_315F_434F_4E53u64;
    let c_a = (splitmix64(&mut state) as u32) | 1;
    let c_b = (splitmix64(&mut state) as u32) | 1;
    assert_ne!(c_a, c_b);

    let build_const_fn = |k1: u32, k2: u32| -> (Function, NodeId, NodeId) {
        let mut f = Function::new("pa1_rip_const_kernel");
        let r = f.root_region;
        let n1 = f.push_node(r, ElemTy::U32, Op::ConstInt(i64::from(k1)));
        let b1 = f.push_node(r, ElemTy::U32, Op::Broadcast { val: n1, lanes: 8 });
        let _n2 = k2;
        f.set_results(r, vec![]);
        (f, n1, b1)
    };

    // Positive dual-entry pool: 4B vpbroadcastd (align=4) + 0xCC pad to 32B boundary + 32B vpand (align=32)
    let make_pool_case = |k_bc: u32, k_and: u32, pool_bc: u32, pool_and: u32, term: Vec<u8>| {
        let (f, _n1, b1) = build_const_fn(k_bc, k_and);
        let mut insns = vec![
            mi(
                MachineOp::SimdBroadcastConst {
                    dst: v(0),
                    lanes: 8,
                },
                Some(b1),
                enc_rip_disp_placeholder(2, 1, 0, 1, 0x58, 0, 0),
            ),
            mi(
                MachineOp::Alu {
                    kind: AluKind::And,
                    dst: v(0),
                    lhs: v(0),
                    rhs: MachineOperand::Imm(i64::from(k_and)),
                    width_bits: 32,
                },
                None,
                enc_rip_disp_placeholder(1, 1, 0, 1, 0xDB, 0, 0),
            ),
            mi(MachineOp::NopMarker, None, vec![0xC5, 0xF8, 0x77]),
        ];
        if term == [0xC3] {
            insns.push(mi(MachineOp::Ret { vals: vec![] }, None, term));
        } else {
            insns.push(mi(MachineOp::Jump { target_block: 0 }, None, term));
        }
        let code_len: usize = insns.iter().map(|i| i.1.len()).sum();
        let align4 = (4 - (code_len % 4)) % 4;
        let bc_rel = code_len + align4;
        let align32 = (32 - ((bc_rel + 4) % 32)) % 32;
        let and_rel = bc_rel + 4 + align32;
        let mut pool = vec![0xCCu8; align4];
        pool.extend_from_slice(&pool_bc.to_le_bytes());
        pool.extend(std::iter::repeat_n(0xCCu8, align32));
        for _ in 0..8 {
            pool.extend_from_slice(&pool_and.to_le_bytes());
        }
        (f, insns, pool, bc_rel, and_rel)
    };

    // Counterfactual SplitMix64 acceptance (Ret 0xC3 and Jump 0xEB)
    for (ka, kb, term) in [(c_a, c_b, vec![0xC3]), (c_b, c_a, vec![0xEB, 0xFE])] {
        let (f, insns, pool, bc_rel, and_rel) = make_pool_case(ka, kb, ka, kb, term);
        let res = check_rel_with_pool(
            f,
            base_rm(BTreeMap::new(), BTreeMap::new()),
            insns,
            &pool,
            &[(0, bc_rel), (1, and_rel)],
        );
        assert!(res.is_ok(), "SplitMix64 const pool must pass: {res:?}");
    }

    // Counterfactual cross-mismatch MUST fail!
    {
        let (f, insns, pool, bc_rel, and_rel) = make_pool_case(c_a, c_b, c_b, c_b, vec![0xC3]);
        assert!(
            check_rel_with_pool(
                f,
                base_rm(BTreeMap::new(), BTreeMap::new()),
                insns,
                &pool,
                &[(0, bc_rel), (1, and_rel)],
            )
            .is_err(),
            "SplitMix64 swapped constant must fail"
        );
    }

    // Hostile knockouts on Elf64Rel & Elf64Exec
    let (f, insns_ok, pool_ok, bc_rel, and_rel) = make_pool_case(c_a, c_b, c_a, c_b, vec![0xC3]);
    let rm = base_rm(BTreeMap::new(), BTreeMap::new());

    // (a) disp32 pointing before code_len (into code)
    assert!(
        check_rel_with_pool(
            f.clone(),
            rm.clone(),
            insns_ok.clone(),
            &pool_ok,
            &[(0, 4), (1, and_rel)],
        )
        .is_err()
    );
    // (b) disp32 pointing past code_len + const_pool_len
    assert!(
        check_rel_with_pool(
            f.clone(),
            rm.clone(),
            insns_ok.clone(),
            &pool_ok,
            &[(0, bc_rel), (1, bc_rel + pool_ok.len())],
        )
        .is_err()
    );
    // (c) misaligned target (% 4 != 0 for 0x58, % 32 != 0 for 0xDB)
    {
        let mut mis_pool = vec![0xCCu8; 64];
        mis_pool[1..5].copy_from_slice(&c_a.to_le_bytes());
        assert!(
            check_rel_with_pool(
                f.clone(),
                rm.clone(),
                insns_ok.clone(),
                &mis_pool,
                &[(0, 23), (1, and_rel)],
            )
            .is_err()
        );
    }
    // (d) non-0xCC pad byte (0x90 NOP smuggling)
    if let Some(first_pad) = pool_ok.iter().position(|&b| b == 0xCC) {
        let mut bad_pad = pool_ok.clone();
        bad_pad[first_pad] = 0x90;
        assert!(
            check_rel_with_pool(
                f.clone(),
                rm.clone(),
                insns_ok.clone(),
                &bad_pad,
                &[(0, bc_rel), (1, and_rel)],
            )
            .is_err()
        );
    }
    // (e) missing unconditional terminator (0xE8 CALL or ALU at end before pool)
    {
        let mut bad_term = insns_ok.clone();
        let last = bad_term.len() - 1;
        bad_term[last] = mi(
            MachineOp::Jump { target_block: 0 },
            None,
            vec![0xE8, 0, 0, 0, 0],
        );
        assert!(
            check_rel_with_pool(
                f.clone(),
                rm.clone(),
                bad_term,
                &pool_ok,
                &[(0, bc_rel), (1, and_rel)],
            )
            .is_err()
        );
    }
    // (f) 1-bit flip inside constant pool literal bytes (for BOTH vpbroadcastd and vpand)
    {
        let mut flip_bc = pool_ok.clone();
        let bc_pool_off = bc_rel - insns_ok.iter().map(|i| i.1.len()).sum::<usize>();
        flip_bc[bc_pool_off] ^= 1;
        assert!(
            check_rel_with_pool(
                f.clone(),
                rm.clone(),
                insns_ok.clone(),
                &flip_bc,
                &[(0, bc_rel), (1, and_rel)],
            )
            .is_err()
        );
        let mut flip_and = pool_ok.clone();
        let and_pool_off = and_rel - insns_ok.iter().map(|i| i.1.len()).sum::<usize>();
        flip_and[and_pool_off + 31] ^= 0x80;
        assert!(
            check_rel_with_pool(
                f.clone(),
                rm.clone(),
                insns_ok.clone(),
                &flip_and,
                &[(0, bc_rel), (1, and_rel)],
            )
            .is_err()
        );
    }

    // (g) Elf64Exec RX non-writable PASS vs PF_W FAIL, and Elf64Rel SHF_WRITE / truncated .text FAIL
    {
        let mut code = Vec::new();
        let mut instrs = Vec::new();
        let mut ends = Vec::new();
        for (mi_item, bytes) in &insns_ok {
            code.extend_from_slice(bytes);
            ends.push(code.len());
            instrs.push(mi_item.clone());
        }
        let code_len = code.len();
        for &(idx, target_rel) in &[(0usize, bc_rel), (1usize, and_rel)] {
            let disp = i32::try_from(target_rel as isize - ends[idx] as isize).expect("disp");
            code[ends[idx] - 4..ends[idx]].copy_from_slice(&disp.to_le_bytes());
        }
        code.extend_from_slice(&pool_ok);

        let (exec_ok, exec_off) = build_elf64_exec_x86(&code, code_len, false);
        let (exec_wx, wx_off) = build_elf64_exec_x86(&code, code_len, true);
        let (rel_w, rel_w_off) = build_elf64_rel_custom(&code, true, None);
        let (rel_short, rel_s_off) = build_elf64_rel_custom(&code, false, Some(code_len));
        let mk_eq = |fmt, off, bytes| EquivWitness {
            profile: ArchProfile::X86_64Avx2,
            reg_map: rm.clone(),
            blocks: vec![BlockLoweringWitness {
                block_id: 0,
                region: f.root_region,
                byte_offset: 0,
                byte_len: code_len,
                instrs: instrs.clone(),
            }],
            layout: BinaryLayout {
                format: fmt,
                entry_offset: 0,
                code_offset: off,
                code_len,
                const_pool_len: pool_ok.len(),
                stack_nx: true,
                wx_enforced: true,
            },
            bytes,
        };
        let mod_f = RvsdgModule::single(f.clone());
        assert!(check_lowering(&mod_f, &mk_eq(BinaryFormat::Elf64Exec, exec_off, exec_ok)).is_ok());
        assert!(check_lowering(&mod_f, &mk_eq(BinaryFormat::Elf64Exec, wx_off, exec_wx)).is_err());
        assert!(check_lowering(&mod_f, &mk_eq(BinaryFormat::Elf64Rel, rel_w_off, rel_w)).is_err());
        assert!(
            check_lowering(&mod_f, &mk_eq(BinaryFormat::Elf64Rel, rel_s_off, rel_short)).is_err()
        );
    }

    // (h) RipRel on forbidden opcodes + SimdBroadcastConst RipRel without source_node
    let (_, b1) = {
        let (_f2, _n1, b1) = build_const_fn(c_a, c_b);
        (_f2, b1)
    };
    let forbidden_rip = [
        (
            "vpor 0xEB RipRel",
            MachineOp::Alu {
                kind: AluKind::Or,
                dst: v(0),
                lhs: v(0),
                rhs: MachineOperand::Imm(i64::from(c_b)),
                width_bits: 32,
            },
            Some(b1),
            enc_rip_disp_placeholder(1, 1, 0, 1, 0xEB, 0, 0),
        ),
        (
            "vpaddd 0xFE RipRel",
            MachineOp::Alu {
                kind: AluKind::Add,
                dst: v(0),
                lhs: v(0),
                rhs: MachineOperand::Imm(i64::from(c_b)),
                width_bits: 32,
            },
            Some(b1),
            enc_rip_disp_placeholder(1, 1, 0, 1, 0xFE, 0, 0),
        ),
        (
            "vpbroadcastq 0x59 RipRel",
            MachineOp::SimdBroadcastConst {
                dst: v(0),
                lanes: 4,
            },
            Some(b1),
            enc_rip_disp_placeholder(2, 1, 0, 1, 0x59, 0, 0),
        ),
        (
            "VEX.B=1 rm=13 RipRel",
            MachineOp::SimdBroadcastConst {
                dst: v(0),
                lanes: 8,
            },
            Some(b1),
            enc_vex3(2, 1, 0, 1, 0x58, 0, 0, 0, 13, &[0, 0, 0, 0]),
        ),
        (
            "SimdBroadcastConst RipRel missing source_node",
            MachineOp::SimdBroadcastConst {
                dst: v(0),
                lanes: 8,
            },
            None,
            enc_rip_disp_placeholder(2, 1, 0, 1, 0x58, 0, 0),
        ),
    ];
    for (label, op, sn, bytes) in forbidden_rip {
        let insns = vec![
            zero_ymm(0),
            mi(op, sn, bytes),
            mi(MachineOp::NopMarker, None, vec![0xC5, 0xF8, 0x77]),
            mi(MachineOp::Ret { vals: vec![] }, None, vec![0xC3]),
        ];
        let mut p = vec![0xCCu8; 64];
        p[32..36].copy_from_slice(&c_a.to_le_bytes());
        assert!(
            check_rel_with_pool(f.clone(), rm.clone(), insns, &p, &[(1, 56)]).is_err(),
            "forbidden RipRel '{label}' must fail"
        );
    }

    // (i) Wasm32 forbids trailing const_pool_len > 0
    {
        let mut wf = Function::new("pa1_wasm_const_pool_knockout");
        let wr = wf.root_region;
        let wx = wf.add_param("x", ElemTy::I64, ValueDomain::top());
        wf.return_tys = vec![ElemTy::I64];
        wf.set_results(wr, vec![wx]);
        let mut wb = [WASM_MAGIC.as_slice(), &WASM_VERSION, &[10, 7]].concat();
        let w_off = wb.len();
        wb.extend_from_slice(&[0x20, 0x00, 0x0B, 0xCC, 0xCC, 0xCC, 0xCC]);
        let mut w_rm = RegMap {
            profile: ArchProfile::Wasm32Simd128,
            peak_gprs: 1,
            ..Default::default()
        };
        w_rm.assignments.insert(wx, g(0));
        let w_eq = EquivWitness {
            profile: ArchProfile::Wasm32Simd128,
            reg_map: w_rm,
            blocks: vec![BlockLoweringWitness {
                block_id: 0,
                region: wr,
                byte_offset: 0,
                byte_len: 3,
                instrs: vec![
                    mi(
                        MachineOp::Mov {
                            dst: g(0),
                            src: MachineOperand::Reg(g(0)),
                        },
                        Some(wx),
                        vec![0x20, 0x00],
                    )
                    .0,
                    mi(MachineOp::Ret { vals: vec![g(0)] }, None, vec![0x0B]).0,
                ],
            }],
            layout: BinaryLayout {
                format: BinaryFormat::Wasm32,
                entry_offset: 0,
                code_offset: w_off,
                code_len: 3,
                const_pool_len: 4,
                stack_nx: true,
                wx_enforced: true,
            },
            bytes: wb,
        };
        assert!(
            check_lowering(&RvsdgModule::single(wf), &w_eq).is_err(),
            "Wasm32 const_pool_len > 0 must fail"
        );
    }
}
