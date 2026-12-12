#![forbid(unsafe_code)]

//! Wave-12 Lane D (`v0.4.22`) Tissue Size, Purity, and Differential VEX Decode Laws:
//! - Law 1: Every `src/tv/x86_decode/**/*.rs` file is strictly `< 30,000 B`, every
//!   `src/**/*.rs` file is strictly `< 40,000 B`, and all `vex*` + `mod.rs` files
//!   are pure 7-bit ASCII with zero banned clamp/ignore markers.
//! - Law 2: Counterfactual differential VEX2/VEX3/RIP-rel decoding (`assert_ne!` across
//!   distinct opcodes/operands, fail-closed disallowed RIP-rel & truncated forms) and
//!   roundtrip decode parity across `vmovdqu [rip+disp32]`, `vpxor [mem]`,
//!   `vsubps [mem]`, `vfmadd231ps`, `vpshufb`, `vpsadbw`, `vpaddb`.
//! - Law 3: End-to-end `verify_emitted_kernel_bytes` equivalence + counterfactual
//!   knockout exercising `vex` + `vex_alu` + `vex_permute` symbolic execution.

#[path = "common/workspace.rs"]
mod workspace;

use std::fs;
use std::path::Path;

use workspace::workspace_root;
use zero::asm::{compile_x86_64_object, emit_vex_alu_mem, select_function};
use zero::ir::BufAccess::ReadOnly;
use zero::ir::CmpKind::Ult;
use zero::ir::ElemTy::{Bool, MemToken, Ptr, U8, U64};
use zero::ir::{ArchProfile, BufDecl, Function, NodeId, Op, RegionKind, ValueDomain};
use zero::tv::x86_decode::{DecodedMem, VecAluKind, decode_vex_alu_insn, decode_x86_stream};
use zero::tv::{TvVerdict, verify_emitted_kernel_bytes};

const Z3_TIMEOUT_MS: u64 = 20_000;

fn collect_rs_files(dir: &Path, out: &mut Vec<(std::path::PathBuf, u64)>) {
    let entries = fs::read_dir(dir).expect("read_dir");
    for entry in entries {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            let len = fs::metadata(&path).expect("metadata").len();
            out.push((path, len));
        }
    }
}

#[test]
fn law1_x86_decode_under_30k_and_all_src_under_40k_ascii_clean() {
    let root = workspace_root();
    let x86_dir = root.join("src/tv/x86_decode");
    let mut x86_files = Vec::new();
    collect_rs_files(&x86_dir, &mut x86_files);
    assert!(
        x86_files.len() >= 10,
        "expected x86_decode modules, got {}",
        x86_files.len()
    );
    for (path, len) in &x86_files {
        assert!(
            *len < 30_000,
            "x86_decode file {} is {len} B >= 30,000 B cap",
            path.display()
        );
    }

    for rel in [
        "src/tv/x86_decode/mod.rs",
        "src/tv/x86_decode/vex.rs",
        "src/tv/x86_decode/vex_alu.rs",
        "src/tv/x86_decode/vex_permute.rs",
    ] {
        let p = root.join(rel);
        let text = fs::read_to_string(&p).expect("read split file");
        assert!(text.is_ascii(), "{rel} must be pure 7-bit ASCII");
        let banned_clamp = [".cla", "mp("].concat();
        let banned_ignore = ["#[ig", "nore]"].concat();
        assert!(!text.contains(&banned_clamp), "{rel} has banned clamp call");
        assert!(
            !text.contains(&banned_ignore),
            "{rel} has banned ignore attribute"
        );
    }

    let mut all_src = Vec::new();
    collect_rs_files(&root.join("src"), &mut all_src);
    for (path, len) in &all_src {
        assert!(
            *len < 40_000,
            "src file {} is {len} B >= 40,000 B cap",
            path.display()
        );
    }
}

#[test]
fn law2_counterfactual_vex_decode_and_roundtrip_parity() {
    // 1. vmovdqu ymm0, [rip + 0x20] (VEX2: map=1, pp=2(F3), l=1, vvvv=0 -> 0xC5 0xFE 0x6F modrm=0x05)
    let vmovdqu_rip = [0xC5u8, 0xFE, 0x6F, 0x05, 0x20, 0x00, 0x00, 0x00];
    // Counterfactual: same opcode with vvvv != 0 (0xF6) must fail closed on RIP-relative check.
    let vmovdqu_rip_bad_vvvv = [0xC5u8, 0xF6, 0x6F, 0x05, 0x20, 0x00, 0x00, 0x00];
    assert!(decode_x86_stream(&vmovdqu_rip_bad_vvvv).is_err());

    // 2. vpxor ymm1, ymm2, [rdi] (opc=0xEF) vs vpaddb ymm3, ymm4, [rsi + 32] (opc=0xFC)
    let mut vpxor_mem = Vec::new();
    emit_vex_alu_mem(&mut vpxor_mem, 0xEF, 1, 2, 7, None, 0, true);
    let mut vpaddb_mem = Vec::new();
    emit_vex_alu_mem(&mut vpaddb_mem, 0xFC, 3, 4, 6, None, 32, true);

    let d_xor = decode_vex_alu_insn(&vpxor_mem).expect("decode vpxor [rdi]");
    let d_add = decode_vex_alu_insn(&vpaddb_mem).expect("decode vpaddb [rsi+32]");
    assert_eq!(d_xor.kind, VecAluKind::Xor);
    assert_eq!(d_add.kind, VecAluKind::Add);
    assert_eq!(d_add.lane_bits, 8);
    assert_eq!(
        d_xor.rm_mem,
        Some(DecodedMem {
            base: Some(7),
            index: None,
            disp: 0,
        })
    );
    assert_eq!(
        d_add.rm_mem,
        Some(DecodedMem {
            base: Some(6),
            index: None,
            disp: 32,
        })
    );
    assert_ne!(d_xor.kind, d_add.kind);
    assert_ne!(d_xor.dst, d_add.dst);
    assert_ne!(d_xor.lhs, d_add.lhs);
    assert_ne!(d_xor.rm_mem, d_add.rm_mem);

    // 3. vsubps ymm2, ymm3, [rdi + 64] (VEX2: map=1, pp=0, l=1, vvvv=3, opc=0x5C, modrm=0x57, disp8=0x40)
    let vsubps_mem = [0xC5u8, 0xE4, 0x5C, 0x57, 0x40];
    // 4. vfmadd231ps ymm1, ymm2, ymm3 (VEX3: map=2, pp=1, w=0, l=1, vvvv=2, opc=0xB8, modrm=0xCB)
    let vfmadd231ps = [0xC4u8, 0xE2, 0x6D, 0xB8, 0xCB];
    // 5. vpshufb ymm1, ymm2, ymm3 (VEX3: map=2, pp=1, w=0, l=1, vvvv=2, opc=0x00, modrm=0xCB)
    let vpshufb = [0xC4u8, 0xE2, 0x6D, 0x00, 0xCB];
    // 6. vpsadbw ymm1, ymm2, ymm3 (VEX2: map=1, pp=1, l=1, vvvv=2, opc=0xF6, modrm=0xCB)
    let vpsadbw = [0xC5u8, 0xED, 0xF6, 0xCB];

    // Non-ALU VEX opcodes must be rejected by decode_vex_alu_insn while stream-decoding cleanly.
    assert!(decode_vex_alu_insn(&vpshufb).is_err());
    assert!(decode_vex_alu_insn(&vpsadbw).is_err());

    let expected_lens = [
        vmovdqu_rip.len(),
        vpxor_mem.len(),
        vsubps_mem.len(),
        vfmadd231ps.len(),
        vpshufb.len(),
        vpsadbw.len(),
        vpaddb_mem.len(),
    ];
    let mut stream = Vec::new();
    for part in [
        &vmovdqu_rip[..],
        &vpxor_mem[..],
        &vsubps_mem[..],
        &vfmadd231ps[..],
        &vpshufb[..],
        &vpsadbw[..],
        &vpaddb_mem[..],
    ] {
        assert!(decode_x86_stream(&part[..part.len() - 1]).is_err());
        stream.extend_from_slice(part);
    }
    let decoded = decode_x86_stream(&stream).expect("decode full VEX stream");
    let got_lens: Vec<usize> = decoded.iter().map(|i| i.len).collect();
    assert_eq!(got_lens, expected_lens);
    assert!(decoded.iter().all(|i| i.evex.is_none()));
}

fn build_u8_binop_kernel(name: &str, use_xor: bool) -> Function {
    let mut f = Function::new(name);
    let root = f.root_region;
    let mut add_buf = |bname: &str| -> u8 {
        let id = f.bufs.len() as u8;
        f.add_buf(BufDecl {
            id,
            name: bname.to_owned(),
            access: ReadOnly,
            elem_ty: U8,
            lanes: 0,
            static_len: Some(16),
            domain: ValueDomain::top(),
            pre_init: true,
            alias_group: u16::from(id),
        });
        let _ = f.add_param(bname, Ptr, ValueDomain::top());
        f.params.last_mut().expect("buf param").buf = Some(id);
        id
    };
    let ba = add_buf("a");
    let bb = add_buf("b");
    let mem = f.add_param("mem", MemToken, ValueDomain::top());

    let c0 = f.push_node(root, U64, Op::ConstInt(0));
    let acc0 = f.push_node(root, U64, Op::ConstInt(0));
    let n = f.push_node(root, U64, Op::ConstInt(16));
    let tys = [U64, U64, MemToken];
    let tb = f.new_region(root, RegionKind::ThetaBody { theta_node: 0 });
    let t_args: Vec<NodeId> = tys.iter().map(|&t| f.add_region_arg(tb, t, None)).collect();
    let (i_arg, acc_arg, m_arg) = (t_args[0], t_args[1], t_args[2]);
    let va = f.push_node(
        tb,
        U8,
        Op::Load {
            buf: ba,
            idx: i_arg,
            mem: m_arg,
        },
    );
    let vb = f.push_node(
        tb,
        U8,
        Op::Load {
            buf: bb,
            idx: i_arg,
            mem: m_arg,
        },
    );
    let val = f.push_node(
        tb,
        U8,
        if use_xor {
            Op::BitXor(va, vb)
        } else {
            Op::Add(va, vb)
        },
    );
    let val64 = f.push_node(
        tb,
        U64,
        Op::Cast {
            val,
            to: U64,
            signed: false,
        },
    );
    let acc_next = f.push_node(tb, U64, Op::Add(acc_arg, val64));
    let c1 = f.push_node(tb, U64, Op::ConstInt(1));
    let i_next = f.push_node(tb, U64, Op::Add(i_arg, c1));
    let cond = f.push_node(tb, Bool, Op::Cmp(Ult, i_next, n));
    f.set_results(tb, vec![cond, i_next, acc_next, m_arg]);
    let th = f.push_node(
        root,
        MemToken,
        Op::Theta {
            body: tb,
            inputs: vec![c0, acc0, mem],
            output_tys: tys.to_vec(),
        },
    );
    if let Some(r) = f.regions.get_mut(tb) {
        r.kind = RegionKind::ThetaBody { theta_node: th };
    }
    let acc_out = f.push_node(
        root,
        U64,
        Op::Project {
            owner: th,
            index: 1,
        },
    );
    f.set_results(root, vec![acc_out]);
    f.return_tys = vec![U64];
    f.validate().expect("validate IR");
    f
}

#[test]
fn law3_vex_split_real_byte_tv_equiv_and_counterfactual() {
    let ir_add = build_u8_binop_kernel("w12d_add_u8", false);
    let low = select_function(&ir_add, None, None, ArchProfile::X86_64Avx2).expect("select avx2");
    let obj = compile_x86_64_object(&low).expect("compile avx2 add");
    let insns = decode_x86_stream(&obj.code_bytes).expect("decode emitted bytes");
    assert!(!insns.is_empty());

    let rep =
        verify_emitted_kernel_bytes(&ir_add, &obj.witness, &obj.code_bytes, None, Z3_TIMEOUT_MS)
            .expect("verify emitted bytes");
    assert_eq!(rep.verdict, TvVerdict::ProvenEquivalent);

    // Counterfactual: XOR IR vs Add emitted bytes must fail closed with Counterexample.
    let ir_xor = build_u8_binop_kernel("w12d_xor_u8", true);
    let rep_cf =
        verify_emitted_kernel_bytes(&ir_xor, &obj.witness, &obj.code_bytes, None, Z3_TIMEOUT_MS)
            .expect("verify counterfactual");
    assert!(
        matches!(rep_cf.verdict, TvVerdict::Counterexample(_)),
        "expected Counterexample, got {:?}",
        rep_cf.verdict
    );
}
