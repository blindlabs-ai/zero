#![forbid(unsafe_code)]

//! V0.4.15 Lane B2 Codegen Laws:
//! - Law 1: `wtx_mask_xor_32_u32` emits <= 12 insns, <= 51 B, 0 redundant `mov edx, edx`,
//!   and 4 fused VEX memory-operand `vpxor` (`0xEF`) insns.
//! - Law 2: Z3 byte-TV (`verify_x86_bundle_bytes`) proves UNSAT bit-exact soundness on
//!   both `U32` and `I32` 32-bit broadcast scalar params (unconstrained upper 32 bits)
//!   and on a `VecI32x8` `Sub` (`0xFA`) VEX memory-operand kernel.
//! - Law 3: `ET_EXEC` live execution SplitMix64 differential parity (including dirty
//!   upper-32-bit scalar ABI registers) has 0 mismatches.
//! - Law 4: Counterfactual 1-byte `.text` mutations (`0xEF -> 0xEB` on `vpxor` mem-fold
//!   and `0xFA -> 0xFE` on `vpsubd` mem-fold) are rejected with `Counterexample`.

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::{CompiledX86, ExecSpec, compile_x86_64_exec};
use zero::cli::bench_kernels::H2H_BENCH_KERNELS;
use zero::cli::bench_multiblock::build_wtx_mask_xor_32_u32_ir;
use zero::cli::{
    CertifiedArtifact, CertifiedFunctionBundle, CompileTarget, compile_and_verify_function,
    verify_x86_bundle_bytes,
};
use zero::fe::parse_rust_module;
use zero::ir::{ArchProfile, ElemTy, Function, Op, ZeroStubOracle};
use zero::opt::batch_lift_0d_to_1d;
use zero::tv::{TvVerdict, verify_emitted_kernel_bytes};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
const Z3_TV_MS: u64 = 15_000;

const VEC_I32X8_SUB_MEM_SRC: &str = r#"
pub fn vec_i32x8_sub_mem(lhs: &[i32; 8], rhs: &[i32; 8], out: &mut [i32; 8]) {
    for k in 0..8usize {
        out[k] = lhs[k].wrapping_sub(rhs[k]);
    }
}
"#;

struct VexInsn {
    opc_off: usize,
    map: u8,
    opc: u8,
    is_reg_reg: bool,
}

fn decode_vex(code: &[u8], off: usize) -> Option<VexInsn> {
    match *code.first()? {
        0xC5 if code.len() >= 4 => Some(VexInsn {
            opc_off: off + 2,
            map: 1,
            opc: code[2],
            is_reg_reg: (code[3] >> 6) == 3,
        }),
        0xC4 if code.len() >= 5 => Some(VexInsn {
            opc_off: off + 3,
            map: code[1] & 0x1F,
            opc: code[3],
            is_reg_reg: (code[4] >> 6) == 3,
        }),
        _ => None,
    }
}

fn compiled_x86(bundle: &CertifiedFunctionBundle) -> &CompiledX86 {
    match &bundle.artifact {
        CertifiedArtifact::X86Object(c) | CertifiedArtifact::X86Exec(c) => c,
        other => panic!("expected X86 artifact, got {other:?}"),
    }
}

fn collect_vex_insns(obj: &CompiledX86) -> Vec<VexInsn> {
    let start = obj.witness.layout.code_offset;
    let end = start + obj.witness.layout.code_len;
    let code = &obj.witness.bytes[start..end];
    let mut out = Vec::new();
    for blk in &obj.witness.blocks {
        let mut off = blk.byte_offset;
        for ins in &blk.instrs {
            let len = usize::from(ins.byte_len);
            if let Some(v) = decode_vex(&code[off..off + len], off) {
                out.push(v);
            }
            off += len;
        }
    }
    out
}

fn insn_count(obj: &CompiledX86) -> usize {
    obj.witness.blocks.iter().map(|b| b.instrs.len()).sum()
}

fn text_bytes(obj: &CompiledX86) -> &[u8] {
    let len = obj.witness.layout.code_len.min(obj.code_bytes.len());
    &obj.code_bytes[..len]
}

fn build_wtx_mask_xor_32_i32_ir() -> Function {
    let mut f = build_wtx_mask_xor_32_u32_ir();
    f.name = "wtx_mask_xor_32_i32".to_owned();
    let i32_dom = ElemTy::I32.natural_domain();
    for b in &mut f.bufs {
        if b.elem_ty == ElemTy::U32 {
            b.elem_ty = ElemTy::I32;
            b.domain = i32_dom;
        }
    }
    for p in &mut f.params {
        if p.ty == ElemTy::U32 {
            p.ty = ElemTy::I32;
            p.domain = i32_dom;
        }
    }
    for n in &mut f.nodes {
        if n.ty == ElemTy::U32 {
            n.ty = ElemTy::I32;
        }
        if n.domain_hint.is_some() && n.ty == ElemTy::I32 {
            n.domain_hint = Some(i32_dom);
        }
    }
    f
}

fn compile_i32x8_sub_mem_bundle() -> CertifiedFunctionBundle {
    let parsed = parse_rust_module(VEC_I32X8_SUB_MEM_SRC).expect("parse vec_i32x8_sub_mem");
    let f = &parsed.functions[0];
    compile_and_verify_function(f, PROF, &CompileTarget::X86Object)
        .expect("compile vec_i32x8_sub_mem")
}

fn pack_u32s(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn unpack_u32s(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(bytes.len() % 4, 0, "unexpected byte len {}", bytes.len());
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn law1_wtx_mask_xor_32_u32_codegen_invariant() {
    let func = build_wtx_mask_xor_32_u32_ir();
    let bundle =
        compile_and_verify_function(&func, PROF, &CompileTarget::X86Object).expect("compile");
    let obj = compiled_x86(&bundle);
    let insns = insn_count(obj);
    let code = text_bytes(obj);
    assert!(
        insns <= 12,
        "wtx_mask_xor_32_u32 insn count regressed: {insns} > 12"
    );
    assert!(
        code.len() <= 51,
        "wtx_mask_xor_32_u32 code size regressed: {} B > 51 B",
        code.len()
    );

    // First instruction must be `vmovd xmm0, edx` (0xC5 .. 0x6E), never `rex mov edx, edx` (0x40 0x89 0xD2 / 0x89 0xD2).
    assert!(
        !code.starts_with(&[0x40, 0x89, 0xD2]) && !code.starts_with(&[0x89, 0xD2]),
        "redundant mov edx, edx normalization reappeared at offset 0: {:02x?}",
        &code[..code.len().min(8)]
    );
    let first_vex = decode_vex(code, 0).expect("first insn must be VEX vmovd");
    assert_eq!(
        (first_vex.map, first_vex.opc),
        (1, 0x6E),
        "expected vmovd (map=1, opc=0x6E) at offset 0"
    );

    let vex = collect_vex_insns(obj);
    let fused_vpxor = vex
        .iter()
        .filter(|v| v.map == 1 && v.opc == 0xEF && !v.is_reg_reg)
        .count();
    let un_fused_vmovdqu_loads = vex
        .iter()
        .filter(|v| v.map == 1 && v.opc == 0x6F && !v.is_reg_reg)
        .count();
    let broadcasts = vex.iter().filter(|v| v.map == 2 && v.opc == 0x58).count();
    assert_eq!(
        fused_vpxor, 4,
        "expected 4 fused VEX mem-operand vpxor insns"
    );
    assert_eq!(
        un_fused_vmovdqu_loads, 0,
        "expected 0 separate vmovdqu loads"
    );
    assert_eq!(broadcasts, 1, "expected exactly 1 hoisted vpbroadcastd");
}

#[test]
fn law2_z3_byte_tv_unsat_on_32bit_broadcast_and_vec_i32x8_sub_mem() {
    // 1. U32 32-bit broadcast scalar param (`wtx_mask_xor_32_u32`) with unconstrained upper 32 bits.
    let f_u32 = build_wtx_mask_xor_32_u32_ir();
    let mut b_u32 =
        compile_and_verify_function(&f_u32, PROF, &CompileTarget::X86Object).expect("compile u32");
    verify_x86_bundle_bytes(&mut b_u32, Z3_TV_MS).expect("Z3 byte-TV UNSAT for U32 broadcast");
    assert_eq!(
        b_u32.proof.trust_boundary.byte_tv_domain,
        "z3_qf_bv_emitted_bytes_unsat"
    );

    // 2. I32 32-bit broadcast scalar param (`wtx_mask_xor_32_i32`) elides norm_gprs & passes Z3 byte-TV.
    let f_i32 = build_wtx_mask_xor_32_i32_ir();
    assert!(
        f_i32.nodes.iter().any(|n| matches!(n.op, Op::BitXor(_, _))),
        "expected BitXor in wtx_mask_xor_32_i32"
    );
    let mut b_i32 =
        compile_and_verify_function(&f_i32, PROF, &CompileTarget::X86Object).expect("compile i32");
    let obj_i32 = compiled_x86(&b_i32);
    let code_i32 = text_bytes(obj_i32);
    assert!(
        insn_count(obj_i32) <= 12 && code_i32.len() <= 51,
        "I32 broadcast norm elision failed: insns={} bytes={}",
        insn_count(obj_i32),
        code_i32.len()
    );
    assert!(
        !code_i32.starts_with(&[0x40, 0x89, 0xD2]) && !code_i32.starts_with(&[0x89, 0xD2]),
        "redundant mov edx, edx normalization in I32 broadcast"
    );
    verify_x86_bundle_bytes(&mut b_i32, Z3_TV_MS).expect("Z3 byte-TV UNSAT for I32 broadcast");

    // 3. VecI32x8 Sub (`0xFA`) VEX memory-operand fold passes Z3 byte-TV UNSAT.
    let mut b_sub = compile_i32x8_sub_mem_bundle();
    let obj_sub = compiled_x86(&b_sub);
    let has_fused_vpsubd = collect_vex_insns(obj_sub)
        .iter()
        .any(|v| v.map == 1 && v.opc == 0xFA && !v.is_reg_reg);
    assert!(
        has_fused_vpsubd,
        "expected VecI32x8 Sub (0xFA) VEX memory-operand instruction"
    );
    verify_x86_bundle_bytes(&mut b_sub, Z3_TV_MS).expect("Z3 byte-TV UNSAT for VecI32x8 Sub mem");
}

#[test]
fn law3_et_exec_splitmix64_live_parity_with_dirty_upper32() {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ 0x0000_0415_B200_099Fu64;
    let mut oracle = ZeroStubOracle;

    // 1. wtx_mask_xor_32_u32 with arbitrary non-zero upper 32 bits in `rdx`.
    let f_u32 = build_wtx_mask_xor_32_u32_ir();
    let b_u32 =
        compile_and_verify_function(&f_u32, PROF, &CompileTarget::X86Object).expect("compile u32");
    let mut u32_outs = Vec::new();
    for trial in 0..6 {
        let src: Vec<u32> = (0..32).map(|_| splitmix64(&mut seed) as u32).collect();
        let mask = (splitmix64(&mut seed) as u32) | 1;
        let dirty_upper = (splitmix64(&mut seed) & !0xFFFF_FFFFu64) | 0xDEAD_BEEF_0000_0000u64;
        let abi_rdx = (dirty_upper | u64::from(mask)) as i64;

        let mut host_bufs = vec![src.iter().map(|&x| i64::from(x)).collect(), vec![0i64; 32]];
        f_u32
            .eval_with_host(&[i64::from(mask)], &mut host_bufs, &mut oracle)
            .expect("eval u32");
        let expected: Vec<u32> = host_bufs[1].iter().map(|&x| x as u32).collect();

        let spec = ExecSpec {
            buf_inputs: vec![pack_u32s(&src), vec![0u8; 128]],
            scalar_args: vec![abi_rdx],
            primary_out_buf: Some(1),
            ..ExecSpec::default()
        };
        let exe = compile_x86_64_exec(&b_u32.lowered, &spec).expect("exec u32");
        let stdout = run_live_elf_exec(&format!("b2_wtx_u32_{trial}"), &exe.elf_bytes);
        let got = unpack_u32s(&stdout);
        assert_eq!(
            got, expected,
            "wtx_mask_xor_32_u32 ET_EXEC mismatch on trial {trial}"
        );
        u32_outs.push(got);
    }
    assert_ne!(u32_outs[0], u32_outs[1]);

    // 2. wtx_mask_xor_32_i32 with negative masks and dirty upper 32 bits in `rdx`.
    let f_i32 = build_wtx_mask_xor_32_i32_ir();
    let b_i32 =
        compile_and_verify_function(&f_i32, PROF, &CompileTarget::X86Object).expect("compile i32");
    let mut i32_outs = Vec::new();
    for trial in 0..4 {
        let src: Vec<u32> = (0..32).map(|_| splitmix64(&mut seed) as u32).collect();
        let mask_i32 = (splitmix64(&mut seed) as i32) | i32::MIN;
        let dirty_upper = (splitmix64(&mut seed) & !0xFFFF_FFFFu64) ^ 0xCAFE_BABE_0000_0000u64;
        let abi_rdx = (dirty_upper | u64::from(mask_i32 as u32)) as i64;

        let mut host_bufs = vec![
            src.iter().map(|&x| i64::from(x as i32)).collect(),
            vec![0i64; 32],
        ];
        f_i32
            .eval_with_host(&[i64::from(mask_i32)], &mut host_bufs, &mut oracle)
            .expect("eval i32");
        let expected: Vec<u32> = host_bufs[1].iter().map(|&x| (x as i32) as u32).collect();

        let spec = ExecSpec {
            buf_inputs: vec![pack_u32s(&src), vec![0u8; 128]],
            scalar_args: vec![abi_rdx],
            primary_out_buf: Some(1),
            ..ExecSpec::default()
        };
        let exe = compile_x86_64_exec(&b_i32.lowered, &spec).expect("exec i32");
        let stdout = run_live_elf_exec(&format!("b2_wtx_i32_{trial}"), &exe.elf_bytes);
        let got = unpack_u32s(&stdout);
        assert_eq!(
            got, expected,
            "wtx_mask_xor_32_i32 ET_EXEC mismatch on trial {trial}"
        );
        i32_outs.push(got);
    }
    assert_ne!(i32_outs[0], i32_outs[1]);

    // 3. VecI32x8 Sub (`0xFA`) mem-fold ET_EXEC parity across SplitMix64 vectors.
    let parsed = parse_rust_module(VEC_I32X8_SUB_MEM_SRC).expect("parse sub");
    let f_sub = &parsed.functions[0];
    let b_sub = compile_i32x8_sub_mem_bundle();
    let mut sub_outs = Vec::new();
    for trial in 0..4 {
        let lhs: Vec<u32> = (0..8).map(|_| splitmix64(&mut seed) as u32).collect();
        let rhs: Vec<u32> = (0..8).map(|_| splitmix64(&mut seed) as u32).collect();
        let expected: Vec<u32> = lhs
            .iter()
            .zip(&rhs)
            .map(|(&a, &b)| (a as i32).wrapping_sub(b as i32) as u32)
            .collect();

        let spec = ExecSpec {
            buf_inputs: vec![pack_u32s(&lhs), pack_u32s(&rhs), vec![0u8; 32]],
            primary_out_buf: Some(2),
            ..ExecSpec::default()
        };
        let exe = compile_x86_64_exec(&b_sub.lowered, &spec).expect("exec sub");
        let stdout = run_live_elf_exec(&format!("b2_sub_mem_{trial}"), &exe.elf_bytes);
        let got = unpack_u32s(&stdout);
        assert_eq!(
            got, expected,
            "vec_i32x8_sub_mem ET_EXEC mismatch on trial {trial}"
        );
        let mut host_bufs = vec![
            lhs.iter().map(|&x| i64::from(x as i32)).collect(),
            rhs.iter().map(|&x| i64::from(x as i32)).collect(),
            vec![0i64; 8],
        ];
        f_sub
            .eval_with_host(&[], &mut host_bufs, &mut oracle)
            .expect("eval sub");
        let eval_words: Vec<u32> = host_bufs[2].iter().map(|&x| (x as i32) as u32).collect();
        assert_eq!(got, eval_words, "vec_i32x8_sub_mem eval mismatch");
        sub_outs.push(got);
    }
    assert_ne!(sub_outs[0], sub_outs[1]);
}

#[test]
fn law4_counterfactual_one_byte_text_mutation_kills() {
    // 1. Mutate `0xEF` (vpxor) -> `0xEB` (vpor) on fused VEX mem-operand in wtx_mask_xor_32_u32.
    {
        let f_u32 = build_wtx_mask_xor_32_u32_ir();
        let mut clean =
            compile_and_verify_function(&f_u32, PROF, &CompileTarget::X86Object).expect("compile");
        let clean_tv = verify_x86_bundle_bytes(&mut clean, Z3_TV_MS);
        assert!(
            clean_tv.is_ok(),
            "clean wtx_mask_xor_32_u32 TV failed: {clean_tv:?}"
        );

        let obj = compiled_x86(&clean);
        let mut mutated = text_bytes(obj).to_vec();
        let site = collect_vex_insns(obj)
            .into_iter()
            .find(|v| v.map == 1 && v.opc == 0xEF && !v.is_reg_reg)
            .expect("fused vpxor mem-operand insn present")
            .opc_off;
        assert_eq!(mutated[site], 0xEF);
        mutated[site] = 0xEB;

        let report = verify_emitted_kernel_bytes(
            &clean.opt.optimized.func,
            &obj.witness,
            &mutated,
            None,
            Z3_TV_MS,
        )
        .expect("mutated vpxor->vpor .text should decode and reach Z3");
        let mutated_ok = matches!(report.verdict, TvVerdict::ProvenEquivalent);
        assert_ne!(
            clean_tv.is_ok(),
            mutated_ok,
            "GOOD vs SIN violated on 0xEF->0xEB"
        );
        assert!(
            matches!(report.verdict, TvVerdict::Counterexample(_)),
            "expected Counterexample on 0xEF->0xEB mutation, got {:?}",
            report.verdict
        );
    }

    // 2. Mutate `0xFA` (vpsubd) -> `0xFE` (vpaddd) on fused VEX mem-operand in vec_i32x8_sub_mem.
    {
        let mut clean = compile_i32x8_sub_mem_bundle();
        let clean_tv = verify_x86_bundle_bytes(&mut clean, Z3_TV_MS);
        assert!(
            clean_tv.is_ok(),
            "clean vec_i32x8_sub_mem TV failed: {clean_tv:?}"
        );

        let obj = compiled_x86(&clean);
        let mut mutated = text_bytes(obj).to_vec();
        let site = collect_vex_insns(obj)
            .into_iter()
            .find(|v| v.map == 1 && v.opc == 0xFA && !v.is_reg_reg)
            .expect("fused vpsubd mem-operand insn present")
            .opc_off;
        assert_eq!(mutated[site], 0xFA);
        mutated[site] = 0xFE;

        let report = verify_emitted_kernel_bytes(
            &clean.opt.optimized.func,
            &obj.witness,
            &mutated,
            None,
            Z3_TV_MS,
        )
        .expect("mutated vpsubd->vpaddd .text should decode and reach Z3");
        let mutated_ok = matches!(report.verdict, TvVerdict::ProvenEquivalent);
        assert_ne!(
            clean_tv.is_ok(),
            mutated_ok,
            "GOOD vs SIN violated on 0xFA->0xFE"
        );
        assert!(
            matches!(report.verdict, TvVerdict::Counterexample(_)),
            "expected Counterexample on 0xFA->0xFE mutation, got {:?}",
            report.verdict
        );
    }
}

#[test]
fn law5_no_multi_use_load_duplication_in_zcc_paeth_pred8_batch() {
    let spec = H2H_BENCH_KERNELS
        .iter()
        .find(|s| s.name == "zcc_paeth_pred8")
        .expect("zcc_paeth_pred8 spec");
    let parsed = parse_rust_module(spec.source).expect("parse zcc_paeth_pred8");
    let mut b0 = compile_and_verify_function(&parsed.functions[0], PROF, &CompileTarget::X86Object)
        .expect("compile 0d zcc_paeth_pred8");
    verify_x86_bundle_bytes(&mut b0, Z3_TV_MS).expect("Z3 byte-TV UNSAT for 0d zcc_paeth_pred8");
    let lifted = batch_lift_0d_to_1d(&b0.opt.optimized.func).expect("batch lift zcc_paeth_pred8");
    let b1 = compile_and_verify_function(&lifted, PROF, &CompileTarget::X86Object)
        .expect("compile 1d zcc_paeth_pred8");

    for (tag, bundle) in [("0d", &b0), ("1d", &b1)] {
        let obj = compiled_x86(bundle);
        let vex = collect_vex_insns(obj);
        let mem_vpsubd = vex
            .iter()
            .filter(|v| v.map == 1 && v.opc == 0xFA && !v.is_reg_reg)
            .count();
        let mem_vmovdqu = vex
            .iter()
            .filter(|v| v.map == 1 && v.opc == 0x6F && !v.is_reg_reg)
            .count();
        assert_eq!(
            mem_vpsubd, 0,
            "multi-use load duplication in {tag} zcc_paeth_pred8: found {mem_vpsubd} mem-operand vpsubd"
        );
        assert!(
            mem_vmovdqu <= 3,
            "expected at most 3 vmovdqu loads (w, n, nw) in {tag}, got {mem_vmovdqu}"
        );
    }
}
