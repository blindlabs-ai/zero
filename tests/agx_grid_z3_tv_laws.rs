// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Unified scalar + parallel grid AGX verification, bit-exact Z3 raw-byte
//! translation validation (`z3_icf=true`), `ZICF0001` sealing, `AgxDevice` 32+ lane
//! execution parity, and counterfactual opcode-mutation knockouts.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use zero::asm::agx::{
    AGX_GRID_DEFAULT_SEED, AGX_GRID_MIN_PARITY_LANES, AgxInsn, CompiledAgxGridArtifact,
    UNIFORM_MODE_CONST_I32, UNIFORM_MODE_MASK_AND_NZ, UNIFORM_MODE_POP_MASK,
    UNIFORM_MODE_PUSH_MASK_COPY, compile_grid_rvsdg_to_agx_g14x, decode_agx_insn,
    encode_agx_fsub32, encode_agx_isub, encode_agx_st_uniform, encode_agx_stop, locate_agx_code,
    verify_agx_grid_execution_parity, verify_agx_grid_full, verify_agx_grid_z3_tv,
};
use zero::ir::{BufAccess, BufDecl, CmpKind, ElemTy, Function, Op, RegionKind, ValueDomain};
use zero::tv::is_compiled_from::{IcfTarget, IsCompiledFromCert, sha256_bytes};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "zero_agx_grid_tv_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).expect("create temp dir");
        Self(p)
    }
    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn decl_buf(f: &mut Function, id: u8, name: &str, access: BufAccess, elem_ty: ElemTy) {
    f.add_buf(BufDecl {
        id,
        name: name.to_owned(),
        access,
        elem_ty,
        lanes: 0,
        static_len: None,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: u16::from(id),
    });
}

fn patch_binarch_code_bytes(binarch: &[u8], code_off: usize, replacement: &[u8]) -> Vec<u8> {
    let span = locate_agx_code(binarch).expect("locate _agc.main in binarch");
    let abs = span.file_off + span.main_rel + code_off;
    let mut out = binarch.to_vec();
    out[abs..abs + replacement.len()].copy_from_slice(replacement);
    assert_ne!(out, binarch, "binarch patch must modify bytes");
    out
}

/// Build a 1D parallel grid kernel with a bounds guard and divergent `Gamma` branch:
/// `if gid < len(inp) { out[gid] = if inp[gid] > 0 { (inp[gid] + bias) ^ 0x55 } else { inp[gid] - bias } }`
fn build_divergent_gamma_grid_rvsdg() -> Function {
    let mut f = Function::new("grid_divergent_gamma");
    decl_buf(&mut f, 0, "inp", BufAccess::ReadOnly, ElemTy::I32);
    decl_buf(&mut f, 1, "out", BufAccess::MutNoAlias, ElemTy::I32);
    let p_gid = f.add_param("gid", ElemTy::U32, ValueDomain::top());
    let p_bias = f.add_param("bias", ElemTy::I32, ValueDomain::top());

    let mem0 = f.push_node(0, ElemTy::MemToken, Op::MemInit);
    let len0 = f.push_node(0, ElemTy::U32, Op::SliceLen(0));
    let in_bounds = f.push_node(0, ElemTy::Bool, Op::Cmp(CmpKind::Ult, p_gid, len0));

    let g_outer_else = f.new_region(0, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 0 });
    let g_outer_then = f.new_region(0, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 1 });
    let oe_mem = f.add_region_arg(g_outer_else, ElemTy::MemToken, None);
    let _ = f.add_region_arg(g_outer_else, ElemTy::U32, None);
    let _ = f.add_region_arg(g_outer_else, ElemTy::I32, None);
    let ot_mem = f.add_region_arg(g_outer_then, ElemTy::MemToken, None);
    let ot_gid = f.add_region_arg(g_outer_then, ElemTy::U32, None);
    let ot_bias = f.add_region_arg(g_outer_then, ElemTy::I32, None);

    let x = f.push_node(
        g_outer_then,
        ElemTy::I32,
        Op::Load { buf: 0, idx: ot_gid, mem: ot_mem },
    );
    let zero_i = f.push_node(g_outer_then, ElemTy::I32, Op::ConstInt(0));
    let is_pos = f.push_node(g_outer_then, ElemTy::Bool, Op::Cmp(CmpKind::Gt, x, zero_i));

    let g_in_else =
        f.new_region(g_outer_then, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 0 });
    let g_in_then =
        f.new_region(g_outer_then, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 1 });
    let ie_x = f.add_region_arg(g_in_else, ElemTy::I32, None);
    let ie_b = f.add_region_arg(g_in_else, ElemTy::I32, None);
    let it_x = f.add_region_arg(g_in_then, ElemTy::I32, None);
    let it_b = f.add_region_arg(g_in_then, ElemTy::I32, None);

    let neg_sub = f.push_node(g_in_else, ElemTy::I32, Op::Sub(ie_x, ie_b));
    f.regions[g_in_else].results = vec![neg_sub];

    let mask55 = f.push_node(g_in_then, ElemTy::I32, Op::ConstInt(0x55));
    let pos_sum = f.push_node(g_in_then, ElemTy::I32, Op::Add(it_x, it_b));
    let pos_xor = f.push_node(g_in_then, ElemTy::I32, Op::BitXor(pos_sum, mask55));
    f.regions[g_in_then].results = vec![pos_xor];

    let inner_g = f.push_node(
        g_outer_then,
        ElemTy::I32,
        Op::Gamma {
            pred: is_pos,
            inputs: vec![x, ot_bias],
            branches: vec![g_in_else, g_in_then],
            output_tys: vec![ElemTy::I32],
        },
    );
    f.regions[g_in_else].kind = RegionKind::GammaBranch { gamma_node: inner_g, branch_idx: 0 };
    f.regions[g_in_then].kind = RegionKind::GammaBranch { gamma_node: inner_g, branch_idx: 1 };
    let inner_val = f.push_node(
        g_outer_then,
        ElemTy::I32,
        Op::Project { owner: inner_g, index: 0 },
    );
    let st = f.push_node(
        g_outer_then,
        ElemTy::MemToken,
        Op::Store { buf: 1, idx: ot_gid, val: inner_val, mem: ot_mem },
    );
    f.regions[g_outer_then].results = vec![st];
    f.regions[g_outer_else].results = vec![oe_mem];

    let outer_g = f.push_node(
        0,
        ElemTy::MemToken,
        Op::Gamma {
            pred: in_bounds,
            inputs: vec![mem0, p_gid, p_bias],
            branches: vec![g_outer_else, g_outer_then],
            output_tys: vec![ElemTy::MemToken],
        },
    );
    f.regions[g_outer_else].kind = RegionKind::GammaBranch { gamma_node: outer_g, branch_idx: 0 };
    f.regions[g_outer_then].kind = RegionKind::GammaBranch { gamma_node: outer_g, branch_idx: 1 };
    f.regions[0].results = vec![mem0];
    f.return_tys = vec![ElemTy::MemToken];
    f
}

/// Build a 2D parallel grid kernel with a counted `Theta` accumulation loop:
/// `C[gy * n_cols + gx] = sum_{k=0..k_dim-1} A[gy * k_dim + k] * B[gx * k_dim + k]`
fn build_2d_theta_matmul_rvsdg() -> Function {
    let mut f = Function::new("grid_theta_matmul_2d");
    decl_buf(&mut f, 0, "a", BufAccess::ReadOnly, ElemTy::I32);
    decl_buf(&mut f, 1, "b", BufAccess::ReadOnly, ElemTy::I32);
    decl_buf(&mut f, 2, "c", BufAccess::MutNoAlias, ElemTy::I32);
    let p_gx = f.add_param("gx", ElemTy::U32, ValueDomain::top());
    let p_gy = f.add_param("gy", ElemTy::U32, ValueDomain::top());
    let p_n = f.add_param("n_cols", ElemTy::U32, ValueDomain::top());
    let p_k = f.add_param("k_dim", ElemTy::U32, ValueDomain::top());

    let mem0 = f.push_node(0, ElemTy::MemToken, Op::MemInit);
    let zero_u = f.push_node(0, ElemTy::U32, Op::ConstInt(0));
    let zero_i = f.push_node(0, ElemTy::I32, Op::ConstInt(0));
    let row_a = f.push_node(0, ElemTy::U32, Op::Mul(p_gy, p_k));
    let row_b = f.push_node(0, ElemTy::U32, Op::Mul(p_gx, p_k));

    let body = f.new_region(0, RegionKind::ThetaBody { theta_node: 0 });
    let b_k = f.add_region_arg(body, ElemTy::U32, None);
    let b_acc = f.add_region_arg(body, ElemTy::I32, None);
    let b_ra = f.add_region_arg(body, ElemTy::U32, None);
    let b_rb = f.add_region_arg(body, ElemTy::U32, None);
    let b_kdim = f.add_region_arg(body, ElemTy::U32, None);

    let idx_a = f.push_node(body, ElemTy::U32, Op::Add(b_ra, b_k));
    let idx_b = f.push_node(body, ElemTy::U32, Op::Add(b_rb, b_k));
    let va = f.push_node(body, ElemTy::I32, Op::Load { buf: 0, idx: idx_a, mem: mem0 });
    let vb = f.push_node(body, ElemTy::I32, Op::Load { buf: 1, idx: idx_b, mem: mem0 });
    let prod = f.push_node(body, ElemTy::I32, Op::Mul(va, vb));
    let next_acc = f.push_node(body, ElemTy::I32, Op::Add(b_acc, prod));
    let one_u = f.push_node(body, ElemTy::U32, Op::ConstInt(1));
    let next_k = f.push_node(body, ElemTy::U32, Op::Add(b_k, one_u));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Lt, next_k, b_kdim));
    f.regions[body].results = vec![cont, next_k, next_acc, b_ra, b_rb, b_kdim];

    let th = f.push_node(
        0,
        ElemTy::I32,
        Op::Theta {
            inputs: vec![zero_u, zero_i, row_a, row_b, p_k],
            body,
            output_tys: vec![ElemTy::U32, ElemTy::I32, ElemTy::U32, ElemTy::U32, ElemTy::U32],
        },
    );
    f.regions[body].kind = RegionKind::ThetaBody { theta_node: th };
    let acc_out = f.push_node(0, ElemTy::I32, Op::Project { owner: th, index: 1 });
    let row_c = f.push_node(0, ElemTy::U32, Op::Mul(p_gy, p_n));
    let idx_c = f.push_node(0, ElemTy::U32, Op::Add(row_c, p_gx));
    let st = f.push_node(
        0,
        ElemTy::MemToken,
        Op::Store { buf: 2, idx: idx_c, val: acc_out, mem: mem0 },
    );
    f.regions[0].results = vec![st];
    f.return_tys = vec![ElemTy::MemToken];
    f
}

/// Build an `f32` parallel grid kernel (`out[gid] = (a[gid] + b[gid]) * scale`) exercising
/// `QF_AUFBV` float-operator translation validation and `AgxDevice` 64-lane parity.
fn build_f32_grid_rvsdg() -> Function {
    let mut f = Function::new("grid_f32_add_scale");
    decl_buf(&mut f, 0, "a", BufAccess::ReadOnly, ElemTy::F32);
    decl_buf(&mut f, 1, "b", BufAccess::ReadOnly, ElemTy::F32);
    decl_buf(&mut f, 2, "out", BufAccess::MutNoAlias, ElemTy::F32);
    let p_gid = f.add_param("gid", ElemTy::U32, ValueDomain::top());
    let p_scale = f.add_param("scale", ElemTy::F32, ValueDomain::top());

    let mem0 = f.push_node(0, ElemTy::MemToken, Op::MemInit);
    let va = f.push_node(0, ElemTy::F32, Op::Load { buf: 0, idx: p_gid, mem: mem0 });
    let vb = f.push_node(0, ElemTy::F32, Op::Load { buf: 1, idx: p_gid, mem: mem0 });
    let sum = f.push_node(0, ElemTy::F32, Op::Add(va, vb));
    let scaled = f.push_node(0, ElemTy::F32, Op::Mul(sum, p_scale));
    let st = f.push_node(
        0,
        ElemTy::MemToken,
        Op::Store { buf: 2, idx: p_gid, val: scaled, mem: mem0 },
    );
    f.regions[0].results = vec![st];
    f.return_tys = vec![ElemTy::MemToken];
    f
}

fn find_and_mutate_insn<F>(
    art: &CompiledAgxGridArtifact,
    pick_last: bool,
    repl_fn: F,
) -> (CompiledAgxGridArtifact, usize, Vec<u8>)
where
    F: Fn(&AgxInsn) -> Option<Vec<u8>>,
{
    let mut off = 0usize;
    let mut hit: Option<(usize, usize, Vec<u8>)> = None;
    while off < art.agx_code.len() {
        let (len, insn) = decode_agx_insn(&art.agx_code, off);
        if let Some(repl) = repl_fn(&insn) {
            assert_eq!(len, repl.len(), "replacement width must preserve insn stream");
            hit = Some((off, len, repl));
            if !pick_last {
                break;
            }
        }
        off += len;
    }
    let (m_off, m_len, repl) = hit.expect("target instruction not found in emitted AGX code");
    let mut mutated = art.clone();
    mutated.agx_code[m_off..m_off + m_len].copy_from_slice(&repl);
    mutated.binarch_bytes = patch_binarch_code_bytes(&art.binarch_bytes, m_off, &repl);
    assert_ne!(mutated.agx_code, art.agx_code);
    (mutated, m_off, repl)
}

#[test]
fn law1_mixed_scalar_and_grid_single_rt_file_cli_z3_and_parity() {
    let dir = TempDir::new("mixed_rt");
    let rt_path = dir.path().join("v82_mixed_clock1.rt");
    let out_bin = dir.path().join("v82_mixed.binarch");
    let rt_src = "\
#![dialect(Rust)]

pub fn unpack_biased_i2(code: i64) -> i64 {
    let q = code & 3;
    q - 1
}

pub fn metriplectic_q12_step(p: i64, q: i64) -> i64 {
    let dp = (p * 3) + (q * 5);
    let dq = (q * 7) - p;
    dp ^ dq
}

pub fn grid_bias_scale(inp: &[i32], out: &mut [i32], gid: u32, bias: i32) {
    let x = inp[gid];
    out[gid] = (x + bias) ^ 0x5a;
}
";
    fs::write(&rt_path, rt_src).expect("write mixed .rt");
    let zero_bin = env!("CARGO_BIN_EXE_zero-cli");

    let v_out = Command::new(zero_bin)
        .args(["verify", rt_path.to_str().unwrap(), "--target", "agx", "--tv"])
        .output()
        .expect("run zero verify mixed .rt");
    assert!(
        v_out.status.success(),
        "verify stderr: {}\nstdout: {}",
        String::from_utf8_lossy(&v_out.stderr),
        String::from_utf8_lossy(&v_out.stdout)
    );
    let v_stdout = String::from_utf8_lossy(&v_out.stdout);
    assert!(
        v_stdout.contains("VERIFIED_AGX fn=unpack_biased_i2") && v_stdout.contains("z3_icf=true"),
        "missing scalar unpack_biased_i2 proof: {v_stdout}"
    );
    assert!(
        v_stdout.contains("VERIFIED_AGX fn=metriplectic_q12_step")
            && v_stdout.contains("z3_icf=true"),
        "missing scalar metriplectic_q12_step proof: {v_stdout}"
    );
    assert!(
        v_stdout.contains("VERIFIED_AGX_GRID fn=grid_bias_scale")
            && v_stdout.contains("z3_icf=true")
            && v_stdout.contains("proof_tier=qf_abv")
            && v_stdout.contains("complete=true")
            && v_stdout.contains("parity_lanes=64")
            && !v_stdout.contains("zicf_sha256=none"),
        "missing grid Z3 + parity receipt: {v_stdout}"
    );

    let c_out = Command::new(zero_bin)
        .args([
            "compile",
            rt_path.to_str().unwrap(),
            "--target",
            "agx",
            "--emit-agx",
            out_bin.to_str().unwrap(),
            "--tv",
        ])
        .output()
        .expect("run zero compile mixed .rt");
    assert!(
        c_out.status.success(),
        "compile stderr: {}\nstdout: {}",
        String::from_utf8_lossy(&c_out.stderr),
        String::from_utf8_lossy(&c_out.stdout)
    );
    let c_stdout = String::from_utf8_lossy(&c_out.stdout);
    assert!(c_stdout.contains("COMPILED_AGX fn=unpack_biased_i2"), "stdout: {c_stdout}");
    assert!(c_stdout.contains("COMPILED_AGX fn=metriplectic_q12_step"), "stdout: {c_stdout}");
    assert!(
        c_stdout.contains("COMPILED_AGX_GRID fn=grid_bias_scale")
            && c_stdout.contains("z3_icf=true")
            && c_stdout.contains("parity_lanes=64"),
        "stdout: {c_stdout}"
    );
    let grid_bin_path = dir.path().join("v82_mixed.grid_bias_scale.binarch");
    let grid_bin = fs::read(&grid_bin_path).expect("read emitted grid binarch");
    assert!(locate_agx_code(&grid_bin).is_ok());
}

#[test]
fn law2_divergent_gamma_grid_z3_tv_and_counterfactual_knockout() {
    let func = build_divergent_gamma_grid_rvsdg();
    let raw_src = b"grid_divergent_gamma_spec_v1";
    let art = compile_grid_rvsdg_to_agx_g14x(&func).expect("compile divergent gamma grid");
    assert!(art.branch_count >= 2);

    let receipt = verify_agx_grid_full(&func, &art, raw_src, AGX_GRID_DEFAULT_SEED, true)
        .expect("divergent gamma full verification");
    assert!(receipt.parity_lanes >= AGX_GRID_MIN_PARITY_LANES);
    assert!(receipt.checked_elements >= 128);
    assert!(receipt.z3_icf);
    assert!(receipt.complete_for_all_inputs);
    assert!(!receipt.uses_float_uf);
    assert_eq!(receipt.proof_tier(), "qf_abv");
    assert_eq!(receipt.loop_unroll_bound, None);

    let cert = receipt.zicf_cert.expect("sealed ZICF0001 cert");
    assert_eq!(cert.target, IcfTarget::MetalAir);
    assert!(cert.z3_unsat);
    assert_eq!(cert.source_sha256, sha256_bytes(raw_src));
    assert_eq!(cert.binary_sha256, sha256_bytes(&art.binarch_bytes));
    let decoded = IsCompiledFromCert::decode(&cert.encode()).expect("decode ZICF0001 cert");
    assert_eq!(decoded, cert);

    // Counterfactual knockout: mutate `IAdd` inside the `Gamma` then-branch into `ISub`.
    let (bad_art, _, _) = find_and_mutate_insn(&art, false, |insn| {
        if let AgxInsn::IAdd { dst, src_a, src_b, .. } = *insn {
            Some(encode_agx_isub(dst, src_a, src_b).unwrap().to_vec())
        } else {
            None
        }
    });
    let bad_parity = verify_agx_grid_execution_parity(&func, &bad_art, AGX_GRID_DEFAULT_SEED);
    let bad_z3 = verify_agx_grid_z3_tv(&func, &bad_art, raw_src);
    assert!(bad_parity.is_err(), "mutated gamma kernel must fail AgxDevice parity");
    assert!(
        bad_z3.as_ref().is_err_and(|e| e.contains("SAT")),
        "mutated gamma kernel must fail Z3 TV with SAT counterexample, got: {bad_z3:?}"
    );
    assert_ne!(bad_z3.is_ok(), receipt.z3_icf);

    // Counterfactual knockout 2: mutate a `POP_MASK` into a no-op `RESET_MASK`? No,
    // overwrite a `POP_MASK` with `ConstI32` (8 B -> 8 B) leaving an unbalanced SIMT stack.
    let (bad_mask_art, _, _) = find_and_mutate_insn(&art, false, |insn| {
        if let AgxInsn::StUniform { mode: UNIFORM_MODE_POP_MASK, .. } = *insn {
            Some(encode_agx_st_uniform(30, 0, 0, 0).unwrap().to_vec())
        } else {
            None
        }
    });
    let bad_mask_z3 = verify_agx_grid_z3_tv(&func, &bad_mask_art, raw_src);
    assert!(
        bad_mask_z3.as_ref().is_err_and(|e| e.contains("unbalanced") || e.contains("SAT")),
        "unbalanced SIMT mask stack must fail closed, got: {bad_mask_z3:?}"
    );

    // Counterfactual knockout 3: inject premature Stop (replacing first 2 B insn or before end).
    let mut bad_stop = art.clone();
    bad_stop.agx_code.extend_from_slice(&encode_agx_stop());
    let bad_stop_z3 = verify_agx_grid_z3_tv(&func, &bad_stop, raw_src);
    assert!(bad_stop_z3.is_err(), "trailing bytes after Stop must fail closed");
}

#[test]
fn law3_2d_theta_matmul_z3_tv_and_counterfactual_knockouts() {
    let func = build_2d_theta_matmul_rvsdg();
    let raw_src = b"grid_theta_matmul_2d_spec_v1";
    let art = compile_grid_rvsdg_to_agx_g14x(&func).expect("compile 2D theta matmul");
    assert!(art.uses_gid_x && art.uses_gid_y && art.loop_count == 1);

    let receipt = verify_agx_grid_full(&func, &art, raw_src, 0x1234_5678_9ABC_DEF0, true)
        .expect("2D theta matmul full verification");
    assert!(receipt.parity_lanes >= 64);
    assert!(receipt.z3_icf);
    assert_eq!(receipt.loop_unroll_bound, Some(8));
    assert!(
        !receipt.complete_for_all_inputs,
        "symbolic k_dim loop must report bounded proof honestly"
    );
    let cert = receipt.zicf_cert.expect("ZICF0001 cert");
    assert_eq!(IsCompiledFromCert::decode(&cert.encode()).unwrap(), cert);

    // Counterfactual 1: mutate the loop-body `IAdd` into `ISub` (catches error inside Theta body).
    let (bad_art, m_off, sub_bytes) = find_and_mutate_insn(&art, true, |insn| {
        if let AgxInsn::IAdd { dst, src_a, src_b, .. } = *insn {
            Some(encode_agx_isub(dst, src_a, src_b).unwrap().to_vec())
        } else {
            None
        }
    });
    assert!(verify_agx_grid_execution_parity(&func, &bad_art, AGX_GRID_DEFAULT_SEED).is_err());
    let z3_err =
        verify_agx_grid_z3_tv(&func, &bad_art, raw_src).expect_err("loop mutation must fail Z3");
    assert!(z3_err.contains("SAT"), "expected SAT counterexample, got: {z3_err}");

    // Counterfactual 2: tamper only `binarch_bytes` `_agc.main` while leaving `agx_code` clean.
    let mut bad_bin = art.clone();
    bad_bin.binarch_bytes = patch_binarch_code_bytes(&art.binarch_bytes, m_off, &sub_bytes);
    assert!(verify_agx_grid_execution_parity(&func, &bad_bin, AGX_GRID_DEFAULT_SEED).is_err());
    assert!(verify_agx_grid_z3_tv(&func, &bad_bin, raw_src).is_err());

    // Counterfactual 3 (Defect O2-1): overwrite `UNIFORM_MODE_MASK_AND_NZ` before `JmpIfNonZero`
    // with benign `ConstI32` to scratch reg `r30` in both `agx_code` and `binarch_bytes`.
    let (no_mask_art, _, _) = find_and_mutate_insn(&art, false, |insn| {
        if let AgxInsn::StUniform { mode: UNIFORM_MODE_MASK_AND_NZ, .. } = *insn {
            Some(encode_agx_st_uniform(30, 0, UNIFORM_MODE_CONST_I32, 0).unwrap().to_vec())
        } else {
            None
        }
    });
    let no_mask_z3 = verify_agx_grid_z3_tv(&func, &no_mask_art, raw_src);
    assert!(
        no_mask_z3.as_ref().is_err_and(|e| e.contains("SAT")),
        "deleted MASK_AND_NZ must fail Z3 TV with SAT counterexample, got: {no_mask_z3:?}"
    );

    // Counterfactual 4 (Defect O2-2): overwrite `UNIFORM_MODE_PUSH_MASK_COPY` before the loop
    // with benign `ConstI32` to scratch reg `r30` -> must fail closed with stack underflow.
    let (no_push_art, _, _) = find_and_mutate_insn(&art, false, |insn| {
        if let AgxInsn::StUniform { mode: UNIFORM_MODE_PUSH_MASK_COPY, .. } = *insn {
            Some(encode_agx_st_uniform(30, 0, UNIFORM_MODE_CONST_I32, 0).unwrap().to_vec())
        } else {
            None
        }
    });
    let no_push_z3 = verify_agx_grid_z3_tv(&func, &no_push_art, raw_src);
    assert!(
        no_push_z3.as_ref().is_err_and(|e| e.contains("underflow")),
        "deleted PUSH_MASK_COPY must fail closed with underflow, got: {no_push_z3:?}"
    );
}

#[test]
fn law4_f32_grid_qf_aufbv_tv_and_opcode_mutation_knockout() {
    let func = build_f32_grid_rvsdg();
    let raw_src = b"grid_f32_add_scale_spec_v1";
    let art = compile_grid_rvsdg_to_agx_g14x(&func).expect("compile f32 grid");

    let receipt = verify_agx_grid_full(&func, &art, raw_src, AGX_GRID_DEFAULT_SEED, true)
        .expect("f32 grid full verification");
    assert!(receipt.parity_lanes >= 64);
    assert!(receipt.z3_icf);
    assert!(receipt.uses_float_uf);
    assert_eq!(receipt.proof_tier(), "qf_aufbv_fp_uf");
    assert!(receipt.complete_for_all_inputs);

    // Mutate FAdd32 -> FSub32 in both `agx_code` and `binarch_bytes`.
    let (bad_art, _, _) = find_and_mutate_insn(&art, false, |insn| {
        if let AgxInsn::FAdd32 { dst, src_a, src_b, .. } = *insn {
            Some(encode_agx_fsub32(dst, src_a, src_b).unwrap().to_vec())
        } else {
            None
        }
    });
    assert!(verify_agx_grid_execution_parity(&func, &bad_art, AGX_GRID_DEFAULT_SEED).is_err());
    let z3_err =
        verify_agx_grid_z3_tv(&func, &bad_art, raw_src).expect_err("f32 mutation must fail Z3");
    assert!(z3_err.contains("SAT"), "expected SAT counterexample, got: {z3_err}");
}

#[test]
fn law5_rattle_rt_branching_grid_metal_cli_e2e() {
    let dir = TempDir::new("rt_branch_metal");
    let rt_path = dir.path().join("branch_grid.rt");
    let out_bin = dir.path().join("branch_grid.binarch");
    let rt_src = r#"#![dialect(Rust)]

pub fn grid_axpy_branch(x: &[i32], y: &mut [i32], gid_x: i32, scale: i32, bias: i32) {
    let idx = gid_x;
    let v = x[idx as usize];
    let out = if idx < 16 {
        v.wrapping_mul(scale).wrapping_add(bias)
    } else {
        v.wrapping_add(bias)
    };
    y[idx as usize] = out;
}
"#;
    fs::write(&rt_path, rt_src).expect("write branch_grid.rt");

    let zero_bin = env!("CARGO_BIN_EXE_zero-cli");
    let v_out = Command::new(zero_bin)
        .args(["verify", rt_path.to_str().unwrap(), "--target", "metal", "--tv"])
        .output()
        .expect("run zero verify --target metal --tv");
    let v_stdout = String::from_utf8_lossy(&v_out.stdout);
    let v_stderr = String::from_utf8_lossy(&v_out.stderr);
    assert!(
        v_out.status.success(),
        "verify --target metal failed: stdout={v_stdout} stderr={v_stderr}"
    );
    assert!(
        v_stdout.contains("VERIFIED_AGX_GRID fn=grid_axpy_branch")
            && v_stdout.contains("z3_icf=true")
            && v_stdout.contains("proof_tier=qf_abv")
            && v_stdout.contains("complete=true")
            && v_stdout.contains("branches=1")
            && v_stdout.contains("parity_lanes=64"),
        "unexpected verify stdout: {v_stdout}"
    );

    let c_out = Command::new(zero_bin)
        .args([
            "compile",
            rt_path.to_str().unwrap(),
            "--target",
            "agx",
            "--emit-agx",
            out_bin.to_str().unwrap(),
            "--tv",
        ])
        .output()
        .expect("run zero compile --target agx --tv");
    let c_stdout = String::from_utf8_lossy(&c_out.stdout);
    let c_stderr = String::from_utf8_lossy(&c_out.stderr);
    assert!(
        c_out.status.success(),
        "compile --target agx failed: stdout={c_stdout} stderr={c_stderr}"
    );
    assert!(
        c_stdout.contains("COMPILED_AGX_GRID fn=grid_axpy_branch")
            && c_stdout.contains("z3_icf=true")
            && c_stdout.contains("parity_lanes=64"),
        "unexpected compile stdout: {c_stdout}"
    );
    let bin_bytes = fs::read(&out_bin).expect("read branch_grid.binarch");
    assert!(locate_agx_code(&bin_bytes).is_ok());
}
