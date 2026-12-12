//! Gate `G-ZEN2`: Wave 2 Lane `W2-A` laws for decoupled `LOAD^k -> ALU^k -> STORE^k`
//! (`lcs_emit`) and caller-saved-first GPR planning (`gpr_plan`).

#![forbid(unsafe_code)]

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use std::collections::BTreeSet;

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::{
    CompiledX86, ExecSpec, LoweredFunction, LoweredOp, compile_x86_64_exec, compile_x86_64_object,
    select_function, verify_elf64_object,
};
use zero::fe::{normalize_counted_loops, parse_rust_fn_permissive, parse_rust_module};
use zero::ir::{ArchProfile, ElemTy, MachineOperand, PhysReg, RvsdgModule};
use zero::opt::{VerifiedOptResult, batch_lift_0d_to_1d, prove_and_optimize};
use zero::tcb::verify_all;

const PROF: ArchProfile = ArchProfile::X86_64Avx2;

const TORIN_AREA_CLAMP_LERP_SRC: &str = r#"
pub fn torin_area_clamp_lerp_batch(
    src_a: &[f32],
    src_b: &[f32],
    dst: &mut [f32],
    t: f32,
    min_v: f32,
    max_v: f32,
) {
    let n = dst.len();
    let mut i = 0usize;
    while i < n && i < src_a.len() && i < src_b.len() {
        let a = src_a[i];
        let b = src_b[i];
        let mut v = a + (b - a) * t;
        if v < min_v {
            v = min_v;
        }
        if v > max_v {
            v = max_v;
        }
        dst[i] = v;
        i = i + 1usize;
    }
}
"#;

const SOMA_MEMORY_LAYOUT_ALIGN_SRC: &str = r#"
/// @domain req_bytes: 0..=1099511627776
pub fn soma_memory_layout_align(req_bytes: &[u64; 8], out_span: &mut [u64; 8]) {
    for k in 0..8usize {
        let aligned = (req_bytes[k] + 4095u64) & (!4095u64);
        let high_hole = if aligned > 0xC000_0000u64 {
            0x4000_0000u64
        } else {
            0u64
        };
        out_span[k] = aligned + high_hole;
    }
}
"#;

const TORIN_LEAF_SCALE_BIAS_SRC: &str = r#"
pub fn torin_leaf_scale_bias(src: &[f32], dst: &mut [f32], scale: f32, bias: f32) {
    let n = dst.len();
    let mut i = 0usize;
    while i < n && i < src.len() {
        dst[i] = src[i] * scale + bias;
        i = i + 1usize;
    }
}
"#;

const HEAVY_MULTI_BUF_KERNEL_SRC: &str = r#"
pub fn heavy_multi_buf_mix(
    a: &[u64],
    b: &[u64],
    out: &mut [u64],
    k0: u64,
    k1: u64,
    k2: u64,
) {
    let n = out.len();
    let mut i = 0usize;
    while i < n && i < a.len() && i < b.len() {
        let x0 = a[i] ^ k0;
        let x1 = b[i].wrapping_add(k1);
        let mixed = x0.wrapping_add(x1) ^ k2;
        out[i] = mixed;
        i = i + 1usize;
    }
}
"#;

fn compile_opt_tcb(tag: &str, src: &str) -> (VerifiedOptResult, LoweredFunction, CompiledX86) {
    let mut func = parse_rust_fn_permissive(src).unwrap_or_else(|e| panic!("{tag} parse: {e:?}"));
    normalize_counted_loops(&mut func);
    func.validate()
        .unwrap_or_else(|e| panic!("{tag} validate: {e:?}"));
    let opt = prove_and_optimize(&func, PROF).unwrap_or_else(|e| panic!("{tag} opt: {e:?}"));
    assert_eq!(opt.reg_map.spills, 0, "{tag}: expected 0 spills");
    assert_eq!(opt.reg_map.hot_spills, 0, "{tag}: expected 0 hot spills");
    let lf = select_function(
        &opt.optimized.func,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        PROF,
    )
    .unwrap_or_else(|e| panic!("{tag} select: {e:?}"));
    let obj = compile_x86_64_object(&lf).unwrap_or_else(|e| panic!("{tag} obj: {e:?}"));
    verify_elf64_object(&obj.elf_bytes).unwrap_or_else(|e| panic!("{tag} elf obj: {e:?}"));
    verify_all(
        &RvsdgModule::single(func.clone()),
        &RvsdgModule::single(opt.optimized.func.clone()),
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &obj.witness,
    )
    .unwrap_or_else(|e| panic!("{tag} verify_all: {e:?}"));
    (opt, lf, obj)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Load,
    Alu,
    Store,
}

fn objdump_code_text(tag: &str, obj: &CompiledX86) -> String {
    let path = std::env::temp_dir().join(format!("zero_w2a_obj_{tag}_{}.o", std::process::id()));
    std::fs::write(&path, &obj.elf_bytes).expect("write obj");
    let stop_arg = format!("--stop-address=0x{:x}", obj.code_bytes.len());
    let out = std::process::Command::new("objdump")
        .args(["-d", "-M", "intel", &stop_arg])
        .arg(&path)
        .output()
        .expect("objdump");
    let _ = std::fs::remove_file(&path);
    assert!(out.status.success(), "objdump failed on {tag}");
    let full = String::from_utf8_lossy(&out.stdout).into_owned();
    let mut code_lines = Vec::new();
    for line in full.lines() {
        code_lines.push(line);
        let lower = line.to_ascii_lowercase();
        if let Some((_, insn)) = lower.rsplit_once('\t')
            && insn.trim().starts_with("int3")
        {
            break;
        }
    }
    let text = code_lines.join("\n");
    assert!(!text.contains("(bad)"), "objdump (bad) on {tag}:\n{text}");
    text
}

fn is_lcs_batched_unroll4(lf: &LoweredFunction) -> bool {
    for blk in &lf.blocks {
        let has_step32 = blk.instrs.iter().any(|ins| {
            matches!(
                ins.op,
                LoweredOp::Alu {
                    kind: zero::ir::AluKind::Add,
                    rhs: MachineOperand::Imm(32),
                    elem_ty: ElemTy::U64,
                    ..
                }
            )
        });
        if !has_step32 {
            continue;
        }
        let mut phases = Vec::new();
        let mut loads = 0usize;
        let mut alus = 0usize;
        let mut stores = 0usize;
        for ins in &blk.instrs {
            match ins.op {
                LoweredOp::Load { vec_lanes, .. } if vec_lanes > 1 => {
                    loads += 1;
                    phases.push(Phase::Load);
                }
                LoweredOp::LoadExtend { lanes, .. } if lanes > 1 => {
                    loads += 1;
                    phases.push(Phase::Load);
                }
                LoweredOp::Alu { .. }
                | LoweredOp::Fma { .. }
                | LoweredOp::Unary { .. }
                | LoweredOp::Cmp { .. }
                | LoweredOp::Select { .. }
                | LoweredOp::SimdMulI64Lo32 { .. }
                | LoweredOp::SimdConstMask { .. } => {
                    if ins.class.is_vec() {
                        alus += 1;
                        phases.push(Phase::Alu);
                    }
                }
                LoweredOp::Store { vec_lanes, .. } if vec_lanes > 1 => {
                    stores += 1;
                    phases.push(Phase::Store);
                }
                LoweredOp::StorePack { lanes, .. } if lanes > 1 => {
                    stores += 1;
                    phases.push(Phase::Store);
                }
                _ => {}
            }
        }
        if loads >= 4 && alus >= 4 && stores >= 4 {
            let mut transitions = 0usize;
            for w in phases.windows(2) {
                if w[0] != w[1] {
                    transitions += 1;
                }
            }
            return phases.first() == Some(&Phase::Load)
                && phases.last() == Some(&Phase::Store)
                && transitions == 2;
        }
    }
    false
}

fn count_callee_saved_pushes(disasm: &str) -> usize {
    disasm
        .lines()
        .filter(|line| {
            let lower = line.to_ascii_lowercase();
            let Some((_, insn)) = lower.rsplit_once('\t') else {
                return false;
            };
            let trimmed = insn.trim();
            matches!(
                trimmed,
                s if s.contains("push")
                    && (s.contains("rbx")
                        || s.contains("rbp")
                        || s.contains("r12")
                        || s.contains("r13")
                        || s.contains("r14")
                        || s.contains("r15"))
            )
        })
        .count()
}

fn rand_f32_bounded(seed: &mut u64) -> f32 {
    let raw = (splitmix64(seed) & 0x7FF) as i32 - 1024;
    (raw as f32) * 0.125f32
}

fn verify_clamp_lerp_live_parity(tag: &str, lf: &LoweredFunction) {
    let t_val = 0.375f32;
    let min_val = -4.5f32;
    let max_val = 12.25f32;
    for (seed_init, n) in [
        (0x1111_2222_3333_4444u64, 1usize),
        (0x1111_2222_3333_4444u64, 7usize),
        (0x2222_3333_4444_5555u64, 8usize),
        (0x3333_4444_5555_6666u64, 31usize),
        (0x4444_5555_6666_7777u64, 32usize),
        (0x1111_2222_3333_4444u64, 33usize),
        (0x9E37_79B9_7F4A_7C15u64, 64usize),
        (0xD1B5_4A32_D192_ED03u64, 128usize),
    ] {
        let mut seed = seed_init;
        let a_f: Vec<f32> = (0..n).map(|_| rand_f32_bounded(&mut seed)).collect();
        let b_f: Vec<f32> = (0..n).map(|_| rand_f32_bounded(&mut seed)).collect();
        let a_bytes: Vec<u8> = a_f.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = b_f.iter().flat_map(|v| v.to_le_bytes()).collect();
        let dst_bytes = vec![0u8; n * 4];
        let exe = compile_x86_64_exec(
            lf,
            &ExecSpec {
                buf_inputs: vec![a_bytes, b_bytes, dst_bytes],
                scalar_args: vec![
                    i64::from(t_val.to_bits()),
                    i64::from(min_val.to_bits()),
                    i64::from(max_val.to_bits()),
                ],
                primary_out_buf: Some(2),
                ..ExecSpec::default()
            },
        )
        .unwrap_or_else(|e| panic!("{tag} exec n={n}: {e:?}"));
        let got = run_live_elf_exec(tag, &exe.elf_bytes);
        assert_eq!(got.len(), n * 4, "{tag} n={n} len");
        for (i, ch) in got.chunks_exact(4).enumerate() {
            let live = f32::from_le_bytes(ch.try_into().unwrap());
            let mut v = a_f[i] + (b_f[i] - a_f[i]) * t_val;
            if v < min_val {
                v = min_val;
            }
            if v > max_val {
                v = max_val;
            }
            assert_eq!(
                live.to_bits(),
                v.to_bits(),
                "{tag} n={n} idx={i}: live={live} != ref={v}"
            );
        }
    }
}

#[test]
fn law1_lcs_batching_disjoint_torin_and_alias_knockout() {
    let (opt, disjoint_lf, disjoint_obj) =
        compile_opt_tcb("torin_area_clamp_lerp_batch", TORIN_AREA_CLAMP_LERP_SRC);
    assert!(disjoint_lf.has_theta, "expected theta loop");
    assert_eq!(disjoint_lf.reg_map.spills, 0);
    assert_eq!(disjoint_lf.reg_map.hot_spills, 0);
    assert_eq!(disjoint_lf.reg_map.frame_bytes, 0);

    let disjoint_lcs_used = is_lcs_batched_unroll4(&disjoint_lf);
    assert!(
        disjoint_lcs_used,
        "disjoint torin_area_clamp_lerp_batch must emit LOAD^k -> ALU^k -> STORE^k"
    );
    let dis_ok = objdump_code_text("torin_disjoint", &disjoint_obj);
    assert!(dis_ok.contains("vmovups") && dis_ok.contains("vzeroupper"));
    verify_clamp_lerp_live_parity("torin_disjoint", &disjoint_lf);

    let mut colliding_fn = opt.optimized.func.clone();
    let dst_alias = colliding_fn.bufs[2].alias_group;
    colliding_fn.bufs[0].alias_group = dst_alias;
    let colliding_lf = select_function(
        &colliding_fn,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        PROF,
    )
    .expect("colliding select_function");
    let colliding_obj = compile_x86_64_object(&colliding_lf).expect("colliding obj");
    verify_elf64_object(&colliding_obj.elf_bytes).expect("colliding elf obj");
    verify_all(
        &RvsdgModule::single(colliding_fn.clone()),
        &RvsdgModule::single(colliding_fn),
        &opt.post_fixpoint.witness,
        &zero::ir::RewriteTrace::default(),
        &colliding_obj.witness,
    )
    .expect("colliding verify_all");

    let colliding_lcs_used = is_lcs_batched_unroll4(&colliding_lf);
    assert!(
        !colliding_lcs_used,
        "colliding alias_group must fail closed to interleaved emission"
    );
    assert_ne!(disjoint_lcs_used, colliding_lcs_used);
    verify_clamp_lerp_live_parity("torin_colliding", &colliding_lf);
}

#[test]
fn law3_lcs_ymm_headroom_fail_closed_preserves_parity() {
    let high_ymm_src = r#"
pub fn torin_high_ymm_pressure_map(
    a: &[f32],
    b: &[f32],
    c: &[f32],
    d: &[f32],
    out: &mut [f32],
    k0: f32,
    k1: f32,
    k2: f32,
) {
    let n = out.len();
    let mut i = 0usize;
    while i < n && i < a.len() && i < b.len() && i < c.len() && i < d.len() {
        out[i] = (a[i] * k0 + b[i] * k1) + (c[i] + d[i] * k2);
        i = i + 1usize;
    }
}
"#;
    let (_, high_lf, high_obj) = compile_opt_tcb("torin_high_ymm_pressure_map", high_ymm_src);
    assert!(high_lf.has_theta, "expected theta loop");
    assert_eq!(high_lf.reg_map.spills, 0);
    assert_eq!(high_lf.reg_map.hot_spills, 0);
    let _ = objdump_code_text("torin_high_ymm", &high_obj);
    assert!(
        !is_lcs_batched_unroll4(&high_lf),
        "high YMM pressure (next_free_vec + 4*4 > MAX_SAFE_VEC) must fail closed to interleaved"
    );

    let (k0, k1, k2) = (1.5f32, -0.75f32, 0.25f32);
    let n = 40usize;
    let mut seed = 0x517C_C1B7_2722_0A95u64;
    let mk = |s: &mut u64| -> Vec<f32> { (0..n).map(|_| rand_f32_bounded(s)).collect() };
    let (a, b, c, d) = (mk(&mut seed), mk(&mut seed), mk(&mut seed), mk(&mut seed));
    let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let exe = compile_x86_64_exec(
        &high_lf,
        &ExecSpec {
            buf_inputs: vec![
                to_bytes(&a),
                to_bytes(&b),
                to_bytes(&c),
                to_bytes(&d),
                vec![0u8; n * 4],
            ],
            scalar_args: vec![
                i64::from(k0.to_bits()),
                i64::from(k1.to_bits()),
                i64::from(k2.to_bits()),
            ],
            primary_out_buf: Some(4),
            ..ExecSpec::default()
        },
    )
    .expect("high ymm exec");
    let got = run_live_elf_exec("torin_high_ymm_pressure_map", &exe.elf_bytes);
    assert_eq!(got.len(), n * 4);
    for (i, ch) in got.chunks_exact(4).enumerate() {
        let live = f32::from_le_bytes(ch.try_into().unwrap());
        let expected = (a[i] * k0 + b[i] * k1) + (c[i] + d[i] * k2);
        assert_eq!(live.to_bits(), expected.to_bits(), "high ymm parity i={i}");
    }
}

#[test]
fn law2_gpr_leaf_zero_callee_saved_pushes_and_heavy_knockout() {
    let (_, soma_lf, soma_obj) =
        compile_opt_tcb("soma_memory_layout_align", SOMA_MEMORY_LAYOUT_ALIGN_SRC);
    let soma_dis = objdump_code_text("soma_opt", &soma_obj);
    let soma_pushes = count_callee_saved_pushes(&soma_dis);
    assert_eq!(
        soma_pushes, 0,
        "soma_memory_layout_align must emit 0 callee-saved pushes:\n{soma_dis}"
    );
    assert!(soma_lf.reg_map.callee_saved.is_empty());

    let leaf_scalar_src = r#"
pub fn soma_leaf_align_scalar(req_bytes: u64) -> u64 {
    let aligned = (req_bytes + 4095u64) & (!4095u64);
    if aligned > 0xC000_0000u64 {
        aligned + 0x4000_0000u64
    } else {
        aligned
    }
}
"#;
    let leaf_scalar_fn =
        parse_rust_fn_permissive(leaf_scalar_src).expect("parse soma_leaf_align_scalar");
    leaf_scalar_fn.validate().expect("validate leaf_scalar");
    let leaf_scalar_opt =
        prove_and_optimize(&leaf_scalar_fn, PROF).expect("opt soma_leaf_align_scalar");
    let leaf_direct_lf = select_function(
        &leaf_scalar_opt.optimized.func,
        Some(&leaf_scalar_opt.post_fixpoint.witness),
        None,
        PROF,
    )
    .expect("leaf direct select_function");
    let leaf_direct_obj = compile_x86_64_object(&leaf_direct_lf).expect("leaf direct obj");
    verify_elf64_object(&leaf_direct_obj.elf_bytes).expect("leaf direct elf");
    let m_leaf_direct = RvsdgModule::single(leaf_scalar_opt.optimized.func.clone());
    verify_all(
        &m_leaf_direct,
        &m_leaf_direct,
        &leaf_scalar_opt.post_fixpoint.witness,
        &zero::ir::RewriteTrace::default(),
        &leaf_direct_obj.witness,
    )
    .expect("leaf direct verify_all");
    let leaf_direct_dis = objdump_code_text("leaf_direct", &leaf_direct_obj);
    assert_eq!(
        count_callee_saved_pushes(&leaf_direct_dis),
        0,
        "leaf direct default_reg_map must emit 0 callee-saved pushes:\n{leaf_direct_dis}"
    );
    assert!(leaf_direct_lf.reg_map.callee_saved.is_empty());

    let (_, leaf_torin_lf, leaf_torin_obj) =
        compile_opt_tcb("torin_leaf_scale_bias", TORIN_LEAF_SCALE_BIAS_SRC);
    let leaf_torin_dis = objdump_code_text("torin_leaf", &leaf_torin_obj);
    let leaf_torin_pushes = count_callee_saved_pushes(&leaf_torin_dis);
    assert_eq!(
        leaf_torin_pushes, 0,
        "torin_leaf_scale_bias must emit 0 callee-saved pushes:\n{leaf_torin_dis}"
    );
    assert!(leaf_torin_lf.reg_map.callee_saved.is_empty());

    for seed_init in [0x243F_6A88_85A3_08D3u64, 0x1319_8A2E_0370_7344u64] {
        let mut seed = seed_init;
        let reqs: [u64; 8] = core::array::from_fn(|_| splitmix64(&mut seed) % 1_099_511_627_776);
        let req_bytes: Vec<u8> = reqs.iter().flat_map(|v| v.to_le_bytes()).collect();
        let out_bytes = vec![0u8; 64];
        let exe = compile_x86_64_exec(
            &soma_lf,
            &ExecSpec {
                buf_inputs: vec![req_bytes, out_bytes],
                scalar_args: Vec::new(),
                primary_out_buf: Some(1),
                ..ExecSpec::default()
            },
        )
        .expect("soma exec");
        let got = run_live_elf_exec("soma_memory_layout_align", &exe.elf_bytes);
        assert_eq!(got.len(), 64);
        for (k, ch) in got.chunks_exact(8).enumerate() {
            let live = u64::from_le_bytes(ch.try_into().unwrap());
            let aligned = (reqs[k] + 4095u64) & (!4095u64);
            let high_hole = if aligned > 0xC000_0000u64 {
                0x4000_0000u64
            } else {
                0u64
            };
            assert_eq!(live, aligned + high_hole, "soma parity k={k}");
        }
    }

    let (_, heavy_lf, heavy_obj) =
        compile_opt_tcb("heavy_multi_buf_mix", HEAVY_MULTI_BUF_KERNEL_SRC);
    let heavy_dis = objdump_code_text("heavy_multi_buf", &heavy_obj);
    let heavy_pushes = count_callee_saved_pushes(&heavy_dis);
    assert!(
        heavy_pushes > 0 && !heavy_lf.reg_map.callee_saved.is_empty(),
        "heavy >8-GPR kernel must push callee-saved GPRs:\n{heavy_dis}"
    );
    assert_ne!(soma_pushes, heavy_pushes);
    assert_ne!(leaf_torin_pushes, heavy_pushes);

    let mut seed = 0xDEAD_BEEF_CAFE_BABEu64;
    let n = 16usize;
    let a: Vec<u64> = (0..n).map(|_| splitmix64(&mut seed)).collect();
    let b: Vec<u64> = (0..n).map(|_| splitmix64(&mut seed)).collect();
    let to_bytes = |v: &[u64]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let (k0, k1, k2) = (
        0x1111_2222_3333_4444u64,
        0x5555_6666_7777_8888u64,
        0x9999_AAAA_BBBB_CCCCu64,
    );
    let exe = compile_x86_64_exec(
        &heavy_lf,
        &ExecSpec {
            buf_inputs: vec![to_bytes(&a), to_bytes(&b), vec![0u8; n * 8]],
            scalar_args: vec![k0 as i64, k1 as i64, k2 as i64],
            primary_out_buf: Some(2),
            ..ExecSpec::default()
        },
    )
    .expect("heavy exec");
    let got = run_live_elf_exec("heavy_multi_buf_mix", &exe.elf_bytes);
    assert_eq!(got.len(), n * 8);
    for (i, ch) in got.chunks_exact(8).enumerate() {
        let live = u64::from_le_bytes(ch.try_into().unwrap());
        let x0 = a[i] ^ k0;
        let x1 = b[i].wrapping_add(k1);
        let expected = x0.wrapping_add(x1) ^ k2;
        assert_eq!(live, expected, "heavy parity i={i}");
    }
}

fn is_batch_0d1d_lcs_rotated(lf: &LoweredFunction) -> bool {
    for blk in &lf.blocks {
        let has_main_step = blk.instrs.iter().any(|ins| {
            matches!(
                ins.op,
                LoweredOp::Alu {
                    kind: zero::ir::AluKind::Add,
                    rhs: MachineOperand::Imm(step),
                    elem_ty: ElemTy::U64,
                    ..
                } if step >= 8
            )
        });
        if !has_main_step {
            continue;
        }
        let mut phases = Vec::new();
        let mut load_dsts: Vec<PhysReg> = Vec::new();
        let mut mem_alu_dsts: Vec<PhysReg> = Vec::new();
        let mut alus = 0usize;
        let mut stores = 0usize;
        for ins in &blk.instrs {
            match ins.op {
                LoweredOp::Load { dst, vec_lanes, .. } if vec_lanes > 1 => {
                    load_dsts.push(dst);
                    phases.push(Phase::Load);
                }
                LoweredOp::LoadExtend { dst, lanes, .. } if lanes > 1 => {
                    load_dsts.push(dst);
                    phases.push(Phase::Load);
                }
                LoweredOp::Alu {
                    dst,
                    rhs: MachineOperand::Mem { .. },
                    ..
                } if ins.class.is_vec() => {
                    mem_alu_dsts.push(dst);
                    alus += 1;
                    phases.push(Phase::Alu);
                }
                LoweredOp::Alu { .. }
                | LoweredOp::Fma { .. }
                | LoweredOp::Unary { .. }
                | LoweredOp::Cmp { .. }
                | LoweredOp::Select { .. }
                | LoweredOp::Cast { .. }
                | LoweredOp::Shuffle { .. }
                | LoweredOp::SimdMulI64Lo32 { .. }
                | LoweredOp::SimdConstMask { .. } => {
                    if ins.class.is_vec() {
                        alus += 1;
                        phases.push(Phase::Alu);
                    }
                }
                LoweredOp::Store { vec_lanes, .. } if vec_lanes > 1 => {
                    stores += 1;
                    phases.push(Phase::Store);
                }
                LoweredOp::StorePack { lanes, .. } if lanes > 1 => {
                    stores += 1;
                    phases.push(Phase::Store);
                }
                _ => {}
            }
        }
        if stores >= 2 && alus >= 2 && (load_dsts.len() >= 2 || mem_alu_dsts.len() >= 2) {
            let mut transitions = 0usize;
            for w in phases.windows(2) {
                if w[0] != w[1] {
                    transitions += 1;
                }
            }
            if !load_dsts.is_empty() {
                let distinct_dsts: BTreeSet<u8> = load_dsts.iter().map(|r| r.index).collect();
                return phases.first() == Some(&Phase::Load)
                    && phases.last() == Some(&Phase::Store)
                    && transitions == 2
                    && distinct_dsts.len() == load_dsts.len();
            }
            let distinct_dsts: BTreeSet<u8> = mem_alu_dsts.iter().map(|r| r.index).collect();
            return phases.first() == Some(&Phase::Alu)
                && phases.last() == Some(&Phase::Store)
                && transitions == 1
                && distinct_dsts.len() == mem_alu_dsts.len();
        }
    }
    false
}

fn verify_soma_batch_live_parity(tag: &str, lf: &LoweredFunction, counts: &[usize]) {
    for &n_batches in counts {
        let elems = n_batches.max(1) * 8;
        let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ (n_batches as u64);
        let reqs: Vec<u64> = (0..elems)
            .map(|_| splitmix64(&mut seed) % 1_099_511_627_776)
            .collect();
        let req_bytes: Vec<u8> = reqs.iter().flat_map(|v| v.to_le_bytes()).collect();
        let sentinel = 0xA5A5_5A5A_1234_5678u64;
        let out_bytes: Vec<u8> = (0..elems).flat_map(|_| sentinel.to_le_bytes()).collect();
        let exe = compile_x86_64_exec(
            lf,
            &ExecSpec {
                buf_inputs: vec![req_bytes, out_bytes],
                scalar_args: vec![n_batches as i64],
                primary_out_buf: Some(1),
                ..ExecSpec::default()
            },
        )
        .unwrap_or_else(|e| panic!("{tag} exec n_batches={n_batches}: {e:?}"));
        let got = run_live_elf_exec(tag, &exe.elf_bytes);
        assert_eq!(got.len(), elems * 8, "{tag} len n_batches={n_batches}");
        for (k, ch) in got.chunks_exact(8).enumerate() {
            let live = u64::from_le_bytes(ch.try_into().unwrap());
            let expected = if n_batches == 0 {
                sentinel
            } else {
                let aligned = (reqs[k] + 4095u64) & (!4095u64);
                let high_hole = if aligned > 0xC000_0000u64 {
                    0x4000_0000u64
                } else {
                    0u64
                };
                aligned + high_hole
            };
            assert_eq!(live, expected, "{tag} parity n_batches={n_batches} k={k}");
        }
    }
}

#[test]
fn law4_batch_0d1d_lcs_disjoint_soma_and_alias_knockout() {
    let module =
        parse_rust_module(SOMA_MEMORY_LAYOUT_ALIGN_SRC).expect("parse soma_memory_layout_align");
    let unbatched = module.functions[0].clone();
    unbatched.validate().expect("validate unbatched soma");
    let unbatched_opt = prove_and_optimize(&unbatched, PROF).expect("opt unbatched soma");
    let lifted = batch_lift_0d_to_1d(&unbatched_opt.optimized.func).expect("batch_lift soma");
    lifted.validate().expect("validate lifted soma");

    let opt = prove_and_optimize(&lifted, PROF).expect("opt lifted soma");
    assert_eq!(opt.reg_map.spills, 0, "expected 0 opt spills");
    assert_eq!(opt.reg_map.hot_spills, 0, "expected 0 opt hot spills");
    let disjoint_lf = select_function(
        &opt.optimized.func,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        PROF,
    )
    .expect("select disjoint soma_batch");
    let disjoint_obj = compile_x86_64_object(&disjoint_lf).expect("obj disjoint soma_batch");
    verify_elf64_object(&disjoint_obj.elf_bytes).expect("elf disjoint soma_batch");
    verify_all(
        &RvsdgModule::single(lifted),
        &RvsdgModule::single(opt.optimized.func.clone()),
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &disjoint_obj.witness,
    )
    .expect("verify_all disjoint soma_batch");

    assert!(disjoint_lf.has_theta, "expected theta loop");
    assert_eq!(disjoint_lf.reg_map.spills, 0);
    assert_eq!(disjoint_lf.reg_map.hot_spills, 0);
    assert_eq!(disjoint_lf.reg_map.frame_bytes, 0);
    assert!(
        disjoint_lf.reg_map.callee_saved.is_empty(),
        "batch soma must emit 0 callee-saved regs"
    );
    let disjoint_dis = objdump_code_text("soma_batch_disjoint", &disjoint_obj);
    assert_eq!(
        count_callee_saved_pushes(&disjoint_dis),
        0,
        "batch soma must emit 0 callee-saved pushes:\n{disjoint_dis}"
    );
    assert!(
        disjoint_obj.direct_insns < 85,
        "expected soma_batch direct_insns < 85, got {}:\n{disjoint_dis}",
        disjoint_obj.direct_insns
    );
    let disjoint_lcs = is_batch_0d1d_lcs_rotated(&disjoint_lf);
    assert!(
        disjoint_lcs,
        "disjoint batch soma must emit LOAD^k -> ALU^k -> STORE^k with rotated ymm regs"
    );
    verify_soma_batch_live_parity(
        "soma_batch_disjoint",
        &disjoint_lf,
        &[0, 1, 2, 3, 7, 8, 16, 33],
    );

    let mut colliding_fn = opt.optimized.func.clone();
    let out_alias = colliding_fn.bufs[1].alias_group;
    colliding_fn.bufs[0].alias_group = out_alias;
    let colliding_lf = select_function(
        &colliding_fn,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        PROF,
    )
    .expect("select colliding soma_batch");
    let colliding_obj = compile_x86_64_object(&colliding_lf).expect("obj colliding soma_batch");
    verify_elf64_object(&colliding_obj.elf_bytes).expect("elf colliding soma_batch");
    verify_all(
        &RvsdgModule::single(colliding_fn.clone()),
        &RvsdgModule::single(colliding_fn),
        &opt.post_fixpoint.witness,
        &zero::ir::RewriteTrace::default(),
        &colliding_obj.witness,
    )
    .expect("verify_all colliding soma_batch");

    let colliding_lcs = is_batch_0d1d_lcs_rotated(&colliding_lf);
    assert!(
        !colliding_lcs,
        "colliding alias_group must fail closed to interleaved emission"
    );
    assert_ne!(disjoint_lcs, colliding_lcs);
    verify_soma_batch_live_parity("soma_batch_colliding", &colliding_lf, &[1, 3, 8, 16]);
}
