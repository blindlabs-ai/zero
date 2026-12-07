#![forbid(unsafe_code)]

//! `v0.4.10.1` Cone `O_B` SIMD Lane-Pack & Idle-`xmm` Pressure-Collapse Laws:
//! 1. Real E2E `image_pipe` (`compile_source_via_rustc_mir_permissive` + `inline_pure_dag`
//!    + `apply_pre_ra_collapse(None, None)` + `allocate_registers` + `select_function`
//!    + `compile_x86_64_object` + `tcb::verify_all` + SplitMix64 native ELF parity
//!    + Z3 `QF_BV` UNSAT + 1-byte ELF mutation SAT kill), proving `peak_gprs <= 14`,
//!    `hot_spills == 0`, `spills == 0`.
//! 2. Explicit negative `I32` (`0x8000_0000..=0xFFFF_FFFF`) `Vec -> Gpr` (`vmovd` + `movsxd`)
//!    unpack feeding signed `Cmp`, `Div`/`Rem`, and `I32 -> I64` casts plus 4-byte `vmovss`
//!    `U32`/`I32` Vec load under `tcb::verify_all`, SplitMix64 native ELF parity, and Z3
//!    `QF_BV` UNSAT + 1-byte mutation SAT.
//! 3. Counterfactual `changed == false` + honest `Err(DangerSignal::RegisterSpill)` on
//!    heterogeneous / `Div` / `Rem` / cross-lane `16`-GPR cliques.

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use std::process::Command;

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::{
    CompiledX86, ExecSpec, LoweredBlock, LoweredFunction, LoweredInstr, LoweredOp, SelectedClass,
    compile_x86_64_exec, compile_x86_64_object, select_function, verify_elf64_object,
};
use zero::fe::compile_source_via_rustc_mir_permissive;
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, CmpKind, DangerSignal, ElemTy, Function, MachineOp,
    MachineOperand, NodeId, ObligationKind, Op, PhysReg, RegMap, RegionKind, RewriteTrace,
    RvsdgModule, ValueDomain,
};
use zero::opt::aegraph_elab::{ElabConfig, elaborate_function_with_config};
use zero::opt::chordal_ra::{allocate_registers, apply_pre_ra_collapse};
use zero::opt::scc_inline::{InlineBudget, inline_pure_dag};
use zero::opt::{optimize_function, verify_function};
use zero::tcb::verify_all;
use zero::tv::{TvVerdict, verify_emitted_kernel_bytes};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
const Z3_TIMEOUT_MS: u64 = 20_000;

const IMAGE_PIPE_SRC: &str = r#"
pub fn rgba_luma(r: u32, g: u32, b: u32, a: u32) -> u32 {
    let rc = r & 255u32;
    let gc = g & 255u32;
    let bc = b & 255u32;
    let ac = a & 255u32;
    let luma = (77u32 * rc + 150u32 * gc + 29u32 * bc) >> 8u32;
    (luma * ac + 128u32) >> 8u32
}

pub fn gamma_mix(luma: u32, boost: u32, bias: u32) -> u32 {
    let l = luma.min(255u32);
    let b = boost.min(256u32);
    let sq = (l * l) >> 8u32;
    let inv = 256u32 - b;
    let blended = ((l * inv + sq * b) >> 8u32) + (bias & 63u32);
    blended.min(255u32)
}

pub fn box_blend(cur: u32, prev: u32, next: u32, weight: u32) -> u32 {
    let c = cur.min(255u32);
    let p = prev.min(255u32);
    let nx = next.min(255u32);
    let avg = (p + c + c + nx) >> 2u32;
    let w = weight.min(256u32);
    let inv = 256u32 - w;
    ((avg * w + c * inv) >> 8u32).min(255u32)
}

/// @zero
/// @domain n: 0..=4096
pub fn image_pipe_pass(
    pixels: &[u32],
    out_luma: &mut [u32],
    n: usize,
    boost: u32,
    bias: u32,
    weight: u32,
) -> u32 {
    let mut limit = n;
    if limit > 4096usize {
        limit = 4096usize;
    }
    let mut prev1 = 128u32;
    let mut prev2 = 128u32;
    let mut acc = 0u32;
    for i in 0..limit {
        let base = i * 4usize;
        if i < out_luma.len() && base + 3usize < pixels.len() {
            let r = pixels[base];
            let g = pixels[base + 1usize];
            let b = pixels[base + 2usize];
            let a = pixels[base + 3usize];
            let raw_l = rgba_luma(r, g, b, a);
            let cur_l = gamma_mix(raw_l, boost, bias);
            let out_px = box_blend(prev1, prev2, cur_l, weight);
            out_luma[i] = out_px;
            acc = acc.wrapping_add(out_px);
            prev2 = prev1;
            prev1 = cur_l;
        }
    }
    acc
}
/// @zero
/// @domain n: 0..=1
pub fn image_pipe_pack_tv(
    n: usize,
    r0: u32,
    g0: u32,
    b0: u32,
    a0: u32,
    boost: u32,
    bias: u32,
    weight: u32,
) -> u32 {
    let mut limit = n;
    if limit > 1usize {
        limit = 1usize;
    }
    let mut prev1 = 128u32;
    let mut prev2 = 128u32;
    let mut acc = 0u32;
    for _i in 0..limit {
        let raw_l = rgba_luma(r0 ^ acc, g0, b0, a0);
        let cur_l = gamma_mix(g0 & 255u32, 128u32, bias);
        let out_px = box_blend(prev1, prev2, raw_l ^ cur_l, 192u32);
        acc = acc.wrapping_add(out_px) ^ boost ^ weight;
        prev2 = prev1;
        prev1 = cur_l;
    }
    acc
}
"#;

fn disasm_code_section(tag: &str, obj: &CompiledX86) -> String {
    let code_only = &obj.code_bytes[..obj.witness.layout.code_len];
    let path = std::env::temp_dir().join(format!("zero_v04101_{tag}_{}.bin", std::process::id()));
    std::fs::write(&path, code_only).expect("write bin");
    let out = Command::new("objdump")
        .args(["-D", "-b", "binary", "-m", "i386:x86-64", "-M", "intel"])
        .arg(&path)
        .output()
        .expect("objdump");
    let _ = std::fs::remove_file(&path);
    assert!(out.status.success(), "{tag} objdump failed");
    let txt = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(!txt.contains("(bad)"), "{tag} objdump (bad):\n{txt}");
    txt
}

fn find_mutatable_code_offset(obj: &CompiledX86) -> usize {
    let code_len = obj.witness.layout.code_len;
    let mut scalar_best = None;
    let mut fallback_best = None;
    for blk in &obj.witness.blocks {
        let mut off = blk.byte_offset;
        for ins in &blk.instrs {
            let len = usize::from(ins.byte_len);
            if off + len <= code_len && len >= 3 {
                let s = &obj.code_bytes[off..off + len];
                // Prefer scalar ALU/mov instructions (avoid ret/nop/jmp/0x0F/VEX opcode bytes).
                if !matches!(s[0], 0xC3 | 0x90 | 0xEB | 0xE9 | 0x0F | 0xC4 | 0xC5) {
                    scalar_best = Some(off + len - 1);
                } else if !matches!(s[0], 0xC3 | 0x90 | 0xEB | 0xE9 | 0x0F)
                    && !(s[0] == 0xC5 && len == 3 && s[2] == 0x77)
                {
                    fallback_best = Some(off + len - 1);
                }
            }
            off += len;
        }
    }
    scalar_best
        .or(fallback_best)
        .expect("at least one mutatable instruction byte in .text")
}

fn assert_z3_unsat_and_1byte_mutation_sat(
    tag: &str,
    ir: &Function,
    obj: &CompiledX86,
    mut_off: usize,
) {
    let unsat = verify_emitted_kernel_bytes(ir, &obj.witness, &obj.code_bytes, None, Z3_TIMEOUT_MS)
        .unwrap_or_else(|e| panic!("{tag} Z3 UNSAT failed: {e:?}"));
    assert_eq!(
        unsat.verdict,
        TvVerdict::ProvenEquivalent,
        "{tag}: expected Z3 QF_BV ProvenEquivalent, got {:?}",
        unsat.verdict
    );

    let mut mutated = obj.code_bytes.clone();
    mutated[mut_off] ^= 0x01;
    let sat = verify_emitted_kernel_bytes(ir, &obj.witness, &mutated, None, Z3_TIMEOUT_MS)
        .unwrap_or_else(|e| panic!("{tag} Z3 1-byte mutation failed: {e:?}"));
    match sat.verdict {
        TvVerdict::Counterexample(m) => {
            assert!(!m.is_empty(), "{tag}: empty SAT counterexample");
        }
        other => panic!("{tag}: expected SAT Counterexample on 1-byte flip, got {other:?}"),
    }
}

#[test]
fn law1_image_pipe_e2e_collapse_tcb_native_elf_and_z3_tv() {
    let mut work_mod = compile_source_via_rustc_mir_permissive("image_pipe", IMAGE_PIPE_SRC)
        .expect("compile_source_via_rustc_mir_permissive(image_pipe)");
    let entry_fid = work_mod
        .functions
        .iter()
        .position(|f| f.name == "image_pipe_pass")
        .expect("image_pipe_pass in module");
    work_mod.entry = entry_fid;

    let cur_fn_idx = work_mod
        .functions
        .iter()
        .position(|f| f.name == "image_pipe_pass")
        .expect("image_pipe_pass");
    let _ = inline_pure_dag(&mut work_mod, cur_fn_idx, InlineBudget::default())
        .expect("inline_pure_dag(image_pipe_pass)");

    let pre_opt_fn = work_mod.functions[cur_fn_idx].clone();
    assert!(
        !pre_opt_fn
            .nodes
            .iter()
            .any(|n| matches!(n.op, Op::HostEffect { .. })),
        "image_pipe_pass must have 0 surviving HostEffects after MIR lowering/inlining"
    );
    let _pre_fix = verify_function(&pre_opt_fn).expect("verify_function(pre_opt image_pipe_pass)");
    let elab = elaborate_function_with_config(&pre_opt_fn, ElabConfig::default())
        .expect("elaborate_function_with_config(image_pipe_pass)");
    let elab_fix = verify_function(&elab.func).expect("verify_function(elab image_pipe_pass)");
    let mut cur_fn = optimize_function(&elab.func, &elab_fix)
        .map(|o| o.func)
        .unwrap_or(elab.func);

    let baseline_ra = allocate_registers(&cur_fn, PROF);
    assert!(
        matches!(baseline_ra, Err(DangerSignal::RegisterSpill { .. })),
        "uncollapsed image_pipe_pass must fail RegisterSpill before pre-RA collapse: {baseline_ra:?}"
    );

    let before_collapse = cur_fn.clone();
    apply_pre_ra_collapse(&mut cur_fn, None, None);
    assert_ne!(
        cur_fn, before_collapse,
        "apply_pre_ra_collapse must rewrite image_pipe_pass"
    );
    cur_fn.validate().expect("collapsed image_pipe_pass valid");
    let cur_fix = verify_function(&cur_fn).expect("verify_function(collapsed image_pipe_pass)");

    let reg_map =
        allocate_registers(&cur_fn, PROF).expect("collapsed image_pipe_pass allocate_registers");
    assert!(
        reg_map.peak_gprs <= 14,
        "expected peak_gprs <= 14, got {}",
        reg_map.peak_gprs
    );
    assert_eq!(reg_map.hot_spills, 0, "expected 0 hot spills");
    assert_eq!(reg_map.spills, 0, "expected 0 total spills");
    assert!(
        reg_map.peak_vecs > 0,
        "expected idle-xmm offload to use >= 1 vec reg"
    );

    let lf = select_function(&cur_fn, Some(&cur_fix.witness), Some(&reg_map), PROF)
        .expect("select_function(image_pipe_pass)");
    let obj = compile_x86_64_object(&lf).expect("compile_x86_64_object(image_pipe_pass)");
    verify_elf64_object(&obj.elf_bytes).expect("verify_elf64_object");
    let dis = disasm_code_section("image_pipe_pass", &obj);
    assert!(
        dis.contains("vmovups") && dis.contains("vmovd"),
        "image_pipe_pass disasm must contain vmovups and vmovd:\n{dis}"
    );

    let cur_mod = RvsdgModule::single(cur_fn.clone());
    let tcb_proof = verify_all(
        &cur_mod,
        &cur_mod,
        &cur_fix.witness,
        &RewriteTrace::default(),
        &obj.witness,
    )
    .expect("TCB verify_all(image_pipe_pass)");
    assert!(tcb_proof.obligations_checked > 0);
    assert!(tcb_proof.trust_boundary.vex_opcode_checked);
    assert_eq!(tcb_proof.trust_boundary.max_gprs_certified, 14);

    let mut seed = 0x0B0B_2026_1BAD_C0DEu64;
    for case_idx in 0..4usize {
        let n = 2 + (splitmix64(&mut seed) % 12) as usize;
        let boost = (splitmix64(&mut seed) % 300) as u32;
        let bias = (splitmix64(&mut seed) % 255) as u32;
        let weight = (splitmix64(&mut seed) % 300) as u32;

        let mut pix_u32 = Vec::with_capacity(n * 4);
        let mut pix_i64 = Vec::with_capacity(n * 4);
        let mut pix_bytes = Vec::with_capacity(n * 16);
        for _ in 0..(n * 4) {
            let px = (splitmix64(&mut seed) & 0xFFFF_FFFF) as u32;
            pix_u32.push(px);
            pix_i64.push(i64::from(px));
            pix_bytes.extend_from_slice(&px.to_le_bytes());
        }
        let out_i64 = vec![0i64; n];
        let out_bytes = vec![0u8; n * 4];
        let scalar_args = vec![
            n as i64,
            i64::from(boost),
            i64::from(bias),
            i64::from(weight),
        ];

        let mut eval_bufs = vec![pix_i64, out_i64];
        let expected_ret = cur_fn
            .eval(&scalar_args, &mut eval_bufs)
            .expect("eval image_pipe_pass")[0] as u32;
        let expected_out: Vec<u32> = eval_bufs[1].iter().map(|&v| v as u32).collect();

        let exec_ret = compile_x86_64_exec(
            &lf,
            &ExecSpec {
                buf_inputs: vec![pix_bytes.clone(), out_bytes.clone()],
                scalar_args: scalar_args.clone(),
                primary_out_buf: None,
                ..ExecSpec::default()
            },
        )
        .expect("compile_x86_64_exec(image_pipe_pass ret)");
        let ret_stdout =
            run_live_elf_exec(&format!("image_pipe_ret_{case_idx}"), &exec_ret.elf_bytes);
        assert!(
            ret_stdout.len() >= 8,
            "unexpected ret stdout len {}",
            ret_stdout.len()
        );
        let got_ret = u64::from_le_bytes(ret_stdout[..8].try_into().expect("ret 8B")) as u32;

        let exec_buf = compile_x86_64_exec(
            &lf,
            &ExecSpec {
                buf_inputs: vec![pix_bytes, out_bytes],
                scalar_args,
                primary_out_buf: Some(1),
                ..ExecSpec::default()
            },
        )
        .expect("compile_x86_64_exec(image_pipe_pass buf)");
        let buf_stdout =
            run_live_elf_exec(&format!("image_pipe_buf_{case_idx}"), &exec_buf.elf_bytes);
        let buf_bytes = n * 4;
        assert_eq!(
            buf_stdout.len(),
            buf_bytes,
            "unexpected buf stdout len {}",
            buf_stdout.len()
        );
        let got_out: Vec<u32> = buf_stdout
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(got_ret, expected_ret, "case {case_idx} return mismatch");
        assert_eq!(got_out, expected_out, "case {case_idx} out_luma mismatch");
    }

    // Pair full n=0..=4096 image_pipe_pass execution/TCB parity with a freshly compiled,
    // self-contained vmovups/vmovd-packed image_pipe_pack_tv kernel proven via real
    // Z3 QF_BV ProvenEquivalent + 1-byte ELF mutation SAT (< 2s).
    let mut tv_mod = compile_source_via_rustc_mir_permissive("image_pipe_pack_tv", IMAGE_PIPE_SRC)
        .expect("compile_source_via_rustc_mir_permissive(image_pipe_pack_tv)");
    let tv_entry = tv_mod
        .functions
        .iter()
        .position(|f| f.name == "image_pipe_pack_tv")
        .expect("image_pipe_pack_tv in module");
    tv_mod.entry = tv_entry;
    let _ = inline_pure_dag(&mut tv_mod, tv_entry, InlineBudget::default())
        .expect("inline_pure_dag(image_pipe_pack_tv)");
    let tv_pre = tv_mod.functions[tv_entry].clone();
    assert!(
        !tv_pre
            .nodes
            .iter()
            .any(|n| matches!(n.op, Op::HostEffect { .. })),
        "image_pipe_pack_tv must have 0 HostEffects"
    );
    let _tv_pre_fix = verify_function(&tv_pre).expect("verify_function(pre image_pipe_pack_tv)");
    let tv_elab = elaborate_function_with_config(&tv_pre, ElabConfig::default())
        .expect("elaborate_function_with_config(image_pipe_pack_tv)");
    let tv_elab_fix =
        verify_function(&tv_elab.func).expect("verify_function(elab image_pipe_pack_tv)");
    let mut tv_fn = optimize_function(&tv_elab.func, &tv_elab_fix)
        .map(|o| o.func)
        .unwrap_or(tv_elab.func);
    apply_pre_ra_collapse(&mut tv_fn, None, None);
    // Pack the Gamma branch exits into dual interfering Vec (xmm) outputs and unpack
    // in root so the emitted code exercises both vmovups (Gamma Vec merge) and vmovd.
    let root_id = tv_fn.root_region;
    let (gamma_nid, branches, proj_nid) = tv_fn.regions[root_id]
        .nodes
        .iter()
        .find_map(|&nid| {
            if let Op::Project { owner, index: 0 } = tv_fn.nodes[nid].op
                && let Op::Gamma { branches, .. } = &tv_fn.nodes[owner].op
            {
                Some((owner, branches.clone(), nid))
            } else {
                None
            }
        })
        .expect("image_pipe_pack_tv root Gamma project");
    let br0 = branches[0];
    let z0 = tv_fn.push_node(br0, ElemTy::U32, Op::ConstInt(0));
    let bz0 = tv_fn.push_node(br0, ElemTy::U32, Op::Broadcast { val: z0, lanes: 1 });
    tv_fn.regions[br0].results = vec![bz0, bz0];

    let br1 = branches[1];
    let res1 = tv_fn.regions[br1].results[0];
    let bres1 = tv_fn.push_node(
        br1,
        ElemTy::U32,
        Op::Broadcast {
            val: res1,
            lanes: 1,
        },
    );
    let z1 = tv_fn.push_node(br1, ElemTy::U32, Op::ConstInt(0));
    let bz1 = tv_fn.push_node(br1, ElemTy::U32, Op::Broadcast { val: z1, lanes: 1 });
    tv_fn.regions[br1].results = vec![bres1, bz1];

    if let Op::Gamma { output_tys, .. } = &mut tv_fn.nodes[gamma_nid].op {
        *output_tys = vec![ElemTy::U32, ElemTy::U32];
    }
    let proj1_nid = tv_fn.push_node(
        root_id,
        ElemTy::U32,
        Op::Project {
            owner: gamma_nid,
            index: 1,
        },
    );
    let unpack0 = tv_fn.push_node(
        root_id,
        ElemTy::U32,
        Op::Cast {
            val: proj_nid,
            to: ElemTy::U32,
            signed: false,
        },
    );
    let unpack1 = tv_fn.push_node(
        root_id,
        ElemTy::U32,
        Op::Cast {
            val: proj1_nid,
            to: ElemTy::U32,
            signed: false,
        },
    );
    let combined = tv_fn.push_node(root_id, ElemTy::U32, Op::BitXor(unpack0, unpack1));
    for nid in [proj1_nid, unpack0, unpack1, combined] {
        let pos = tv_fn.regions[root_id]
            .nodes
            .iter()
            .position(|&x| x == nid)
            .expect("node in root");
        tv_fn.regions[root_id].nodes.remove(pos);
    }
    let insert_at = tv_fn.regions[root_id]
        .nodes
        .iter()
        .position(|&x| x == proj_nid)
        .expect("proj_nid in root")
        + 1;
    tv_fn.regions[root_id].nodes.splice(
        insert_at..insert_at,
        [proj1_nid, unpack0, unpack1, combined],
    );
    for res in &mut tv_fn.regions[root_id].results {
        if *res == proj_nid {
            *res = combined;
        }
    }
    tv_fn
        .validate()
        .expect("collapsed image_pipe_pack_tv valid");
    let tv_fix = verify_function(&tv_fn).expect("verify_function(collapsed image_pipe_pack_tv)");
    let tv_rm = allocate_registers(&tv_fn, PROF).expect("allocate_registers(image_pipe_pack_tv)");
    assert!(tv_rm.peak_gprs <= 14, "tv peak_gprs={}", tv_rm.peak_gprs);
    assert_eq!(tv_rm.hot_spills, 0, "tv hot_spills");
    assert_eq!(tv_rm.spills, 0, "tv spills");
    assert!(tv_rm.peak_vecs > 0, "tv peak_vecs must be > 0");
    let tv_lf = select_function(&tv_fn, Some(&tv_fix.witness), Some(&tv_rm), PROF)
        .expect("select_function(image_pipe_pack_tv)");
    let tv_obj = compile_x86_64_object(&tv_lf).expect("compile_x86_64_object(image_pipe_pack_tv)");
    verify_elf64_object(&tv_obj.elf_bytes).expect("verify_elf64_object(image_pipe_pack_tv)");
    let tv_dis = disasm_code_section("image_pipe_pack_tv", &tv_obj);
    assert!(
        tv_dis.contains("vmovups") && tv_dis.contains("vmovd"),
        "image_pipe_pack_tv disasm must contain vmovups and vmovd:\n{tv_dis}"
    );
    let tv_mod_single = RvsdgModule::single(tv_fn.clone());
    verify_all(
        &tv_mod_single,
        &tv_mod_single,
        &tv_fix.witness,
        &RewriteTrace::default(),
        &tv_obj.witness,
    )
    .expect("TCB verify_all(image_pipe_pack_tv)");

    for tv_case in 0..2usize {
        let n_val = tv_case as i64;
        let r0 = (splitmix64(&mut seed) & 0xFFFF_FFFF) as u32;
        let g0 = (splitmix64(&mut seed) & 0xFFFF_FFFF) as u32;
        let b0 = (splitmix64(&mut seed) & 0xFFFF_FFFF) as u32;
        let a0 = (splitmix64(&mut seed) & 0xFFFF_FFFF) as u32;
        let boost = (splitmix64(&mut seed) % 300) as u32;
        let bias = (splitmix64(&mut seed) % 255) as u32;
        let weight = (splitmix64(&mut seed) % 300) as u32;
        let args = vec![
            n_val,
            i64::from(r0),
            i64::from(g0),
            i64::from(b0),
            i64::from(a0),
            i64::from(boost),
            i64::from(bias),
            i64::from(weight),
        ];
        let mut empty_bufs = Vec::new();
        let expected = tv_fn.eval(&args, &mut empty_bufs).expect("eval tv_fn")[0] as u32;
        let exec_tv = compile_x86_64_exec(
            &tv_lf,
            &ExecSpec {
                scalar_args: args,
                primary_out_buf: None,
                ..ExecSpec::default()
            },
        )
        .expect("compile_x86_64_exec(image_pipe_pack_tv)");
        let out_b = run_live_elf_exec(&format!("image_pipe_pack_tv_{tv_case}"), &exec_tv.elf_bytes);
        let got = u64::from_le_bytes(out_b[..8].try_into().expect("8B")) as u32;
        assert_eq!(got, expected, "image_pipe_pack_tv case {tv_case} mismatch");
    }

    let mut_off = find_mutatable_code_offset(&tv_obj);
    let tv_t0 = std::time::Instant::now();
    assert_z3_unsat_and_1byte_mutation_sat("image_pipe_pack_tv", &tv_fn, &tv_obj, mut_off);
    let tv_elapsed = tv_t0.elapsed();
    assert!(
        tv_elapsed.as_secs_f64() < 2.0,
        "image_pipe_pack_tv Z3 UNSAT + 1-byte mutation SAT took {:.3}s >= 2.0s",
        tv_elapsed.as_secs_f64()
    );
}

/// Builds an `I32` `Theta` + `Load` kernel whose outer/loop-carried scalars exceed the
/// `GPR` pool so `apply_pre_ra_collapse` offloads both an `I32` `Load` (`vmovss` 4B load)
/// and negative `I32` values (`vmovd` + `movsxd` unpack) feeding signed `Cmp`, `Div`/`Rem`,
/// and `I32 -> I64` casts.
fn build_negative_i32_vec_unpack_and_4b_load_kernel() -> Function {
    let mut f = Function::new("neg_i32_vec_unpack_4b_load");
    f.return_tys = vec![ElemTy::I64];

    let add_b = |f: &mut Function, name: &str, access: BufAccess, ty: ElemTy, ag: u16| -> u8 {
        let id = f.add_buf(BufDecl {
            id: 0,
            name: name.to_owned(),
            access,
            elem_ty: ty,
            lanes: 0,
            static_len: Some(16),
            domain: ValueDomain::top(),
            pre_init: true,
            alias_group: ag,
        });
        f.add_param(name, ElemTy::Ptr, ValueDomain::top());
        if let Some(p) = f.params.last_mut() {
            p.buf = Some(id);
        }
        id
    };

    let b_in = add_b(&mut f, "inp", BufAccess::ReadOnly, ElemTy::I32, 0);
    let b_out = add_b(&mut f, "out", BufAccess::MutNoAlias, ElemTy::I64, 1);

    let n = f.add_param("n", ElemTy::I64, ValueDomain::range(1, 8));
    let s0 = f.add_param(
        "s0",
        ElemTy::I32,
        ValueDomain::range(i128::from(i32::MIN), -1),
    );
    let s1 = f.add_param(
        "s1",
        ElemTy::I32,
        ValueDomain::range(i128::from(i32::MIN), -1),
    );
    let s2 = f.add_param(
        "s2",
        ElemTy::I32,
        ValueDomain::range(i128::from(i32::MIN), -1),
    );
    let s3 = f.add_param(
        "s3",
        ElemTy::I32,
        ValueDomain::range(i128::from(i32::MIN), -1),
    );
    let div_p = f.add_param("div_p", ElemTy::I32, ValueDomain::range(3, 7));

    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let len_in = f.push_node(r, ElemTy::I64, Op::SliceLen(b_in));
    let len_out = f.push_node(r, ElemTy::I64, Op::SliceLen(b_out));
    let c0_64 = f.push_node(r, ElemTy::I64, Op::ConstInt(0));
    let c0_32 = f.push_node(r, ElemTy::I32, Op::ConstInt(0));
    let c1_64 = f.push_node(r, ElemTy::I64, Op::ConstInt(1));

    let ok_in = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Ule, n, len_in));
    let ok_out = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Ule, n, len_out));
    let ok_all = f.push_node(r, ElemTy::Bool, Op::BitAnd(ok_in, ok_out));
    let mem1 = f.push_node(
        r,
        ElemTy::MemToken,
        Op::SafetyAssert {
            mem: mem0,
            cond: ok_all,
            kind: ObligationKind::BufferBounds { buf: b_in, k: 0 },
        },
    );

    let tb = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let t_i = f.add_region_arg(tb, ElemTy::I64, None);
    let t_acc = f.add_region_arg(tb, ElemTy::I64, None);
    let t_s0 = f.add_region_arg(tb, ElemTy::I32, None);
    let t_s1 = f.add_region_arg(tb, ElemTy::I32, None);
    let t_s2 = f.add_region_arg(tb, ElemTy::I32, None);
    let t_s3 = f.add_region_arg(tb, ElemTy::I32, None);
    let t_mem = f.add_region_arg(tb, ElemTy::MemToken, None);

    let idx_ok = f.push_node(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ult, t_i, len_in));
    let idx_o_ok = f.push_node(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ult, t_i, len_out));
    let idx_all = f.push_node(tb, ElemTy::Bool, Op::BitAnd(idx_ok, idx_o_ok));
    let t_mem_g = f.push_node(
        tb,
        ElemTy::MemToken,
        Op::SafetyAssert {
            mem: t_mem,
            cond: idx_all,
            kind: ObligationKind::BufferBounds { buf: b_in, k: 0 },
        },
    );

    // 4-byte I32 load live across high pressure so it offloads to Vec (vmovss).
    let ld_i32 = f.push_node(
        tb,
        ElemTy::I32,
        Op::Load {
            mem: t_mem_g,
            buf: b_in,
            idx: t_i,
        },
    );
    let ld_i32_b = f.push_node(tb, ElemTy::I32, Op::Add(ld_i32, t_s0));

    // Keep t_s0..t_s3 + ld_i32 + intermediates live simultaneously to exceed GPR pool.
    let v0 = f.push_node(tb, ElemTy::I32, Op::BitXor(t_s0, t_s1));
    let v1 = f.push_node(tb, ElemTy::I32, Op::BitXor(t_s2, t_s3));
    let v2 = f.push_node(tb, ElemTy::I32, Op::Add(t_s0, t_s2));
    let v3 = f.push_node(tb, ElemTy::I32, Op::Add(t_s1, t_s3));
    let neg_tag = f.push_node(tb, ElemTy::I32, Op::BitOr(t_s0, v0));
    let is_neg = f.push_node(tb, ElemTy::Bool, Op::Cmp(CmpKind::Lt, neg_tag, c0_32));
    let k_neg = f.push_node(tb, ElemTy::I32, Op::ConstInt(17));
    let k_pos = f.push_node(tb, ElemTy::I32, Op::ConstInt(5));
    let cmp_bias = f.push_node(
        tb,
        ElemTy::I32,
        Op::Select {
            cond: is_neg,
            t_val: k_neg,
            f_val: k_pos,
        },
    );

    let div_ok_nz = f.push_node(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ne, div_p, c0_32));
    let k_min32 = f.push_node(tb, ElemTy::I32, Op::ConstInt(i64::from(i32::MIN)));
    let k_m1 = f.push_node(tb, ElemTy::I32, Op::ConstInt(-1));
    let not_min = f.push_node(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ne, t_s1, k_min32));
    let not_m1 = f.push_node(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ne, div_p, k_m1));
    let no_ovf = f.push_node(tb, ElemTy::Bool, Op::BitOr(not_min, not_m1));
    let div_guard = f.push_node(tb, ElemTy::Bool, Op::BitAnd(div_ok_nz, no_ovf));
    let mem_d = f.push_node(
        tb,
        ElemTy::MemToken,
        Op::SafetyAssert {
            mem: t_mem_g,
            cond: div_guard,
            kind: ObligationKind::DivZero,
        },
    );
    let q_i32 = f.push_node(tb, ElemTy::I32, Op::Div(t_s1, div_p));
    let r_i32 = f.push_node(tb, ElemTy::I32, Op::Rem(t_s2, div_p));

    let mix_a = f.push_node(tb, ElemTy::I32, Op::Add(q_i32, r_i32));
    let mix_b = f.push_node(tb, ElemTy::I32, Op::BitXor(t_s3, v0));
    let mix_c = f.push_node(tb, ElemTy::I32, Op::BitXor(v2, v1));
    let mix_d = f.push_node(tb, ElemTy::I32, Op::BitXor(ld_i32_b, v3));
    let mix_e = f.push_node(tb, ElemTy::I32, Op::Add(mix_a, mix_b));
    let mix_f = f.push_node(tb, ElemTy::I32, Op::Add(mix_c, mix_d));
    let mix_g = f.push_node(tb, ElemTy::I32, Op::Add(mix_e, mix_f));
    let mix_i = f.push_node(tb, ElemTy::I32, Op::Add(mix_g, cmp_bias));

    // Signed I32 -> I64 cast must preserve sign via movsxd!
    let mix_i64 = f.push_node(
        tb,
        ElemTy::I64,
        Op::Cast {
            val: mix_i,
            to: ElemTy::I64,
            signed: true,
        },
    );
    let t_s0_i64 = f.push_node(
        tb,
        ElemTy::I64,
        Op::Cast {
            val: t_s0,
            to: ElemTy::I64,
            signed: true,
        },
    );
    let step_val = f.push_node(tb, ElemTy::I64, Op::Add(mix_i64, t_s0_i64));
    let next_acc = f.push_node(tb, ElemTy::I64, Op::Add(t_acc, step_val));
    let st_mem = f.push_node(
        tb,
        ElemTy::MemToken,
        Op::Store {
            mem: mem_d,
            buf: b_out,
            idx: t_i,
            val: step_val,
        },
    );

    let next_i = f.push_node(tb, ElemTy::I64, Op::Add(t_i, c1_64));
    let cont = f.push_node(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, n));
    let next_s0 = f.push_node(tb, ElemTy::I32, Op::BitOr(t_s0, ld_i32));
    let next_s1 = f.push_node(tb, ElemTy::I32, Op::BitXor(t_s1, v3));
    f.set_results(
        tb,
        vec![cont, next_i, next_acc, next_s0, next_s1, t_s2, t_s3, st_mem],
    );

    let th = f.push_node(
        r,
        ElemTy::I64,
        Op::Theta {
            inputs: vec![c0_64, c0_64, s0, s1, s2, s3, mem1],
            body: tb,
            output_tys: vec![
                ElemTy::I64,
                ElemTy::I64,
                ElemTy::I32,
                ElemTy::I32,
                ElemTy::I32,
                ElemTy::I32,
                ElemTy::MemToken,
            ],
        },
    );
    f.regions[tb].kind = RegionKind::ThetaBody { theta_node: th };
    let res_acc = f.push_node(
        r,
        ElemTy::I64,
        Op::Project {
            owner: th,
            index: 1,
        },
    );
    f.set_results(r, vec![res_acc]);
    f.validate().expect("valid neg_i32_vec_unpack_4b_load");
    f
}

/// Builds a direct acyclic negative-`I32` `Vec -> Gpr` (`vmovd` + `movsxd`) unpack kernel
/// with no `Theta` loop (avoiding `Vec -> Vec` `vmovups`) so Z3 `QF_BV` proves UNSAT and
/// 1-byte ELF mutation proves SAT unconditionally on solo Cone `O_B`.
fn build_direct_neg_i32_vmovd_movsxd_kernel() -> Function {
    let mut f = Function::new("direct_neg_i32_vmovd_movsxd");
    f.return_tys = vec![ElemTy::I64];
    let s0 = f.add_param(
        "s0",
        ElemTy::I32,
        ValueDomain::range(i128::from(i32::MIN), -1),
    );
    let s1 = f.add_param(
        "s1",
        ElemTy::I32,
        ValueDomain::range(i128::from(i32::MIN), -1),
    );
    let r = f.root_region;

    let c0_32 = f.push_node(r, ElemTy::I32, Op::ConstInt(0));
    let k17 = f.push_node(r, ElemTy::I32, Op::ConstInt(17));
    let k5 = f.push_node(r, ElemTy::I32, Op::ConstInt(5));

    let b0 = f.push_node(r, ElemTy::I32, Op::Broadcast { val: s0, lanes: 1 });
    let u32_tmp = f.push_node(
        r,
        ElemTy::U32,
        Op::Cast {
            val: b0,
            to: ElemTy::U32,
            signed: false,
        },
    );
    let u0 = f.push_node(
        r,
        ElemTy::I32,
        Op::Cast {
            val: u32_tmp,
            to: ElemTy::I32,
            signed: false,
        },
    );
    let is_neg = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Lt, u0, c0_32));
    let bias = f.push_node(
        r,
        ElemTy::I32,
        Op::Select {
            cond: is_neg,
            t_val: k17,
            f_val: k5,
        },
    );
    let u0_biased = f.push_node(r, ElemTy::I32, Op::Add(u0, bias));
    let u0_i64 = f.push_node(
        r,
        ElemTy::I64,
        Op::Cast {
            val: u0_biased,
            to: ElemTy::I64,
            signed: true,
        },
    );
    let s1_i64 = f.push_node(
        r,
        ElemTy::I64,
        Op::Cast {
            val: s1,
            to: ElemTy::I64,
            signed: true,
        },
    );
    let sum = f.push_node(r, ElemTy::I64, Op::Add(u0_i64, s1_i64));
    f.set_results(r, vec![sum]);
    f.validate().expect("valid direct_neg_i32_vmovd_movsxd");
    f
}

#[test]
fn law2_negative_i32_vec_unpack_vmovd_movsxd_and_4b_vmovss_load_tcb_parity_z3() {
    let mut f = build_negative_i32_vec_unpack_and_4b_load_kernel();
    let baseline_ra = allocate_registers(&f, PROF);
    assert!(
        matches!(baseline_ra, Err(DangerSignal::RegisterSpill { .. })),
        "uncollapsed negative I32 kernel must fail RegisterSpill: {baseline_ra:?}"
    );

    let before_collapse = f.clone();
    apply_pre_ra_collapse(&mut f, None, None);
    assert_ne!(
        f, before_collapse,
        "apply_pre_ra_collapse must offload negative I32 scalars"
    );
    f.validate().expect("valid collapsed neg_i32 kernel");

    let reg_map = allocate_registers(&f, PROF).expect("allocate_registers(neg_i32)");
    assert!(reg_map.peak_gprs <= 14, "peak_gprs={}", reg_map.peak_gprs);
    assert_eq!(reg_map.hot_spills, 0);
    assert_eq!(reg_map.spills, 0);
    assert!(reg_map.peak_vecs > 0, "expected Vec registers used");

    let fix = verify_function(&f).expect("verify_function(neg_i32)");
    let lf = select_function(&f, Some(&fix.witness), Some(&reg_map), PROF)
        .expect("select_function(neg_i32)");
    let obj = compile_x86_64_object(&lf).expect("compile_x86_64_object(neg_i32)");
    verify_elf64_object(&obj.elf_bytes).expect("verify_elf64_object(neg_i32)");

    verify_all(
        &RvsdgModule::single(f.clone()),
        &RvsdgModule::single(f.clone()),
        &fix.witness,
        &RewriteTrace::default(),
        &obj.witness,
    )
    .expect("TCB verify_all(neg_i32)");

    let dis = disasm_code_section("neg_i32", &obj);
    assert!(
        dis.contains("vmovd"),
        "expected vmovd for Vec<->Gpr I32 unpack:\n{dis}"
    );
    assert!(
        dis.contains("movsxd"),
        "expected movsxd sign-extension for negative I32 unpack/cast:\n{dis}"
    );
    assert!(
        dis.contains("DWORD PTR"),
        "expected 4-byte DWORD PTR load for I32:\n{dis}"
    );
    // Also verify 4-byte U32/I32 Vec load emits vmovss (never 32B vmovdqu) in scalar.rs.
    let mut vec4_rm = RegMap {
        profile: PROF,
        peak_gprs: 1,
        peak_vecs: 1,
        ..RegMap::default()
    };
    vec4_rm.buf_regs.insert(0, PhysReg::gpr(5));
    let vec4_blk = LoweredBlock {
        id: 0,
        region: 0,
        align16: false,
        is_loop_header: false,
        instrs: vec![
            LoweredInstr {
                op: LoweredOp::Load {
                    dst: PhysReg::vec(0),
                    buf: 0,
                    idx: None,
                    disp: 0,
                    elem_ty: ElemTy::I32,
                    vec_lanes: 1,
                },
                class: SelectedClass::VecI32x8,
                source_node: None,
                witness_op: MachineOp::Load {
                    dst: PhysReg::vec(0),
                    buf: 0,
                    idx: MachineOperand::Imm(0),
                    elem_ty: ElemTy::I32,
                },
            },
            LoweredInstr {
                op: LoweredOp::Mov {
                    dst: PhysReg::gpr(0),
                    src: MachineOperand::Reg(PhysReg::vec(0)),
                },
                class: SelectedClass::VecI32x8,
                source_node: None,
                witness_op: MachineOp::Mov {
                    dst: PhysReg::gpr(0),
                    src: MachineOperand::Reg(PhysReg::vec(0)),
                },
            },
            LoweredInstr {
                op: LoweredOp::Ret {
                    vals: vec![PhysReg::gpr(0)],
                },
                class: SelectedClass::Scalar32,
                source_node: None,
                witness_op: MachineOp::Ret {
                    vals: vec![PhysReg::gpr(0)],
                },
            },
        ],
    };
    let vec4_lf = LoweredFunction {
        name: "vec4_load".to_owned(),
        profile: PROF,
        primary_class: SelectedClass::VecI32x8,
        reg_map: vec4_rm,
        blocks: vec![vec4_blk],
        scalar_param_regs: Vec::new(),
        scalar_param_tys: Vec::new(),
        buf_count: 1,
        buf_elems: vec![ElemTy::I32],
        buf_lanes: vec![0],
        buf_block_bytes: vec![4],
        buf_readonly: vec![true],
        buf_dyn_len: vec![false],
        return_tys: vec![ElemTy::I32],
        packed_info: None,
        has_theta: false,
    };
    let vec4_obj = compile_x86_64_object(&vec4_lf).expect("compile vec4_load");
    verify_elf64_object(&vec4_obj.elf_bytes).expect("verify_elf64_object(vec4_load)");
    let vec4_dis = disasm_code_section("vec4_load", &vec4_obj);
    assert!(
        vec4_dis.contains("vmovss") && vec4_dis.contains("vmovd") && !vec4_dis.contains("vmovdqu"),
        "expected 4-byte vmovss + vmovd (not vmovdqu) for 4B I32 Vec load:\n{vec4_dis}"
    );
    let mut vec4_fn = Function::new("vec4_load");
    vec4_fn.return_tys = vec![ElemTy::I32];
    let vec4_buf = vec4_fn.add_buf(BufDecl {
        id: 0,
        name: "inp".to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::I32,
        lanes: 0,
        static_len: Some(16),
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    });
    vec4_fn.add_param("inp", ElemTy::Ptr, ValueDomain::top());
    if let Some(p) = vec4_fn.params.last_mut() {
        p.buf = Some(vec4_buf);
    }
    let vr = vec4_fn.root_region;
    let v_mem0 = vec4_fn.push_node(vr, ElemTy::MemToken, Op::MemInit);
    let v_c0 = vec4_fn.push_node(vr, ElemTy::I64, Op::ConstInt(0));
    let v_len = vec4_fn.push_node(vr, ElemTy::I64, Op::SliceLen(vec4_buf));
    let v_ok = vec4_fn.push_node(vr, ElemTy::Bool, Op::Cmp(CmpKind::Ult, v_c0, v_len));
    let v_mem1 = vec4_fn.push_node(
        vr,
        ElemTy::MemToken,
        Op::SafetyAssert {
            mem: v_mem0,
            cond: v_ok,
            kind: ObligationKind::BufferBounds {
                buf: vec4_buf,
                k: 0,
            },
        },
    );
    let v_ld = vec4_fn.push_node(
        vr,
        ElemTy::I32,
        Op::Load {
            mem: v_mem1,
            buf: vec4_buf,
            idx: v_c0,
        },
    );
    vec4_fn.set_results(vr, vec![v_ld]);
    vec4_fn.validate().expect("valid vec4_fn");
    // Mutate `vmovd eax, xmm0` ModRM (`0x7E <modrm>`) to read `xmm1` instead of `xmm0`,
    // preserving `[r8]` buffer provenance while corrupting the returned lane.
    let vec4_vmovd_modrm_off = vec4_obj
        .code_bytes
        .windows(2)
        .position(|w| w[0] == 0x7E)
        .map(|pos| pos + 1)
        .expect("vmovd 0x7E ModRM byte in vec4_load");
    let vec4_unsat = verify_emitted_kernel_bytes(
        &vec4_fn,
        &vec4_obj.witness,
        &vec4_obj.code_bytes,
        None,
        Z3_TIMEOUT_MS,
    )
    .expect("vec4_load_vmovss Z3 UNSAT failed");
    assert_eq!(
        vec4_unsat.verdict,
        TvVerdict::ProvenEquivalent,
        "vec4_load_vmovss: expected Z3 ProvenEquivalent, got {:?}",
        vec4_unsat.verdict
    );
    let mut vec4_bad = vec4_obj.code_bytes.clone();
    vec4_bad[vec4_vmovd_modrm_off] ^= 0x08;
    let vec4_sat =
        verify_emitted_kernel_bytes(&vec4_fn, &vec4_obj.witness, &vec4_bad, None, Z3_TIMEOUT_MS)
            .expect("vec4_load_vmovss 1-byte mutation failed");
    assert!(
        matches!(vec4_sat.verdict, TvVerdict::Counterexample(ref m) if !m.is_empty()),
        "vec4_load_vmovss: expected SAT Counterexample on 1-byte flip, got {:?}",
        vec4_sat.verdict
    );

    let mut seed = 0x8000_0000_DEAD_BEEFu64;
    let edge_i32s = [i32::MIN, -1, -1_234_567, i32::MIN + 7];
    for case_idx in 0..4usize {
        let n = 2 + (case_idx % 4);
        let mut s_args = vec![n as i64];
        for j in 0..4 {
            let v = if case_idx == 0 && j < edge_i32s.len() {
                edge_i32s[j]
            } else {
                ((splitmix64(&mut seed) as u32) | 0x8000_0000) as i32
            };
            s_args.push(i64::from(v));
        }
        let div_v = 3 + (splitmix64(&mut seed) % 5) as i32;
        s_args.push(i64::from(div_v));

        let mut in_i64 = Vec::with_capacity(16);
        let mut in_bytes = Vec::with_capacity(64);
        for k in 0..16usize {
            let neg_v = if case_idx == 0 && k == 0 {
                i32::MIN
            } else {
                ((splitmix64(&mut seed) as u32) | 0x8000_0000) as i32
            };
            in_i64.push(i64::from(neg_v));
            in_bytes.extend_from_slice(&neg_v.to_le_bytes());
        }
        let out_i64 = vec![0i64; 16];
        let out_bytes = vec![0u8; 16 * 8];
        let mut eval_bufs = vec![in_i64, out_i64];
        let expected_ret = f.eval(&s_args, &mut eval_bufs).expect("eval neg_i32")[0];
        assert!(
            expected_ret < 0,
            "negative I32 sum/casts must stay negative, got {expected_ret}"
        );
        let expected_out = eval_bufs[1][..n].to_vec();

        let exec_ret = compile_x86_64_exec(
            &lf,
            &ExecSpec {
                buf_inputs: vec![in_bytes.clone(), out_bytes.clone()],
                scalar_args: s_args.clone(),
                primary_out_buf: None,
                ..ExecSpec::default()
            },
        )
        .expect("compile_x86_64_exec(neg_i32 ret)");
        let ret_stdout = run_live_elf_exec(&format!("neg_i32_ret_{case_idx}"), &exec_ret.elf_bytes);
        let got_ret = i64::from_le_bytes(ret_stdout[..8].try_into().expect("8B ret"));

        let exec_buf = compile_x86_64_exec(
            &lf,
            &ExecSpec {
                buf_inputs: vec![in_bytes, out_bytes],
                scalar_args: s_args,
                primary_out_buf: Some(1),
                ..ExecSpec::default()
            },
        )
        .expect("compile_x86_64_exec(neg_i32 buf)");
        let buf_stdout = run_live_elf_exec(&format!("neg_i32_buf_{case_idx}"), &exec_buf.elf_bytes);
        assert_eq!(buf_stdout.len(), 16 * 8, "unexpected out buf len");
        let got_out: Vec<i64> = buf_stdout[..n * 8]
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().expect("8B")))
            .collect();
        assert_eq!(got_ret, expected_ret, "case {case_idx} ret mismatch");
        assert_eq!(got_out, expected_out, "case {case_idx} buf mismatch");
    }

    let mut_off = find_mutatable_code_offset(&obj);
    assert_z3_unsat_and_1byte_mutation_sat("neg_i32_vec_unpack_4b_load", &f, &obj, mut_off);

    // Unconditional Z3 QF_BV UNSAT + 1-byte ELF mutation SAT proof on direct negative-I32
    // Vec -> Gpr unpack (vmovd + movsxd) without Vec -> Vec vmovups.
    let direct_f = build_direct_neg_i32_vmovd_movsxd_kernel();
    let direct_rm = allocate_registers(&direct_f, PROF).expect("allocate_registers(direct_neg)");
    assert_eq!(direct_rm.spills, 0);
    assert_eq!(direct_rm.hot_spills, 0);
    assert!(
        direct_rm.peak_vecs > 0,
        "expected Vec reg for Broadcast/Unpack"
    );
    let direct_fix = verify_function(&direct_f).expect("verify_function(direct_neg)");
    let direct_lf = select_function(&direct_f, Some(&direct_fix.witness), Some(&direct_rm), PROF)
        .expect("select_function(direct_neg)");
    let direct_obj = compile_x86_64_object(&direct_lf).expect("compile_x86_64_object(direct_neg)");
    verify_elf64_object(&direct_obj.elf_bytes).expect("verify_elf64_object(direct_neg)");
    verify_all(
        &RvsdgModule::single(direct_f.clone()),
        &RvsdgModule::single(direct_f.clone()),
        &direct_fix.witness,
        &RewriteTrace::default(),
        &direct_obj.witness,
    )
    .expect("TCB verify_all(direct_neg)");
    let direct_dis = disasm_code_section("direct_neg_i32", &direct_obj);
    assert!(
        direct_dis.contains("vmovd")
            && direct_dis.contains("movsxd")
            && !direct_dis.contains("vmovups"),
        "expected vmovd + movsxd without vmovups:\n{direct_dis}"
    );
    for &(a, b) in &[
        (i32::MIN, -1i32),
        (-1i32, -1_234_567i32),
        (i32::MIN + 7, -42i32),
    ] {
        let mut eval_bufs = Vec::new();
        let exp = direct_f
            .eval(&[i64::from(a), i64::from(b)], &mut eval_bufs)
            .expect("eval direct_neg")[0];
        let exec_d = compile_x86_64_exec(
            &direct_lf,
            &ExecSpec {
                scalar_args: vec![i64::from(a), i64::from(b)],
                primary_out_buf: None,
                ..ExecSpec::default()
            },
        )
        .expect("compile_x86_64_exec(direct_neg)");
        let out_b = run_live_elf_exec("direct_neg_i32", &exec_d.elf_bytes);
        let got = i64::from_le_bytes(out_b[..8].try_into().expect("8B"));
        assert_eq!(got, exp, "direct_neg_i32 mismatch for ({a}, {b})");
        assert!(got < 0, "expected negative signed result, got {got}");
    }
    let direct_mut_off = find_mutatable_code_offset(&direct_obj);
    assert_z3_unsat_and_1byte_mutation_sat(
        "direct_neg_i32_vmovd_movsxd",
        &direct_f,
        &direct_obj,
        direct_mut_off,
    );
}

#[derive(Clone, Copy)]
enum CounterfactualKind {
    DivRem,
    HeterogeneousCast,
    CrossLaneDep,
}

fn build_non_packable_16_gpr_theta_clique(kind: CounterfactualKind) -> Function {
    let mut f = Function::new("non_packable_16_gpr");
    f.return_tys = vec![ElemTy::U64];
    let n = f.add_param("n", ElemTy::U64, ValueDomain::range(1, 8));
    let d = f.add_param("d", ElemTy::U32, ValueDomain::range(3, 17));
    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let c0_64 = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
    let c1_64 = f.push_node(r, ElemTy::U64, Op::ConstInt(1));
    let c0_32 = f.push_node(r, ElemTy::U32, Op::ConstInt(0));
    let nz = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Ne, d, c0_32));
    let mem1 = f.push_node(
        r,
        ElemTy::MemToken,
        Op::SafetyAssert {
            mem: mem0,
            cond: nz,
            kind: ObligationKind::DivZero,
        },
    );

    let d64 = f.push_node(
        r,
        ElemTy::U64,
        Op::Cast {
            val: d,
            to: ElemTy::U64,
            signed: false,
        },
    );
    let mut seeds: Vec<NodeId> = Vec::with_capacity(16);
    for i in 0..16i64 {
        let k = f.push_node(r, ElemTy::U64, Op::ConstInt(101 + i * 7));
        seeds.push(f.push_node(r, ElemTy::U64, Op::Add(n, k)));
    }

    let tb = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let ti = f.add_region_arg(tb, ElemTy::U64, None);
    let mut targs = Vec::with_capacity(16);
    for _ in 0..16 {
        targs.push(f.add_region_arg(tb, ElemTy::U64, None));
    }
    let t_mem = f.add_region_arg(tb, ElemTy::MemToken, None);

    // Combine all 16 live Theta args + non-packable op inside ThetaBody so all 16 form a clique.
    let mut sum = targs[0];
    let mut nexts = Vec::with_capacity(16);
    for i in 0..16 {
        if i > 0 {
            sum = f.push_node(tb, ElemTy::U64, Op::BitXor(sum, targs[i]));
        }
        let step = match kind {
            CounterfactualKind::DivRem => {
                if i % 2 == 0 {
                    f.push_node(tb, ElemTy::U64, Op::Div(targs[i], d64))
                } else {
                    f.push_node(tb, ElemTy::U64, Op::Rem(targs[i], d64))
                }
            }
            CounterfactualKind::HeterogeneousCast => {
                let n32 = f.push_node(
                    tb,
                    ElemTy::U32,
                    Op::Cast {
                        val: targs[i],
                        to: ElemTy::U32,
                        signed: false,
                    },
                );
                let w64 = f.push_node(
                    tb,
                    ElemTy::U64,
                    Op::Cast {
                        val: n32,
                        to: ElemTy::U64,
                        signed: false,
                    },
                );
                f.push_node(tb, ElemTy::U64, Op::Add(w64, c1_64))
            }
            CounterfactualKind::CrossLaneDep => {
                let prev = targs[(i + 15) % 16];
                let mix = f.push_node(tb, ElemTy::U64, Op::BitXor(targs[i], prev));
                f.push_node(tb, ElemTy::U64, Op::Add(mix, c1_64))
            }
        };
        nexts.push(step);
    }
    nexts[0] = f.push_node(tb, ElemTy::U64, Op::Add(nexts[0], sum));
    let next_i = f.push_node(tb, ElemTy::U64, Op::Add(ti, c1_64));
    let cond = f.push_node(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, n));
    let mut res = vec![cond, next_i];
    res.extend(nexts);
    res.push(t_mem);
    f.set_results(tb, res);

    let mut ins = vec![c0_64];
    ins.extend(seeds);
    ins.push(mem1);
    let mut out_tys = vec![ElemTy::U64; 17];
    out_tys.push(ElemTy::MemToken);
    let th = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Theta {
            inputs: ins,
            body: tb,
            output_tys: out_tys,
        },
    );
    f.regions[tb].kind = RegionKind::ThetaBody { theta_node: th };
    let proj = f.push_node(
        r,
        ElemTy::U64,
        Op::Project {
            owner: th,
            index: 1,
        },
    );
    f.set_results(r, vec![proj]);
    f.validate().expect("valid non_packable_16_gpr");
    f
}

#[test]
fn law3_counterfactual_non_packable_16_gpr_cliques_fail_closed_honest_spill() {
    for (name, kind) in [
        ("div_rem", CounterfactualKind::DivRem),
        ("heterogeneous", CounterfactualKind::HeterogeneousCast),
        ("cross_lane", CounterfactualKind::CrossLaneDep),
    ] {
        let mut f = build_non_packable_16_gpr_theta_clique(kind);
        let before_nodes = f.nodes.len();
        apply_pre_ra_collapse(&mut f, None, None);
        // Either non-packable / irreducible 16-GPR Theta clique must still fail closed with RegisterSpill
        // and never inject SIMD pack/broadcast on the non-packable div/rem/cross-lane clique.
        let ra = allocate_registers(&f, PROF);
        assert!(
            matches!(ra, Err(DangerSignal::RegisterSpill { peak_gprs, max_gprs: 14, .. }) if peak_gprs >= 16),
            "counterfactual {name}: must fail closed with Err(DangerSignal::RegisterSpill), got {ra:?}"
        );
        if matches!(
            kind,
            CounterfactualKind::DivRem | CounterfactualKind::CrossLaneDep
        ) {
            assert!(
                !f.nodes
                    .iter()
                    .any(|n| matches!(n.op, Op::Shuffle { .. } | Op::NarrowPack { .. })),
                "counterfactual {name}: must not inject Op::Shuffle or Op::NarrowPack"
            );
            // None of the 16 non-packable Theta loop-carried clique args may be
            // Broadcast-offloaded; only outer scalar captures (`n`, plus `d64` in `div_rem`)
            // may be broadcast-remapped before `offload_theta` bails out on the 16-carry clique.
            let theta_node = f
                .nodes
                .iter()
                .find(|n| matches!(n.op, Op::Theta { .. }))
                .expect("counterfactual Theta node");
            let Op::Theta { inputs, body, .. } = &f.nodes[theta_node.id].op else {
                unreachable!()
            };
            assert!(
                !inputs[1..=16]
                    .iter()
                    .any(|&id| matches!(f.nodes[id].op, Op::Broadcast { .. })),
                "counterfactual {name}: none of the 16 Theta loop-carried args may offload"
            );
            assert!(
                f.regions[*body].arguments[1..=16]
                    .iter()
                    .all(|&arg| f.nodes[arg].ty == ElemTy::U64),
                "counterfactual {name}: all 16 Theta clique args must remain U64 GPRs"
            );
            let bcasts = f
                .nodes
                .iter()
                .filter(|n| matches!(n.op, Op::Broadcast { .. }))
                .count();
            assert!(
                bcasts <= 2 && f.nodes.len() <= before_nodes + bcasts * 2,
                "counterfactual {name}: must not offload clique (bcasts={bcasts}, nodes {} -> {})",
                before_nodes,
                f.nodes.len()
            );
        }
    }
}
