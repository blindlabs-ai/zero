// Copyright 2026 BlindLabs
//! v0.4.47 Executable Fractal Room Narrow-Waist E2E Counterfactual Suite.
//!
//! Verifies all 6 end-to-end counterfactual pairs with live Z3-TV (`z3_icf == true`),
//! `peak_live_gprs <= 30`, 64-lane concrete `AgxDevice` parity, and negative knockouts:
//! 1. `BranchlessSelect` live on AGX with unmodified-`orig` Z3-TV + effectful knockout.
//! 2. `BarrierPrune` live on AGX with 64-lane `orig` parity + producer-consumer knockout.
//! 3. `TreeReduce` live on x86-64 (`spills == 0`) & AGX (int strict + f32 strict vs fast-fma).
//! 4. Cross-kernel fusion (`fuse_adjacent_grid_kernels`) + stencil knockout.
//! 5. Plain `.rs` 1-bit bipolar `popcnt` kernel auto-lifted through `rattle run --target agx`.
//! 6. Plain `.rs` 0.5-bit rank-2 factored 8x8 ternary spinor kernel through AGX narrow waist.

#![forbid(unsafe_code)]

use std::fs;
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use zero::asm::agx::{
    AGX_DEFAULT_FUEL, AGX_GRID_DEFAULT_SEED, AgxBuffer, AgxDevice, AgxDispatchConfig,
    compile_grid_rvsdg_to_agx_g14x, compile_grid_rvsdg_to_agx_g14x_opt, verify_agx_grid_full,
};
use zero::cli::{CompileTarget, compile_and_verify_function, verify_x86_bundle_bytes};
use zero::fe::parse_rust_module;
use zero::ir::{ArchProfile, BufAccess, BufDecl, CmpKind, ElemTy, Function, Op, RegionKind, ValueDomain};
use zero::opt::fuse_adjacent_grid_kernels;
use zero::opt::symplectic_color::{IsaId, optimize_function_via_color_waist};
use zero::opt::try_auto_lift_plain_loop_to_gpu;
use zero::tv::smt2::TvVerdict;

const ZERO_BIN: &str = env!("CARGO_BIN_EXE_zero-cli");
static TMP_ID: AtomicU64 = AtomicU64::new(1);

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        let seq = TMP_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("zero_v0447_{tag}_{}_{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create scratch dir");
        Self(dir)
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn json_u64(s: &str, key: &str) -> Option<u64> {
    let needle = format!("\"{key}\":");
    let start = s.find(&needle)? + needle.len();
    let digits: String = s[start..].chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<u64>().ok()
}

fn parse_json_outputs_i32(s: &str) -> Vec<i32> {
    let needle = "\"outputs\":[";
    let start = s.find(needle).expect("outputs key missing") + needle.len();
    let end = s[start..].find(']').expect("outputs closing bracket") + start;
    s[start..end]
        .split(',')
        .filter(|tok| !tok.is_empty())
        .map(|tok| tok.trim().parse::<i32>().expect("output i32"))
        .collect()
}

fn run_rattle(args: &[&str]) -> std::process::Output {
    Command::new(ZERO_BIN)
        .arg0("rattle")
        .args(args)
        .output()
        .expect("exec rattle alias")
}

fn dispatch_64(binarch: &[u8], bufs: &[(u8, AgxBuffer)], uniforms: &[u32]) -> AgxDevice {
    let mut dev = AgxDevice::new();
    if !uniforms.is_empty() {
        dev.set_uniforms(uniforms).expect("set uniforms");
    }
    for (id, buf) in bufs {
        dev.bind_buffer(*id, buf.clone());
    }
    let cfg = AgxDispatchConfig {
        grid_tgs: [2, 1, 1],
        tg_threads: [32, 1, 1],
        grid_threads: [64, 1, 1],
        tg_sram_bytes: 8192,
        fuel_per_simdgroup: AGX_DEFAULT_FUEL,
    };
    let stats = dev.dispatch_binarch(binarch, cfg).expect("dispatch binarch");
    assert!(stats.simdgroups_executed >= 2);
    dev
}

fn add_buf(f: &mut Function, name: &str, access: BufAccess, elem_ty: ElemTy) -> u8 {
    let id = f.add_buf(BufDecl {
        id: 0,
        name: name.into(),
        access,
        elem_ty,
        lanes: 1,
        static_len: None,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    });
    let _ = f.add_param(name, ElemTy::Ptr, ValueDomain::top());
    let idx = f.params.len() - 1;
    f.params[idx].buf = Some(id);
    id
}

fn bind_default_uniforms(names: &[String], n_elems: u32) -> Vec<u32> {
    names
        .iter()
        .map(|u| {
            if u.starts_with("len_buf") {
                n_elems
            } else if u == "alpha" {
                2.5_f32.to_bits()
            } else if u == "len" {
                n_elems
            } else {
                0
            }
        })
        .collect()
}

#[test]
fn t1_branchless_select_live_agx_and_effectful_knockout() {
    let pure_src = r#"
pub fn agx_branchless_sel(
    a: &[u32],
    b: &[u32],
    out: &mut [u32],
    gid_x: u32,
) -> u32 {
    let va = a[gid_x];
    let vb = b[gid_x];
    let picked = if va > vb { va + 7u32 } else { vb + 3u32 };
    out[gid_x] = picked;
    picked
}
"#;
    let mod_pure = parse_rust_module(pure_src).expect("parse pure branch");
    let f = &mod_pure.functions[0];
    let (art, plan) = compile_grid_rvsdg_to_agx_g14x_opt(f, false).expect("compile agx pure");
    assert!(plan.gammas_flattened >= 1, "expected gammas_flattened >= 1, got {}", plan.gammas_flattened);
    assert!(art.peak_live_gprs <= 30, "peak_live_gprs {} > 30", art.peak_live_gprs);
    // Verify directly against UNMODIFIED `f`.
    let rec = verify_agx_grid_full(f, &art, pure_src.as_bytes(), AGX_GRID_DEFAULT_SEED, true)
        .expect("verify agx unmodified f");
    assert!(rec.z3_icf);
    assert!(rec.parity_lanes >= 64);

    let mut rng = 0xB1A7_0447_u64;
    let a0: Vec<u32> = (0..64).map(|_| (splitmix64(&mut rng) as u32) & 0x0FFF).collect();
    let b0: Vec<u32> = (0..64).map(|_| (splitmix64(&mut rng) as u32) & 0x0FFF).collect();
    let a1: Vec<u32> = a0.iter().map(|v| v.wrapping_add(5000)).collect();
    let uniforms = bind_default_uniforms(&art.uniform_params, 64);
    let d0 = dispatch_64(
        &art.binarch_bytes,
        &[(0, AgxBuffer::from_u32(&a0)), (1, AgxBuffer::from_u32(&b0)), (2, AgxBuffer::from_u32(&[0u32; 64]))],
        &uniforms,
    );
    let d1 = dispatch_64(
        &art.binarch_bytes,
        &[(0, AgxBuffer::from_u32(&a1)), (1, AgxBuffer::from_u32(&b0)), (2, AgxBuffer::from_u32(&[0u32; 64]))],
        &uniforms,
    );
    let out0 = d0.buffers[&2].to_u32_vec();
    let out1 = d1.buffers[&2].to_u32_vec();
    for i in 0..64 {
        let exp0 = if a0[i] > b0[i] { a0[i].wrapping_add(7) } else { b0[i].wrapping_add(3) };
        let exp1 = if a1[i] > b0[i] { a1[i].wrapping_add(7) } else { b0[i].wrapping_add(3) };
        assert_eq!(out0[i], exp0, "lane {i}");
        assert_eq!(out1[i], exp1, "cf lane {i}");
    }
    assert_ne!(out0, out1, "counterfactual input must flip output");

    let scratch = ScratchDir::new("t1");
    let p = scratch.file("sel.rs");
    fs::write(&p, pure_src).expect("write sel.rs");
    let cmd = run_rattle(&["run", p.to_str().unwrap(), "--target", "agx", "--json", "--inputs", "10"]);
    let stdout = String::from_utf8_lossy(&cmd.stdout);
    let stderr = String::from_utf8_lossy(&cmd.stderr);
    assert!(cmd.status.success(), "rattle run failed: stdout={stdout} stderr={stderr}");
    assert!(stdout.contains("\"z3_icf\":true"), "stdout={stdout}");
    assert!(json_u64(&stdout, "gammas_flattened").unwrap_or(0) >= 1, "stdout={stdout}");
    assert!(json_u64(&stdout, "chosen_tile_width").unwrap_or(0) >= 1, "stdout={stdout}");

    // Negative knockout: effectful gamma branch must NOT be flattened.
    let eff_src = r#"
pub fn agx_effectful_if(
    a: &[u32],
    out: &mut [u32],
    gid_x: u32,
) -> u32 {
    let v = a[gid_x];
    if v > 5u32 {
        out[gid_x] = v;
    }
    v
}
"#;
    let eff_f = &parse_rust_module(eff_src).expect("parse effectful branch").functions[0];
    let (eff_art, eff_plan) = compile_grid_rvsdg_to_agx_g14x_opt(eff_f, false).expect("compile eff");
    assert!(eff_art.peak_live_gprs <= 30);
    assert_eq!(eff_plan.gammas_flattened, 0, "effectful if must not flatten");
    assert_ne!(plan.gammas_flattened, eff_plan.gammas_flattened);
}

#[test]
fn t2_barrier_prune_live_agx_parity_and_prod_cons_knockout() {
    let red_src = r#"
pub fn agx_redundant_bar(
    inp: &[f32],
    out: &mut [f32],
    gid_x: u32,
) -> f32 {
    let x = inp[gid_x];
    tg_barrier();
    let y = x + 1.0;
    out[gid_x] = y;
    y
}
"#;
    let f_red = &parse_rust_module(red_src).expect("parse redundant barrier").functions[0];
    let unpruned_art = compile_grid_rvsdg_to_agx_g14x(f_red).expect("compile unpruned");
    let (pruned_art, plan) = compile_grid_rvsdg_to_agx_g14x_opt(f_red, false).expect("compile pruned");
    assert!(plan.barriers_pruned >= 1, "expected barriers_pruned >= 1, got {}", plan.barriers_pruned);
    assert!(pruned_art.peak_live_gprs <= 30, "peak_live_gprs {} > 30", pruned_art.peak_live_gprs);
    assert!(
        pruned_art.agx_code.len() < unpruned_art.agx_code.len(),
        "expected smaller code: pruned={} unpruned={}",
        pruned_art.agx_code.len(),
        unpruned_art.agx_code.len()
    );
    let rec = verify_agx_grid_full(&plan.opt_func, &pruned_art, red_src.as_bytes(), AGX_GRID_DEFAULT_SEED, true)
        .expect("verify pruned agx");
    assert!(rec.z3_icf);
    assert!(rec.parity_lanes >= 64);

    let mut rng = 0xBA11_0447_u64;
    let x0: Vec<f32> = (0..64).map(|_| (((splitmix64(&mut rng) & 127) as i32) - 63) as f32 * 0.25).collect();
    let x1: Vec<f32> = x0.iter().map(|v| v + 3.5).collect();
    let u_un = bind_default_uniforms(&unpruned_art.uniform_params, 64);
    let u_pr = bind_default_uniforms(&pruned_art.uniform_params, 64);
    let d_orig = dispatch_64(
        &unpruned_art.binarch_bytes,
        &[(0, AgxBuffer::from_f32(&x0)), (1, AgxBuffer::from_f32(&[0.0; 64]))],
        &u_un,
    );
    let d_pr = dispatch_64(
        &pruned_art.binarch_bytes,
        &[(0, AgxBuffer::from_f32(&x0)), (1, AgxBuffer::from_f32(&[0.0; 64]))],
        &u_pr,
    );
    let d_cf = dispatch_64(
        &pruned_art.binarch_bytes,
        &[(0, AgxBuffer::from_f32(&x1)), (1, AgxBuffer::from_f32(&[0.0; 64]))],
        &u_pr,
    );
    assert_eq!(d_pr.buffers[&1].bytes, d_orig.buffers[&1].bytes, "64-lane parity vs unpruned orig");
    assert_ne!(d_pr.buffers[&1].bytes, d_cf.buffers[&1].bytes, "counterfactual input must flip output");

    let scratch = ScratchDir::new("t2");
    let p = scratch.file("bar.rs");
    fs::write(&p, red_src).expect("write bar.rs");
    let cmd = run_rattle(&["run", p.to_str().unwrap(), "--target", "agx", "--json", "--inputs", "2.0"]);
    let stdout = String::from_utf8_lossy(&cmd.stdout);
    let stderr = String::from_utf8_lossy(&cmd.stderr);
    assert!(cmd.status.success(), "rattle run failed: stdout={stdout} stderr={stderr}");
    assert!(stdout.contains("\"z3_icf\":true"), "stdout={stdout}");
    assert!(json_u64(&stdout, "barriers_pruned").unwrap_or(0) >= 1, "stdout={stdout}");

    // Negative knockout: producer-consumer tg_store_f32 -> tg_barrier -> tg_load_f32 MUST keep barrier.
    let req_src = r#"
pub fn agx_required_bar(
    inp: &[f32],
    out: &mut [f32],
    tid_x: u32,
    gid_x: u32,
) -> f32 {
    let x = inp[gid_x];
    tg_store_f32(tid_x, x);
    tg_barrier();
    let y = tg_load_f32(tid_x);
    out[gid_x] = y;
    y
}
"#;
    let f_req = &parse_rust_module(req_src).expect("parse required barrier").functions[0];
    let (req_art, req_plan) = compile_grid_rvsdg_to_agx_g14x_opt(f_req, false).expect("compile req");
    assert!(req_art.peak_live_gprs <= 30);
    assert_eq!(req_plan.barriers_pruned, 0, "required producer-consumer barrier must not be pruned");
    assert_ne!(plan.barriers_pruned, req_plan.barriers_pruned);
}

#[test]
fn t3_tree_reduce_int_x86_agx_and_f32_strict_vs_fast_fma() {
    let int_src = r#"
pub fn int_unbal_sum(a: u32, b: u32, c: u32, d: u32) -> u32 {
    ((a + b) + c) + d
}
"#;
    let f_int = &parse_rust_module(int_src).expect("parse int sum").functions[0];
    let x86_plan = optimize_function_via_color_waist(f_int, IsaId::X86_64Avx2, false).expect("x86 plan");
    assert!(x86_plan.trees_balanced >= 1, "x86 trees_balanced={}", x86_plan.trees_balanced);
    let mut x86_b = compile_and_verify_function(&f_int, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)
        .expect("compile x86 unmodified");
    assert_eq!(x86_b.opt.reg_map.spills, 0);
    let rep = verify_x86_bundle_bytes(&mut x86_b, 15_000).expect("x86 tv");
    assert_eq!(rep.verdict, TvVerdict::ProvenEquivalent);

    let int_gpu_src = r#"
pub fn agx_int_unbal_sum(
    a: &[u32],
    b: &[u32],
    c: &[u32],
    d: &[u32],
    out: &mut [u32],
    gid_x: u32,
) -> u32 {
    let s = ((a[gid_x] + b[gid_x]) + c[gid_x]) + d[gid_x];
    out[gid_x] = s;
    s
}
"#;
    let f_igpu = &parse_rust_module(int_gpu_src).expect("parse gpu int sum").functions[0];
    let (igpu_art, igpu_plan) = compile_grid_rvsdg_to_agx_g14x_opt(f_igpu, false).expect("compile agx int");
    assert!(igpu_plan.trees_balanced >= 1, "agx trees_balanced={}", igpu_plan.trees_balanced);
    assert!(igpu_art.peak_live_gprs <= 30, "peak_live_gprs {} > 30", igpu_art.peak_live_gprs);
    // Unmodified orig Z3-TV on AGX.
    let igpu_rec = verify_agx_grid_full(f_igpu, &igpu_art, int_gpu_src.as_bytes(), AGX_GRID_DEFAULT_SEED, true)
        .expect("verify agx int unmodified");
    assert!(igpu_rec.z3_icf);
    assert!(igpu_rec.parity_lanes >= 64);

    let scratch = ScratchDir::new("t3");
    let px = scratch.file("int_sum.rs");
    fs::write(&px, int_src).expect("write int_sum.rs");
    let cx = run_rattle(&["run", px.to_str().unwrap(), "--target", "x86_64", "--json", "--inputs", "1,2,3,4"]);
    let sx = String::from_utf8_lossy(&cx.stdout);
    assert!(cx.status.success(), "rattle x86 failed: {sx} {}", String::from_utf8_lossy(&cx.stderr));
    assert!(sx.contains("\"z3_icf\":true"), "sx={sx}");
    assert!(json_u64(&sx, "trees_balanced").unwrap_or(0) >= 1, "sx={sx}");
    assert_eq!(parse_json_outputs_i32(&sx), vec![10]);

    let pg = scratch.file("int_sum_gpu.rs");
    fs::write(&pg, int_gpu_src).expect("write int_sum_gpu.rs");
    let cg = run_rattle(&["run", pg.to_str().unwrap(), "--target", "agx", "--json", "--inputs", "3"]);
    let sg = String::from_utf8_lossy(&cg.stdout);
    assert!(cg.status.success(), "rattle agx failed: {sg} {}", String::from_utf8_lossy(&cg.stderr));
    assert!(sg.contains("\"z3_icf\":true"), "sg={sg}");
    assert!(json_u64(&sg, "trees_balanced").unwrap_or(0) >= 1, "sg={sg}");

    // 4-leaf unbalanced f32 sum: strict MUST reject, fast-fma MUST balance.
    let f32_src = r#"
pub fn agx_f32_unbal_sum(
    a: &[f32],
    b: &[f32],
    c: &[f32],
    d: &[f32],
    out: &mut [f32],
    gid_x: u32,
) -> f32 {
    let s = ((a[gid_x] + b[gid_x]) + c[gid_x]) + d[gid_x];
    out[gid_x] = s;
    s
}
"#;
    let f_f32 = &parse_rust_module(f32_src).expect("parse f32 sum").functions[0];
    let (strict_art, strict_plan) = compile_grid_rvsdg_to_agx_g14x_opt(f_f32, false).expect("strict f32");
    assert_eq!(strict_plan.trees_balanced, 0, "strict f32 must not reassociate");
    let (fast_art, fast_plan) = compile_grid_rvsdg_to_agx_g14x_opt(f_f32, true).expect("fast f32");
    assert!(fast_plan.trees_balanced >= 1, "fast-fma f32 must balance tree");
    assert_ne!(strict_plan.trees_balanced, fast_plan.trees_balanced);
    assert!(strict_art.peak_live_gprs <= 30 && fast_art.peak_live_gprs <= 30);
    let sr = verify_agx_grid_full(f_f32, &strict_art, f32_src.as_bytes(), AGX_GRID_DEFAULT_SEED, true)
        .expect("verify strict f32");
    let fr = verify_agx_grid_full(&fast_plan.opt_func, &fast_art, f32_src.as_bytes(), AGX_GRID_DEFAULT_SEED, true)
        .expect("verify fast f32");
    assert!(sr.z3_icf && fr.z3_icf);
}

fn make_pipe_kernel(name: &str, in0: &str, in1: &str, out: &str, stencil_off: i64, mul_two: bool) -> Function {
    let mut f = Function::new(name);
    let b0 = add_buf(&mut f, in0, BufAccess::ReadOnly, ElemTy::F32);
    let b1 = add_buf(&mut f, in1, BufAccess::ReadOnly, ElemTy::F32);
    let bout = add_buf(&mut f, out, BufAccess::MutNoAlias, ElemTy::F32);
    let bound = f.add_param("len", ElemTy::U32, ValueDomain::top());
    let gid = f.add_param("gid_x", ElemTy::U32, ValueDomain::top());
    let pred = f.push_node(0, ElemTy::Bool, Op::Cmp(CmpKind::Ult, gid, bound));
    let em = f.push_node(0, ElemTy::MemToken, Op::MemInit);
    let br0 = f.new_region(0, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 0 });
    let bm0 = f.add_region_arg(br0, ElemTy::MemToken, None);
    f.set_results(br0, vec![bm0]);
    let br1 = f.new_region(0, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 1 });
    let bm1 = f.add_region_arg(br1, ElemTy::MemToken, None);
    let idx0 = if stencil_off != 0 {
        let off = f.push_node(br1, ElemTy::U32, Op::ConstInt(stencil_off));
        f.push_node(br1, ElemTy::U32, Op::Add(gid, off))
    } else {
        gid
    };
    let v0 = f.push_node(br1, ElemTy::F32, Op::Load { mem: bm1, buf: b0, idx: idx0 });
    let v1 = f.push_node(br1, ElemTy::F32, Op::Load { mem: bm1, buf: b1, idx: gid });
    let val = if mul_two {
        let prod = f.push_node(br1, ElemTy::F32, Op::Mul(v0, v1));
        f.push_node(br1, ElemTy::F32, Op::Add(prod, v1))
    } else {
        f.push_node(br1, ElemTy::F32, Op::Add(v0, v1))
    };
    let st = f.push_node(br1, ElemTy::MemToken, Op::Store { mem: bm1, buf: bout, idx: gid, val });
    f.set_results(br1, vec![st]);
    let g = f.push_node(
        0,
        ElemTy::MemToken,
        Op::Gamma { pred, inputs: vec![em], branches: vec![br0, br1], output_tys: vec![ElemTy::MemToken] },
    );
    f.regions[br0].kind = RegionKind::GammaBranch { gamma_node: g, branch_idx: 0 };
    f.regions[br1].kind = RegionKind::GammaBranch { gamma_node: g, branch_idx: 1 };
    let p = f.push_node(0, ElemTy::MemToken, Op::Project { owner: g, index: 0 });
    f.set_results(0, vec![p]);
    f.return_tys = vec![ElemTy::MemToken];
    f
}

#[test]
fn t4_cross_kernel_fusion_parity_and_stencil_knockout() {
    let prod = make_pipe_kernel("prod", "a", "b", "mid", 0, false);
    let cons = make_pipe_kernel("cons", "mid", "c", "out", 0, true);
    let fplan = fuse_adjacent_grid_kernels(&prod, &cons, "mid").expect("fuse prod+cons");
    assert_eq!(fplan.after_buf_count, fplan.before_buf_count - 1);
    let (fused_art, cw) = compile_grid_rvsdg_to_agx_g14x_opt(&fplan.fused, false).expect("compile fused");
    assert!(cw.chosen_tile_width >= 1);
    assert!(fused_art.peak_live_gprs <= 30, "peak_live_gprs {} > 30", fused_art.peak_live_gprs);
    let rec = verify_agx_grid_full(&fplan.fused, &fused_art, b"fuse_v0447", AGX_GRID_DEFAULT_SEED, true)
        .expect("verify fused agx");
    assert!(rec.z3_icf);
    assert!(rec.parity_lanes >= 64);

    let prod_art = compile_grid_rvsdg_to_agx_g14x(&prod).expect("compile prod");
    let cons_art = compile_grid_rvsdg_to_agx_g14x(&cons).expect("compile cons");
    let mut rng = 0xF05E_0447_u64;
    let a0: Vec<f32> = (0..64).map(|_| (((splitmix64(&mut rng) & 31) as i32) - 15) as f32 * 0.5).collect();
    let b0: Vec<f32> = (0..64).map(|_| (((splitmix64(&mut rng) & 31) as i32) - 15) as f32 * 0.25).collect();
    let c0: Vec<f32> = (0..64).map(|_| (((splitmix64(&mut rng) & 31) as i32) - 15) as f32 * 0.5).collect();
    let a1: Vec<f32> = a0.iter().map(|v| v + 2.0).collect();

    let d_p = dispatch_64(
        &prod_art.binarch_bytes,
        &[(0, AgxBuffer::from_f32(&a0)), (1, AgxBuffer::from_f32(&b0)), (2, AgxBuffer::from_f32(&[0.0; 64]))],
        &bind_default_uniforms(&prod_art.uniform_params, 64),
    );
    let mid_buf = d_p.buffers[&2].clone();
    let d_c = dispatch_64(
        &cons_art.binarch_bytes,
        &[(0, mid_buf), (1, AgxBuffer::from_f32(&c0)), (2, AgxBuffer::from_f32(&[0.0; 64]))],
        &bind_default_uniforms(&cons_art.uniform_params, 64),
    );
    let seq_out = d_c.buffers[&2].to_u32_vec();

    let fused_u = bind_default_uniforms(&fused_art.uniform_params, 64);
    let d_f0 = dispatch_64(
        &fused_art.binarch_bytes,
        &[
            (0, AgxBuffer::from_f32(&a0)),
            (1, AgxBuffer::from_f32(&b0)),
            (2, AgxBuffer::from_f32(&c0)),
            (3, AgxBuffer::from_f32(&[0.0; 64])),
        ],
        &fused_u,
    );
    let d_f1 = dispatch_64(
        &fused_art.binarch_bytes,
        &[
            (0, AgxBuffer::from_f32(&a1)),
            (1, AgxBuffer::from_f32(&b0)),
            (2, AgxBuffer::from_f32(&c0)),
            (3, AgxBuffer::from_f32(&[0.0; 64])),
        ],
        &fused_u,
    );
    let fused_out0 = d_f0.buffers[&3].to_u32_vec();
    let fused_out1 = d_f1.buffers[&3].to_u32_vec();
    assert_eq!(fused_out0, seq_out, "fused 64-lane output must match prod->cons");
    assert_ne!(fused_out0, fused_out1, "counterfactual input must flip fused output");

    // Negative knockout: stencil load mid[gid_x + 1] must be rejected.
    let stencil_cons = make_pipe_kernel("cons_stencil", "mid", "c", "out", 1, true);
    assert!(fuse_adjacent_grid_kernels(&prod, &stencil_cons, "mid").is_err());
}

#[test]
fn t5_plain_rs_1bit_bipolar_popcnt_auto_lifted_narrow_waist() {
    let src = r#"
pub fn bipolar_popcnt(w: &[u32], x: &[u32], out: &mut [i32]) {
    for i in 0..out.len() {
        out[i] = 32 - 2 * ((w[i] ^ x[i]).count_ones() as i32);
    }
}
"#;
    let module = parse_rust_module(src).expect("parse plain bipolar popcnt");
    let f = &module.functions[0];
    let lift = try_auto_lift_plain_loop_to_gpu(f).expect("auto-lift bipolar popcnt");
    lift.lifted.validate().expect("validate lifted");
    let (art, plan) = compile_grid_rvsdg_to_agx_g14x_opt(&lift.lifted, false).expect("compile popcnt agx");
    assert!(plan.chosen_tile_width >= 1);
    assert!(art.peak_live_gprs <= 30, "peak_live_gprs {} > 30", art.peak_live_gprs);
    let rec = verify_agx_grid_full(&lift.lifted, &art, src.as_bytes(), AGX_GRID_DEFAULT_SEED, true)
        .expect("verify popcnt agx");
    assert!(rec.z3_icf);
    assert!(rec.parity_lanes >= 64);

    let scratch = ScratchDir::new("t5");
    let p = scratch.file("bipolar_popcnt.rs");
    fs::write(&p, src).expect("write bipolar_popcnt.rs");
    let cmd = run_rattle(&["run", p.to_str().unwrap(), "--target", "agx", "--json", "--inputs", "12345"]);
    let stdout = String::from_utf8_lossy(&cmd.stdout);
    let stderr = String::from_utf8_lossy(&cmd.stderr);
    assert!(cmd.status.success(), "rattle run popcnt failed: stdout={stdout} stderr={stderr}");
    assert!(stdout.contains("\"z3_icf\":true"), "stdout={stdout}");
    let cli_outs = parse_json_outputs_i32(&stdout);
    assert_eq!(cli_outs.len(), 64);
    assert!(cli_outs.iter().all(|&v| v == 32), "w==x must yield +32: {cli_outs:?}");

    let mut rng = 0x1B17_0447_u64;
    let mut w_eq = Vec::with_capacity(64);
    let mut x_eq = Vec::with_capacity(64);
    let mut w_inv = Vec::with_capacity(64);
    let mut w_mix = Vec::with_capacity(64);
    for _ in 0..64 {
        let a = splitmix64(&mut rng) as u32;
        let b = splitmix64(&mut rng) as u32;
        w_eq.push(a);
        x_eq.push(a);
        w_inv.push(!a);
        w_mix.push(b);
    }
    let uniforms = bind_default_uniforms(&art.uniform_params, 64);
    let d_eq = dispatch_64(
        &art.binarch_bytes,
        &[(0, AgxBuffer::from_u32(&w_eq)), (1, AgxBuffer::from_u32(&x_eq)), (2, AgxBuffer::from_u32(&[0u32; 64]))],
        &uniforms,
    );
    let d_inv = dispatch_64(
        &art.binarch_bytes,
        &[(0, AgxBuffer::from_u32(&w_inv)), (1, AgxBuffer::from_u32(&x_eq)), (2, AgxBuffer::from_u32(&[0u32; 64]))],
        &uniforms,
    );
    let d_mix = dispatch_64(
        &art.binarch_bytes,
        &[(0, AgxBuffer::from_u32(&w_mix)), (1, AgxBuffer::from_u32(&x_eq)), (2, AgxBuffer::from_u32(&[0u32; 64]))],
        &uniforms,
    );
    let o_eq: Vec<i32> = d_eq.buffers[&2].to_u32_vec().into_iter().map(|u| u as i32).collect();
    let o_inv: Vec<i32> = d_inv.buffers[&2].to_u32_vec().into_iter().map(|u| u as i32).collect();
    let o_mix: Vec<i32> = d_mix.buffers[&2].to_u32_vec().into_iter().map(|u| u as i32).collect();
    assert!(o_eq.iter().all(|&v| v == 32));
    assert!(o_inv.iter().all(|&v| v == -32));
    assert_ne!(o_eq, o_inv);
    assert_ne!(o_eq, o_mix);
    for i in 0..64 {
        let exp = 32 - 2 * ((w_mix[i] ^ x_eq[i]).count_ones() as i32);
        assert_eq!(o_mix[i], exp, "lane {i}");
    }
}

fn ref_spinor_rank2_8x8(packed: u32, x: &[i32], row: u32) -> i32 {
    let u1 = packed & 0xFF;
    let v1 = (packed >> 8) & 0xFF;
    let u2 = (packed >> 16) & 0xFF;
    let v2 = (packed >> 24) & 0xFF;
    let mut d1 = 0i32;
    let mut d2 = 0i32;
    for c in 0..8u32 {
        let s1 = 1 - 2 * (((v1 >> c) & 1) as i32);
        let s2 = 1 - 2 * (((v2 >> c) & 1) as i32);
        d1 = d1.wrapping_add(s1.wrapping_mul(x[c as usize]));
        d2 = d2.wrapping_add(s2.wrapping_mul(x[c as usize]));
    }
    let su1 = 1 - 2 * (((u1 >> row) & 1) as i32);
    let su2 = 1 - 2 * (((u2 >> row) & 1) as i32);
    su1.wrapping_mul(d1).wrapping_add(su2.wrapping_mul(d2))
}

#[test]
fn t6_plain_rs_halfbit_rank2_8x8_spinor_narrow_waist() {
    // 64 ternary weights packed as 4 8-bit sign masks (u1, v1, u2, v2) in 1 u32 (0.5 bit/weight).
    let src = r#"
pub fn spinor_rank2_8x8(packed_w: &[u32], x: &[i32], out: &mut [i32], gid_x: u32) -> i32 {
    let tile = gid_x >> 3u32;
    let r = gid_x & 7u32;
    let base = tile << 3u32;
    let p = packed_w[tile];
    let mut d1 = 0i32;
    let mut d2 = 0i32;
    let x0 = x[base];
    d1 = d1 + (1 - 2 * (((p >> 8u32) & 1u32) as i32)) * x0;
    d2 = d2 + (1 - 2 * (((p >> 24u32) & 1u32) as i32)) * x0;
    let x1 = x[base + 1u32];
    d1 = d1 + (1 - 2 * (((p >> 9u32) & 1u32) as i32)) * x1;
    d2 = d2 + (1 - 2 * (((p >> 25u32) & 1u32) as i32)) * x1;
    let x2 = x[base + 2u32];
    d1 = d1 + (1 - 2 * (((p >> 10u32) & 1u32) as i32)) * x2;
    d2 = d2 + (1 - 2 * (((p >> 26u32) & 1u32) as i32)) * x2;
    let x3 = x[base + 3u32];
    d1 = d1 + (1 - 2 * (((p >> 11u32) & 1u32) as i32)) * x3;
    d2 = d2 + (1 - 2 * (((p >> 27u32) & 1u32) as i32)) * x3;
    let x4 = x[base + 4u32];
    d1 = d1 + (1 - 2 * (((p >> 12u32) & 1u32) as i32)) * x4;
    d2 = d2 + (1 - 2 * (((p >> 28u32) & 1u32) as i32)) * x4;
    let x5 = x[base + 5u32];
    d1 = d1 + (1 - 2 * (((p >> 13u32) & 1u32) as i32)) * x5;
    d2 = d2 + (1 - 2 * (((p >> 29u32) & 1u32) as i32)) * x5;
    let x6 = x[base + 6u32];
    d1 = d1 + (1 - 2 * (((p >> 14u32) & 1u32) as i32)) * x6;
    d2 = d2 + (1 - 2 * (((p >> 30u32) & 1u32) as i32)) * x6;
    let x7 = x[base + 7u32];
    d1 = d1 + (1 - 2 * (((p >> 15u32) & 1u32) as i32)) * x7;
    d2 = d2 + (1 - 2 * (((p >> 31u32) & 1u32) as i32)) * x7;
    let su1 = 1 - 2 * (((p >> r) & 1u32) as i32);
    let su2 = 1 - 2 * (((p >> (r + 16u32)) & 1u32) as i32);
    let y = su1 * d1 + su2 * d2;
    out[gid_x] = y;
    y
}
"#;
    let module = parse_rust_module(src).expect("parse spinor_rank2_8x8");
    let f = &module.functions[0];
    let (art, plan) = compile_grid_rvsdg_to_agx_g14x_opt(f, false).expect("compile spinor agx");
    assert!(plan.chosen_tile_width >= 1);
    assert!(art.peak_live_gprs <= 30, "peak_live_gprs {} > 30", art.peak_live_gprs);
    let rec = verify_agx_grid_full(f, &art, src.as_bytes(), AGX_GRID_DEFAULT_SEED, true)
        .expect("verify spinor agx");
    assert!(rec.z3_icf);
    assert!(rec.parity_lanes >= 64);

    let mut rng = 0x5914_0447_u64;
    let w0: Vec<u32> = (0..8).map(|_| splitmix64(&mut rng) as u32).collect();
    let w1: Vec<u32> = w0.iter().map(|&p| p ^ 0x00FF_00FF).collect();
    let x: Vec<i32> = (0..64).map(|_| ((splitmix64(&mut rng) & 31) as i32) - 15).collect();
    let x_u32: Vec<u32> = x.iter().map(|&v| v as u32).collect();
    let uniforms = bind_default_uniforms(&art.uniform_params, 64);

    let d0 = dispatch_64(
        &art.binarch_bytes,
        &[(0, AgxBuffer::from_u32(&w0)), (1, AgxBuffer::from_u32(&x_u32)), (2, AgxBuffer::from_u32(&[0u32; 64]))],
        &uniforms,
    );
    let d1 = dispatch_64(
        &art.binarch_bytes,
        &[(0, AgxBuffer::from_u32(&w1)), (1, AgxBuffer::from_u32(&x_u32)), (2, AgxBuffer::from_u32(&[0u32; 64]))],
        &uniforms,
    );
    let o0: Vec<i32> = d0.buffers[&2].to_u32_vec().into_iter().map(|u| u as i32).collect();
    let o1: Vec<i32> = d1.buffers[&2].to_u32_vec().into_iter().map(|u| u as i32).collect();
    for gid in 0..64usize {
        let tile = gid >> 3;
        let row = (gid & 7) as u32;
        let base = tile << 3;
        let exp0 = ref_spinor_rank2_8x8(w0[tile], &x[base..base + 8], row);
        let exp1 = ref_spinor_rank2_8x8(w1[tile], &x[base..base + 8], row);
        assert_eq!(o0[gid], exp0, "tile {tile} row {row}");
        assert_eq!(o1[gid], exp1, "cf tile {tile} row {row}");
    }
    assert_ne!(o0, o1, "flipping packed sign masks must change spinor output");
}
