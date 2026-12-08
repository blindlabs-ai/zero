#![forbid(unsafe_code)]

//! Wave `v0.4.12` `W12_A` -- Dimension-Free `O(1)` Inductive `Op::Theta` Lockstep TV Laws.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

use zero::asm::{SelectedClass, compile_x86_64_object, select_function, verify_elf64_object};
use zero::cli::archive::{
    ArchiveEmitReport, EmitArchiveConfig, WholeModuleArchiveConfig, emit_whole_module_archive,
};
use zero::fe::{
    compile_source_via_rustc_mir_permissive, normalize_counted_loops, parse_rust_fn_permissive,
};
use zero::ir::{ArchProfile, ElemTy, EquivWitness, Function, Op, ValueDomain};
use zero::opt::aegraph_elab::{ElabConfig, elaborate_function_with_config};
use zero::opt::chordal_ra::{allocate_registers, apply_pre_ra_collapse};
use zero::opt::scc_inline::{InlineBudget, inline_pure_dag};
use zero::opt::{optimize_function, prove_and_optimize, verify_function};
use zero::tv::TvVerdict;
use zero::tv::alive_slice::{
    AliveSliceConfig, CalleeSummary, SccDagNode, SliceOutcome, summarize_scc_module,
    tarjan_scc_condensation, verify_pass_boundary, verify_scc_with_summaries,
};
use zero::tv::inductive_loop::step_x86::is_main_and_tail_plan;
use zero::tv::inductive_loop::{Z3Pool, verify_theta_inductive_o1};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
static TEST_SERIAL: Mutex<()> = Mutex::new(());

fn lock_serial() -> MutexGuard<'static, ()> {
    match TEST_SERIAL.lock() {
        Ok(g) => g,
        Err(e) => e.into_inner(),
    }
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("zero_v0412_{tag}_{}_{}", std::process::id(), id));
        fs::create_dir_all(&path).expect("mkdir tmp");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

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
"#;

const TORIN_LAYOUT_SRC: &str = r#"
pub fn clamp_bound(val: f32, lo: f32, hi: f32) -> f32 {
    if val < lo {
        lo
    } else if val > hi {
        hi
    } else {
        val
    }
}

pub fn resolve_axis(pref: f32, lo: f32, hi: f32, avail: f32, grow: f32) -> f32 {
    let slack = if avail > pref { avail - pref } else { 0.0f32 };
    let target = pref + grow * slack;
    clamp_bound(target, lo, hi)
}

pub fn merge_area(w: f32, h: f32, pad_x: f32, pad_y: f32) -> f32 {
    let eff_w = if w + pad_x > 0.0f32 {
        w + pad_x
    } else {
        0.0f32
    };
    let eff_h = if h + pad_y > 0.0f32 {
        h + pad_y
    } else {
        0.0f32
    };
    eff_w * eff_h
}

/// @zero
/// @domain n: 0..=4096
pub fn torin_layout_pass(rects: &[f32], bounds: &[f32], out_areas: &mut [f32], n: usize) -> f32 {
    let mut limit = n;
    if limit > 4096usize {
        limit = 4096usize;
    }
    let mut total = 0.0f32;
    for i in 0..limit {
        let base = i * 4usize;
        if i < out_areas.len() && base + 3usize < rects.len() && base + 3usize < bounds.len() {
            let min_w = rects[base];
            let max_w = rects[base + 1usize];
            let pref_w = rects[base + 2usize];
            let raw_h = rects[base + 3usize];
            let avail = bounds[base];
            let pad_x = bounds[base + 1usize];
            let pad_y = bounds[base + 2usize];
            let grow = bounds[base + 3usize];
            let w = resolve_axis(pref_w, min_w, max_w, avail, grow);
            let h_cap = if avail > 1.0f32 { avail } else { 1.0f32 };
            let h = clamp_bound(raw_h, 1.0f32, h_cap);
            let area = merge_area(w, h, pad_x, pad_y);
            out_areas[i] = area;
            total += area;
        }
    }
    total
}
"#;

const CHACHA_STREAM_SRC: &str = r#"
pub fn arx_rot16(x: u32) -> u32 {
    (x << 16u32) | (x >> 16u32)
}

pub fn arx_rot12(x: u32) -> u32 {
    (x << 12u32) | (x >> 20u32)
}

pub fn arx_rot8(x: u32) -> u32 {
    (x << 8u32) | (x >> 24u32)
}

pub fn arx_rot7(x: u32) -> u32 {
    (x << 7u32) | (x >> 25u32)
}

pub fn qr_mix_d(a: u32, b: u32, d: u32) -> u32 {
    arx_rot16(d ^ a.wrapping_add(b))
}

pub fn qr_mix_b(b: u32, c: u32, d1: u32) -> u32 {
    arx_rot12(b ^ c.wrapping_add(d1))
}

pub fn qr_mix_d2(a1: u32, b1: u32, d1: u32) -> u32 {
    arx_rot8(d1 ^ a1.wrapping_add(b1))
}

pub fn qr_mix_b2(b1: u32, c1: u32, d2: u32) -> u32 {
    arx_rot7(b1 ^ c1.wrapping_add(d2))
}

pub fn chacha_word_round(s0: u32, s1: u32, s2: u32, s3: u32) -> u32 {
    let a1 = s0.wrapping_add(s1);
    let d1 = qr_mix_d(s0, s1, s3);
    let c1 = s2.wrapping_add(d1);
    let b1 = qr_mix_b(s1, s2, d1);
    let a2 = a1.wrapping_add(b1);
    let d2 = qr_mix_d2(a1, b1, d1);
    let c2 = c1.wrapping_add(d2);
    let b2 = qr_mix_b2(b1, c1, d2);
    a2 ^ b2 ^ c2 ^ d2
}

/// @zero
/// @domain n: 0..=4096
pub fn chacha_stream_pass(
    in_words: &[u32],
    key_words: &[u32],
    out_words: &mut [u32],
    n: usize,
    nonce0: u32,
    nonce1: u32,
) -> u32 {
    let mut limit = n;
    if in_words.len() < limit {
        limit = in_words.len();
    }
    if key_words.len() < limit {
        limit = key_words.len();
    }
    if out_words.len() < limit {
        limit = out_words.len();
    }
    let mut chk = 0u32;
    let mut state = 0x6170_7865u32 ^ nonce0;
    for i in 0..limit {
        let kw = key_words[i];
        let s0 = state ^ 0x3320_646Eu32;
        let s1 = kw;
        let s2 = nonce0.wrapping_add(i as u32);
        let s3 = nonce1 ^ (kw >> 1u32);
        let ks = chacha_word_round(s0, s1, s2, s3);
        let cipher = in_words[i] ^ ks;
        out_words[i] = cipher;
        state = ks.wrapping_add(0x7962_2D32u32);
        chk ^= cipher;
    }
    chk
}
"#;

fn compile_inlined_kernel(
    tag: &str,
    src: &str,
    fn_name: &str,
) -> (Function, EquivWitness, Vec<u8>) {
    let mut m = compile_source_via_rustc_mir_permissive(tag, src).expect("rustc mir");
    let fid = m
        .functions
        .iter()
        .position(|f| f.name == fn_name)
        .expect("find fn");
    m.entry = fid;
    let _ = inline_pure_dag(&mut m, fid, InlineBudget::default()).expect("inline_pure_dag");
    let pre = m.functions[fid].clone();
    assert!(
        !pre.nodes
            .iter()
            .any(|n| matches!(n.op, Op::HostEffect { .. }))
    );
    let _ = verify_function(&pre).expect("verify pre");
    let elab = elaborate_function_with_config(&pre, ElabConfig::default()).expect("elab");
    let elab_fix = verify_function(&elab.func).expect("verify elab");
    let mut cur = optimize_function(&elab.func, &elab_fix)
        .map(|o| o.func)
        .unwrap_or(elab.func);
    apply_pre_ra_collapse(&mut cur, None, None);
    let cur_fix = verify_function(&cur).expect("verify collapsed");
    let reg_map = allocate_registers(&cur, PROF).expect("allocate_registers");
    let lf = select_function(&cur, Some(&cur_fix.witness), Some(&reg_map), PROF).expect("select");
    let obj = compile_x86_64_object(&lf).expect("compile_x86_64_object");
    verify_elf64_object(&obj.elf_bytes).expect("elf");
    (cur, obj.witness, obj.code_bytes)
}

fn run_whole_module_tv(tag: &str, src_text: &str, fn_name: &str) -> ArchiveEmitReport {
    let dir = TempDir::new(tag);
    let src_dir = dir.path.join("src");
    let out_dir = dir.path.join("out");
    fs::create_dir_all(&src_dir).expect("mkdir src");
    fs::create_dir_all(&out_dir).expect("mkdir out");
    let src_path = src_dir.join("kernels.rs");
    fs::write(&src_path, src_text).expect("write kernel src");
    let cfg = WholeModuleArchiveConfig::from_base(EmitArchiveConfig {
        src: src_path,
        out_dir,
        lib_name: tag.to_owned(),
        verify_tv: true,
        cargo_directives: false,
        fn_filter: vec![fn_name.to_owned()],
    })
    .with_interproc_inline(true);
    emit_whole_module_archive(&cfg)
        .unwrap_or_else(|e| panic!("{tag} ({fn_name}) whole-module --tv failed: {e}"))
}

#[test]
fn law1_live_image_pipe_o1_across_n_and_mutation_kill() {
    let _serial = lock_serial();
    let (base_ir, witness, bytes) =
        compile_inlined_kernel("img_pipe", IMAGE_PIPE_SRC, "image_pipe_pass");
    assert!(
        base_ir
            .nodes
            .iter()
            .any(|n| matches!(n.op, Op::Theta { .. }))
    );

    let pool = Z3Pool::new(None, 5_000).expect("z3 pool");
    let t_sym = Instant::now();
    let rep_sym = verify_theta_inductive_o1(&base_ir, &witness, &bytes, &pool)
        .expect("verify_theta_inductive_o1(symbolic N)");
    let sym_ms = t_sym.elapsed().as_millis();
    assert_eq!(rep_sym.verdict, TvVerdict::ProvenEquivalent);
    assert!(sym_ms < 5_000, "took {sym_ms} ms");

    let mut const_n_nodes: Option<usize> = None;
    for n_const in [8i128, 64, 4096] {
        let mut ir_n = base_ir.clone();
        let n_param_idx = ir_n.params.iter().position(|p| p.name == "n").expect("n");
        let n_dom = ValueDomain::range(n_const, n_const);
        ir_n.params[n_param_idx].domain = n_dom;
        let n_arg_id = ir_n.regions[ir_n.root_region].arguments[n_param_idx];
        ir_n.nodes[n_arg_id].domain_hint = Some(n_dom);

        pool.refresh_deadline();
        let t_n = Instant::now();
        let rep_n = verify_theta_inductive_o1(&ir_n, &witness, &bytes, &pool)
            .unwrap_or_else(|e| panic!("N={n_const} failed: {e}"));
        let n_ms = t_n.elapsed().as_millis();
        assert_eq!(rep_n.verdict, TvVerdict::ProvenEquivalent);
        assert!(n_ms < 5_000, "N={n_const} took {n_ms} ms");
        assert!(rep_n.smt_node_count <= rep_sym.smt_node_count);
        match const_n_nodes {
            Some(prev) => assert_eq!(rep_n.smt_node_count, prev),
            None => const_n_nodes = Some(rep_n.smt_node_count),
        }
    }

    pool.refresh_deadline();
    let mut mutated = bytes.clone();
    let mid = mutated.len() / 2;
    mutated[mid] ^= 0x01;
    assert_ne!(mutated, bytes);
    if let Ok(r) = verify_theta_inductive_o1(&base_ir, &witness, &mutated, &pool) {
        assert_ne!(r.verdict, TvVerdict::ProvenEquivalent);
    }
}

#[test]
fn law2_live_torin_and_chacha_whole_module_tv_under_5s() {
    let _serial = lock_serial();
    let t_torin_wm = Instant::now();
    let torin_wm = run_whole_module_tv("torin_tv", TORIN_LAYOUT_SRC, "torin_layout_pass");
    let torin_wm_ms = t_torin_wm.elapsed().as_millis();
    assert!(torin_wm.tcb_verified);
    assert_eq!(torin_wm.bundle.kernels[0].proof_tier, "float-approx-safety");
    assert!(torin_wm_ms < 5_000, "torin took {torin_wm_ms} ms");

    let (torin_ir, torin_w, torin_bytes) =
        compile_inlined_kernel("torin_mut", TORIN_LAYOUT_SRC, "torin_layout_pass");
    let pool = Z3Pool::new(None, 5_000).expect("z3 pool");
    let rep_t =
        verify_theta_inductive_o1(&torin_ir, &torin_w, &torin_bytes, &pool).expect("torin O(1) tv");
    assert_eq!(rep_t.verdict, TvVerdict::ProvenEquivalent);
    pool.refresh_deadline();
    let mut mut_torin = torin_bytes.clone();
    let t_mid = mut_torin.len() / 2;
    mut_torin[t_mid] ^= 0x01;
    assert_ne!(mut_torin, torin_bytes);
    if let Ok(r) = verify_theta_inductive_o1(&torin_ir, &torin_w, &mut_torin, &pool) {
        assert_ne!(r.verdict, TvVerdict::ProvenEquivalent);
    }

    let t_chacha = Instant::now();
    let chacha_wm = run_whole_module_tv("chacha_tv", CHACHA_STREAM_SRC, "chacha_stream_pass");
    let chacha_ms = t_chacha.elapsed().as_millis();
    assert!(chacha_wm.tcb_verified);
    assert_eq!(chacha_wm.bundle.kernels[0].proof_tier, "bit-exact-qfbv");
    assert!(chacha_ms < 5_000, "chacha took {chacha_ms} ms");
}

#[test]
fn law3_live_packed_f32x8_main_and_tail_i2_and_mutation_kill() {
    let _serial = lock_serial();
    let packed_src = r#"
pub fn packed_f32_clamp_scale(
    src: &[f32; 12],
    dst: &mut [f32; 12],
    scale: f32,
    min_v: f32,
    max_v: f32,
) {
    let mut i = 0usize;
    while i < 12usize {
        let mut v = src[i] * scale;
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
    let mut func = parse_rust_fn_permissive(packed_src).expect("parse packed f32");
    normalize_counted_loops(&mut func);
    func.validate().expect("validate packed f32");
    let opt = prove_and_optimize(&func, PROF).expect("prove_and_optimize");
    let opt_ir = &opt.optimized.func;
    let lf = select_function(
        opt_ir,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        PROF,
    )
    .expect("select_function");
    assert_eq!(lf.primary_class, SelectedClass::VecF32x8);
    assert!(lf.packed_info.is_some() && lf.has_theta);

    let obj = compile_x86_64_object(&lf).expect("compile_x86_64_object");
    verify_elf64_object(&obj.elf_bytes).expect("verify elf");
    let code_len = if obj.witness.layout.code_len > 0 {
        obj.witness.layout.code_len
    } else {
        obj.code_bytes.len()
    };
    assert!(
        is_main_and_tail_plan(&obj.code_bytes, code_len).expect("discover_x86_loops"),
        "expected MainAndTail plan for packed f32x8"
    );

    let pool = Z3Pool::new(None, 5_000).expect("z3 pool");
    let t0 = Instant::now();
    let rep = verify_theta_inductive_o1(opt_ir, &obj.witness, &obj.code_bytes, &pool)
        .expect("verify_theta_inductive_o1(f32x8)");
    let elapsed_ms = t0.elapsed().as_millis();
    assert_eq!(rep.verdict, TvVerdict::ProvenEquivalent);
    assert!(elapsed_ms < 5_000, "f32x8 I2 took {elapsed_ms} ms");

    pool.refresh_deadline();
    let mut mutated = obj.code_bytes.clone();
    let mid = mutated.len() / 2;
    mutated[mid] ^= 0x01;
    assert_ne!(mutated, obj.code_bytes);
    if let Ok(r) = verify_theta_inductive_o1(opt_ir, &obj.witness, &mutated, &pool) {
        assert_ne!(r.verdict, TvVerdict::ProvenEquivalent);
    }
}

fn mk_alive_u64_fn(
    name: &str,
    params: &[(&str, ElemTy, ValueDomain)],
    build: impl FnOnce(&mut Function, &[usize]) -> usize,
) -> Function {
    let mut f = Function::new(name);
    let ps: Vec<usize> = params
        .iter()
        .map(|(n, ty, dom)| f.add_param(*n, *ty, *dom))
        .collect();
    f.return_tys = vec![ElemTy::U64];
    let out = build(&mut f, &ps);
    f.regions[0].results.push(out);
    f
}

#[test]
fn law4_alive_slice_summary_scc_nonvacuity_and_z3pool_routing() {
    let _serial = lock_serial();
    let cfg = AliveSliceConfig::default();
    let dom = ValueDomain::range(0, 100);
    let ret_dom = ValueDomain::range(1, 101);

    let leaf_src = mk_alive_u64_fn("leaf_src", &[("x", ElemTy::U64, dom)], |f, p| {
        let c1 = f.push_node(0, ElemTy::U64, Op::ConstInt(1));
        f.push_node(0, ElemTy::U64, Op::Add(p[0], c1))
    });
    let leaf_tgt = leaf_src.clone();

    let caller_src = mk_alive_u64_fn("caller_src", &[("x", ElemTy::U64, dom)], |f, p| {
        let c0 = f.push_node(0, ElemTy::MemToken, Op::MemInit);
        let call = f.push_node(
            0,
            ElemTy::U64,
            Op::HostEffect {
                mem: c0,
                op_tag: 10,
                args: vec![p[0]],
            },
        );
        let c2 = f.push_node(0, ElemTy::U64, Op::ConstInt(2));
        f.push_node(0, ElemTy::U64, Op::Add(call, c2))
    });
    let caller_good = mk_alive_u64_fn("caller_good", &[("x", ElemTy::U64, dom)], |f, p| {
        let c0 = f.push_node(0, ElemTy::MemToken, Op::MemInit);
        let call = f.push_node(
            0,
            ElemTy::U64,
            Op::HostEffect {
                mem: c0,
                op_tag: 10,
                args: vec![p[0]],
            },
        );
        let c1a = f.push_node(0, ElemTy::U64, Op::ConstInt(1));
        let c1b = f.push_node(0, ElemTy::U64, Op::ConstInt(1));
        let t = f.push_node(0, ElemTy::U64, Op::Add(call, c1a));
        f.push_node(0, ElemTy::U64, Op::Add(t, c1b))
    });
    let caller_sin = mk_alive_u64_fn("caller_sin", &[("x", ElemTy::U64, dom)], |f, p| {
        let c0 = f.push_node(0, ElemTy::MemToken, Op::MemInit);
        let call = f.push_node(
            0,
            ElemTy::U64,
            Op::HostEffect {
                mem: c0,
                op_tag: 10,
                args: vec![p[0]],
            },
        );
        let c3 = f.push_node(0, ElemTy::U64, Op::ConstInt(3));
        f.push_node(0, ElemTy::U64, Op::Add(call, c3))
    });

    let dag_good = vec![
        SccDagNode {
            op_tag: 10,
            src: leaf_src.clone(),
            tgt: leaf_tgt.clone(),
            callees: vec![],
            return_domains: vec![ret_dom],
        },
        SccDagNode {
            op_tag: 11,
            src: caller_src.clone(),
            tgt: caller_good,
            callees: vec![10],
            return_domains: vec![ValueDomain::range(3, 103)],
        },
    ];
    let sccs = tarjan_scc_condensation(&dag_good).expect("tarjan sccs");
    assert_eq!(sccs.len(), 2);
    assert!(!sccs[0].is_cyclic && !sccs[1].is_cyclic);
    assert_eq!(sccs[0].op_tags, vec![10]);

    let mod_sum = summarize_scc_module(&dag_good, &cfg).expect("summarize_scc_module");
    assert!(mod_sum.cyclic_tags.is_empty());
    let sum10: &CalleeSummary = &mod_sum.summaries[&10];
    assert!(sum10.is_pure_dag && !sum10.is_cyclic);

    let rep_good = verify_scc_with_summaries(&dag_good, &cfg).expect("verify good scc");
    assert!(rep_good.all_proven);

    let dag_sin = vec![
        SccDagNode {
            op_tag: 10,
            src: leaf_src.clone(),
            tgt: leaf_tgt.clone(),
            callees: vec![],
            return_domains: vec![ret_dom],
        },
        SccDagNode {
            op_tag: 11,
            src: caller_src,
            tgt: caller_sin,
            callees: vec![10],
            return_domains: vec![ValueDomain::range(3, 103)],
        },
    ];
    let rep_sin = verify_scc_with_summaries(&dag_sin, &cfg).expect("verify sin scc");
    assert!(!rep_sin.all_proven);
    assert!(rep_sin.first_counterexample.is_some());
    assert_ne!(rep_good.all_proven, rep_sin.all_proven);

    let dag_cycle = vec![
        SccDagNode {
            op_tag: 1,
            src: leaf_src.clone(),
            tgt: leaf_tgt.clone(),
            callees: vec![2],
            return_domains: vec![ret_dom],
        },
        SccDagNode {
            op_tag: 2,
            src: leaf_src.clone(),
            tgt: leaf_tgt.clone(),
            callees: vec![1],
            return_domains: vec![ret_dom],
        },
    ];
    let cyc_sccs = tarjan_scc_condensation(&dag_cycle).expect("cycle tarjan");
    assert_eq!(cyc_sccs.len(), 1);
    assert!(cyc_sccs[0].is_cyclic);
    let cyc_sum = summarize_scc_module(&dag_cycle, &cfg).expect("cycle summary");
    assert_eq!(cyc_sum.cyclic_tags.len(), 2);
    assert!(cyc_sum.summaries[&1].is_cyclic && !cyc_sum.summaries[&1].is_pure_dag);
    assert!(verify_scc_with_summaries(&dag_cycle, &cfg).is_err());

    let vac_dom = ValueDomain::empty();
    let vac_src = mk_alive_u64_fn("vac_src", &[("x", ElemTy::U64, vac_dom)], |_, p| p[0]);
    let vac_tgt = mk_alive_u64_fn("vac_tgt", &[("x", ElemTy::U64, vac_dom)], |f, p| {
        let c9 = f.push_node(0, ElemTy::U64, Op::ConstInt(9));
        f.push_node(0, ElemTy::U64, Op::Add(p[0], c9))
    });
    let vac_res = verify_pass_boundary(&vac_src, &vac_tgt, &cfg);
    assert!(
        vac_res.is_err(),
        "contradictory/empty pre_src /\\ pre_tgt must fail closed, got {vac_res:?}"
    );
    let ok_res = verify_pass_boundary(&leaf_src, &leaf_tgt, &cfg).expect("non-vacuous leaf");
    assert!(matches!(ok_res, SliceOutcome::ProvenEquivalent { .. }));
}

fn count_own_z3_children() -> usize {
    let my_ppid = format!("PPid:\t{}", std::process::id());
    let Ok(entries) = fs::read_dir("/proc") else {
        return 0;
    };
    let mut count = 0usize;
    for entry in entries.flatten() {
        let fname = entry.file_name();
        let name = fname.to_string_lossy();
        if !name.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(status) = fs::read_to_string(entry.path().join("status")) else {
            continue;
        };
        let mut is_z3 = false;
        let mut is_child = false;
        for line in status.lines() {
            if line == "Name:\tz3" {
                is_z3 = true;
            } else if line == my_ppid {
                is_child = true;
            }
        }
        if is_z3 && is_child {
            count += 1;
        }
    }
    count
}

#[test]
fn law5_z3_pool_1ms_fail_closed_and_zero_proc_leaks() {
    let _serial = lock_serial();
    {
        let warm = Z3Pool::new(None, 5_000).expect("warm pool");
        warm.warm_and_refresh().expect("warm");
        let sat = warm
            .check_slices_push_pop(
                "(declare-const x (_ BitVec 64))\n",
                &["(= x (_ bv7 64))".to_owned()],
                false,
            )
            .expect("sat");
        assert!(matches!(sat, TvVerdict::Counterexample(_)));
    }

    let tiny = Z3Pool::new(None, 1).expect("1ms pool");
    let timeout_verdict = tiny
        .check_slices_push_pop(
            "(declare-const x (_ BitVec 64))\n",
            &["(= x (_ bv7 64))".to_owned()],
            false,
        )
        .expect("1ms verdict");
    assert_eq!(timeout_verdict, TvVerdict::Unknown("timeout".to_owned()));
    assert_eq!(tiny.idle_sessions(), 0);

    let (base_ir, witness, bytes) =
        compile_inlined_kernel("img_1ms", IMAGE_PIPE_SRC, "image_pipe_pass");
    let rep = verify_theta_inductive_o1(&base_ir, &witness, &bytes, &tiny).expect("1ms theta");
    assert_eq!(rep.verdict, TvVerdict::Unknown("timeout".to_owned()));
    assert_eq!(tiny.idle_sessions(), 0);
    drop(tiny);

    let wait_start = Instant::now();
    while count_own_z3_children() > 0 && wait_start.elapsed().as_secs() < 15 {
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
    let after = count_own_z3_children();
    assert_eq!(after, 0, "leaked z3 child processes detected in /proc");
}
