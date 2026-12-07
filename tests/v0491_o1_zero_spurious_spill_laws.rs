#![forbid(unsafe_code)]

//! Gate `G-O1`: `v0.4.9.1` Lane `O_1` Zero-Spurious-Spill Pre-RA Laws.
//!
//! 1. Ershov / Sethi-Ullman heavy-first DAG scheduling (`0` spills vs naive DFS `Err`).
//! 2. Offset sink-to-use + outer-to-inner dedup (`15`-GPR `Theta` `Ok` vs `Err` + SplitMix64 parity).
//! 3. `torin_layout` `--whole-module` (`calls_eliminated > 0`, `0` spills vs depth-0 fallback `Err`).
//! 4. Irreducible `16`-clique Pigeonhole honesty (`Theta` fails closed `Err`, cold root `spills >= 2`).

#[path = "common/rng.rs"]
mod rng;

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use rng::splitmix64;
use zero::asm::{compile_x86_64_object, select_function};
use zero::cli::archive::{EmitArchiveConfig, WholeModuleArchiveConfig, emit_whole_module_archive};
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, CmpKind, DangerSignal, ElemTy, Function, Op, RegionKind,
    RvsdgModule, ValueDomain,
};
use zero::opt::chordal_ra::{
    allocate_registers, apply_pre_ra_collapse, compute_region_ershov_numbers,
    schedule_region_ershov,
};
use zero::opt::verify_function;
use zero::tcb::verify_all;

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("zero_v0491_o1_{tag}_{}_{id}", std::process::id()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn eval_i64(func: &Function, args: &[i64], bufs: &mut [Vec<i64>]) -> i64 {
    let out = func
        .eval(args, bufs)
        .unwrap_or_else(|e| panic!("eval `{}` failed: {e:?}", func.name));
    out[0]
}

/// Builds a pure right-heavy DAG inside a `ThetaBody`:
/// `left` is a single leaf (`E = 1`), while `right` has `E = 4` (built from 8 live values
/// via a balanced tree, evaluated BEFORE `left` under Ershov but AFTER `left` under naive DFS).
/// Also stacks 5 additional live state variables so naive left-first order spills (> 14 GPRs)
/// whereas Ershov scheduling fits inside 14 GPRs with 0 spills.
fn build_asymmetric_ershov_theta_kernel() -> Function {
    let mut f = Function::new("asymmetric_ershov_dag");
    f.return_tys = vec![ElemTy::U64];
    let n = f.add_param("n", ElemTy::U64, ValueDomain::range(1, 16));
    let mut base_params = Vec::new();
    for i in 0..4 {
        base_params.push(f.add_param(
            &format!("p{i}"),
            ElemTy::U64,
            ValueDomain::range(0, 1_000_000),
        ));
    }

    let r = f.root_region;
    let c0 = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
    let c1 = f.push_node(r, ElemTy::U64, Op::ConstInt(1));

    let tb = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let ti = f.add_region_arg(tb, ElemTy::U64, None);
    let tacc = f.add_region_arg(tb, ElemTy::U64, None);
    let mut st_args = Vec::new();
    for _ in 0..4 {
        st_args.push(f.add_region_arg(tb, ElemTy::U64, None));
    }

    // Left arm (cheap, E=1): `left = st_args[0] ^ st_args[1]`, then `left_deep`?
    // Actually build two independent subtrees `cheap_a` (4 leaves) and `heavy_b` (8 leaves),
    // scheduled in reverse (cheap first, heavy second) so naive order keeps `cheap_a` AND
    // intermediate nodes of `heavy_b` live simultaneously, overflowing the GPR pool.
    let mut cheap_leaves = Vec::new();
    for i in 0..4i64 {
        let k = f.push_node(tb, ElemTy::U64, Op::ConstInt(17 + i * 5));
        cheap_leaves.push(f.push_node(tb, ElemTy::U64, Op::Add(st_args[0], k)));
    }
    let cheap_l = f.push_node(
        tb,
        ElemTy::U64,
        Op::BitXor(cheap_leaves[0], cheap_leaves[1]),
    );
    let cheap_r = f.push_node(
        tb,
        ElemTy::U64,
        Op::BitXor(cheap_leaves[2], cheap_leaves[3]),
    );
    let cheap_root = f.push_node(tb, ElemTy::U64, Op::Add(cheap_l, cheap_r));

    // Heavy right subtree: 16 independent leaves -> E = 5 (needs 5 regs internally).
    let mut h_lvl0 = Vec::with_capacity(16);
    for i in 0..16i64 {
        let k = f.push_node(tb, ElemTy::U64, Op::ConstInt(101 + i * 7));
        let base = st_args[(i as usize) % 4];
        let v = f.push_node(tb, ElemTy::U64, Op::Add(base, k));
        let m = f.push_node(tb, ElemTy::U64, Op::BitXor(v, ti));
        h_lvl0.push(m);
    }
    let mut cur = h_lvl0;
    let mut round = 0usize;
    while cur.len() > 1 {
        let mut next = Vec::with_capacity(cur.len() / 2);
        for pair in cur.chunks_exact(2) {
            let op = if round % 2 == 0 {
                Op::Add(pair[0], pair[1])
            } else {
                Op::BitXor(pair[0], pair[1])
            };
            next.push(f.push_node(tb, ElemTy::U64, op));
        }
        cur = next;
        round += 1;
    }
    let heavy_root = cur[0];

    // Naive DFS order already emitted `cheap_root` BEFORE `heavy_root` (`Add(cheap_root, heavy_root)`),
    // and keeps all 16 `h_lvl0` leaves alive before folding!
    let combined = f.push_node(tb, ElemTy::U64, Op::Add(cheap_root, heavy_root));
    let next_acc = f.push_node(tb, ElemTy::U64, Op::Add(tacc, combined));
    let next_i = f.push_node(tb, ElemTy::U64, Op::Add(ti, c1));
    let cond = f.push_node(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, n));
    let next_s0 = f.push_node(tb, ElemTy::U64, Op::Add(st_args[0], c1));
    let next_s1 = f.push_node(tb, ElemTy::U64, Op::Add(st_args[1], c1));
    let next_s2 = f.push_node(tb, ElemTy::U64, Op::Add(st_args[2], c1));
    let next_s3 = f.push_node(tb, ElemTy::U64, Op::Add(st_args[3], c1));
    f.set_results(
        tb,
        vec![cond, next_i, next_acc, next_s0, next_s1, next_s2, next_s3],
    );

    let mut inputs = vec![c0, c0];
    inputs.extend(base_params);
    let output_tys = vec![ElemTy::U64; inputs.len()];
    let theta = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Theta {
            inputs,
            body: tb,
            output_tys,
        },
    );
    f.regions[tb].kind = RegionKind::ThetaBody { theta_node: theta };
    let proj = f.push_node(
        r,
        ElemTy::U64,
        Op::Project {
            owner: theta,
            index: 1,
        },
    );
    f.set_results(r, vec![proj]);
    f.validate().expect("valid asymmetric ershov kernel");
    f
}

/// Law 1: Ershov heavy-first DAG scheduling collapses a 16-leaf `Theta` tree
/// from `Err(RegisterSpill)` (naive breadth/left-first order) to `Ok` (`0` spills),
/// with SplitMix64 64-seed bit-exact parity.
#[test]
fn law1_ershov_heavy_first_eliminates_spurious_spill() {
    let orig = build_asymmetric_ershov_theta_kernel();
    let naive_res = allocate_registers(&orig, PROF);
    assert!(
        matches!(naive_res, Err(DangerSignal::RegisterSpill { .. })),
        "SIN baseline: naive left-first schedule must spill (> 14 GPRs), got {naive_res:?}"
    );

    let mut opt = orig.clone();
    let tb = opt
        .regions
        .iter()
        .find(|r| matches!(r.kind, RegionKind::ThetaBody { .. }))
        .expect("theta body")
        .id;
    let ershov = compute_region_ershov_numbers(&opt, tb);
    assert!(
        ershov.iter().copied().max().unwrap_or(0) >= 4,
        "Ershov numbers must reflect heavy subtree depth"
    );
    schedule_region_ershov(&mut opt, tb);
    opt.validate().expect("ershov-scheduled IR remains valid");

    let opt_res = allocate_registers(&opt, PROF);
    assert_ne!(
        opt_res.is_ok(),
        naive_res.is_ok(),
        "GOOD vs. SIN: Ershov scheduling must turn RegisterSpill into Ok"
    );
    let rm = opt_res.expect("Ershov schedule must allocate without spill");
    assert_eq!(rm.spills, 0);
    assert_eq!(rm.hot_spills, 0);

    // 64-seed SplitMix64 bit-exact parity + TCB verification.
    let mut seed = 0x5EED_0491_0001u64;
    for _ in 0..64 {
        let n = ((splitmix64(&mut seed) % 8) + 1) as i64;
        let args: Vec<i64> = std::iter::once(n)
            .chain((0..4).map(|_| (splitmix64(&mut seed) % 10_000) as i64))
            .collect();
        assert_eq!(
            eval_i64(&orig, &args, &mut []),
            eval_i64(&opt, &args, &mut [])
        );
    }
    let fix = verify_function(&opt).expect("verify_function");
    let lowered = select_function(&opt, Some(&fix.witness), Some(&rm), PROF).expect("select");
    let obj = compile_x86_64_object(&lowered).expect("compile x86_64");
    verify_all(
        &RvsdgModule::single(opt.clone()),
        &RvsdgModule::single(opt),
        &fix.witness,
        &Default::default(),
        &obj.witness,
    )
    .expect("TCB verify_all");
}

/// Builds a `Theta` + `GammaBranch` memory kernel hitting an exact 8-clique > 7 GPR pool
/// (matching the 3-buf + 3-SliceLen + RBP + 3 overlapping offsets + outer invariant `limit` pattern).
fn build_offset_and_invariant_theta_kernel() -> Function {
    let mut f = Function::new("offset_invariant_15gpr_theta");
    f.return_tys = vec![ElemTy::U64];
    let add_b = |f: &mut Function, name: &str, access: BufAccess, ag: u16| -> u8 {
        let id = f.add_buf(BufDecl {
            id: 0,
            name: name.to_owned(),
            access,
            elem_ty: ElemTy::U64,
            lanes: 0,
            static_len: None,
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
    let b0 = add_b(&mut f, "a", BufAccess::ReadOnly, 0);
    let b1 = add_b(&mut f, "b", BufAccess::ReadOnly, 1);
    let b2 = add_b(&mut f, "out", BufAccess::MutNoAlias, 2);
    let n = f.add_param("n", ElemTy::U64, ValueDomain::range(1, 16));

    let r = f.root_region;
    let l0 = f.push_node(r, ElemTy::U64, Op::SliceLen(b0));
    let l1 = f.push_node(r, ElemTy::U64, Op::SliceLen(b1));
    let l2 = f.push_node(r, ElemTy::U64, Op::SliceLen(b2));
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let c0 = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
    let c1 = f.push_node(r, ElemTy::U64, Op::ConstInt(1));
    let c4 = f.push_node(r, ElemTy::U64, Op::ConstInt(4));
    let outer_limit = f.push_node(r, ElemTy::U64, Op::Add(n, c0));

    let need_elems = f.push_node(r, ElemTy::U64, Op::Add(outer_limit, c4));
    let ok0 = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Ule, need_elems, l0));
    let ok1 = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Ule, need_elems, l1));
    let ok2 = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Ule, outer_limit, l2));
    let ok01 = f.push_node(r, ElemTy::Bool, Op::BitAnd(ok0, ok1));
    let ok_all = f.push_node(r, ElemTy::Bool, Op::BitAnd(ok01, ok2));

    let g_false = f.new_region(
        r,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let gf_acc = f.add_region_arg(g_false, ElemTy::U64, None);
    let gf_mem = f.add_region_arg(g_false, ElemTy::MemToken, None);
    f.set_results(g_false, vec![gf_acc, gf_mem]);

    let g_true = f.new_region(
        r,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let gt_acc = f.add_region_arg(g_true, ElemTy::U64, None);
    let gt_mem = f.add_region_arg(g_true, ElemTy::MemToken, None);

    let tb = f.new_region(g_true, RegionKind::ThetaBody { theta_node: 0 });
    let t_lim = f.add_region_arg(tb, ElemTy::U64, None);
    let t_i = f.add_region_arg(tb, ElemTy::U64, None);
    let t_acc = f.add_region_arg(tb, ElemTy::U64, None);
    let t_mem = f.add_region_arg(tb, ElemTy::MemToken, None);

    let base = t_i;
    let k1 = f.push_node(tb, ElemTy::U64, Op::ConstInt(1));
    let k2 = f.push_node(tb, ElemTy::U64, Op::ConstInt(2));
    let k3 = f.push_node(tb, ElemTy::U64, Op::ConstInt(3));
    let off1 = f.push_node(tb, ElemTy::U64, Op::Add(base, k1));
    let off2 = f.push_node(tb, ElemTy::U64, Op::Add(base, k2));
    let off3 = f.push_node(tb, ElemTy::U64, Op::Add(base, k3));

    let bc_a0 = f.push_node(tb, ElemTy::U64, Op::BoundsCheck { idx: base, len: l0 });
    let a0 = f.push_node(
        tb,
        ElemTy::U64,
        Op::Load {
            mem: t_mem,
            buf: b0,
            idx: bc_a0,
        },
    );
    let bc_a1 = f.push_node(tb, ElemTy::U64, Op::BoundsCheck { idx: off1, len: l0 });
    let a1 = f.push_node(
        tb,
        ElemTy::U64,
        Op::Load {
            mem: t_mem,
            buf: b0,
            idx: bc_a1,
        },
    );
    let bc_a2 = f.push_node(tb, ElemTy::U64, Op::BoundsCheck { idx: off2, len: l0 });
    let a2 = f.push_node(
        tb,
        ElemTy::U64,
        Op::Load {
            mem: t_mem,
            buf: b0,
            idx: bc_a2,
        },
    );
    let bc_a3 = f.push_node(tb, ElemTy::U64, Op::BoundsCheck { idx: off3, len: l0 });
    let a3 = f.push_node(
        tb,
        ElemTy::U64,
        Op::Load {
            mem: t_mem,
            buf: b0,
            idx: bc_a3,
        },
    );

    let bc_b1 = f.push_node(tb, ElemTy::U64, Op::BoundsCheck { idx: off1, len: l1 });
    let b_1 = f.push_node(
        tb,
        ElemTy::U64,
        Op::Load {
            mem: t_mem,
            buf: b1,
            idx: bc_b1,
        },
    );
    let bc_b2 = f.push_node(tb, ElemTy::U64, Op::BoundsCheck { idx: off2, len: l1 });
    let b_2 = f.push_node(
        tb,
        ElemTy::U64,
        Op::Load {
            mem: t_mem,
            buf: b1,
            idx: bc_b2,
        },
    );
    let bc_b3 = f.push_node(tb, ElemTy::U64, Op::BoundsCheck { idx: off3, len: l1 });
    let b_3 = f.push_node(
        tb,
        ElemTy::U64,
        Op::Load {
            mem: t_mem,
            buf: b1,
            idx: bc_b3,
        },
    );

    let s1 = f.push_node(tb, ElemTy::U64, Op::Add(a0, a1));
    let s2 = f.push_node(tb, ElemTy::U64, Op::Add(a2, a3));
    let s3 = f.push_node(tb, ElemTy::U64, Op::Add(b_1, b_2));
    let s4 = f.push_node(tb, ElemTy::U64, Op::Add(s1, s2));
    let s5 = f.push_node(tb, ElemTy::U64, Op::Add(s3, b_3));
    let tot = f.push_node(tb, ElemTy::U64, Op::Add(s4, s5));

    let bc_o = f.push_node(tb, ElemTy::U64, Op::BoundsCheck { idx: t_i, len: l2 });
    let next_mem = f.push_node(
        tb,
        ElemTy::MemToken,
        Op::Store {
            mem: t_mem,
            buf: b2,
            idx: bc_o,
            val: tot,
        },
    );
    let next_acc = f.push_node(tb, ElemTy::U64, Op::Add(t_acc, tot));
    let next_i = f.push_node(tb, ElemTy::U64, Op::Add(t_i, c1));
    // Direct outer read of `outer_limit` keeps BOTH `outer_limit` AND `t_lim` live!
    let cond = f.push_node(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, outer_limit));
    f.set_results(tb, vec![cond, t_lim, next_i, next_acc, next_mem]);

    let theta = f.push_node(
        g_true,
        ElemTy::MemToken,
        Op::Theta {
            inputs: vec![outer_limit, c0, gt_acc, gt_mem],
            body: tb,
            output_tys: vec![ElemTy::U64, ElemTy::U64, ElemTy::U64, ElemTy::MemToken],
        },
    );
    f.regions[tb].kind = RegionKind::ThetaBody { theta_node: theta };
    let th_acc = f.push_node(
        g_true,
        ElemTy::U64,
        Op::Project {
            owner: theta,
            index: 2,
        },
    );
    let th_mem = f.push_node(
        g_true,
        ElemTy::MemToken,
        Op::Project {
            owner: theta,
            index: 3,
        },
    );
    f.set_results(g_true, vec![th_acc, th_mem]);

    let gamma = f.push_node(
        r,
        ElemTy::U64,
        Op::Gamma {
            pred: ok_all,
            inputs: vec![c0, mem0],
            branches: vec![g_false, g_true],
            output_tys: vec![ElemTy::U64, ElemTy::MemToken],
        },
    );
    f.regions[g_false].kind = RegionKind::GammaBranch {
        gamma_node: gamma,
        branch_idx: 0,
    };
    f.regions[g_true].kind = RegionKind::GammaBranch {
        gamma_node: gamma,
        branch_idx: 1,
    };
    let proj_acc = f.push_node(
        r,
        ElemTy::U64,
        Op::Project {
            owner: gamma,
            index: 0,
        },
    );
    f.set_results(r, vec![proj_acc]);
    f.validate().expect("valid offset+invariant theta");
    f
}

/// Law 2: Offset sink-to-use + outer-to-inner invariant dedup collapses a 15-GPR `Theta`
/// (`3 bufs + 3 SliceLens + RBP + 3 overlapping offsets + outer_limit`) to `Ok` (`0` spills),
/// with 64-seed SplitMix64 parity and full TCB `verify_all`.
#[test]
fn law2_offset_sink_and_invariant_dedup_collapses_theta() {
    let orig = build_offset_and_invariant_theta_kernel();
    let naive_res = allocate_registers(&orig, PROF);
    assert!(
        matches!(naive_res, Err(DangerSignal::RegisterSpill { .. })),
        "SIN baseline: unoptimized 15-GPR Theta must fail with RegisterSpill, got {naive_res:?}"
    );

    let mut opt = orig.clone();
    apply_pre_ra_collapse(&mut opt, None, None);
    opt.validate().expect("collapsed IR valid");

    let opt_res = allocate_registers(&opt, PROF);
    assert_ne!(
        opt_res.is_ok(),
        naive_res.is_ok(),
        "GOOD vs. SIN: pre-RA collapse must turn RegisterSpill into Ok"
    );
    let rm = opt_res.expect("collapsed Theta must fit in 14 GPRs");
    assert_eq!(rm.spills, 0);
    assert_eq!(rm.hot_spills, 0);

    let mut seed = 0x5EED_0491_0002u64;
    for _ in 0..64 {
        let n = ((splitmix64(&mut seed) % 4) + 1) as i64;
        let len = (n as usize) + 4;
        let make_u64_buf = |s: &mut u64, count: usize| -> Vec<i64> {
            (0..count)
                .map(|_| (splitmix64(s) % 10_000) as i64)
                .collect()
        };
        let mut orig_bufs = vec![
            make_u64_buf(&mut seed, len),
            make_u64_buf(&mut seed, len),
            vec![0i64; len],
        ];
        let mut opt_bufs = orig_bufs.clone();
        let args = [n];
        assert_eq!(
            eval_i64(&orig, &args, &mut orig_bufs),
            eval_i64(&opt, &args, &mut opt_bufs)
        );
        assert_eq!(orig_bufs[2], opt_bufs[2]);
    }

    let fix = verify_function(&opt).expect("verify_function");
    let lowered = select_function(&opt, Some(&fix.witness), Some(&rm), PROF).expect("select");
    let obj = compile_x86_64_object(&lowered).expect("compile x86_64");
    verify_all(
        &RvsdgModule::single(opt.clone()),
        &RvsdgModule::single(opt),
        &fix.witness,
        &Default::default(),
        &obj.witness,
    )
    .expect("TCB verify_all");
}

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
    let eff_w = if w + pad_x > 0.0f32 { w + pad_x } else { 0.0f32 };
    let eff_h = if h + pad_y > 0.0f32 { h + pad_y } else { 0.0f32 };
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

/// Law 3: `torin_layout_pass` succeeds under `--whole-module` (`calls_eliminated > 0`,
/// `tcb_verified == true`, `0` spills) vs `interproc_inline = false` depth-0 fallback (`Err`).
#[test]
fn law3_torin_layout_whole_module_green_vs_depth0_fallback() {
    let dir = TempDir::new("torin");
    let src_dir = dir.path.join("src");
    let out_on = dir.path.join("out_on");
    let out_off = dir.path.join("out_off");
    fs::create_dir_all(&src_dir).expect("mkdir src");
    fs::create_dir_all(&out_on).expect("mkdir out_on");
    fs::create_dir_all(&out_off).expect("mkdir out_off");
    let src_path = src_dir.join("kernels.rs");
    fs::write(&src_path, TORIN_LAYOUT_SRC).expect("write torin source");

    let cfg_on = WholeModuleArchiveConfig::from_base(EmitArchiveConfig {
        src: src_path.clone(),
        out_dir: out_on,
        lib_name: "torin_on".to_owned(),
        verify_tv: false,
        cargo_directives: false,
        fn_filter: vec!["torin_layout_pass".to_owned()],
    })
    .with_interproc_inline(true);

    let cfg_off = WholeModuleArchiveConfig::from_base(EmitArchiveConfig {
        src: src_path,
        out_dir: out_off,
        lib_name: "torin_off".to_owned(),
        verify_tv: false,
        cargo_directives: false,
        fn_filter: vec!["torin_layout_pass".to_owned()],
    })
    .with_interproc_inline(false);

    let on_res = emit_whole_module_archive(&cfg_on);
    let off_res = emit_whole_module_archive(&cfg_off);
    if let Err(ref e) = on_res {
        eprintln!("TORIN on_res ERR: {e}");
    }

    assert_ne!(
        on_res.is_ok(),
        off_res.is_ok(),
        "GOOD vs. SIN: --whole-module must compile torin_layout_pass while depth=0 fails closed"
    );
    let report = on_res.expect("torin_layout_pass --whole-module must succeed with 0 spills");
    assert!(report.calls_eliminated > 0, "must inline pure callees");
    assert!(report.tcb_verified, "must pass TCB verify_all");
    assert_eq!(report.bundle.kernels.len(), 1);
    assert!(report.bundle.kernels[0].whole_module);
    let off_err = off_res.expect_err("depth=0 fallback must fail closed on HostEffect");
    assert!(
        off_err.contains("HostEffect"),
        "expected HostEffect barrier error on depth=0, got: {off_err}"
    );
}

fn build_irreducible_clique(in_theta: bool) -> Function {
    let mut f = Function::new(if in_theta {
        "hot_16_clique"
    } else {
        "cold_16_clique"
    });
    f.return_tys = vec![ElemTy::U64];
    let n = f.add_param("n", ElemTy::U64, ValueDomain::range(1, 8));
    let r = f.root_region;
    let c0 = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
    let c1 = f.push_node(r, ElemTy::U64, Op::ConstInt(1));

    let mut seeds = Vec::with_capacity(16);
    for i in 0..16i64 {
        let k = f.push_node(r, ElemTy::U64, Op::ConstInt(i + 11));
        seeds.push(f.push_node(r, ElemTy::U64, Op::Add(n, k)));
    }

    if in_theta {
        let tb = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
        let ti = f.add_region_arg(tb, ElemTy::U64, None);
        let mut targs = Vec::with_capacity(16);
        for _ in 0..16 {
            targs.push(f.add_region_arg(tb, ElemTy::U64, None));
        }
        let mut sum = targs[0];
        let mut nexts = Vec::with_capacity(16);
        for i in 0..16 {
            if i > 0 {
                sum = f.push_node(tb, ElemTy::U64, Op::BitXor(sum, targs[i]));
            }
            nexts.push(f.push_node(tb, ElemTy::U64, Op::Add(targs[i], c1)));
        }
        nexts[0] = f.push_node(tb, ElemTy::U64, Op::Add(nexts[0], sum));
        let next_i = f.push_node(tb, ElemTy::U64, Op::Add(ti, c1));
        let cond = f.push_node(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, n));
        let mut res = vec![cond, next_i];
        res.extend(nexts);
        f.set_results(tb, res);
        let mut ins = vec![c0];
        ins.extend(seeds);
        let output_tys = vec![ElemTy::U64; ins.len()];
        let theta = f.push_node(
            r,
            ElemTy::MemToken,
            Op::Theta {
                inputs: ins,
                body: tb,
                output_tys,
            },
        );
        f.regions[tb].kind = RegionKind::ThetaBody { theta_node: theta };
        let proj = f.push_node(
            r,
            ElemTy::U64,
            Op::Project {
                owner: theta,
                index: 1,
            },
        );
        f.set_results(r, vec![proj]);
    } else {
        // 16 live root values summed in reverse order so all 16 form a true clique in root_region.
        let mut acc = seeds[0];
        for &v in &seeds[1..] {
            acc = f.push_node(r, ElemTy::U64, Op::BitXor(acc, v));
        }
        for &v in seeds.iter().rev() {
            acc = f.push_node(r, ElemTy::U64, Op::Add(acc, v));
        }
        f.set_results(r, vec![acc]);
    }
    f.validate().expect("valid 16-clique");
    f
}

/// Law 4: Irreducible `16`-clique Pigeonhole honesty -- a hot `ThetaBody` `16`-clique
/// fails closed (`Err(RegisterSpill)`), while a cold root `16`-clique spills `>= 2` slots.
#[test]
fn law4_irreducible_16_clique_pigeonhole_honesty() {
    let mut hot = build_irreducible_clique(true);
    apply_pre_ra_collapse(&mut hot, None, None);
    let hot_res = allocate_registers(&hot, PROF);
    assert!(
        matches!(
            hot_res,
            Err(DangerSignal::RegisterSpill {
                peak_gprs,
                max_gprs: 14,
                ..
            }) if peak_gprs >= 16
        ),
        "irreducible 16-clique in ThetaBody MUST fail closed with peak_gprs >= 16, got {hot_res:?}"
    );

    let cold = build_irreducible_clique(false);
    let cold_rm = allocate_registers(&cold, PROF).expect("cold root 16-clique spills cleanly");
    assert!(
        cold_rm.spills >= 2,
        "irreducible 16-clique in root_region must spill >= 2 GPRs, got {}",
        cold_rm.spills
    );
    assert_eq!(cold_rm.hot_spills, 0);
    assert_ne!(
        hot_res.is_ok(),
        cold_rm.spills >= 2,
        "GOOD vs. SIN: hot Theta 16-clique fails closed while cold root 16-clique cold-spills >= 2"
    );
}
