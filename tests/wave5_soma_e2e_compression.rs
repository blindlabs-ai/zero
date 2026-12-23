// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Wave 5 Track A Lane A4: End-to-end SOMA-style multi-function call-graph
//! SCC pure-leaf inlining, multi-width (`u64`/`i64`/`u32`/`i32`/`u8`) boundary
//! soundness with live `X86Exec` parity, `tcb::verify_all`, SplitMix64
//! counterfactuals, and frozen TCB / tissue invariants (`L_tcb == 9,927`).
//!
//! Uses only stable public APIs so it remains compatible across concurrent
//! Wave 5 Lanes A1-A3 edits.

use std::fs;
use std::path::{Path, PathBuf};

use zero::asm::{ExecSpec, compile_x86_64_object, select_function, verify_elf64_object};
use zero::cli::h2h_soma::ops::energy::compute_x86_energy_telemetry;
use zero::cli::{
    CertifiedArtifact, CompileTarget, compile_and_verify_function, run_elf_exec_atomic,
};
use zero::ir::host_effect::fnv1a_u16;
use zero::ir::{
    ArchProfile, CmpKind, DangerSignal, ElemTy, Function, HostOracle, NodeId, Op, RegionId,
    RegionKind, RvsdgModule, ValueDomain, compute_bottom_up_scc_order,
};
use zero::opt::leaf_inline::{MAX_CALLER_INLINED_NODES, inline_module_pure_leaves_scc};
use zero::opt::{VerifiedOptResult, prove_and_optimize_with_cubical};
use zero::tcb::verify_all;

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
const FROZEN_TCB_LOC: usize = 9_927;
const MAX_TISSUE_BYTES: u64 = 40_000;

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn ref_leaf0_u32(x: u32) -> u32 {
    let t = x.wrapping_mul(3);
    (t ^ x) ^ x
}

fn ref_leaf1_u32(x: u32, k: u32) -> u32 {
    let base = ref_leaf0_u32(x);
    base.wrapping_mul(k).wrapping_sub(x.wrapping_mul(k))
}

fn ref_leaf0_u64(x: u64) -> u64 {
    let t = x.wrapping_mul(5);
    t.wrapping_add(x ^ 0x55)
}

fn ref_soma_caller_theta(a: u64, b: u32, k: u32, iters: u64) -> u64 {
    let mut i: u64 = 0;
    let mut acc: u64 = a;
    let mut x: u32 = b;
    let mut key: u32 = k;
    loop {
        let m32 = ref_leaf1_u32(x, key);
        let m64 = ref_leaf0_u64(acc);
        acc = m64.wrapping_add(u64::from(m32));
        x = x.wrapping_add(1);
        key ^= (i & 7) as u32;
        i = i.wrapping_add(1);
        if i >= iters {
            break;
        }
    }
    acc
}

struct SomaLeafOracle {
    tag_leaf0_u32: u16,
    tag_leaf1_u32: u16,
    tag_leaf0_u64: u16,
    calls: usize,
}

impl SomaLeafOracle {
    fn new() -> Self {
        Self {
            tag_leaf0_u32: fnv1a_u16("soma_leaf0_u32"),
            tag_leaf1_u32: fnv1a_u16("soma_leaf1_u32"),
            tag_leaf0_u64: fnv1a_u16("soma_leaf0_u64"),
            calls: 0,
        }
    }
}

impl HostOracle for SomaLeafOracle {
    fn invoke(&mut self, op_tag: u16, args: &[i64], _bufs: &mut [Vec<u8>]) -> i64 {
        self.calls += 1;
        if op_tag == self.tag_leaf0_u32 {
            i64::from(ref_leaf0_u32(args[0] as u32))
        } else if op_tag == self.tag_leaf1_u32 {
            i64::from(ref_leaf1_u32(args[0] as u32, args[1] as u32))
        } else if op_tag == self.tag_leaf0_u64 {
            ref_leaf0_u64(args[0] as u64) as i64
        } else {
            panic!("unexpected host effect tag 0x{op_tag:04x}");
        }
    }
}

fn build_leaf0_u32() -> Function {
    let mut f = Function::new("soma_leaf0_u32");
    f.return_tys = vec![ElemTy::U32];
    let root = f.root_region;
    let x = f.add_param("x", ElemTy::U32, ElemTy::U32.natural_domain());
    let c3 = f.push_node(root, ElemTy::U32, Op::ConstInt(3));
    let t = f.push_node(root, ElemTy::U32, Op::Mul(x, c3));
    let tx = f.push_node(root, ElemTy::U32, Op::BitXor(t, x));
    let out = f.push_node(root, ElemTy::U32, Op::BitXor(tx, x));
    f.set_results(root, vec![out]);
    f.validate().expect("valid soma_leaf0_u32");
    f
}

fn build_leaf1_u32() -> Function {
    let mut f = Function::new("soma_leaf1_u32");
    f.return_tys = vec![ElemTy::U32];
    let root = f.root_region;
    let x = f.add_param("x", ElemTy::U32, ElemTy::U32.natural_domain());
    let k = f.add_param("k", ElemTy::U32, ElemTy::U32.natural_domain());
    let mem0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    let base = f.push_node(
        root,
        ElemTy::U32,
        Op::HostEffect {
            mem: mem0,
            op_tag: fnv1a_u16("soma_leaf0_u32"),
            args: vec![x],
        },
    );
    let bk = f.push_node(root, ElemTy::U32, Op::Mul(base, k));
    let xk = f.push_node(root, ElemTy::U32, Op::Mul(x, k));
    let out = f.push_node(root, ElemTy::U32, Op::Sub(bk, xk));
    f.set_results(root, vec![out]);
    f.validate().expect("valid soma_leaf1_u32");
    f
}

fn build_leaf0_u64() -> Function {
    let mut f = Function::new("soma_leaf0_u64");
    f.return_tys = vec![ElemTy::U64];
    let root = f.root_region;
    let x = f.add_param("x", ElemTy::U64, ElemTy::U64.natural_domain());
    let c5 = f.push_node(root, ElemTy::U64, Op::ConstInt(5));
    let c85 = f.push_node(root, ElemTy::U64, Op::ConstInt(0x55));
    let t = f.push_node(root, ElemTy::U64, Op::Mul(x, c5));
    let xk = f.push_node(root, ElemTy::U64, Op::BitXor(x, c85));
    let out = f.push_node(root, ElemTy::U64, Op::Add(t, xk));
    f.set_results(root, vec![out]);
    f.validate().expect("valid soma_leaf0_u64");
    f
}

fn build_soma_caller_theta() -> Function {
    let mut f = Function::new("soma_caller_theta");
    f.return_tys = vec![ElemTy::U64];
    let a = f.add_param("a", ElemTy::U64, ElemTy::U64.natural_domain());
    let b = f.add_param("b", ElemTy::U32, ElemTy::U32.natural_domain());
    let k = f.add_param("k", ElemTy::U32, ElemTy::U32.natural_domain());
    let iters = f.add_param("iters", ElemTy::U64, ValueDomain::range(1, 1024));
    let root = f.root_region;
    let mem0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    let c0 = f.push_node(root, ElemTy::U64, Op::ConstInt(0));

    let body = f.new_region(root, RegionKind::ThetaBody { theta_node: 0 });
    let bi = f.add_region_arg(body, ElemTy::U64, None);
    let bacc = f.add_region_arg(body, ElemTy::U64, None);
    let bx = f.add_region_arg(body, ElemTy::U32, None);
    let bkey = f.add_region_arg(body, ElemTy::U32, None);
    let biters = f.add_region_arg(body, ElemTy::U64, None);
    let bmem = f.add_region_arg(body, ElemTy::MemToken, None);

    let m32 = f.push_node(
        body,
        ElemTy::U32,
        Op::HostEffect {
            mem: bmem,
            op_tag: fnv1a_u16("soma_leaf1_u32"),
            args: vec![bx, bkey],
        },
    );
    let m64 = f.push_node(
        body,
        ElemTy::U64,
        Op::HostEffect {
            mem: bmem,
            op_tag: fnv1a_u16("soma_leaf0_u64"),
            args: vec![bacc],
        },
    );
    let m32_wide = f.push_node(
        body,
        ElemTy::U64,
        Op::Cast {
            val: m32,
            to: ElemTy::U64,
            signed: false,
        },
    );
    let next_acc = f.push_node(body, ElemTy::U64, Op::Add(m64, m32_wide));
    let c1_32 = f.push_node(body, ElemTy::U32, Op::ConstInt(1));
    let next_x = f.push_node(body, ElemTy::U32, Op::Add(bx, c1_32));
    let c7_64 = f.push_node(body, ElemTy::U64, Op::ConstInt(7));
    let i_mask64 = f.push_node(body, ElemTy::U64, Op::BitAnd(bi, c7_64));
    let i_mask32 = f.push_node(
        body,
        ElemTy::U32,
        Op::Cast {
            val: i_mask64,
            to: ElemTy::U32,
            signed: false,
        },
    );
    let next_key = f.push_node(body, ElemTy::U32, Op::BitXor(bkey, i_mask32));
    let c1_64 = f.push_node(body, ElemTy::U64, Op::ConstInt(1));
    let next_i = f.push_node(body, ElemTy::U64, Op::Add(bi, c1_64));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, biters));
    f.set_results(
        body,
        vec![cont, next_i, next_acc, next_x, next_key, biters, bmem],
    );

    let th = f.push_node(
        root,
        ElemTy::U64,
        Op::Theta {
            inputs: vec![c0, a, b, k, iters, mem0],
            body,
            output_tys: vec![
                ElemTy::U64,
                ElemTy::U64,
                ElemTy::U32,
                ElemTy::U32,
                ElemTy::U64,
                ElemTy::MemToken,
            ],
        },
    );
    f.regions[body].kind = RegionKind::ThetaBody { theta_node: th };
    let out = f.push_node(
        root,
        ElemTy::U64,
        Op::Project {
            owner: th,
            index: 1,
        },
    );
    f.set_results(root, vec![out]);
    f.validate().expect("valid soma_caller_theta");
    f
}

fn exec_x86_scalar(tag: &str, func: &Function, args: &[i64]) -> i64 {
    let spec = ExecSpec {
        buf_inputs: Vec::new(),
        scalar_args: args.to_vec(),
        primary_out_buf: None,
        bench_iters: 1,
        exit_checksum: false,
        batch_blocks: 1,
    };
    let bundle = compile_and_verify_function(func, PROF, &CompileTarget::X86Exec(spec))
        .unwrap_or_else(|e| panic!("compile_and_verify_function X86Exec failed for {tag}: {e}"));
    let elf = match &bundle.artifact {
        CertifiedArtifact::X86Exec(c) => &c.elf_bytes,
        _ => panic!("expected X86Exec artifact"),
    };
    let (stdout, dur) = run_elf_exec_atomic(tag, elf).expect("run_elf_exec_atomic");
    assert!(
        dur.as_secs() < 5,
        "X86Exec exceeded 5s budget on {tag}: {dur:?}"
    );
    assert!(
        stdout.len() >= 8,
        "X86Exec stdout too short ({} bytes) for {tag}",
        stdout.len()
    );
    i64::from_le_bytes(stdout[..8].try_into().expect("8-byte stdout"))
}

fn measure_cubical_mode(
    func: &Function,
    enable_cubical: bool,
) -> (usize, usize, usize, u64, VerifiedOptResult) {
    let opt = prove_and_optimize_with_cubical(func, PROF, enable_cubical).unwrap_or_else(|e| {
        panic!(
            "prove_and_optimize_with_cubical(cubical={enable_cubical}) failed for {}: {e}",
            func.name
        )
    });
    opt.optimized
        .func
        .validate()
        .expect("optimized function must validate");
    let lf = select_function(
        &opt.optimized.func,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        PROF,
    )
    .unwrap_or_else(|e| panic!("select_function failed for {}: {e}", func.name));
    let obj = compile_x86_64_object(&lf)
        .unwrap_or_else(|e| panic!("compile_x86_64_object failed for {}: {e}", func.name));
    verify_elf64_object(&obj.elf_bytes).expect("verify_elf64_object");
    let proof = verify_all(
        &RvsdgModule::single(func.clone()),
        &RvsdgModule::single(opt.optimized.func.clone()),
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &obj.witness,
    )
    .unwrap_or_else(|e| panic!("tcb::verify_all failed for {}: {e}", func.name));
    assert!(proof.code_bytes_checked > 0, "expected checked code bytes");
    assert_eq!(
        opt.reg_map.hot_spills, 0,
        "expected 0 hot spills for {} (cubical={enable_cubical})",
        func.name
    );
    let energy = compute_x86_energy_telemetry(&lf.blocks, obj.code_bytes.len(), 0);
    (
        opt.optimized.func.nodes.len(),
        obj.direct_insns,
        obj.code_bytes.len(),
        energy.energy_pj,
        opt,
    )
}

fn verify_tcb_and_elf(func: &Function) -> (usize, usize) {
    let (_, insns, bytes, _, _) = measure_cubical_mode(func, true);
    (bytes, insns)
}

fn count_host_effects(func: &Function) -> usize {
    func.nodes
        .iter()
        .filter(|n| matches!(n.op, Op::HostEffect { .. }))
        .count()
}

fn build_unary_width_fn(
    name: &str,
    ty: ElemTy,
    rhs: i64,
    make_op: impl Fn(NodeId, NodeId) -> Op,
) -> Function {
    let mut f = Function::new(name);
    f.return_tys = vec![ty];
    let root = f.root_region;
    let x = f.add_param("x", ty, ty.natural_domain());
    let c = f.push_node(root, ty, Op::ConstInt(rhs));
    let out = f.push_node(root, ty, make_op(x, c));
    f.set_results(root, vec![out]);
    f.validate().expect("valid unary width fn");
    f
}

fn build_binary_width_fn(
    name: &str,
    ty: ElemTy,
    build: impl FnOnce(&mut Function, RegionId, NodeId, NodeId) -> NodeId,
) -> Function {
    let mut f = Function::new(name);
    f.return_tys = vec![ty];
    let root = f.root_region;
    let a = f.add_param("a", ty, ty.natural_domain());
    let b = f.add_param("b", ty, ty.natural_domain());
    let out = build(&mut f, root, a, b);
    f.set_results(root, vec![out]);
    f.validate().expect("valid binary width fn");
    f
}

fn build_multiwidth_distributive_fn(name: &str, ty: ElemTy) -> Function {
    let mut f = Function::new(name);
    f.return_tys = vec![ty];
    let root = f.root_region;
    let a = f.add_param("a", ty, ty.natural_domain());
    let b = f.add_param("b", ty, ty.natural_domain());
    let c = f.add_param("c", ty, ty.natural_domain());
    let ac = f.push_node(root, ty, Op::Mul(a, c));
    let bc = f.push_node(root, ty, Op::Mul(b, c));
    let diff = f.push_node(root, ty, Op::Sub(ac, bc));
    let c3 = f.push_node(root, ty, Op::ConstInt(3));
    let a3 = f.push_node(root, ty, Op::Mul(a, c3));
    let x1 = f.push_node(root, ty, Op::BitXor(diff, a3));
    let x2 = f.push_node(root, ty, Op::BitXor(x1, a3));
    let out = f.push_node(root, ty, Op::Add(x2, a3));
    f.set_results(root, vec![out]);
    f.validate().expect("valid distributive fn");
    f
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir).unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()));
    for entry in entries {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

#[test]
fn wave5_soma_scc_two_level_leaf_inline_theta_tcb_and_x86_parity() {
    let leaf0_u32 = build_leaf0_u32();
    let leaf1_u32 = build_leaf1_u32();
    let leaf0_u64 = build_leaf0_u64();
    let orig_caller = build_soma_caller_theta();

    assert_eq!(count_host_effects(&leaf1_u32), 1);
    assert_eq!(count_host_effects(&orig_caller), 2);

    // Intentionally insert caller before callees to prove Tarjan SCC orders bottom-up.
    let mut module = RvsdgModule {
        name: "wave5_soma".to_owned(),
        functions: vec![orig_caller.clone(), leaf1_u32, leaf0_u32, leaf0_u64],
        entry: 0,
    };
    let sccs = compute_bottom_up_scc_order(&module);
    assert_eq!(sccs.len(), 4, "expected 4 acyclic singleton SCCs");
    assert!(
        sccs.iter().all(|g| !g.is_recursive),
        "SOMA leaf DAG must be strictly acyclic"
    );

    let stats =
        inline_module_pure_leaves_scc(&mut module.functions, &sccs, MAX_CALLER_INLINED_NODES);
    assert!(
        stats.calls_inlined >= 3,
        "expected >= 3 inlined calls (depth-1 + depth-2 inside Theta), got {}",
        stats.calls_inlined
    );
    assert!(
        stats.host_effects_dissolved >= 3,
        "expected >= 3 dissolved HostEffect barriers, got {}",
        stats.host_effects_dissolved
    );
    assert!(
        stats.inlined_inside_theta >= 2,
        "expected >= 2 calls inlined inside Theta body, got {}",
        stats.inlined_inside_theta
    );

    let inlined_caller = &module.functions[0];
    inlined_caller
        .validate()
        .expect("inlined caller must validate");
    assert_eq!(
        count_host_effects(inlined_caller),
        0,
        "all pure leaf HostEffect barriers must be dissolved"
    );

    let (base_nodes, base_insns, base_bytes, base_energy_pj, _base_opt) =
        measure_cubical_mode(inlined_caller, false);
    let (opt_nodes, opt_insns, opt_bytes, opt_energy_pj, opt_cubical) =
        measure_cubical_mode(inlined_caller, true);
    eprintln!(
        "K4_RECEIPT fn=soma_caller_theta base=({base_nodes},{base_insns},{base_bytes},{base_energy_pj}) opt=({opt_nodes},{opt_insns},{opt_bytes},{opt_energy_pj})"
    );
    assert!(
        opt_nodes < base_nodes,
        "expected cubical E-graph to reduce nodes on soma_caller_theta: {opt_nodes} vs {base_nodes}"
    );
    assert!(
        opt_insns <= base_insns && opt_bytes <= base_bytes && opt_energy_pj < base_energy_pj,
        "expected cubical E-graph compression on soma_caller_theta: opt=({opt_insns},{opt_bytes},{opt_energy_pj}) vs base=({base_insns},{base_bytes},{base_energy_pj})"
    );

    let mut rng = SplitMix64::new(0x504D_A005_C0DE_0001);
    let mut prev: Option<u64> = None;
    let mut saw_distinct = false;
    for v in 0..8u32 {
        let a = rng.next_u64();
        let b = rng.next_u64() as u32;
        let k = rng.next_u64() as u32;
        let iters = match v {
            0 => 1,
            1 => 7,
            _ => 1 + (rng.next_u64() % 32),
        };
        let args = [a as i64, i64::from(b), i64::from(k), iters as i64];

        let mut oracle = SomaLeafOracle::new();
        let orig_val = orig_caller
            .eval_with_host(&args, &mut [], &mut oracle)
            .expect("orig eval_with_host")[0] as u64;
        assert!(oracle.calls >= (iters as usize) * 2);

        let ref_val = ref_soma_caller_theta(a, b, k, iters);
        let inlined_val = inlined_caller.eval(&args, &mut []).expect("inlined eval")[0] as u64;
        let cubical_val = opt_cubical
            .optimized
            .func
            .eval(&args, &mut [])
            .expect("cubical eval")[0] as u64;
        let x86_val = exec_x86_scalar("w5_soma_caller", inlined_caller, &args) as u64;

        assert_eq!(orig_val, ref_val, "orig vs ref mismatch v={v}");
        assert_eq!(inlined_val, orig_val, "inlined vs orig mismatch v={v}");
        assert_eq!(
            cubical_val, inlined_val,
            "cubical vs inlined mismatch v={v}"
        );
        assert_eq!(x86_val, inlined_val, "X86Exec vs inlined mismatch v={v}");

        if let Some(p) = prev
            && p != x86_val
        {
            saw_distinct = true;
        }
        prev = Some(x86_val);
    }
    assert!(saw_distinct, "expected distinct SplitMix64 outputs");

    // Counterfactual sensitivity: perturbing `b` or `k` or `iters` changes output.
    let s1 = exec_x86_scalar("w5_soma_cf1", inlined_caller, &[13, 29, 7, 16]);
    let s2 = exec_x86_scalar("w5_soma_cf2", inlined_caller, &[13, 30, 7, 16]);
    let s3 = exec_x86_scalar("w5_soma_cf3", inlined_caller, &[13, 29, 6, 16]);
    let s4 = exec_x86_scalar("w5_soma_cf4", inlined_caller, &[13, 29, 7, 15]);
    assert_ne!(s1, s2, "perturbing b must change output");
    assert_ne!(s1, s3, "perturbing k must change output");
    assert_ne!(s1, s4, "perturbing iters must change output");
}

#[test]
fn wave5_multiwidth_wraparound_distributive_and_shift_boundaries() {
    // u32 wraparound: 0xFFFF_FFFF_u32 + 1 == 0
    let f_u32_add = build_unary_width_fn("w5_u32_wrap_add", ElemTy::U32, 1, Op::Add);
    verify_tcb_and_elf(&f_u32_add);
    let u32_wrap = exec_x86_scalar("w5_u32_wrap", &f_u32_add, &[i64::from(u32::MAX)]);
    let u32_eval = f_u32_add
        .eval(&[i64::from(u32::MAX)], &mut [])
        .expect("u32 eval")[0];
    assert_eq!(u32_eval, 0);
    assert_eq!(u32_wrap as u32, 0);
    let u32_cf = exec_x86_scalar("w5_u32_cf", &f_u32_add, &[41]);
    assert_ne!(u32_wrap, u32_cf);

    // i32 wraparound: i32::MIN - 1 == i32::MAX
    let f_i32_sub = build_unary_width_fn("w5_i32_wrap_sub", ElemTy::I32, 1, Op::Sub);
    verify_tcb_and_elf(&f_i32_sub);
    let i32_wrap = exec_x86_scalar("w5_i32_wrap", &f_i32_sub, &[i64::from(i32::MIN)]);
    let i32_eval = f_i32_sub
        .eval(&[i64::from(i32::MIN)], &mut [])
        .expect("i32 eval")[0];
    assert_eq!(i32_eval as i32, i32::MAX);
    assert_eq!(i32_wrap as i32, i32::MAX);
    let i32_cf = exec_x86_scalar("w5_i32_cf", &f_i32_sub, &[0]);
    assert_ne!(i32_wrap as i32, i32_cf as i32);

    // u8 wraparound: 0xFF_u8 + 1 == 0
    let f_u8_add = build_unary_width_fn("w5_u8_wrap_add", ElemTy::U8, 1, Op::Add);
    verify_tcb_and_elf(&f_u8_add);
    let u8_wrap = exec_x86_scalar("w5_u8_wrap", &f_u8_add, &[0xFF]);
    let u8_eval = f_u8_add.eval(&[0xFF], &mut []).expect("u8 eval")[0];
    assert_eq!(u8_eval as u8, 0);
    assert_eq!(u8_wrap as u8, 0);
    let u8_cf = exec_x86_scalar("w5_u8_cf", &f_u8_add, &[0xFE]);
    assert_ne!(u8_wrap as u8, u8_cf as u8);

    // u64 wraparound: u64::MAX + 1 == 0
    let f_u64_add = build_unary_width_fn("w5_u64_wrap_add", ElemTy::U64, 1, Op::Add);
    verify_tcb_and_elf(&f_u64_add);
    let u64_wrap = exec_x86_scalar("w5_u64_wrap", &f_u64_add, &[u64::MAX as i64]);
    let u64_eval = f_u64_add
        .eval(&[u64::MAX as i64], &mut [])
        .expect("u64 eval")[0];
    assert_eq!(u64_eval as u64, 0);
    assert_eq!(u64_wrap as u64, 0);
    let u64_cf = exec_x86_scalar("w5_u64_cf", &f_u64_add, &[7]);
    assert_ne!(u64_wrap as u64, u64_cf as u64);

    // Ushr((-1_i32) as u32, 1) == 0x7FFF_FFFF
    let f_u32_ushr = build_unary_width_fn("w5_u32_ushr_neg1", ElemTy::U32, 1, Op::Ushr);
    verify_tcb_and_elf(&f_u32_ushr);
    let neg1_bits = i64::from((-1_i32) as u32);
    let ushr_eval = f_u32_ushr.eval(&[neg1_bits], &mut []).expect("ushr eval")[0] as u32;
    let ushr_x86 = exec_x86_scalar("w5_u32_ushr", &f_u32_ushr, &[neg1_bits]) as u32;
    assert_eq!(ushr_eval, 0x7FFF_FFFF_u32);
    assert_eq!(ushr_x86, 0x7FFF_FFFF_u32);
    let ushr_cf = exec_x86_scalar("w5_u32_ushr_cf", &f_u32_ushr, &[0x100]) as u32;
    assert_ne!(ushr_x86, ushr_cf);

    // Distributive + strength reduction + XOR involution across u32, i32, u8, u64
    let mut rng = SplitMix64::new(0xA4_B5_C6_D7_E8_F9_01_23);
    for (name, ty) in [
        ("w5_dist_u32", ElemTy::U32),
        ("w5_dist_i32", ElemTy::I32),
        ("w5_dist_u8", ElemTy::U8),
        ("w5_dist_u64", ElemTy::U64),
    ] {
        let f = build_multiwidth_distributive_fn(name, ty);
        let (base_nodes, base_insns, base_bytes, base_energy_pj, _base_opt) =
            measure_cubical_mode(&f, false);
        let (opt_nodes, opt_insns, opt_bytes, opt_energy_pj, opt) =
            measure_cubical_mode(&f, true);
        eprintln!(
            "K4_RECEIPT fn={name} base=({base_nodes},{base_insns},{base_bytes},{base_energy_pj}) opt=({opt_nodes},{opt_insns},{opt_bytes},{opt_energy_pj})"
        );
        assert!(
            opt_nodes < base_nodes
                && opt_insns < base_insns
                && opt_bytes < base_bytes
                && opt_energy_pj < base_energy_pj,
            "expected strict cubical compression on {name}: opt=({opt_nodes},{opt_insns},{opt_bytes},{opt_energy_pj}) vs base=({base_nodes},{base_insns},{base_bytes},{base_energy_pj})"
        );
        let a = ty.cast_i64(rng.next_u64() as i64);
        let b = ty.cast_i64(rng.next_u64() as i64);
        let c = ty.cast_i64(rng.next_u64() as i64);
        let orig = ty.cast_i64(f.eval(&[a, b, c], &mut []).expect("orig eval")[0]);
        let opt_v = ty.cast_i64(
            opt.optimized
                .func
                .eval(&[a, b, c], &mut [])
                .expect("opt eval")[0],
        );
        let x86_v = ty.cast_i64(exec_x86_scalar(name, &f, &[a, b, c]));
        assert_eq!(opt_v, orig, "opt vs orig mismatch on {name}");
        assert_eq!(x86_v, orig, "X86Exec vs orig mismatch on {name}");

        let a2 = ty.cast_i64(a.wrapping_add(1));
        let x86_cf = ty.cast_i64(exec_x86_scalar(&format!("{name}_cf"), &f, &[a2, b, c]));
        assert_ne!(x86_v, x86_cf, "counterfactual failed on {name}");
    }

    // Shl(x, W) must fail closed with FaultShift for every width W in {8, 32, 64}.
    for (name, ty) in [
        ("w5_shl_oob_u8", ElemTy::U8),
        ("w5_shl_oob_u32", ElemTy::U32),
        ("w5_shl_oob_i32", ElemTy::I32),
        ("w5_shl_oob_u64", ElemTy::U64),
    ] {
        let w = ty.bits();
        let f = build_binary_width_fn(name, ty, |func, root, x, s| {
            func.push_node(root, ty, Op::Shl(x, s))
        });
        let err = f
            .eval(&[1, i64::from(w)], &mut [])
            .expect_err("Shl(x, W) must reject out-of-range shift");
        assert!(
            matches!(err, DangerSignal::FaultShift { width, .. } if width == w),
            "expected FaultShift(width={w}) for {name}, got {err:?}"
        );
    }
}

#[test]
fn wave5_frozen_tcb_loc_and_tissue_size_invariants() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let tcb_dir = manifest_dir.join("src").join("tcb");
    let mut tcb_files = Vec::new();
    collect_rs_files(&tcb_dir, &mut tcb_files);
    tcb_files.sort();
    let total_tcb_loc: usize = tcb_files
        .iter()
        .map(|p| {
            let text =
                fs::read_to_string(p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
            text.bytes().filter(|&b| b == b'\n').count()
        })
        .sum();
    assert_eq!(
        total_tcb_loc, FROZEN_TCB_LOC,
        "frozen L_tcb drifted from {FROZEN_TCB_LOC} to {total_tcb_loc}"
    );

    let src_dir = manifest_dir.join("src");
    let mut src_files = Vec::new();
    collect_rs_files(&src_dir, &mut src_files);
    src_files.sort();
    assert!(!src_files.is_empty(), "expected src/**/*.rs files");
    for path in src_files {
        let len = fs::metadata(&path)
            .unwrap_or_else(|e| panic!("stat {}: {e}", path.display()))
            .len();
        assert!(
            len < MAX_TISSUE_BYTES,
            "tissue file {} exceeds {MAX_TISSUE_BYTES} B ({len} B)",
            path.display()
        );
    }
}
