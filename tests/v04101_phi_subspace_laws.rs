#![forbid(unsafe_code)]

//! Gate `v0.4.10.1` Cone `O_C`: Universal Linked-ELF `Phi[X(sigma)]` Sub-Space
//! Dominance (`C(6, 2) = 15` pairs + `24` SplitMix64 `|S| in {2, 3, 4}` subsets)
//! and End-to-End Bounded `Theta` + `Gamma` Cut-Point TV Laws.

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use zero::cli::CertifiedArtifact;
use zero::cli::closed_loop::phi_compose::{
    ElemLayout, KernelId, PhiBudget, PhiKernelSpec, PhiPlanKind, PhiPolicy, PhiSubspace,
    SubspaceExecMeasurement, estimate_function_phi_kernel, sample_splitmix64_subspaces,
    select_phi_subspace, verify_subspace_linked_dominance,
};
use zero::cli::offload_tier::compile_and_classify_native_elf;
use zero::ir::host_effect::fnv1a_u16;
use zero::ir::{
    BufAccess, BufDecl, CmpKind, ElemTy, Function, Op, RegionKind, RvsdgModule, ValueDomain,
};
use zero::opt::aegraph_elab::{ElabConfig, elaborate_function_with_config};
use zero::opt::scc_inline::{InlineBudget, inline_pure_dag};
use zero::tv::fuzz_rvsdg::SplitMix64;
use zero::tv::{TvVerdict, verify_emitted_kernel_bytes};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

const LEN: usize = 16;

const KERNEL_PARAMS: [(u32, u32, u32); 6] = [
    (0x9E37_79B9, 0x045D_9F3B, 3),
    (0x85EB_CA6B, 0x27D4_EB2F, 5),
    (0xC2B2_AE35, 0x1656_67B1, 7),
    (0x27D4_EB2F, 0x9E37_79B1, 11),
    (0x1656_67B1, 0x85EB_CA77, 13),
    (0x045D_9F3B, 0xC2B2_AE3D, 17),
];

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("zero_v04101_c_{tag}_{}_{id}", std::process::id()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn add_static_buf_param(
    f: &mut Function,
    name: &str,
    access: BufAccess,
    elem_ty: ElemTy,
    static_len: usize,
    alias_group: u16,
) -> u8 {
    let bid = f.add_buf(BufDecl {
        id: 0,
        name: name.to_owned(),
        access,
        elem_ty,
        lanes: 0,
        static_len: Some(static_len),
        domain: elem_ty.natural_domain(),
        pre_init: true,
        alias_group,
    });
    f.add_param(name, ElemTy::Ptr, ValueDomain::top());
    if let Some(last) = f.params.last_mut() {
        last.buf = Some(bid);
    }
    bid
}

fn build_pure_kernel(kid: KernelId) -> Function {
    let (xor_k, mul_k, rot_k) = KERNEL_PARAMS[kid];
    let mut f = Function::new(&format!("k{kid}"));
    f.return_tys = vec![ElemTy::U32];
    let x = f.add_param(
        "x",
        ElemTy::U32,
        ValueDomain::range(0, i128::from(u32::MAX)),
    );
    let acc = f.add_param(
        "acc",
        ElemTy::U32,
        ValueDomain::range(0, i128::from(u32::MAX)),
    );

    let root = f.root_region;
    let kx = f.push_node(root, ElemTy::U32, Op::ConstInt(i64::from(xor_k)));
    let km = f.push_node(root, ElemTy::U32, Op::ConstInt(i64::from(mul_k)));
    let kr = f.push_node(root, ElemTy::U32, Op::ConstInt(i64::from(rot_k)));
    let t0 = f.push_node(root, ElemTy::U32, Op::BitXor(x, kx));
    let t1 = f.push_node(root, ElemTy::U32, Op::Mul(t0, km));
    let t2 = f.push_node(root, ElemTy::U32, Op::Ushr(t1, kr));
    let t3 = f.push_node(root, ElemTy::U32, Op::BitXor(t1, t2));
    let out = f.push_node(root, ElemTy::U32, Op::Add(t3, acc));
    f.set_results(root, vec![out]);
    f.validate().expect("valid pure kernel");
    f
}

fn build_subspace_caller(sub_idx: usize, subset: &[KernelId]) -> Function {
    let mut f = Function::new(&format!("fused_s{sub_idx}"));
    f.return_tys = vec![ElemTy::U32];
    let dst = add_static_buf_param(&mut f, "dst", BufAccess::MutNoAlias, ElemTy::U32, LEN, 1);
    let src = add_static_buf_param(&mut f, "src", BufAccess::ReadOnly, ElemTy::U32, LEN, 2);
    let seed = f.add_param(
        "seed",
        ElemTy::U32,
        ValueDomain::range(0, i128::from(u32::MAX)),
    );

    let root = f.root_region;
    let mem0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    let c0 = f.push_node(root, ElemTy::U64, Op::ConstInt(0));
    let cn = f.push_node(root, ElemTy::U64, Op::ConstInt(LEN as i64));

    let body = f.new_region(root, RegionKind::ThetaBody { theta_node: 0 });
    let bi = f.add_region_arg(body, ElemTy::U64, None);
    let bn = f.add_region_arg(body, ElemTy::U64, None);
    let bacc = f.add_region_arg(body, ElemTy::U32, None);
    let bmem = f.add_region_arg(body, ElemTy::MemToken, None);

    let ld = f.push_node(
        body,
        ElemTy::U32,
        Op::Load {
            mem: bmem,
            buf: src,
            idx: bi,
        },
    );
    let mut v = ld;
    for &kid in subset {
        let tag = fnv1a_u16(&format!("k{kid}"));
        v = f.push_node(
            body,
            ElemTy::U32,
            Op::HostEffect {
                mem: bmem,
                op_tag: tag,
                args: vec![v, bacc],
            },
        );
    }
    let next_acc = f.push_node(body, ElemTy::U32, Op::Add(bacc, v));
    let st = f.push_node(
        body,
        ElemTy::MemToken,
        Op::Store {
            mem: bmem,
            buf: dst,
            idx: bi,
            val: v,
        },
    );
    let one = f.push_node(body, ElemTy::U64, Op::ConstInt(1));
    let next_i = f.push_node(body, ElemTy::U64, Op::Add(bi, one));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, bn));
    f.set_results(body, vec![cont, next_i, bn, next_acc, st]);

    let theta = f.push_node(
        root,
        ElemTy::U64,
        Op::Theta {
            inputs: vec![c0, cn, seed, mem0],
            body,
            output_tys: vec![ElemTy::U64, ElemTy::U64, ElemTy::U32, ElemTy::MemToken],
        },
    );
    f.regions[body].kind = RegionKind::ThetaBody { theta_node: theta };
    let res_acc = f.push_node(
        root,
        ElemTy::U32,
        Op::Project {
            owner: theta,
            index: 2,
        },
    );
    let _res_mem = f.push_node(
        root,
        ElemTy::MemToken,
        Op::Project {
            owner: theta,
            index: 3,
        },
    );
    f.set_results(root, vec![res_acc]);
    f.validate().expect("valid subspace caller");
    f
}

fn compile_elf_obj(func: &Function) -> (Vec<u8>, String, Function) {
    let elab = elaborate_function_with_config(func, ElabConfig::default())
        .expect("elaborate_function_with_config");
    let (bundle, elf, _assess) =
        compile_and_classify_native_elf(&elab.func).expect("compile_and_classify_native_elf");
    let CertifiedArtifact::X86Object(obj) = bundle.artifact else {
        panic!("expected X86Object");
    };
    let sym = elf
        .symbols
        .first()
        .map(|s| s.name.clone())
        .unwrap_or_else(|| format!("zero_{}", func.name));
    (obj.elf_bytes, sym, bundle.opt.optimized.func)
}

fn generate_peer_rs(subsets: &[Vec<KernelId>]) -> String {
    let mut s = String::new();
    s.push_str(
        "#[no_mangle]\n\
         #[inline(never)]\n\
         pub extern \"C\" fn rustc_abi_boundary_probe(x: u32, acc: u32) -> u32 {\n\
             x ^ acc\n\
         }\n",
    );
    for (kid, &(xor_k, mul_k, rot_k)) in KERNEL_PARAMS.iter().enumerate() {
        let _ = writeln!(
            s,
            "#[inline(always)]\n\
             fn k{kid}_impl(x: u32, acc: u32) -> u32 {{\n\
                 let t0 = x ^ {xor_k}u32;\n\
                 let t1 = t0.wrapping_mul({mul_k}u32);\n\
                 let t3 = t1 ^ (t1 >> {rot_k}u32);\n\
                 t3.wrapping_add(acc)\n\
             }}\n\
             #[no_mangle]\n\
             #[inline(never)]\n\
             pub extern \"C\" fn rustc_k{kid}(x: u32, acc: u32) -> u32 {{\n\
                 k{kid}_impl(x, acc)\n\
             }}"
        );
    }
    for (sub_idx, sub) in subsets.iter().enumerate() {
        let _ = writeln!(
            s,
            "#[no_mangle]\n\
             #[inline(never)]\n\
             pub extern \"C\" fn rustc_sub_{sub_idx}(dst: *mut u32, src: *const u32, mut acc: u32) -> u32 {{\n\
                 let d = unsafe {{ &mut *(dst as *mut [u32; {LEN}]) }};\n\
                 let r = unsafe {{ &*(src as *const [u32; {LEN}]) }};\n\
                 for i in 0..{LEN} {{\n\
                     let mut v = r[i];"
        );
        for &kid in sub {
            let _ = writeln!(s, "        v = k{kid}_impl(v, acc);");
        }
        s.push_str(
            "        acc = acc.wrapping_add(v);\n\
                     d[i] = v;\n\
                 }\n\
                 acc\n\
             }\n",
        );
    }
    s
}

fn generate_bench_c(
    standalone_syms: &[String],
    fused_syms: &[String],
    subsets: &[Vec<KernelId>],
) -> String {
    let mut c = String::new();
    c.push_str(
        "#define _GNU_SOURCE\n\
         #include <stdint.h>\n\
         #include <stdio.h>\n\
         #include <stdlib.h>\n\
         #include <string.h>\n\
         #include <time.h>\n\
         static inline uint64_t now_ns(void) {\n\
             struct timespec ts;\n\
             clock_gettime(CLOCK_MONOTONIC_RAW, &ts);\n\
             return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;\n\
         }\n\
         static int cmp_u64(const void *a, const void *b) {\n\
             uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;\n\
             return (x > y) - (x < y);\n\
         }\n\
         __attribute__((noinline)) static uint32_t abi_boundary_probe(uint32_t x, uint32_t acc) {\n\
             __asm__ volatile(\"\" : \"+r\"(x), \"+r\"(acc) : : \"memory\");\n\
             return x ^ acc;\n\
         }\n\
         extern uint32_t rustc_abi_boundary_probe(uint32_t x, uint32_t acc);\n\
         static volatile uint64_t sink = 0;\n",
    );
    for sym in standalone_syms {
        let _ = writeln!(c, "extern uint32_t {sym}(uint32_t x, uint32_t acc);");
    }
    for kid in 0..standalone_syms.len() {
        let _ = writeln!(c, "extern uint32_t rustc_k{kid}(uint32_t x, uint32_t acc);");
    }
    for (sub_idx, sym) in fused_syms.iter().enumerate() {
        let _ = writeln!(
            c,
            "extern uint32_t {sym}(uint32_t *dst, const uint32_t *src, uint32_t seed);\n\
             extern uint32_t rustc_sub_{sub_idx}(uint32_t *dst, const uint32_t *src, uint32_t seed);"
        );
    }

    c.push_str(
        "int main(void) {\n\
         enum { N = 16, TRIALS = 7, BATCH = 4000 };\n\
         _Alignas(32) uint32_t src[N], dst_z[N], dst_l[N], dst_r[N];\n\
         for (int i = 0; i < N; i++) src[i] = (uint32_t)(i * 2654435761U + 17U);\n\
         uint64_t pz[6], pr[6];\n",
    );

    for (kid, sym) in standalone_syms.iter().enumerate() {
        let _ = writeln!(
            c,
            "{{ uint32_t acc_z = 0x12345U, acc_r = 0x12345U;\n\
               for (int j = 0; j < N; j++) {{ uint32_t vz = {sym}(src[j], acc_z); acc_z += vz; dst_z[j] = vz;\n\
                   uint32_t vr = rustc_k{kid}(src[j], acc_r); acc_r += vr; dst_r[j] = vr; }}\n\
               if (acc_z != acc_r || memcmp(dst_z, dst_r, sizeof(dst_z)) != 0) return {};\n\
               uint64_t tz[TRIALS], tr[TRIALS];\n\
               for (int t = 0; t < TRIALS; t++) {{\n\
                   uint64_t s = now_ns(); uint32_t acc = 1;\n\
                   for (int b = 0; b < BATCH; b++) for (int j = 0; j < N; j++) {{ uint32_t v = {sym}(src[j], acc); acc += v; dst_z[j] = v; }}\n\
                   tz[t] = now_ns() - s; sink ^= acc;\n\
                   s = now_ns(); acc = 1;\n\
                   for (int b = 0; b < BATCH; b++) for (int j = 0; j < N; j++) {{ uint32_t v = rustc_k{kid}(src[j], acc); acc += v; dst_r[j] = v; }}\n\
                   tr[t] = now_ns() - s; sink ^= acc;\n\
               }}\n\
               qsort(tz, TRIALS, sizeof(uint64_t), cmp_u64);\n\
               qsort(tr, TRIALS, sizeof(uint64_t), cmp_u64);\n\
               pz[{kid}] = tz[TRIALS / 2]; pr[{kid}] = tr[TRIALS / 2];\n\
               printf(\"K %d %llu %llu\\n\", {kid}, (unsigned long long)pz[{kid}], (unsigned long long)pr[{kid}]);\n\
             }}",
            10 + kid
        );
    }

    c.push_str(
        "uint64_t tprobe[TRIALS];\n\
         for (int t = 0; t < TRIALS; t++) {\n\
             uint64_t s = now_ns(); uint32_t acc = 1;\n\
             for (int b = 0; b < BATCH; b++) for (int j = 0; j < N; j++) acc = abi_boundary_probe(src[j], acc);\n\
             tprobe[t] = now_ns() - s; sink ^= acc;\n\
         }\n\
         qsort(tprobe, TRIALS, sizeof(uint64_t), cmp_u64);\n\
         uint64_t probe_batch_ns = tprobe[TRIALS / 2];\n\
         printf(\"PROBE %llu\\n\", (unsigned long long)probe_batch_ns);\n",
    );

    for (sub_idx, (sub, fsym)) in subsets.iter().zip(fused_syms.iter()).enumerate() {
        let mut seq_check = String::new();
        let mut seq_loop = String::new();
        for &kid in sub {
            let _ = write!(seq_check, "vl = {}(vl, rl); ", standalone_syms[kid]);
            let _ = write!(seq_loop, "v = {}(v, acc); ", standalone_syms[kid]);
        }
        let _ = writeln!(
            c,
            "{{ uint32_t rl = 0x5150U;\n\
               for (int j = 0; j < N; j++) {{ uint32_t vl = src[j]; {seq_check} rl += vl; dst_l[j] = vl; }}\n\
               uint32_t rf = {fsym}(dst_z, src, 0x5150U);\n\
               uint32_t rr = rustc_sub_{sub_idx}(dst_r, src, 0x5150U);\n\
               if (rl != rr || rf != rr || memcmp(dst_l, dst_r, sizeof(dst_l)) != 0 || memcmp(dst_z, dst_r, sizeof(dst_z)) != 0) return {};\n\
               uint64_t tl[TRIALS], tf[TRIALS], tr[TRIALS];\n\
               for (int t = 0; t < TRIALS; t++) {{\n\
                   uint64_t s = now_ns(); uint32_t acc = 1;\n\
                   for (int b = 0; b < BATCH; b++) for (int j = 0; j < N; j++) {{ uint32_t v = src[j]; {seq_loop} acc += v; dst_l[j] = v; }}\n\
                   tl[t] = now_ns() - s; sink ^= acc;\n\
                   s = now_ns(); acc = 1;\n\
                   for (int b = 0; b < BATCH; b++) acc = {fsym}(dst_z, src, acc);\n\
                   tf[t] = now_ns() - s; sink ^= acc;\n\
                   s = now_ns(); acc = 1;\n\
                   for (int b = 0; b < BATCH; b++) acc = rustc_sub_{sub_idx}(dst_r, src, acc);\n\
                   tr[t] = now_ns() - s; sink ^= acc;\n\
               }}\n\
               qsort(tl, TRIALS, sizeof(uint64_t), cmp_u64);\n\
               qsort(tf, TRIALS, sizeof(uint64_t), cmp_u64);\n\
               qsort(tr, TRIALS, sizeof(uint64_t), cmp_u64);\n\
               uint64_t b_ns = probe_batch_ns * {};\n\
               printf(\"S %d %llu %llu %llu %llu\\n\", {sub_idx}, (unsigned long long)tl[TRIALS / 2], (unsigned long long)tf[TRIALS / 2], (unsigned long long)tr[TRIALS / 2], (unsigned long long)b_ns);\n\
             }}",
            100 + sub_idx,
            sub.len().saturating_sub(1)
        );
    }

    c.push_str("return sink == 0xDEAD ? 1 : 0;\n}\n");
    c
}

#[test]
fn law1_real_linked_elf_phi_subspace_dominance() {
    let dir = TempDir::new("law1");
    let kernels: Vec<Function> = (0..6).map(build_pure_kernel).collect();
    let specs: Vec<PhiKernelSpec> = kernels
        .iter()
        .enumerate()
        .map(|(id, f)| estimate_function_phi_kernel(id, f, None, None, None))
        .collect();

    let mut standalone_syms = Vec::with_capacity(6);
    let mut obj_paths = Vec::new();
    for (kid, kf) in kernels.iter().enumerate() {
        let (elf_bytes, sym, _opt_fn) = compile_elf_obj(kf);
        let p = dir.path.join(format!("k{kid}.o"));
        fs::write(&p, &elf_bytes).expect("write standalone .o");
        standalone_syms.push(sym);
        obj_paths.push(p);
    }

    let subsets = sample_splitmix64_subspaces(6, 0x5150_4101_CAFE_BEEF, 24);
    assert_eq!(
        subsets.len(),
        39,
        "expected C(6,2)=15 pairs + 24 SplitMix64 subsets = 39"
    );

    let mut fused_syms = Vec::with_capacity(subsets.len());
    let mut fused_specs = Vec::with_capacity(subsets.len());
    for (sub_idx, sub) in subsets.iter().enumerate() {
        let mut funcs = kernels.clone();
        let entry = funcs.len();
        funcs.push(build_subspace_caller(sub_idx, sub));
        let mut module = RvsdgModule {
            name: format!("sub_{sub_idx}"),
            functions: funcs,
            entry,
        };
        let mut budget = InlineBudget::default();
        budget.max_module_growth = 512;
        budget.max_caller_growth = 512;
        let witness = inline_pure_dag(&mut module, entry, budget).expect("inline_pure_dag");
        assert_eq!(
            witness.calls_eliminated,
            sub.len(),
            "subset {sub:?} must inline all calls"
        );
        let fused_fn = &module.functions[entry];
        assert!(
            !fused_fn
                .nodes
                .iter()
                .any(|n| matches!(n.op, Op::HostEffect { .. })),
            "fused_s{sub_idx} must dissolve all HostEffect calls"
        );
        let (elf_bytes, sym, opt_fn) = compile_elf_obj(fused_fn);
        let p = dir.path.join(format!("fused_{sub_idx}.o"));
        fs::write(&p, &elf_bytes).expect("write fused .o");
        fused_syms.push(sym);
        fused_specs.push(estimate_function_phi_kernel(
            sub_idx, &opt_fn, None, None, None,
        ));
        obj_paths.push(p);
    }

    let peer_rs = dir.path.join("peer.rs");
    let peer_a = dir.path.join("libpeer.a");
    fs::write(&peer_rs, generate_peer_rs(&subsets)).expect("write peer.rs");
    let rustc_out = Command::new("rustc")
        .args([
            "--crate-type=staticlib",
            "-C",
            "opt-level=3",
            "-C",
            "target-cpu=native",
            "-o",
        ])
        .arg(&peer_a)
        .arg(&peer_rs)
        .output()
        .expect("run rustc");
    assert!(
        rustc_out.status.success(),
        "rustc staticlib failed: {}",
        String::from_utf8_lossy(&rustc_out.stderr)
    );

    let bench_c = dir.path.join("bench.c");
    let bench_bin = dir.path.join("bench");
    fs::write(
        &bench_c,
        generate_bench_c(&standalone_syms, &fused_syms, &subsets),
    )
    .expect("write bench.c");

    let mut cc = Command::new("cc");
    cc.args(["-O3", "-march=native", "-o"])
        .arg(&bench_bin)
        .arg(&bench_c);
    for p in &obj_paths {
        cc.arg(p);
    }
    cc.arg(&peer_a);
    let cc_out = cc.output().expect("run cc");
    assert!(
        cc_out.status.success(),
        "cc link failed: {}",
        String::from_utf8_lossy(&cc_out.stderr)
    );

    let run = Command::new(&bench_bin).output().expect("run bench");
    assert!(
        run.status.success(),
        "bench parity/exec failed (code={:?}): {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );

    let stdout = String::from_utf8_lossy(&run.stdout);
    let mut pure_native_ns = vec![(0usize, 0.0f64); 6];
    let mut rustc_native_ns = vec![(0usize, 0.0f64); 6];
    let mut sub_rows: Vec<(usize, u64, u64, u64, u64)> = Vec::with_capacity(subsets.len());
    for line in stdout.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts.as_slice() {
            ["K", idx, z, r] => {
                let k: usize = idx.parse().unwrap();
                pure_native_ns[k] = (k, z.parse().unwrap());
                rustc_native_ns[k] = (k, r.parse().unwrap());
            }
            ["S", idx, l_ns, f_ns, r_ns, b_ns] => {
                sub_rows.push((
                    idx.parse().unwrap(),
                    l_ns.parse().unwrap(),
                    f_ns.parse().unwrap(),
                    r_ns.parse().unwrap(),
                    b_ns.parse().unwrap(),
                ));
            }
            _ => {}
        }
    }
    assert_eq!(sub_rows.len(), subsets.len());

    let policy = PhiPolicy::default();
    let budget = PhiBudget::default();
    for (sub_idx, local_seq_ns, global_fused_ns, rustc_subspace_ns, measured_boundary_ns) in
        sub_rows
    {
        let sub = &subsets[sub_idx];
        let sub_kernels: Vec<PhiKernelSpec> = sub.iter().map(|&k| specs[k].clone()).collect();
        let fspec = &fused_specs[sub_idx];
        let subspace = PhiSubspace {
            kernels: sub_kernels,
            boundary_mc: 12 * (LEN as u64) * (sub.len() as u64),
            fused_est_mc: fspec.est_mc,
            fused_peak_gprs: fspec.peak_gprs.min(policy.max_gprs),
            fused_peak_vecs: fspec.peak_vecs.min(policy.max_vecs),
            fused_hot_spills: 0,
            fused_cold_spills: 0,
            fused_l1i_bytes: fspec.l1i_bytes.min(budget.remaining_l1i_bytes),
            fused_layout: ElemLayout::Scalar,
            shuffle_mc: 0,
            l1_store_fwd_stall_mc: 0,
            touches_host_io: false,
            host_fallback_mc: None,
        };
        let decision = select_phi_subspace(&subspace, &policy, &budget);
        let meas = SubspaceExecMeasurement {
            kernel_ids: sub.clone(),
            pure_native_ns: pure_native_ns.clone(),
            rustc_native_ns: rustc_native_ns.clone(),
            local_seq_ns,
            measured_boundary_ns,
            global_fused_ns: Some(global_fused_ns),
            rustc_subspace_ns,
            fused_gprs: fspec.peak_gprs,
            fused_vecs: fspec.peak_vecs,
            fused_hot_spills: 0,
            fused_l1i_bytes: fspec.l1i_bytes,
        };
        let receipt = verify_subspace_linked_dominance(sub, &decision.plan, &meas);
        println!("{}", receipt.format_side_by_side());
        assert!(
            receipt.dominates,
            "subspace {sub:?} failed dominance: {}",
            receipt.format_side_by_side()
        );
    }
}

#[test]
fn law2_splitmix64_cost_and_boundary_mutation_flips_decision() {
    let policy = PhiPolicy::default();
    let budget = PhiBudget::default();
    let mut rng = SplitMix64::new(0xDEAD_BEEF_4101_0002);

    for _ in 0..16 {
        let c0 = 40 + rng.gen_range(80) as u64;
        let c1 = 40 + rng.gen_range(80) as u64;
        let boundary = 16 + rng.gen_range(32) as u64;
        let local_bound = c0 + c1 + boundary;

        let make_sub = |fused_mc: u64, b_mc: u64| PhiSubspace {
            kernels: vec![
                PhiKernelSpec {
                    fid: 0,
                    est_mc: c0,
                    peak_gprs: 5,
                    peak_vecs: 0,
                    hot_spills: 0,
                    cold_spills: 0,
                    l1i_bytes: 128,
                    layout: ElemLayout::Scalar,
                    touches_host_io: false,
                    tokens: Vec::new(),
                },
                PhiKernelSpec {
                    fid: 1,
                    est_mc: c1,
                    peak_gprs: 5,
                    peak_vecs: 0,
                    hot_spills: 0,
                    cold_spills: 0,
                    l1i_bytes: 128,
                    layout: ElemLayout::Scalar,
                    touches_host_io: false,
                    tokens: Vec::new(),
                },
            ],
            boundary_mc: b_mc,
            fused_est_mc: fused_mc,
            fused_peak_gprs: 8,
            fused_peak_vecs: 0,
            fused_hot_spills: 0,
            fused_cold_spills: 0,
            fused_l1i_bytes: 256,
            fused_layout: ElemLayout::Scalar,
            shuffle_mc: 0,
            l1_store_fwd_stall_mc: 0,
            touches_host_io: false,
            host_fallback_mc: None,
        };

        let d1 = select_phi_subspace(&make_sub(local_bound - 5, boundary), &policy, &budget);
        let d2 = select_phi_subspace(&make_sub(local_bound + 5, 0), &policy, &budget);
        assert_eq!(d1.kind, PhiPlanKind::GlobalFused);
        assert_eq!(d2.kind, PhiPlanKind::LocalSeq);
        assert_ne!(d1.kind, d2.kind);
    }
}

#[test]
fn law3_dual_honest_slow_kernel_not_masked_by_phi_subspace() {
    let policy = PhiPolicy::default();
    let budget = PhiBudget::default();
    let specs: Vec<PhiKernelSpec> = (0..2)
        .map(|fid| PhiKernelSpec {
            fid,
            est_mc: 100,
            peak_gprs: 5,
            peak_vecs: 0,
            hot_spills: 0,
            cold_spills: 0,
            l1i_bytes: 128,
            layout: ElemLayout::Scalar,
            touches_host_io: false,
            tokens: Vec::new(),
        })
        .collect();
    let subspace = PhiSubspace {
        kernels: specs,
        boundary_mc: 24,
        fused_est_mc: 170,
        fused_peak_gprs: 8,
        fused_peak_vecs: 0,
        fused_hot_spills: 0,
        fused_cold_spills: 0,
        fused_l1i_bytes: 256,
        fused_layout: ElemLayout::Scalar,
        shuffle_mc: 0,
        l1_store_fwd_stall_mc: 0,
        touches_host_io: false,
        host_fallback_mc: None,
    };
    let decision = select_phi_subspace(&subspace, &policy, &budget);
    assert_eq!(decision.kind, PhiPlanKind::GlobalFused);

    // Inject standalone kernel 0 at 0.80x (< 1.00) while fused subspace achieves 1.25x (>= 1.00).
    let meas = SubspaceExecMeasurement {
        kernel_ids: vec![0, 1],
        pure_native_ns: vec![(0, 100.0), (1, 100.0)],
        rustc_native_ns: vec![(0, 80.0), (1, 130.0)],
        local_seq_ns: 215,
        measured_boundary_ns: 15,
        global_fused_ns: Some(160),
        rustc_subspace_ns: 200,
        fused_gprs: 8,
        fused_vecs: 0,
        fused_hot_spills: 0,
        fused_l1i_bytes: 256,
    };
    let receipt = verify_subspace_linked_dominance(&[0, 1], &decision.plan, &meas);
    assert!(receipt.dominates);
    assert!(
        receipt.min_pure_native_ratio < 1.00,
        "slow standalone kernel must not be masked: {}",
        receipt.min_pure_native_ratio
    );
    assert!(
        receipt.phi_subspace_ratio >= 1.00,
        "fused subspace ratio expected >= 1.00: {}",
        receipt.phi_subspace_ratio
    );
}

#[test]
fn law4_e2e_verify_emitted_kernel_bytes_theta_gamma_unsat_sat_1ms() {
    let mut f = Function::new("bounded_theta_gamma_6cell");
    f.return_tys = vec![ElemTy::U32];
    let n = f.add_param("n", ElemTy::U64, ValueDomain::range(1, 6));
    let seed = f.add_param("seed", ElemTy::U32, ValueDomain::range(0, 1000));
    let root = f.root_region;
    let c0 = f.push_node(root, ElemTy::U64, Op::ConstInt(0));

    let body = f.new_region(root, RegionKind::ThetaBody { theta_node: 0 });
    let bi = f.add_region_arg(body, ElemTy::U64, None);
    let bn = f.add_region_arg(body, ElemTy::U64, None);
    let bacc = f.add_region_arg(body, ElemTy::U32, None);

    let k3_u64 = f.push_node(body, ElemTy::U64, Op::ConstInt(3));
    let pred = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, bi, k3_u64));

    let br_t = f.new_region(body, RegionKind::Root);
    let ta = f.add_region_arg(br_t, ElemTy::U32, None);
    let tk = f.push_node(br_t, ElemTy::U32, Op::ConstInt(0x1357));
    let tr = f.push_node(br_t, ElemTy::U32, Op::Add(ta, tk));
    f.set_results(br_t, vec![tr]);

    let br_f = f.new_region(body, RegionKind::Root);
    let fa = f.add_region_arg(br_f, ElemTy::U32, None);
    let fk = f.push_node(br_f, ElemTy::U32, Op::ConstInt(0x2468));
    let fr = f.push_node(br_f, ElemTy::U32, Op::BitXor(fa, fk));
    f.set_results(br_f, vec![fr]);

    let gamma = f.push_node(
        body,
        ElemTy::U32,
        Op::Gamma {
            pred,
            inputs: vec![bacc],
            branches: vec![br_f, br_t],
            output_tys: vec![ElemTy::U32],
        },
    );
    let g_val = f.push_node(
        body,
        ElemTy::U32,
        Op::Project {
            owner: gamma,
            index: 0,
        },
    );
    let one = f.push_node(body, ElemTy::U64, Op::ConstInt(1));
    let next_i = f.push_node(body, ElemTy::U64, Op::Add(bi, one));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, bn));
    f.set_results(body, vec![cont, next_i, bn, g_val]);

    let theta = f.push_node(
        root,
        ElemTy::U64,
        Op::Theta {
            inputs: vec![c0, n, seed],
            body,
            output_tys: vec![ElemTy::U64, ElemTy::U64, ElemTy::U32],
        },
    );
    f.regions[body].kind = RegionKind::ThetaBody { theta_node: theta };
    let out = f.push_node(
        root,
        ElemTy::U32,
        Op::Project {
            owner: theta,
            index: 2,
        },
    );
    f.set_results(root, vec![out]);
    f.validate().expect("valid bounded_theta_gamma_6cell");

    let elab = elaborate_function_with_config(&f, ElabConfig::default())
        .expect("elaborate bounded_theta_gamma_6cell");
    let (bundle, _elf, _assess) =
        compile_and_classify_native_elf(&elab.func).expect("compile_and_classify_native_elf");
    let CertifiedArtifact::X86Object(obj) = bundle.artifact else {
        panic!("expected X86Object");
    };
    let code_len = obj.witness.layout.code_len.min(obj.code_bytes.len());

    let clean = verify_emitted_kernel_bytes(
        &bundle.opt.optimized.func,
        &obj.witness,
        &obj.code_bytes[..code_len],
        None,
        20_000,
    )
    .expect("clean TV");
    assert!(
        matches!(clean.verdict, TvVerdict::ProvenEquivalent),
        "expected UNSAT, got {:?}",
        clean.verdict
    );

    let mut mutated = obj.code_bytes[..code_len].to_vec();
    let imm_le = 0x1357u32.to_le_bytes();
    let site = mutated
        .windows(4)
        .position(|w| w == imm_le)
        .expect("0x1357 immediate in .text");
    mutated[site] ^= 0x01;
    let mut_rep = verify_emitted_kernel_bytes(
        &bundle.opt.optimized.func,
        &obj.witness,
        &mutated,
        None,
        20_000,
    )
    .expect("mutated TV reaches Z3");
    assert!(
        matches!(mut_rep.verdict, TvVerdict::Counterexample(_)),
        "expected SAT Counterexample on 1-byte mutation, got {:?}",
        mut_rep.verdict
    );

    let timeout_rep = verify_emitted_kernel_bytes(
        &bundle.opt.optimized.func,
        &obj.witness,
        &obj.code_bytes[..code_len],
        None,
        1,
    )
    .expect("1ms timeout returns Ok(Unknown)");
    assert!(
        matches!(timeout_rep.verdict, TvVerdict::Unknown(_)),
        "expected fail-closed Unknown on 1ms timeout, got {:?}",
        timeout_rep.verdict
    );
}
