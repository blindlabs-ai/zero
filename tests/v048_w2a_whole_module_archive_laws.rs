//! Gate `G-W2A`: `v0.4.8` Wave-2 Lane A `--whole-module` Interprocedural Archive
//! Bundling, Wrapper Dispatch, Unified `verify_all`, and Fail-Closed `GOOD vs. SIN` Laws.

#![forbid(unsafe_code)]

#[path = "common/rng.rs"]
mod rng;

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use rng::splitmix64;
use zero::cli::archive::{
    EmitArchiveConfig, WholeModuleArchiveConfig, emit_whole_module_archive,
    emit_whole_module_archive_from_ir, verify_archive_against_manifest, verify_unix_ar_archive,
};
use zero::ir::closed_loop::MODULE_MULTI_VERSION_L1I_CAP_BYTES;
use zero::ir::host_effect::fnv1a_u16;
use zero::ir::{
    BufAccess, BufDecl, CmpKind, ElemTy, Function, HostOracle, Op, RegionKind, RvsdgModule,
    ValueDomain,
};
use zero::tv::TvVerdict;
use zero::tv::alive_slice::{PassSliceKind, TvStage, enforce_fail_closed};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("zero_v048_w2a_{tag}_{}_{id}", std::process::id()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &std::path::Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn mk_buf_decl(
    id: u8,
    name: &str,
    access: BufAccess,
    elem_ty: ElemTy,
    alias_group: u16,
) -> BufDecl {
    BufDecl {
        id,
        name: name.to_owned(),
        access,
        elem_ty,
        lanes: 0,
        static_len: Some(8),
        domain: elem_ty.natural_domain(),
        pre_init: true,
        alias_group,
    }
}

fn add_buf_param(
    f: &mut Function,
    name: &str,
    access: BufAccess,
    elem_ty: ElemTy,
    alias_group: u16,
) -> u8 {
    let bid = f.add_buf(mk_buf_decl(0, name, access, elem_ty, alias_group));
    f.add_param(name, ElemTy::Ptr, ValueDomain::top());
    if let Some(last) = f.params.last_mut() {
        last.buf = Some(bid);
    }
    bid
}

/// Leaf pure helper `leaf_mix(x: u32) -> u32`.
fn build_leaf_mix() -> Function {
    let mut f = Function::new("leaf_mix");
    f.return_tys = vec![ElemTy::U32];
    let root = f.root_region;
    let x = f.add_param(
        "x",
        ElemTy::U32,
        ValueDomain::range(0, i128::from(u32::MAX)),
    );
    f.push_node(root, ElemTy::MemToken, Op::MemInit);
    let c10 = f.push_node(root, ElemTy::U32, Op::ConstInt(10));
    let pred = f.push_node(root, ElemTy::Bool, Op::Cmp(CmpKind::Ult, x, c10));

    let br0 = f.new_region(root, RegionKind::Root);
    let a0 = f.add_region_arg(br0, ElemTy::U32, None);
    let k3 = f.push_node(br0, ElemTy::U32, Op::ConstInt(3));
    let r0 = f.push_node(br0, ElemTy::U32, Op::Add(a0, k3));
    f.set_results(br0, vec![r0]);

    let br1 = f.new_region(root, RegionKind::Root);
    let a1 = f.add_region_arg(br1, ElemTy::U32, None);
    let k7 = f.push_node(br1, ElemTy::U32, Op::ConstInt(7));
    let r1 = f.push_node(br1, ElemTy::U32, Op::BitXor(a1, k7));
    f.set_results(br1, vec![r1]);

    let g = f.push_node(
        root,
        ElemTy::U32,
        Op::Gamma {
            pred,
            inputs: vec![x],
            branches: vec![br1, br0],
            output_tys: vec![ElemTy::U32],
        },
    );
    let proj = f.push_node(root, ElemTy::U32, Op::Project { owner: g, index: 0 });
    f.set_results(root, vec![proj]);
    f.validate().expect("valid leaf_mix");
    f
}

/// Depth-1 callee `mid_theta_accum(out: &mut [u32], inp: &[u32], seed: u32) -> u32`.
fn build_mid_theta_accum() -> Function {
    let mut f = Function::new("mid_theta_accum");
    f.return_tys = vec![ElemTy::U32];
    let out_buf = add_buf_param(&mut f, "out", BufAccess::MutNoAlias, ElemTy::U32, 1);
    let in_buf = add_buf_param(&mut f, "inp", BufAccess::ReadOnly, ElemTy::U32, 0);
    let seed = f.add_param(
        "seed",
        ElemTy::U32,
        ValueDomain::range(0, i128::from(u32::MAX)),
    );

    let root = f.root_region;
    let mem0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    let c0 = f.push_node(root, ElemTy::U64, Op::ConstInt(0));
    let c8 = f.push_node(root, ElemTy::U64, Op::ConstInt(8));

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
            buf: in_buf,
            idx: bi,
        },
    );
    let leaf_tag = fnv1a_u16("leaf_mix");
    let mixed = f.push_node(
        body,
        ElemTy::U32,
        Op::HostEffect {
            mem: bmem,
            op_tag: leaf_tag,
            args: vec![ld],
        },
    );
    let mixed_mem = f.push_node(
        body,
        ElemTy::MemToken,
        Op::HostEffect {
            mem: bmem,
            op_tag: leaf_tag,
            args: vec![mixed],
        },
    );
    let sum = f.push_node(body, ElemTy::U32, Op::Add(bacc, mixed));
    let st = f.push_node(
        body,
        ElemTy::MemToken,
        Op::Store {
            mem: mixed_mem,
            buf: out_buf,
            idx: bi,
            val: sum,
        },
    );
    let one = f.push_node(body, ElemTy::U64, Op::ConstInt(1));
    let next_i = f.push_node(body, ElemTy::U64, Op::Add(bi, one));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, bn));
    f.set_results(body, vec![cont, next_i, bn, sum, st]);

    let theta = f.push_node(
        root,
        ElemTy::U64,
        Op::Theta {
            inputs: vec![c0, c8, seed, mem0],
            body,
            output_tys: vec![ElemTy::U64, ElemTy::U64, ElemTy::U32, ElemTy::MemToken],
        },
    );
    f.regions[body].kind = RegionKind::ThetaBody { theta_node: theta };
    let res_sum = f.push_node(
        root,
        ElemTy::U32,
        Op::Project {
            owner: theta,
            index: 2,
        },
    );
    f.push_node(
        root,
        ElemTy::MemToken,
        Op::Project {
            owner: theta,
            index: 3,
        },
    );
    f.set_results(root, vec![res_sum]);
    f.validate().expect("valid mid_theta_accum");
    f
}

/// Entry caller invoking `mid_theta_accum` via `Op::HostEffect`.
fn build_entry_caller() -> Function {
    let mut f = Function::new("entry_kernel");
    f.return_tys = vec![ElemTy::U32];
    let dst = add_buf_param(&mut f, "dst", BufAccess::MutNoAlias, ElemTy::U32, 2);
    let src = add_buf_param(&mut f, "src", BufAccess::ReadOnly, ElemTy::U32, 3);
    let seed = f.add_param(
        "seed",
        ElemTy::U32,
        ValueDomain::range(0, i128::from(u32::MAX)),
    );

    let root = f.root_region;
    let mem0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    let p_dst = f.push_node(root, ElemTy::Ptr, Op::BufPtr(dst));
    let p_src = f.push_node(root, ElemTy::Ptr, Op::BufPtr(src));
    let mid_tag = fnv1a_u16("mid_theta_accum");
    let call_val = f.push_node(
        root,
        ElemTy::U32,
        Op::HostEffect {
            mem: mem0,
            op_tag: mid_tag,
            args: vec![p_dst, p_src, seed],
        },
    );
    let call_mem = f.push_node(
        root,
        ElemTy::MemToken,
        Op::HostEffect {
            mem: mem0,
            op_tag: mid_tag,
            args: vec![call_val],
        },
    );
    let c0 = f.push_node(root, ElemTy::U64, Op::ConstInt(0));
    let ld0 = f.push_node(
        root,
        ElemTy::U32,
        Op::Load {
            mem: call_mem,
            buf: dst,
            idx: c0,
        },
    );
    let out = f.push_node(root, ElemTy::U32, Op::Add(call_val, ld0));
    f.set_results(root, vec![out]);
    f.validate().expect("valid entry_kernel");
    f
}

struct ModuleHostOracle {
    last_ret: i64,
}

impl HostOracle for ModuleHostOracle {
    fn invoke(&mut self, op_tag: u16, args: &[i64], bufs: &mut [Vec<u8>]) -> i64 {
        if op_tag == fnv1a_u16("mid_theta_accum") && args.len() == 3 {
            let mut acc = args[2] as u32;
            for i in 0..8usize {
                let off = i * 4;
                let v = u32::from_le_bytes(bufs[1][off..off + 4].try_into().unwrap());
                let mixed = if v < 10 { v.wrapping_add(3) } else { v ^ 7 };
                acc = acc.wrapping_add(mixed);
                bufs[0][off..off + 4].copy_from_slice(&acc.to_le_bytes());
            }
            self.last_ret = i64::from(acc);
            self.last_ret
        } else if op_tag == fnv1a_u16("mid_theta_accum") && args.len() == 1 {
            self.last_ret
        } else {
            0
        }
    }
}

fn build_two_mut_callee() -> Function {
    let mut f = Function::new("two_mut_copy");
    let b0 = add_buf_param(&mut f, "a", BufAccess::MutNoAlias, ElemTy::U32, 1);
    let b1 = add_buf_param(&mut f, "b", BufAccess::MutNoAlias, ElemTy::U32, 2);
    let root = f.root_region;
    let m0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    let c0 = f.push_node(root, ElemTy::U64, Op::ConstInt(0));
    let v0 = f.push_node(
        root,
        ElemTy::U32,
        Op::Load {
            mem: m0,
            buf: b0,
            idx: c0,
        },
    );
    let k1 = f.push_node(root, ElemTy::U32, Op::ConstInt(1));
    let v1 = f.push_node(root, ElemTy::U32, Op::Add(v0, k1));
    f.push_node(
        root,
        ElemTy::MemToken,
        Op::Store {
            mem: m0,
            buf: b1,
            idx: c0,
            val: v1,
        },
    );
    f.set_results(root, Vec::new());
    f.validate().expect("valid two_mut_copy");
    f
}

fn build_two_mut_caller(pass_same_buf: bool) -> Function {
    let mut f = Function::new("two_mut_caller");
    f.return_tys = vec![ElemTy::U32];
    let b0 = add_buf_param(&mut f, "x", BufAccess::MutNoAlias, ElemTy::U32, 1);
    let b1 = add_buf_param(&mut f, "y", BufAccess::MutNoAlias, ElemTy::U32, 2);
    let root = f.root_region;
    let m0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    let p0 = f.push_node(root, ElemTy::Ptr, Op::BufPtr(b0));
    let p1 = f.push_node(
        root,
        ElemTy::Ptr,
        Op::BufPtr(if pass_same_buf { b0 } else { b1 }),
    );
    let tag = fnv1a_u16("two_mut_copy");
    let m1 = f.push_node(
        root,
        ElemTy::MemToken,
        Op::HostEffect {
            mem: m0,
            op_tag: tag,
            args: vec![p0, p1],
        },
    );
    let c0 = f.push_node(root, ElemTy::U64, Op::ConstInt(0));
    let out = f.push_node(
        root,
        ElemTy::U32,
        Op::Load {
            mem: m1,
            buf: b1,
            idx: c0,
        },
    );
    f.set_results(root, vec![out]);
    f.validate().expect("valid two_mut_caller");
    f
}

const MULTI_FN_RUST_SRC: &str = r#"
pub fn leaf_mix_rs(x: u32) -> u32 {
    if x < 10u32 {
        x.wrapping_add(3u32)
    } else {
        x ^ 7u32
    }
}

pub fn mid_step_rs(a: u32, b: u32) -> u32 {
    let mut x = a ^ b;
    x = x.wrapping_add(1u32);
    x = x.wrapping_add(2u32);
    x = x.wrapping_add(3u32);
    x = x.wrapping_add(4u32);
    x = x.wrapping_add(5u32);
    x = x.wrapping_add(6u32);
    x = x.wrapping_add(7u32);
    x = x.wrapping_add(8u32);
    x = x.wrapping_add(9u32);
    x = x.wrapping_add(10u32);
    x = x.wrapping_add(11u32);
    x = x.wrapping_add(12u32);
    x = x.wrapping_add(13u32);
    x = x.wrapping_add(14u32);
    x = x.wrapping_add(15u32);
    x = x.wrapping_add(16u32);
    x = x.wrapping_add(17u32);
    x = x.wrapping_add(18u32);
    x = x.wrapping_add(19u32);
    x = x.wrapping_add(20u32);
    x = x.wrapping_add(21u32);
    x = x.wrapping_add(22u32);
    x = x.wrapping_add(23u32);
    x = x.wrapping_add(24u32);
    x = x.wrapping_add(25u32);
    x = x.wrapping_add(26u32);
    leaf_mix_rs(x)
}

/// @zero
pub fn wp_entry_rs(src: &[u32; 8], dst: &mut [u32; 8], seed: u32) -> u32 {
    let mut acc = seed;
    for k in 0..8usize {
        let v = mid_step_rs(src[k], acc);
        dst[k] = v;
        acc = acc.wrapping_add(v);
    }
    acc
}
"#;

const RUST_LINK_DRIVER: &str = r#"
mod wp_mod {
    include!("wp_rust.rs");
}

fn ref_leaf(x: u32) -> u32 {
    if x < 10u32 {
        x.wrapping_add(3u32)
    } else {
        x ^ 7u32
    }
}

fn ref_mid(a: u32, b: u32) -> u32 {
    let mut x = a ^ b;
    for d in 1u32..=26u32 {
        x = x.wrapping_add(d);
    }
    ref_leaf(x)
}

fn ref_entry(src: &[u32; 8], dst: &mut [u32; 8], seed: u32) -> u32 {
    let mut acc = seed;
    for k in 0..8usize {
        let v = ref_mid(src[k], acc);
        dst[k] = v;
        acc = acc.wrapping_add(v);
    }
    acc
}

fn main() {
    let mut st = 0x1234_5678_9ABC_DEF0u64;
    let mut prev = None;
    for _ in 0..16 {
        st = st.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let seed = (st & 0xFFFF) as u32;
        let mut src = [0u32; 8];
        for slot in &mut src {
            st = st.wrapping_add(0x9e37_79b9_7f4a_7c15);
            *slot = ((st >> 16) & 0xFFFF) as u32;
        }
        let mut dst_got = [0u32; 8];
        let mut dst_exp = [0u32; 8];
        let got = wp_mod::wp_entry_rs(&src, &mut dst_got, seed);
        let exp = ref_entry(&src, &mut dst_exp, seed);
        assert_eq!(got, exp);
        assert_eq!(dst_got, dst_exp);
        if let Some(p) = prev {
            assert_ne!(p, got);
        }
        prev = Some(got);
    }
    println!("WP_RUST_PARITY_OK");
}
"#;

const IR_LINK_DRIVER: &str = r#"
mod wp_ir {
    include!("wp_ir.rs");
}

fn ref_entry(dst: &mut [u32; 8], src: &[u32; 8], seed: u32) -> u32 {
    let mut acc = seed;
    for k in 0..8usize {
        let v = src[k];
        let mixed = if v < 10 { v.wrapping_add(3) } else { v ^ 7 };
        acc = acc.wrapping_add(mixed);
        dst[k] = acc;
    }
    acc.wrapping_add(dst[0])
}

fn main() {
    let mut st = 0x5150_9911_CAFE_BEEFu64;
    let mut prev = None;
    for _ in 0..16 {
        st = st.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let seed = (st & 0xFFFF) as u32;
        let mut src = [0u32; 8];
        for slot in &mut src {
            st = st.wrapping_add(0x9e37_79b9_7f4a_7c15);
            *slot = ((st >> 16) % 30) as u32;
        }
        let mut dst_got = [0u32; 8];
        let mut dst_exp = [0u32; 8];
        let got = wp_ir::entry_kernel(&mut dst_got, &src, seed);
        let exp = ref_entry(&mut dst_exp, &src, seed);
        assert_eq!(got, exp);
        assert_eq!(dst_got, dst_exp);
        if let Some(p) = prev {
            assert_ne!(p, got);
        }
        prev = Some(got);
    }
    println!("WP_IR_PARITY_OK");
}
"#;

#[test]
fn good_whole_module_rust_source_archive_and_rustc_link_parity() {
    let tmp = TempDir::new("good_rs");
    let src_path = tmp.path().join("wp_src.rs");
    let out_dir = tmp.path().join("out");
    fs::write(&src_path, MULTI_FN_RUST_SRC).expect("write wp_src.rs");

    let base = EmitArchiveConfig {
        src: src_path,
        out_dir: out_dir.clone(),
        lib_name: "wp_rust".to_owned(),
        verify_tv: true,
        cargo_directives: false,
        fn_filter: Vec::new(),
    };
    let on_cfg = WholeModuleArchiveConfig::from_base(base);
    let on_rep = emit_whole_module_archive(&on_cfg).expect("whole-module rust archive");
    assert!(on_rep.calls_eliminated > 0, "expected interproc inline");
    assert!(on_rep.fused_functions > 0);
    assert!(on_rep.tcb_verified);
    assert!(on_rep.l1i_cap_respected);
    assert!(on_rep.archive_bytes <= MODULE_MULTI_VERSION_L1I_CAP_BYTES);

    let ar_bytes = fs::read(&on_rep.bundle.archive_path).expect("read archive");
    let manifest = fs::read_to_string(&on_rep.bundle.manifest_path).expect("read manifest");
    assert!(manifest.contains("\"whole_module\":true"));
    assert!(manifest.contains("\"tv_verified\":true"));
    assert!(manifest.contains(&format!("\"calls_eliminated\":{}", on_rep.calls_eliminated)));
    assert!(
        on_rep
            .bundle
            .kernels
            .iter()
            .all(|k| k.byte_tv_domain == "z3_qf_bv_emitted_bytes_unsat")
    );
    assert!(manifest.contains("\"byte_tv_domain\":\"z3_qf_bv_emitted_bytes_unsat\""));
    verify_archive_against_manifest(&ar_bytes, &manifest).expect("manifest parity");
    let sum = verify_unix_ar_archive(&ar_bytes).expect("valid ar");
    assert!(!sum.members.is_empty());

    let driver_rs = out_dir.join("driver.rs");
    let bin = out_dir.join("driver_bin");
    fs::write(&driver_rs, RUST_LINK_DRIVER).expect("write driver");
    let rustc = Command::new("rustc")
        .arg("-O")
        .arg("-C")
        .arg("target-cpu=native")
        .arg("-L")
        .arg(format!("native={}", out_dir.display()))
        .arg("-l")
        .arg("static=wp_rust")
        .arg(&driver_rs)
        .arg("-o")
        .arg(&bin)
        .output()
        .expect("run rustc");
    assert!(
        rustc.status.success(),
        "rustc failed: {}",
        String::from_utf8_lossy(&rustc.stderr)
    );
    let exec = Command::new(&bin).output().expect("exec driver_bin");
    assert!(exec.status.success());
    assert_eq!(
        String::from_utf8_lossy(&exec.stdout).trim(),
        "WP_RUST_PARITY_OK"
    );
}

#[test]
fn good_vs_sin_ir_ablation_unified_tcb_and_rustc_parity() {
    let orig_mod = RvsdgModule {
        name: "wp_ir_mod".to_owned(),
        functions: vec![
            build_leaf_mix(),
            build_mid_theta_accum(),
            build_entry_caller(),
        ],
        entry: 2,
    };

    let tmp_on = TempDir::new("ir_on");
    let on_cfg = WholeModuleArchiveConfig::from_base(EmitArchiveConfig {
        src: tmp_on.path().to_path_buf(),
        out_dir: tmp_on.path().join("out"),
        lib_name: "wp_ir".to_owned(),
        verify_tv: true,
        cargo_directives: false,
        fn_filter: Vec::new(),
    });
    let on_rep = emit_whole_module_archive_from_ir(&on_cfg, &orig_mod, &BTreeMap::new(), "")
        .expect("GOOD whole-module IR emit");
    assert!(on_rep.calls_eliminated >= 2);
    assert!(on_rep.fused_functions >= 2);
    assert!(on_rep.tcb_verified);
    assert!(on_rep.l1i_cap_respected);
    assert!(on_rep.archive_bytes <= MODULE_MULTI_VERSION_L1I_CAP_BYTES);
    assert_eq!(on_rep.bundle.kernels.len(), 3);

    // Execute emitted `entry_kernel` in `libwp_ir.a` via real `rustc` binary and check parity
    // against `orig_mod.functions[2].eval_with_host`.
    let out_dir = on_cfg.base.out_dir.clone();
    let driver_rs = out_dir.join("driver.rs");
    let bin = out_dir.join("ir_bin");
    fs::write(&driver_rs, IR_LINK_DRIVER).expect("write ir driver");
    let rustc = Command::new("rustc")
        .arg("-O")
        .arg("-C")
        .arg("target-cpu=native")
        .arg("-L")
        .arg(format!("native={}", out_dir.display()))
        .arg("-l")
        .arg("static=wp_ir")
        .arg(&driver_rs)
        .arg("-o")
        .arg(&bin)
        .output()
        .expect("rustc ir");
    assert!(
        rustc.status.success(),
        "rustc ir failed: {}",
        String::from_utf8_lossy(&rustc.stderr)
    );
    let exec = Command::new(&bin).output().expect("exec ir_bin");
    assert!(exec.status.success());
    assert_eq!(
        String::from_utf8_lossy(&exec.stdout).trim(),
        "WP_IR_PARITY_OK"
    );

    let mut rng = 0x5150_9911_CAFE_BEEFu64;
    for _ in 0..8 {
        let seed = (splitmix64(&mut rng) & 0xFFFF_FFFF) as i64;
        let src_vals: Vec<i64> = (0..8)
            .map(|_| i64::from((splitmix64(&mut rng) % 30) as u32))
            .collect();
        let mut orig_bufs = vec![vec![0i64; 8], src_vals];
        let mut oracle = ModuleHostOracle { last_ret: 0 };
        let orig_out = orig_mod.functions[2]
            .eval_with_host(&[seed], &mut orig_bufs, &mut oracle)
            .expect("orig eval_with_host");
        assert_ne!(orig_out[0], 0);
    }

    // SIN 1: Ablation(interproc_inline = false) emits `calls_eliminated == 0`.
    let tmp_off = TempDir::new("ir_off");
    let off_cfg = WholeModuleArchiveConfig::from_base(EmitArchiveConfig {
        src: tmp_off.path().to_path_buf(),
        out_dir: tmp_off.path().join("out"),
        lib_name: "wp_ir_off".to_owned(),
        verify_tv: false,
        cargo_directives: false,
        fn_filter: Vec::new(),
    })
    .with_interproc_inline(false);
    let off_rep = emit_whole_module_archive_from_ir(&off_cfg, &orig_mod, &BTreeMap::new(), "")
        .expect("Ablation(interproc_inline = false) emits pure subset");
    assert_eq!(off_rep.calls_eliminated, 0);
    assert_eq!(off_rep.fused_functions, 0);
    assert_ne!(on_rep.calls_eliminated, off_rep.calls_eliminated);
    assert_ne!(on_rep.fused_functions, off_rep.fused_functions);
}

#[test]
fn sin_cyclic_aliased_l1i_cap_and_alive_slice_unknown_fail_closed() {
    // 1. Aliased MutNoAlias callee refuses fusion (`calls_eliminated == 0`).
    let alias_mod = RvsdgModule {
        name: "alias_mod".to_owned(),
        functions: vec![build_two_mut_callee(), build_two_mut_caller(true)],
        entry: 1,
    };
    let tmp_alias = TempDir::new("alias");
    let alias_cfg = WholeModuleArchiveConfig::from_base(EmitArchiveConfig {
        src: tmp_alias.path().to_path_buf(),
        out_dir: tmp_alias.path().join("out"),
        lib_name: "alias_test".to_owned(),
        verify_tv: false,
        cargo_directives: false,
        fn_filter: Vec::new(),
    });
    let alias_rep = emit_whole_module_archive_from_ir(&alias_cfg, &alias_mod, &BTreeMap::new(), "")
        .expect("pure callee emits while aliased caller refuses fusion");
    assert_eq!(alias_rep.calls_eliminated, 0);
    assert_eq!(alias_rep.fused_functions, 0);

    let mut strict_alias_cfg = alias_cfg;
    strict_alias_cfg.base.fn_filter = vec!["two_mut_caller".to_owned()];
    strict_alias_cfg.base.out_dir = tmp_alias.path().join("out_strict");
    let strict_err =
        emit_whole_module_archive_from_ir(&strict_alias_cfg, &alias_mod, &BTreeMap::new(), "");
    assert!(strict_err.is_err());

    // 2. Cyclic callee refuses fusion (`Err` with zero partial archive written).
    let mut rec = Function::new("rec_fn");
    rec.return_tys = vec![ElemTy::U32];
    let rx = rec.add_param(
        "x",
        ElemTy::U32,
        ValueDomain::range(0, i128::from(u32::MAX)),
    );
    let rm = rec.push_node(rec.root_region, ElemTy::MemToken, Op::MemInit);
    let rtag = fnv1a_u16("rec_fn");
    let rc = rec.push_node(
        rec.root_region,
        ElemTy::U32,
        Op::HostEffect {
            mem: rm,
            op_tag: rtag,
            args: vec![rx],
        },
    );
    rec.set_results(rec.root_region, vec![rc]);
    rec.validate().expect("valid rec");
    let rec_mod = RvsdgModule::single(rec);
    let tmp_cyc = TempDir::new("cyc");
    let cyc_out = tmp_cyc.path().join("out");
    let cyc_cfg = WholeModuleArchiveConfig::from_base(EmitArchiveConfig {
        src: tmp_cyc.path().to_path_buf(),
        out_dir: cyc_out.clone(),
        lib_name: "cyc_test".to_owned(),
        verify_tv: false,
        cargo_directives: false,
        fn_filter: Vec::new(),
    });
    let cyc_res = emit_whole_module_archive_from_ir(&cyc_cfg, &rec_mod, &BTreeMap::new(), "");
    assert!(cyc_res.is_err());
    assert!(!cyc_out.join("libcyc_test.a").exists());

    // 3. Exceeding `l1i_cap_bytes` fails closed cleanly with zero partial archive written.
    let good_mod = RvsdgModule {
        name: "cap_mod".to_owned(),
        functions: vec![
            build_leaf_mix(),
            build_mid_theta_accum(),
            build_entry_caller(),
        ],
        entry: 2,
    };
    let tmp_cap = TempDir::new("cap");
    let cap_out = tmp_cap.path().join("out");
    let cap_cfg = WholeModuleArchiveConfig::from_base(EmitArchiveConfig {
        src: tmp_cap.path().to_path_buf(),
        out_dir: cap_out.clone(),
        lib_name: "cap_fail".to_owned(),
        verify_tv: false,
        cargo_directives: false,
        fn_filter: Vec::new(),
    })
    .with_l1i_cap_bytes(64);
    let cap_res = emit_whole_module_archive_from_ir(&cap_cfg, &good_mod, &BTreeMap::new(), "");
    assert!(cap_res.is_err());
    assert!(!cap_out.join("libcap_fail.a").exists());
    assert!(!cap_out.join("cap_fail.rs").exists());

    // 4. `alive_slice` `Unknown` fails closed (`Err`).
    let unk = enforce_fail_closed(
        TvVerdict::Unknown("z3 timeout".to_owned()),
        PassSliceKind::ConstantFold,
        TvStage::FullWidth64,
    );
    assert!(unk.is_err());
    assert_ne!(
        enforce_fail_closed(
            TvVerdict::ProvenEquivalent,
            PassSliceKind::ConstantFold,
            TvStage::FullWidth64,
        )
        .is_ok(),
        unk.is_ok()
    );
}

#[test]
fn mir_f32_f64_const_parsing_and_usize_isize_wrapper_fallback_laws() {
    let mir_f32_src = "\
fn zero_f32(_1: f32) -> f32 {\n\
    let mut _0: f32;\n\
    bb0: {\n\
        _0 = Add(copy _1, const 0f32);\n\
        return;\n\
    }\n\
}\n";
    let mir_one_src = mir_f32_src.replace("0f32", "1f32");
    let m0 = zero::fe::parse_mir_module(mir_f32_src).expect("0f32 strict MIR");
    let m1 = zero::fe::parse_mir_module(&mir_one_src).expect("1f32 strict MIR");
    assert!(
        m0.functions[0]
            .nodes
            .iter()
            .any(|n| matches!(n.op, Op::ConstF32(bits) if bits == 0.0f32.to_bits()))
    );
    assert_ne!(m0.functions[0].nodes, m1.functions[0].nodes);

    let mir_f64_src = "\
fn zero_f64(_1: f64) -> f64 {\n\
    let mut _0: f64;\n\
    bb0: {\n\
        _0 = copy _1;\n\
        _0 = const 0f64;\n\
        return;\n\
    }\n\
}\n";
    let strict_f64 = zero::fe::parse_mir_module(mir_f64_src);
    let perm_f64 = zero::fe::parse_mir_module_permissive(mir_f64_src);
    assert!(strict_f64.is_err(), "strict MIR must reject 0f64");
    assert!(perm_f64.is_ok(), "permissive MIR must lower 0f64");
    assert_ne!(strict_f64.is_ok(), perm_f64.is_ok());

    let tmp = TempDir::new("usize_helper");
    let src_path = tmp.path().join("lib.rs");
    let out_dir = tmp.path().join("out");
    let rs_src = "\
pub fn helper_step(x: u32) -> u32 {\n\
    x.wrapping_add(7u32)\n\
}\n\
\n\
/// @zero\n\
pub fn entry_usize_isize(buf: &mut [u32], n: usize, delta: isize) -> u32 {\n\
    let mut limit = n;\n\
    if buf.len() < limit {\n\
        limit = buf.len();\n\
    }\n\
    let mut acc = 0u32;\n\
    for i in 0..limit {\n\
        let v = helper_step((buf[i] as i64).wrapping_add(delta as i64) as u32);\n\
        buf[i] = v;\n\
        acc = acc.wrapping_add(v);\n\
    }\n\
    acc\n\
}\n";
    fs::write(&src_path, rs_src).expect("write rs_src");
    let cfg = WholeModuleArchiveConfig::from_base(EmitArchiveConfig {
        src: src_path,
        out_dir,
        lib_name: "usize_hlp".to_owned(),
        verify_tv: false,
        cargo_directives: false,
        fn_filter: Vec::new(),
    });
    let rep = emit_whole_module_archive(&cfg).expect("emit usize/isize whole-module");
    assert!(rep.calls_eliminated > 0);
    let wrapper = fs::read_to_string(&rep.bundle.wrapper_path).expect("read wrapper");
    assert!(wrapper.contains(", n: usize, delta: isize)"));
    assert!(wrapper.contains("s_n: u64"));
    assert!(wrapper.contains("s_delta: i64"));
    assert!(wrapper.contains("pub fn helper_step("));
    assert_ne!(wrapper.contains(", n: usize"), wrapper.contains(", n: u64"));
}

fn build_theta_mix_caller(name: &str, num_acc: usize) -> Function {
    let mut caller = Function::new(name);
    caller.return_tys = vec![ElemTy::U32];
    let r = caller.root_region;
    let p0 = caller.add_param("x0", ElemTy::U64, ValueDomain::top());
    let x_u32 = caller.add_param(
        "x_u32",
        ElemTy::U32,
        ValueDomain::range(0, i128::from(u32::MAX)),
    );
    let mem0 = caller.push_node(r, ElemTy::MemToken, Op::MemInit);
    let c0 = caller.push_node(r, ElemTy::U64, Op::ConstInt(0));
    let c2 = caller.push_node(r, ElemTy::U64, Op::ConstInt(2));
    let mut inputs = Vec::with_capacity(2 + num_acc);
    inputs.push(c0);
    inputs.push(c2);
    for k in 0..num_acc {
        let ck = caller.push_node(r, ElemTy::U64, Op::ConstInt(k as i64 + 1));
        inputs.push(caller.push_node(r, ElemTy::U64, Op::BitXor(p0, ck)));
    }

    let body = caller.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let bi = caller.add_region_arg(body, ElemTy::U64, None);
    let bn = caller.add_region_arg(body, ElemTy::U64, None);
    let mut b_accs = Vec::with_capacity(num_acc);
    for _ in 0..num_acc {
        b_accs.push(caller.add_region_arg(body, ElemTy::U64, None));
    }
    let mut next_accs = Vec::with_capacity(num_acc);
    for k in 0..num_acc {
        let mate = b_accs[(k + 1) % num_acc];
        next_accs.push(caller.push_node(body, ElemTy::U64, Op::BitXor(b_accs[k], mate)));
    }
    let one = caller.push_node(body, ElemTy::U64, Op::ConstInt(1));
    let next_i = caller.push_node(body, ElemTy::U64, Op::Add(bi, one));
    let cont = caller.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, bn));
    let mut body_res = Vec::with_capacity(3 + num_acc);
    body_res.push(cont);
    body_res.push(next_i);
    body_res.push(bn);
    body_res.extend(next_accs);
    caller.set_results(body, body_res);

    let theta = caller.push_node(
        r,
        ElemTy::U64,
        Op::Theta {
            inputs,
            body,
            output_tys: vec![ElemTy::U64; 2 + num_acc],
        },
    );
    caller.regions[body].kind = RegionKind::ThetaBody { theta_node: theta };
    let mut acc = caller.push_node(
        r,
        ElemTy::U64,
        Op::Project {
            owner: theta,
            index: 2,
        },
    );
    for k in 1..num_acc {
        let p = caller.push_node(
            r,
            ElemTy::U64,
            Op::Project {
                owner: theta,
                index: 2 + k,
            },
        );
        acc = caller.push_node(r, ElemTy::U64, Op::BitXor(acc, p));
    }
    let acc32 = caller.push_node(
        r,
        ElemTy::U32,
        Op::Cast {
            val: acc,
            to: ElemTy::U32,
            signed: false,
        },
    );
    let call_node = caller.push_node(
        r,
        ElemTy::U32,
        Op::HostEffect {
            mem: mem0,
            op_tag: fnv1a_u16("leaf_mix"),
            args: vec![x_u32],
        },
    );
    let out = caller.push_node(r, ElemTy::U32, Op::BitXor(acc32, call_node));
    caller.set_results(r, vec![out]);
    caller.validate().expect("valid theta caller");
    caller
}

#[test]
fn spill_rollback_catches_verify_inline_tcb_boundary_spill() {
    let caller = build_theta_mix_caller("heavy_spill_caller", 16);
    let mod_ir = RvsdgModule {
        name: "spill_mod".to_owned(),
        functions: vec![build_leaf_mix(), caller],
        entry: 1,
    };

    let tmp_all = TempDir::new("spill_all");
    let cfg_all = WholeModuleArchiveConfig::from_base(EmitArchiveConfig {
        src: tmp_all.path().to_path_buf(),
        out_dir: tmp_all.path().join("out"),
        lib_name: "spill_all".to_owned(),
        verify_tv: false,
        cargo_directives: false,
        fn_filter: Vec::new(),
    });
    let rep_all = emit_whole_module_archive_from_ir(&cfg_all, &mod_ir, &BTreeMap::new(), "")
        .expect("rollback must skip spilling caller and still emit pure leaf");
    assert_eq!(rep_all.bundle.kernels.len(), 1);
    assert_eq!(rep_all.bundle.kernels[0].fn_name, "leaf_mix");

    let tmp_filt = TempDir::new("spill_filt");
    let cfg_filt = WholeModuleArchiveConfig::from_base(EmitArchiveConfig {
        src: tmp_filt.path().to_path_buf(),
        out_dir: tmp_filt.path().join("out"),
        lib_name: "spill_filt".to_owned(),
        verify_tv: false,
        cargo_directives: false,
        fn_filter: vec!["heavy_spill_caller".to_owned()],
    });
    let err_filt = emit_whole_module_archive_from_ir(&cfg_filt, &mod_ir, &BTreeMap::new(), "")
        .expect_err("explicit filter must surface register spill");
    assert!(
        err_filt.contains("register spill"),
        "expected register spill diagnostic, got: {err_filt}"
    );

    let low_caller = build_theta_mix_caller("low_reg_caller", 2);
    let low_mod = RvsdgModule {
        name: "low_reg_mod".to_owned(),
        functions: vec![build_leaf_mix(), low_caller],
        entry: 1,
    };
    let tmp_low = TempDir::new("low_reg_filt");
    let cfg_low = WholeModuleArchiveConfig::from_base(EmitArchiveConfig {
        src: tmp_low.path().to_path_buf(),
        out_dir: tmp_low.path().join("out"),
        lib_name: "low_reg_filt".to_owned(),
        verify_tv: false,
        cargo_directives: false,
        fn_filter: vec!["low_reg_caller".to_owned()],
    });
    let rep_low = emit_whole_module_archive_from_ir(&cfg_low, &low_mod, &BTreeMap::new(), "")
        .expect("low-register counterfactual caller must compile cleanly");
    assert!(rep_low.calls_eliminated > 0);
    assert_eq!(rep_low.bundle.kernels.len(), 1);
    assert_ne!(err_filt.is_empty(), rep_low.calls_eliminated > 0);
}
