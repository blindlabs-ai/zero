#![forbid(unsafe_code)]

use std::path::PathBuf;

use zero::fe::compile_crate_via_rustc_mir;
use zero::fe::loop_norm::{HotPathThetaClass, classify_hot_path_theta};
use zero::ir::host_effect::{
    EffectClass, MIR_DROP, MIR_OPAQUE_CONST, MIR_OPAQUE_PTR_META, MIR_SHAPE_FOLD,
    classify_host_effect_tag, fnv1a_u16,
};
use zero::ir::{CmpKind, ElemTy, Function, NodeId, ObligationKind, Op, RegionKind};

use super::helpers::{
    CountingOracle, PanicOracle, TempDirGuard, cmirp, evh, find_fn, find_fn_suffix, find_thetas,
    host_effect_count, host_tags, pmirp, push_host, push_proj, splitmix64, write_crate_file,
};

const BOOL_LUT: [bool; 128] = [
    true, false, true, true, false, true, false, false, true, false, false, true, true, false,
    true, false, false, true, true, false, true, false, false, true, true, true, false, false,
    true, false, true, false, false, true, false, true, false, true, true, false, true, false,
    true, false, false, true, false, true, true, true, false, true, false, false, true, false,
    false, false, true, true, false, true, false, true, true, false, true, true, false, false,
    true, false, false, true, false, true, true, false, false, true, true, false, false, true,
    false, true, true, false, false, true, true, false, true, false, false, true, true, true,
    false, false, true, false, true, true, false, false, true, false, true, true, false, false,
    true, false, true, false, false, true, true, false, false, true, false, true, true, false,
    true, false,
];

fn mk_gamma(
    f: &mut Function,
    r: usize,
    pred: NodeId,
    ins: Vec<NodeId>,
    brs: Vec<usize>,
    otys: Vec<ElemTy>,
) -> NodeId {
    let op = Op::Gamma {
        pred,
        inputs: ins,
        branches: brs,
        output_tys: otys,
    };
    f.push_node(r, ElemTy::Bool, op)
}

fn mk_gbr(f: &mut Function, parent: usize, idx: usize) -> usize {
    f.new_region(
        parent,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: idx,
        },
    )
}

#[test]
fn law_stage3_proc_macro_and_diamond_feature_unification() {
    let tmp = TempDirGuard::new("pm_diamond");
    let root = tmp.path();
    let pm = root.join("pm_helper");
    write_crate_file(
        &pm,
        "Cargo.toml",
        "[package]\nname = \"pm_helper\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\nproc-macro = true\n",
    );
    write_crate_file(
        &pm,
        "src/lib.rs",
        "extern crate proc_macro;\nuse proc_macro::TokenStream;\n#[proc_macro]\npub fn add_salt(i: TokenStream) -> TokenStream { format!(\"({i}).wrapping_add(0x1357_i64)\").parse().unwrap() }\n",
    );
    let leaf = root.join("leaf_crate");
    write_crate_file(
        &leaf,
        "Cargo.toml",
        "[package]\nname = \"leaf_crate\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[features]\ndefault = [\"extra\"]\nextra = []\n",
    );
    write_crate_file(
        &leaf,
        "src/lib.rs",
        "pub struct Tag(pub i64);\n#[cfg(feature = \"extra\")] pub trait TagExt { fn mix(&self, k: i64) -> i64; }\n#[cfg(feature = \"extra\")] impl TagExt for Tag { fn mix(&self, k: i64) -> i64 { self.0.wrapping_add(k) } }\n",
    );
    let mid = root.join("mid_crate");
    write_crate_file(
        &mid,
        "Cargo.toml",
        "[package]\nname = \"mid_crate\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nleaf_crate = { path = \"../leaf_crate\", default-features = false }\n",
    );
    write_crate_file(
        &mid,
        "src/lib.rs",
        "pub fn make_tag(x: i64) -> leaf_crate::Tag { leaf_crate::Tag(x ^ 0x5A5A) }\n",
    );
    let app = root.join("app_crate");
    write_crate_file(
        &app,
        "Cargo.toml",
        "[package]\nname = \"app_crate\"\nversion = \"0.1.0\"\nedition = \"2021\"\nbuild = \"build.rs\"\n[target.'cfg(zero_fe_pm_ok)'.dependencies]\npm_helper = { path = \"../pm_helper\" }\nmid_crate = { path = \"../mid_crate\" }\nleaf_crate = { path = \"../leaf_crate\" }\n",
    );
    write_crate_file(
        &app,
        "build.rs",
        "fn main() { println!(\"cargo:rustc-cfg=zero_fe_pm_ok\"); }\n",
    );
    write_crate_file(
        &app,
        "src/lib.rs",
        "use leaf_crate::TagExt;\npub fn check_diamond_coherence(x: i64, k: i64) -> i64 { mid_crate::make_tag(x).mix(k) }\npub fn eval_pm_and_diamond(x: i64, k: i64) -> i64 { pm_helper::add_salt!((x ^ 0x5A5A).wrapping_add(k)) }\n",
    );
    let comp = compile_crate_via_rustc_mir(&app).unwrap();
    let _ = find_fn_suffix(&comp, "check_diamond_coherence");
    let f = find_fn_suffix(&comp, "eval_pm_and_diamond");
    assert_eq!(host_effect_count(f), 0);
    let mut rng = 0x243F_6A88_85A3_08D3u64;
    let [x1, k1, x2, k2] = std::array::from_fn(|_| (splitmix64(&mut rng) & 0xFFFF) as i64);
    let r1 = f.eval(&[x1, k1], &mut []).unwrap();
    let r2 = f.eval(&[x2, k2], &mut []).unwrap();
    assert_eq!(
        r1,
        vec![(x1 ^ 0x5A5A).wrapping_add(k1).wrapping_add(0x1357)]
    );
    assert_eq!(
        r2,
        vec![(x2 ^ 0x5A5A).wrapping_add(k2).wrapping_add(0x1357)]
    );
    assert_ne!(r1, r2);
}

#[test]
fn law_build_script_cfg_activation_and_negative_knockout() {
    let tmp = TempDirGuard::new("bs_cfg");
    let root = tmp.path();
    let dep = root.join("cfg_dep");
    write_crate_file(
        &dep,
        "Cargo.toml",
        "[package]\nname = \"cfg_dep\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_crate_file(
        &dep,
        "src/lib.rs",
        "pub const SCALE_BASE: i64 = 17;\npub fn scale_add(x: i64, m: i64) -> i64 { x.wrapping_mul(m).wrapping_add(SCALE_BASE) }\n",
    );
    let mk_host = |name: &str, bs: &str| -> PathBuf {
        let d = root.join(name);
        write_crate_file(
            &d,
            "Cargo.toml",
            "[package]\nname = \"cfg_host\"\nversion = \"0.1.0\"\nedition = \"2021\"\nbuild = \"build.rs\"\n[target.'cfg(zero_fe_gate)'.dependencies]\ncfg_dep = { path = \"../cfg_dep\" }\n",
        );
        write_crate_file(&d, "build.rs", bs);
        write_crate_file(
            &d,
            "src/lib.rs",
            "#[cfg(zero_fe_gate)] pub fn call_gated_dep(x: i64, m: i64) -> i64 { cfg_dep::scale_add(x, m).wrapping_add(env!(\"ZERO_FE_SALT\").len() as i64) }\n#[cfg(zero_fe_gate)] pub fn run_gated(x: i64, m: i64) -> i64 { x.wrapping_mul(m).wrapping_add(17).wrapping_add(6) }\n",
        );
        d
    };
    let ok = mk_host(
        "host_ok",
        "fn main() { println!(\"cargo:rustc-cfg=zero_fe_gate\"); println!(\"cargo:rustc-env=ZERO_FE_SALT=abcdef\"); }\n",
    );
    let comp = compile_crate_via_rustc_mir(&ok).unwrap();
    let _ = find_fn_suffix(&comp, "call_gated_dep");
    let f = find_fn_suffix(&comp, "run_gated");
    assert_eq!(host_effect_count(f), 0);
    let mut rng = 0x1319_8A2E_0370_7344u64;
    let x1 = (splitmix64(&mut rng) & 0x7FFF) as i64;
    let m1 = ((splitmix64(&mut rng) & 0x3F) + 1) as i64;
    let x2 = (splitmix64(&mut rng) & 0x7FFF) as i64;
    let m2 = ((splitmix64(&mut rng) & 0x3F) + 1) as i64;
    let r1 = f.eval(&[x1, m1], &mut []).unwrap();
    let r2 = f.eval(&[x2, m2], &mut []).unwrap();
    assert_eq!(
        (&r1, &r2),
        (
            &vec![x1.wrapping_mul(m1).wrapping_add(23)],
            &vec![x2.wrapping_mul(m2).wrapping_add(23)]
        )
    );
    assert_ne!(r1, r2);
    assert!(compile_crate_via_rustc_mir(&mk_host("host_omit", "fn main() {}\n")).is_err());
    assert!(
        compile_crate_via_rustc_mir(&mk_host(
            "host_fail",
            "fn main() { std::process::exit(1); }\n"
        ))
        .is_err()
    );
}

#[test]
fn law_return_slot_struct_non_scalarization_vs_ref_scalarization() {
    let src = "#[derive(Clone, Copy)] pub struct NetPair { pub addr: u32, pub prefix_len: u8 }\nimpl Default for NetPair { fn default() -> Self { Self { addr: 0x0A00_0001, prefix_len: 24 } } }\npub fn make_pair(a: u32) -> NetPair { NetPair { addr: a, prefix_len: 24 } }\npub fn read_pair(p: &NetPair) -> u64 { ((p.addr as u64) << 8) | (p.prefix_len as u64) }\npub fn bump_pair(p: &mut NetPair, d: u32) -> u32 { p.addr = p.addr.wrapping_add(d); p.addr ^ (p.prefix_len as u32) }";
    let m = cmirp("v0303_return_slot_ipnet", src);
    m.validate().unwrap();
    assert_eq!(find_fn(&m, "make_pair").return_tys.len(), 1);
    assert_eq!(find_fn(&m, "default").return_tys.len(), 1);
    let (fr, fb) = (find_fn(&m, "read_pair"), find_fn(&m, "bump_pair"));
    assert_eq!((host_effect_count(fr), host_effect_count(fb)), (0, 0));
    let mut rng = 0xA409_3822_299F_31D0u64;
    let a1 = (splitmix64(&mut rng) & 0xFFFF_FFFF) as i64;
    let d1 = (splitmix64(&mut rng) & 0xFFFF) as i64;
    let a2 = (splitmix64(&mut rng) & 0xFFFF_FFFF) as i64;
    let d2 = (splitmix64(&mut rng) & 0xFFFF) as i64;
    let rr1 = fr.eval(&[a1, 24], &mut []).unwrap();
    let rr2 = fr.eval(&[a2, 16], &mut []).unwrap();
    assert_eq!((&rr1, &rr2), (&vec![(a1 << 8) | 24], &vec![(a2 << 8) | 16]));
    assert_ne!(rr1, rr2);
    let br1 = fb.eval(&[a1, 24, d1], &mut []).unwrap();
    let br2 = fb.eval(&[a2, 16, d2], &mut []).unwrap();
    assert_eq!(br1, vec![((a1 as u32).wrapping_add(d1 as u32) ^ 24) as i64]);
    assert_eq!(br2, vec![((a2 as u32).wrapping_add(d2 as u32) ^ 16) as i64]);
    assert_ne!(br1, br2);
}

#[test]
fn law_const_slice_len_and_index_zero_host_effect() {
    let src = "pub const VOLUME_CLASSES_GIB: [u32; 5] = [10, 50, 250, 1000, 4000]; pub struct Ratio { pub num: u32, pub den: u32 } pub fn is_volume_class(gib: u32) -> bool { let mut i = 0usize; while i < VOLUME_CLASSES_GIB.len() { if VOLUME_CLASSES_GIB[i] == gib { return true; } i += 1; } false } pub fn fixed_struct_array_len(a: u32, b: u32) -> usize { let arr = [Ratio { num: a, den: 1 }, Ratio { num: b, den: 2 }, Ratio { num: a ^ b, den: 3 }]; let s: &[Ratio] = &arr; s.len() } pub fn unknown_const_knockout() -> u32 { unsafe extern \"C\" { fn external_val() -> u32; } unsafe { external_val() } }";
    let m = cmirp("const_slice_law", src);
    let fv = find_fn(&m, "is_volume_class");
    assert!(host_tags(fv).is_empty());
    let (mut rng, mut po) = (0x1234_5678_9ABC_DEF0u64, PanicOracle);
    for c in [10i64, 50, 250, 1000, 4000] {
        assert_eq!(evh(fv, &[c], &mut [], &mut po), vec![1]);
    }
    let s1 = (splitmix64(&mut rng) % 9) as i64 + 11;
    let s2 = (splitmix64(&mut rng) % 40) as i64 + 51;
    assert_ne!(s1, s2);
    assert_eq!(evh(fv, &[s1], &mut [], &mut po), vec![0]);
    assert_eq!(evh(fv, &[s2], &mut [], &mut po), vec![0]);
    let fa = find_fn(&m, "fixed_struct_array_len");
    assert!(!host_tags(fa).contains(&MIR_OPAQUE_PTR_META));
    assert_eq!(evh(fa, &[s1, s2], &mut [], &mut po), vec![3]);
    let bm = "fn bad_const_knockout() -> u64 { let mut _0: u64; bb0: { _0 = const unknown_mod::promoted[99]; return; } }";
    assert!(
        host_tags(find_fn(&pmirp(bm).unwrap(), "bad_const_knockout")).contains(&MIR_OPAQUE_CONST)
    );
}

#[test]
fn law_subslice_iter_any_all_and_xor_pad_pure() {
    let src = "pub const MAGIC_BYTES: [u8; 8] = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88]; pub fn validate_header_like(bytes: &[u8], e0: u8) -> bool { if bytes.len() < 12 { return false; } bytes[0..4].iter().all(|&b| b == e0) && bytes[7..12].iter().any(|&b| b != 0) } pub fn equal_xor_like(a: &[u8; 8], b: &[u8; 8]) -> bool { a.iter().copied().zip(b.iter().copied()).all(|(x, y)| (x ^ y) == 0) } pub fn const_subslice_position(t: u8) -> u64 { match MAGIC_BYTES[2..6].iter().position(|&b| b == t) { Some(i) => i as u64, None => 99 } } pub fn keyed_ipad_xor(i: usize, k: u8) -> u8 { let p = [0x36_u8; 64]; if i < p.len() { p[i] ^ k } else { 0 } } pub fn impure_combinator_knockout(bytes: &[u8]) -> bool { unsafe extern \"C\" { fn probe_byte(b: u8) -> bool; } bytes.iter().any(|&b| unsafe { probe_byte(b) }) }";
    let m = cmirp("iter_comb_law", src);
    let (mut po, mut rng) = (PanicOracle, 0xCAFE_BABE_1234_5678u64);
    let s1 = (splitmix64(&mut rng) & 0x7F) as u8 | 1;
    let s2 = (s1 ^ 0x2A) | 1;
    assert!(s1 != s2 && s2 != 0);
    let fh = find_fn(&m, "validate_header_like");
    assert!(host_tags(fh).is_empty());
    let mut gb: Vec<i64> = [s1, s1, s1, s1, 0, 0, 0, 0, 0, s2, 0, 0]
        .into_iter()
        .map(i64::from)
        .collect();
    assert_eq!(
        evh(fh, &[i64::from(s1)], &mut [gb.clone()], &mut po),
        vec![1]
    );
    gb[9] = 0;
    assert_eq!(evh(fh, &[i64::from(s1)], &mut [gb], &mut po), vec![0]);
    let fe = find_fn(&m, "equal_xor_like");
    assert!(host_tags(fe).is_empty());
    let base: Vec<i64> = [s1, s2, 3, 4, 5, 6, 7, 8]
        .into_iter()
        .map(i64::from)
        .collect();
    let mut diff = base.clone();
    diff[5] ^= 0x40;
    assert_eq!(
        fe.eval_with_host(&[], &mut [base.clone(), base.clone()], &mut po)
            .unwrap(),
        vec![1]
    );
    assert_eq!(evh(fe, &[], &mut [base, diff], &mut po), vec![0]);
    let fp = find_fn(&m, "const_subslice_position");
    assert!(host_tags(fp).is_empty());
    assert_eq!(evh(fp, &[0x55], &mut [], &mut po), vec![2]);
    assert_eq!(evh(fp, &[0x11], &mut [], &mut po), vec![99]);
    let fd = find_fn(&m, "keyed_ipad_xor");
    assert!(host_tags(fd).is_empty());
    let i1 = (splitmix64(&mut rng) % 64) as i64;
    let i2 = (i1 + 7) % 64;
    let mut b1 = vec![vec![0i64; 64]; fd.bufs.len()];
    let mut b2 = vec![vec![0i64; 64]; fd.bufs.len()];
    assert_eq!(
        evh(fd, &[i1, i64::from(s1)], &mut b1, &mut po),
        vec![i64::from(0x36 ^ s1)]
    );
    assert_eq!(
        evh(fd, &[i2, i64::from(s2)], &mut b2, &mut po),
        vec![i64::from(0x36 ^ s2)]
    );
    let fi = find_fn(&m, "impure_combinator_knockout");
    let ths = find_thetas(fi);
    assert!(
        !ths.is_empty()
            && ths
                .iter()
                .any(|&t| classify_hot_path_theta(fi, t) == HotPathThetaClass::ImpureHotPath)
    );
}

#[test]
fn law_cold_err_arm_isolated_preserves_pure_hot_path_cold_exit() {
    let src = "#[inline(never)] pub fn cold_err_sink(b: u8) -> u64 { unsafe extern \"C\" { fn report_bad_byte(b: u8) -> u64; } unsafe { report_bad_byte(b) } } pub fn scan_with_cold_err(bytes: &[u8]) -> Result<u64, u64> { let mut a = 0u64; let mut i = 0usize; while i < bytes.len() { let b = bytes[i]; if b == 0xFF { return Err(cold_err_sink(b)); } a = a.wrapping_add(u64::from(b)); i += 1; } Ok(a) } pub fn loop_real_drop_knockout(n: usize) -> usize { let (mut i, mut a) = (0usize, 0usize); while i < n { let s = String::from(\"owned\"); a += s.len(); i += 1; } a }";
    let m = cmirp("cold_err_law", src);
    let fs = find_fn(&m, "scan_with_cold_err");
    let ths = find_thetas(fs);
    assert!(
        !ths.is_empty()
            && ths
                .iter()
                .any(|&t| classify_hot_path_theta(fs, t) == HotPathThetaClass::PureHotPathColdExit)
    );
    assert!(!host_tags(fs).contains(&MIR_DROP));
    let mut rng = 0xDEAD_BEEF_CAFE_0001u64;
    let b0 = (splitmix64(&mut rng) & 0x7F) as i64;
    let b1 = (splitmix64(&mut rng) & 0x7F) as i64;
    let mut cl = vec![b0, b1, 10, 20];
    let rc = evh(fs, &[], &mut [cl.clone()], &mut PanicOracle);
    assert_eq!((rc[0], rc[1]), (0, b0 + b1 + 30));
    cl[2] = 0xFF;
    let mut cnt = CountingOracle { calls: 0, seed: 9 };
    assert_eq!(evh(fs, &[], &mut [cl], &mut cnt)[0], 1);
    assert!(cnt.calls > 0);
    assert!(host_tags(find_fn(&m, "loop_real_drop_knockout")).contains(&MIR_DROP));
}

#[test]
fn law_hot_path_purity_matches_opt_and_knockout() {
    let mut f = Function::new("hot_assert_cold_exit");
    let r = f.root_region;
    let i0 = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
    let nlim = f.push_node(r, ElemTy::U64, Op::ConstInt(8));
    let m0 = f.push_node(r, ElemTy::MemToken, Op::ConstInt(0));
    let body = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let bi = f.add_region_arg(body, ElemTy::U64, None);
    let bn = f.add_region_arg(body, ElemTy::U64, None);
    let bm = f.add_region_arg(body, ElemTy::MemToken, None);
    let one = f.push_node(body, ElemTy::U64, Op::ConstInt(1));
    let ni = f.push_node(body, ElemTy::U64, Op::Add(bi, one));
    let gc = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, bi, bn));
    let sa = f.push_node(
        body,
        ElemTy::MemToken,
        Op::SafetyAssert {
            mem: bm,
            cond: gc,
            kind: ObligationKind::ExplicitAssert,
        },
    );
    let (b0, b1) = (mk_gbr(&mut f, body, 0), mk_gbr(&mut f, body, 1));
    let mc = f.add_region_arg(b0, ElemTy::MemToken, None);
    let mh = f.add_region_arg(b1, ElemTy::MemToken, None);
    let fx = push_host(&mut f, b0, mc, 0x1234);
    f.set_results(b0, vec![fx]);
    f.set_results(b1, vec![mh]);
    let cg = f.push_node(
        body,
        ElemTy::MemToken,
        Op::Gamma {
            pred: gc,
            inputs: vec![sa],
            branches: vec![b0, b1],
            output_tys: vec![ElemTy::MemToken],
        },
    );
    let om = push_proj(&mut f, body, ElemTy::MemToken, cg, 0);
    f.set_results(body, vec![gc, ni, bn, om]);
    let th = f.push_node(
        r,
        ElemTy::U64,
        Op::Theta {
            inputs: vec![i0, nlim, m0],
            body,
            output_tys: vec![ElemTy::U64, ElemTy::U64, ElemTy::MemToken],
        },
    );
    let fi = push_proj(&mut f, r, ElemTy::U64, th, 0);
    let fm = push_proj(&mut f, r, ElemTy::MemToken, th, 2);
    f.set_results(r, vec![fi, fm]);
    assert_eq!(
        classify_hot_path_theta(&f, th),
        HotPathThetaClass::PureHotPathColdExit
    );
    let hfx = push_host(&mut f, body, om, 0x5678);
    f.set_results(body, vec![gc, ni, bn, hfx]);
    assert_eq!(
        classify_hot_path_theta(&f, th),
        HotPathThetaClass::ImpureHotPath
    );
}

#[test]
fn law_slice_iter_next_pure_theta_and_eval_parity() {
    let src = "#[inline(never)] fn xor_fold_slice(bytes: &[u8]) -> u64 { let mut a = (bytes.len() as u64).wrapping_mul(17); let mut it = bytes.iter(); while let Some(&b) = it.next() { a = a.wrapping_mul(31).wrapping_add(b as u64).wrapping_add((it.len() as u64) ^ (it.as_slice().len() as u64)); } a } pub fn call_inlined_slice_iter(bytes: &[u8]) -> u64 { xor_fold_slice(bytes) } pub fn count_chars_ascii_and_utf8(s: &str) -> u64 { let mut a = 0u64; for ch in s.chars() { a = a.wrapping_mul(131).wrapping_add(ch as u64); } a } pub fn impure_hot_knockout(bytes: &[u8]) -> u64 { unsafe extern \"C\" { fn ext_sink(v: u8) -> u64; } let mut a = 0u64; for &b in bytes { a = a.wrapping_add(unsafe { ext_sink(b) }); } a }";
    let m = cmirp("v0303_soma_iter", src);
    m.validate().unwrap();
    let fs = find_fn(&m, "call_inlined_slice_iter");
    let fc = find_fn(&m, "count_chars_ascii_and_utf8");
    let fk = find_fn(&m, "impure_hot_knockout");
    assert!(host_tags(fs).is_empty() && host_tags(fc).is_empty());
    assert_eq!(
        classify_hot_path_theta(fs, find_thetas(fs)[0]),
        HotPathThetaClass::PureWholeTheta
    );
    assert_eq!(
        classify_hot_path_theta(fc, find_thetas(fc)[0]),
        HotPathThetaClass::PureWholeTheta
    );
    assert_eq!(
        classify_hot_path_theta(fk, find_thetas(fk)[0]),
        HotPathThetaClass::ImpureHotPath
    );
    let mut rng = 0x50A4_0001_CAFE_BEEFu64;
    let s1: Vec<u8> = (0..11).map(|_| splitmix64(&mut rng) as u8).collect();
    let s2: Vec<u8> = (0..11).map(|_| splitmix64(&mut rng) as u8).collect();
    assert_ne!(s1, s2);
    let ref_f = |bs: &[u8]| {
        let mut a = (bs.len() as u64).wrapping_mul(17);
        let mut it = bs.iter();
        while let Some(&b) = it.next() {
            a = a
                .wrapping_mul(31)
                .wrapping_add(b as u64)
                .wrapping_add((it.len() as u64) ^ (it.as_slice().len() as u64));
        }
        a as i64
    };
    let mut po = PanicOracle;
    let to_i = |bs: &[u8]| vec![bs.iter().map(|&b| i64::from(b)).collect::<Vec<_>>()];
    let o1 = evh(fs, &[], &mut to_i(&s1), &mut po);
    let o2 = evh(fs, &[], &mut to_i(&s2), &mut po);
    assert_eq!((&o1, &o2), (&vec![ref_f(&s1)], &vec![ref_f(&s2)]));
    assert_ne!(o1, o2);
    let (u1, u2) = ("A\u{00E9}\u{2603}\u{1F680}Z", "hello-soma");
    let ref_c = |s: &str| {
        s.chars()
            .fold(0u64, |a, c| a.wrapping_mul(131).wrapping_add(c as u64)) as i64
    };
    let co1 = evh(fc, &[], &mut to_i(u1.as_bytes()), &mut po);
    let co2 = evh(fc, &[], &mut to_i(u2.as_bytes()), &mut po);
    assert_eq!((&co1, &co2), (&vec![ref_c(u1)], &vec![ref_c(u2)]));
    assert_ne!(co1, co2);
}

#[test]
fn law_ptr_metadata_and_pure_const_index_zero_host_effect() {
    let mir = "const HEX_DIGITS: [u8; 16] = { let mut _0: [u8; 16]; let mut _1: &[u8; 16]; bb0: { StorageLive(_1); _1 = const b\"0123456789abcdef\"; _0 = copy (*_1); StorageDead(_1); return; } }\nconst SUFFIX: &str = const \"soma-ok\";\nfn probe_mir_purity(_1: &[u8], _2: u64, _3: bool) -> u64 { let mut _0: u64; let mut _4: usize; let mut _5: &[u8]; let mut _6: &&[u8]; let mut _7: usize; let mut _8: [u8; 16]; let mut _9: u8; let mut _10: usize; let mut _11: u64; let mut _12: u8; let mut _13: &str; let mut _14: usize; bb0: { _5 = copy _1; _6 = &_5; _4 = PtrMetadata(copy (*_6)); _13 = const SUFFIX; _14 = PtrMetadata(copy _13); _8 = const HEX_DIGITS; _10 = BitAnd(copy _2, const 15_usize); _9 = copy _8[_10]; switchInt(copy _3) -> [0: bb1, otherwise: bb2]; } bb1: { _12 = copy _9; _11 = copy _12 as u64 (IntToInt); goto -> bb3; } bb2: { _11 = copy _4 as u64 (IntToInt); goto -> bb3; } bb3: { _0 = Add(copy _11, copy _14); return; } }";
    let m = pmirp(mir).unwrap();
    m.validate().unwrap();
    let f = find_fn(&m, "probe_mir_purity");
    let ts = host_tags(f);
    assert!(
        ts.is_empty()
            && !ts.contains(&MIR_OPAQUE_PTR_META)
            && !ts.contains(&MIR_OPAQUE_CONST)
            && !ts.contains(&MIR_SHAPE_FOLD)
            && !ts.contains(&MIR_DROP)
    );
    let mut rng = 0xDEAD_BEEF_1357_2468u64;
    let i1 = (splitmix64(&mut rng) & 15) as i64;
    let i2 = ((i1 as u64 + 7) & 15) as i64;
    let hx = b"0123456789abcdef";
    let mut po = PanicOracle;
    let r1 = evh(f, &[i1, 0], &mut [vec![1; 5]], &mut po);
    let r2 = evh(f, &[i2, 0], &mut [vec![1; 9]], &mut po);
    let r3 = evh(f, &[i2, 1], &mut [vec![1; 9]], &mut po);
    assert_eq!(
        (&r1, &r2, &r3),
        (
            &vec![i64::from(hx[i1 as usize]) + 7],
            &vec![i64::from(hx[i2 as usize]) + 7],
            &vec![16]
        )
    );
    assert_ne!(r1, r2);
    let dm = "fn drop_knockout(_1: u64) -> u64 { let mut _0: u64; bb0: { drop(_1) -> [return: bb1, unwind continue]; } bb1: { _0 = copy _1; return; } }";
    let dmod = pmirp(dm).unwrap();
    let fd = find_fn(&dmod, "drop_knockout");
    assert!(host_tags(fd).contains(&MIR_DROP));
    let mut cnt = CountingOracle { calls: 0, seed: 1 };
    evh(fd, &[42], &mut [], &mut cnt);
    assert!(cnt.calls > 0);
}

#[test]
fn law_struct_ref_and_mut_scalarization_eval_with_host() {
    let src = "pub struct Config { pub scale: i64, pub bias: i64 } pub struct Accum { pub total: i64, pub count: u64 } pub struct SliceWrap<'a> { pub data: &'a [u8], pub xor_key: u8 } pub fn eval_cfg(c: &Config, a: &mut Accum, x: i64) -> i64 { a.total = a.total.wrapping_add(x.wrapping_mul(c.scale).wrapping_add(c.bias)); a.count = a.count.wrapping_add(1); a.total.wrapping_add(a.count as i64) } pub fn sum_slice_wrap(w: &SliceWrap<'_>, i: usize) -> u8 { (match w.data.get(i) { Some(&b) => b, None => 0u8 }) ^ w.xor_key }";
    let m = cmirp("v0303_struct_scalar", src);
    m.validate().unwrap();
    let (fc, fs) = (find_fn(&m, "eval_cfg"), find_fn(&m, "sum_slice_wrap"));
    assert_eq!((host_effect_count(fc), host_effect_count(fs)), (0, 0));
    let mut rng = 0x517C_C1B7_2722_0A95u64;
    let mut cnt = CountingOracle { calls: 0, seed: 11 };
    let s1: [i64; 5] = std::array::from_fn(|_| (splitmix64(&mut rng) & 0xFF) as i64);
    let s2: [i64; 5] = std::array::from_fn(|_| (splitmix64(&mut rng) & 0xFF) as i64);
    let r1 = evh(fc, &s1, &mut [], &mut cnt);
    let r2 = evh(fc, &s2, &mut [], &mut cnt);
    let exp = |a: [i64; 5]| {
        a[2].wrapping_add(a[4].wrapping_mul(a[0]).wrapping_add(a[1]))
            .wrapping_add(a[3] + 1)
    };
    assert_eq!((cnt.calls, r1[0], r2[0]), (0, exp(s1), exp(s2)));
    assert_ne!(r1, r2);
    let mut b1 = vec![vec![0x12i64, 0x34, 0x56, 0x78]];
    let mut b2 = vec![vec![0x9Ai64, 0xBC, 0xDE, 0xF0]];
    let sr1 = evh(fs, &[0x0F, 2], &mut b1, &mut cnt);
    let sr2 = evh(fs, &[0xA5, 2], &mut b2, &mut cnt);
    let sro = evh(fs, &[0x3C, 9], &mut b1, &mut cnt);
    assert_eq!(
        (cnt.calls, &sr1, &sr2, &sro),
        (0, &vec![0x56 ^ 0x0F], &vec![0xDE ^ 0xA5], &vec![0x3C])
    );
    assert_ne!(sr1, sr2);
}

#[test]
fn law_const_cast_and_static_tables_eval_with_host() {
    let mut bl = String::new();
    for (i, &v) in BOOL_LUT.iter().enumerate() {
        if i > 0 {
            bl.push(',');
        }
        bl.push_str(if v { "true" } else { "false" });
    }
    let src = format!(
        "static BOOL_LUT: [bool; 128] = [{bl}];\n\
         static BYTE_LUT: [u8; 32] = [3,1,4,1,5,9,2,6,5,3,5,8,9,7,9,3,2,3,8,4,6,2,6,4,3,3,8,3,2,7,9,5];\n\
         static WORD_LUT: [u32; 8] = [10,21,32,43,54,65,76,87];\n\
         pub fn probe_tables(k: u8) -> u64 {{ let i = k as usize; let bh = match BOOL_LUT.get(i) {{ Some(&v) => if v {{ 100u64 }} else {{ 10u64 }}, None => 1u64 }}; let bv = match BYTE_LUT.get(i & 31) {{ Some(&v) => v as u64, None => 0 }}; let wv = match WORD_LUT.get(i & 7) {{ Some(&v) => v as u64, None => 0 }}; let h = \"HEADER\".as_bytes(); let he = if h.is_empty() {{ 1000u64 }} else {{ 0 }}; let hc = match h.get(i & 7) {{ Some(&c) => c as u64, None => 0 }}; bh.wrapping_add(bv).wrapping_add(wv).wrapping_add(h.len() as u64).wrapping_add(he).wrapping_add(hc) }}"
    );
    let m = cmirp("v0303_const_table", &src);
    m.validate().unwrap();
    let f = find_fn(&m, "probe_tables");
    assert!(host_tags(f).is_empty());
    let byte_lut: [u8; 32] = [
        3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4, 6, 2, 6, 4, 3, 3, 8, 3, 2, 7,
        9, 5,
    ];
    let word_lut: [u32; 8] = [10, 21, 32, 43, 54, 65, 76, 87];
    let ref_e = |k: u8| -> i64 {
        let i = k as usize;
        let bh = BOOL_LUT.get(i).map_or(1u64, |&v| if v { 100 } else { 10 });
        let hc = b"HEADER".get(i & 7).copied().map_or(0u64, u64::from);
        (bh + u64::from(byte_lut[i & 31]) + u64::from(word_lut[i & 7]) + 6 + hc) as i64
    };
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let mut cnt = CountingOracle { calls: 0, seed: 99 };
    let k1 = (splitmix64(&mut rng) & 0x7F) as u8;
    let mut k2 = (splitmix64(&mut rng) & 0x7F) as u8;
    if k2 == k1 {
        k2 ^= 1;
    }
    let o1 = evh(f, &[i64::from(k1)], &mut [], &mut cnt);
    let o2 = evh(f, &[i64::from(k2)], &mut [], &mut cnt);
    let oo = evh(f, &[200], &mut [], &mut cnt);
    assert_eq!(
        (cnt.calls, o1[0], o2[0], oo[0]),
        (0, ref_e(k1), ref_e(k2), ref_e(200))
    );
    assert_ne!(o1, o2);
}

#[test]
fn law_multi_arm_cold_exit_gamma_cascade_and_impure_knockout() {
    let build = |cold_cont: i64, mid_fx: bool| -> (Function, NodeId) {
        let mut f = Function::new("hot_path_cascade");
        f.return_tys = vec![ElemTy::I64];
        let r = f.root_region;
        let x0 = f.add_region_arg(r, ElemTy::I64, None);
        let m0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
        let body = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
        let bi = f.add_region_arg(body, ElemTy::I64, None);
        let bm = f.add_region_arg(body, ElemTy::MemToken, None);
        let c0 = f.push_node(body, ElemTy::I64, Op::ConstInt(0));
        let c1 = f.push_node(body, ElemTy::I64, Op::ConstInt(1));
        let c3 = f.push_node(body, ElemTy::I64, Op::ConstInt(3));
        let c16 = f.push_node(body, ElemTy::I64, Op::ConstInt(16));
        let ni = f.push_node(body, ElemTy::I64, Op::Add(bi, c1));
        let ib = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Lt, ni, c16));
        let p1 = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Eq, bi, c0));
        let p2 = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Eq, bi, c3));
        let (g1h, g1m) = (mk_gbr(&mut f, body, 0), mk_gbr(&mut f, body, 1));
        let mh = f.add_region_arg(g1h, ElemTy::MemToken, None);
        let _ = f.add_region_arg(g1h, ElemTy::Bool, None);
        let ch = f.push_node(g1h, ElemTy::Bool, Op::ConstInt(1));
        f.set_results(g1h, vec![ch, mh]);
        let mma = f.add_region_arg(g1m, ElemTy::MemToken, None);
        let p2m = f.add_region_arg(g1m, ElemTy::Bool, None);
        let mm = if mid_fx {
            push_host(&mut f, g1m, mma, 0xDEAD)
        } else {
            mma
        };
        let (g2h, g2c) = (mk_gbr(&mut f, g1m, 0), mk_gbr(&mut f, g1m, 1));
        let gmh = f.add_region_arg(g2h, ElemTy::MemToken, None);
        let gch = f.push_node(g2h, ElemTy::Bool, Op::ConstInt(1));
        f.set_results(g2h, vec![gch, gmh]);
        let gmc = f.add_region_arg(g2c, ElemTy::MemToken, None);
        let fx = push_host(&mut f, g2c, gmc, MIR_DROP);
        let gcc = f.push_node(g2c, ElemTy::Bool, Op::ConstInt(cold_cont));
        f.set_results(g2c, vec![gcc, fx]);
        let ot = vec![ElemTy::Bool, ElemTy::MemToken];
        let g2 = mk_gamma(&mut f, g1m, p2m, vec![mm], vec![g2h, g2c], ot.clone());
        let g2c0 = push_proj(&mut f, g1m, ElemTy::Bool, g2, 0);
        let g2m0 = push_proj(&mut f, g1m, ElemTy::MemToken, g2, 1);
        f.set_results(g1m, vec![g2c0, g2m0]);
        let g1 = mk_gamma(&mut f, body, p1, vec![bm, p2], vec![g1h, g1m], ot);
        let g1c0 = push_proj(&mut f, body, ElemTy::Bool, g1, 0);
        let g1m0 = push_proj(&mut f, body, ElemTy::MemToken, g1, 1);
        let cont = f.push_node(body, ElemTy::Bool, Op::BitAnd(g1c0, ib));
        f.set_results(body, vec![cont, ni, g1m0]);
        let th = f.push_node(
            r,
            ElemTy::I64,
            Op::Theta {
                inputs: vec![x0, m0],
                body,
                output_tys: vec![ElemTy::I64, ElemTy::MemToken],
            },
        );
        let res = push_proj(&mut f, r, ElemTy::I64, th, 0);
        f.set_results(r, vec![res]);
        (f, th)
    };
    let (f0, t0) = build(0, false);
    assert_eq!(
        classify_hot_path_theta(&f0, t0),
        HotPathThetaClass::PureHotPathColdExit
    );
    let (f1, t1) = build(1, false);
    assert_eq!(
        classify_hot_path_theta(&f1, t1),
        HotPathThetaClass::ImpureHotPath
    );
    let (f2, t2) = build(0, true);
    assert_eq!(
        classify_hot_path_theta(&f2, t2),
        HotPathThetaClass::ImpureHotPath
    );
}

#[test]
fn law_negative_knockouts_typed_external_struct_return_float_filter_and_mir_drop() {
    let mir = "fn ext_pair_and_float(_1: i64, _2: f32) -> i64 { let mut _0: i64; let mut _3: ExtPair; let mut _4: i64; let mut _5: i32; let mut _6: i64; bb0: { _3 = ext_crate::fetch_pair(copy _1, copy _2) -> [return: bb1, unwind continue]; } bb1: { _4 = copy (_3.0: i64); _5 = copy (_3.1: i32); _6 = copy _5 as i64 (IntToInt); _0 = Add(copy _4, copy _6); drop(_2) -> [return: bb2, unwind continue]; } bb2: { return; } }";
    let m = pmirp(mir).unwrap();
    m.validate().unwrap();
    let f = find_fn(&m, "ext_pair_and_float");
    let tag = fnv1a_u16("ext_crate::fetch_pair");
    assert_eq!(classify_host_effect_tag(tag), EffectClass::CapabilityCall);
    let (mut s64, mut s32, mut sdr) = (false, false, false);
    for n in &f.nodes {
        if let Op::HostEffect { op_tag, args, .. } = &n.op {
            assert!(args.iter().all(|&a| !f.nodes[a].ty.is_float()));
            s64 |= *op_tag == tag && n.ty == ElemTy::I64;
            s32 |= *op_tag == tag && n.ty == ElemTy::I32;
            sdr |= *op_tag == MIR_DROP;
        }
    }
    assert!(s64 && s32 && sdr);
    let mut o1 = CountingOracle { calls: 0, seed: 17 };
    let mut o2 = CountingOracle { calls: 0, seed: 83 };
    let r1 = evh(f, &[41, 0], &mut [], &mut o1);
    let r2 = evh(f, &[99, 0], &mut [], &mut o2);
    assert!(o1.calls >= 2 && r1 != r2);
}
