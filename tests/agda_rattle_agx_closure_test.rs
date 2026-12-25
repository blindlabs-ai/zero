// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! End-to-end Cubical Agda -> Locked Rattle `.rt` -> Raw Apple G14X AGX bytes
//! + Z3 `z3_icf=true` + 32-lane parity closure and counterfactual knockout tests.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use zero::asm::agx::{
    compile_rvsdg_to_agx_g14x, eval_agx_g14x, lower_zmtl_to_agx_g14x, splitmix64_next,
    verify_agx_single_axiom_parity,
};
use zero::fe::agda::{
    AgdaCheckOptions, emit_and_verify_rattle_from_agda_rvsdg, emit_rattle_from_agda_rvsdg,
    eval_emitted_rattle_scalar, lower_agda_file_to_rvsdg, lower_agda_source_to_rvsdg,
    resolve_agda_bin,
};
use zero::fe::parse_rust_module;
use zero::ir::{BufAccess, BufDecl, CmpKind, ElemTy, Function, Op, RegionKind, ValueDomain};
use zero::tcb::sha256_hex;
use zero::tv::is_compiled_from::strip_zmtl_icf_trailer;
use zero::tv::universal_compiler::{certify_rvsdg_all_targets, eval_rvsdg_scalar_i64};

const ZERO_BIN: &str = env!("CARGO_BIN_EXE_zero-cli");
static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "zero_agda_rattle_agx_{tag}_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create scratch dir");
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn gen_samples(arity: usize, seed: u64, count: usize) -> Vec<Vec<u32>> {
    let mut rng = seed;
    let mut out = Vec::with_capacity(count);
    for idx in 0..count {
        let mut row = Vec::with_capacity(arity);
        for _ in 0..arity {
            let v = match idx {
                0 => 0u32,
                1 => 1u32,
                2 => u32::MAX,
                _ => splitmix64_next(&mut rng) as u32,
            };
            row.push(v);
        }
        out.push(row);
    }
    out
}

fn build_mix_u64_fn(name: &str, mul_k: i64) -> Function {
    let mut f = Function::new(name);
    let r = f.root_region;
    let a = f.add_param("a", ElemTy::U64, ValueDomain::top());
    let b = f.add_param("b", ElemTy::U64, ValueDomain::top());
    let k = f.push_node(r, ElemTy::U64, Op::ConstInt(mul_k));
    let m = f.push_node(r, ElemTy::U64, Op::Mul(a, k));
    let s = f.push_node(r, ElemTy::U64, Op::Add(m, b));
    let d = f.push_node(r, ElemTy::U64, Op::Sub(s, a));
    let xr = f.push_node(r, ElemTy::U64, Op::BitXor(d, b));
    let mask = f.push_node(r, ElemTy::U64, Op::ConstInt(0xFF));
    let an = f.push_node(r, ElemTy::U64, Op::BitAnd(xr, mask));
    let res = f.push_node(r, ElemTy::U64, Op::BitOr(xr, an));
    f.return_tys = vec![ElemTy::U64];
    f.set_results(r, vec![res]);
    f
}

fn build_gamma_select_cast_fn(ty: ElemTy) -> Function {
    let mut f = Function::new("branch_mix");
    let r = f.root_region;
    let a = f.add_param("a", ty, ValueDomain::top());
    let b = f.add_param("b", ty, ValueDomain::top());
    let sh = f.push_node(r, ty, Op::ConstInt(3));
    let lsh = f.push_node(r, ty, Op::Shl(a, sh));
    let lshr = f.push_node(r, ty, Op::Ushr(b, sh));
    let ashr = f.push_node(r, ty, Op::Shr(a, sh));
    let cmp = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Lt, a, b));
    let sel = f.push_node(
        r,
        ty,
        Op::Select {
            cond: cmp,
            t_val: lsh,
            f_val: lshr,
        },
    );
    let br0 = f.new_region(
        r,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let br1 = f.new_region(
        r,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let b0_a = f.add_region_arg(br0, ty, None);
    let b0_b = f.add_region_arg(br0, ty, None);
    let b0_res = f.push_node(br0, ty, Op::Sub(b0_a, b0_b));
    f.set_results(br0, vec![b0_res]);
    let b1_a = f.add_region_arg(br1, ty, None);
    let b1_b = f.add_region_arg(br1, ty, None);
    let b1_res = f.push_node(br1, ty, Op::Add(b1_a, b1_b));
    f.set_results(br1, vec![b1_res]);
    let gamma = f.push_node(
        r,
        ty,
        Op::Gamma {
            pred: a,
            inputs: vec![sel, ashr],
            branches: vec![br0, br1],
            output_tys: vec![ty],
        },
    );
    let proj = f.push_node(r, ty, Op::Project { owner: gamma, index: 0 });
    let widened = f.push_node(
        r,
        ElemTy::U64,
        Op::Cast {
            val: proj,
            to: ElemTy::U64,
            signed: false,
        },
    );
    let narrow = f.push_node(
        r,
        ty,
        Op::Cast {
            val: widened,
            to: ty,
            signed: ty.is_signed(),
        },
    );
    f.return_tys = vec![ty];
    f.set_results(r, vec![narrow]);
    f
}

#[test]
fn agda_to_rattle_to_raw_agx_closure_32_lanes_and_knockouts() {
    let agda_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("agda/ZeroBlindOsNoKvmQuotient.agda");
    let raw_agda = fs::read(&agda_path).expect("read ZeroBlindOsNoKvmQuotient.agda");
    let agda_sha = sha256_hex(&raw_agda);
    let opts = AgdaCheckOptions::default();

    let (agda_mod, _) = if resolve_agda_bin().is_some() {
        lower_agda_file_to_rvsdg(&agda_path, Some("blindosAgdaStep"), &opts)
            .expect("lower real --cubical --safe Agda module")
    } else {
        eprintln!(
            "NOTE: agda binary offline in sandbox; running closure on real ZeroBlindOsNoKvmQuotient.agda source"
        );
        let src = String::from_utf8(raw_agda.clone()).expect("utf8 agda source");
        lower_agda_source_to_rvsdg(&src, Some("blindosAgdaStep"))
            .expect("lower real ZeroBlindOsNoKvmQuotient.agda source")
    };
    let agda_fn = agda_mod.functions.first().expect("blindosAgdaStep RVSDG");

    let bundle = certify_rvsdg_all_targets(agda_fn, &raw_agda).expect("certify all targets");
    let (agx_code_a, _, _) =
        lower_zmtl_to_agx_g14x(&bundle.metal_zmtl_bundled).expect("lower ZMTL to G14X AGX");
    let stripped_zmtl =
        strip_zmtl_icf_trailer(&bundle.metal_zmtl_bundled).expect("strip ZICF0001 trailer");
    let agx_sha_a = sha256_hex(&agx_code_a);

    let samples = gen_samples(agda_fn.params.len(), 0xA614_0000_0000_0005, 32);
    verify_agx_single_axiom_parity(agda_fn, &agx_code_a, &stripped_zmtl, &samples)
        .expect("32-lane parity on Agda-compiled raw AGX bytes");

    let rt_src = emit_and_verify_rattle_from_agda_rvsdg(agda_fn, &agda_sha, &agx_sha_a)
        .expect("emit and round-trip verify locked Rattle .rt from Agda RVSDG");
    assert!(rt_src.is_ascii(), "emitted .rt must be 100% 7-bit ASCII");
    assert!(rt_src.starts_with("#![dialect(Rust)]"));
    assert!(rt_src.contains(&format!("agda_sha256={agda_sha}")));
    assert!(rt_src.contains(&format!("agx_sha256={agx_sha_a}")));
    assert!(rt_src.contains("z3_icf=true"));
    assert!(rt_src.contains(".wrapping_mul("));
    assert!(rt_src.contains(".wrapping_add("));

    let rt_mod = parse_rust_module(&rt_src).expect("parse emitted Rattle .rt");
    let rt_fn = rt_mod.functions.first().expect("parsed Rattle function");
    let art_b = compile_rvsdg_to_agx_g14x(rt_fn, rt_src.as_bytes(), true)
        .expect("compile emitted Rattle .rt to raw AGX with Z3 ICF");
    assert!(art_b.z3_certified, "emitted Rattle -> AGX must be Z3 certified");

    for (idx, x) in samples.iter().enumerate() {
        let x64: Vec<u64> = x.iter().map(|&v| u64::from(v)).collect();
        let ev_agda_agx = eval_agx_g14x(&agx_code_a, x).expect("eval Agda raw AGX");
        let ev_rattle_agx = eval_agx_g14x(&art_b.agx_code, x).expect("eval Rattle raw AGX");
        let ev_rvsdg = eval_rvsdg_scalar_i64(agda_fn, &x64).expect("eval RVSDG") as u32;
        assert_eq!(
            ev_agda_agx, ev_rattle_agx,
            "Agda AGX vs Rattle AGX mismatch at sample[{idx}]={x:?}"
        );
        assert_eq!(
            ev_rattle_agx, ev_rvsdg,
            "Rattle AGX vs RVSDG mismatch at sample[{idx}]={x:?}"
        );
    }

    // Counterfactual knockout: mutate emitted Rattle constant (3i64 -> 5i64).
    let rt_mut = rt_src.replacen("3i64", "5i64", 1);
    assert_ne!(rt_mut, rt_src, "constant mutation must change emitted .rt");
    let rt_mut_mod = parse_rust_module(&rt_mut).expect("parse mutated Rattle .rt");
    let art_mut = compile_rvsdg_to_agx_g14x(&rt_mut_mod.functions[0], rt_mut.as_bytes(), true)
        .expect("compile mutated Rattle .rt to AGX");
    assert_ne!(
        sha256_hex(&art_b.agx_code),
        sha256_hex(&art_mut.agx_code),
        "AGX SHA-256 must change under constant mutation"
    );
    let out_orig = eval_agx_g14x(&art_b.agx_code, &[7, 5]).expect("eval original AGX");
    let out_mut = eval_agx_g14x(&art_mut.agx_code, &[7, 5]).expect("eval mutated AGX");
    assert_eq!(out_orig, 27);
    assert_ne!(
        out_orig, out_mut,
        "mutating Rattle constant must flip raw AGX output"
    );
}

#[test]
fn cli_agda_compile_emits_locked_rattle_and_verifies_32_lane_agx_parity() {
    let tmp = TempDir::new("cli");
    let agda_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("agda/ZeroBlindOsNoKvmQuotient.agda");
    let out_agx = tmp.0.join("step.agx");
    let out_rt = tmp.0.join("step.rt");

    // Fail-closed: --emit-rattle without AGX target must error.
    let bad = Command::new(ZERO_BIN)
        .args([
            "agda",
            "compile",
            agda_path.to_str().expect("utf8 agda path"),
            "--fn",
            "blindosAgdaStep",
            "--target",
            "x86_64",
            "--emit-rattle",
            tmp.0.join("bad.rt").to_str().expect("utf8 bad.rt"),
        ])
        .output()
        .expect("run bad zero agda compile");
    assert!(!bad.status.success(), "--target x86_64 --emit-rattle must fail closed");

    if resolve_agda_bin().is_none() {
        eprintln!(
            "NOTE: agda binary offline in sandbox; skipping live CLI agda compile invocation (run on host with /mnt/data mounted)"
        );
        return;
    }

    let out = Command::new(ZERO_BIN)
        .args([
            "agda",
            "compile",
            agda_path.to_str().expect("utf8 agda path"),
            "--fn",
            "blindosAgdaStep",
            "--target",
            "agx",
            "--emit-agx",
            out_agx.to_str().expect("utf8 agx path"),
            "--emit-rattle",
            out_rt.to_str().expect("utf8 rt path"),
            "--json",
        ])
        .output()
        .expect("run zero agda compile");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "zero agda compile failed: stdout={stdout} stderr={stderr}"
    );
    let agx_bytes = fs::read(&out_agx).expect("read step.agx");
    let rt_bytes = fs::read(&out_rt).expect("read step.rt");
    let agx_sha = sha256_hex(&agx_bytes);
    let rt_sha = sha256_hex(&rt_bytes);
    assert!(stdout.contains("\"ok\":true"), "stdout={stdout}");
    assert!(stdout.contains("\"z3_icf_certified\":true"), "stdout={stdout}");
    assert!(stdout.contains("\"parity_samples\":32"), "stdout={stdout}");
    assert!(
        stdout.contains(&format!("\"agx_sha256\":\"{agx_sha}\"")),
        "missing agx_sha256 in stdout={stdout}"
    );
    assert!(
        stdout.contains(&format!("\"rattle_sha256\":\"{rt_sha}\"")),
        "missing rattle_sha256 in stdout={stdout}"
    );
    let rt_str = String::from_utf8(rt_bytes).expect("utf8 step.rt");
    assert!(rt_str.contains(&format!("agx_sha256={agx_sha}")));
    assert!(rt_str.contains("z3_icf=true"));
}

#[test]
fn emitter_covers_distinct_ops_carriers_and_fails_closed_on_invalid_inputs() {
    let agda_sha = "a".repeat(64);
    let agx_sha = "b".repeat(64);

    // 1. Distinct pure Agda functions -> distinct .rt and distinct AGX bytes/outputs.
    let src_a = "stepA : Nat -> Nat -> Nat\nstepA x y = (x * 3) + y\n";
    let src_b = "stepB : Nat -> Nat -> Nat\nstepB x y = (x * 7) + y\n";
    let (mod_a, _) = lower_agda_source_to_rvsdg(src_a, Some("stepA")).expect("lower stepA");
    let (mod_b, _) = lower_agda_source_to_rvsdg(src_b, Some("stepB")).expect("lower stepB");
    let rt_a = emit_rattle_from_agda_rvsdg(&mod_a.functions[0], &agda_sha, &agx_sha)
        .expect("emit stepA.rt");
    let rt_b = emit_rattle_from_agda_rvsdg(&mod_b.functions[0], &agda_sha, &agx_sha)
        .expect("emit stepB.rt");
    assert_ne!(rt_a, rt_b);
    let art_a = compile_rvsdg_to_agx_g14x(
        &parse_rust_module(&rt_a).expect("parse stepA.rt").functions[0],
        rt_a.as_bytes(),
        true,
    )
    .expect("compile stepA");
    let art_b = compile_rvsdg_to_agx_g14x(
        &parse_rust_module(&rt_b).expect("parse stepB.rt").functions[0],
        rt_b.as_bytes(),
        true,
    )
    .expect("compile stepB");
    assert_ne!(art_a.agx_code, art_b.agx_code);
    assert_ne!(
        eval_agx_g14x(&art_a.agx_code, &[5, 2]).unwrap(),
        eval_agx_g14x(&art_b.agx_code, &[5, 2]).unwrap()
    );

    // 2. U64 wrapping arithmetic + bitwise ops round-trip through parse_rust_module + raw AGX parity.
    let f_u64 = build_mix_u64_fn("mix_u64", 13);
    let rt_u64 = emit_rattle_from_agda_rvsdg(&f_u64, &agda_sha, &agx_sha).expect("emit mix_u64");
    assert!(rt_u64.contains("-> u64"));
    let parsed_u64 = parse_rust_module(&rt_u64).expect("parse mix_u64.rt");
    assert_eq!(parsed_u64.functions[0].return_tys, vec![ElemTy::U64]);
    let art_u64 = compile_rvsdg_to_agx_g14x(&parsed_u64.functions[0], rt_u64.as_bytes(), true)
        .expect("compile mix_u64.rt to raw AGX");
    assert!(art_u64.z3_certified);
    verify_agx_single_axiom_parity(
        &parsed_u64.functions[0],
        &art_u64.agx_code,
        &art_u64.zmtl_bytes,
        &gen_samples(2, 0xCAFE_BABE_0000_0001, 32),
    )
    .expect("mix_u64 32-lane parity");

    // 2b. Edge constants (i64::MIN / i32::MIN) parse cleanly without lexer negation overflow.
    for (ty, val) in [(ElemTy::I64, i64::MIN), (ElemTy::I32, i32::MIN as i64)] {
        let mut f_min = Function::new("min_const");
        let rm = f_min.root_region;
        let a = f_min.add_param("a", ty, ValueDomain::top());
        let c = f_min.push_node(rm, ty, Op::ConstInt(val));
        let sum = f_min.push_node(rm, ty, Op::BitXor(a, c));
        f_min.return_tys = vec![ty];
        f_min.set_results(rm, vec![sum]);
        let rt_min = emit_rattle_from_agda_rvsdg(&f_min, &agda_sha, &agx_sha).expect("emit min_const");
        let parsed_min = parse_rust_module(&rt_min)
            .unwrap_or_else(|e| panic!("parse min_const {ty:?}: {e}\n{rt_min}"));
        assert_eq!(parsed_min.functions[0].return_tys, vec![ty]);
    }

    // 2c. Logical right shift (Ushr) on unsigned and signed carriers preserves zero-fill
    //     on u32::MAX (0xFFFF_FFFF) and i64::MIN (0x8000_0000_0000_0000), and differs from Shr.
    let mut f_ushr = Function::new("ushr_u64");
    let ru = f_ushr.root_region;
    let ua = f_ushr.add_param("a", ElemTy::U64, ValueDomain::top());
    let ub = f_ushr.add_param("b", ElemTy::U64, ValueDomain::top());
    let shl_v = f_ushr.push_node(ru, ElemTy::U64, Op::Shl(ua, ub));
    let ushr_v = f_ushr.push_node(ru, ElemTy::U64, Op::Ushr(ua, ub));
    let comb_v = f_ushr.push_node(ru, ElemTy::U64, Op::BitXor(shl_v, ushr_v));
    f_ushr.return_tys = vec![ElemTy::U64];
    f_ushr.set_results(ru, vec![comb_v]);
    let rt_ushr = emit_and_verify_rattle_from_agda_rvsdg(&f_ushr, &agda_sha, &agx_sha)
        .expect("emit and verify ushr_u64");
    let parsed_ushr = parse_rust_module(&rt_ushr).expect("parse ushr_u64.rt");
    assert_eq!(parsed_ushr.functions[0].return_tys, vec![ElemTy::U64]);
    assert_eq!(
        eval_emitted_rattle_scalar(&f_ushr, &[u64::from(u32::MAX), 4]).unwrap(),
        eval_emitted_rattle_scalar(&parsed_ushr.functions[0], &[u64::from(u32::MAX), 4]).unwrap()
    );
    assert_eq!(
        eval_emitted_rattle_scalar(&f_ushr, &[i64::MIN as u64, 4]).unwrap(),
        eval_emitted_rattle_scalar(&parsed_ushr.functions[0], &[i64::MIN as u64, 4]).unwrap()
    );

    let (fi, rt_ushr_i64) = {
        let mut fi = Function::new("ushr_i64");
        let ri = fi.root_region;
        let ia = fi.add_param("a", ElemTy::I64, ValueDomain::top());
        let ib = fi.add_param("b", ElemTy::I64, ValueDomain::top());
        let us = fi.push_node(ri, ElemTy::I64, Op::Ushr(ia, ib));
        fi.return_tys = vec![ElemTy::I64];
        fi.set_results(ri, vec![us]);
        let rt = emit_and_verify_rattle_from_agda_rvsdg(&fi, &agda_sha, &agx_sha)
            .expect("emit and verify ushr_i64");
        (fi, rt)
    };
    assert!(
        rt_ushr_i64.contains("as u64) >> (("),
        "signed-carrier Ushr must emit explicit unsigned logical shift: {rt_ushr_i64}"
    );
    let parsed_ushr_i64 = parse_rust_module(&rt_ushr_i64).expect("parse ushr_i64.rt");
    assert_eq!(
        eval_emitted_rattle_scalar(&fi, &[u64::from(u32::MAX), 4]).unwrap(),
        0x0FFF_FFFF
    );
    assert_eq!(
        eval_emitted_rattle_scalar(&parsed_ushr_i64.functions[0], &[u64::from(u32::MAX), 4])
            .unwrap(),
        0x0FFF_FFFF
    );
    let ushr_min = eval_emitted_rattle_scalar(&parsed_ushr_i64.functions[0], &[i64::MIN as u64, 4])
        .unwrap();
    assert_eq!(ushr_min, 0x0800_0000_0000_0000);
    // Counterfactual: arithmetic Shr sign-fills i64::MIN and MUST NOT equal logical Ushr.
    let mut fi_shr = Function::new("shr_i64");
    let rs = fi_shr.root_region;
    let sa = fi_shr.add_param("a", ElemTy::I64, ValueDomain::top());
    let sb = fi_shr.add_param("b", ElemTy::I64, ValueDomain::top());
    let sr = fi_shr.push_node(rs, ElemTy::I64, Op::Shr(sa, sb));
    fi_shr.return_tys = vec![ElemTy::I64];
    fi_shr.set_results(rs, vec![sr]);
    let shr_min = eval_emitted_rattle_scalar(&fi_shr, &[i64::MIN as u64, 4]).unwrap();
    assert_eq!(shr_min, 0xF800_0000_0000_0000);
    assert_ne!(ushr_min, shr_min, "logical Ushr must differ from arithmetic Shr on i64::MIN");

    // Counterfactual knockout with Op::Cast present: tampering logical `>>` on `u64` into
    // arithmetic `>>` on `i64` must be caught as mismatch (NOT silently swallowed!).
    let tampered_rt = rt_ushr_i64.replacen("((a as u64) >> ((b as u64) & 63u64)) as i64", "a >> (b & 63i64)", 1);
    assert_ne!(tampered_rt, rt_ushr_i64);
    let tampered_fn = &parse_rust_module(&tampered_rt).expect("parse tampered").functions[0];
    let orig_val = eval_emitted_rattle_scalar(&fi, &[i64::MIN as u64, 4]).unwrap();
    let bad_val = eval_emitted_rattle_scalar(tampered_fn, &[i64::MIN as u64, 4]).unwrap();
    assert_ne!(orig_val, bad_val, "tampered shift must flip output on i64::MIN");
    // Also prove eval_emitted_rattle_scalar fails closed on unsupported op (Op::Div) even with Op::Cast.
    let mut fi_bad = Function::new("cast_then_div");
    let rb2 = fi_bad.root_region;
    let ba = fi_bad.add_param("a", ElemTy::I64, ValueDomain::top());
    let bb = fi_bad.add_param("b", ElemTy::I64, ValueDomain::top());
    let bc = fi_bad.push_node(rb2, ElemTy::U64, Op::Cast { val: ba, to: ElemTy::U64, signed: false });
    let bd = fi_bad.push_node(rb2, ElemTy::U64, Op::Div(bc, bb));
    fi_bad.return_tys = vec![ElemTy::U64];
    fi_bad.set_results(rb2, vec![bd]);
    assert!(
        eval_emitted_rattle_scalar(&fi_bad, &[10, 2]).is_err(),
        "eval_emitted_rattle_scalar must fail closed on unsupported Op::Div"
    );

    // 3. Shifts, Cmp, Select, Gamma, and Cast/ZExt/SExt across i64/u64/i32/u32 carriers
    //    now run full 32-vector eval_emitted_rattle_scalar parity (zero silent bypass!).
    for ty in [ElemTy::I64, ElemTy::U64, ElemTy::I32, ElemTy::U32] {
        let f_br = build_gamma_select_cast_fn(ty);
        let rt_br = emit_and_verify_rattle_from_agda_rvsdg(&f_br, &agda_sha, &agx_sha)
            .unwrap_or_else(|e| panic!("emit+verify gamma/select/cast {ty:?}: {e}"));
        assert!(rt_br.is_ascii());
        assert!(rt_br.contains("& 1"), "expected explicit bit-0 pred in {rt_br}");
        assert!(rt_br.contains("-> "), "missing return type in {rt_br}");
        let parsed = parse_rust_module(&rt_br)
            .unwrap_or_else(|e| panic!("parse gamma/select/cast {ty:?}: {e}\n{rt_br}"));
        assert_eq!(parsed.functions[0].return_tys, vec![ty]);
    }

    // 4. Fail-closed checks: bad SHA tags, unsupported op, buffer-backed function.
    assert!(emit_rattle_from_agda_rvsdg(&f_u64, "short", &agx_sha).is_err());
    assert!(emit_rattle_from_agda_rvsdg(&f_u64, &agda_sha, "zzzz").is_err());

    let mut f_div = Function::new("bad_div");
    let r = f_div.root_region;
    let x = f_div.add_param("x", ElemTy::I64, ValueDomain::top());
    let y = f_div.add_param("y", ElemTy::I64, ValueDomain::top());
    let q = f_div.push_node(r, ElemTy::I64, Op::Div(x, y));
    f_div.return_tys = vec![ElemTy::I64];
    f_div.set_results(r, vec![q]);
    assert!(emit_rattle_from_agda_rvsdg(&f_div, &agda_sha, &agx_sha).is_err());

    let mut f_buf = Function::new("bad_buf");
    let rb = f_buf.root_region;
    let _ = f_buf.add_buf(BufDecl {
        id: 0,
        name: "buf".to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::U64,
        lanes: 1,
        static_len: None,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    });
    let z = f_buf.push_node(rb, ElemTy::U64, Op::ConstInt(0));
    f_buf.return_tys = vec![ElemTy::U64];
    f_buf.set_results(rb, vec![z]);
    assert!(emit_rattle_from_agda_rvsdg(&f_buf, &agda_sha, &agx_sha).is_err());
}
