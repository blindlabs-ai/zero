#![forbid(unsafe_code)]

//! Wave `v0.4.22` Lane 12E (`O_12E`) `guard_epilogue.rs` Star-Topology Split Laws:
//! - Law 1 (Star-Topology & Hygiene): `guard_epilogue.rs` and `guard_epilogue_aux.rs`
//!   are strictly `< 28,000 B` (`> 12 KiB` headroom under `40,000 B`), `ops/mod.rs`
//!   wires `guard_epilogue_aux`, `guard_epilogue_aux.rs` stays strictly acyclic
//!   (zero imports from `guard_epilogue`), all `src/**/*.rs < 40,000 B`, pure
//!   7-bit ASCII, and zero banned suppression or clamping tokens.
//! - Law 2 (Outer Guard, Fail-Block & Scalar-Param Liveness): Guarded `FusedMapFold`
//!   IR kernels returning constant `17` vs scalar parameter `fallback` in the
//!   guard-fail branch lower with `0` spills (`OuterGuardState`, `emit_fail_blocks`,
//!   `visit_fail_uses`, `any_exit_or_guard_fail_uses_scalar_param`,
//!   `live_scalar_param_gprs`, `eval_outer_and_root_results`, `finalize_with_guards`),
//!   emit distinct `.code_bytes` (`assert_ne!`), match live `ET_EXEC` across
//!   `n = 0` (guard-fail) and `n > 0`, and pass Z3 `QF_BV` `ProvenEquivalent`.
//! - Law 3 (Early-Exit IV & Multi-Gamma Epilogue): `is_ascii_bytes` (`bool`,
//!   `early_exit_needs_iv == false`) vs `first_non_ascii` (`Option<usize>`,
//!   `early_exit_needs_iv == true`) lower via `scan_lut` + `guard_epilogue_aux`
//!   with `0` spills, distinct `.code_bytes` (`assert_ne!`), live `ET_EXEC`
//!   parity across lengths `0, 1, 7, 16, 33, 65`, and Z3 `ProvenEquivalent`.

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::{
    CompiledX86, ExecSpec, LoweredFunction, compile_x86_64_exec, compile_x86_64_object,
    select_function,
};
use zero::cli::CertifiedArtifact;
use zero::cli::offload_tier::{OffloadTier, compile_and_classify_native_elf};
use zero::fe::mir_bridge::compile_source_via_rustc_mir;
use zero::ir::BufAccess::ReadOnly;
use zero::ir::CmpKind::{Ugt, Ult};
use zero::ir::ElemTy::{Bool, MemToken, Ptr, U32, U64};
use zero::ir::{
    ArchProfile, BufDecl, CmpKind, Function, Op, ReducedState, RegionInvariant, RegionKind,
    SafetyWitness, ValueDomain,
};
use zero::monoid::{CanonVecAlgebraKind, classify_vec_algebra_raw};
use zero::tv::{TvVerdict, verify_emitted_kernel_bytes};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
const Z3_TIMEOUT_MS: u64 = 30_000;

const IS_ASCII_SRC: &str = r#"
pub fn is_ascii_bytes(s: &[u8]) -> bool {
    let mut i = 0usize;
    while i < s.len() {
        if s[i] >= 0x80 {
            return false;
        }
        i += 1;
    }
    true
}
"#;

const FIRST_NON_ASCII_SRC: &str = r#"
pub fn first_non_ascii(s: &[u8]) -> Option<usize> {
    let mut i = 0usize;
    while i < s.len() {
        if s[i] >= 0x80 {
            return Some(i);
        }
        i += 1;
    }
    None
}
"#;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("read_dir") {
        let path = entry.expect("entry").path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

fn gen_u8(seed: u64, len: usize) -> Vec<u8> {
    let mut s = seed;
    (0..len)
        .map(|_| (splitmix64(&mut s) & 0xFF) as u8)
        .collect()
}

fn gen_u32_vec(seed: u64, len: usize) -> Vec<u32> {
    let mut s = seed;
    (0..len).map(|_| splitmix64(&mut s) as u32).collect()
}

fn u32_bytes(xs: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn add_ro_u32_buf(f: &mut Function, id: u8, name: &str) -> u8 {
    let bid = f.add_buf(BufDecl {
        id,
        name: name.to_owned(),
        access: ReadOnly,
        elem_ty: U32,
        lanes: 0,
        static_len: None,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: u16::from(id),
    });
    let _ = f.add_param(name, Ptr, ValueDomain::top());
    if let Some(p) = f.params.last_mut() {
        p.buf = Some(bid);
    }
    bid
}

/// Build a guarded `FusedMapFold` kernel whose early-fail branch returns either
/// constant `17` (`use_fallback_on_fail == false`) or `fallback` (`true`),
/// directly exercising `OuterGuardState`, `emit_fail_blocks`, `visit_fail_uses`,
/// `live_scalar_param_gprs`, `eval_outer_and_root_results`, and `finalize_with_guards`.
fn build_guarded_fmf_ir(name: &str, use_fallback_on_fail: bool) -> Function {
    let mut f = Function::new(name);
    f.return_tys = vec![U64];
    let ba = add_ro_u32_buf(&mut f, 0, "a");
    let bb = add_ro_u32_buf(&mut f, 1, "b");
    let n_param = f.add_param("n", U64, ValueDomain::range(0, 4096));
    let k_param = f.add_param("k", U32, ValueDomain::top());
    let fallback_param = f.add_param("fallback", U64, ValueDomain::top());
    let r = f.root_region;

    let la = f.push_node(r, U64, Op::SliceLen(ba));
    let lb = f.push_node(r, U64, Op::SliceLen(bb));
    let lim0 = f.push_node(r, U64, Op::Min(n_param, la));
    let lim = f.push_node(r, U64, Op::Min(lim0, lb));
    let c0 = f.push_node(r, U64, Op::ConstInt(0));
    let has_iters = f.push_node(r, Bool, Op::Cmp(Ugt, lim, c0));
    let init = f.push_node(r, U64, Op::ConstInt(17));
    let mem = f.push_node(r, MemToken, Op::MemInit);

    let br_empty = f.new_region(
        r,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let e_mem = f.add_region_arg(br_empty, MemToken, None);
    let _e_lim = f.add_region_arg(br_empty, U64, None);
    let e_init = f.add_region_arg(br_empty, U64, None);
    let e_fb = f.add_region_arg(br_empty, U64, None);
    let fail_val = if use_fallback_on_fail { e_fb } else { e_init };
    f.set_results(br_empty, vec![e_mem, fail_val]);

    let br_loop = f.new_region(
        r,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let bl_mem = f.add_region_arg(br_loop, MemToken, None);
    let bl_lim = f.add_region_arg(br_loop, U64, None);
    let bl_init = f.add_region_arg(br_loop, U64, None);
    let _bl_fb = f.add_region_arg(br_loop, U64, None);

    let body = f.new_region(br_loop, RegionKind::ThetaBody { theta_node: 0 });
    let tb_mem = f.add_region_arg(body, MemToken, None);
    let tb_i = f.add_region_arg(body, U64, None);
    let tb_acc = f.add_region_arg(body, U64, None);

    let va = f.push_node(
        body,
        U32,
        Op::Load {
            buf: ba,
            idx: tb_i,
            mem: tb_mem,
        },
    );
    let vb = f.push_node(
        body,
        U32,
        Op::Load {
            buf: bb,
            idx: tb_i,
            mem: tb_mem,
        },
    );
    let va64 = f.push_node(
        body,
        U64,
        Op::Cast {
            val: va,
            to: U64,
            signed: false,
        },
    );
    let vb64 = f.push_node(
        body,
        U64,
        Op::Cast {
            val: vb,
            to: U64,
            signed: false,
        },
    );
    let k64 = f.push_node(
        body,
        U64,
        Op::Cast {
            val: k_param,
            to: U64,
            signed: false,
        },
    );
    let xored_a = f.push_node(body, U64, Op::BitXor(va64, k64));
    let term = f.push_node(body, U64, Op::Add(xored_a, vb64));
    let next_acc = f.push_node(body, U64, Op::Add(tb_acc, term));
    let c1 = f.push_node(body, U64, Op::ConstInt(1));
    let next_i = f.push_node(body, U64, Op::Add(tb_i, c1));
    let cond = f.push_node(body, Bool, Op::Cmp(Ult, next_i, bl_lim));
    f.set_results(body, vec![cond, tb_mem, next_i, next_acc]);

    let bl_c0 = f.push_node(br_loop, U64, Op::ConstInt(0));
    let th = f.push_node(
        br_loop,
        MemToken,
        Op::Theta {
            inputs: vec![bl_mem, bl_c0, bl_init],
            body,
            output_tys: vec![MemToken, U64, U64],
        },
    );
    f.regions[body].kind = RegionKind::ThetaBody { theta_node: th };
    let p_mem = f.push_node(
        br_loop,
        MemToken,
        Op::Project {
            owner: th,
            index: 0,
        },
    );
    let p_acc = f.push_node(
        br_loop,
        U64,
        Op::Project {
            owner: th,
            index: 2,
        },
    );
    f.set_results(br_loop, vec![p_mem, p_acc]);

    let gamma = f.push_node(
        r,
        MemToken,
        Op::Gamma {
            pred: has_iters,
            inputs: vec![mem, lim, init, fallback_param],
            branches: vec![br_empty, br_loop],
            output_tys: vec![MemToken, U64],
        },
    );
    f.regions[br_empty].kind = RegionKind::GammaBranch {
        gamma_node: gamma,
        branch_idx: 0,
    };
    f.regions[br_loop].kind = RegionKind::GammaBranch {
        gamma_node: gamma,
        branch_idx: 1,
    };
    let out_acc = f.push_node(
        r,
        U64,
        Op::Project {
            owner: gamma,
            index: 1,
        },
    );
    f.set_results(r, vec![out_acc]);
    f.validate().expect("built FMF IR must validate");
    f
}

fn build_monoid_sw(f: &Function) -> SafetyWitness {
    let mut root_lens = Vec::new();
    let mut root_consts = Vec::new();
    for &nid in &f.regions[f.root_region].nodes {
        match f.nodes[nid].op {
            Op::SliceLen(_) => root_lens.push(nid),
            Op::ConstInt(c) => root_consts.push((nid, f.nodes[nid].ty.cast_i128(i128::from(c)))),
            Op::Gamma { .. } | Op::Theta { .. } => break,
            _ => {}
        }
    }
    let mut regions = BTreeMap::new();
    for reg in &f.regions {
        let mut entry = ReducedState::top();
        let mut loop_inv = None;
        if reg.id != f.root_region {
            for &(cid, cval) in &root_consts {
                entry.values.insert(cid, ValueDomain::exact(cval));
            }
            for &ln in &root_lens {
                let _ = entry.dbm.add_lower(ln, 0);
                let _ = entry.dbm.add_upper(ln, i128::from(i64::MAX));
            }
        }
        match reg.kind {
            RegionKind::GammaBranch { branch_idx: 1, .. } if reg.parent == Some(f.root_region) => {
                if let Some(&bl_lim) = reg.arguments.get(1) {
                    let _ = entry.dbm.add_lower(bl_lim, 1);
                    let _ = entry.dbm.add_upper(bl_lim, i128::from(i64::MAX));
                    for &ln in &root_lens {
                        let _ = entry.dbm.add_lower(ln, 1);
                        let _ = entry.dbm.add_constraint(bl_lim, ln, 0);
                    }
                }
            }
            RegionKind::ThetaBody { .. } => {
                let mut inv = entry.clone();
                if let Some(&cond_id) = reg.results.first()
                    && let Op::Cmp(CmpKind::Ult | CmpKind::Lt, next_i, tb_lim) = f.nodes[cond_id].op
                    && let Op::Add(tb_i, _) = f.nodes[next_i].op
                {
                    let _ = inv.dbm.add_lower(tb_i, 0);
                    let _ = inv.dbm.add_upper(tb_i, i128::from(i64::MAX));
                    let _ = inv.dbm.add_lower(tb_lim, 1);
                    let _ = inv.dbm.add_upper(tb_lim, i128::from(i64::MAX));
                    let _ = inv.dbm.add_constraint(tb_i, tb_lim, -1);
                    for &ln in &root_lens {
                        let _ = inv.dbm.add_lower(ln, 1);
                        let _ = inv.dbm.add_constraint(tb_lim, ln, 0);
                    }
                }
                assert!(inv.dbm.close());
                for v in inv.dbm.tracked_vars().to_vec() {
                    inv.reduce_node(v);
                }
                entry = inv.clone();
                loop_inv = Some(inv);
            }
            _ => {}
        }
        assert!(entry.dbm.close());
        for v in entry.dbm.tracked_vars().to_vec() {
            entry.reduce_node(v);
        }
        regions.insert(
            reg.id,
            RegionInvariant {
                region: reg.id,
                entry_state: entry,
                exit_state: ReducedState::top(),
                loop_invariant: loop_inv,
            },
        );
    }
    SafetyWitness {
        function_name: f.name.clone(),
        regions,
        obligations: Vec::new(),
    }
}

fn assert_clean_lowering(tag: &str, low: &LoweredFunction) {
    assert_eq!(low.reg_map.spills, 0, "{tag}: spills != 0");
    assert_eq!(low.reg_map.hot_spills, 0, "{tag}: hot_spills != 0");
    assert_eq!(low.reg_map.frame_bytes, 0, "{tag}: frame_bytes != 0");
    assert!(
        low.primary_class.is_vec(),
        "{tag}: expected vec primary class, got {:?}",
        low.primary_class
    );
}

fn assert_z3_equiv(tag: &str, func: &Function, obj: &CompiledX86) {
    let t0 = Instant::now();
    let rep = verify_emitted_kernel_bytes(func, &obj.witness, &obj.code_bytes, None, Z3_TIMEOUT_MS)
        .unwrap_or_else(|e| panic!("{tag}: Z3 byte TV error: {e}"));
    assert_eq!(
        rep.verdict,
        TvVerdict::ProvenEquivalent,
        "{tag}: Z3 TV verdict must be ProvenEquivalent, got {:?}",
        rep.verdict
    );
    assert!(
        t0.elapsed().as_secs_f64() < 30.0,
        "{tag}: Z3 TV exceeded 30s"
    );
}

#[test]
fn law1_guard_epilogue_star_topology_and_hygiene() {
    let root = repo_root();
    let ops_dir = root.join("src/asm/isle/monoid_avx2/ops");
    let guard_path = ops_dir.join("guard_epilogue.rs");
    let aux_path = ops_dir.join("guard_epilogue_aux.rs");
    let mod_path = ops_dir.join("mod.rs");

    let guard_bytes = fs::read(&guard_path).expect("read guard_epilogue.rs");
    let aux_bytes = fs::read(&aux_path).expect("read guard_epilogue_aux.rs");
    assert!(
        !guard_bytes.is_empty() && guard_bytes.len() < 28_000,
        "guard_epilogue.rs is {} B (must be < 28,000 B)",
        guard_bytes.len()
    );
    assert!(
        !aux_bytes.is_empty() && aux_bytes.len() < 28_000,
        "guard_epilogue_aux.rs is {} B (must be < 28,000 B)",
        aux_bytes.len()
    );

    let mod_txt = fs::read_to_string(&mod_path).expect("read ops/mod.rs");
    assert!(
        mod_txt.contains("mod guard_epilogue;\nmod guard_epilogue_aux;\n"),
        "ops/mod.rs must declare guard_epilogue and guard_epilogue_aux"
    );

    let guard_txt = String::from_utf8(guard_bytes).expect("utf8 guard_epilogue.rs");
    let aux_txt = String::from_utf8(aux_bytes).expect("utf8 guard_epilogue_aux.rs");
    assert!(
        !aux_txt.contains("guard_epilogue"),
        "guard_epilogue_aux.rs must stay strictly acyclic (no import from guard_epilogue)"
    );
    for sym in [
        "struct GuardFailSite",
        "struct OuterGuardState",
        "fn visit_fail_uses(",
        "fn finalize_with_guards_opt(",
        "fn finalize_with_guards(",
    ] {
        assert!(guard_txt.contains(sym), "guard_epilogue.rs missing {sym}");
    }
    for sym in [
        "fn for_each_owner_project(",
        "fn bind_owner_projects(",
        "struct EvalEnv<'a>",
        "fn propagate_gamma_chain_to_root(",
        "fn eval_outer_and_root_results(",
        "fn collect_used_theta_slots(",
        "fn early_exit_needs_iv_with_slots(",
        "fn early_exit_needs_iv(",
        "fn eval_early_exit_and_root_results(",
        "fn collect_scalar_param_nodes(",
        "fn any_exit_or_guard_fail_uses_scalar_param(",
        "fn collect_param_gprs(",
        "fn live_scalar_param_gprs(",
        "fn exit_scalar_param_gprs(",
    ] {
        assert!(aux_txt.contains(sym), "guard_epilogue_aux.rs missing {sym}");
        assert!(
            !guard_txt.contains(sym),
            "guard_epilogue.rs still defines {sym}"
        );
    }

    let mut files = Vec::new();
    collect_rs_files(&root.join("src"), &mut files);
    assert!(files.len() > 50);
    for p in files {
        let bytes = fs::read(&p).expect("read src file");
        assert!(
            bytes.len() < 40_000,
            "{} is {} B (>= 40,000 B)",
            p.display(),
            bytes.len()
        );
        let txt = String::from_utf8(bytes).expect("utf8");
        assert!(txt.is_ascii(), "{} is not pure 7-bit ASCII", p.display());
        if p.ends_with("src/cli/mod.rs") {
            continue;
        }
        for banned in ["#[allow(", "#[expect(", concat!(".", "clamp(")] {
            assert!(!txt.contains(banned), "{} contains {banned}", p.display());
        }
    }
}

#[test]
fn law2_outer_guard_fail_and_scalar_param_counterfactuals() {
    let f_const = build_guarded_fmf_ir("fmf_fail_const17", false);
    let f_param = build_guarded_fmf_ir("fmf_fail_param", true);

    let sw_const = build_monoid_sw(&f_const);
    let sw_param = build_monoid_sw(&f_param);
    let low_const = select_function(&f_const, Some(&sw_const), None, PROF).expect("select const");
    let low_param = select_function(&f_param, Some(&sw_param), None, PROF).expect("select param");
    assert_clean_lowering("fmf_fail_const17", &low_const);
    assert_clean_lowering("fmf_fail_param", &low_param);

    let obj_const = compile_x86_64_object(&low_const).expect("obj const");
    let obj_param = compile_x86_64_object(&low_param).expect("obj param");
    assert_ne!(
        obj_const.code_bytes, obj_param.code_bytes,
        "fail-branch const 17 vs scalar fallback param must emit distinct machine code"
    );

    assert_z3_equiv("fmf_fail_const17", &f_const, &obj_const);
    assert_z3_equiv("fmf_fail_param", &f_param, &obj_param);

    let k = 0x1357_9BDFu32;
    let fallback = 0xCAFE_BABE_1234_5678u64;
    let a = gen_u32_vec(0xA100, 21);
    let b = gen_u32_vec(0xB200, 21);
    let ref_fmf = |n: usize| -> u64 {
        (0..n).fold(17u64, |acc, i| {
            acc.wrapping_add((u64::from(a[i]) ^ u64::from(k)).wrapping_add(u64::from(b[i])))
        })
    };

    for &n in &[0usize, 1, 5, 8, 21] {
        let spec = ExecSpec {
            buf_inputs: vec![u32_bytes(&a), u32_bytes(&b)],
            scalar_args: vec![n as i64, i64::from(k), fallback as i64],
            ..ExecSpec::default()
        };
        let out_const = run_live_elf_exec(
            &format!("fmf_const_n{n}"),
            &compile_x86_64_exec(&low_const, &spec)
                .expect("exec const")
                .elf_bytes,
        );
        let out_param = run_live_elf_exec(
            &format!("fmf_param_n{n}"),
            &compile_x86_64_exec(&low_param, &spec)
                .expect("exec param")
                .elf_bytes,
        );
        let got_const = u64::from_le_bytes(out_const[0..8].try_into().expect("8-byte u64"));
        let got_param = u64::from_le_bytes(out_param[0..8].try_into().expect("8-byte u64"));
        if n == 0 {
            assert_eq!(got_const, 17, "fail-const n=0");
            assert_eq!(got_param, fallback, "fail-param n=0");
            assert_ne!(got_const, got_param);
        } else {
            let exp = ref_fmf(n);
            assert_eq!(got_const, exp, "fmf-const n={n}");
            assert_eq!(got_param, exp, "fmf-param n={n}");
        }
    }
}

#[test]
fn law3_early_exit_iv_and_gamma_chain_counterfactuals() {
    let compile_scan = |tag: &str, src: &str| -> (Function, LoweredFunction, CompiledX86) {
        let rmod = compile_source_via_rustc_mir(tag, src).expect("compile_source_via_rustc_mir");
        let raw_fn = rmod.functions[rmod.entry].clone();
        let (bundle, _elf, assess) =
            compile_and_classify_native_elf(&raw_fn).unwrap_or_else(|e| panic!("{tag}: {e}"));
        let ir = bundle.opt.optimized.func.clone();
        let va = classify_vec_algebra_raw(&ir, None, false).expect("BytePredScan");
        assert!(matches!(va.kind, CanonVecAlgebraKind::BytePredScan(_)));
        assert_eq!(assess.tier, OffloadTier::Avx2OffloadRecommended);
        assert_clean_lowering(tag, &bundle.lowered);
        let CertifiedArtifact::X86Object(obj) = bundle.artifact else {
            panic!("{tag}: expected X86Object");
        };
        (ir, bundle.lowered, obj)
    };

    let (ir_bool, low_bool, obj_bool) = compile_scan("w12e_is_ascii", IS_ASCII_SRC);
    let (ir_iv, low_iv, obj_iv) = compile_scan("w12e_first_non_ascii", FIRST_NON_ASCII_SRC);
    assert_ne!(
        obj_bool.code_bytes, obj_iv.code_bytes,
        "early_exit_needs_iv=false vs true must emit distinct machine code"
    );

    assert_z3_equiv("w12e_is_ascii", &ir_bool, &obj_bool);
    assert_z3_equiv("w12e_first_non_ascii", &ir_iv, &obj_iv);

    for &len in &[0usize, 1, 7, 16, 33, 65] {
        for flip in [false, true] {
            let mut data: Vec<u8> = gen_u8(0xD500 + len as u64, len)
                .into_iter()
                .map(|b| b & 0x7F)
                .collect();
            if flip && len > 0 {
                data[len / 2] = 0x80 | (data[len / 2] & 0x7F);
            }
            let exp_pos = data.iter().position(|&b| b >= 0x80);
            let spec = ExecSpec {
                buf_inputs: vec![data],
                ..ExecSpec::default()
            };
            let out_bool = run_live_elf_exec(
                &format!("is_ascii_l{len}_{flip}"),
                &compile_x86_64_exec(&low_bool, &spec)
                    .expect("exec bool")
                    .elf_bytes,
            );
            assert_eq!(
                out_bool[0] & 1,
                u8::from(exp_pos.is_none()),
                "is_ascii len={len} flip={flip}"
            );

            let out_iv = run_live_elf_exec(
                &format!("first_non_ascii_l{len}_{flip}"),
                &compile_x86_64_exec(&low_iv, &spec)
                    .expect("exec iv")
                    .elf_bytes,
            );
            let tag = u64::from_le_bytes(out_iv[0..8].try_into().expect("rax")) & 1;
            let idx = u64::from_le_bytes(out_iv[8..16].try_into().expect("rdx"));
            match exp_pos {
                None => assert_eq!(tag, 0, "first_non_ascii None len={len}"),
                Some(p) => {
                    assert_eq!(tag, 1, "first_non_ascii Some tag len={len}");
                    assert_eq!(idx, p as u64, "first_non_ascii Some idx len={len}");
                }
            }
        }
    }
}
