#![forbid(unsafe_code)]

//! Wave `v0.4.16` Lane W4B (`O_W4B`) Multi-Gamma Proven-Bound Byte-Scan Normalization Laws:
//! - Law 1 (Positive Multi-Gamma): 1 proven-bound load `Gamma` + pure sibling predicate
//!   `Gamma`(s) (both 4-class `[a-z0-9_]` NibbleLut shape and 2-value `{0, 1}` shape)
//!   normalize to `Avx2OffloadRecommended` (`VecU8x32`, `spills == 0`, `>= 1` `%ymm`),
//!   pass Z3 `UniversalQFBV` byte-level TV, satisfy idempotence `T(T(x)) == T(x)` with zero
//!   `Op::BitNot(Bool)`, and preserve SplitMix64 counterfactual `orig_eval == opt_eval == ET_EXEC`.
//! - Law 2 (Negative Knockouts): (a) 2 load-bearing `Gamma`s, (b) 1 load `Gamma` + sibling
//!   `Gamma` containing `Op::Store`, and (c) 1 load `Gamma` + sibling `Gamma` containing
//!   `Op::SafetyAssert` (trap) are strictly refused by byte-scan normalization.
//! - Law 3 (Hygiene): `byte_scan_norm.rs < 39,200 B < 40,000 B`, pure 7-bit ASCII, zero
//!   crate/fn hardcoding, and zero `.clamp(`.

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use std::fs;
use std::path::{Path, PathBuf};

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::isle::SelectedClass;
use zero::asm::{CompiledX86, ExecSpec, compile_x86_64_exec};
use zero::cli::CertifiedArtifact;
use zero::cli::offload_tier::{OffloadTier, compile_and_classify_native_elf};
use zero::fe::mir_bridge::compile_source_via_rustc_mir;
use zero::ir::CmpKind::{Eq, Ult};
use zero::ir::ElemTy::{Bool, MemToken, Ptr, U8, U64};
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, ElemTy, Function, NodeId, ObligationKind, Op, RegionId,
    RegionKind, ValueDomain,
};
use zero::monoid::{CanonVecAlgebraKind, classify_vec_algebra_raw};
use zero::opt::prove_and_optimize;
use zero::tv::{TvVerdict, Z3ProofScope, verify_emitted_kernel_bytes};

const Z3_TIMEOUT_MS: u64 = 60_000;
const TEST_LENS: [usize; 10] = [0, 1, 15, 31, 32, 33, 63, 64, 65, 137];

const SNAKE_ASCII_SRC: &str = r#"
pub fn check_snake_ascii(s: &str) -> bool {
    s.chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}
"#;

const BOOL_BYTES_SRC: &str = r#"
pub fn check_bool_bytes(v: &[u8]) -> bool {
    v.iter().cloned().all(|b| b == 0 || b == 1)
}
"#;

fn ci(f: &mut Function, reg: RegionId, ty: ElemTy, val: i64) -> NodeId {
    f.push_node(reg, ty, Op::ConstInt(val))
}

fn pn(f: &mut Function, reg: RegionId, ty: ElemTy, op: Op) -> NodeId {
    f.push_node(reg, ty, op)
}

fn add_u8_buf(f: &mut Function, name: &str, access: BufAccess) -> u8 {
    let id = f.bufs.len() as u8;
    f.add_buf(BufDecl {
        id,
        name: name.to_owned(),
        access,
        elem_ty: U8,
        lanes: 0,
        static_len: None,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: u16::from(id),
    });
    let _ = f.add_param(name, Ptr, ValueDomain::top());
    f.params.last_mut().expect("param").buf = Some(id);
    id
}

fn new_theta(f: &mut Function, p: RegionId, tys: &[ElemTy]) -> (RegionId, Vec<NodeId>) {
    let tb = f.new_region(p, RegionKind::ThetaBody { theta_node: 0 });
    let args = tys.iter().map(|&t| f.add_region_arg(tb, t, None)).collect();
    (tb, args)
}

fn wire_theta(
    f: &mut Function,
    p: RegionId,
    inputs: Vec<NodeId>,
    body: RegionId,
    out_tys: &[ElemTy],
) -> Vec<NodeId> {
    let th = pn(
        f,
        p,
        out_tys[0],
        Op::Theta {
            inputs,
            body,
            output_tys: out_tys.to_vec(),
        },
    );
    f.regions[body].kind = RegionKind::ThetaBody { theta_node: th };
    (0..out_tys.len())
        .map(|i| {
            pn(
                f,
                p,
                out_tys[i],
                Op::Project {
                    owner: th,
                    index: i,
                },
            )
        })
        .collect()
}

fn new_br(f: &mut Function, p: RegionId, idx: usize, tys: &[ElemTy]) -> (RegionId, Vec<NodeId>) {
    let br = f.new_region(
        p,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: idx,
        },
    );
    let args = tys.iter().map(|&t| f.add_region_arg(br, t, None)).collect();
    (br, args)
}

fn wire_gamma(
    f: &mut Function,
    p: RegionId,
    pred: NodeId,
    inputs: Vec<NodeId>,
    branches: Vec<RegionId>,
    out_tys: &[ElemTy],
) -> Vec<NodeId> {
    let g = pn(
        f,
        p,
        out_tys[0],
        Op::Gamma {
            pred,
            inputs,
            branches: branches.clone(),
            output_tys: out_tys.to_vec(),
        },
    );
    for (idx, br) in branches.into_iter().enumerate() {
        f.regions[br].kind = RegionKind::GammaBranch {
            gamma_node: g,
            branch_idx: idx,
        };
    }
    (0..out_tys.len())
        .map(|i| pn(f, p, out_tys[i], Op::Project { owner: g, index: i }))
        .collect()
}

fn emit_guarded_load(
    f: &mut Function,
    reg: RegionId,
    mem: NodeId,
    buf: u8,
    idx: NodeId,
    bound: NodeId,
) -> (NodeId, NodeId) {
    let pred = pn(f, reg, Bool, Op::Cmp(Ult, idx, bound));
    let tys = [MemToken, U64, U64];
    let (b0, b0a) = new_br(f, reg, 0, &tys);
    let z = ci(f, b0, U8, 0);
    f.set_results(b0, vec![z, b0a[0]]);
    let (b1, b1a) = new_br(f, reg, 1, &tys);
    let bc = pn(
        f,
        b1,
        U64,
        Op::BoundsCheck {
            idx: b1a[1],
            len: b1a[2],
        },
    );
    let ld = pn(
        f,
        b1,
        U8,
        Op::Load {
            mem: b1a[0],
            buf,
            idx: bc,
        },
    );
    f.set_results(b1, vec![ld, b1a[0]]);
    let proj = wire_gamma(
        f,
        reg,
        pred,
        vec![mem, idx, bound],
        vec![b0, b1],
        &[U8, MemToken],
    );
    (proj[0], proj[1])
}

fn theta_top_gammas(func: &Function) -> Vec<NodeId> {
    let mut out = Vec::new();
    for n in &func.nodes {
        if let Op::Theta { body, .. } = n.op {
            for &nid in &func.regions[body].nodes {
                if matches!(func.nodes[nid].op, Op::Gamma { .. }) {
                    out.push(nid);
                }
            }
        }
    }
    out
}

fn count_vex_ymm_insns(obj: &CompiledX86) -> usize {
    let start = obj.witness.layout.code_offset;
    let end = start + obj.witness.layout.code_len;
    let code = &obj.witness.bytes[start..end];
    let mut n = 0usize;
    for blk in &obj.witness.blocks {
        let mut off = blk.byte_offset;
        for ins in &blk.instrs {
            let len = usize::from(ins.byte_len);
            let s = &code[off..off + len];
            let is_ymm = match *s.first().unwrap_or(&0) {
                0xC5 if s.len() >= 4 => (s[1] & 0x04) != 0,
                0xC4 if s.len() >= 5 => (s[2] & 0x04) != 0,
                _ => false,
            };
            if is_ymm {
                n += 1;
            }
            off += len;
        }
    }
    n
}

fn eval_bool(func: &Function, input: &[u8]) -> bool {
    let mut bufs = vec![input.iter().map(|&b| i64::from(b)).collect::<Vec<i64>>()];
    let out = func.eval(&[], &mut bufs).expect("IR eval");
    assert_eq!(out.len(), 1, "expected [Bool] IR return");
    (out[0] & 1) != 0
}

fn exec_bool(bundle: &zero::cli::CertifiedFunctionBundle, tag: &str, input: &[u8]) -> bool {
    let exec = compile_x86_64_exec(
        &bundle.lowered,
        &ExecSpec {
            buf_inputs: vec![input.to_vec()],
            ..ExecSpec::default()
        },
    )
    .unwrap_or_else(|e| panic!("{tag}: compile_x86_64_exec: {e}"));
    let out = run_live_elf_exec(tag, &exec.elf_bytes);
    assert_eq!(
        out.len(),
        8,
        "{tag}: expected 8-byte [Bool] RAX stdout, got {}",
        out.len()
    );
    (u64::from_le_bytes(out[0..8].try_into().unwrap()) & 1) != 0
}

fn compile_and_check_multi_gamma(
    tag: &str,
    src: &str,
    pass_pool: &[u8],
    hit_pool: &[u8],
    oracle: fn(&[u8]) -> bool,
) {
    let rmod = compile_source_via_rustc_mir(tag, src).expect("compile_source_via_rustc_mir");
    let raw_fn = rmod.functions[rmod.entry].clone();
    raw_fn.validate().expect("raw MIR IR valid");
    assert!(
        theta_top_gammas(&raw_fn).len() >= 2,
        "{tag}: expected >= 2 top-level Gammas in raw Theta body, got {}",
        theta_top_gammas(&raw_fn).len()
    );

    let opt1 = prove_and_optimize(&raw_fn, ArchProfile::X86_64Avx2)
        .unwrap_or_else(|e| panic!("{tag}: prove_and_optimize #1 failed: {e:?}"));
    assert_eq!(
        theta_top_gammas(&opt1.optimized.func).len(),
        0,
        "{tag}: expected 0 Gammas left in normalized Theta body"
    );
    assert!(
        !opt1
            .optimized
            .func
            .nodes
            .iter()
            .any(|n| n.ty == Bool && matches!(n.op, Op::BitNot(_))),
        "{tag}: Op::BitNot(Bool) is forbidden"
    );
    let opt2 = prove_and_optimize(&opt1.optimized.func, ArchProfile::X86_64Avx2)
        .unwrap_or_else(|e| panic!("{tag}: prove_and_optimize #2 failed: {e:?}"));
    assert_eq!(
        theta_top_gammas(&opt2.optimized.func).len(),
        0,
        "{tag}: expected 0 Gammas after re-optimization"
    );
    let opt3 = prove_and_optimize(&opt2.optimized.func, ArchProfile::X86_64Avx2)
        .unwrap_or_else(|e| panic!("{tag}: prove_and_optimize #3 failed: {e:?}"));
    assert_eq!(
        opt3.optimized.func, opt2.optimized.func,
        "{tag}: optimization pipeline must reach exact fixed point T(T(x)) == T(x)"
    );

    let (bundle, _elf, assess) =
        compile_and_classify_native_elf(&raw_fn).unwrap_or_else(|e| panic!("{tag}: {e}"));
    let ir = &bundle.opt.optimized.func;
    let va = classify_vec_algebra_raw(ir, None, false)
        .unwrap_or_else(|e| panic!("{tag}: classify_vec_algebra_raw: {e:?}"));
    assert!(
        matches!(va.kind, CanonVecAlgebraKind::BytePredScan(_)),
        "{tag}: expected BytePredScan, got {:?}",
        va.kind
    );
    assert_eq!(
        assess.tier,
        OffloadTier::Avx2OffloadRecommended,
        "{tag}: expected Avx2OffloadRecommended, got {:?} ({})",
        assess.tier,
        assess.reason
    );
    let packed = bundle
        .lowered
        .packed_info
        .unwrap_or_else(|| panic!("{tag}: expected packed_info"));
    assert_eq!(packed.class, SelectedClass::VecU8x32, "{tag}: VecU8x32");
    assert_eq!(packed.lanes, 32, "{tag}: lanes=32");
    assert_eq!(bundle.lowered.reg_map.spills, 0, "{tag}: spills == 0");
    assert_eq!(
        bundle.lowered.reg_map.hot_spills, 0,
        "{tag}: hot_spills == 0"
    );

    let CertifiedArtifact::X86Object(obj) = &bundle.artifact else {
        panic!("{tag}: expected X86Object");
    };
    assert!(
        count_vex_ymm_insns(obj) > 0,
        "{tag}: expected >= 1 256-bit VEX %ymm insn"
    );

    let rep = verify_emitted_kernel_bytes(ir, &obj.witness, &obj.code_bytes, None, Z3_TIMEOUT_MS)
        .unwrap_or_else(|e| panic!("{tag}: verify_emitted_kernel_bytes: {e}"));
    assert_eq!(
        rep.verdict,
        TvVerdict::ProvenEquivalent,
        "{tag}: expected ProvenEquivalent, got {:?}",
        rep.verdict
    );
    assert_eq!(
        rep.proof_scope,
        Z3ProofScope::UniversalQFBV,
        "{tag}: expected UniversalQFBV, got {:?}",
        rep.proof_scope
    );

    let mut seed = 0xD1B5_4A32_D192_ED03_u64;
    for &len in &TEST_LENS {
        let mut clean = vec![0u8; len];
        for b in &mut clean {
            let idx = (splitmix64(&mut seed) as usize) % pass_pool.len();
            *b = pass_pool[idx];
        }
        let exp_clean = oracle(&clean);
        assert!(exp_clean, "{tag}: clean oracle must return true");
        let orig_clean = eval_bool(&raw_fn, &clean);
        let opt_clean = eval_bool(ir, &clean);
        assert_eq!(orig_clean, opt_clean, "{tag}: orig != opt len={len}");
        assert_eq!(orig_clean, exp_clean, "{tag}: oracle mismatch len={len}");
        if len > 0 {
            let got_clean = exec_bool(&bundle, tag, &clean);
            assert_eq!(got_clean, exp_clean, "{tag}: ET_EXEC clean len={len}");

            let mut hit = clean;
            let pos = (splitmix64(&mut seed) as usize) % len;
            hit[pos] = hit_pool[(splitmix64(&mut seed) as usize) % hit_pool.len()];
            let exp_hit = oracle(&hit);
            assert!(!exp_hit, "{tag}: hit oracle must return false");
            assert_eq!(eval_bool(&raw_fn, &hit), eval_bool(ir, &hit));
            let got_hit = exec_bool(&bundle, tag, &hit);
            assert_eq!(got_hit, exp_hit, "{tag}: ET_EXEC hit len={len} pos={pos}");
            assert_ne!(
                got_hit, got_clean,
                "{tag}: counterfactual hit vs clean len={len}"
            );
        }
    }
}

#[derive(Clone, Copy)]
enum KnockoutKind {
    TwoLoads,
    SiblingStore,
    SiblingTrap,
}

fn build_knockout_theta(kind: KnockoutKind) -> Function {
    let mut f = Function::new("multi_gamma_knockout");
    let access = match kind {
        KnockoutKind::SiblingStore => BufAccess::MutNoAlias,
        KnockoutKind::TwoLoads | KnockoutKind::SiblingTrap => BufAccess::ReadOnly,
    };
    let buf = add_u8_buf(&mut f, "xs", access);
    f.return_tys = vec![Bool];
    let r = f.root_region;
    let m0 = pn(&mut f, r, MemToken, Op::MemInit);
    let len = pn(&mut f, r, U64, Op::SliceLen(buf));
    let i0 = ci(&mut f, r, U64, 0);
    let t0 = ci(&mut f, r, Bool, 1);

    let tt = [MemToken, U64, Bool];
    let (body, ta) = new_theta(&mut f, r, &tt);
    let (b0, m1) = emit_guarded_load(&mut f, body, ta[0], buf, ta[1], len);
    let in_b = pn(&mut f, body, Bool, Op::Cmp(Ult, ta[1], len));
    let c1 = ci(&mut f, body, U64, 1);
    let next_i = pn(&mut f, body, U64, Op::Add(ta[1], c1));

    let (m_out, g1_bool) = match kind {
        KnockoutKind::TwoLoads => {
            let (b1, m2) = emit_guarded_load(&mut f, body, m1, buf, ta[1], len);
            let same = pn(&mut f, body, Bool, Op::Cmp(Eq, b0, b1));
            (m2, same)
        }
        KnockoutKind::SiblingStore => {
            let tys = [MemToken, U64, U64];
            let (br0, br0a) = new_br(&mut f, body, 0, &tys);
            let f_val = ci(&mut f, br0, Bool, 0);
            f.set_results(br0, vec![f_val, br0a[0]]);
            let (br1, br1a) = new_br(&mut f, body, 1, &tys);
            let z = ci(&mut f, br1, U8, 0);
            let bc = pn(
                &mut f,
                br1,
                U64,
                Op::BoundsCheck {
                    idx: br1a[1],
                    len: br1a[2],
                },
            );
            let st = pn(
                &mut f,
                br1,
                MemToken,
                Op::Store {
                    mem: br1a[0],
                    buf,
                    idx: bc,
                    val: z,
                },
            );
            let t_val = ci(&mut f, br1, Bool, 1);
            f.set_results(br1, vec![t_val, st]);
            let proj = wire_gamma(
                &mut f,
                body,
                in_b,
                vec![m1, ta[1], len],
                vec![br0, br1],
                &[Bool, MemToken],
            );
            (proj[1], proj[0])
        }
        KnockoutKind::SiblingTrap => {
            let c0 = ci(&mut f, body, U8, 0);
            let pred = pn(&mut f, body, Bool, Op::Cmp(Eq, b0, c0));
            let tys = [MemToken];
            let (br0, br0a) = new_br(&mut f, body, 0, &tys);
            let f_cond = ci(&mut f, br0, Bool, 0);
            let sa = pn(
                &mut f,
                br0,
                MemToken,
                Op::SafetyAssert {
                    mem: br0a[0],
                    cond: f_cond,
                    kind: ObligationKind::BufferBounds { buf, k: 0 },
                },
            );
            let f_val = ci(&mut f, br0, Bool, 0);
            f.set_results(br0, vec![f_val, sa]);
            let (br1, br1a) = new_br(&mut f, body, 1, &tys);
            let t_val = ci(&mut f, br1, Bool, 1);
            f.set_results(br1, vec![t_val, br1a[0]]);
            let proj = wire_gamma(
                &mut f,
                body,
                pred,
                vec![m1],
                vec![br0, br1],
                &[Bool, MemToken],
            );
            (proj[1], proj[0])
        }
    };

    let cont = pn(&mut f, body, Bool, Op::BitAnd(in_b, g1_bool));
    let out_ok = pn(
        &mut f,
        body,
        Bool,
        Op::Select {
            cond: in_b,
            t_val: g1_bool,
            f_val: ta[2],
        },
    );
    f.set_results(body, vec![cont, m_out, next_i, out_ok]);
    let th = wire_theta(&mut f, r, vec![m0, i0, t0], body, &tt);
    f.set_results(r, vec![th[2]]);
    f.validate().expect("knockout IR valid");
    f
}

fn contains_op(func: &Function, pred: impl Fn(&Op) -> bool) -> bool {
    func.nodes.iter().any(|n| pred(&n.op))
}

#[test]
fn law1_multi_gamma_4class_and_bool_pairs_avx2_tv_and_idempotence() {
    let mut snake_pass: Vec<u8> = (b'a'..=b'z').chain(b'0'..=b'9').collect();
    snake_pass.push(b'_');
    compile_and_check_multi_gamma(
        "snake_ascii_multi_gamma",
        SNAKE_ASCII_SRC,
        &snake_pass,
        &[b'A', b'-', b' ', 0x00, 0x80],
        |s| {
            s.iter()
                .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        },
    );

    compile_and_check_multi_gamma(
        "bool_bytes_multi_gamma",
        BOOL_BYTES_SRC,
        &[0u8, 1u8],
        &[2u8, 3u8, 0x41, 0xFF],
        |s| s.iter().all(|&b| b == 0 || b == 1),
    );
}

#[test]
fn law2_negative_knockouts_refuse_2_loads_and_impure_siblings() {
    let f_two = build_knockout_theta(KnockoutKind::TwoLoads);
    assert_eq!(theta_top_gammas(&f_two).len(), 2);
    let opt_two = prove_and_optimize(&f_two, ArchProfile::X86_64Avx2).expect("opt two-loads");
    assert!(
        theta_top_gammas(&opt_two.optimized.func).len() >= 2,
        "2 load-bearing Gammas must NOT be collapsed/inlined"
    );
    assert!(
        !matches!(
            classify_vec_algebra_raw(&opt_two.optimized.func, None, false).map(|v| v.kind),
            Ok(CanonVecAlgebraKind::BytePredScan(_))
        ),
        "2 load-bearing Gammas must NOT classify as BytePredScan"
    );

    let f_store = build_knockout_theta(KnockoutKind::SiblingStore);
    assert_eq!(theta_top_gammas(&f_store).len(), 2);
    let opt_store =
        prove_and_optimize(&f_store, ArchProfile::X86_64Avx2).expect("opt sibling-store");
    assert!(
        contains_op(&opt_store.optimized.func, |op| matches!(
            op,
            Op::Store { .. }
        )),
        "sibling Store Gamma must preserve Op::Store and refuse byte-scan normalization"
    );
    assert!(
        !matches!(
            classify_vec_algebra_raw(&opt_store.optimized.func, None, false).map(|v| v.kind),
            Ok(CanonVecAlgebraKind::BytePredScan(_))
        ),
        "sibling Store Gamma must NOT classify as BytePredScan"
    );

    let f_trap = build_knockout_theta(KnockoutKind::SiblingTrap);
    assert_eq!(theta_top_gammas(&f_trap).len(), 2);
    assert!(
        prove_and_optimize(&f_trap, ArchProfile::X86_64Avx2).is_err(),
        "sibling SafetyAssert(false) Gamma must fail closed and refuse normalization"
    );
    assert!(
        compile_and_classify_native_elf(&f_trap).is_err(),
        "sibling SafetyAssert(false) Gamma must NOT offload"
    );
}

#[test]
fn law3_w4b_hygiene_size_and_no_hardcoding() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let norm = root.join("src/opt/struct_soa/byte_scan_norm.rs");
    let norm_bytes = fs::read(&norm).expect("read byte_scan_norm.rs");
    assert!(
        norm_bytes.len() < 39_200,
        "byte_scan_norm.rs must stay < 39,200 B, got {}",
        norm_bytes.len()
    );
    let norm_txt = String::from_utf8(norm_bytes).expect("utf8");
    for banned in [
        "is_snake_case",
        "bytes_are_bool",
        "structmeta",
        "safe_transmute",
        "binfarce",
        "is_symbol_like",
        ".clamp(",
    ] {
        assert!(
            !norm_txt.contains(banned),
            "byte_scan_norm.rs must not contain `{banned}`"
        );
    }

    let mut stack: Vec<PathBuf> = vec![root.join("src")];
    while let Some(dir) = stack.pop() {
        for ent in fs::read_dir(&dir).expect("read_dir").flatten() {
            let p = ent.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|e| e == "rs") {
                let raw = fs::read(&p).expect("read src rs");
                assert!(
                    raw.len() < 40_000,
                    "{} exceeded 40,000 B: {}",
                    p.display(),
                    raw.len()
                );
                assert!(raw.is_ascii(), "{} must stay pure 7-bit ASCII", p.display());
            }
        }
    }
}
