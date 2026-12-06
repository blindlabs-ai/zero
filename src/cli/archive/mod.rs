//! Titzer narrow-waist static archive emitter (`zero emit-archive`) and fast
//! developer audit (`zero audit`). Pure safe Rust; zero external `ar`/`ranlib`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::asm::LoweredFunction;
use crate::audit::scanner::{ScannedFn, collect_rust_files, scan_module_items};
use crate::cli::offload_tier::{compile_and_classify_native_elf, module_consts, parse_scanned_fn};
use crate::cli::scorecard::verify_workspace_lean_digests;
use crate::cli::{CertifiedArtifact, CertifiedFunctionBundle, verify_x86_bundle_bytes};
use crate::fe::parse_rust_module;
use crate::ir::util::sha256_hex;
use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, ProofTier};
use crate::opt::ir_util::remap_op_ids;
use crate::tv::rvsdg_bv::encode_function_bv_bounded_with_bounds;
use crate::tv::smt2::{smt_and, smt_not};
use crate::tv::{
    ByteTvReport, SmtBuilder, TvVerdict, allocate_shared_inputs, return_values_equal,
    verify_emitted_kernel_bytes,
};

macro_rules! ensure {
    ($c:expr, $e:expr) => {
        if !($c) {
            return Err($e.into());
        }
    };
}
pub(super) use ensure;

mod ar_codec;
mod wrapper;

pub use super::bin_main::{parse_emit_archive_args, run_audit_summary_cli, run_emit_archive_cli};
pub use ar_codec::{
    VerifiedArMember, VerifiedArchiveSummary, emit_unix_ar_archive, extract_elf64_global_symbols,
    verify_archive_against_manifest, verify_unix_ar_archive,
};
use wrapper::{gen_manifest, gen_wrapper};

/// Configuration for `zero emit-archive`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmitArchiveConfig {
    pub src: PathBuf,
    pub out_dir: PathBuf,
    pub lib_name: String,
    pub verify_tv: bool,
    pub cargo_directives: bool,
    pub fn_filter: Vec<String>,
}

/// Summary for one compiled kernel inside an emitted static archive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmittedKernelMeta {
    pub fn_name: String,
    pub symbol_name: String,
    pub elf_sha256: String,
    pub code_len: usize,
    pub const_pool_len: usize,
    pub direct_insns: usize,
    pub proof_tier: String,
    pub byte_tv_domain: String,
    pub offload_tier: String,
    pub tcb_check_ns: u64,
    pub z3_ms: Option<u64>,
}

/// Result returned by [`emit_archive_bundle`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmitArchiveResult {
    pub archive_path: PathBuf,
    pub wrapper_path: PathBuf,
    pub manifest_path: PathBuf,
    pub archive_sha256: String,
    pub kernels: Vec<EmittedKernelMeta>,
}

pub(super) fn check_ident(s: &str) -> Result<(), String> {
    let ok = !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    ensure!(ok, format!("invalid lib-name `{s}`"));
    Ok(())
}

struct KernelEntry {
    meta: EmittedKernelMeta,
    elf_bytes: Vec<u8>,
    func: Function,
    lowered: LoweredFunction,
    fallback: String,
    consts: String,
}

fn verify_bundle_tv(bundle: &mut CertifiedFunctionBundle) -> Result<ByteTvReport, String> {
    let err = match verify_x86_bundle_bytes(bundle, 15_000) {
        Ok(rep) => return Ok(rep),
        Err(e) if e.contains("exceeded max_unroll") && !bundle.lowered.has_theta => e,
        Err(e) => return Err(e),
    };
    let s = &bundle.opt.optimized.func;
    let t = unroll_const_thetas(s, 128).ok_or(err.clone())?;
    let mut b = SmtBuilder::new();
    let inp = allocate_shared_inputs(&mut b, s).map_err(|e| format!("tv in: {e}"))?;
    let enc = |b: &mut SmtBuilder, f, p| {
        encode_function_bv_bounded_with_bounds(b, f, p, &inp, 128)
            .map_err(|e| format!("tv {p}: {e}"))
    };
    let (so, _, sb) = enc(&mut b, s, "s")?;
    let (to, _, tb) = enc(&mut b, &t, "t")?;
    for p in sb.into_iter().chain(tb) {
        b.assert(&p);
    }
    let mut eqs: Vec<String> = so
        .returns
        .iter()
        .zip(&to.returns)
        .enumerate()
        .filter_map(|(i, (sr, tr))| {
            let ty = s.return_tys.get(i).copied().unwrap_or(ElemTy::I64);
            (!ty.is_mem_token()).then(|| return_values_equal(sr, tr, ty))
        })
        .collect();
    eqs.extend(
        so.final_mems
            .iter()
            .zip(&to.final_mems)
            .map(|(a, c)| format!("(= {a} {c})")),
    );
    b.assert(&smt_not(&smt_and(&eqs)));
    ensure!(
        matches!(
            b.check_sat().map_err(|e| format!("tv sat: {e}"))?,
            TvVerdict::ProvenEquivalent
        ),
        "QF_BV unroll equiv failed"
    );
    let (CertifiedArtifact::X86Object(c) | CertifiedArtifact::X86Exec(c)) = &bundle.artifact else {
        return Err(err);
    };
    let rep = verify_emitted_kernel_bytes(&t, &c.witness, &c.code_bytes, None, 15_000)
        .map_err(|e| format!("Z3 TV: {e}"))?;
    ensure!(
        matches!(rep.verdict, TvVerdict::ProvenEquivalent),
        "Z3 TV failed"
    );
    bundle.proof.trust_boundary.byte_tv_domain = "z3_qf_bv_emitted_bytes_unsat".into();
    Ok(rep)
}

fn const_theta_trip(f: &Function, ins: &[NodeId], body: usize, max: usize) -> Option<usize> {
    let br = f.regions.get(body)?;
    if ins.len() != br.arguments.len() || br.results.len() != 1 + ins.len() {
        return None;
    }
    let Op::Cmp(CmpKind::Lt | CmpKind::Ult, niv, lim) = f.nodes[br.results[0]].op else {
        return None;
    };
    let Op::ConstInt(trip) = f.nodes[lim].op else {
        return None;
    };
    let n = usize::try_from(trip)
        .ok()
        .filter(|&n| (1..=max).contains(&n))?;
    let Op::Add(l, r) = f.nodes[niv].op else {
        return None;
    };
    let is1 = |id: NodeId| matches!(f.nodes[id].op, Op::ConstInt(1));
    let slot = match (&f.nodes[l].op, &f.nodes[r].op) {
        (Op::RegionArg { region, index }, _) if *region == body && is1(r) => *index,
        (_, Op::RegionArg { region, index }) if *region == body && is1(l) => *index,
        _ => return None,
    };
    (matches!(f.nodes[ins[slot]].op, Op::ConstInt(0)) && br.results.get(1 + slot) == Some(&niv))
        .then_some(n)
}

fn unroll_const_thetas(func: &Function, max_trip: usize) -> Option<Function> {
    let mut out = func.clone();
    let r = out.root_region;
    let old_n = std::mem::take(&mut out.regions[r].nodes);
    let old_g = std::mem::take(&mut out.regions[r].proof_guards);
    let (mut sub, mut proj, mut chg) = (BTreeMap::new(), BTreeMap::new(), false);
    let sid = |m: &BTreeMap<NodeId, NodeId>, id| m.get(&id).copied().unwrap_or(id);
    for nid in old_n {
        let mut op = out.nodes[nid].op.clone();
        if let Op::Project { owner, index } = op
            && let Some(&v) = proj.get(&(owner, index))
        {
            sub.insert(nid, v);
            continue;
        }
        let Op::Theta { inputs, body, .. } = op else {
            remap_op_ids(&mut op, |id| sid(&sub, id));
            sub.insert(nid, out.push_node(r, out.nodes[nid].ty, op));
            continue;
        };
        let mut st: Vec<NodeId> = inputs.iter().map(|&id| sid(&sub, id)).collect();
        let trip = const_theta_trip(&out, &st, body, max_trip)?;
        chg = true;
        let b = &func.regions[body];
        for _ in 0..trip {
            let mut im: BTreeMap<NodeId, NodeId> = b.arguments.iter().copied().zip(st).collect();
            let rid = |m: &BTreeMap<NodeId, NodeId>, id| {
                m.get(&id).copied().unwrap_or_else(|| sid(&sub, id))
            };
            for &bid in &b.nodes {
                if matches!(out.nodes[bid].op, Op::Theta { .. } | Op::Gamma { .. }) {
                    return None;
                }
                let mut bop = out.nodes[bid].op.clone();
                remap_op_ids(&mut bop, |id| rid(&im, id));
                im.insert(bid, out.push_node(r, out.nodes[bid].ty, bop));
            }
            for (&o, &g) in &b.proof_guards {
                out.bind_proof_guard(r, rid(&im, o), rid(&im, g));
            }
            st = (0..b.arguments.len())
                .map(|s| rid(&im, b.results[1 + s]))
                .collect();
        }
        for (s, v) in st.into_iter().enumerate() {
            proj.insert((nid, s), v);
        }
    }
    if !chg {
        return None;
    }
    for (o, g) in old_g {
        out.bind_proof_guard(r, sid(&sub, o), sid(&sub, g));
    }
    let res = out.regions[r]
        .results
        .iter()
        .map(|&id| sid(&sub, id))
        .collect();
    out.set_results(r, res);
    out.validate().ok()?;
    Some(out)
}

/// Compiles verified kernels into `lib<name>.a`, `<name>.rs`, and `<name>_manifest.json`.
pub fn emit_archive_bundle(cfg: &EmitArchiveConfig) -> Result<EmitArchiveResult, String> {
    check_ident(&cfg.lib_name)?;
    ensure!(cfg.src.exists(), "missing source");
    verify_workspace_lean_digests(Path::new(env!("CARGO_MANIFEST_DIR")))?;
    let files = collect_rust_files(&cfg.src, &[], true)?;
    ensure!(!files.is_empty(), "no Rust files under src");
    let selected = select_kernels(&files, &cfg.fn_filter)?;
    ensure!(!selected.is_empty(), "no matching kernels to emit");
    let mut entries = Vec::with_capacity(selected.len());
    for (func, fallback, consts) in selected {
        let (mut b, elf, assess) = compile_and_classify_native_elf(&func)?;
        let tv = cfg
            .verify_tv
            .then(|| verify_bundle_tv(&mut b))
            .transpose()?;
        let CertifiedArtifact::X86Object(obj) = b.artifact else {
            return Err("expected X86Object".into());
        };
        let sym = elf.symbols.first().ok_or("missing ELF sym")?.name.clone();
        let tb = &b.proof.trust_boundary;
        // Honest proof-tier label: never stamp `bit-exact-qfbv` unless Z3 QF_BV actually proved UNSAT.
        let proof_tier = match tb.proof_tier {
            ProofTier::BitExactQFBV => {
                if tv.is_some() && tb.byte_tv_domain == "z3_qf_bv_emitted_bytes_unsat" {
                    "bit-exact-qfbv"
                } else {
                    "tcb-verified-only"
                }
            }
            other => other.as_str(),
        };
        entries.push(KernelEntry {
            meta: EmittedKernelMeta {
                fn_name: func.name.clone(),
                symbol_name: sym,
                elf_sha256: sha256_hex(&obj.elf_bytes),
                code_len: obj.witness.layout.code_len,
                const_pool_len: obj.witness.layout.const_pool_len,
                direct_insns: obj.direct_insns,
                proof_tier: proof_tier.into(),
                byte_tv_domain: tb.byte_tv_domain.clone(),
                offload_tier: assess.tier.as_str().into(),
                tcb_check_ns: b.tcb_check_ns,
                z3_ms: tv.map(|r| r.z3_ms),
            },
            elf_bytes: obj.elf_bytes,
            func,
            lowered: b.lowered,
            fallback,
            consts,
        });
    }
    let ms: Vec<_> = entries
        .iter()
        .map(|e| (format!("{}.o", e.meta.symbol_name), &e.elf_bytes[..]))
        .collect();
    let refs: Vec<_> = ms.iter().map(|(n, b)| (n.as_str(), *b)).collect();
    let ar_bytes = emit_unix_ar_archive(&refs)?;
    let sha = verify_unix_ar_archive(&ar_bytes)?.archive_sha256;
    fs::create_dir_all(&cfg.out_dir).map_err(|e| format!("mkdir: {e}"))?;
    let p = |s: &str| cfg.out_dir.join(format!("{}{s}", cfg.lib_name));
    let (ar_p, wr_p, mn_p) = (
        cfg.out_dir.join(format!("lib{}.a", cfg.lib_name)),
        p(".rs"),
        p("_manifest.json"),
    );
    let wr = |p: &Path, d: &[u8]| fs::write(p, d).map_err(|e| format!("write: {e}"));
    wr(&ar_p, &ar_bytes)?;
    wr(&wr_p, gen_wrapper(&cfg.lib_name, &entries)?.as_bytes())?;
    wr(
        &mn_p,
        gen_manifest(cfg, &ar_p, &wr_p, &sha, &entries).as_bytes(),
    )?;
    Ok(EmitArchiveResult {
        archive_path: ar_p,
        wrapper_path: wr_p,
        manifest_path: mn_p,
        archive_sha256: sha,
        kernels: entries.into_iter().map(|e| e.meta).collect(),
    })
}

fn select_kernels(
    files: &[PathBuf],
    filter: &[String],
) -> Result<Vec<(Function, String, String)>, String> {
    let zdoc = |l: &str| {
        l.trim()
            .strip_prefix("///")
            .map(str::trim)
            .is_some_and(|d| d == "@zero" || d.starts_with("@zero ") || d.starts_with("@domain"))
    };
    let has_tag = |ls: &[&str], sf: &ScannedFn| {
        ls[sf.doc_start_line.saturating_sub(1).min(ls.len())..sf.line.min(ls.len())]
            .iter()
            .any(|l| zdoc(l))
    };
    let mut parsed = Vec::with_capacity(files.len());
    let mut any_tag = false;
    for p in files {
        let src = fs::read_to_string(p).map_err(|e| format!("read {}: {e}", p.display()))?;
        let scan = scan_module_items(&src, true);
        let ls: Vec<&str> = src.lines().collect();
        any_tag |= scan.fns.iter().any(|sf| has_tag(&ls, sf));
        parsed.push((src, scan));
    }
    let fset: BTreeSet<&str> = filter.iter().map(String::as_str).collect();
    let (mut matched, mut seen, mut out) = (BTreeSet::new(), BTreeSet::new(), Vec::new());

    for (src, scan) in parsed {
        if scan.fns.is_empty() && filter.is_empty() && !any_tag {
            parse_rust_module(&src).map_err(|e| format!("parse failed: {e}"))?;
            continue;
        }
        let ls: Vec<&str> = src.lines().collect();
        let consts = module_consts(&ls, &scan.fns);
        for sf in &scan.fns {
            if !fset.is_empty() {
                if !fset.contains(sf.short_name.as_str()) && !fset.contains(sf.full_name.as_str()) {
                    continue;
                }
                matched.insert(sf.short_name.clone());
            } else if any_tag && !has_tag(&ls, sf) {
                continue;
            }
            let st = sf.doc_start_line.saturating_sub(1).min(ls.len());
            ensure!(
                seen.insert(sf.short_name.clone()),
                format!("duplicate kernel `{}`", sf.short_name)
            );
            let func = parse_scanned_fn(&src, &ls, &consts, sf, scan.fns.len() > 1)?;
            let fb: String = ls[st..sf.end_line.min(ls.len())]
                .iter()
                .filter(|l| !zdoc(l))
                .flat_map(|l| [*l, "\n"])
                .collect();
            out.push((func, fb, consts.clone()));
        }
    }
    if let Some(req) = filter.iter().find(|req| !matched.contains(req.as_str())) {
        return Err(format!("requested --fn `{req}` not found"));
    }
    Ok(out)
}
