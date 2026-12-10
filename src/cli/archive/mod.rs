//! Titzer narrow-waist static archive emitter (`zero emit-archive`) and fast
//! developer audit (`zero audit`). Pure safe Rust; zero external `ar`/`ranlib`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::mpsc::sync_channel;
use std::thread;
use std::time::Duration;

use crate::asm::LoweredFunction;
use crate::audit::scanner::{ScannedFn, collect_rust_files, scan_module_items};
use crate::cli::offload_tier::{compile_and_classify_native_elf, module_consts, parse_scanned_fn};
use crate::cli::scorecard::verify_workspace_lean_digests;
use crate::cli::{CertifiedArtifact, CertifiedFunctionBundle, verify_x86_bundle_bytes};
use crate::fe::parse_rust_module;
use crate::ir::util::sha256_hex;
use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, ProofTier, RegionKind};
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
pub mod whole_module;
mod wrapper;

pub use super::bin_main::{parse_emit_archive_args, run_audit_summary_cli, run_emit_archive_cli};
pub use ar_codec::{
    VerifiedArMember, VerifiedArchiveSummary, emit_unix_ar_archive, extract_elf64_global_symbols,
    verify_archive_against_manifest, verify_unix_ar_archive,
};
pub use whole_module::{
    ArchiveEmitReport, WholeModuleArchiveConfig, emit_whole_module_archive,
    emit_whole_module_archive_from_ir,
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
    pub whole_module: bool,
    pub calls_eliminated: usize,
    pub alive_slice_verified: bool,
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

pub(super) struct KernelEntry {
    pub(super) meta: EmittedKernelMeta,
    pub(super) elf_bytes: Vec<u8>,
    pub(super) func: Function,
    pub(super) lowered: LoweredFunction,
    pub(super) fallback: String,
    pub(super) helper_fallbacks: Vec<String>,
    pub(super) consts: String,
}

pub(crate) const ARCHIVE_TV_TIMEOUT_MS: u64 = 20_000;
const ARCHIVE_TV_U32_TIMEOUT_MS: u32 = 20_000;
pub(crate) const ARCHIVE_TV_WALL_MS: u64 = 30_000;
const MAX_ORPHANED_TV_WORKERS: usize = 4;
static ORPHANED_TV_WORKERS: AtomicUsize = AtomicUsize::new(0);

struct TvWorkerSlot(Arc<AtomicU8>);

impl Drop for TvWorkerSlot {
    fn drop(&mut self) {
        if self
            .0
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            == Err(2)
        {
            ORPHANED_TV_WORKERS.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// Runs a Z3 TV job bounded by [`ARCHIVE_TV_WALL_MS`], capping orphaned timed-out workers.
pub(crate) fn run_tv_bounded_wall<T: Send + 'static>(
    job: impl FnOnce() -> Result<T, String> + Send + 'static,
) -> Result<T, String> {
    if ORPHANED_TV_WORKERS.load(Ordering::Acquire) >= MAX_ORPHANED_TV_WORKERS {
        return Err(format!(
            "TV wall worker budget saturated ({MAX_ORPHANED_TV_WORKERS} orphaned workers)"
        ));
    }
    let state = Arc::new(AtomicU8::new(0));
    let worker_state = Arc::clone(&state);
    let (tx, rx) = sync_channel(1);
    thread::spawn(move || {
        let _guard = TvWorkerSlot(worker_state);
        let _ = tx.send(job());
    });
    match rx.recv_timeout(Duration::from_millis(ARCHIVE_TV_WALL_MS)) {
        Ok(res) => res,
        Err(_) => {
            ORPHANED_TV_WORKERS.fetch_add(1, Ordering::AcqRel);
            if state
                .compare_exchange(0, 2, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                Err(format!(
                    "Z3 byte-level TV wall budget exceeded ({ARCHIVE_TV_WALL_MS}ms)"
                ))
            } else {
                ORPHANED_TV_WORKERS.fetch_sub(1, Ordering::AcqRel);
                rx.try_recv().unwrap_or_else(|_| {
                    Err(format!(
                        "Z3 byte-level TV wall budget exceeded ({ARCHIVE_TV_WALL_MS}ms)"
                    ))
                })
            }
        }
    }
}

/// Verifies `bundle` via bounded whole-function byte-level TV (`ARCHIVE_TV_WALL_MS` wall cap).
pub(crate) fn verify_x86_bundle_tv_bounded(
    bundle: &mut CertifiedFunctionBundle,
) -> Result<ByteTvReport, String> {
    let mut work = bundle.clone();
    let (updated, rep) = run_tv_bounded_wall(move || {
        verify_x86_bundle_bytes(&mut work, ARCHIVE_TV_TIMEOUT_MS).map(|rep| (work, rep))
    })?;
    *bundle = updated;
    Ok(rep)
}

fn verify_bundle_tv(bundle: &mut CertifiedFunctionBundle) -> Result<ByteTvReport, String> {
    let err = match verify_x86_bundle_tv_bounded(bundle) {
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
            b.check_sat_with_timeout(ARCHIVE_TV_U32_TIMEOUT_MS)
                .map_err(|e| format!("tv sat: {e}"))?,
            TvVerdict::ProvenEquivalent
        ),
        "QF_BV unroll equiv failed"
    );
    let (CertifiedArtifact::X86Object(c) | CertifiedArtifact::X86Exec(c)) = &bundle.artifact else {
        return Err(err);
    };
    let rep =
        verify_emitted_kernel_bytes(&t, &c.witness, &c.code_bytes, None, ARCHIVE_TV_TIMEOUT_MS)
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

pub(super) fn compile_kernel_entry(
    func: Function,
    fallback: String,
    consts: String,
    verify_tv: bool,
    whole_module: bool,
    calls_eliminated: usize,
    alive_slice_verified: bool,
) -> Result<KernelEntry, String> {
    let (mut b, elf, assess) = compile_and_classify_native_elf(&func)?;
    let tv = verify_tv.then(|| verify_bundle_tv(&mut b)).transpose()?;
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
    Ok(KernelEntry {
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
            whole_module,
            calls_eliminated,
            alive_slice_verified,
        },
        elf_bytes: obj.elf_bytes,
        func,
        lowered: b.lowered,
        fallback,
        helper_fallbacks: Vec::new(),
        consts,
    })
}

pub(super) fn prune_unscheduled_nodes(func: &mut Function) {
    let mut live = vec![false; func.nodes.len()];
    for r in &func.regions {
        for &id in r.arguments.iter().chain(&r.nodes) {
            if let Some(s) = live.get_mut(id) {
                *s = true;
            }
        }
    }
    if live.iter().all(|&b| b) {
        return;
    }
    let mut map = vec![None; func.nodes.len()];
    let mut new_nodes = Vec::with_capacity(func.nodes.len());
    for (old, node) in func.nodes.iter().enumerate() {
        if live[old] {
            let nid = new_nodes.len();
            map[old] = Some(nid);
            let mut cloned = node.clone();
            cloned.id = nid;
            new_nodes.push(cloned);
        }
    }
    let remap = |id: usize| map.get(id).copied().flatten().unwrap_or(id);
    for n in &mut new_nodes {
        let _ = remap_op_ids(&mut n.op, remap);
    }
    for r in &mut func.regions {
        match &mut r.kind {
            RegionKind::GammaBranch { gamma_node, .. } => *gamma_node = remap(*gamma_node),
            RegionKind::ThetaBody { theta_node } => *theta_node = remap(*theta_node),
            RegionKind::Root => {}
        }
        for id in r
            .arguments
            .iter_mut()
            .chain(&mut r.nodes)
            .chain(&mut r.results)
        {
            *id = remap(*id);
        }
        if !r.proof_guards.is_empty() {
            r.proof_guards = std::mem::take(&mut r.proof_guards)
                .into_iter()
                .filter_map(|(k, v)| Some((map.get(k).copied()??, map.get(v).copied()??)))
                .collect();
        }
    }
    func.nodes = new_nodes;
}

pub(super) fn build_verified_ar_bytes(
    entries: &[KernelEntry],
) -> Result<(Vec<u8>, String), String> {
    let ms: Vec<_> = entries
        .iter()
        .map(|e| (format!("{}.o", e.meta.symbol_name), &e.elf_bytes[..]))
        .collect();
    let refs: Vec<_> = ms.iter().map(|(n, b)| (n.as_str(), *b)).collect();
    let ar_bytes = emit_unix_ar_archive(&refs)?;
    let sha = verify_unix_ar_archive(&ar_bytes)?.archive_sha256;
    Ok((ar_bytes, sha))
}

pub(super) fn write_archive_outputs(
    cfg: &EmitArchiveConfig,
    ar_bytes: &[u8],
    sha: String,
    entries: Vec<KernelEntry>,
) -> Result<EmitArchiveResult, String> {
    fs::create_dir_all(&cfg.out_dir).map_err(|e| format!("mkdir: {e}"))?;
    let p = |s: &str| cfg.out_dir.join(format!("{}{s}", cfg.lib_name));
    let (ar_p, wr_p, mn_p) = (
        cfg.out_dir.join(format!("lib{}.a", cfg.lib_name)),
        p(".rs"),
        p("_manifest.json"),
    );
    let wr = |p: &Path, d: &[u8]| fs::write(p, d).map_err(|e| format!("write: {e}"));
    wr(&ar_p, ar_bytes)?;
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

/// Compiles verified kernels into `lib<name>.a`, `<name>.rs`, and `<name>_manifest.json`.
pub fn emit_archive_bundle(cfg: &EmitArchiveConfig) -> Result<EmitArchiveResult, String> {
    check_ident(&cfg.lib_name)?;
    ensure!(cfg.src.exists(), "missing source");
    verify_workspace_lean_digests(Path::new(env!("CARGO_MANIFEST_DIR")))?;
    let files = collect_rust_files(&cfg.src, &[], true)?;
    ensure!(!files.is_empty(), "no Rust files under src");
    let (selected, helpers) = select_kernels(&files, &cfg.fn_filter)?;
    ensure!(!selected.is_empty(), "no matching kernels to emit");
    let mut entries = Vec::with_capacity(selected.len());
    for (idx, (func, fallback, consts)) in selected.into_iter().enumerate() {
        let mut entry =
            compile_kernel_entry(func, fallback, consts, cfg.verify_tv, false, 0, false)?;
        if idx == 0 {
            entry.helper_fallbacks = helpers.clone();
        }
        entries.push(entry);
    }
    let (ar_bytes, sha) = build_verified_ar_bytes(&entries)?;
    write_archive_outputs(cfg, &ar_bytes, sha, entries)
}

pub(super) struct ScannedFnItem {
    pub(super) sf: ScannedFn,
    pub(super) fb: String,
    pub(super) tagged: bool,
    pub(super) selected: bool,
}

pub(super) struct ScannedSourceFile {
    pub(super) src: String,
    pub(super) consts: String,
    pub(super) items: Vec<ScannedFnItem>,
}

pub(super) fn is_zdoc(line: &str) -> bool {
    line.trim()
        .strip_prefix("///")
        .map(str::trim)
        .is_some_and(|d| d == "@zero" || d.starts_with("@zero ") || d.starts_with("@domain"))
}

pub(super) fn scan_filtered_sources(
    files: &[PathBuf],
    filter: &[String],
) -> Result<(Vec<ScannedSourceFile>, Vec<String>, bool), String> {
    let has_tag = |ls: &[&str], sf: &ScannedFn| {
        ls[sf.doc_start_line.saturating_sub(1).min(ls.len())..sf.line.min(ls.len())]
            .iter()
            .any(|l| is_zdoc(l))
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
    let (mut matched, mut seen, mut out, mut candidates) = (
        BTreeSet::new(),
        BTreeSet::new(),
        Vec::with_capacity(parsed.len()),
        Vec::new(),
    );
    let mut needed_src = String::new();

    for (src, scan) in parsed {
        let ls: Vec<&str> = src.lines().collect();
        let consts = module_consts(&ls, &scan.fns);
        needed_src.push_str(&consts);
        let mut items = Vec::with_capacity(scan.fns.len());
        for sf in scan.fns {
            let st = sf.doc_start_line.saturating_sub(1).min(ls.len());
            let fb: String = ls[st..sf.end_line.min(ls.len())]
                .iter()
                .filter(|l| !is_zdoc(l))
                .flat_map(|l| [*l, "\n"])
                .collect();
            let tagged = has_tag(&ls, &sf);
            let selected = if !fset.is_empty() {
                (fset.contains(sf.short_name.as_str()) || fset.contains(sf.full_name.as_str())) && {
                    matched.insert(sf.short_name.clone());
                    true
                }
            } else {
                !any_tag || tagged
            };
            if selected {
                ensure!(
                    seen.insert(sf.short_name.clone()),
                    format!("duplicate kernel `{}`", sf.short_name)
                );
                needed_src.push_str(&fb);
            } else if sf.short_name != "main" && !fb.contains("println!") {
                candidates.push((sf.short_name.clone(), fb.clone()));
            }
            items.push(ScannedFnItem {
                sf,
                fb,
                tagged,
                selected,
            });
        }
        out.push(ScannedSourceFile { src, consts, items });
    }
    if let Some(req) = filter.iter().find(|req| !matched.contains(req.as_str())) {
        return Err(format!("requested --fn `{req}` not found"));
    }
    let mut helpers = Vec::new();
    let mut used = vec![false; candidates.len()];
    loop {
        let mut added = false;
        for (i, (name, fb)) in candidates.iter().enumerate() {
            if !used[i] && needed_src.contains(name.as_str()) {
                used[i] = true;
                needed_src.push_str(fb);
                helpers.push(fb.clone());
                added = true;
            }
        }
        if !added {
            break;
        }
    }
    Ok((out, helpers, any_tag))
}

fn select_kernels(
    files: &[PathBuf],
    filter: &[String],
) -> Result<(Vec<(Function, String, String)>, Vec<String>), String> {
    let (scanned, helpers, any_tag) = scan_filtered_sources(files, filter)?;
    let mut out = Vec::new();
    for file in scanned {
        if file.items.is_empty() && filter.is_empty() && !any_tag {
            parse_rust_module(&file.src).map_err(|e| format!("parse failed: {e}"))?;
            continue;
        }
        let ls: Vec<&str> = file.src.lines().collect();
        let multi = file.items.len() > 1;
        for item in file.items {
            if !item.selected {
                continue;
            }
            let func = parse_scanned_fn(&file.src, &ls, &file.consts, &item.sf, multi)?;
            out.push((func, item.fb, file.consts.clone()));
        }
    }
    Ok((out, helpers))
}
