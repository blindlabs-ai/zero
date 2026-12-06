//! Full-denominator Real-Rust Corpus Funnel (`--corpus-funnel <dir>`) and
//! monotonic stage accounting (`N_total >= N_fe >= N_tcb >= N_exec >= N_loops >= N_monoid_hit`)
//! with top-5 Zipfian rejection histogram.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

use crate::asm::{CompiledX86, LoweredFunction, select_function};
use crate::audit::catalyze::tiers::{
    CrateMirMap, MirIndex, build_crate_mir_map_verbose, lower_with_tiers,
};
use crate::audit::scanner::{ScannedFn, load_crate_sources, scan_module_items};
use crate::fe::{diagnose_fe_function, diagnose_fe_source};
use crate::ir::host_effect::{EffectClass, classify_rvsdg_op};
use crate::ir::{ArchProfile, Function, Op, RegionId, RvsdgModule};
use crate::opt::fixpoint::audit_fast::prove_audit_fast;
use crate::opt::monoid_vec::diagnose_monoid_eligibility;
use crate::opt::{VerifiedOptResult, prove_and_optimize};
use crate::tcb::verify_all;

use crate::cli::bench_h2h::H2hFormat;
use crate::cli::scorecard::types::{
    CorpusFunnelReport, CorpusTriRegimeCounts, FunnelStageCounts, RejectionBucket,
};

const COMPACT_NODES: usize = 160;
const COMPACT_REGIONS: usize = 20;

pub(crate) fn build_mir_lookup_verbose(sources: &[(String, String)], verbose: bool) -> CrateMirMap {
    build_crate_mir_map_verbose(sources, verbose)
}

pub(crate) fn build_mir_lookup(sources: &[(String, String)]) -> CrateMirMap {
    build_crate_mir_map_verbose(sources, false)
}

pub(crate) fn lower_fn_for_funnel(
    fn_src: &str,
    f: &ScannedFn,
    canon_file: &Path,
    masked_lines: &[&str],
    mir: Option<&MirIndex>,
) -> Option<Function> {
    let mir_fn = mir.and_then(|idx| idx.lookup_masked(canon_file, masked_lines, f));
    lower_with_tiers(fn_src, mir_fn).map(|(func, _)| func)
}

pub(crate) fn verify_tcb_bundle_for_corpus(
    func: &Function,
    force_full_opt: bool,
) -> Result<(VerifiedOptResult, LoweredFunction, CompiledX86), &'static str> {
    let arch = ArchProfile::X86_64Avx2;
    let opt = if !force_full_opt
        && (func.nodes.len() > COMPACT_NODES || func.regions.len() > COMPACT_REGIONS)
    {
        prove_audit_fast(func, arch)
    } else {
        prove_and_optimize(func, arch)
    }
    .map_err(|_| "opt_rejected")?;
    if opt.reg_map.hot_spills > 0 {
        return Err("register_hot_spill");
    }
    let lowered = select_function(
        &opt.optimized.func,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        arch,
    )
    .map_err(|_| "asm_select_rejected")?;
    let compiled = crate::asm::compile_x86_64_object(&lowered).map_err(|_| "asm_emit_rejected")?;
    let in_mod = RvsdgModule::single(func.clone());
    let opt_mod = RvsdgModule::single(opt.optimized.func.clone());
    verify_all(
        &in_mod,
        &opt_mod,
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &compiled.witness,
    )
    .map_err(|_| "tcb_verify_rejected")?;
    Ok((opt, lowered, compiled))
}

fn verify_tcb_for_funnel(func: &Function) -> Result<(), &'static str> {
    verify_tcb_bundle_for_corpus(func, false).map(|_| ())
}

pub(crate) fn bump_rejection(hist: &mut BTreeMap<String, usize>, reason: &str) {
    *hist.entry(reason.to_owned()).or_insert(0) += 1;
}

fn region_subtree_has_impure_effect(func: &Function, rid: RegionId) -> bool {
    let Some(region) = func.regions.get(rid) else {
        return false;
    };
    for &nid in &region.nodes {
        let Some(node) = func.nodes.get(nid) else {
            continue;
        };
        if classify_rvsdg_op(&node.op) != EffectClass::NativePure {
            return true;
        }
        match &node.op {
            Op::Gamma { branches, .. } => {
                if branches
                    .iter()
                    .any(|&br| region_subtree_has_impure_effect(func, br))
                {
                    return true;
                }
            }
            Op::Theta { body, .. } => {
                if region_subtree_has_impure_effect(func, *body) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn record_tri_regime_function(func: &Function, tri: &mut CorpusTriRegimeCounts) -> bool {
    let mut has_theta = false;
    let mut all_theta_bodies_pure = true;
    for node in &func.nodes {
        match classify_rvsdg_op(&node.op) {
            EffectClass::NativePure => {}
            EffectClass::UnloweredPure => tri.unlowered_pure_nodes += 1,
            EffectClass::CapabilityCall => tri.capability_call_nodes += 1,
            EffectClass::UnsafeObligation => tri.unsafe_obligation_nodes += 1,
        }
        if let Op::Theta { body, .. } = &node.op {
            has_theta = true;
            if region_subtree_has_impure_effect(func, *body) {
                all_theta_bodies_pure = false;
            }
        }
    }
    if has_theta {
        if all_theta_bodies_pure {
            tri.n_pure_theta_body_loops += 1;
        } else {
            tri.n_impure_theta_body_loops += 1;
        }
    }
    has_theta
}

/// Computes the full monotonic corpus funnel and top-5 Zipfian rejection histogram for `dir`.
pub fn compute_corpus_funnel(dir: &Path) -> Result<CorpusFunnelReport, String> {
    let t0 = Instant::now();
    let sources = load_crate_sources(dir, &[], true)?;
    let mir_map = build_mir_lookup(&sources);
    let mut counts = FunnelStageCounts::default();
    let mut tri_regime = CorpusTriRegimeCounts::default();
    let mut hist: BTreeMap<String, usize> = BTreeMap::new();

    for (file, src) in &sources {
        let (canon, mir, masked) = mir_map.file_context(file, src);
        let masked_lines: Vec<&str> = masked.lines().collect();
        let lines: Vec<&str> = src.lines().collect();
        let scan = scan_module_items(src, true);
        for f in scan.fns {
            counts.n_total += 1;
            let start = f.doc_start_line.saturating_sub(1).min(lines.len());
            let end = f.end_line.min(lines.len());
            let fn_src = if start < end {
                lines[start..end].join("\n")
            } else {
                String::new()
            };
            let Some(func) = lower_fn_for_funnel(&fn_src, &f, &canon, &masked_lines, mir) else {
                let reason = diagnose_fe_source(&fn_src)
                    .into_iter()
                    .next()
                    .map_or("parse_or_syntax_error", |d| d.reason.as_str());
                bump_rejection(&mut hist, reason);
                continue;
            };
            counts.n_fe += 1;

            let has_theta = record_tri_regime_function(&func, &mut tri_regime);
            if has_theta {
                counts.n_fe_loops += 1;
            }

            if let Err(reason) = verify_tcb_for_funnel(&func) {
                bump_rejection(&mut hist, reason);
                continue;
            }
            counts.n_tcb += 1;

            let has_host_fx = func
                .nodes
                .iter()
                .any(|n| classify_rvsdg_op(&n.op) != EffectClass::NativePure);
            if has_host_fx {
                bump_rejection(&mut hist, diagnose_fe_function(&func).reason.as_str());
                continue;
            }
            counts.n_exec += 1;

            if !has_theta {
                bump_rejection(&mut hist, "scalar_no_theta_loop");
                continue;
            }
            counts.n_loops += 1;

            match diagnose_monoid_eligibility(&func) {
                Ok(_) => counts.n_monoid_hit += 1,
                Err(why) => bump_rejection(&mut hist, why.as_str()),
            }
        }
    }

    let mut ranked: Vec<RejectionBucket> = hist
        .into_iter()
        .map(|(reason, count)| RejectionBucket { reason, count })
        .collect();
    ranked.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.reason.cmp(&b.reason)));
    let total_rejections: usize = ranked.iter().map(|b| b.count).sum();
    ranked.truncate(5);

    let monoid_hit_rate = if counts.n_loops > 0 {
        (counts.n_monoid_hit as f64) / (counts.n_loops as f64)
    } else {
        0.0
    };

    Ok(CorpusFunnelReport {
        source_dir: dir.display().to_string(),
        counts,
        tri_regime,
        monoid_hit_rate,
        top_rejections: ranked,
        total_rejections,
        elapsed_ms: t0.elapsed().as_millis() as u64,
    })
}

/// Formats a [`CorpusFunnelReport`] in `Text`, `Md`, or `Json`.
#[must_use]
pub fn format_corpus_funnel(rep: &CorpusFunnelReport, format: H2hFormat) -> String {
    let tr = &rep.tri_regime;
    match format {
        H2hFormat::Json => {
            let mut s = format!(
                "{{\"source_dir\":\"{}\",\"n_total\":{},\"n_fe\":{},\"n_tcb\":{},\"n_exec\":{},\"n_loops\":{},\"n_fe_loops\":{},\"n_monoid_hit\":{},\"monoid_hit_rate\":{:.6},\"unlowered_pure_nodes\":{},\"capability_call_nodes\":{},\"unsafe_obligation_nodes\":{},\"n_pure_theta_body_loops\":{},\"n_impure_theta_body_loops\":{},\"monotonic\":{},\"total_rejections\":{},\"elapsed_ms\":{},\"top_rejections\":[",
                rep.source_dir.replace('\\', "\\\\").replace('"', "\\\""),
                rep.counts.n_total,
                rep.counts.n_fe,
                rep.counts.n_tcb,
                rep.counts.n_exec,
                rep.counts.n_loops,
                rep.counts.n_fe_loops,
                rep.counts.n_monoid_hit,
                rep.monoid_hit_rate,
                tr.unlowered_pure_nodes,
                tr.capability_call_nodes,
                tr.unsafe_obligation_nodes,
                tr.n_pure_theta_body_loops,
                tr.n_impure_theta_body_loops,
                rep.counts.is_monotonic(),
                rep.total_rejections,
                rep.elapsed_ms,
            );
            for (idx, b) in rep.top_rejections.iter().enumerate() {
                if idx > 0 {
                    s.push(',');
                }
                let _ = write!(s, "{{\"reason\":\"{}\",\"count\":{}}}", b.reason, b.count);
            }
            s.push_str("]}");
            s
        }
        H2hFormat::Md => {
            let mut s = String::new();
            let _ = writeln!(s, "# Real-Rust Corpus Funnel ({})\n", rep.source_dir);
            let _ = writeln!(s, "| Stage | Count | Description |");
            let _ = writeln!(s, "| --- | ---: | --- |");
            let _ = writeln!(
                s,
                "| N_total | {} | Total functions scanned |",
                rep.counts.n_total
            );
            let _ = writeln!(
                s,
                "| N_fe | {} | Lowered to valid RVSDG by zero-fe |",
                rep.counts.n_fe
            );
            let _ = writeln!(
                s,
                "| N_tcb | {} | Certified by zero-opt/zero-asm/zero-tcb |",
                rep.counts.n_tcb
            );
            let _ = writeln!(
                s,
                "| N_exec | {} | Pure native_elf (0 HostEffect) |",
                rep.counts.n_exec
            );
            let _ = writeln!(
                s,
                "| N_loops | {} | Pure native_elf with Op::Theta loop (all FE loops={}) |",
                rep.counts.n_loops, rep.counts.n_fe_loops
            );
            let _ = writeln!(
                s,
                "| N_monoid_hit | {} | MonoidLoopPlan hits (rate={:.4}) |",
                rep.counts.n_monoid_hit, rep.monoid_hit_rate
            );
            let _ = writeln!(
                s,
                "\nMonotonic: `{}` | Elapsed: {} ms\n",
                rep.counts.is_monotonic(),
                rep.elapsed_ms
            );
            let _ = writeln!(s, "## Tri-Regime Effect & Theta-Loop Breakdown\n");
            let _ = writeln!(s, "| Metric | Count |");
            let _ = writeln!(s, "| --- | ---: |");
            let _ = writeln!(
                s,
                "| `unlowered_pure_nodes` | {} |",
                tr.unlowered_pure_nodes
            );
            let _ = writeln!(
                s,
                "| `capability_call_nodes` | {} |",
                tr.capability_call_nodes
            );
            let _ = writeln!(
                s,
                "| `unsafe_obligation_nodes` | {} |",
                tr.unsafe_obligation_nodes
            );
            let _ = writeln!(
                s,
                "| `n_pure_theta_body_loops` | {} |",
                tr.n_pure_theta_body_loops
            );
            let _ = writeln!(
                s,
                "| `n_impure_theta_body_loops` | {} |\n",
                tr.n_impure_theta_body_loops
            );
            let _ = writeln!(s, "## Top-5 Zipfian Rejection Histogram\n");
            let _ = writeln!(s, "| Rank | Reason | Count |");
            let _ = writeln!(s, "| ---: | --- | ---: |");
            for (i, b) in rep.top_rejections.iter().enumerate() {
                let _ = writeln!(s, "| {} | `{}` | {} |", i + 1, b.reason, b.count);
            }
            s
        }
        H2hFormat::Text => {
            let mut s = format!(
                "[CORPUS-FUNNEL] dir={} N_total={} >= N_fe={} >= N_tcb={} >= N_exec={} >= N_loops={} >= N_monoid_hit={} (fe_loops={} pure_theta_body_loops={} impure_theta_body_loops={} unlowered_pure_nodes={} capability_call_nodes={} unsafe_obligation_nodes={} monoid_hit_rate={:.4} monotonic={} elapsed_ms={})\n",
                rep.source_dir,
                rep.counts.n_total,
                rep.counts.n_fe,
                rep.counts.n_tcb,
                rep.counts.n_exec,
                rep.counts.n_loops,
                rep.counts.n_monoid_hit,
                rep.counts.n_fe_loops,
                tr.n_pure_theta_body_loops,
                tr.n_impure_theta_body_loops,
                tr.unlowered_pure_nodes,
                tr.capability_call_nodes,
                tr.unsafe_obligation_nodes,
                rep.monoid_hit_rate,
                rep.counts.is_monotonic(),
                rep.elapsed_ms,
            );
            for (i, b) in rep.top_rejections.iter().enumerate() {
                let _ = writeln!(s, "  top_rejection[{}]: {} = {}", i + 1, b.reason, b.count);
            }
            s
        }
    }
}
