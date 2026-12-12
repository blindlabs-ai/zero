//! Interprocedural pure-DAG SCC region inlining (`v0.4.8` Cone `V48-1`).

pub mod ops;
pub mod types;

pub use ops::elig::check_callee_eligibility;
pub use types::{CalleeEligibility, InlineBudget, InlineWitness, InlineWitnessStep};

use crate::ir::closed_loop::compute_bottom_up_scc_order;
use crate::ir::{DangerSignal, RvsdgModule};

use ops::elig::{TagIndex, collect_eligible_sites};
use ops::splice::apply_sites_to_caller;
use ops::witness::{FuncTrack, record_caller_rewrites};

/// Inlines acyclic pure-DAG `HostEffect` callees bottom-up across non-recursive SCCs.
pub fn inline_pure_dag(
    mod_ir: &mut RvsdgModule,
    entry: usize,
    budget: InlineBudget,
) -> Result<InlineWitness, DangerSignal> {
    mod_ir.validate()?;
    if entry >= mod_ir.functions.len() {
        return Err(DangerSignal::MalformedBinary {
            detail: format!("inline_pure_dag entry {entry} out of range"),
        });
    }
    let mut witness = InlineWitness::default();
    if budget.max_depth == 0 || mod_ir.functions.len() <= 1 {
        return Ok(witness);
    }

    let sccs = compute_bottom_up_scc_order(mod_ir);
    let tags = TagIndex::build(mod_ir);
    let n = mod_ir.functions.len();
    let mut is_recursive = vec![false; n];
    for scc in &sccs {
        if scc.is_recursive {
            for &fid in &scc.func_ids {
                is_recursive[fid] = true;
            }
        }
    }

    let mut tracks: Vec<FuncTrack> = mod_ir.functions.iter().map(FuncTrack::from_orig).collect();
    let mut eligs: Vec<CalleeEligibility> = mod_ir
        .functions
        .iter()
        .enumerate()
        .map(|(fid, f)| check_callee_eligibility(f, is_recursive[fid], 0, &budget))
        .collect();

    for scc in &sccs {
        if scc.is_recursive {
            continue;
        }
        for &fid in &scc.func_ids {
            let sites = collect_eligible_sites(
                fid,
                &mod_ir.functions[fid],
                &mod_ir.functions,
                &eligs,
                &tags,
                &budget,
            );
            if !sites.is_empty() {
                let funcs_snapshot = mod_ir.functions.clone();
                let rew = apply_sites_to_caller(
                    &mut mod_ir.functions[fid],
                    &funcs_snapshot,
                    sites,
                    &eligs,
                    &budget,
                    witness.nodes_added,
                )?;
                if !rew.sited_outcomes.is_empty() {
                    record_caller_rewrites(fid, entry, rew, &mut tracks, &mut witness)?;
                }
            }
            eligs[fid] =
                check_callee_eligibility(&mod_ir.functions[fid], false, tracks[fid].depth, &budget);
        }
    }

    mod_ir.validate()?;
    Ok(witness)
}
