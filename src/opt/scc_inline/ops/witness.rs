use crate::ir::closed_loop::function_structural_hash;
use crate::ir::{AxiomId, DangerSignal, Function, NodeId, RewriteStep, SideCondition};

use super::super::types::{InlineWitness, InlineWitnessStep, SplicedSiteRecord};
use super::splice::CallerRewriteResult;

#[derive(Clone)]
pub(crate) struct FuncTrack {
    pub orig_hash: u64,
    pub orig_to_cur: Vec<NodeId>,
    pub orig_arg_count: u8,
    pub orig_buf_count: u8,
    pub depth: usize,
    pub nested_records: Vec<SplicedSiteRecord>,
}

impl FuncTrack {
    pub fn from_orig(f: &Function) -> Self {
        Self {
            orig_hash: function_structural_hash(f),
            orig_to_cur: (0..f.nodes.len()).collect(),
            orig_arg_count: u8::try_from(f.params.len()).unwrap_or(u8::MAX),
            orig_buf_count: u8::try_from(f.bufs.len()).unwrap_or(u8::MAX),
            depth: 0,
            nested_records: Vec::new(),
        }
    }
}

fn record_to_side_condition(rec: &SplicedSiteRecord) -> SideCondition {
    SideCondition::PureCalleeSite {
        callee_fid: rec.callee_fid,
        callee_hash: rec.callee_hash,
        arg_count: rec.arg_count,
        buf_count: rec.buf_count,
        mem_in: rec.mem_in,
        mem_out: rec.mem_out,
        target_region: rec.target_region,
        buf_map: rec.buf_map.clone(),
        node_map: rec.node_map.clone(),
    }
}

fn compose_buf_map(sub_bm: &[(u8, u8)], outer_bm: &[(u8, u8)]) -> Vec<(u8, u8)> {
    sub_bm
        .iter()
        .map(|&(sg, sf)| {
            let mapped = outer_bm
                .iter()
                .find(|&&(og, _)| og == sf)
                .map_or(sf, |&(_, of)| of);
            (sg, mapped)
        })
        .collect()
}

pub(crate) fn record_caller_rewrites(
    caller_fid: usize,
    entry: usize,
    rew: CallerRewriteResult,
    tracks: &mut [FuncTrack],
    witness: &mut InlineWitness,
) -> Result<(), DangerSignal> {
    let mut new_nested = Vec::new();
    let mut max_callee_depth = 0usize;

    for (orig_nid, cur_nid) in tracks[caller_fid].orig_to_cur.iter_mut().enumerate() {
        if let Some(Some(repl)) = rew.caller_subst.get(orig_nid) {
            *cur_nid = *repl;
        }
    }
    for old_rec in &mut tracks[caller_fid].nested_records {
        for (_, an) in &mut old_rec.node_map {
            if let Some(Some(repl)) = rew.caller_subst.get(*an) {
                *an = *repl;
            }
        }
        if let Some(Some(repl)) = rew.caller_subst.get(old_rec.mem_in) {
            old_rec.mem_in = *repl;
        }
        if let Some(Some(repl)) = rew.caller_subst.get(old_rec.mem_out) {
            old_rec.mem_out = *repl;
        }
    }

    for (site, out) in rew.sited_outcomes {
        let callee_track = &tracks[site.callee_fid];
        let step_depth = callee_track.depth + 1;
        max_callee_depth = max_callee_depth.max(step_depth);

        let map_node = |id: NodeId| -> Result<NodeId, DangerSignal> {
            out.callee_to_caller
                .get(id)
                .copied()
                .flatten()
                .ok_or_else(|| DangerSignal::MalformedBinary {
                    detail: format!("scc_inline unmapped callee node {id}"),
                })
        };
        let mut primary_node_map = Vec::with_capacity(callee_track.orig_to_cur.len());
        for (orig_gn, &cur_gn) in callee_track.orig_to_cur.iter().enumerate() {
            primary_node_map.push((orig_gn, map_node(cur_gn)?));
        }
        let primary_rec = SplicedSiteRecord {
            callee_fid: site.callee_fid,
            callee_hash: callee_track.orig_hash,
            arg_count: callee_track.orig_arg_count,
            buf_count: callee_track.orig_buf_count,
            mem_in: site.mem_in,
            mem_out: out.mem_out,
            target_region: site.region,
            buf_map: site.buf_map.clone(),
            node_map: primary_node_map.clone(),
        };

        let mut side_conds = vec![record_to_side_condition(&primary_rec)];
        new_nested.push(primary_rec);
        for sub in &callee_track.nested_records {
            let mut sub_node_map = Vec::with_capacity(sub.node_map.len());
            for &(sgn, scn) in &sub.node_map {
                sub_node_map.push((sgn, map_node(scn)?));
            }
            let composed = SplicedSiteRecord {
                callee_fid: sub.callee_fid,
                callee_hash: sub.callee_hash,
                arg_count: sub.arg_count,
                buf_count: sub.buf_count,
                mem_in: map_node(sub.mem_in)?,
                mem_out: map_node(sub.mem_out)?,
                target_region: out
                    .reg_map
                    .get(&sub.target_region)
                    .copied()
                    .unwrap_or(site.region),
                buf_map: compose_buf_map(&sub.buf_map, &site.buf_map),
                node_map: sub_node_map,
            };
            side_conds.push(record_to_side_condition(&composed));
            new_nested.push(composed);
        }

        if caller_fid == entry {
            witness.trace.steps.push(RewriteStep {
                region: site.region,
                before_node: site.call_node,
                after_node: out.ret_node,
                axiom: AxiomId::PureDagInline,
                side_conditions: side_conds,
            });
        }
        witness.steps.push(InlineWitnessStep {
            caller_fid,
            callee_fid: site.callee_fid,
            call_node: site.call_node,
            region: site.region,
            callee_structural_hash: callee_track.orig_hash,
            param_map: site.param_map,
            buf_map: site.buf_map,
            node_map: primary_node_map,
            inlined_ret_nodes: vec![out.ret_node],
            depth: step_depth,
        });
        witness.calls_eliminated += 1;
        witness.max_depth_used = witness.max_depth_used.max(step_depth);
    }

    tracks[caller_fid].depth = tracks[caller_fid].depth.max(max_callee_depth);
    tracks[caller_fid].nested_records.extend(new_nested);
    witness.nodes_added += rew.nodes_added;
    witness.host_effects_dissolved += rew.host_effects_dissolved;
    Ok(())
}
