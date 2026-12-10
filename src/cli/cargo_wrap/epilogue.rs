//! Post-loop `f = E_post o f_int` epilogue factorization and bridge rewriting
//! for `zero cargo`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use crate::asm::LoweredFunction;
use crate::ir::util::reachable_regions_from;
use crate::ir::witness::{RewriteTrace, remap_op_struct};
use crate::ir::{ElemTy, Function, NodeId, Op, RegionId};
use crate::monoid::{TwoBufPostEpilogue, classify_twobuf_reduce_with_fp_flag, find_root_acc_node};
use crate::opt::aegraph::dce_compact;

use super::bridge::{BridgeFnSpec, build_bridge_spec};
use super::discover::{CrateTree, DiscoveredFn};
use super::type_alias::resolve_non_char_ty;

/// Integer core extracted from a function whose scalar epilogue sits outside `Theta`.
#[derive(Clone, Debug)]
pub struct FactoredEpilogue {
    pub f_int: Function,
    pub epilogue: TwoBufPostEpilogue,
}

fn gamma_has_no_side_effects(func: &Function, nid: NodeId, depth: usize) -> bool {
    if depth >= 32 {
        return false;
    }
    let Op::Gamma { branches, .. } = &func.nodes[nid].op else {
        return false;
    };
    branches.iter().all(|&br| {
        func.regions[br]
            .nodes
            .iter()
            .all(|&child| match func.nodes[child].op {
                Op::Gamma { .. } => gamma_has_no_side_effects(func, child, depth + 1),
                Op::Theta { .. }
                | Op::Store { .. }
                | Op::Load { .. }
                | Op::HostEffect { .. }
                | Op::Alloc { .. }
                | Op::Free { .. } => false,
                _ => true,
            })
    })
}

fn strip_pure_post_exit_gammas(func: &mut Function, post_exit_gammas: &[NodeId]) {
    let pure_ids: Vec<NodeId> = post_exit_gammas
        .iter()
        .copied()
        .filter(|&gid| gamma_has_no_side_effects(func, gid, 0))
        .collect();
    if pure_ids.is_empty() {
        return;
    }
    for reg in &mut func.regions {
        reg.nodes.retain(|nid| !pure_ids.contains(nid));
    }
}

/// Factors a scalar `f32` post-loop epilogue (`I32ToF32`, `NegI32ToF32`, `I32ToF32Neg`,
/// or `Cosine3F32`) out of `func` into a pure integer core `f_int` (`+0` TCB).
#[must_use]
pub fn factor_post_epilogue(func: &Function) -> Option<FactoredEpilogue> {
    let spec = classify_twobuf_reduce_with_fp_flag(func, None, false)?;
    if spec.is_directly_lowerable() {
        return None;
    }
    let mut f_int = match spec.epilogue {
        TwoBufPostEpilogue::I32ToF32 | TwoBufPostEpilogue::I32ToF32Neg => {
            let acc_slot = *spec.acc_slots.first()?;
            let acc_out = find_root_acc_node(func, &spec.loc, acc_slot)?;
            let mut out = func.clone();
            let root = out.root_region;
            out.regions[root].results = vec![acc_out];
            out.return_tys = vec![ElemTy::I32];
            out
        }
        TwoBufPostEpilogue::NegI32ToF32 => {
            let root_ret = *func.regions[func.root_region].results.first()?;
            let Op::Cast {
                val,
                to: ElemTy::F32,
                ..
            } = func.nodes[root_ret].op
            else {
                return None;
            };
            let mut out = func.clone();
            let root = out.root_region;
            out.regions[root].results = vec![val];
            out.return_tys = vec![ElemTy::I32];
            out
        }
        TwoBufPostEpilogue::Cosine3F32 { .. } => {
            if spec.acc_slots.len() != 3 {
                return None;
            }
            let dot_out = find_root_acc_node(func, &spec.loc, spec.acc_slots[0])?;
            let n1_out = find_root_acc_node(func, &spec.loc, spec.acc_slots[1])?;
            let n2_out = find_root_acc_node(func, &spec.loc, spec.acc_slots[2])?;
            let mut out = func.clone();
            let root = out.root_region;
            let d32 = out.push_node(
                root,
                ElemTy::U32,
                Op::Cast {
                    val: dot_out,
                    to: ElemTy::U32,
                    signed: false,
                },
            );
            let d64 = out.push_node(
                root,
                ElemTy::U64,
                Op::Cast {
                    val: d32,
                    to: ElemTy::U64,
                    signed: false,
                },
            );
            let n1_32 = out.push_node(
                root,
                ElemTy::U32,
                Op::Cast {
                    val: n1_out,
                    to: ElemTy::U32,
                    signed: false,
                },
            );
            let n1_64 = out.push_node(
                root,
                ElemTy::U64,
                Op::Cast {
                    val: n1_32,
                    to: ElemTy::U64,
                    signed: false,
                },
            );
            let sh32 = out.push_node(root, ElemTy::U64, Op::ConstInt(32));
            let n1_hi = out.push_node(root, ElemTy::U64, Op::Shl(n1_64, sh32));
            let packed = out.push_node(root, ElemTy::U64, Op::BitOr(d64, n1_hi));
            out.regions[root].results = vec![packed, n2_out];
            out.return_tys = vec![ElemTy::U64, ElemTy::I32];
            out
        }
        _ => return None,
    };

    strip_pure_post_exit_gammas(&mut f_int, &spec.loc.post_exit_gammas);
    let _ = dce_compact(&mut f_int, &mut RewriteTrace::default());
    compact_dead_regions(&mut f_int)?;
    f_int.validate().ok()?;
    Some(FactoredEpilogue {
        f_int,
        epilogue: spec.epilogue,
    })
}

fn compact_dead_regions(func: &mut Function) -> Option<()> {
    let mut keep: BTreeSet<RegionId> = reachable_regions_from(func, func.root_region)
        .into_iter()
        .collect();
    if keep.len() == func.regions.len() {
        return Some(());
    }
    let mut rm = BTreeMap::new();
    let mut new_regions = Vec::with_capacity(keep.len());
    for (old_id, mut reg) in std::mem::take(&mut func.regions).into_iter().enumerate() {
        if keep.remove(&old_id) {
            let new_id = new_regions.len();
            rm.insert(old_id, new_id);
            reg.id = new_id;
            new_regions.push(reg);
        }
    }
    for reg in &mut new_regions {
        reg.parent = reg.parent.and_then(|p| rm.get(&p).copied());
    }
    func.root_region = *rm.get(&func.root_region)?;
    func.regions = new_regions;
    let id_phi: Vec<Option<NodeId>> = (0..func.nodes.len()).map(Some).collect();
    let id_bmap: Vec<u8> = (0..func.bufs.len()).map(|i| i as u8).collect();
    for node in &mut func.nodes {
        node.region = *rm.get(&node.region)?;
        node.op = remap_op_struct(&node.op, &id_phi, &id_bmap, &rm)?;
    }
    Some(())
}

fn sqrt_ss_expr(arg: &str) -> String {
    format!(
        "unsafe {{ ::core::arch::x86_64::_mm_cvtss_f32(::core::arch::x86_64::_mm_sqrt_ss(::core::arch::x86_64::_mm_set_ss({arg}))) }}"
    )
}

fn refresh_post_epilogue_cutoff(spec: &mut BridgeFnSpec, f_int: &Function, lf: &LoweredFunction) {
    spec.has_post_epilogue = true;
    spec.hybrid_guard = spec.hybrid_guard.take().and_then(|(lhs, _)| {
        let cutoff = crate::cli::offload_tier::compute_hybrid_cutoff_elems(f_int, lf, true);
        (cutoff > 0).then_some((lhs, cutoff))
    });
}

/// Builds a [`BridgeFnSpec`] for `f_int`, re-attaching `epilogue` when factored.
pub fn build_bridge_spec_with_epilogue(
    tree: &CrateTree,
    df: &DiscoveredFn,
    f_int: &Function,
    opt_func: &Function,
    lf: &LoweredFunction,
    symbol_name: &str,
    epilogue: Option<TwoBufPostEpilogue>,
) -> Result<BridgeFnSpec, String> {
    let Some(epi) = epilogue else {
        return build_bridge_spec(tree, df, f_int, opt_func, lf, symbol_name);
    };
    let _ = resolve_non_char_ty(&tree.type_aliases, ElemTy::F32, &df.ret_ty)
        .ok_or_else(|| format!("epilogue return mismatch: `{}` vs F32", df.ret_ty))?;

    let mut int_df = df.clone();
    match epi {
        TwoBufPostEpilogue::I32ToF32
        | TwoBufPostEpilogue::NegI32ToF32
        | TwoBufPostEpilogue::I32ToF32Neg => {
            int_df.ret_ty = "i32".to_owned();
            let mut spec = build_bridge_spec(tree, &int_df, f_int, opt_func, lf, symbol_name)?;
            let call_expr = spec.ret_expr;
            spec.ret_expr = match epi {
                TwoBufPostEpilogue::I32ToF32Neg => format!("-(({call_expr}) as f32)"),
                _ => format!("({call_expr}) as f32"),
            };
            spec.rust_ret_ty = "f32".to_owned();
            refresh_post_epilogue_cutoff(&mut spec, f_int, lf);
            Ok(spec)
        }
        TwoBufPostEpilogue::Cosine3F32 {
            zero_guard,
            fused_sqrt,
        } => {
            int_df.ret_ty = "(u64, i32)".to_owned();
            let mut spec = build_bridge_spec(tree, &int_df, f_int, opt_func, lf, symbol_name)?;
            let Some(prefix) = spec.extern_decl.strip_suffix(" -> ZeroRetPair;") else {
                return Err("unexpected packed extern_decl suffix for ZeroCos3".into());
            };
            spec.extern_decl = format!("{prefix} -> ZeroCos3;");
            spec.pair_struct = Some("#[repr(C)] struct ZeroCos3(i32, i32, i32);");
            spec.rust_ret_ty = "f32".to_owned();
            let Some((call_bind, _)) = spec.ret_expr.split_once(';') else {
                return Err("unexpected packed ret_expr format for ZeroCos3".into());
            };
            let denom = if fused_sqrt {
                sqrt_ss_expr("(_r.1 as f32) * (_r.2 as f32)")
            } else {
                let s1 = sqrt_ss_expr("_r.1 as f32");
                let s2 = sqrt_ss_expr("_r.2 as f32");
                format!("({s1} * {s2})")
            };
            let div_expr = format!("(_r.0 as f32) / {denom}");
            spec.ret_expr = if zero_guard {
                format!("{call_bind}; if _r.1 == 0 || _r.2 == 0 {{ 0.0f32 }} else {{ {div_expr} }}")
            } else {
                format!("{call_bind}; {div_expr}")
            };
            refresh_post_epilogue_cutoff(&mut spec, f_int, lf);
            Ok(spec)
        }
        other => Err(format!("unsupported factored epilogue: {other:?}")),
    }
}
