//! Regehr Alive2 per-pass translation validation (`src/tv/alive_slice/**`).
//!
//! Provides explicit `(value, poison/trap)` refinement checking across 7 orthogonal
//! pass slices, a `< 5 ms` `w = 8` width-reduced pre-filter, and compositional
//! `AliveCalleeSummary` contracts for linear `O(|SCC|)` interprocedural validation.

pub mod scc_contract;
pub mod slices;
pub mod width_prefilter;

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use crate::ir::{ElemTy, Function, NodeId, Op, ValueDomain};
use crate::tv::rvsdg_bv::DEFAULT_MAX_THETA_UNROLL;
use crate::tv::smt2::{
    DEFAULT_Z3_TIMEOUT_MS, SmtBuilder, TvError, TvVerdict, bv_u64, bveq, bvne, bvsge, sign_extend,
    smt_and, smt_not, smt_or, zero_extend,
};

pub use scc_contract::{
    AliveCalleeSummary, SccDagNode, SccTvReport, assert_call_site_congruence,
    summarize_dag_callee_with_env, summarize_pure_dag_callee, verify_pure_dag_scc_compositional,
};
pub use slices::encode_alive_function;
pub use width_prefilter::{
    DEFAULT_PREFILTER_TIMEOUT_MS, PREFILTER_WIDTH_BITS, PrefilterVerdict, WidthEligibility,
    active_bits_for, can_soundly_shrink_width, cast_at_carrier, check_w8_eligibility,
    domain_pred_at_carrier, encode_int_binop_lattice, run_w8_prefilter,
};

/// Seven orthogonal compiler-pass verification slices in `alive_slice`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PassSliceKind {
    ConstantFold,
    StrengthReduce,
    OverflowTrap,
    ShiftBounds,
    SelectPred,
    AffineIdx,
    MemCommute,
}

impl PassSliceKind {
    /// Complete ordered list of the 7 orthogonal pass slices.
    pub const ALL: [Self; 7] = [
        Self::ConstantFold,
        Self::StrengthReduce,
        Self::OverflowTrap,
        Self::ShiftBounds,
        Self::SelectPred,
        Self::AffineIdx,
        Self::MemCommute,
    ];

    const NAMES: [&'static str; 7] = [
        "constant-fold",
        "strength-reduce",
        "overflow-trap",
        "shift-bounds",
        "select-pred",
        "affine-idx",
        "mem-commute",
    ];

    /// Stable kebab-case slice identifier.
    #[must_use]
    pub const fn name(self) -> &'static str {
        Self::NAMES[self as usize]
    }
}

/// Alive2 integer arithmetic wrap/poison flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WrapFlags {
    Wrapping,
    Nsw,
    Nuw,
    NswNuw,
}

impl WrapFlags {
    /// Derives wrap flags from an RVSDG node's `checked_overflow` flag and signedness.
    #[must_use]
    pub const fn from_node(checked_overflow: bool, ty: ElemTy) -> Self {
        if !checked_overflow {
            Self::Wrapping
        } else if ty.is_signed() {
            Self::Nsw
        } else {
            Self::Nuw
        }
    }
}

/// Alive2 undefined-behavior lattice kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UbKind {
    Defined,
    DeferredPoison,
    ImmediateUb,
}

/// Integer binary op selector for explicit `(value, poison)` encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LatticeBinOp {
    Add,
    Sub,
    Mul,
}

/// Symbolic Alive2 `(value, poison)` pair carried over `BV(bits)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SymVal {
    pub bits: u16,
    pub val_smt: String,
    pub poison_smt: String,
}

/// Shared symbolic inputs and alias-group memory mapping across `src` and `tgt`.
#[derive(Clone, Debug)]
pub struct AliveInputs {
    pub carrier_bits: u16,
    pub scalar_args: Vec<String>,
    pub buf_lens: Vec<String>,
    pub group_order: Vec<u16>,
    pub buf_to_group_slot: Vec<usize>,
    pub initial_group_mems: Vec<String>,
    pub host_effects: BTreeMap<NodeId, String>,
}

/// Recorded call-site arguments and return carrier for `CalleeSummary` matching.
#[derive(Clone, Debug)]
pub struct CallSiteRecord {
    pub op_tag: u16,
    pub args: Vec<String>,
    pub ret_sym: String,
    pub ret_poison: String,
}

/// Symbolic result of encoding an RVSDG `Function` into Alive2 `(val, poison, ub)`.
#[derive(Clone, Debug)]
pub struct EncodedAliveState {
    pub returns: Vec<SymVal>,
    pub final_group_mems: Vec<String>,
    pub immediate_ub: String,
    pub bound_preconds: Vec<String>,
    pub call_sites: Vec<CallSiteRecord>,
}

/// Stage at which a pass-boundary verification query terminated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TvStage {
    PrefilterW8,
    FullWidth64,
    SccContract,
}

impl TvStage {
    const NAMES: [&'static str; 3] = ["w8-prefilter", "w64-full", "scc-contract"];

    #[must_use]
    pub const fn name(self) -> &'static str {
        Self::NAMES[self as usize]
    }
}

/// Outcome of an Alive2 pass-boundary refinement check.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SliceOutcome {
    ProvenEquivalent {
        slices_checked: Vec<PassSliceKind>,
        prefilter_ran: bool,
    },
    Counterexample {
        slice: PassSliceKind,
        stage: TvStage,
        model: String,
    },
}

/// Configuration for Alive2 slice translation validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AliveSliceConfig {
    pub prefilter_timeout_ms: u32,
    pub full_timeout_ms: u32,
    pub max_unroll: usize,
    pub enable_w8_prefilter: bool,
    pub z3_path: Option<PathBuf>,
}

impl Default for AliveSliceConfig {
    fn default() -> Self {
        Self {
            prefilter_timeout_ms: DEFAULT_PREFILTER_TIMEOUT_MS,
            full_timeout_ms: DEFAULT_Z3_TIMEOUT_MS,
            max_unroll: DEFAULT_MAX_THETA_UNROLL,
            enable_w8_prefilter: true,
            z3_path: None,
        }
    }
}

/// Fail-closed interpretation of raw Z3 [`TvVerdict`]: `Unknown` always maps to `Err`.
pub fn enforce_fail_closed(
    verdict: TvVerdict,
    slice: PassSliceKind,
    stage: TvStage,
) -> Result<Option<String>, TvError> {
    match verdict {
        TvVerdict::ProvenEquivalent => Ok(None),
        TvVerdict::Counterexample(model) => Ok(Some(model)),
        TvVerdict::Unknown(reason) => Err(TvError::Z3Protocol(format!(
            "alive_slice fail-closed on Z3 unknown ({}/{}): {reason}",
            stage.name(),
            slice.name()
        ))),
    }
}

pub(crate) fn assert_domain_at_carrier(
    builder: &mut SmtBuilder,
    sym: &str,
    ty: ElemTy,
    dom: ValueDomain,
    carrier_bits: u16,
) {
    if carrier_bits == 64 {
        builder.assert_value_domain(sym, ty, dom);
    } else if dom.is_empty() {
        builder.assert("false");
    } else if ty == ElemTy::Bool {
        builder.assert_value_domain(&zero_extend(64 - carrier_bits, sym), ElemTy::Bool, dom);
    } else if dom != ty.natural_domain() {
        let (sty, ext) = if ty.is_signed() {
            (ElemTy::I8, sign_extend(64 - carrier_bits, sym))
        } else {
            (ElemTy::U8, zero_extend(64 - carrier_bits, sym))
        };
        builder.assert_value_domain(&ext, sty, dom);
    }
}

fn alloc_alias_mems(
    builder: &mut SmtBuilder,
    func: &Function,
    carrier_bits: u16,
) -> Result<(Vec<u16>, Vec<usize>, Vec<String>), TvError> {
    let mut group_tys: BTreeMap<u16, ElemTy> = BTreeMap::new();
    let mut group_order = Vec::new();
    let mut slot_map = BTreeMap::new();
    let mut buf_to_slot = Vec::with_capacity(func.bufs.len());
    for decl in &func.bufs {
        if let Some(&prev) = group_tys.get(&decl.alias_group) {
            if prev.bytes() != decl.elem_ty.bytes() {
                return Err(TvError::UnsupportedIr(format!(
                    "mixed-width buffers sharing alias_group {}",
                    decl.alias_group
                )));
            }
        } else {
            group_tys.insert(decl.alias_group, decl.elem_ty);
            slot_map.insert(decl.alias_group, group_order.len());
            group_order.push(decl.alias_group);
        }
        buf_to_slot.push(slot_map[&decl.alias_group]);
    }
    let uses_mem = func
        .nodes
        .iter()
        .any(|n| matches!(n.op, Op::Load { .. } | Op::Store { .. }));
    if uses_mem && carrier_bits != 64 {
        return Err(TvError::UnsupportedIr(
            "memory arrays require 64-bit carrier".to_owned(),
        ));
    }
    let initial_mems = group_order
        .iter()
        .enumerate()
        .map(|(slot, grp)| {
            if uses_mem {
                builder.declare_array(&format!("grp_mem_{grp}_s{slot}"))
            } else {
                format!("grp_unused_{grp}")
            }
        })
        .collect();
    Ok((group_order, buf_to_slot, initial_mems))
}

fn alloc_scalar_and_buf_lens(
    builder: &mut SmtBuilder,
    func: &Function,
    carrier_bits: u16,
) -> Result<(Vec<String>, Vec<String>), TvError> {
    let mut scalar_args = Vec::new();
    for (idx, &arg_id) in func.regions[func.root_region].arguments.iter().enumerate() {
        let node = &func.nodes[arg_id];
        if func.params.get(idx).and_then(|p| p.buf).is_some() || node.ty.is_mem_token() {
            continue;
        }
        if node.ty.is_float() {
            return Err(TvError::UnsupportedIr(format!(
                "float param {arg_id} outside QF_BV"
            )));
        }
        let sym = builder.declare_bv(&format!("in_arg_{}", scalar_args.len()), carrier_bits);
        let dom = func
            .params
            .get(idx)
            .map_or(node.ty.natural_domain(), |p| {
                node.ty.natural_domain().meet(p.domain)
            })
            .meet(node.domain_hint.unwrap_or_else(ValueDomain::top));
        assert_domain_at_carrier(builder, &sym, node.ty, dom, carrier_bits);
        scalar_args.push(sym);
    }
    let buf_lens = func
        .bufs
        .iter()
        .map(|decl| {
            let len_sym = builder.declare_bv(&format!("buf_len_{}", decl.id), carrier_bits);
            if let Some(known) = decl.known_len() {
                builder.assert(&bveq(&len_sym, &bv_u64(known as u64, carrier_bits)));
            } else {
                builder.assert(&bvsge(&len_sym, &bv_u64(0, carrier_bits)));
            }
            len_sym
        })
        .collect();
    Ok((scalar_args, buf_lens))
}

fn alloc_host_effect_syms(
    builder: &mut SmtBuilder,
    func: &Function,
    carrier_bits: u16,
) -> BTreeMap<NodeId, String> {
    func.nodes
        .iter()
        .filter(|n| matches!(n.op, Op::HostEffect { .. }) && !n.ty.is_mem_token())
        .map(|n| {
            let sym = builder.declare_bv(&format!("host_eff_{}", n.id), carrier_bits);
            assert_domain_at_carrier(builder, &sym, n.ty, n.ty.natural_domain(), carrier_bits);
            (n.id, sym)
        })
        .collect()
}

/// Allocates shared symbolic inputs for `src` and `tgt` at `carrier_bits` (`8` or `64`).
pub fn allocate_alive_inputs(
    builder: &mut SmtBuilder,
    func: &Function,
    carrier_bits: u16,
) -> Result<AliveInputs, TvError> {
    func.validate()
        .map_err(|s| TvError::InvalidIr(s.to_string()))?;
    let (group_order, buf_to_group_slot, initial_group_mems) =
        alloc_alias_mems(builder, func, carrier_bits)?;
    let (scalar_args, buf_lens) = alloc_scalar_and_buf_lens(builder, func, carrier_bits)?;
    let host_effects = alloc_host_effect_syms(builder, func, carrier_bits);
    Ok(AliveInputs {
        carrier_bits,
        scalar_args,
        buf_lens,
        group_order,
        buf_to_group_slot,
        initial_group_mems,
        host_effects,
    })
}

/// Classifies which of the 7 orthogonal pass slices apply to `(src, tgt)`.
#[must_use]
pub fn classify_pass_slices(src: &Function, tgt: &Function) -> Vec<PassSliceKind> {
    let mut set = BTreeSet::new();
    let mut has_const = false;
    for n in src.nodes.iter().chain(tgt.nodes.iter()) {
        match &n.op {
            Op::ConstInt(_) | Op::BitAnd(..) | Op::BitOr(..) | Op::BitXor(..) | Op::BitNot(_) => {
                has_const = true;
            }
            Op::BarrettDiv { .. } | Op::MersenneRem { .. } | Op::NarrowPack { .. } => {
                set.insert(PassSliceKind::StrengthReduce);
            }
            Op::Add(..) | Op::Sub(..) | Op::Mul(..) | Op::Neg(_) => {
                if n.checked_overflow {
                    set.insert(PassSliceKind::OverflowTrap);
                } else {
                    has_const = true;
                }
            }
            Op::Shl(..) | Op::Shr(..) | Op::Ushr(..) => {
                set.insert(PassSliceKind::ShiftBounds);
            }
            Op::Select { .. } | Op::Gamma { .. } | Op::Cmp(..) => {
                set.insert(PassSliceKind::SelectPred);
            }
            Op::BoundsCheck { .. } | Op::SliceLen(_) => {
                set.insert(PassSliceKind::AffineIdx);
            }
            Op::Load { .. } | Op::Store { .. } => {
                set.insert(PassSliceKind::AffineIdx);
                set.insert(PassSliceKind::MemCommute);
            }
            Op::SafetyAssert { kind, .. } => {
                use crate::ir::ObligationKind as K;
                let s = match kind {
                    K::IntegerOverflow { .. } => PassSliceKind::OverflowTrap,
                    K::ShiftBounds { .. } => PassSliceKind::ShiftBounds,
                    K::BufferBounds { .. } => PassSliceKind::AffineIdx,
                    _ => PassSliceKind::SelectPred,
                };
                set.insert(s);
            }
            _ => {}
        }
    }
    if has_const || set.is_empty() {
        set.insert(PassSliceKind::ConstantFold);
    }
    PassSliceKind::ALL
        .iter()
        .copied()
        .filter(|k| set.contains(k))
        .collect()
}

fn infer_slice(src: &Function, tgt: &Function) -> PassSliceKind {
    let cls = classify_pass_slices(src, tgt);
    for c in [
        PassSliceKind::OverflowTrap,
        PassSliceKind::ShiftBounds,
        PassSliceKind::MemCommute,
        PassSliceKind::AffineIdx,
        PassSliceKind::SelectPred,
        PassSliceKind::StrengthReduce,
    ] {
        if cls.contains(&c) {
            return c;
        }
    }
    PassSliceKind::ConstantFold
}

/// Checks compatibility of `src` and `tgt` signatures before SMT encoding.
pub fn validate_pair_signatures(src: &Function, tgt: &Function) -> Result<(), TvError> {
    src.validate()
        .map_err(|s| TvError::InvalidIr(s.to_string()))?;
    tgt.validate()
        .map_err(|s| TvError::InvalidIr(s.to_string()))?;
    if src.bufs.len() != tgt.bufs.len() || src.return_tys.len() != tgt.return_tys.len() {
        return Err(TvError::InvalidIr("src/tgt signature mismatch".to_owned()));
    }
    for (sb, tb) in src.bufs.iter().zip(tgt.bufs.iter()) {
        if sb.alias_group != tb.alias_group || sb.elem_ty != tb.elem_ty {
            return Err(TvError::InvalidIr(format!(
                "buffer {} metadata mismatch",
                sb.id
            )));
        }
    }
    Ok(())
}

/// Runs decomposed Alive2 `(value, poison/trap)` refinement verification at `carrier_bits`.
pub fn check_refinement_at_width(
    src: &Function,
    tgt: &Function,
    carrier_bits: u16,
    timeout_ms: u32,
    max_unroll: usize,
    summaries: &BTreeMap<u16, AliveCalleeSummary>,
    explicit_slice: Option<PassSliceKind>,
    stage: TvStage,
    cfg: &AliveSliceConfig,
) -> Result<SliceOutcome, TvError> {
    if timeout_ms == 0 {
        return Err(TvError::InvalidIr(
            "alive_slice fail-closed: timeout_ms must be > 0".to_owned(),
        ));
    }
    validate_pair_signatures(src, tgt)?;
    let mut builder = SmtBuilder::new();
    let inputs = allocate_alive_inputs(&mut builder, src, carrier_bits)?;
    let src_st = encode_alive_function(&mut builder, src, "src", &inputs, max_unroll, summaries)?;
    let tgt_st = encode_alive_function(&mut builder, tgt, "tgt", &inputs, max_unroll, summaries)?;
    for p in src_st
        .bound_preconds
        .iter()
        .chain(tgt_st.bound_preconds.iter())
    {
        builder.assert(p);
    }
    assert_call_site_congruence(&mut builder, &src_st.call_sites, &tgt_st.call_sites);

    let mut queries = vec![smt_and(&[
        smt_not(&src_st.immediate_ub),
        tgt_st.immediate_ub.clone(),
    ])];
    let both_defined = smt_and(&[smt_not(&src_st.immediate_ub), smt_not(&tgt_st.immediate_ub)]);
    for (idx, (sr, tr)) in src_st.returns.iter().zip(tgt_st.returns.iter()).enumerate() {
        let ty = src.return_tys.get(idx).copied().unwrap_or(ElemTy::I64);
        if ty.is_mem_token() {
            continue;
        }
        let tgt_worse = smt_or(&[tr.poison_smt.clone(), bvne(&sr.val_smt, &tr.val_smt)]);
        queries.push(smt_and(&[
            both_defined.clone(),
            smt_not(&sr.poison_smt),
            tgt_worse,
        ]));
    }
    if src
        .nodes
        .iter()
        .chain(tgt.nodes.iter())
        .any(|n| matches!(n.op, Op::Store { .. }))
    {
        for (sm, tm) in src_st
            .final_group_mems
            .iter()
            .zip(tgt_st.final_group_mems.iter())
        {
            queries.push(smt_and(&[both_defined.clone(), bvne(sm, tm)]));
        }
    }

    let raw = if carrier_bits == 8 && queries.len() > 1 {
        builder.assert(&smt_or(&queries));
        builder.check_sat_with_z3(cfg.z3_path.as_deref(), timeout_ms)?
    } else {
        builder.check_sat_slices_with_z3(cfg.z3_path.as_deref(), timeout_ms, &queries)?
    };
    let tag_slice = explicit_slice.unwrap_or_else(|| infer_slice(src, tgt));
    if let Some(model) = enforce_fail_closed(raw, tag_slice, stage)? {
        return Ok(SliceOutcome::Counterexample {
            slice: tag_slice,
            stage,
            model,
        });
    }
    let mut slice_list = classify_pass_slices(src, tgt);
    if let Some(s) = explicit_slice
        && !slice_list.contains(&s)
    {
        slice_list.push(s);
    }
    Ok(SliceOutcome::ProvenEquivalent {
        slices_checked: slice_list,
        prefilter_ran: false,
    })
}

/// Verifies pass-boundary refinement for `(src, tgt)` with optional `w=8` pre-filter,
/// full `w=64` 7-slice Alive2 `(val, poison/trap)` checks, and pure-DAG callee summaries.
pub fn verify_pass_boundary_with_summaries(
    src: &Function,
    tgt: &Function,
    summaries: &BTreeMap<u16, AliveCalleeSummary>,
    explicit_slice: Option<PassSliceKind>,
    cfg: &AliveSliceConfig,
) -> Result<SliceOutcome, TvError> {
    validate_pair_signatures(src, tgt)?;
    let mut prefilter_ran = false;
    if cfg.enable_w8_prefilter {
        match run_w8_prefilter(src, tgt, summaries, explicit_slice, cfg)? {
            PrefilterVerdict::CaughtBug { slice, model, .. } => {
                return Ok(SliceOutcome::Counterexample {
                    slice,
                    stage: TvStage::PrefilterW8,
                    model,
                });
            }
            PrefilterVerdict::PassedW8 { .. } => prefilter_ran = true,
            PrefilterVerdict::Skipped { .. } => {}
        }
    }
    let full = check_refinement_at_width(
        src,
        tgt,
        64,
        cfg.full_timeout_ms,
        cfg.max_unroll,
        summaries,
        explicit_slice,
        TvStage::FullWidth64,
        cfg,
    )?;
    match full {
        SliceOutcome::ProvenEquivalent { slices_checked, .. } => {
            Ok(SliceOutcome::ProvenEquivalent {
                slices_checked,
                prefilter_ran,
            })
        }
        other => Ok(other),
    }
}

/// Verifies pass-boundary refinement across all applicable Alive2 slices.
pub fn verify_pass_boundary(
    src: &Function,
    tgt: &Function,
    cfg: &AliveSliceConfig,
) -> Result<SliceOutcome, TvError> {
    verify_pass_boundary_with_summaries(src, tgt, &BTreeMap::new(), None, cfg)
}

/// Verifies a specific [`PassSliceKind`] boundary between `src` and `tgt`.
pub fn verify_pass_slice(
    slice: PassSliceKind,
    src: &Function,
    tgt: &Function,
    cfg: &AliveSliceConfig,
) -> Result<SliceOutcome, TvError> {
    verify_pass_boundary_with_summaries(src, tgt, &BTreeMap::new(), Some(slice), cfg)
}
