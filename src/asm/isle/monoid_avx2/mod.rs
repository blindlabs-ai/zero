//! Linear-time (`O(V)`) structural RVSDG classifier and AVX2 monoid/predicate/LUT
//! ISLE selector (`B_inner == 0` on `AssocFold`/`Lut16Map`/`MaskedRingStride`,
//! strict `i + W <= lim` strip-mining, zero kernel-name matching).

mod consts;
mod ops;
mod types;

use crate::ir::{ArchProfile, Function, RegMap, SafetyWitness};
use crate::monoid::{classify_monoid_theta_raw, detect_0d_lut8, epilogue_op_tag, monoid_kind_tag};

pub(super) use ops::cold_host;
pub use types::MonoidAsmSummary;

use super::LoweredFunction;

/// Classifies strictly 1D `Theta` monoid loops in `zero-asm`, returning the
/// canonical quotient `MonoidAsmSummary` aligned with `zero-opt`'s
/// `MonoidPlanSig`. Never returns 0D `ZeroDLut8Plan` hits.
#[must_use]
pub fn classify_monoid_avx2_summary(func: &Function) -> Option<MonoidAsmSummary> {
    if func.validate().is_err() {
        return None;
    }
    let plan = classify_monoid_theta_raw(func, None)?;
    Some(MonoidAsmSummary {
        kind_tag: monoid_kind_tag(plan.kind),
        epilogue_tag: epilogue_op_tag(plan.epilogue_op).to_owned(),
        iv_stride: plan.iv_stride,
        slice_count: plan.slice_args.len(),
        branchless_inner: plan.branchless_inner,
    })
}

/// Returns `true` iff `func` matches the 0D unrolled 8-byte nibble LUT kernel.
#[must_use]
pub fn has_zero_d_lut8(func: &Function) -> bool {
    func.validate().is_ok() && detect_0d_lut8(func).is_some()
}

fn avx2_buf_precheck(func: &Function, map: &RegMap, profile: ArchProfile) -> bool {
    matches!(profile, ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512)
        && map.stack_slots.is_empty()
        && !func.bufs.is_empty()
}

/// Attempts direct two-buffer reduction lowering for a pre-classified
/// [`crate::monoid::TwoBufReduceSpec`] (e.g. when `allow_fp_assoc` was
/// explicitly opted in without mutating process-global env vars).
#[must_use]
pub fn try_lower_twobuf_reduce_spec(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    spec: &crate::monoid::TwoBufReduceSpec,
) -> Option<LoweredFunction> {
    if !avx2_buf_precheck(func, map, profile) || !spec.is_directly_lowerable() {
        return None;
    }
    ops::lower_twobuf_reduce(func, map, profile, spec)
}

/// Attempts branchless AVX2 selection for structural monoid folds, byte-pred
/// scans, 16-entry nibble LUT maps, and masked ring strides.
pub(super) fn try_select_monoid_avx2(
    func: &Function,
    _safety: Option<&SafetyWitness>,
    map: &RegMap,
    profile: ArchProfile,
) -> Option<LoweredFunction> {
    if !avx2_buf_precheck(func, map, profile) {
        return None;
    }
    if let Some(plan) = classify_monoid_theta_raw(func, None)
        && let Some(low) = ops::lower_monoid_loop(func, map, profile, &plan)
    {
        return Some(low);
    }
    if let Some(lut0d) = detect_0d_lut8(func)
        && let Some(low) = ops::lower_zero_d_lut8(func, map, profile, lut0d)
    {
        return Some(low);
    }
    None
}

/// Attempts generic OOS `VecAlgebra` AVX2 lowering (run after `try_select_theta_simd_loop`
/// so 4x-unrolled counted slice `Add` reductions with hoisted `mul`/`add` take priority).
pub(super) fn try_select_vec_algebra_avx2(
    func: &Function,
    _safety: Option<&SafetyWitness>,
    map: &RegMap,
    profile: ArchProfile,
) -> Option<LoweredFunction> {
    avx2_buf_precheck(func, map, profile)
        .then(|| ops::lower_vec_algebra_avx2(func, map, profile))
        .flatten()
}

/// Runs critical-path SSA list scheduling on a single vector chunk.
pub(super) fn sched_vec_chunk(instrs: &mut Vec<super::patterns::LoweredInstr>) {
    use super::patterns::{LoweredInstr, LoweredOp as O};
    use crate::ir::AluKind;
    let n = instrs.len();
    if n <= 2 || n > 64 {
        return;
    }
    let (mut def_of, mut deps, mut lat, mut mem, mut stores, mut self_eq, mut first_def_vec) = (
        [u8::MAX; 64],
        [0u64; 64],
        [1u16; 64],
        0u64,
        0u64,
        0u64,
        [None; 64],
    );
    for (i, ins) in instrs.iter().enumerate() {
        lat[i] = match &ins.op {
            O::Load { .. } | O::LoadExtend { .. } => 4,
            O::Alu {
                kind: AluKind::Mul, ..
            }
            | O::SimdMulI64Lo32 { .. }
            | O::Fma { .. } => 3,
            O::Select { .. } if ins.class == super::patterns::SelectedClass::VecI32x8 => 1,
            O::Select { .. } => 2,
            O::Store { .. }
            | O::StorePack { .. }
            | O::Mov { .. }
            | O::Broadcast { .. }
            | O::Alu { .. }
            | O::Cmp { .. }
            | O::Unary { .. }
            | O::Cast { .. }
            | O::Shuffle { .. } => 1,
            _ => return,
        };
        let (mut tmp, mut ok, mut defs) = (ins.op.clone(), true, 0u64);
        let self_eq_cmp = matches!(
            &ins.op,
            O::Cmp {
                kind: crate::ir::CmpKind::Eq,
                lhs,
                rhs: crate::ir::MachineOperand::Reg(r),
                ..
            } if lhs == r
        );
        if self_eq_cmp {
            self_eq |= 1u64 << i;
        }
        super::simd::visit_lowered_op_vecs_mut(&mut tmp, |r, d| {
            let idx = usize::from(r.index);
            if idx >= 64 || (d && def_of[idx] != u8::MAX) {
                ok = false;
            } else if d {
                defs |= 1 << idx;
                first_def_vec[i] = first_def_vec[i].or(Some(*r));
            } else if !self_eq_cmp && def_of[idx] != u8::MAX {
                deps[i] |= 1u64 << def_of[idx];
            }
        });
        if !ok {
            return;
        }
        for v in 0..64 {
            if (defs >> v) & 1 != 0 {
                def_of[v] = i as u8;
            }
        }
        if matches!(ins.op, O::Store { .. } | O::StorePack { .. }) {
            deps[i] |= mem;
            stores |= 1 << i;
            mem |= 1 << i;
        } else if matches!(ins.op, O::Load { .. } | O::LoadExtend { .. }) {
            deps[i] |= stores;
            mem |= 1 << i;
        }
    }
    let mut h = [0u16; 64];
    for i in (0..n).rev() {
        h[i] = lat[i]
            + (i + 1..n)
                .filter(|&j| (deps[j] >> i) & 1 != 0)
                .map(|j| h[j])
                .max()
                .unwrap_or(0);
    }
    let (mut done, mut order, mut anchor) = (0u64, Vec::with_capacity(n), None);
    for _ in 0..n {
        let Some(u) = (0..n)
            .filter(|&i| {
                (done >> i) & 1 == 0
                    && (deps[i] & !done) == 0
                    && (((self_eq >> i) & 1 == 0) || anchor.is_some())
            })
            .max_by_key(|&i| {
                let tier = match &instrs[i].op {
                    O::Load { .. } | O::LoadExtend { .. } => 2u8,
                    O::Broadcast { .. } => 1,
                    O::Cmp {
                        kind: crate::ir::CmpKind::Eq,
                        lhs,
                        rhs: crate::ir::MachineOperand::Reg(r),
                        ..
                    } if lhs == r => 1,
                    _ => 0,
                };
                (tier, h[i], usize::MAX - i)
            })
        else {
            return;
        };
        done |= 1u64 << u;
        if anchor.is_none() {
            anchor = first_def_vec[u];
        }
        order.push(u);
    }
    let mut slots: Vec<Option<LoweredInstr>> =
        std::mem::take(instrs).into_iter().map(Some).collect();
    *instrs = order
        .into_iter()
        .map(|i| {
            let mut ins = slots[i].take().unwrap();
            if ((self_eq >> i) & 1 != 0)
                && let Some(a) = anchor
            {
                if let O::Cmp {
                    lhs,
                    rhs: crate::ir::MachineOperand::Reg(r),
                    ..
                } = &mut ins.op
                {
                    *lhs = a;
                    *r = a;
                }
                if let crate::ir::MachineOp::Cmp {
                    lhs,
                    rhs: crate::ir::MachineOperand::Reg(r),
                    ..
                } = &mut ins.witness_op
                {
                    *lhs = a;
                    *r = a;
                }
            }
            ins
        })
        .collect();
}

pub(super) fn compute_low8_only_nodes<F>(
    func: &Function,
    plan: &crate::opt::monoid_vec::WriteOnceLatchPlan,
    body_aliases: &std::collections::BTreeMap<crate::ir::NodeId, crate::ir::NodeId>,
    zero_ext_nodes: &mut std::collections::BTreeSet<crate::ir::NodeId>,
    is_ze_u8: F,
) -> std::collections::BTreeSet<crate::ir::NodeId>
where
    F: Fn(
        crate::ir::NodeId,
        &std::collections::BTreeMap<crate::ir::NodeId, crate::ir::NodeId>,
        &std::collections::BTreeSet<crate::ir::NodeId>,
    ) -> bool,
{
    use crate::ir::{ElemTy, NodeId, Op};
    use crate::monoid::const_i64;
    let res = |mut nid: NodeId, al: &std::collections::BTreeMap<NodeId, NodeId>| {
        for _ in 0..32 {
            if let Some(&n) = al.get(&nid) {
                nid = n;
            } else {
                break;
            }
        }
        nid
    };
    let (mut low8, breg) = (
        std::collections::BTreeSet::new(),
        &func.regions[plan.theta_body],
    );
    let (mut regs, mut al) = (vec![plan.theta_body], body_aliases.clone());
    let mut ri = 0usize;
    while ri < regs.len() {
        let reg = &func.regions[regs[ri]];
        ri += 1;
        for &nid in &reg.nodes {
            if let Op::Gamma {
                inputs, branches, ..
            } = &func.nodes[nid].op
            {
                for &br in branches {
                    for (k, &inp) in inputs.iter().enumerate() {
                        if !func.nodes[inp].ty.is_mem_token()
                            && let Some(&ba) = func.regions[br].arguments.get(k)
                        {
                            al.insert(ba, res(inp, &al));
                        }
                    }
                    regs.push(br);
                }
            }
        }
    }
    let clean_ze = zero_ext_nodes.clone();
    for &slot in &plan.mut_slots {
        let arg = breg.arguments[slot];
        if func.nodes[arg].ty != ElemTy::U8 {
            continue;
        }
        let (mut trk, mut safe, mut ops) =
            (std::collections::BTreeSet::from([arg]), true, Vec::new());
        while safe {
            let prev = trk.len();
            for &rid in &regs {
                for &nid in &func.regions[rid].nodes {
                    let nd = &func.nodes[nid];
                    match &nd.op {
                        Op::Gamma { pred, .. } => {
                            if trk.contains(&res(*pred, &al)) {
                                safe = false;
                            }
                        }
                        Op::Project { owner, index } => {
                            if let Op::Gamma { branches, .. } = &func.nodes[*owner].op
                                && branches.iter().any(|&br| {
                                    func.regions[br]
                                        .results
                                        .get(*index)
                                        .is_some_and(|&r| trk.contains(&res(r, &al)))
                                })
                            {
                                trk.insert(nid);
                            }
                        }
                        _ => {
                            ops.clear();
                            nd.op.operands(&mut ops);
                            if !ops.iter().any(|&o| trk.contains(&res(o, &al))) {
                                continue;
                            }
                            match nd.op {
                                Op::Shl(_, r)
                                    if nd.ty == ElemTy::U8
                                        && !trk.contains(&res(r, &al))
                                        && matches!(const_i64(func, res(r, &al)), Some(0..=7)) =>
                                {
                                    trk.insert(nid);
                                }
                                Op::BitOr(_, _) | Op::BitXor(_, _) if nd.ty == ElemTy::U8 => {
                                    trk.insert(nid);
                                }
                                Op::BitAnd(a, b) if nd.ty == ElemTy::U8 => {
                                    let (ra, rb) = (res(a, &al), res(b, &al));
                                    let other = match (trk.contains(&ra), trk.contains(&rb)) {
                                        (true, false) => rb,
                                        (false, true) => ra,
                                        _ => {
                                            safe = false;
                                            break;
                                        }
                                    };
                                    safe &= is_ze_u8(other, &al, &clean_ze);
                                }
                                _ => safe = false,
                            }
                        }
                    }
                    if !safe {
                        break;
                    }
                }
                if !safe {
                    break;
                }
            }
            if trk.len() == prev {
                break;
            }
        }
        if safe
            && !trk.contains(&res(breg.results[0], &al))
            && (0..breg.arguments.len()).all(|s| {
                s == slot
                    || breg
                        .results
                        .get(s + 1)
                        .is_none_or(|&r| !trk.contains(&res(r, &al)))
            })
        {
            for nid in trk {
                zero_ext_nodes.remove(&nid);
                low8.insert(nid);
            }
        }
    }
    low8
}
