//! Node-level safety checks, DBM transfer helpers, and `Op::Select` evaluation.

use crate::ir::{
    BufAccess, CmpKind, DangerSignal, Node, NodeId, ObligationKind, Op, ProofHint, ReducedState,
    TOP_HI, ValueDomain, wrap_domain_to_ty,
};

use super::FixpointCtx;
use super::widen::{is_dbm_int_var, is_tracked_in_dbm};

pub(super) use crate::ir::util::euclidean_rem_range;

impl<'a> FixpointCtx<'a> {
    fn in_entry_scope(&self, id: NodeId) -> bool {
        let r = self.cur_reg;
        self.func.nodes[id].region != r
            || matches!(self.func.nodes[id].op, Op::RegionArg { region, .. } if region == r)
    }

    fn dbm_hint(&self, lhs: NodeId, rhs: NodeId, max_diff: i128) -> ProofHint {
        if self.in_entry_scope(lhs) && self.in_entry_scope(rhs) {
            ProofHint::DbmDiff { lhs, rhs, max_diff }
        } else {
            ProofHint::IntervalBounds
        }
    }

    pub(super) fn add_minmax_dbm(
        &self,
        st: &mut ReducedState,
        id: NodeId,
        (a, b): (NodeId, NodeId),
        is_min: bool,
    ) {
        if !is_dbm_int_var(self.func, id) {
            return;
        }
        for x in [a, b] {
            if is_dbm_int_var(self.func, x) {
                let (l, r) = if is_min { (id, x) } else { (x, id) };
                let _ = st.dbm.add_constraint(l, r, 0);
            }
        }
    }

    pub(super) fn check_add_sub_overflow(
        &mut self,
        node: &Node,
        (a, b): (NodeId, NodeId),
        is_sub: bool,
        st: &ReducedState,
    ) -> Result<(), DangerSignal> {
        if !(node.checked_overflow && self.check_obs && node.ty.is_int()) {
            return Ok(());
        }
        let ((da, db), nat) = ((st.domain(a), st.domain(b)), node.ty.natural_domain());
        let (lo_opt, hi_opt) = if is_sub {
            (da.lo.checked_sub(db.hi), da.hi.checked_sub(db.lo))
        } else {
            (da.lo.checked_add(db.lo), da.hi.checked_add(db.hi))
        };
        let (Some(lo128), Some(hi128)) = (lo_opt, hi_opt) else {
            return Err(DangerSignal::FaultOverflow { node: node.id });
        };
        let matched_len = if !is_sub && db.is_const() == Some(1) && da.lo >= 0 {
            self.buf_len_nodes.values().find_map(|lens| {
                lens.iter()
                    .copied()
                    .find(|&ln| st.dbm.diff_bound(a, ln).is_some_and(|c| c <= -1))
            })
        } else {
            None
        };
        let dbm_sub_ok = is_sub
            && !da.is_empty()
            && !db.is_empty()
            && da.lo >= 0
            && db.lo >= 0
            && da.hi <= nat.hi
            && nat.lo <= 0
            && st.dbm.diff_bound(b, a).is_some_and(|k| k <= 0);
        let euclid_ok = is_sub && euclidean_rem_range(self.func, st, node).is_some();
        if matched_len.is_none() && !dbm_sub_ok && !euclid_ok && (lo128 < nat.lo || hi128 > nat.hi)
        {
            return Err(DangerSignal::FaultOverflow { node: node.id });
        }
        let hint = if let Some(ln) = matched_len {
            self.dbm_hint(a, ln, -1)
        } else if dbm_sub_ok {
            self.dbm_hint(b, a, 0)
        } else {
            ProofHint::IntervalBounds
        };
        let kind = ObligationKind::IntegerOverflow {
            signed: node.ty.is_signed(),
            bits: node.ty.bits(),
        };
        self.rec_ob(node.id, kind, hint);
        Ok(())
    }

    pub(super) fn record_add_sub_dbm(
        &self,
        node: &Node,
        (a, b): (NodeId, NodeId),
        is_sub: bool,
        st: &mut ReducedState,
    ) {
        if !node.ty.is_int() {
            return;
        }
        let ((da, db), nat) = ((st.domain(a), st.domain(b)), node.ty.natural_domain());
        let (base, db_base, off) = if !is_sub {
            if let Some(k) = db.is_const() {
                (a, da, k)
            } else if let Some(k) = da.is_const() {
                (b, db, k)
            } else {
                return;
            }
        } else if let Some(k) = db.is_const().and_then(i128::checked_neg) {
            (a, da, k)
        } else {
            return;
        };
        if is_dbm_int_var(self.func, base)
            && db_base.lo.checked_add(off).is_some_and(|lo| lo >= nat.lo)
            && db_base.hi.checked_add(off).is_some_and(|hi| hi <= nat.hi)
        {
            let _ = st.dbm.assign_offset(node.id, base, off);
        }
    }

    pub(super) fn check_mul_overflow(
        &mut self,
        node: &Node,
        (a, b): (NodeId, NodeId),
        st: &ReducedState,
    ) -> Result<(), DangerSignal> {
        if !(node.checked_overflow && self.check_obs && node.ty.is_int()) {
            return Ok(());
        }
        let ((da, db), nat) = ((st.domain(a), st.domain(b)), node.ty.natural_domain());
        let (mut lo, mut hi) = (i128::MAX, i128::MIN);
        for c in [
            da.lo.checked_mul(db.lo),
            da.lo.checked_mul(db.hi),
            da.hi.checked_mul(db.lo),
            da.hi.checked_mul(db.hi),
        ] {
            let Some(v) = c else {
                return Err(DangerSignal::FaultOverflow { node: node.id });
            };
            (lo, hi) = (lo.min(v), hi.max(v));
        }
        if lo < nat.lo || hi > nat.hi {
            return Err(DangerSignal::FaultOverflow { node: node.id });
        }
        let kind = ObligationKind::IntegerOverflow {
            signed: node.ty.is_signed(),
            bits: node.ty.bits(),
        };
        self.rec_ob(node.id, kind, ProofHint::IntervalBounds);
        Ok(())
    }

    pub(super) fn check_div_rem(
        &mut self,
        node: &Node,
        (a, b): (NodeId, NodeId),
        st: &ReducedState,
    ) -> Result<(), DangerSignal> {
        if !self.check_obs || node.ty.is_float() {
            return Ok(());
        }
        let (da, db) = (st.domain(a), st.domain(b));
        let min_neg1 =
            node.ty.is_signed() && da.contains(node.ty.natural_domain().lo) && db.contains(-1);
        if db.contains(0) || min_neg1 {
            return Err(DangerSignal::FaultDiv0 { node: node.id });
        }
        self.rec_ob(node.id, ObligationKind::DivZero, ProofHint::IntervalBounds);
        Ok(())
    }

    pub(super) fn check_shift(
        &mut self,
        node: &Node,
        b: NodeId,
        st: &ReducedState,
    ) -> Result<(), DangerSignal> {
        if !self.check_obs {
            return Ok(());
        }
        let (db, width) = (st.domain(b), node.ty.bits().max(1));
        if db.lo < 0 || db.hi >= i128::from(width) {
            return Err(DangerSignal::FaultShift {
                node: node.id,
                shift_lo: db.lo,
                shift_hi: db.hi,
                width,
            });
        }
        self.rec_ob(
            node.id,
            ObligationKind::ShiftBounds { width },
            ProofHint::IntervalBounds,
        );
        Ok(())
    }

    fn select_arms_independent(
        &self,
        st: &ReducedState,
        cond: NodeId,
        (t_val, f_val): (NodeId, NodeId),
        (t_dom, f_dom): (ValueDomain, ValueDomain),
    ) -> bool {
        let (tc, fc) = (t_dom.is_const().is_some(), f_dom.is_const().is_some());
        if tc && fc {
            return true;
        }
        let Op::Cmp(_, a, b) = self.func.nodes[cond].op else {
            return false;
        };
        let clean = |arm: NodeId, is_c: bool| {
            is_c || (arm != cond
                && arm != a
                && arm != b
                && !is_tracked_in_dbm(&st.dbm, arm)
                && ![a, b].into_iter().any(|op_arg| {
                    self.func
                        .nodes
                        .get(op_arg)
                        .is_some_and(|n| matches!(n.op, Op::Sub(x, y) if arm == x || arm == y))
                }))
        };
        clean(t_val, tc) && clean(f_val, fc)
    }

    pub(super) fn eval_select(
        &self,
        node: &Node,
        cond: NodeId,
        (t_val, f_val): (NodeId, NodeId),
        st: &mut ReducedState,
    ) -> ValueDomain {
        if let Some(truth) = self.func.eval_rel_bool(st, cond) {
            let chosen = if truth { t_val } else { f_val };
            if is_dbm_int_var(self.func, node.id) && is_tracked_in_dbm(&st.dbm, chosen) {
                let _ = st.dbm.assign_offset(node.id, chosen, 0);
            }
            return wrap_domain_to_ty(st.domain(chosen), node.ty);
        }
        let (t_dom, f_dom) = (st.domain(t_val), st.domain(f_val));
        let joined = if self.select_arms_independent(st, cond, (t_val, f_val), (t_dom, f_dom)) {
            t_dom.join(f_dom)
        } else {
            let (mut ts, mut fs) = (st.clone(), st.clone());
            self.func.refine_pred_state(&mut ts, cond, true);
            self.func.refine_pred_state(&mut fs, cond, false);
            match (ts.is_bottom(), fs.is_bottom()) {
                (false, false) => ts.domain(t_val).join(fs.domain(f_val)),
                (false, true) => ts.domain(t_val),
                (true, false) => fs.domain(f_val),
                (true, true) => ValueDomain::empty(),
            }
        };
        if let Op::Cmp(k, a, b) = self.func.nodes[cond].op {
            let lt = matches!(k, CmpKind::Lt | CmpKind::Le | CmpKind::Ult | CmpKind::Ule);
            let gt = matches!(k, CmpKind::Gt | CmpKind::Ge | CmpKind::Ugt | CmpKind::Uge);
            let is_min = (lt && t_val == a && f_val == b) || (gt && t_val == b && f_val == a);
            let is_max = (gt && t_val == a && f_val == b) || (lt && t_val == b && f_val == a);
            if is_min || is_max {
                self.add_minmax_dbm(st, node.id, (a, b), is_min);
            }
        }
        wrap_domain_to_ty(joined, node.ty)
    }

    pub(super) fn check_buf_access(
        &mut self,
        node: NodeId,
        buf: u8,
        idx: NodeId,
        is_write: bool,
        st: &ReducedState,
    ) -> Result<(), DangerSignal> {
        if !self.check_obs {
            return Ok(());
        }
        let bdecl = &self.func.bufs[usize::from(buf)];
        if is_write && bdecl.access != BufAccess::MutNoAlias {
            return Err(DangerSignal::FaultAlias {
                node,
                buf_a: buf,
                buf_b: buf,
                alias_group: bdecl.alias_group,
            });
        }
        let alloc = st.memory.allocs.get(&buf).copied();
        if !alloc.is_some_and(|a| a.alive) {
            let generation = alloc.map_or(0, |a| a.generation);
            return Err(DangerSignal::FaultUaf {
                node,
                buf,
                generation,
            });
        }
        let epoch_hint = if bdecl.pre_init {
            ProofHint::ShadowEpochInit { buf }
        } else {
            ProofHint::IntervalBounds
        };
        self.rec_ob(
            node,
            ObligationKind::BufferAlive { buf },
            epoch_hint.clone(),
        );
        let (d_idx, static_lim) = (st.domain(idx), bdecl.known_len());
        let len_nodes = self.buf_len_nodes.get(&buf).map_or(&[][..], Vec::as_slice);
        let mut oob_hint = static_lim.and_then(|cap| {
            let cap_i = i128::try_from(cap).unwrap_or(TOP_HI);
            (d_idx.lo >= 0 && d_idx.hi < cap_i).then_some(ProofHint::IntervalBounds)
        });
        let mut dbm_idx = idx;
        while let Op::BoundsCheck { idx: inner, .. } = self.func.nodes[dbm_idx].op {
            dbm_idx = inner;
        }
        if oob_hint.is_none() && d_idx.lo >= 0 {
            for &ln in len_nodes {
                if d_idx.hi < st.domain(ln).lo {
                    oob_hint = Some(ProofHint::IntervalBounds);
                    break;
                }
                if st.dbm.discharge_oob(dbm_idx, 1, ln) {
                    oob_hint = Some(self.dbm_hint(dbm_idx, ln, -1));
                    break;
                }
                if dbm_idx != idx && st.dbm.discharge_oob(idx, 1, ln) {
                    oob_hint = Some(self.dbm_hint(idx, ln, -1));
                    break;
                }
            }
        }
        let Some(hint) = oob_hint else {
            let limit = static_lim
                .and_then(|n| i128::try_from(n).ok())
                .or_else(|| len_nodes.first().map(|&n| st.domain(n).hi))
                .unwrap_or(0);
            return Err(DangerSignal::FaultOob {
                node,
                buf,
                idx_lo: d_idx.lo,
                idx_hi: d_idx.hi,
                limit,
            });
        };
        self.rec_ob(node, ObligationKind::BufferBounds { buf, k: 1 }, hint);
        if !is_write {
            let written = self
                .written_nodes
                .get(&buf)
                .is_some_and(|s| s.contains(&idx));
            let init_ok =
                alloc.is_some_and(|a| a.all_init || a.is_range_init(d_idx.lo, d_idx.hi) || written);
            if !init_ok {
                return Err(DangerSignal::FaultUninit {
                    node,
                    buf,
                    idx_lo: d_idx.lo,
                    idx_hi: d_idx.hi,
                });
            }
            self.rec_ob(node, ObligationKind::BufferInit { buf }, epoch_hint);
        }
        Ok(())
    }

    pub(super) fn check_bounds_pair(
        &mut self,
        node: NodeId,
        idx: NodeId,
        len: NodeId,
        st: &ReducedState,
    ) -> Result<(), DangerSignal> {
        if !self.check_obs {
            return Ok(());
        }
        let (di, dl) = (st.domain(idx), st.domain(len));
        let hint = if di.lo >= 0 && di.hi < dl.lo {
            Some(ProofHint::IntervalBounds)
        } else if di.lo >= 0 && st.dbm.discharge_oob(idx, 1, len) {
            Some(self.dbm_hint(idx, len, -1))
        } else {
            None
        };
        let Some(h) = hint else {
            return Err(DangerSignal::FaultOob {
                node,
                buf: 0,
                idx_lo: di.lo,
                idx_hi: di.hi,
                limit: dl.hi.max(0),
            });
        };
        self.rec_ob(node, ObligationKind::BufferBounds { buf: 0, k: 1 }, h);
        Ok(())
    }

    pub(super) fn check_safety_assert(
        &mut self,
        node: NodeId,
        cond: NodeId,
        kind: ObligationKind,
        st: &ReducedState,
    ) -> Result<(), DangerSignal> {
        let dc = st.domain(cond);
        if !dc.contains(0) || self.func.eval_rel_bool(st, cond) == Some(true) {
            let hint = match kind {
                ObligationKind::BufferInit { buf } | ObligationKind::BufferAlive { buf } => {
                    ProofHint::ShadowEpochInit { buf }
                }
                _ => ProofHint::IntervalBounds,
            };
            self.rec_ob(node, kind, hint);
            return Ok(());
        }
        Err(match kind {
            ObligationKind::DivZero => DangerSignal::FaultDiv0 { node },
            ObligationKind::ShiftBounds { width } => DangerSignal::FaultShift {
                node,
                shift_lo: dc.lo,
                shift_hi: dc.hi,
                width,
            },
            ObligationKind::IntegerOverflow { .. } => DangerSignal::FaultOverflow { node },
            ObligationKind::BufferBounds { buf, .. } => DangerSignal::FaultOob {
                node,
                buf,
                idx_lo: dc.lo,
                idx_hi: dc.hi,
                limit: 0,
            },
            ObligationKind::BufferInit { buf } => DangerSignal::FaultUninit {
                node,
                buf,
                idx_lo: 0,
                idx_hi: 0,
            },
            ObligationKind::BufferAlive { buf } => DangerSignal::FaultUaf {
                node,
                buf,
                generation: 0,
            },
            ObligationKind::NoAlias {
                buf_a,
                buf_b,
                alias_group,
            } => DangerSignal::FaultAlias {
                node,
                buf_a,
                buf_b,
                alias_group,
            },
            ObligationKind::ExplicitAssert => DangerSignal::TcbRefinementFailure {
                node,
                detail: "safety assertion could not be discharged".to_owned(),
            },
        })
    }
}
