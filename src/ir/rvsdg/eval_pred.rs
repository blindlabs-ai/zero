use crate::ir::lattice::{
    CmpKind, NodeId, ReducedState, TOP_HI, TOP_LO, ValueDomain, eval_dbm_cmp,
};

use super::{ElemTy, Function, Op};

impl Function {
    /// Evaluates a boolean/predicate SSA node under `state`, combining interval,
    /// congruence, and relational DBM bounds through `Cmp`, `BitNot`, `BitAnd`,
    /// `BitOr`, `Select`, and boolean `Cast`.
    #[must_use]
    pub fn eval_rel_bool(&self, state: &ReducedState, id: NodeId) -> Option<bool> {
        self.eval_rel_bool_rec(state, id, 0)
    }

    fn eval_rel_bool_rec(&self, state: &ReducedState, id: NodeId, depth: u8) -> Option<bool> {
        let d = state.domain(id);
        if d.is_const() == Some(0) {
            return Some(false);
        }
        if !d.is_empty() && !d.contains(0) {
            return Some(true);
        }
        if depth >= 8 {
            return None;
        }
        let node = self.nodes.get(id)?;
        match node.op {
            Op::Cmp(k, a, b) => {
                let da = state.domain(a);
                let db = state.domain(b);
                let eff_k = if k.is_unsigned()
                    && ((da.is_nonneg() && db.is_nonneg()) || (da.hi < 0 && db.hi < 0))
                {
                    k.as_signed()
                } else {
                    k
                };
                let dbm_safe = if k.is_unsigned() {
                    eff_k != k
                } else if matches!(k, CmpKind::Eq | CmpKind::Ne) {
                    (da.is_nonneg() && db.is_nonneg())
                        || (da.hi <= i128::from(i64::MAX) && db.hi <= i128::from(i64::MAX))
                } else {
                    da.hi <= i128::from(i64::MAX)
                        && db.hi <= i128::from(i64::MAX)
                        && da.lo >= i128::from(i64::MIN)
                        && db.lo >= i128::from(i64::MIN)
                };
                if dbm_safe {
                    eval_dbm_cmp(&state.dbm, eff_k, a, b)
                } else {
                    None
                }
            }
            Op::BitNot(x)
                if node.ty == ElemTy::Bool
                    && self.nodes.get(x).is_some_and(|n| n.ty == ElemTy::Bool) =>
            {
                self.eval_rel_bool_rec(state, x, depth + 1).map(|v| !v)
            }
            Op::BitAnd(a, b) => match (
                self.eval_rel_bool_rec(state, a, depth + 1),
                self.eval_rel_bool_rec(state, b, depth + 1),
            ) {
                (Some(false), _) | (_, Some(false)) => Some(false),
                (Some(true), Some(true))
                    if node.ty == ElemTy::Bool
                        && self.nodes.get(a).is_some_and(|n| n.ty == ElemTy::Bool)
                        && self.nodes.get(b).is_some_and(|n| n.ty == ElemTy::Bool) =>
                {
                    Some(true)
                }
                _ => None,
            },
            Op::BitOr(a, b) => match (
                self.eval_rel_bool_rec(state, a, depth + 1),
                self.eval_rel_bool_rec(state, b, depth + 1),
            ) {
                (Some(true), _) | (_, Some(true)) => Some(true),
                (Some(false), Some(false)) => Some(false),
                _ => None,
            },
            Op::Select { cond, t_val, f_val } => {
                match self.eval_rel_bool_rec(state, cond, depth + 1) {
                    Some(true) => self.eval_rel_bool_rec(state, t_val, depth + 1),
                    Some(false) => self.eval_rel_bool_rec(state, f_val, depth + 1),
                    None => {
                        let rt = self.eval_rel_bool_rec(state, t_val, depth + 1);
                        let rf = self.eval_rel_bool_rec(state, f_val, depth + 1);
                        if rt.is_some() && rt == rf { rt } else { None }
                    }
                }
            }
            Op::Cast { val, .. } if self.nodes.get(val).is_some_and(|n| n.ty == ElemTy::Bool) => {
                self.eval_rel_bool_rec(state, val, depth + 1)
            }
            _ => None,
        }
    }

    /// Canonical predicate refinement over `ReducedState`, handling `Cmp`
    /// (including `Sub(x, y) cmp c`), `BitNot`, `BitAnd`, `BitOr`, short-circuit
    /// `Select` conjunctions/disjunctions, and boolean `Cast`.
    pub fn refine_pred_state(&self, state: &mut ReducedState, pred: NodeId, truth: bool) {
        self.refine_pred_state_rec(state, pred, truth, 0);
    }

    fn refine_sub_cmp_dbm(
        &self,
        state: &mut ReducedState,
        eff: CmpKind,
        sub_node: NodeId,
        c: i128,
    ) {
        let Some(node) = self.nodes.get(sub_node) else {
            return;
        };
        let Op::Sub(x, y) = node.op else {
            return;
        };
        if !node.ty.is_int() {
            return;
        }
        let nat = node.ty.natural_domain();
        if matches!(eff, CmpKind::Eq) && (c < nat.lo || c > nat.hi) {
            return;
        }
        let dx = state.domain(x);
        let dy = state.domain(y);
        let (Some(lo128), Some(hi128)) = (dx.lo.checked_sub(dy.hi), dx.hi.checked_sub(dy.lo))
        else {
            return;
        };
        let no_wrap = lo128 >= nat.lo && hi128 <= nat.hi;
        if !no_wrap {
            return;
        }
        let ok = match eff {
            CmpKind::Lt => state.dbm.add_constraint(x, y, c - 1),
            CmpKind::Le => state.dbm.add_constraint(x, y, c),
            CmpKind::Gt => state.dbm.add_constraint(y, x, -c - 1),
            CmpKind::Ge => state.dbm.add_constraint(y, x, -c),
            CmpKind::Eq => state.dbm.add_constraint(x, y, c) && state.dbm.add_constraint(y, x, -c),
            _ => true,
        };
        if !ok {
            state.reachable = false;
        }
    }

    fn refine_pred_state_rec(
        &self,
        state: &mut ReducedState,
        pred: NodeId,
        truth: bool,
        depth: u8,
    ) {
        if state.is_bottom() || depth > 12 {
            return;
        }
        let pred_ty = self.nodes.get(pred).map(|n| n.ty);
        if truth {
            let d = state.domain(pred);
            if d.is_const() == Some(0) {
                state.reachable = false;
                return;
            }
            if pred_ty == Some(ElemTy::Bool) {
                state.meet_domain(pred, ValueDomain::exact(1));
            } else if d.lo == 0 {
                state.meet_domain(pred, ValueDomain::range(1, d.hi));
            }
        } else {
            state.meet_domain(pred, ValueDomain::exact(0));
        }
        if state.is_bottom() {
            return;
        }
        let Some(node) = self.nodes.get(pred) else {
            return;
        };
        match node.op {
            Op::Cmp(k, a, b) => {
                state.refine_cmp(k, a, b, truth);
                if state.is_bottom() {
                    return;
                }
                let raw_eff = if truth { k } else { k.negate() };
                let da = state.domain(a);
                let db = state.domain(b);
                let both_signed_range = da.lo >= i128::from(i64::MIN)
                    && da.hi <= i128::from(i64::MAX)
                    && db.lo >= i128::from(i64::MIN)
                    && db.hi <= i128::from(i64::MAX);
                let (eff, dbm_safe) = if raw_eff.is_unsigned() {
                    if (da.is_nonneg() && db.is_nonneg() && da.hi <= TOP_HI && db.hi <= TOP_HI)
                        || (da.hi < 0 && db.hi < 0 && da.lo >= TOP_LO && db.lo >= TOP_LO)
                    {
                        (raw_eff.as_signed(), true)
                    } else {
                        (raw_eff, false)
                    }
                } else if matches!(raw_eff, CmpKind::Eq | CmpKind::Ne) {
                    let same_repr =
                        (da.is_nonneg() && db.is_nonneg() && da.hi <= TOP_HI && db.hi <= TOP_HI)
                            || both_signed_range;
                    (raw_eff, same_repr)
                } else {
                    (raw_eff, both_signed_range)
                };
                if dbm_safe {
                    if let Some(c) = db.is_const() {
                        self.refine_sub_cmp_dbm(state, eff, a, c);
                    } else if let Some(c) = da.is_const() {
                        self.refine_sub_cmp_dbm(state, eff.flip(), b, c);
                    }
                }
            }
            Op::BitNot(x)
                if node.ty == ElemTy::Bool
                    && self.nodes.get(x).is_some_and(|n| n.ty == ElemTy::Bool) =>
            {
                self.refine_pred_state_rec(state, x, !truth, depth + 1);
            }
            Op::BitAnd(a, b) if truth => {
                self.refine_pred_state_rec(state, a, true, depth + 1);
                self.refine_pred_state_rec(state, b, true, depth + 1);
            }
            Op::BitOr(a, b) if !truth => {
                self.refine_pred_state_rec(state, a, false, depth + 1);
                self.refine_pred_state_rec(state, b, false, depth + 1);
            }
            Op::BitAnd(a, b) | Op::BitOr(a, b)
                if matches!(node.op, Op::BitOr(..))
                    || (node.ty == ElemTy::Bool
                        && self.nodes.get(a).is_some_and(|n| n.ty == ElemTy::Bool)
                        && self.nodes.get(b).is_some_and(|n| n.ty == ElemTy::Bool)) =>
            {
                let mut s1 = state.clone();
                let mut s2 = state.clone();
                self.refine_pred_state_rec(&mut s1, a, truth, depth + 1);
                self.refine_pred_state_rec(&mut s2, b, truth, depth + 1);
                *state = s1.join(&s2);
            }
            Op::Select { cond, t_val, f_val } => {
                let t_zero = state.domain(t_val).is_const() == Some(0);
                let f_zero = state.domain(f_val).is_const() == Some(0);
                let t_one = state.domain(t_val).is_const() == Some(1);
                let f_one = state.domain(f_val).is_const() == Some(1);
                if truth && f_zero {
                    self.refine_pred_state_rec(state, cond, true, depth + 1);
                    self.refine_pred_state_rec(state, t_val, true, depth + 1);
                } else if truth && t_zero {
                    self.refine_pred_state_rec(state, cond, false, depth + 1);
                    self.refine_pred_state_rec(state, f_val, true, depth + 1);
                } else if !truth && f_one {
                    self.refine_pred_state_rec(state, cond, true, depth + 1);
                    self.refine_pred_state_rec(state, t_val, false, depth + 1);
                } else if !truth && t_one {
                    self.refine_pred_state_rec(state, cond, false, depth + 1);
                    self.refine_pred_state_rec(state, f_val, false, depth + 1);
                } else {
                    let mut s1 = state.clone();
                    self.refine_pred_state_rec(&mut s1, cond, true, depth + 1);
                    self.refine_pred_state_rec(&mut s1, t_val, truth, depth + 1);
                    let mut s2 = state.clone();
                    self.refine_pred_state_rec(&mut s2, cond, false, depth + 1);
                    self.refine_pred_state_rec(&mut s2, f_val, truth, depth + 1);
                    *state = s1.join(&s2);
                }
            }
            Op::Cast { val, .. } if self.nodes.get(val).is_some_and(|n| n.ty == ElemTy::Bool) => {
                self.refine_pred_state_rec(state, val, truth, depth + 1);
            }
            _ => {}
        }
    }
}
