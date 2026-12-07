//! Shared token, snapshot, and `kernel_fe` helpers delegating RVSDG emission to `crate::fe::builder`.

use std::collections::BTreeMap;

use crate::fe::FrontendError;
use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId, ValueDomain};

pub(crate) use crate::fe::builder::{
    PartialOp, RvsdgEmit, canonical_slice_len, const_int_through_cast, next_unique_alias_group,
};

/// Advances past a quoted string literal (`"..."`), handling backslash escapes.
pub(crate) fn skip_quoted_str(b: &[u8], mut i: usize) -> usize {
    while i < b.len() {
        if b[i] == b'\\' {
            i = (i + 2).min(b.len());
        } else if b[i] == b'"' {
            return i + 1;
        } else {
            i += 1;
        }
    }
    b.len()
}

pub(super) fn new_gamma_pair(func: &mut Function, reg: RegionId) -> [RegionId; 2] {
    func.new_gamma_pair(reg)
}

pub(super) fn emit_theta_projs(
    func: &mut Function,
    reg: RegionId,
    inputs: Vec<NodeId>,
    body: RegionId,
    tys: &[ElemTy],
) -> Vec<NodeId> {
    func.emit_theta_projs(reg, inputs, body, tys)
}

pub(super) fn add_buf_param(
    func: &mut Function,
    name: &str,
    mutable: bool,
    elem: ElemTy,
    len: Option<usize>,
    ov: Option<ValueDomain>,
) -> u8 {
    func.add_buf_param(name, mutable, elem, len, ov)
}

pub(super) fn push_cast(func: &mut Function, r: RegionId, val: NodeId, to: ElemTy) -> NodeId {
    func.cast(r, val, to)
}

pub(super) fn push_load_guarded(
    func: &mut Function,
    r: RegionId,
    mem: NodeId,
    buf: u8,
    elem: ElemTy,
    chk: NodeId,
) -> NodeId {
    func.load_guarded(r, mem, buf, elem, chk)
}

pub(super) fn push_store_guarded(
    func: &mut Function,
    r: RegionId,
    mem: &mut NodeId,
    buf: u8,
    chk: NodeId,
    val: NodeId,
) {
    let _ = func.store_guarded(r, mem, buf, chk, val);
}

pub(super) trait SnapEntry<B: Clone>: Sized {
    fn keep_var(b: &B) -> bool;
    fn val_node(&self) -> NodeId;
    fn elem_ty(&self) -> ElemTy;
    fn bind_var(&self, vars: &mut BTreeMap<String, B>, node: NodeId);
}

pub(super) fn seed_snap<B: Clone, S: SnapEntry<B>>(
    func: &mut Function,
    r: RegionId,
    vars: &BTreeMap<String, B>,
    snap: &[S],
) -> (BTreeMap<String, B>, NodeId, Vec<NodeId>) {
    let mut bv: BTreeMap<_, _> = vars
        .iter()
        .filter(|(_, b)| S::keep_var(b))
        .map(|(k, b)| (k.clone(), b.clone()))
        .collect();
    let mut args = Vec::with_capacity(snap.len() + 1);
    for item in snap {
        let a = func.add_region_arg(r, item.elem_ty(), None);
        item.bind_var(&mut bv, a);
        args.push(a);
    }
    let m = func.add_region_arg(r, ElemTy::MemToken, None);
    args.push(m);
    (bv, m, args)
}

pub(super) fn emit_gamma_snap<B: Clone, S: SnapEntry<B>>(
    func: &mut Function,
    reg: RegionId,
    pred: NodeId,
    snap: &[S],
    brs: [RegionId; 2],
    mut tys: Vec<ElemTy>,
    vars: &mut BTreeMap<String, B>,
    mem: &mut NodeId,
) -> Vec<NodeId> {
    let mut inputs: Vec<NodeId> = snap.iter().map(S::val_node).collect();
    inputs.push(*mem);
    if tys.is_empty() {
        tys = snap.iter().map(S::elem_ty).collect();
        tys.push(ElemTy::MemToken);
    }
    let op = Op::Gamma {
        pred,
        inputs,
        branches: brs.to_vec(),
        output_tys: tys.clone(),
    };
    let projs = crate::fe::builder::push_projs(func, reg, op, &tys);
    for (item, &proj) in snap.iter().zip(&projs) {
        item.bind_var(vars, proj);
    }
    *mem = projs[snap.len()];
    projs
}

pub(super) fn range_cmp(unsigned: bool, incl: bool) -> CmpKind {
    match (unsigned, incl) {
        (true, false) => CmpKind::Ult,
        (true, true) => CmpKind::Ule,
        (false, false) => CmpKind::Lt,
        (false, true) => CmpKind::Le,
    }
}

#[derive(Clone, Debug)]
pub(super) enum Binding {
    Scalar(NodeId, ElemTy),
    Buf(u8, ElemTy, Option<usize>),
    Struct(String, Vec<(String, NodeId, ElemTy)>),
}

#[derive(Clone, Debug)]
pub(super) enum ExprVal {
    Scalar(NodeId, ElemTy),
    Tuple(Vec<(NodeId, ElemTy)>),
    Struct(String, Vec<(String, NodeId, ElemTy)>),
    Unit,
}

impl ExprVal {
    pub(super) fn scalar(&self) -> Result<(NodeId, ElemTy), FrontendError> {
        match self {
            Self::Scalar(n, t) => Ok((*n, *t)),
            _ => Err(FrontendError::new("expected scalar expression")),
        }
    }
}

pub(super) type SnapItem = (
    String,
    Option<(String, String, usize, usize)>,
    NodeId,
    ElemTy,
);
pub(super) type Snap = Vec<SnapItem>;

impl SnapEntry<Binding> for SnapItem {
    fn keep_var(b: &Binding) -> bool {
        matches!(b, Binding::Buf(..))
    }
    fn val_node(&self) -> NodeId {
        self.2
    }
    fn elem_ty(&self) -> ElemTy {
        self.3
    }
    fn bind_var(&self, vars: &mut BTreeMap<String, Binding>, node: NodeId) {
        match &self.1 {
            None => {
                vars.insert(self.0.clone(), Binding::Scalar(node, self.3));
            }
            Some((sname, fname, idx, total)) => {
                let entry = vars.entry(self.0.clone()).or_insert_with(|| {
                    Binding::Struct(sname.clone(), vec![(String::new(), 0, ElemTy::I64); *total])
                });
                if let Binding::Struct(_, fields) = entry
                    && *idx < fields.len()
                {
                    fields[*idx] = (fname.clone(), node, self.3);
                }
            }
        }
    }
}

pub(super) fn snap_vars(vars: &BTreeMap<String, Binding>) -> Snap {
    let mut out = Vec::new();
    for (k, b) in vars {
        match b {
            Binding::Scalar(n, t) => out.push((k.clone(), None, *n, *t)),
            Binding::Struct(sname, fields) => {
                let total = fields.len();
                for (idx, (fname, n, t)) in fields.iter().enumerate() {
                    out.push((
                        k.clone(),
                        Some((sname.clone(), fname.clone(), idx, total)),
                        *n,
                        *t,
                    ));
                }
            }
            Binding::Buf(..) => {}
        }
    }
    out
}

pub(super) fn binop_guarded(
    func: &mut Function,
    reg: RegionId,
    mem: &mut NodeId,
    base_guard: Option<NodeId>,
    op: &str,
    a: NodeId,
    b: NodeId,
    ty: ElemTy,
) -> Result<NodeId, FrontendError> {
    let guard = if matches!(op, "/" | "%") {
        base_guard
    } else if matches!(op, "<<" | ">>") {
        func.bitmask_shift_guard(reg, mem, b, ty).or(base_guard)
    } else {
        None
    };
    let (ir, ot) = try_binop_ir(op, a, b, ty)
        .ok_or_else(|| FrontendError::new(format!("unsupported op `{op}`")))?;
    let id = func.push_node(reg, ot, ir);
    if let Some(g) = guard
        && crate::ir::util::is_valid_guard_node(func, g)
    {
        func.bind_proof_guard(reg, id, g);
    }
    Ok(id)
}

pub(super) fn snap_out_vars(
    snap: &Snap,
    vars: &BTreeMap<String, Binding>,
    mem: NodeId,
) -> Vec<NodeId> {
    let mut out: Vec<NodeId> = snap
        .iter()
        .map(|(k, sub, ..)| match (&vars[k], sub) {
            (Binding::Scalar(n, _), None) => *n,
            (Binding::Struct(_, fields), Some((_, _, idx, _))) => fields[*idx].1,
            _ => unreachable!(),
        })
        .collect();
    out.push(mem);
    out
}

/// Casts `n` to `to` if its element type differs.
pub(crate) fn coerce_node(func: &mut Function, region: RegionId, n: NodeId, to: ElemTy) -> NodeId {
    func.coerce(region, n, to)
}

/// Normalizes `n` (of type `ty`) to `ElemTy::Bool` (`n != 0`, or `n == 0` when `invert`).
pub(crate) fn ensure_bool(
    func: &mut Function,
    region: RegionId,
    n: NodeId,
    ty: ElemTy,
    invert: bool,
) -> NodeId {
    func.ensure_bool(region, n, ty, invert)
}

/// Emits an `Op::BoundsCheck` against a static length or canonical slice length.
pub(crate) fn emit_bounds_check(
    func: &mut Function,
    reg: RegionId,
    buf: u8,
    slen: Option<usize>,
    idx: NodeId,
    coerce_idx: bool,
) -> NodeId {
    let idx = if coerce_idx {
        func.coerce(reg, idx, ElemTy::U64)
    } else {
        idx
    };
    let len = match slen {
        Some(n) => func.ci(reg, ElemTy::U64, n as i64),
        None => canonical_slice_len(func, buf),
    };
    func.bounds_check_len(reg, idx, len)
}

/// Maps a binary operator token to `(Op, result_ty)`.
pub(crate) fn try_binop_ir(op: &str, a: NodeId, b: NodeId, ty: ElemTy) -> Option<(Op, ElemTy)> {
    let u = ty.is_unsigned();
    Some(match op {
        "+" => (Op::Add(a, b), ty),
        "-" => (Op::Sub(a, b), ty),
        "*" => (Op::Mul(a, b), ty),
        "/" => (Op::Div(a, b), ty),
        "%" => (Op::Rem(a, b), ty),
        "&" => (Op::BitAnd(a, b), ty),
        "|" => (Op::BitOr(a, b), ty),
        "^" => (Op::BitXor(a, b), ty),
        "<<" => (Op::Shl(a, b), ty),
        ">>" => (if u { Op::Ushr(a, b) } else { Op::Shr(a, b) }, ty),
        "==" => (Op::Cmp(CmpKind::Eq, a, b), ElemTy::Bool),
        "!=" => (Op::Cmp(CmpKind::Ne, a, b), ElemTy::Bool),
        "<" => (
            Op::Cmp(if u { CmpKind::Ult } else { CmpKind::Lt }, a, b),
            ElemTy::Bool,
        ),
        "<=" => (
            Op::Cmp(if u { CmpKind::Ule } else { CmpKind::Le }, a, b),
            ElemTy::Bool,
        ),
        ">" => (
            Op::Cmp(if u { CmpKind::Ugt } else { CmpKind::Gt }, a, b),
            ElemTy::Bool,
        ),
        ">=" => (
            Op::Cmp(if u { CmpKind::Uge } else { CmpKind::Ge }, a, b),
            ElemTy::Bool,
        ),
        _ => return None,
    })
}

/// Emits saturating arithmetic (`saturating_add`/`saturating_sub`/`saturating_mul`).
pub(crate) fn emit_saturating_op(
    func: &mut Function,
    region: RegionId,
    method: &str,
    ty: ElemTy,
    a: NodeId,
    b: NodeId,
) -> NodeId {
    func.emit_saturating_op(region, method, ty, a, b)
}

/// Emits a guarded `Gamma` for a partial op (`checked_div`/`rem`/`shl`/`shr`).
pub(crate) fn emit_guarded_partial_gamma(
    func: &mut Function,
    region: RegionId,
    cond: NodeId,
    a: NodeId,
    b: NodeId,
    ty: ElemTy,
    kind: PartialOp,
    mem: &mut NodeId,
) -> NodeId {
    func.emit_guarded_partial_gamma(region, mem, cond, a, b, ty, kind)
}

/// Emits `SafetyAssert(BufferBounds)` proving `lhs <= rhs` unless structurally redundant.
pub(crate) fn emit_subslice_bound_assert(
    func: &mut Function,
    region: RegionId,
    buf: u8,
    lhs: NodeId,
    rhs: NodeId,
    mem: &mut NodeId,
) {
    func.sassert_subslice_bound(region, mem, buf, lhs, rhs);
}

/// Emits a `ShiftBounds` safety assert when `shift_node` is bounded by a mask or unsigned rem.
pub(crate) fn bitmask_shift_guard(
    func: &mut Function,
    region: RegionId,
    shift_node: NodeId,
    lhs_ty: ElemTy,
    mem: &mut NodeId,
) -> Option<NodeId> {
    func.bitmask_shift_guard(region, mem, shift_node, lhs_ty)
}

/// Emits Euclidean division or remainder (`div_euclid` / `rem_euclid`), coercing
/// both operands to `ty` and preserving `guard` on emitted `Op::Div`/`Op::Rem` nodes.
pub(crate) fn emit_euclid_div_rem(
    f: &mut Function,
    r: RegionId,
    ty: ElemTy,
    lhs_raw: NodeId,
    rhs_raw: NodeId,
    is_div: bool,
    guard: Option<NodeId>,
) -> NodeId {
    let lhs = coerce_node(f, r, lhs_raw, ty);
    let rhs = coerce_node(f, r, rhs_raw, ty);
    let emit_guarded = |f: &mut Function, op: Op| -> NodeId {
        let id = f.op(r, ty, op);
        if let Some(g) = guard {
            f.bind_guard_if_valid(r, id, g);
        }
        id
    };
    if ty.is_unsigned() || !ty.is_int() {
        return emit_guarded(
            f,
            if is_div {
                Op::Div(lhs, rhs)
            } else {
                Op::Rem(lhs, rhs)
            },
        );
    }
    let rem_id = emit_guarded(f, Op::Rem(lhs, rhs));
    let zero = f.ci(r, ty, 0);
    let r_neg = f.cmp(r, CmpKind::Lt, rem_id, zero);
    let b_neg = f.cmp(r, CmpKind::Lt, rhs, zero);
    if is_div {
        let div_id = emit_guarded(f, Op::Div(lhs, rhs));
        let one = f.ci(r, ty, 1);
        let q_minus_1 = f.op(r, ty, Op::Sub(div_id, one));
        let q_plus_1 = f.op(r, ty, Op::Add(div_id, one));
        let adj = f.sel(r, ty, b_neg, q_plus_1, q_minus_1);
        f.sel(r, ty, r_neg, adj, div_id)
    } else {
        let r_plus_b = f.op(r, ty, Op::Add(rem_id, rhs));
        let r_minus_b = f.op(r, ty, Op::Sub(rem_id, rhs));
        let adj = f.sel(r, ty, b_neg, r_minus_b, r_plus_b);
        f.sel(r, ty, r_neg, adj, rem_id)
    }
}

/// Lowers IEEE-754 `f32`/`f64` `min`/`max` matching Rust (`minNum`/`maxNum`: `NaN` on LHS picks RHS, `(-0.0, +0.0)` preserves LHS).
pub(super) fn emit_float_minmax(
    func: &mut Function,
    reg: RegionId,
    a: NodeId,
    b: NodeId,
    ty: ElemTy,
    is_min: bool,
) -> NodeId {
    let cmp_k = if is_min { CmpKind::Lt } else { CmpKind::Gt };
    let ord = func.op(reg, ElemTy::Bool, Op::Cmp(cmp_k, b, a));
    let nan = func.op(reg, ElemTy::Bool, Op::Cmp(CmpKind::Ne, a, a));
    let pick_b = func.op(reg, ElemTy::Bool, Op::BitOr(ord, nan));
    func.sel(reg, ty, pick_b, b, a)
}

/// Lowers IEEE-754 `f32`/`f64` `clamp(x, lo, hi)` matching Rust (`NaN` input propagates `NaN`, `-0.0` vs `+0.0` preserves `x`).
pub(super) fn emit_float_clamp(
    func: &mut Function,
    reg: RegionId,
    x: NodeId,
    lo: NodeId,
    hi: NodeId,
    ty: ElemTy,
) -> NodeId {
    [(CmpKind::Gt, hi), (CmpKind::Lt, lo)]
        .into_iter()
        .fold(x, |acc, (k, bound)| {
            let cond = func.cmp(reg, k, x, bound);
            func.sel(reg, ty, cond, bound, acc)
        })
}
