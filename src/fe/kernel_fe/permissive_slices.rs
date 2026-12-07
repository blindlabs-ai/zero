//! Checked subslice, fixed-array, local `const`, and byte-order lowering helpers for `kernel_fe`.

use std::collections::BTreeMap;

use crate::fe::FrontendError;
use crate::ir::{
    BufAccess, CmpKind, ElemTy, Function, NodeId, ObligationKind, Op, RegionId, RegionKind,
};

use super::super::lexer::{
    Cur, PTy, Tok, analyze_type_tokens, find_top_level_sym, split_top_level, split_top_level_limit,
    split_top_level_range,
};
use super::super::shared::{
    RvsdgEmit, emit_subslice_bound_assert, emit_theta_projs, new_gamma_pair, push_load_guarded,
    push_store_guarded,
};
use super::{PVal, PermLowerer};

/// Evaluates an integer constant token slice using already-known `consts`.
pub(super) fn eval_const_toks(
    toks: &[Tok],
    consts: &BTreeMap<String, (i64, ElemTy)>,
) -> Option<i64> {
    let mut c = Cur::new(toks);
    let val = eval_const_expr(&mut c, consts, 0)?;
    (c.pos == c.toks.len()).then_some(val)
}

fn eval_const_expr(
    c: &mut Cur<'_>,
    consts: &BTreeMap<String, (i64, ElemTy)>,
    min_bp: u8,
) -> Option<i64> {
    let mut lhs = eval_const_prefix(c, consts)?;
    loop {
        if c.eat_k("as") {
            let ty = match analyze_type_tokens(&c.read_cast_type()) {
                PTy::Scalar(e) => e,
                _ => ElemTy::I64,
            };
            lhs = ty.cast_i64(lhs);
            continue;
        }
        let Some((op, l_bp, r_bp)) = c.peek_binop() else {
            break;
        };
        if l_bp < min_bp {
            break;
        }
        c.pos += 1;
        let rhs = eval_const_expr(c, consts, r_bp)?;
        lhs = match op.as_str() {
            "+" => lhs.wrapping_add(rhs),
            "-" => lhs.wrapping_sub(rhs),
            "*" => lhs.wrapping_mul(rhs),
            "/" => (rhs != 0).then(|| lhs.wrapping_div(rhs))?,
            "%" => (rhs != 0).then(|| lhs.wrapping_rem(rhs))?,
            "&" => lhs & rhs,
            "|" => lhs | rhs,
            "^" => lhs ^ rhs,
            "<<" => lhs.wrapping_shl(rhs as u32),
            ">>" => lhs.wrapping_shr(rhs as u32),
            _ => return None,
        };
    }
    Some(lhs)
}

fn eval_const_prefix(c: &mut Cur<'_>, consts: &BTreeMap<String, (i64, ElemTy)>) -> Option<i64> {
    if c.eat_s("-") {
        return eval_const_prefix(c, consts).map(i64::wrapping_neg);
    }
    if c.eat_s("!") {
        return eval_const_prefix(c, consts).map(|v| !v);
    }
    if c.eat_s("(") {
        let v = eval_const_expr(c, consts, 0)?;
        c.req_s(")").ok()?;
        return Some(v);
    }
    match c.peek().cloned() {
        Some(Tok::Int(v, _)) => {
            c.pos += 1;
            Some(v)
        }
        Some(Tok::Id(id)) => {
            c.pos += 1;
            if let Some(&(v, _)) = consts.get(&id) {
                return Some(v);
            }
            if c.eat_s("::") {
                let last = c.id().ok()?;
                if let Some(ty) = ElemTy::from_rust_name(&id) {
                    let dom = ty.natural_domain();
                    return match last.as_str() {
                        "MIN" => Some(dom.lo as i64),
                        "MAX" => Some(if ty == ElemTy::U64 {
                            u64::MAX as i64
                        } else {
                            dom.hi as i64
                        }),
                        _ => None,
                    };
                }
            }
            None
        }
        _ => None,
    }
}

/// Parses `NAME : TYPE = CONST_EXPR ;` (after `const` was consumed) and inserts into `consts`.
pub(super) fn try_parse_const_into(
    c: &mut Cur<'_>,
    consts: &mut BTreeMap<String, (i64, ElemTy)>,
) -> bool {
    let save = c.pos;
    let Ok(name) = c.id() else {
        c.pos = save;
        return false;
    };
    if !c.eat_s(":") {
        c.pos = save;
        return false;
    }
    let ty_toks = c.read_type_until_eq_semi();
    let ty = match analyze_type_tokens(&ty_toks) {
        PTy::Scalar(e) => e,
        _ => ElemTy::I64,
    };
    if !c.eat_s("=") {
        c.pos = save;
        return false;
    }
    let expr_toks = c.read_until_top(&[";"], &[]);
    if !c.eat_s(";") {
        c.pos = save;
        return false;
    }
    if let Some(v) = eval_const_toks(&expr_toks, consts) {
        consts.insert(name, (ty.cast_i64(v), ty));
        true
    } else {
        false
    }
}

/// Extracts `(elem_ty, static_len)` for array types `[T; N]` where `N` may be a `const` expression.
pub(super) fn analyze_array_type_with_consts(
    toks: &[Tok],
    consts: &BTreeMap<String, (i64, ElemTy)>,
) -> Option<(ElemTy, Option<usize>)> {
    let s = toks
        .iter()
        .position(|t| !matches!(t, Tok::Lifetime))
        .unwrap_or(toks.len());
    let mut t = &toks[s..];
    if t.first().is_some_and(|x| x.is_sym("&")) {
        let mut i = 1 + usize::from(matches!(t.get(1), Some(Tok::Lifetime)));
        i += usize::from(t.get(i).is_some_and(|x| x.is_kw("mut")));
        t = &t[i..];
    }
    if !(t.first().is_some_and(|x| x.is_sym("[")) && t.last().is_some_and(|x| x.is_sym("]"))) {
        return None;
    }
    let inner = &t[1..t.len() - 1];
    let semi = find_top_level_sym(inner, ";")?;
    let elem = match analyze_type_tokens(&inner[..semi]) {
        PTy::Scalar(e) => e,
        _ => ElemTy::I64,
    };
    let len = eval_const_toks(&inner[semi + 1..], consts).and_then(|v| usize::try_from(v).ok());
    Some((elem, len))
}

/// Resolves `[T; CONST_NAME]` parameter array lengths using module `consts`.
pub(super) fn resolve_param_const_lens(
    raw_params: &mut [(Vec<String>, PTy)],
    param_slice: &[Tok],
    consts: &BTreeMap<String, (i64, ElemTy)>,
) {
    if raw_params
        .iter()
        .all(|(_, p)| !matches!(p, PTy::Buf(_, _, None)))
    {
        return;
    }
    let inner = match (param_slice.first(), param_slice.last()) {
        (Some(a), Some(b)) if a.is_sym("(") && b.is_sym(")") => {
            &param_slice[1..param_slice.len() - 1]
        }
        _ => return,
    };
    let chunks: Vec<Vec<Tok>> = split_top_level(inner, ",")
        .into_iter()
        .filter(|ch| !ch.is_empty())
        .collect();
    for ((_, pty), chunk) in raw_params.iter_mut().zip(chunks.iter()) {
        if let PTy::Buf(_, elem, len @ None) = pty
            && let Some(colon) = find_top_level_sym(chunk, ":")
            && let Some((ae, Some(al))) =
                analyze_array_type_with_consts(&chunk[colon + 1..], consts)
        {
            *elem = ae;
            *len = Some(al);
        }
    }
}

/// Strips outer parentheses and zero-arg view methods (`as_ref`/`as_mut`/`as_slice`/`as_mut_slice`).
pub(super) fn strip_slice_view_toks(mut toks: &[Tok]) -> &[Tok] {
    loop {
        if toks.len() >= 2 && toks[0].is_sym("(") && toks[toks.len() - 1].is_sym(")") {
            let mut depth = 0usize;
            let mut wraps_all = true;
            for (idx, tok) in toks.iter().enumerate() {
                if tok.is_sym("(") {
                    depth += 1;
                } else if tok.is_sym(")") {
                    depth = depth.saturating_sub(1);
                    if depth == 0 && idx + 1 < toks.len() {
                        wraps_all = false;
                        break;
                    }
                }
            }
            if wraps_all {
                toks = &toks[1..toks.len() - 1];
                continue;
            }
        }
        let n = toks.len();
        if let Some([Tok::Sym(d), Tok::Id(m), Tok::Sym(l), Tok::Sym(r)]) =
            n.checked_sub(4).and_then(|k| toks.get(k..))
            && d == "."
            && l == "("
            && r == ")"
            && matches!(
                m.as_str(),
                "as_ref" | "as_mut" | "as_slice" | "as_mut_slice"
            )
        {
            toks = &toks[..n - 4];
            continue;
        }
        break;
    }
    toks
}

/// Extracts `(lo, hi)` backing-buffer bounds when a `Subslice` has `start = Some(lo)` and `len = hi - lo`.
pub(super) fn unwrap_subslice_iter_bounds(
    func: &Function,
    leg: &mut super::SliceLegSpec,
) -> Option<(NodeId, NodeId)> {
    let lo = leg.start?;
    let Op::Sub(hi, s) = func.nodes[leg.len].op else {
        return None;
    };
    if s == lo {
        leg.start = None;
        Some((lo, hi))
    } else {
        None
    }
}

/// Evaluates an unsigned `u64` offset + bounds check for `Buf` or `Subslice` element access.
pub(super) fn checked_subslice_index(
    func: &mut Function,
    reg: RegionId,
    buf: u8,
    start: Option<NodeId>,
    len: NodeId,
    idx: NodeId,
) -> NodeId {
    let idx_u = func.coerce(reg, idx, ElemTy::U64);
    let chk = func.bounds_check_len(reg, idx_u, len);
    if let Some(st) = start {
        let abs_idx = func.push_node(reg, ElemTy::U64, Op::Add(st, chk));
        let blen = crate::fe::buf_len_node(func, reg, buf);
        func.bounds_check_len(reg, abs_idx, blen)
    } else {
        chk
    }
}

fn endian_int_layout(path: &[String]) -> Option<(ElemTy, bool)> {
    let method = path.last()?.as_str();
    let is_be = match method {
        "from_le_bytes" | "from_ne_bytes" => false,
        "from_be_bytes" => true,
        _ => return None,
    };
    let ty_name = if path.len() >= 2 {
        path[path.len() - 2].as_str()
    } else {
        return None;
    };
    let ty = ElemTy::from_rust_name(ty_name)?;
    matches!(
        ty,
        ElemTy::U16 | ElemTy::I16 | ElemTy::U32 | ElemTy::I32 | ElemTy::U64 | ElemTy::I64
    )
    .then_some((ty, is_be))
}

fn unsigned_counterpart(ty: ElemTy) -> ElemTy {
    match ty {
        ElemTy::I16 | ElemTy::U16 => ElemTy::U16,
        ElemTy::I32 | ElemTy::U32 => ElemTy::U32,
        _ => ElemTy::U64,
    }
}

impl<'a> PermLowerer<'a> {
    /// Applies `[T; N]` type annotation in `let x: [T; N] = ...` onto local `PVal::Buf`.
    pub(super) fn apply_buf_let_annotation(&mut self, ann_toks: &[Tok], val: PVal) -> PVal {
        let PVal::Buf(b, mut elem, mut len) = val else {
            return val;
        };
        let Some((ann_elem, ann_len)) = analyze_array_type_with_consts(ann_toks, &self.consts)
        else {
            return PVal::Buf(b, elem, len);
        };
        if len.is_none()
            && let Some(n) = ann_len
            && let Some(decl) = self.func.bufs.get_mut(usize::from(b))
        {
            decl.static_len = Some(n);
            decl.lanes = n.min(usize::from(u16::MAX)) as u16;
            len = Some(n);
        }
        let has_mem_ops = self.func.nodes.iter().any(|n| {
            matches!(
                n.op,
                Op::Load { buf, .. } | Op::Store { buf, .. } if buf == b
            )
        });
        if elem == ElemTy::I64
            && ann_elem != ElemTy::I64
            && !has_mem_ops
            && let Some(decl) = self.func.bufs.get_mut(usize::from(b))
        {
            decl.elem_ty = ann_elem;
            decl.domain = ann_elem.natural_domain();
            elem = ann_elem;
        }
        PVal::Buf(b, elem, len)
    }

    /// Initializes non-zero stack array literals (`[1, 2, 3, 4]` or `[7; 4]`) on local `Buf`.
    pub(super) fn init_local_array_buf(
        &mut self,
        reg: RegionId,
        buf: u8,
        elem: ElemTy,
        static_len: Option<usize>,
        elems: &[(NodeId, ElemTy)],
        is_repeat: bool,
    ) {
        let is_zero_node =
            |n: NodeId| matches!(self.func.nodes[n].op, Op::ConstInt(0) | Op::ConstF32(0));
        if is_repeat {
            let Some(&(val_raw, _)) = elems.first() else {
                return;
            };
            let Some(cnt) = static_len.filter(|&k| k > 0) else {
                return;
            };
            if is_zero_node(val_raw) {
                return;
            }
            let val = self.coerce(reg, val_raw, elem);
            let len_n = self.push(reg, ElemTy::U64, Op::ConstInt(cnt as i64));
            if cnt <= 8 {
                for i in 0..cnt {
                    let idx = self.push(reg, ElemTy::U64, Op::ConstInt(i as i64));
                    let chk = self.func.bounds_check_len(reg, idx, len_n);
                    push_store_guarded(self.func, reg, &mut self.mem, buf, chk, val);
                }
            }
            return;
        }
        if elems.len() <= 16 && elems.iter().any(|&(n, _)| !is_zero_node(n)) {
            let len_n = self.push(reg, ElemTy::U64, Op::ConstInt(elems.len() as i64));
            for (i, &(raw, _)) in elems.iter().enumerate() {
                let idx = self.push(reg, ElemTy::U64, Op::ConstInt(i as i64));
                let chk = self.func.bounds_check_len(reg, idx, len_n);
                let val = self.coerce(reg, raw, elem);
                push_store_guarded(self.func, reg, &mut self.mem, buf, chk, val);
            }
        }
    }

    /// Lowers `split_at` / `split_at_mut` on `Buf` or `Subslice` with explicit `SafetyAssert`.
    pub(super) fn lower_split_at(
        &mut self,
        reg: RegionId,
        recv: &PVal,
        mid_node: NodeId,
    ) -> Option<PVal> {
        let (buf, elem, base_start, outer_len) = match recv {
            PVal::Buf(b, e, _) => (*b, *e, None, self.buf_len(reg, *b)),
            PVal::Subslice {
                buf,
                elem,
                start,
                len,
            } => (*buf, *elem, *start, *len),
            _ => return None,
        };
        let mid = self.coerce(reg, mid_node, ElemTy::U64);
        emit_subslice_bound_assert(self.func, reg, buf, mid, outer_len, &mut self.mem);
        let right_len = self.push(reg, ElemTy::U64, Op::Sub(outer_len, mid));
        let right_start =
            Some(base_start.map_or(mid, |b| self.push(reg, ElemTy::U64, Op::Add(b, mid))));
        Some(PVal::Tuple(vec![
            PVal::Subslice {
                buf,
                elem,
                start: base_start,
                len: mid,
            },
            PVal::Subslice {
                buf,
                elem,
                start: right_start,
                len: right_len,
            },
        ]))
    }

    /// Lowers `dst.copy_from_slice(src)` onto `Buf`/`Subslice` or byte-array `Tuple`.
    pub(super) fn lower_copy_from_slice(
        &mut self,
        reg: RegionId,
        recv: &PVal,
        arg: &PVal,
    ) -> Option<PVal> {
        let (dst_buf, dst_elem, dst_start, dst_len) = match recv {
            PVal::Buf(b, e, _)
                if self
                    .func
                    .bufs
                    .get(usize::from(*b))
                    .is_some_and(|d| d.access == BufAccess::MutNoAlias) =>
            {
                (*b, *e, None, self.buf_len(reg, *b))
            }
            PVal::Subslice {
                buf,
                elem,
                start,
                len,
            } if self
                .func
                .bufs
                .get(usize::from(*buf))
                .is_some_and(|d| d.access == BufAccess::MutNoAlias) =>
            {
                (*buf, *elem, *start, *len)
            }
            _ => return None,
        };
        if let PVal::Tuple(items) = arg {
            let src_len = self.push(reg, ElemTy::U64, Op::ConstInt(items.len() as i64));
            let eq = self.push(reg, ElemTy::Bool, Op::Cmp(CmpKind::Eq, src_len, dst_len));
            let _ = self.func.sassert(
                reg,
                &mut self.mem,
                eq,
                ObligationKind::BufferBounds { buf: dst_buf, k: 0 },
            );
            for (j, item) in items.iter().enumerate() {
                let raw = item.as_scalar_or_push(self.func, reg).0;
                let val = self.coerce(reg, raw, dst_elem);
                let idx = self.push(reg, ElemTy::U64, Op::ConstInt(j as i64));
                let chk = checked_subslice_index(self.func, reg, dst_buf, dst_start, dst_len, idx);
                push_store_guarded(self.func, reg, &mut self.mem, dst_buf, chk, val);
            }
            return Some(PVal::Unit);
        }
        let (src_buf, src_elem, src_start, src_len) = match arg {
            PVal::Buf(b, e, _) => (*b, *e, None, self.buf_len(reg, *b)),
            PVal::Subslice {
                buf,
                elem,
                start,
                len,
            } => (*buf, *elem, *start, *len),
            _ => return None,
        };
        let eq = self.push(reg, ElemTy::Bool, Op::Cmp(CmpKind::Eq, src_len, dst_len));
        let _ = self.func.sassert(
            reg,
            &mut self.mem,
            eq,
            ObligationKind::BufferBounds { buf: dst_buf, k: 0 },
        );
        let (s_lo, s_hi) = self.subslice_abs_range(reg, src_buf, src_start, src_len);
        let (d_lo, d_hi) = self.subslice_abs_range(reg, dst_buf, dst_start, dst_len);
        let s_const = crate::ir::util::const_i64(self.func, s_lo).filter(|&c| c >= 0);
        let d_const = crate::ir::util::const_i64(self.func, d_lo).filter(|&c| c >= 0);
        enum CopyIvMode {
            ZeroBased,
            SharedRange,
            LockstepDual,
        }
        let (mode, iv_inits, bounds): (CopyIvMode, Vec<NodeId>, Vec<(usize, NodeId)>) =
            if s_const.is_some() && d_const.is_some() {
                let count = if crate::ir::util::const_i64(self.func, dst_len).is_some() {
                    dst_len
                } else {
                    src_len
                };
                let zero = self.push(reg, ElemTy::U64, Op::ConstInt(0));
                (CopyIvMode::ZeroBased, vec![zero], vec![(0, count)])
            } else if s_lo == d_lo {
                let b = if s_hi == d_hi {
                    vec![(0, s_hi)]
                } else {
                    vec![(0, s_hi), (0, d_hi)]
                };
                (CopyIvMode::SharedRange, vec![s_lo], b)
            } else {
                (
                    CopyIvMode::LockstepDual,
                    vec![s_lo, d_lo],
                    vec![(0, s_hi), (1, d_hi)],
                )
            };
        let mut init_cond = self.push(
            reg,
            ElemTy::Bool,
            Op::Cmp(CmpKind::Ult, iv_inits[bounds[0].0], bounds[0].1),
        );
        for &(iv_i, hi) in &bounds[1..] {
            let rhs = self.push(reg, ElemTy::Bool, Op::Cmp(CmpKind::Ult, iv_inits[iv_i], hi));
            init_cond = self.push(reg, ElemTy::Bool, Op::BitAnd(init_cond, rhs));
        }
        let [br0, br1] = new_gamma_pair(self.func, reg);
        for _ in 0..iv_inits.len() {
            let _ = self.func.add_region_arg(br0, ElemTy::U64, None);
        }
        let a_mem0 = self.func.add_region_arg(br0, ElemTy::MemToken, None);
        self.func.set_results(br0, vec![a_mem0]);
        let mut br1_args = Vec::with_capacity(iv_inits.len() + 1);
        for _ in 0..iv_inits.len() {
            br1_args.push(self.func.add_region_arg(br1, ElemTy::U64, None));
        }
        br1_args.push(self.func.add_region_arg(br1, ElemTy::MemToken, None));
        let tb = self
            .func
            .new_region(br1, RegionKind::ThetaBody { theta_node: 0 });
        let mut tb_ivs = Vec::with_capacity(iv_inits.len());
        for _ in 0..iv_inits.len() {
            tb_ivs.push(self.func.add_region_arg(tb, ElemTy::U64, None));
        }
        let mut tb_mem = self.func.add_region_arg(tb, ElemTy::MemToken, None);
        let (src_idx, dst_idx) = match mode {
            CopyIvMode::ZeroBased => {
                let t_k = tb_ivs[0];
                let s_idx = if s_const == Some(0) {
                    t_k
                } else {
                    self.push(tb, ElemTy::U64, Op::Add(s_lo, t_k))
                };
                let d_idx = if d_const == Some(0) {
                    t_k
                } else {
                    self.push(tb, ElemTy::U64, Op::Add(d_lo, t_k))
                };
                (s_idx, d_idx)
            }
            CopyIvMode::SharedRange => (tb_ivs[0], tb_ivs[0]),
            CopyIvMode::LockstepDual => (tb_ivs[0], tb_ivs[1]),
        };
        let src_blen = self.buf_len(tb, src_buf);
        let src_chk = self.func.bounds_check_len(tb, src_idx, src_blen);
        let raw = push_load_guarded(self.func, tb, tb_mem, src_buf, src_elem, src_chk);
        let val = self.coerce(tb, raw, dst_elem);
        let dst_blen = self.buf_len(tb, dst_buf);
        let dst_chk = self.func.bounds_check_len(tb, dst_idx, dst_blen);
        push_store_guarded(self.func, tb, &mut tb_mem, dst_buf, dst_chk, val);
        let one = self.push(tb, ElemTy::U64, Op::ConstInt(1));
        let next_ivs: Vec<NodeId> = tb_ivs
            .iter()
            .map(|&t| self.push(tb, ElemTy::U64, Op::Add(t, one)))
            .collect();
        let mut next_cond = self.push(
            tb,
            ElemTy::Bool,
            Op::Cmp(CmpKind::Ult, next_ivs[bounds[0].0], bounds[0].1),
        );
        for &(iv_i, hi) in &bounds[1..] {
            let rhs = self.push(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_ivs[iv_i], hi));
            next_cond = self.push(tb, ElemTy::Bool, Op::BitAnd(next_cond, rhs));
        }
        let mut tb_res = Vec::with_capacity(next_ivs.len() + 2);
        tb_res.push(next_cond);
        tb_res.extend_from_slice(&next_ivs);
        tb_res.push(tb_mem);
        self.func.set_results(tb, tb_res);
        let mut out_tys = vec![ElemTy::U64; iv_inits.len()];
        out_tys.push(ElemTy::MemToken);
        let r_outs = emit_theta_projs(self.func, br1, br1_args, tb, &out_tys);
        self.func.set_results(br1, vec![r_outs[iv_inits.len()]]);
        let mut gamma_inputs = iv_inits;
        gamma_inputs.push(self.mem);
        let projs = crate::fe::builder::push_projs(
            self.func,
            reg,
            Op::Gamma {
                pred: init_cond,
                inputs: gamma_inputs,
                branches: vec![br0, br1],
                output_tys: vec![ElemTy::MemToken],
            },
            &[ElemTy::MemToken],
        );
        self.mem = projs[0];
        Some(PVal::Unit)
    }

    fn subslice_abs_range(
        &mut self,
        reg: RegionId,
        buf: u8,
        start: Option<NodeId>,
        len: NodeId,
    ) -> (NodeId, NodeId) {
        let Some(lo) = start else {
            return (self.push(reg, ElemTy::U64, Op::ConstInt(0)), len);
        };
        if let Op::Sub(hi, s) = self.func.nodes[len].op
            && s == lo
        {
            return (lo, hi);
        }
        let hi = self.push(reg, ElemTy::U64, Op::Add(lo, len));
        let blen = self.buf_len(reg, buf);
        emit_subslice_bound_assert(self.func, reg, buf, hi, blen, &mut self.mem);
        (lo, hi)
    }

    /// Lowers `T::from_{le,be,ne}_bytes(...)` into pure RVSDG shifts and bit-ORs.
    pub(super) fn try_lower_endian_from_bytes(
        &mut self,
        reg: RegionId,
        path: &[String],
        c: &mut Cur<'_>,
    ) -> Result<Option<PVal>, FrontendError> {
        let Some((ty, is_be)) = endian_int_layout(path) else {
            return Ok(None);
        };
        let save = c.pos;
        let call_toks = c.collect_balanced("(", ")");
        let args_toks = split_top_level_limit(&call_toks, ",", 4);
        if args_toks.len() != 1 {
            c.pos = save;
            return Ok(None);
        }
        let nbytes = usize::from(ty.bytes());
        let arg_t = strip_slice_view_toks(&args_toks[0]);
        let byte_nodes: Vec<NodeId> = if arg_t.first().is_some_and(|t| t.is_sym("["))
            && arg_t.last().is_some_and(|t| t.is_sym("]"))
            && find_top_level_sym(&arg_t[1..arg_t.len() - 1], ";").is_none()
        {
            let items = split_top_level(&arg_t[1..arg_t.len() - 1], ",");
            if items.len() != nbytes {
                c.pos = save;
                return Ok(None);
            }
            let mut nodes = Vec::with_capacity(nbytes);
            for it in &items {
                nodes.push(
                    self.expr(reg, &mut Cur::new(it), 0, true)?
                        .as_scalar_or_push(self.func, reg)
                        .0,
                );
            }
            nodes
        } else {
            let arg_val = self.expr(reg, &mut Cur::new(arg_t), 0, true)?;
            match arg_val {
                PVal::Tuple(items) if items.len() == nbytes => items
                    .into_iter()
                    .map(|x| x.as_scalar_or_push(self.func, reg).0)
                    .collect(),
                PVal::Buf(buf, elem, _) => {
                    let blen = self.buf_len(reg, buf);
                    self.load_n_bytes(reg, buf, elem, None, blen, nbytes)
                }
                PVal::Subslice {
                    buf,
                    elem,
                    start,
                    len,
                } => self.load_n_bytes(reg, buf, elem, start, len, nbytes),
                _ => {
                    c.pos = save;
                    return Ok(None);
                }
            }
        };
        let uty = unsigned_counterpart(ty);
        let mut acc = self.push(reg, uty, Op::ConstInt(0));
        for (j, &bnode) in byte_nodes.iter().enumerate() {
            let b8 = self.coerce(reg, bnode, ElemTy::U8);
            let bw = self.push(
                reg,
                uty,
                Op::Cast {
                    val: b8,
                    to: uty,
                    signed: false,
                },
            );
            let sh_amt = if is_be { (nbytes - 1 - j) * 8 } else { j * 8 };
            let term = if sh_amt == 0 {
                bw
            } else {
                let sh = self.push(reg, ElemTy::U32, Op::ConstInt(sh_amt as i64));
                self.push(reg, uty, Op::Shl(bw, sh))
            };
            acc = self.push(reg, uty, Op::BitOr(acc, term));
        }
        let out = if ty.is_signed() {
            self.push(
                reg,
                ty,
                Op::Cast {
                    val: acc,
                    to: ty,
                    signed: true,
                },
            )
        } else {
            acc
        };
        Ok(Some(PVal::Scalar(out, ty)))
    }

    fn load_n_bytes(
        &mut self,
        reg: RegionId,
        buf: u8,
        elem: ElemTy,
        start: Option<NodeId>,
        len: NodeId,
        nbytes: usize,
    ) -> Vec<NodeId> {
        let req = self.push(reg, ElemTy::U64, Op::ConstInt(nbytes as i64));
        emit_subslice_bound_assert(self.func, reg, buf, req, len, &mut self.mem);
        (0..nbytes)
            .map(|j| {
                let idx = self.push(reg, ElemTy::U64, Op::ConstInt(j as i64));
                let chk = checked_subslice_index(self.func, reg, buf, start, len, idx);
                push_load_guarded(self.func, reg, self.mem, buf, elem, chk)
            })
            .collect()
    }

    /// Lowers `x.to_{le,be,ne}_bytes()` into a pure `PVal::Tuple` of `ElemTy::U8` scalars.
    pub(super) fn try_lower_endian_to_bytes(
        &mut self,
        reg: RegionId,
        name: &str,
        rn: NodeId,
        rty: ElemTy,
    ) -> Option<PVal> {
        let is_be = match name {
            "to_le_bytes" | "to_ne_bytes" => false,
            "to_be_bytes" => true,
            _ => return None,
        };
        if !matches!(
            rty,
            ElemTy::U16 | ElemTy::I16 | ElemTy::U32 | ElemTy::I32 | ElemTy::U64 | ElemTy::I64
        ) {
            return None;
        }
        let nbytes = usize::from(rty.bytes());
        let uty = unsigned_counterpart(rty);
        let uval = if rty == uty {
            rn
        } else {
            self.push(
                reg,
                uty,
                Op::Cast {
                    val: rn,
                    to: uty,
                    signed: false,
                },
            )
        };
        let mut items = Vec::with_capacity(nbytes);
        for j in 0..nbytes {
            let sh_amt = if is_be { (nbytes - 1 - j) * 8 } else { j * 8 };
            let shifted = if sh_amt == 0 {
                uval
            } else {
                let sh = self.push(reg, ElemTy::U32, Op::ConstInt(sh_amt as i64));
                self.push(reg, uty, Op::Ushr(uval, sh))
            };
            let byte = self.push(
                reg,
                ElemTy::U8,
                Op::Cast {
                    val: shifted,
                    to: ElemTy::U8,
                    signed: false,
                },
            );
            items.push(PVal::Scalar(byte, ElemTy::U8));
        }
        Some(PVal::Tuple(items))
    }

    /// Lowers immediate fixed-array indexing `[e0, e1, ...][idx]` to a pure `PVal::Tuple` (`0` `BufDecl`).
    pub(super) fn try_inline_indexed_array(
        &mut self,
        c: &Cur<'_>,
        elems: &[(NodeId, ElemTy)],
        is_repeat: bool,
    ) -> Option<PVal> {
        if is_repeat || elems.is_empty() || elems.len() > 8 || !c.at_s("[") {
            return None;
        }
        let mut peek = Cur::new(&c.toks[c.pos + 1..]);
        let idx_toks = peek.read_until_top(&["]"], &[]);
        if split_top_level_range(&idx_toks).is_some() {
            return None;
        }
        Some(PVal::Tuple(
            elems.iter().map(|&(n, t)| PVal::Scalar(n, t)).collect(),
        ))
    }

    /// Indexes a small scalar `PVal::Tuple` (such as `to_le_bytes()`) cleanly without `BufDecl`.
    pub(super) fn index_tuple_val(
        &mut self,
        reg: RegionId,
        items: &[PVal],
        idx: NodeId,
    ) -> Option<PVal> {
        if items.is_empty() {
            return None;
        }
        if let Some(k) = crate::ir::util::const_i64(self.func, idx)
            && k >= 0
            && let Some(item) = items.get(k as usize)
        {
            return Some(item.clone());
        }
        if items.len() <= 8 {
            let idx_u = self.coerce(reg, idx, ElemTy::U64);
            let len_n = self.push(reg, ElemTy::U64, Op::ConstInt(items.len() as i64));
            let chk = self.func.bounds_check_len(reg, idx_u, len_n);
            let (mut acc, ty) = items[0].as_scalar_or_push(self.func, reg);
            for (k, it) in items.iter().enumerate().skip(1) {
                let kn = self.push(reg, ElemTy::U64, Op::ConstInt(k as i64));
                let cond = self.push(reg, ElemTy::Bool, Op::Cmp(CmpKind::Eq, chk, kn));
                let it_n = it.as_scalar_or_push(self.func, reg).0;
                let iv = self.coerce(reg, it_n, ty);
                acc = self.push(
                    reg,
                    ty,
                    Op::Select {
                        cond,
                        t_val: iv,
                        f_val: acc,
                    },
                );
            }
            return Some(PVal::Scalar(acc, ty));
        }
        None
    }
}
