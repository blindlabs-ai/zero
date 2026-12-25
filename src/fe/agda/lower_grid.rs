// Copyright 2026 BlindLabs
//! Multi-carrier, buffer-backed, loop (`foldN`/`forLoop` -> `Theta`), branch
//! (`Gamma`), `f32` math, and `0xA600..0xA63F` GPU-intrinsic Agda -> RVSDG lowerer.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use crate::fe::builder::RvsdgEmit;
use crate::ir::host_effect as he;
use crate::ir::{BufAccess, CmpKind, ElemTy, Function, NodeId, Op, RegionId, RegionKind};

use super::lower::{AgdaDef, AgdaParamTy, AgdaRetTy, Tok, lex_expr};

const GPU_INTRINSICS: &[(&[&str], u16, usize, ElemTy, bool)] = &[
    (&["gpuRsqrt", "frsqrt", "rsqrt", "rsqrt32"], he::GPU_TAG_FRSQRT32, 1, ElemTy::F32, false),
    (&["gpuExp", "fexp", "exp", "exp32"], he::GPU_TAG_FEXP32, 1, ElemTy::F32, false),
    (&["gpuLog", "flog", "log", "log32"], he::GPU_TAG_FLOG32, 1, ElemTy::F32, false),
    (&["gpuSin", "fsin", "sin", "sin32"], he::GPU_TAG_FSIN32, 1, ElemTy::F32, false),
    (&["gpuCos", "fcos", "cos", "cos32"], he::GPU_TAG_FCOS32, 1, ElemTy::F32, false),
    (&["gpuFloorF32", "floorF32", "ffloor", "floor32"], he::GPU_TAG_FFLOOR32, 1, ElemTy::F32, false),
    (&["gpuLdexpF32", "ldexpF32", "fldexp", "ldexp32"], he::GPU_TAG_FLDEXP32, 2, ElemTy::F32, false),
    (&["gpuSimdSumU32", "simdSumU32"], he::GPU_TAG_SIMD_SUM_U32, 1, ElemTy::U32, false),
    (&["gpuSimdSumF32", "simdSumF32"], he::GPU_TAG_SIMD_SUM_F32, 1, ElemTy::F32, false),
    (&["gpuSimdMaxF32", "simdMaxF32"], he::GPU_TAG_SIMD_MAX_F32, 1, ElemTy::F32, false),
    (&["gpuSimdMinF32", "simdMinF32"], he::GPU_TAG_SIMD_MIN_F32, 1, ElemTy::F32, false),
    (&["gpuSimdBroadcast", "simdBroadcast"], he::GPU_TAG_SIMD_BROADCAST, 2, ElemTy::F32, false),
    (&["gpuSimdShuffleXor", "simdShuffleXor"], he::GPU_TAG_SIMD_SHUFFLE_XOR, 2, ElemTy::F32, false),
    (&["gpuSimdShuffle", "simdShuffle"], he::GPU_TAG_SIMD_SHUFFLE_DYN, 2, ElemTy::F32, false),
    (&["gpuSimdPrefixSumU32", "simdPrefixSumU32"], he::GPU_TAG_SIMD_PREFIX_SUM_U32, 1, ElemTy::U32, false),
    (&["gpuSimdBallot", "simdBallot"], he::GPU_TAG_SIMD_BALLOT, 1, ElemTy::U32, false),
    (&["gpuTgBarrier", "tgBarrier"], he::GPU_TAG_TG_BARRIER, 0, ElemTy::MemToken, false),
    (&["gpuTgLoadU32", "tgLoadU32"], he::GPU_TAG_TG_LOAD_U32, 1, ElemTy::U32, false),
    (&["gpuTgLoadF32", "tgLoadF32"], he::GPU_TAG_TG_LOAD_F32, 1, ElemTy::F32, false),
    (&["gpuTgStoreU32", "tgStoreU32"], he::GPU_TAG_TG_STORE_U32, 2, ElemTy::MemToken, false),
    (&["gpuTgStoreF32", "tgStoreF32"], he::GPU_TAG_TG_STORE_F32, 2, ElemTy::MemToken, false),
    (&["gpuAtomicAddU32", "atomicAddU32"], he::GPU_TAG_ATOMIC_ADD_U32, 3, ElemTy::U32, true),
    (&["gpuAtomicSubU32", "atomicSubU32"], he::GPU_TAG_ATOMIC_SUB_U32, 3, ElemTy::U32, true),
    (&["gpuAtomicMaxU32", "atomicMaxU32"], he::GPU_TAG_ATOMIC_MAX_U32, 3, ElemTy::U32, true),
    (&["gpuAtomicMinU32", "atomicMinU32"], he::GPU_TAG_ATOMIC_MIN_U32, 3, ElemTy::U32, true),
    (&["gpuAtomicXchgU32", "atomicXchgU32"], he::GPU_TAG_ATOMIC_XCHG_U32, 3, ElemTy::U32, true),
    (&["gpuAtomicAddF32", "atomicAddF32"], he::GPU_TAG_ATOMIC_ADD_F32, 3, ElemTy::F32, true),
    (&["gpuTgAtomicAddU32", "tgAtomicAddU32"], he::GPU_TAG_TG_ATOMIC_ADD_U32, 2, ElemTy::U32, false),
    (&["gpuTgAtomicMaxU32", "tgAtomicMaxU32"], he::GPU_TAG_TG_ATOMIC_MAX_U32, 2, ElemTy::U32, false),
    (&["gpuTgAtomicMinU32", "tgAtomicMinU32"], he::GPU_TAG_TG_ATOMIC_MIN_U32, 2, ElemTy::U32, false),
    (&["gpuTgAtomicAddF32", "tgAtomicAddF32"], he::GPU_TAG_TG_ATOMIC_ADD_F32, 2, ElemTy::F32, false),
];

fn lookup_gpu(name: &str) -> Option<(u16, usize, ElemTy, bool)> {
    GPU_INTRINSICS
        .iter()
        .find(|(names, ..)| names.contains(&name))
        .map(|(_, tag, arity, rty, buf0)| (*tag, *arity, *rty, *buf0))
}

#[derive(Clone, Copy)]
enum BinOp {
    Add, Sub, Mul, Div, Rem, Xor, And, Or, Shl, Shr,
    FAdd, FSub, FMul, FDiv, FMin, FMax, Cmp(CmpKind),
}

fn classify_binop(name: &str) -> Option<BinOp> {
    Some(match name {
        "add" | "add64" | "add32" | "addW" | "addN" | "plus" | "addI32" | "addU32" => BinOp::Add,
        "sub" | "sub64" | "sub32" | "subW" | "monus" | "subI32" | "subU32" => BinOp::Sub,
        "mul" | "mul64" | "mul32" | "mulW" | "mulN" | "mulI32" | "mulU32" => BinOp::Mul,
        "div" | "div32" | "divI32" | "divU32" => BinOp::Div,
        "rem" | "mod" | "rem32" => BinOp::Rem,
        "xor" | "xor64" | "xor32" | "xorW" | "bitXor" => BinOp::Xor,
        "and" | "and64" | "and32" | "andW" | "bitAnd" => BinOp::And,
        "or" | "or64" | "or32" | "orW" | "bitOr" => BinOp::Or,
        "shl" | "shl64" | "shl32" | "shiftL" => BinOp::Shl,
        "ushr" | "shr" | "shr64" | "shr32" | "shiftR" => BinOp::Shr,
        "fadd" | "addF32" | "fadd32" => BinOp::FAdd,
        "fsub" | "subF32" | "fsub32" => BinOp::FSub,
        "fmul" | "mulF32" | "fmul32" => BinOp::FMul,
        "fdiv" | "divF32" | "fdiv32" => BinOp::FDiv,
        "fmin" | "minF32" => BinOp::FMin,
        "fmax" | "maxF32" => BinOp::FMax,
        "eq" | "eq64" | "eqNat" | "eqB" | "eqI32" | "eqU32" | "eqF32" => BinOp::Cmp(CmpKind::Eq),
        "ne" | "ne64" | "neI32" | "neU32" | "neF32" => BinOp::Cmp(CmpKind::Ne),
        "lt" | "lt64" | "ltNat" | "ltI32" | "ltU32" | "ltF32" => BinOp::Cmp(CmpKind::Lt),
        "le" | "le64" | "leNat" | "leI32" | "leU32" | "leF32" => BinOp::Cmp(CmpKind::Le),
        "gt" | "gt64" | "gtNat" | "gtI32" | "gtU32" | "gtF32" => BinOp::Cmp(CmpKind::Gt),
        "ge" | "ge64" | "geNat" | "geI32" | "geU32" | "geF32" => BinOp::Cmp(CmpKind::Ge),
        _ => return None,
    })
}

fn classify_cast(name: &str) -> Option<(ElemTy, bool)> {
    Some(match name {
        "toF32" | "i32ToF32" | "intToF32" => (ElemTy::F32, true),
        "u32ToF32" | "natToF32" => (ElemTy::F32, false),
        "toI32" | "f32ToI32" | "natToI32" => (ElemTy::I32, true),
        "toU32" | "f32ToU32" | "natToU32" => (ElemTy::U32, false),
        "toI64" | "natToI64" => (ElemTy::I64, true),
        "toU64" | "natToU64" => (ElemTy::U64, false),
        "toBool" => (ElemTy::Bool, false),
        _ => return None,
    })
}

struct GridLowerer<'a> {
    func: &'a mut Function,
    region: RegionId,
    mem: NodeId,
    default_ty: ElemTy,
    env: BTreeMap<String, NodeId>,
    bufs: BTreeMap<String, u8>,
    helpers: &'a BTreeMap<String, AgdaDef>,
    call_stack: Vec<String>,
}

impl<'a> GridLowerer<'a> {
    fn push(&mut self, ty: ElemTy, op: Op) -> NodeId {
        self.func.push_node(self.region, ty, op)
    }

    fn coerce(&mut self, nid: NodeId, dst: ElemTy) -> NodeId {
        let src = self.func.nodes[nid].ty;
        if src == dst { return nid; }
        if let Op::ConstInt(v) = self.func.nodes[nid].op
            && !dst.is_float() && dst != ElemTy::Bool && v >= 0
        {
            return self.push(dst, Op::ConstInt(v));
        }
        self.push(dst, Op::Cast { val: nid, to: dst, signed: src.is_signed() || dst.is_signed() })
    }

    fn as_bool(&mut self, nid: NodeId) -> NodeId {
        let ty = self.func.nodes[nid].ty;
        if ty == ElemTy::Bool { nid } else {
            let z = self.push(ty, Op::ConstInt(0));
            self.push(ElemTy::Bool, Op::Cmp(CmpKind::Ne, nid, z))
        }
    }

    fn promote(&mut self, a: NodeId, b: NodeId) -> (NodeId, NodeId, ElemTy) {
        let (ta, tb) = (self.func.nodes[a].ty, self.func.nodes[b].ty);
        if ta == tb { return (a, b, ta); }
        let dst = if ta == ElemTy::F32 || tb == ElemTy::F32 {
            ElemTy::F32
        } else if matches!(self.func.nodes[a].op, Op::ConstInt(_)) && !matches!(self.func.nodes[b].op, Op::ConstInt(_)) {
            tb
        } else if matches!(self.func.nodes[b].op, Op::ConstInt(_)) && !matches!(self.func.nodes[a].op, Op::ConstInt(_)) {
            ta
        } else if ta.bits() >= tb.bits() { ta } else { tb };
        (self.coerce(a, dst), self.coerce(b, dst), dst)
    }

    fn lower_toks(&mut self, toks: &[Tok]) -> Result<NodeId, String> {
        let mut p = 0;
        let res = self.parse_expr(toks, &mut p)?;
        if p != toks.len() { return Err(format!("trailing tokens at {p}: {:?}", &toks[p..])); }
        Ok(res)
    }

    fn parse_expr(&mut self, toks: &[Tok], pos: &mut usize) -> Result<NodeId, String> {
        match toks.get(*pos) {
            Some(Tok::KwLet) => {
                *pos += 1;
                let mut saved = Vec::new();
                loop {
                    let name = match toks.get(*pos) {
                        Some(Tok::Ident(s)) => { *pos += 1; s.clone() }
                        other => return Err(format!("expected ident in let, got {other:?}")),
                    };
                    if !matches!(toks.get(*pos), Some(Tok::Eq)) {
                        return Err(format!("expected `=` after `let {name}`"));
                    }
                    *pos += 1;
                    let val = self.parse_expr(toks, pos)?;
                    if name != "_" { saved.push((name.clone(), self.env.insert(name, val))); }
                    if matches!(toks.get(*pos), Some(Tok::KwIn)) { *pos += 1; break; }
                    if matches!(toks.get(*pos), Some(Tok::Ident(_))) && matches!(toks.get(*pos + 1), Some(Tok::Eq)) {
                        continue;
                    }
                    return Err(format!("expected `in` in let, got {:?}", toks.get(*pos)));
                }
                let body = self.parse_expr(toks, pos)?;
                for (name, prev) in saved.into_iter().rev() {
                    if let Some(old) = prev { self.env.insert(name, old); } else { self.env.remove(&name); }
                }
                Ok(body)
            }
            Some(Tok::KwIf) => {
                *pos += 1;
                let cond = self.parse_expr(toks, pos)?;
                if !matches!(toks.get(*pos), Some(Tok::KwThen)) { return Err("expected `then`".into()); }
                *pos += 1;
                let ts = *pos;
                let te = find_matching_else(toks, ts)?;
                *pos = te + 1;
                let fs = *pos;
                let fe = find_expr_end(toks, fs);
                *pos = fe;
                let cb = self.as_bool(cond);
                self.emit_gamma_if(cb, &toks[ts..te], &toks[fs..fe])
            }
            _ => self.parse_cmp(toks, pos),
        }
    }

    fn free_scalars(&self, slices: &[&[Tok]]) -> Vec<(String, NodeId, ElemTy)> {
        let mut names = BTreeSet::new();
        for sl in slices {
            for t in *sl {
                if let Tok::Ident(s) = t && self.env.contains_key(s) { names.insert(s.clone()); }
            }
        }
        names.into_iter().filter_map(|nm| {
            let &nid = self.env.get(&nm)?;
            let ty = self.func.nodes[nid].ty;
            (!ty.is_mem_token() && !ty.is_ptr()).then_some((nm, nid, ty))
        }).collect()
    }

    fn emit_gamma_if(&mut self, cond_b: NodeId, t_toks: &[Tok], f_toks: &[Tok]) -> Result<NodeId, String> {
        let free = self.free_scalars(&[t_toks, f_toks]);
        let mut inputs: Vec<NodeId> = free.iter().map(|(_, n, _)| *n).collect();
        inputs.push(self.mem);
        let br0 = self.func.new_region(self.region, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 0 });
        let br1 = self.func.new_region(self.region, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 1 });
        let run_br = |me: &mut Self, br: RegionId, sl: &[Tok]| -> Result<(NodeId, NodeId, ElemTy), String> {
            let mut benv = BTreeMap::new();
            for (nm, _, ty) in &free { benv.insert(nm.clone(), me.func.add_region_arg(br, *ty, None)); }
            let bmem = me.func.add_region_arg(br, ElemTy::MemToken, None);
            let mut sub = GridLowerer { func: me.func, region: br, mem: bmem, default_ty: me.default_ty, env: benv, bufs: me.bufs.clone(), helpers: me.helpers, call_stack: me.call_stack.clone() };
            let rv = sub.lower_toks(sl)?;
            Ok((rv, sub.mem, sub.func.nodes[rv].ty))
        };
        let (fv, fm, ft) = run_br(self, br0, f_toks)?;
        let (tv, tm, tt) = run_br(self, br1, t_toks)?;
        if tt.is_mem_token() && ft.is_mem_token() {
            self.func.set_results(br0, vec![fm]);
            self.func.set_results(br1, vec![tm]);
            let gm = self.push(ElemTy::MemToken, Op::Gamma { pred: cond_b, inputs, branches: vec![br0, br1], output_tys: vec![ElemTy::MemToken] });
            let pm = self.push(ElemTy::MemToken, Op::Project { owner: gm, index: 0 });
            self.mem = pm;
            return Ok(pm);
        }
        let ot = if tt == ft { tt } else if tt == ElemTy::F32 || ft == ElemTy::F32 { ElemTy::F32 } else if tt.bits() >= ft.bits() { tt } else { ft };
        let fa = if ft != ot { self.func.push_node(br0, ot, Op::Cast { val: fv, to: ot, signed: ft.is_signed() }) } else { fv };
        let ta = if tt != ot { self.func.push_node(br1, ot, Op::Cast { val: tv, to: ot, signed: tt.is_signed() }) } else { tv };
        self.func.set_results(br0, vec![fa, fm]);
        self.func.set_results(br1, vec![ta, tm]);
        let gm = self.push(ot, Op::Gamma { pred: cond_b, inputs, branches: vec![br0, br1], output_tys: vec![ot, ElemTy::MemToken] });
        let pv = self.push(ot, Op::Project { owner: gm, index: 0 });
        self.mem = self.push(ElemTy::MemToken, Op::Project { owner: gm, index: 1 });
        Ok(pv)
    }

    fn emit_counted_loop(&mut self, init_v: NodeId, start_v: NodeId, count_v: NodeId, i_nm: &str, a_nm: &str, body_toks: &[Tok], descending: bool) -> Result<NodeId, String> {
        let acc_ty = self.func.nodes[init_v].ty;
        let ct_raw = self.func.nodes[count_v].ty;
        let cnt_ty = if ct_raw.is_float() || ct_raw == ElemTy::Bool { ElemTy::U32 } else { ct_raw };
        let cnt = self.coerce(count_v, cnt_ty);
        let (init_lo, init_hi) = if descending {
            // `foldN acc (suc n) step = foldN (step n acc) n step`: steps n-1, n-2, ..., 0.
            (self.push(cnt_ty, Op::ConstInt(0)), cnt)
        } else {
            // `forLoop (suc n) i acc step = forLoop n (suc i) (step i acc) step`: steps i, i+1, ..., i+n-1.
            let st = self.coerce(start_v, cnt_ty);
            let end = self.push(cnt_ty, Op::Add(st, cnt));
            (st, end)
        };
        let cmp_lt = if cnt_ty.is_signed() { CmpKind::Lt } else { CmpKind::Ult };
        let has_iters = self.push(ElemTy::Bool, Op::Cmp(cmp_lt, init_lo, init_hi));
        let free: Vec<_> = self.free_scalars(&[body_toks]).into_iter().filter(|(nm, _, _)| nm != i_nm && nm != a_nm).collect();
        let mut g_in = vec![init_v, init_lo, init_hi];
        for &(_, n, _) in &free { g_in.push(n); }
        g_in.push(self.mem);
        let br0 = self.func.new_region(self.region, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 0 });
        let br1 = self.func.new_region(self.region, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 1 });
        let b0_acc = self.func.add_region_arg(br0, acc_ty, None);
        let _ = self.func.add_region_arg(br0, cnt_ty, None);
        let _ = self.func.add_region_arg(br0, cnt_ty, None);
        for &(_, _, ft) in &free { let _ = self.func.add_region_arg(br0, ft, None); }
        let b0_mem = self.func.add_region_arg(br0, ElemTy::MemToken, None);
        self.func.set_results(br0, vec![b0_acc, b0_mem]);

        let (b1_acc, b1_lo, b1_hi) = (self.func.add_region_arg(br1, acc_ty, None), self.func.add_region_arg(br1, cnt_ty, None), self.func.add_region_arg(br1, cnt_ty, None));
        let b1_free: Vec<_> = free.iter().map(|&(_, _, ft)| self.func.add_region_arg(br1, ft, None)).collect();
        let b1_mem = self.func.add_region_arg(br1, ElemTy::MemToken, None);
        let tb = self.func.new_region(br1, RegionKind::ThetaBody { theta_node: 0 });
        let (tb_acc, tb_lo, tb_hi) = (self.func.add_region_arg(tb, acc_ty, None), self.func.add_region_arg(tb, cnt_ty, None), self.func.add_region_arg(tb, cnt_ty, None));
        let mut tenv = BTreeMap::new();
        let mut tb_free = Vec::with_capacity(free.len());
        for (nm, _, ft) in &free {
            let fa = self.func.add_region_arg(tb, *ft, None);
            tenv.insert(nm.clone(), fa);
            tb_free.push(fa);
        }
        let tb_mem = self.func.add_region_arg(tb, ElemTy::MemToken, None);
        let one = self.func.push_node(tb, cnt_ty, Op::ConstInt(1));
        let (step_idx, next_lo, next_hi) = if descending {
            let prev = self.func.push_node(tb, cnt_ty, Op::Sub(tb_hi, one));
            (prev, tb_lo, prev)
        } else {
            let nxt = self.func.push_node(tb, cnt_ty, Op::Add(tb_lo, one));
            (tb_lo, nxt, tb_hi)
        };
        tenv.insert(i_nm.to_owned(), step_idx);
        tenv.insert(a_nm.to_owned(), tb_acc);
        let (na_c, nmem) = {
            let mut sub = GridLowerer { func: self.func, region: tb, mem: tb_mem, default_ty: acc_ty, env: tenv, bufs: self.bufs.clone(), helpers: self.helpers, call_stack: self.call_stack.clone() };
            let na = sub.lower_toks(body_toks)?;
            (sub.coerce(na, acc_ty), sub.mem)
        };
        let npred = self.func.push_node(tb, ElemTy::Bool, Op::Cmp(cmp_lt, next_lo, next_hi));
        let mut tres = vec![npred, na_c, next_lo, next_hi];
        tres.extend(tb_free);
        tres.push(nmem);
        self.func.set_results(tb, tres);

        let mut t_in = vec![b1_acc, b1_lo, b1_hi];
        t_in.extend(b1_free);
        t_in.push(b1_mem);
        let mut t_tys = vec![acc_ty, cnt_ty, cnt_ty];
        for &(_, _, ft) in &free { t_tys.push(ft); }
        let mslot = t_tys.len();
        t_tys.push(ElemTy::MemToken);
        let th = self.func.push_node(br1, acc_ty, Op::Theta { inputs: t_in, body: tb, output_tys: t_tys });
        let th_acc = self.func.push_node(br1, acc_ty, Op::Project { owner: th, index: 0 });
        let th_mem = self.func.push_node(br1, ElemTy::MemToken, Op::Project { owner: th, index: mslot });
        self.func.set_results(br1, vec![th_acc, th_mem]);

        let gm = self.push(acc_ty, Op::Gamma { pred: has_iters, inputs: g_in, branches: vec![br0, br1], output_tys: vec![acc_ty, ElemTy::MemToken] });
        let out_acc = self.push(acc_ty, Op::Project { owner: gm, index: 0 });
        self.mem = self.push(ElemTy::MemToken, Op::Project { owner: gm, index: 1 });
        Ok(out_acc)
    }

    fn parse_cmp(&mut self, toks: &[Tok], pos: &mut usize) -> Result<NodeId, String> {
        let lhs = self.parse_add(toks, pos)?;
        let kind = match toks.get(*pos) {
            Some(Tok::EqEq) => CmpKind::Eq,
            Some(Tok::NotEq) => CmpKind::Ne,
            Some(Tok::Lt) => CmpKind::Lt,
            Some(Tok::Le) => CmpKind::Le,
            Some(Tok::Gt) => CmpKind::Gt,
            Some(Tok::Ge) => CmpKind::Ge,
            _ => return Ok(lhs),
        };
        *pos += 1;
        let rhs = self.parse_add(toks, pos)?;
        let (a, b, _) = self.promote(lhs, rhs);
        Ok(self.push(ElemTy::Bool, Op::Cmp(kind, a, b)))
    }

    fn parse_add(&mut self, toks: &[Tok], pos: &mut usize) -> Result<NodeId, String> {
        let mut lhs = self.parse_mul(toks, pos)?;
        while let Some(tok) = toks.get(*pos) {
            let is_add = match tok { Tok::Plus => true, Tok::Minus => false, _ => break };
            *pos += 1;
            let rhs = self.parse_mul(toks, pos)?;
            let (a, b, ty) = self.promote(lhs, rhs);
            lhs = self.push(ty, if is_add { Op::Add(a, b) } else { Op::Sub(a, b) });
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self, toks: &[Tok], pos: &mut usize) -> Result<NodeId, String> {
        let mut lhs = self.parse_app(toks, pos)?;
        while let Some(tok) = toks.get(*pos) {
            let is_mul = match tok { Tok::Star => true, Tok::Slash => false, _ => break };
            *pos += 1;
            let rhs = self.parse_app(toks, pos)?;
            let (a, b, ty) = self.promote(lhs, rhs);
            lhs = self.push(ty, if is_mul { Op::Mul(a, b) } else { Op::Div(a, b) });
        }
        Ok(lhs)
    }

    fn req_buf(&self, toks: &[Tok], pos: &mut usize, ctx: &str) -> Result<u8, String> {
        match toks.get(*pos) {
            Some(Tok::Ident(s)) => { *pos += 1; self.bufs.get(s).copied().ok_or_else(|| format!("unknown buf `{s}` in {ctx}")) }
            other => Err(format!("expected buf ident in {ctx}, got {other:?}")),
        }
    }

    fn parse_app(&mut self, toks: &[Tok], pos: &mut usize) -> Result<NodeId, String> {
        let Some(Tok::Ident(name)) = toks.get(*pos).cloned() else { return self.parse_atom(toks, pos); };
        if matches!(name.as_str(), "loadBuf" | "loadU32" | "loadI32" | "loadF32") {
            *pos += 1;
            let bid = self.req_buf(toks, pos, &name)?;
            let idx = self.parse_atom(toks, pos)?;
            let len = self.push(ElemTy::U64, Op::SliceLen(bid));
            let idx64 = self.coerce(idx, ElemTy::U64);
            let chk = self.push(ElemTy::U64, Op::BoundsCheck { idx: idx64, len });
            let ety = self.func.bufs.iter().find(|b| b.id == bid).map(|b| b.elem_ty).unwrap_or(ElemTy::U32);
            return Ok(self.push(ety, Op::Load { mem: self.mem, buf: bid, idx: chk }));
        }
        if matches!(name.as_str(), "storeBuf" | "storeU32" | "storeI32" | "storeF32") {
            *pos += 1;
            let bid = self.req_buf(toks, pos, &name)?;
            let idx = self.parse_atom(toks, pos)?;
            let val = self.parse_atom(toks, pos)?;
            let ety = self.func.bufs.iter().find(|b| b.id == bid).map(|b| b.elem_ty).unwrap_or(ElemTy::U32);
            let len = self.push(ElemTy::U64, Op::SliceLen(bid));
            let idx64 = self.coerce(idx, ElemTy::U64);
            let chk = self.push(ElemTy::U64, Op::BoundsCheck { idx: idx64, len });
            let vc = self.coerce(val, ety);
            self.mem = self.push(ElemTy::MemToken, Op::Store { mem: self.mem, buf: bid, idx: chk, val: vc });
            return Ok(self.mem);
        }
        if name == "seqStep" {
            *pos += 1;
            let _ = self.parse_atom(toks, pos)?;
            return self.parse_atom(toks, pos);
        }
        if name == "foldN" {
            *pos += 1;
            let init_v = self.parse_atom(toks, pos)?;
            let count_v = self.parse_atom(toks, pos)?;
            let start_v = self.push(self.func.nodes[count_v].ty, Op::ConstInt(0));
            return self.parse_loop_step(toks, pos, init_v, start_v, count_v, true);
        }
        if name == "forLoop" {
            *pos += 1;
            let count_v = self.parse_atom(toks, pos)?;
            let start_v = self.parse_atom(toks, pos)?;
            let init_v = self.parse_atom(toks, pos)?;
            return self.parse_loop_step(toks, pos, init_v, start_v, count_v, false);
        }
        if matches!(name.as_str(), "fsqrt" | "fsqrt32" | "gpuSqrt" | "sqrt") {
            *pos += 1;
            let a = self.parse_atom(toks, pos)?;
            let af = self.coerce(a, ElemTy::F32);
            return Ok(self.push(ElemTy::F32, Op::FSqrt(af)));
        }
        if matches!(name.as_str(), "ffma" | "ffma32" | "gpuFma" | "fma") {
            *pos += 1;
            let (a, b, c) = (self.parse_atom(toks, pos)?, self.parse_atom(toks, pos)?, self.parse_atom(toks, pos)?);
            let (af, bf, cf) = (self.coerce(a, ElemTy::F32), self.coerce(b, ElemTy::F32), self.coerce(c, ElemTy::F32));
            return Ok(self.push(ElemTy::F32, Op::Fma(af, bf, cf)));
        }
        if matches!(name.as_str(), "fabs" | "absF32" | "abs") {
            *pos += 1;
            let a = self.parse_atom(toks, pos)?;
            return Ok(self.push(self.func.nodes[a].ty, Op::Abs(a)));
        }
        if matches!(name.as_str(), "fneg" | "neg") {
            *pos += 1;
            let a = self.parse_atom(toks, pos)?;
            return Ok(self.push(self.func.nodes[a].ty, Op::Neg(a)));
        }
        if let Some((to, signed)) = classify_cast(&name) {
            *pos += 1;
            let a = self.parse_atom(toks, pos)?;
            return Ok(self.push(to, Op::Cast { val: a, to, signed }));
        }
        if let Some((tag, arity, rty, buf0)) = lookup_gpu(&name) {
            *pos += 1;
            let mut args = Vec::with_capacity(arity);
            for k in 0..arity {
                if k == 0 && buf0 {
                    let bid = self.req_buf(toks, pos, &name)?;
                    let decl = self.func.bufs.get(usize::from(bid)).ok_or("unknown buf id")?;
                    if decl.access != BufAccess::MutNoAlias {
                        return Err(format!("`{name}` requires MutNoAlias buffer, got {:?}", decl.access));
                    }
                    args.push(self.push(ElemTy::U32, Op::ConstInt(i64::from(bid))));
                } else {
                    args.push(self.parse_atom(toks, pos)?);
                }
            }
            let out_ty = match tag {
                he::GPU_TAG_SIMD_BROADCAST | he::GPU_TAG_SIMD_SHUFFLE_XOR => {
                    let imm = match self.func.nodes[args[1]].op {
                        Op::ConstInt(v) if (0..32).contains(&v) => v,
                        _ => return Err(format!("`{name}` lane/mask must be a constant int in 0..32")),
                    };
                    args[1] = self.push(ElemTy::U32, Op::ConstInt(imm));
                    self.func.nodes[args[0]].ty
                }
                he::GPU_TAG_SIMD_SHUFFLE_DYN => {
                    args[1] = self.coerce(args[1], ElemTy::U32);
                    self.func.nodes[args[0]].ty
                }
                he::GPU_TAG_FLDEXP32 => {
                    args[0] = self.coerce(args[0], ElemTy::F32);
                    args[1] = self.coerce(args[1], ElemTy::I32);
                    rty
                }
                he::GPU_TAG_FRSQRT32 | he::GPU_TAG_FEXP32 | he::GPU_TAG_FLOG32 | he::GPU_TAG_FSIN32 | he::GPU_TAG_FCOS32
                | he::GPU_TAG_FFLOOR32 | he::GPU_TAG_SIMD_SUM_F32 | he::GPU_TAG_SIMD_MAX_F32 | he::GPU_TAG_SIMD_MIN_F32 => {
                    args[0] = self.coerce(args[0], ElemTy::F32);
                    rty
                }
                he::GPU_TAG_SIMD_SUM_U32 | he::GPU_TAG_SIMD_PREFIX_SUM_U32 | he::GPU_TAG_SIMD_BALLOT
                | he::GPU_TAG_TG_LOAD_U32 | he::GPU_TAG_TG_LOAD_F32 => {
                    args[0] = self.coerce(args[0], ElemTy::U32);
                    rty
                }
                he::GPU_TAG_TG_STORE_U32 | he::GPU_TAG_TG_ATOMIC_ADD_U32
                | he::GPU_TAG_TG_ATOMIC_MAX_U32 | he::GPU_TAG_TG_ATOMIC_MIN_U32 => {
                    args[0] = self.coerce(args[0], ElemTy::U32);
                    args[1] = self.coerce(args[1], ElemTy::U32);
                    rty
                }
                he::GPU_TAG_TG_STORE_F32 | he::GPU_TAG_TG_ATOMIC_ADD_F32 => {
                    args[0] = self.coerce(args[0], ElemTy::U32);
                    args[1] = self.coerce(args[1], ElemTy::F32);
                    rty
                }
                he::GPU_TAG_ATOMIC_ADD_U32 | he::GPU_TAG_ATOMIC_SUB_U32
                | he::GPU_TAG_ATOMIC_MAX_U32 | he::GPU_TAG_ATOMIC_MIN_U32
                | he::GPU_TAG_ATOMIC_XCHG_U32 => {
                    args[1] = self.coerce(args[1], ElemTy::U32);
                    args[2] = self.coerce(args[2], ElemTy::U32);
                    rty
                }
                he::GPU_TAG_ATOMIC_ADD_F32 => {
                    args[1] = self.coerce(args[1], ElemTy::U32);
                    args[2] = self.coerce(args[2], ElemTy::F32);
                    rty
                }
                _ => rty,
            };
            let n = self.push(out_ty, Op::HostEffect { mem: self.mem, op_tag: tag, args });
            if out_ty == ElemTy::MemToken || (0xA630..=0xA63F).contains(&tag) {
                self.mem = n;
            }
            return Ok(n);
        }
        if let Some(op) = classify_binop(&name) {
            *pos += 1;
            let (a, b) = (self.parse_atom(toks, pos)?, self.parse_atom(toks, pos)?);
            return Ok(self.emit_binop(op, a, b));
        }
        if name == "suc" {
            *pos += 1;
            let a = self.parse_atom(toks, pos)?;
            let ty = self.func.nodes[a].ty;
            let one = self.push(ty, Op::ConstInt(1));
            return Ok(self.push(ty, Op::Add(a, one)));
        }
        if let Some(helper) = self.helpers.get(&name).cloned()
            && !self.call_stack.contains(&name) && !helper.param_names.is_empty() && *pos + 1 < toks.len()
        {
            *pos += 1;
            let mut h_env = BTreeMap::new();
            for pn in &helper.param_names { h_env.insert(pn.clone(), self.parse_atom(toks, pos)?); }
            let h_toks = lex_expr(&helper.rhs)?;
            let mut stack = self.call_stack.clone();
            stack.push(name);
            let mut sub = GridLowerer { func: self.func, region: self.region, mem: self.mem, default_ty: self.default_ty, env: h_env, bufs: self.bufs.clone(), helpers: self.helpers, call_stack: stack };
            let rv = sub.lower_toks(&h_toks)?;
            self.mem = sub.mem;
            return Ok(rv);
        }
        self.parse_atom(toks, pos)
    }

    fn parse_loop_step(&mut self, toks: &[Tok], pos: &mut usize, init_v: NodeId, start_v: NodeId, count_v: NodeId, descending: bool) -> Result<NodeId, String> {
        if matches!(toks.get(*pos), Some(Tok::LParen)) && matches!(toks.get(*pos + 1), Some(Tok::Backslash)) {
            *pos += 2;
            let i_nm = match toks.get(*pos) { Some(Tok::Ident(s)) => { *pos += 1; s.clone() } o => return Err(format!("bad loop idx: {o:?}")) };
            let a_nm = match toks.get(*pos) { Some(Tok::Ident(s)) => { *pos += 1; s.clone() } o => return Err(format!("bad loop acc: {o:?}")) };
            if !matches!(toks.get(*pos), Some(Tok::Arrow)) { return Err("expected `->` in loop lambda".into()); }
            *pos += 1;
            let bs = *pos;
            let mut d = 1usize;
            while *pos < toks.len() && d > 0 {
                match toks[*pos] { Tok::LParen => d += 1, Tok::RParen => d -= 1, _ => {} }
                if d > 0 { *pos += 1; }
            }
            if d != 0 { return Err("unclosed `(` in loop lambda".into()); }
            let body = &toks[bs..*pos];
            *pos += 1;
            return self.emit_counted_loop(init_v, start_v, count_v, &i_nm, &a_nm, body, descending);
        }
        if let Some(Tok::Ident(h)) = toks.get(*pos).cloned()
            && let Some(helper) = self.helpers.get(&h).cloned() && helper.param_names.len() == 2
        {
            *pos += 1;
            return self.emit_counted_loop(init_v, start_v, count_v, &helper.param_names[0], &helper.param_names[1], &lex_expr(&helper.rhs)?, descending);
        }
        Err("foldN/forLoop expects `(\\ i acc -> body)` or 2-arg helper".into())
    }

    fn emit_binop(&mut self, op: BinOp, a: NodeId, b: NodeId) -> NodeId {
        match op {
            BinOp::FAdd | BinOp::FSub | BinOp::FMul | BinOp::FDiv | BinOp::FMin | BinOp::FMax => {
                let (af, bf) = (self.coerce(a, ElemTy::F32), self.coerce(b, ElemTy::F32));
                let ir = match op {
                    BinOp::FAdd => Op::Add(af, bf), BinOp::FSub => Op::Sub(af, bf), BinOp::FMul => Op::Mul(af, bf),
                    BinOp::FDiv => Op::Div(af, bf), BinOp::FMin => Op::Min(af, bf), _ => Op::Max(af, bf),
                };
                self.push(ElemTy::F32, ir)
            }
            BinOp::Cmp(k) => { let (pa, pb, _) = self.promote(a, b); self.push(ElemTy::Bool, Op::Cmp(k, pa, pb)) }
            other => {
                let (pa, pb, ty) = self.promote(a, b);
                let ir = match other {
                    BinOp::Add => Op::Add(pa, pb), BinOp::Sub => Op::Sub(pa, pb), BinOp::Mul => Op::Mul(pa, pb),
                    BinOp::Div => Op::Div(pa, pb), BinOp::Rem => Op::Rem(pa, pb), BinOp::Xor => Op::BitXor(pa, pb),
                    BinOp::And => Op::BitAnd(pa, pb), BinOp::Or => Op::BitOr(pa, pb), BinOp::Shl => Op::Shl(pa, pb), _ => Op::Ushr(pa, pb),
                };
                self.push(ty, ir)
            }
        }
    }

    fn parse_atom(&mut self, toks: &[Tok], pos: &mut usize) -> Result<NodeId, String> {
        match toks.get(*pos).cloned() {
            Some(Tok::Int(v)) => { *pos += 1; Ok(self.push(self.default_ty, Op::ConstInt(v))) }
            Some(Tok::Float(b)) => { *pos += 1; Ok(self.push(ElemTy::F32, Op::ConstF32(b))) }
            Some(Tok::Minus) => { *pos += 1; let x = self.parse_atom(toks, pos)?; Ok(self.push(self.func.nodes[x].ty, Op::Neg(x))) }
            Some(Tok::KwTrue) => { *pos += 1; Ok(self.push(ElemTy::Bool, Op::ConstInt(1))) }
            Some(Tok::KwFalse) => { *pos += 1; Ok(self.push(ElemTy::Bool, Op::ConstInt(0))) }
            Some(Tok::Ident(nm)) => {
                *pos += 1;
                if nm == "zero" { return Ok(self.push(self.default_ty, Op::ConstInt(0))); }
                if nm == "tt" { return Ok(self.mem); }
                self.env.get(&nm).copied().ok_or_else(|| format!("unbound `{nm}` in Agda grid kernel"))
            }
            Some(Tok::LParen) => {
                *pos += 1;
                let inner = self.parse_expr(toks, pos)?;
                if !matches!(toks.get(*pos), Some(Tok::RParen)) { return Err("expected `)`".into()); }
                *pos += 1;
                Ok(inner)
            }
            other => Err(format!("unexpected token {other:?}")),
        }
    }
}

fn find_matching_else(toks: &[Tok], start: usize) -> Result<usize, String> {
    let (mut if_d, mut p_d, mut i) = (0usize, 0usize, start);
    while i < toks.len() {
        match toks[i] {
            Tok::LParen => p_d += 1,
            Tok::RParen => p_d = p_d.saturating_sub(1),
            Tok::KwIf if p_d == 0 => if_d += 1,
            Tok::KwElse if p_d == 0 => { if if_d == 0 { return Ok(i); } if_d -= 1; }
            _ => {}
        }
        i += 1;
    }
    Err("missing matching `else`".into())
}

fn find_expr_end(toks: &[Tok], start: usize) -> usize {
    let (mut p_d, mut i) = (0usize, start);
    while i < toks.len() {
        match toks[i] {
            Tok::LParen => p_d += 1,
            Tok::RParen => { if p_d == 0 { return i; } p_d -= 1; }
            Tok::KwIn | Tok::KwThen | Tok::KwElse if p_d == 0 => return i,
            _ => {}
        }
        i += 1;
    }
    i
}

/// Lowers one multi-carrier / buffer / loop / float / GPU-intrinsic Agda definition.
pub(crate) fn lower_agda_grid_def(def: &AgdaDef, helpers: &BTreeMap<String, AgdaDef>) -> Result<Function, String> {
    let toks = lex_expr(&def.rhs)?;
    let mut func = Function::new(&def.name);
    let root = func.root_region;
    let mem0 = func.push_node(root, ElemTy::MemToken, Op::MemInit);
    let (mut env, mut bufs) = (BTreeMap::new(), BTreeMap::new());
    for (p_nm, p_ty) in def.param_names.iter().zip(def.sig.params.iter()) {
        match *p_ty {
            AgdaParamTy::Scalar(ty) => { env.insert(p_nm.clone(), func.add_param(p_nm, ty, ty.natural_domain())); }
            AgdaParamTy::Buf { access, elem_ty } => {
                bufs.insert(p_nm.clone(), func.add_buf_param(p_nm, matches!(access, BufAccess::MutNoAlias), elem_ty, None, None));
            }
        }
    }
    let default_ty = match def.sig.ret { AgdaRetTy::Scalar(t) if t != ElemTy::Bool => t, _ => ElemTy::I32 };
    let mut lw = GridLowerer { func: &mut func, region: root, mem: mem0, default_ty, env, bufs, helpers, call_stack: vec![def.name.clone()] };
    let res = lw.lower_toks(&toks)?;
    match def.sig.ret {
        AgdaRetTy::UnitOrBuf => { lw.func.return_tys = Vec::new(); lw.func.set_results(root, Vec::new()); }
        AgdaRetTy::Scalar(rty) => { let fv = lw.coerce(res, rty); lw.func.return_tys = vec![rty]; lw.func.set_results(root, vec![fv]); }
    }
    Ok(func)
}
