use crate::ir::lattice::{
    CmpKind, NodeId, ReducedState, RegionId, TOP_HI, TOP_LO, ValueDomain, eval_dbm_cmp,
};
use crate::ir::witness::DangerSignal;

use super::host_oracle::{HostOracle, ZeroStubOracle};
use super::{BufDecl, ElemTy, Function, Node, Op, RegionKind};

fn elem_byte_width(bufs: &[BufDecl], buf_idx: usize) -> (ElemTy, usize) {
    let ty = bufs.get(buf_idx).map_or(ElemTy::I64, |b| b.elem_ty);
    let width = usize::from(ty.bytes().max(1));
    (ty, width)
}

fn fault_oob(node: NodeId, buf: u8, idx: i128, limit: i128) -> DangerSignal {
    DangerSignal::FaultOob {
        node,
        buf,
        idx_lo: idx,
        idx_hi: idx,
        limit,
    }
}

fn eval_f32_cmp(k: CmpKind, a: i64, b: i64) -> i64 {
    let (fa, fb) = (f32::from_bits(a as u32), f32::from_bits(b as u32));
    let res = match k {
        CmpKind::Eq => fa == fb,
        CmpKind::Ne => fa != fb,
        CmpKind::Lt | CmpKind::Ult => fa < fb,
        CmpKind::Le | CmpKind::Ule => fa <= fb,
        CmpKind::Gt | CmpKind::Ugt => fa > fb,
        CmpKind::Ge | CmpKind::Uge => fa >= fb,
    };
    i64::from(res)
}

fn eval_f64_cmp(k: CmpKind, a: i64, b: i64) -> i64 {
    let (fa, fb) = (f64::from_bits(a as u64), f64::from_bits(b as u64));
    let res = match k {
        CmpKind::Eq => fa == fb,
        CmpKind::Ne => fa != fb,
        CmpKind::Lt | CmpKind::Ult => fa < fb,
        CmpKind::Le | CmpKind::Ule => fa <= fb,
        CmpKind::Gt | CmpKind::Ugt => fa > fb,
        CmpKind::Ge | CmpKind::Uge => fa >= fb,
    };
    i64::from(res)
}

fn encode_bufs_to_bytes(buf_decls: &[BufDecl], buf_data: &[Vec<i64>]) -> Vec<Vec<u8>> {
    buf_data
        .iter()
        .enumerate()
        .map(|(i, arr)| {
            let (_, w) = elem_byte_width(buf_decls, i);
            let mut bytes = Vec::with_capacity(arr.len() * w);
            for &x in arr {
                bytes.extend_from_slice(&x.to_le_bytes()[..w]);
            }
            bytes
        })
        .collect()
}

fn decode_bytes_to_bufs(buf_decls: &[BufDecl], byte_bufs: &[Vec<u8>], buf_data: &mut [Vec<i64>]) {
    for (i, (bytes, arr)) in byte_bufs.iter().zip(buf_data.iter_mut()).enumerate() {
        let (ty, w) = elem_byte_width(buf_decls, i);
        arr.resize(bytes.len() / w, 0);
        for (slot, chunk) in arr.iter_mut().zip(bytes.chunks_exact(w)) {
            let mut raw = [0u8; 8];
            raw[..w].copy_from_slice(chunk);
            *slot = ty.cast_i64(i64::from_le_bytes(raw));
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EvalVal {
    Int(i64),
    Ptr { buf: usize, off: i64, len: u64 },
}

fn ptr_to_int_cast_err(node: NodeId) -> DangerSignal {
    DangerSignal::TcbRefinementFailure {
        node,
        detail: "eval_ptr_to_int_cast".to_owned(),
    }
}

fn ptr_value_escape_err(node: NodeId) -> DangerSignal {
    DangerSignal::TcbRefinementFailure {
        node,
        detail: "eval_ptr_value_escape".to_owned(),
    }
}

fn expect_int(env: &[EvalVal], id: NodeId, user: NodeId) -> Result<i64, DangerSignal> {
    match env[id] {
        EvalVal::Int(x) => Ok(x),
        EvalVal::Ptr { .. } => Err(ptr_value_escape_err(user)),
    }
}

fn buf_len_u64(buf_data: &[Vec<i64>], idx: usize) -> u64 {
    buf_data
        .get(idx)
        .map_or(0, |arr| u64::try_from(arr.len()).unwrap_or(u64::MAX))
}

impl Function {
    /// Reference RVSDG interpreter for parity and counterfactual testing.
    ///
    /// Uses `ZeroStubOracle` for `Op::HostEffect` nodes to preserve backwards
    /// compatibility; call [`Self::eval_with_host`] for live or replayed host effects.
    pub fn eval(
        &self,
        scalar_args: &[i64],
        buf_data: &mut [Vec<i64>],
    ) -> Result<Vec<i64>, DangerSignal> {
        let mut stub = ZeroStubOracle;
        self.eval_with_host(scalar_args, buf_data, &mut stub)
    }

    /// Canonical RVSDG evaluator with live or replayed [`HostOracle`] execution.
    ///
    /// Evaluates `Op::HostEffect` arguments, invokes `oracle.invoke(*op_tag, &args, &mut bufs)`,
    /// syncs any host buffer mutations back into `buf_data`, and injects the returned
    /// `hostRet` value into SSA value space.
    pub fn eval_with_host<O: HostOracle + ?Sized>(
        &self,
        scalar_args: &[i64],
        buf_data: &mut [Vec<i64>],
        oracle: &mut O,
    ) -> Result<Vec<i64>, DangerSignal> {
        self.validate()?;
        let mut env = vec![EvalVal::Int(0); self.nodes.len()];
        let mut tuple_outs: Vec<Vec<EvalVal>> = vec![Vec::new(); self.nodes.len()];
        let root = &self.regions[self.root_region];
        let mut s_idx = 0usize;
        for (i, &arg_id) in root.arguments.iter().enumerate() {
            if let Some(bid) = self.params.get(i).and_then(|p| p.buf) {
                let idx = usize::from(bid);
                env[arg_id] = EvalVal::Ptr {
                    buf: idx,
                    off: 0,
                    len: buf_len_u64(buf_data, idx),
                };
            } else if !self.nodes[arg_id].ty.is_mem_token() {
                let scalar = scalar_args.get(s_idx).copied().unwrap_or(0);
                s_idx += 1;
                env[arg_id] = if self.nodes[arg_id].ty == ElemTy::Ptr {
                    EvalVal::Ptr {
                        buf: usize::MAX,
                        off: scalar,
                        len: 0,
                    }
                } else {
                    EvalVal::Int(scalar)
                };
            }
        }
        self.eval_region(
            self.root_region,
            &mut env,
            &mut tuple_outs,
            buf_data,
            oracle,
        )?;
        root.results
            .iter()
            .map(|&id| match env[id] {
                EvalVal::Int(x) => Ok(x),
                EvalVal::Ptr { .. } => Err(ptr_value_escape_err(id)),
            })
            .collect()
    }

    fn eval_region<O: HostOracle + ?Sized>(
        &self,
        region_id: RegionId,
        env: &mut [EvalVal],
        tuple_outs: &mut [Vec<EvalVal>],
        buf_data: &mut [Vec<i64>],
        oracle: &mut O,
    ) -> Result<Vec<EvalVal>, DangerSignal> {
        let region = &self.regions[region_id];
        for &node_id in &region.nodes {
            let node = &self.nodes[node_id];
            match &node.op {
                Op::RegionArg { .. } => {}
                Op::Gamma {
                    pred,
                    inputs,
                    branches,
                    ..
                } => {
                    let p = expect_int(env, *pred, node_id)?;
                    let b_idx = if p <= 0 {
                        0
                    } else {
                        usize::try_from(p)
                            .unwrap_or(branches.len() - 1)
                            .min(branches.len() - 1)
                    };
                    let target = branches[b_idx];
                    for (i, &in_id) in inputs.iter().enumerate() {
                        env[self.regions[target].arguments[i]] = env[in_id];
                    }
                    tuple_outs[node_id] =
                        self.eval_region(target, env, tuple_outs, buf_data, oracle)?;
                }
                Op::Theta { inputs, body, .. } => {
                    let body_reg = &self.regions[*body];
                    for (i, &in_id) in inputs.iter().enumerate() {
                        env[body_reg.arguments[i]] = env[in_id];
                    }
                    let mut steps = 0usize;
                    let max_steps = 1_000_000usize;
                    loop {
                        steps += 1;
                        if steps > max_steps {
                            return Err(DangerSignal::TcbRefinementFailure {
                                node: node_id,
                                detail: "theta interpreter step budget exceeded".to_owned(),
                            });
                        }
                        let res = self.eval_region(*body, env, tuple_outs, buf_data, oracle)?;
                        let cont = match res[0] {
                            EvalVal::Int(c) => c != 0,
                            EvalVal::Ptr { .. } => return Err(ptr_value_escape_err(node_id)),
                        };
                        let next_vals = &res[1..];
                        if !cont {
                            tuple_outs[node_id] = next_vals.to_vec();
                            break;
                        }
                        for (i, &v) in next_vals.iter().enumerate() {
                            env[body_reg.arguments[i]] = v;
                        }
                    }
                }
                Op::Project { owner, index } => {
                    env[node_id] = tuple_outs[*owner][*index];
                }
                _ => {
                    env[node_id] = self.eval_scalar_op(node, env, buf_data, oracle)?;
                }
            }
        }
        Ok(region.results.iter().map(|&id| env[id]).collect())
    }

    fn eval_scalar_op<O: HostOracle + ?Sized>(
        &self,
        node: &Node,
        env: &[EvalVal],
        buf_data: &mut [Vec<i64>],
        oracle: &mut O,
    ) -> Result<EvalVal, DangerSignal> {
        let v = |id: NodeId| expect_int(env, id, node.id);
        let val = match &node.op {
            Op::ConstInt(c) => *c,
            Op::ConstF32(bits) => i64::from(*bits),
            Op::ConstF64(bits) => *bits as i64,
            Op::BufPtr(buf) => {
                let idx = usize::from(*buf);
                return Ok(EvalVal::Ptr {
                    buf: idx,
                    off: 0,
                    len: buf_len_u64(buf_data, idx),
                });
            }
            Op::Alloc { len, .. } => {
                let _ = v(*len)?;
                0
            }
            Op::Init { idx, .. } => {
                let _ = v(*idx)?;
                0
            }
            Op::MemInit | Op::Free { .. } | Op::CheckGen { .. } => 0,
            Op::SliceLen(buf) => {
                let arr = buf_data
                    .get(usize::from(*buf))
                    .ok_or_else(|| fault_oob(node.id, *buf, 0, 0))?;
                i64::try_from(arr.len()).unwrap_or(i64::MAX)
            }
            Op::Load { buf, idx, .. } => {
                let i = v(*idx)?;
                let arr = buf_data
                    .get(usize::from(*buf))
                    .ok_or_else(|| fault_oob(node.id, *buf, i128::from(i), 0))?;
                if i < 0 || usize::try_from(i).map_or(true, |u| u >= arr.len()) {
                    return Err(fault_oob(node.id, *buf, i128::from(i), arr.len() as i128));
                }
                let decl = self
                    .bufs
                    .get(usize::from(*buf))
                    .ok_or_else(|| fault_oob(node.id, *buf, i128::from(i), 0))?;
                decl.elem_ty.cast_i64(arr[i as usize])
            }
            Op::Store { buf, idx, val, .. } => {
                let i = v(*idx)?;
                let store_val = v(*val)?;
                let arr = buf_data
                    .get_mut(usize::from(*buf))
                    .ok_or_else(|| fault_oob(node.id, *buf, i128::from(i), 0))?;
                if i < 0 || usize::try_from(i).map_or(true, |u| u >= arr.len()) {
                    return Err(fault_oob(node.id, *buf, i128::from(i), arr.len() as i128));
                }
                let decl = self
                    .bufs
                    .get(usize::from(*buf))
                    .ok_or_else(|| fault_oob(node.id, *buf, i128::from(i), 0))?;
                arr[i as usize] = decl.elem_ty.cast_i64(store_val);
                0
            }
            Op::BoundsCheck { idx, len } => {
                let i = v(*idx)?;
                let l = v(*len)?;
                if i < 0 || i >= l {
                    return Err(DangerSignal::FaultOob {
                        node: node.id,
                        buf: 0,
                        idx_lo: i128::from(i),
                        idx_hi: i128::from(i),
                        limit: i128::from(l),
                    });
                }
                i
            }
            Op::SafetyAssert { cond, .. } => {
                if v(*cond)? == 0 {
                    return Err(DangerSignal::TcbRefinementFailure {
                        node: node.id,
                        detail: "safety assert failed at runtime".to_owned(),
                    });
                }
                0
            }
            Op::HostEffect { op_tag, args, .. } => {
                let mut arg_vals = Vec::with_capacity(args.len());
                for &id in args {
                    match env[id] {
                        EvalVal::Int(x) => arg_vals.push(x),
                        EvalVal::Ptr { buf, off, len } => {
                            if self.nodes[id].ty != ElemTy::Ptr {
                                return Err(ptr_value_escape_err(node.id));
                            }
                            if buf != usize::MAX
                                && (off < 0 || u64::try_from(off).map_or(true, |u| u > len))
                            {
                                return Err(fault_oob(
                                    node.id,
                                    u8::try_from(buf).unwrap_or(u8::MAX),
                                    i128::from(off),
                                    i128::from(len),
                                ));
                            }
                            arg_vals.push(off);
                        }
                    }
                }
                let mut byte_bufs = encode_bufs_to_bytes(&self.bufs, buf_data);
                let ret_val = oracle.invoke(*op_tag, &arg_vals, &mut byte_bufs);
                decode_bytes_to_bufs(&self.bufs, &byte_bufs, buf_data);
                if node.ty.is_mem_token() {
                    0
                } else if node.ty == ElemTy::Ptr {
                    return Ok(EvalVal::Ptr {
                        buf: usize::MAX,
                        off: ret_val,
                        len: 0,
                    });
                } else {
                    ret_val
                }
            }
            Op::Add(a, b) => {
                let (x, y) = (v(*a)?, v(*b)?);
                if node.ty == ElemTy::F64 {
                    (f64::from_bits(x as u64) + f64::from_bits(y as u64)).to_bits() as i64
                } else if node.ty == ElemTy::F32 {
                    i64::from((f32::from_bits(x as u32) + f32::from_bits(y as u32)).to_bits())
                } else {
                    x.wrapping_add(y)
                }
            }
            Op::Sub(a, b) => {
                let (x, y) = (v(*a)?, v(*b)?);
                if node.ty == ElemTy::F64 {
                    (f64::from_bits(x as u64) - f64::from_bits(y as u64)).to_bits() as i64
                } else if node.ty == ElemTy::F32 {
                    i64::from((f32::from_bits(x as u32) - f32::from_bits(y as u32)).to_bits())
                } else {
                    x.wrapping_sub(y)
                }
            }
            Op::Mul(a, b) => {
                let (x, y) = (v(*a)?, v(*b)?);
                if node.ty == ElemTy::F64 {
                    (f64::from_bits(x as u64) * f64::from_bits(y as u64)).to_bits() as i64
                } else if node.ty == ElemTy::F32 {
                    i64::from((f32::from_bits(x as u32) * f32::from_bits(y as u32)).to_bits())
                } else {
                    x.wrapping_mul(y)
                }
            }
            Op::Div(a, b) | Op::Rem(a, b) => {
                let (x, y) = (v(*a)?, v(*b)?);
                let is_rem = matches!(node.op, Op::Rem(..));
                if node.ty == ElemTy::F64 {
                    let (fa, fb) = (f64::from_bits(x as u64), f64::from_bits(y as u64));
                    (if is_rem { fa % fb } else { fa / fb }).to_bits() as i64
                } else if node.ty == ElemTy::F32 {
                    let (fa, fb) = (f32::from_bits(x as u32), f32::from_bits(y as u32));
                    i64::from((if is_rem { fa % fb } else { fa / fb }).to_bits())
                } else if node.ty.is_unsigned() {
                    let mask = if node.ty.bits() >= 64 {
                        u64::MAX
                    } else {
                        (1u64 << u32::from(node.ty.bits())) - 1
                    };
                    let (ux, uy) = ((x as u64) & mask, (y as u64) & mask);
                    if uy == 0 {
                        return Err(DangerSignal::FaultDiv0 { node: node.id });
                    }
                    (if is_rem { ux % uy } else { ux / uy }) as i64
                } else {
                    if y == 0 || (x == i64::MIN && y == -1) {
                        return Err(DangerSignal::FaultDiv0 { node: node.id });
                    }
                    if is_rem { x % y } else { x / y }
                }
            }
            Op::Shl(a, b) => {
                let x = v(*a)?;
                let s = v(*b)?;
                let w = node.ty.bits().max(1);
                if s < 0 || s >= i64::from(w) {
                    return Err(DangerSignal::FaultShift {
                        node: node.id,
                        shift_lo: i128::from(s),
                        shift_hi: i128::from(s),
                        width: w,
                    });
                }
                x.wrapping_shl(s as u32)
            }
            Op::Shr(a, b) => {
                let x = v(*a)?;
                let s = v(*b)?;
                let w = node.ty.bits().max(1);
                if s < 0 || s >= i64::from(w) {
                    return Err(DangerSignal::FaultShift {
                        node: node.id,
                        shift_lo: i128::from(s),
                        shift_hi: i128::from(s),
                        width: w,
                    });
                }
                x.wrapping_shr(s as u32)
            }
            Op::Ushr(a, b) => {
                let x = v(*a)?;
                let s = v(*b)?;
                let w = node.ty.bits().max(1);
                if s < 0 || s >= i64::from(w) {
                    return Err(DangerSignal::FaultShift {
                        node: node.id,
                        shift_lo: i128::from(s),
                        shift_hi: i128::from(s),
                        width: w,
                    });
                }
                ((x as u64).wrapping_shr(s as u32)) as i64
            }
            Op::BitAnd(a, b) => v(*a)? & v(*b)?,
            Op::BitOr(a, b) => v(*a)? | v(*b)?,
            Op::BitXor(a, b) => v(*a)? ^ v(*b)?,
            Op::BitNot(a) => !v(*a)?,
            Op::Neg(a) => {
                let x = v(*a)?;
                if node.ty == ElemTy::F64 {
                    (-f64::from_bits(x as u64)).to_bits() as i64
                } else if node.ty == ElemTy::F32 {
                    i64::from((-f32::from_bits(x as u32)).to_bits())
                } else {
                    x.wrapping_neg()
                }
            }
            Op::Popcnt(a) => i64::from((v(*a)? as u64).count_ones()),
            Op::Tzcnt(a) => i64::from((v(*a)? as u64).trailing_zeros()),
            Op::Lzcnt(a) => i64::from((v(*a)? as u64).leading_zeros()),
            Op::Cmp(k, a, b) => {
                let (va, vb) = (v(*a)?, v(*b)?);
                let lty = self.nodes[*a].ty;
                if lty == ElemTy::F64 {
                    eval_f64_cmp(*k, va, vb)
                } else if lty == ElemTy::F32 {
                    eval_f32_cmp(*k, va, vb)
                } else {
                    i64::from(k.eval(va, vb))
                }
            }
            Op::Select { cond, t_val, f_val } => {
                let c = v(*cond)?;
                let chosen = if c != 0 { env[*t_val] } else { env[*f_val] };
                if matches!(env[*t_val], EvalVal::Ptr { .. })
                    || matches!(env[*f_val], EvalVal::Ptr { .. })
                {
                    if node.ty == ElemTy::Ptr {
                        return Ok(chosen);
                    }
                    return Err(ptr_value_escape_err(node.id));
                }
                match chosen {
                    EvalVal::Int(x) => x,
                    EvalVal::Ptr { .. } => return Err(ptr_value_escape_err(node.id)),
                }
            }
            Op::Cast { val, to, signed } => match env[*val] {
                EvalVal::Ptr { .. } => {
                    if *to == ElemTy::Ptr {
                        return Ok(env[*val]);
                    }
                    return Err(ptr_to_int_cast_err(node.id));
                }
                EvalVal::Int(x) => {
                    if *to == ElemTy::Ptr {
                        return Err(ptr_value_escape_err(node.id));
                    }
                    let from = self.nodes[*val].ty;
                    if from.is_int() && *to == ElemTy::F32 {
                        if from == ElemTy::U32 && !*signed {
                            to.cast_i64(x)
                        } else {
                            let iv = from.cast_i128(i128::from(x));
                            let f = if *signed {
                                (iv as i64) as f32
                            } else {
                                (iv as u64) as f32
                            };
                            i64::from(f.to_bits())
                        }
                    } else if from.is_int() && *to == ElemTy::F64 {
                        if from == ElemTy::U64 && !*signed {
                            to.cast_i64(x)
                        } else {
                            let iv = from.cast_i128(i128::from(x));
                            let f = if *signed {
                                (iv as i64) as f64
                            } else {
                                (iv as u64) as f64
                            };
                            f.to_bits() as i64
                        }
                    } else if from == ElemTy::F32 && *to == ElemTy::F64 {
                        (f32::from_bits(x as u32) as f64).to_bits() as i64
                    } else if from == ElemTy::F64 && *to == ElemTy::F32 {
                        i64::from((f64::from_bits(x as u64) as f32).to_bits())
                    } else {
                        to.cast_i64(x)
                    }
                }
            },
            Op::Fma(a, b, c) => {
                let (x, y, z) = (v(*a)?, v(*b)?, v(*c)?);
                if node.ty == ElemTy::F64 {
                    let fa = f64::from_bits(x as u64);
                    let fb = f64::from_bits(y as u64);
                    let fc = f64::from_bits(z as u64);
                    fa.mul_add(fb, fc).to_bits() as i64
                } else if node.ty == ElemTy::F32 {
                    let fa = f32::from_bits(x as u32);
                    let fb = f32::from_bits(y as u32);
                    let fc = f32::from_bits(z as u32);
                    i64::from(fa.mul_add(fb, fc).to_bits())
                } else {
                    x.wrapping_mul(y).wrapping_add(z)
                }
            }
            Op::Abs(a) => {
                let x = v(*a)?;
                if node.ty == ElemTy::F64 {
                    f64::from_bits(x as u64).abs().to_bits() as i64
                } else if node.ty == ElemTy::F32 {
                    i64::from(f32::from_bits(x as u32).abs().to_bits())
                } else {
                    x.wrapping_abs()
                }
            }
            Op::Min(a, b) => {
                let (x, y) = (v(*a)?, v(*b)?);
                if node.ty == ElemTy::F64 {
                    let (fa, fb) = (f64::from_bits(x as u64), f64::from_bits(y as u64));
                    (if fa < fb { fa } else { fb }).to_bits() as i64
                } else if node.ty == ElemTy::F32 {
                    let (fa, fb) = (f32::from_bits(x as u32), f32::from_bits(y as u32));
                    i64::from((if fa < fb { fa } else { fb }).to_bits())
                } else {
                    let va = node.ty.cast_i128(i128::from(x));
                    let vb = node.ty.cast_i128(i128::from(y));
                    va.min(vb) as i64
                }
            }
            Op::Max(a, b) => {
                let (x, y) = (v(*a)?, v(*b)?);
                if node.ty == ElemTy::F64 {
                    let (fa, fb) = (f64::from_bits(x as u64), f64::from_bits(y as u64));
                    (if fa > fb { fa } else { fb }).to_bits() as i64
                } else if node.ty == ElemTy::F32 {
                    let (fa, fb) = (f32::from_bits(x as u32), f32::from_bits(y as u32));
                    i64::from((if fa > fb { fa } else { fb }).to_bits())
                } else {
                    let va = node.ty.cast_i128(i128::from(x));
                    let vb = node.ty.cast_i128(i128::from(y));
                    va.max(vb) as i64
                }
            }
            Op::FSqrt(a) => {
                let x = v(*a)?;
                if node.ty == ElemTy::F64 {
                    f64::from_bits(x as u64).sqrt().to_bits() as i64
                } else {
                    i64::from(f32::from_bits(x as u32).sqrt().to_bits())
                }
            }
            Op::Broadcast { val, .. } => v(*val)?,
            Op::Shuffle { lhs, rhs, .. } => {
                let _ = v(*rhs)?;
                v(*lhs)?
            }
            Op::BarrettDiv {
                val,
                mul_const,
                shift,
                signed,
                ..
            } => {
                let x = v(*val)?;
                let m = u128::from(*mul_const as u64);
                let sh = u32::from(*shift);
                if *signed {
                    let prod = u128::from(x.unsigned_abs()) * m;
                    let q = prod.checked_shr(sh).unwrap_or(0) as i64;
                    if x < 0 { q.wrapping_neg() } else { q }
                } else {
                    let prod = u128::from(x as u64) * m;
                    prod.checked_shr(sh).unwrap_or(0) as i64
                }
            }
            Op::MersenneRem { val, k } => {
                let m = (1u64 << u32::from(*k)) - 1;
                ((v(*val)? as u64) % m) as i64
            }
            Op::NarrowPack {
                lhs, rhs, dst_ty, ..
            } => {
                let _ = v(*rhs)?;
                dst_ty.cast_i64(v(*lhs)?)
            }
            Op::RegionArg { .. } | Op::Gamma { .. } | Op::Theta { .. } | Op::Project { .. } => 0,
        };
        Ok(EvalVal::Int(node.ty.cast_i64(val)))
    }

    /// Binds `op_node` inside `region` to the proof-token `guard_node` that must
    /// strictly dominate it across optimization and code motion.
    pub fn bind_proof_guard(&mut self, region: RegionId, op_node: NodeId, guard_node: NodeId) {
        if let Some(reg) = self.regions.get_mut(region) {
            reg.proof_guards.insert(op_node, guard_node);
        }
    }

    /// Returns `true` iff `guard_id` strictly dominates `op_id` inside `region_id`:
    /// either `guard_id` precedes `op_id` in `region_id`'s `arguments + nodes`,
    /// or `guard_id` resides in a strictly enclosing ancestor region preceding
    /// the owning `Gamma`/`Theta` node.
    #[must_use]
    pub fn guard_dominates(&self, region_id: RegionId, guard_id: NodeId, op_id: NodeId) -> bool {
        let Some(region) = self.regions.get(region_id) else {
            return false;
        };
        let Some(op_pos) = region.nodes.iter().position(|&id| id == op_id) else {
            return false;
        };
        if region.arguments.contains(&guard_id) {
            return true;
        }
        if let Some(guard_pos) = region.nodes.iter().position(|&id| id == guard_id) {
            return guard_pos < op_pos;
        }
        let mut cur_rid = region_id;
        while let Some(parent_id) = self.regions.get(cur_rid).and_then(|r| r.parent) {
            let owner_node = match self.regions[cur_rid].kind {
                RegionKind::GammaBranch { gamma_node, .. } => gamma_node,
                RegionKind::ThetaBody { theta_node } => theta_node,
                RegionKind::Root => return false,
            };
            let Some(parent) = self.regions.get(parent_id) else {
                return false;
            };
            let Some(owner_pos) = parent.nodes.iter().position(|&id| id == owner_node) else {
                return false;
            };
            if parent.arguments.contains(&guard_id) {
                return true;
            }
            if let Some(guard_pos) = parent.nodes.iter().position(|&id| id == guard_id) {
                return guard_pos < owner_pos;
            }
            cur_rid = parent_id;
        }
        false
    }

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
