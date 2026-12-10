//! Symbolic machine state, memory/stack/RipConst addressing, and phi joins.

use std::collections::BTreeMap;

use crate::ir::{BufAccess, Function};
use crate::tv::smt2::{
    SmtBuilder, TvError, arr_select, arr_store, bv_i64, bv_u64, bvadd, bvmul, bvsdiv,
    cast_bv64_to_elem_ty, concat, extract, sign_extend, smt_ite, zero_extend,
};
use crate::tv::x86_decode::mem::{concat_le_lanes, extract_w, mask_for_width, zext_to_64};
use crate::tv::x86_decode::{MemAddr, RSP, RmOperand};

use super::schema::WitnessLoc;
use super::step_alu::LocalFlags;

#[derive(Clone, Debug)]
pub struct LocalVal {
    pub bv: String,
    pub concrete: Option<u64>,
    pub ptr: Option<(usize, i64)>,
    pub stack_off: Option<i64>,
}

fn join_opt_field<T: Copy + PartialEq>(
    arms: &[(String, LocalState)],
    pick: impl Fn(&LocalState) -> Option<T>,
) -> Option<T> {
    let first = pick(&arms[0].1)?;
    arms[1..]
        .iter()
        .try_fold(first, |acc, (_, s)| (pick(s) == Some(acc)).then_some(acc))
}

fn join_str_field(
    arms: &[(String, LocalState)],
    pick: impl Fn(&LocalState) -> &str,
) -> Option<String> {
    let first = pick(&arms[0].1);
    if arms[1..]
        .iter()
        .try_fold(first, |acc, (_, s)| (pick(s) == acc).then_some(acc))
        .is_some()
    {
        return None;
    }
    let tail = pick(&arms.last().expect("arms").1).to_owned();
    Some(
        arms[..arms.len() - 1]
            .iter()
            .rev()
            .fold(tail, |acc, (c, st)| smt_ite(c, pick(st), &acc)),
    )
}

impl LocalVal {
    pub fn sym(bv: String) -> Self {
        Self {
            bv,
            concrete: None,
            ptr: None,
            stack_off: None,
        }
    }
    pub fn imm(b: &mut SmtBuilder, tag: &str, v: u64) -> Self {
        Self {
            bv: b.define_bv(tag, 64, &bv_u64(v, 64)),
            concrete: Some(v),
            ptr: None,
            stack_off: None,
        }
    }
    pub fn ptr_val(bv: String, buf_id: usize, off: i64, conc: Option<u64>) -> Self {
        Self {
            bv,
            concrete: conc,
            ptr: Some((buf_id, off)),
            stack_off: None,
        }
    }
    fn join_arms(
        b: &mut SmtBuilder,
        name: &str,
        arms: &[(String, LocalState)],
        pick: impl Fn(&LocalState) -> &LocalVal,
    ) -> Self {
        let bv = join_str_field(arms, |s| &pick(s).bv).map_or_else(
            || pick(&arms[0].1).bv.clone(),
            |e| b.define_bv(name, 64, &e),
        );
        Self {
            bv,
            concrete: join_opt_field(arms, |s| pick(s).concrete),
            ptr: join_opt_field(arms, |s| pick(s).ptr),
            stack_off: join_opt_field(arms, |s| pick(s).stack_off),
        }
    }
}

pub(super) enum MemTarget {
    NullTrap,
    Stack(i64),
    General,
}

#[derive(Clone, Debug)]
pub struct LocalState {
    pub regs: [LocalVal; 16],
    pub ymms: [String; 16],
    pub flags: LocalFlags,
    pub rsp_off: i64,
    pub stack: BTreeMap<i64, LocalVal>,
    pub vec_stack: BTreeMap<i64, String>,
    pub mems: Vec<String>,
}

pub enum StepOutcome {
    Next(usize),
    Ret,
    Jmp(usize),
    Branch {
        cond: String,
        taken: usize,
        fall: usize,
    },
    Trap,
}

impl LocalState {
    pub fn read_loc(&self, loc: WitnessLoc) -> Result<String, TvError> {
        match loc {
            WitnessLoc::Gpr(r) => self
                .regs
                .get(usize::from(r))
                .map(|v| v.bv.clone())
                .ok_or_else(|| TvError::LoweringStructure(format!("bad GPR {r}"))),
            WitnessLoc::Xmm(r) => self
                .ymms
                .get(usize::from(r))
                .map(|y| extract(63, 0, y))
                .ok_or_else(|| TvError::LoweringStructure(format!("bad XMM {r}"))),
            WitnessLoc::Ymm(r) => self
                .ymms
                .get(usize::from(r))
                .cloned()
                .ok_or_else(|| TvError::LoweringStructure(format!("bad YMM {r}"))),
            WitnessLoc::StackSlot(s) => self
                .stack
                .get(&(-i64::from(s)))
                .or_else(|| self.stack.get(&i64::from(s)))
                .map(|v| v.bv.clone())
                .ok_or_else(|| TvError::LoweringStructure(format!("unread stack slot {s}"))),
            WitnessLoc::Imm(v) => Ok(bv_i64(v, 64)),
        }
    }

    pub fn write_loc(
        &mut self,
        b: &mut SmtBuilder,
        loc: WitnessLoc,
        val: LocalVal,
        tag: &str,
    ) -> Result<(), TvError> {
        match loc {
            WitnessLoc::Gpr(r) if usize::from(r) < 16 => {
                self.regs[usize::from(r)] = val;
                Ok(())
            }
            WitnessLoc::Xmm(r) if usize::from(r) < 16 => {
                self.ymms[usize::from(r)] = b.define_bv(tag, 256, &zero_extend(192, &val.bv));
                Ok(())
            }
            WitnessLoc::Ymm(r) => Err(TvError::LoweringStructure(format!(
                "cannot write 64-bit scalar to Ymm({r})"
            ))),
            WitnessLoc::StackSlot(s) => {
                self.stack.insert(-i64::from(s), val);
                Ok(())
            }
            _ => Err(TvError::LoweringStructure(format!(
                "cannot write loc {loc:?}"
            ))),
        }
    }

    pub(super) fn set_xmm_f32(
        &mut self,
        b: &mut SmtBuilder,
        dst: u8,
        keep_lhs: Option<u8>,
        v32: &str,
        tag: &str,
    ) {
        let expr = keep_lhs.map_or_else(
            || zero_extend(224, v32),
            |src| {
                zero_extend(
                    128,
                    &concat(&extract(127, 32, &self.ymms[usize::from(src)]), v32),
                )
            },
        );
        self.ymms[usize::from(dst)] = b.define_bv(tag, 256, &expr);
    }

    pub(super) fn classify_mem_addr(&self, addr: MemAddr) -> MemTarget {
        if addr.index.is_none() {
            if let Some(r) = addr.base {
                let rv = &self.regs[usize::from(r)];
                if rv.ptr.is_none() && rv.concrete == Some(0) && addr.disp == 0 {
                    return MemTarget::NullTrap;
                }
                let base_off = if r == RSP {
                    Some(self.rsp_off)
                } else {
                    rv.stack_off
                };
                if let Some(off) = base_off {
                    return MemTarget::Stack(off + i64::from(addr.disp));
                }
            }
        }
        MemTarget::General
    }

    pub fn merge_arms(
        b: &mut SmtBuilder,
        p: &str,
        arms: &[(String, LocalState)],
    ) -> Result<Self, TvError> {
        if arms.len() == 1 {
            return Ok(arms[0].1.clone());
        }
        let f = &arms[0].1;
        if !arms.iter().all(|(_, s)| s.rsp_off == f.rsp_off) {
            return Err(TvError::LoweringStructure(format!(
                "rsp_off mismatch at join ({})",
                f.rsp_off
            )));
        }
        let regs = std::array::from_fn(|r| {
            LocalVal::join_arms(b, &format!("{p}_r{r}"), arms, |s| &s.regs[r])
        });
        let ymms = std::array::from_fn(|r| {
            join_str_field(arms, |s| &s.ymms[r]).map_or_else(
                || f.ymms[r].clone(),
                |e| b.define_bv(&format!("{p}_y{r}"), 256, &e),
            )
        });
        let mf = |g: fn(&LocalFlags) -> &str| {
            join_str_field(arms, |s| g(&s.flags)).unwrap_or_else(|| g(&f.flags).to_owned())
        };
        let mems = (0..f.mems.len())
            .map(|i| {
                join_str_field(arms, |s| &s.mems[i]).map_or_else(
                    || f.mems[i].clone(),
                    |e| b.define_array(&format!("{p}_m{i}"), &e),
                )
            })
            .collect();
        let mut stack = BTreeMap::new();
        for &off in f.stack.keys() {
            if arms.iter().all(|(_, s)| s.stack.contains_key(&off)) {
                let name = format!("{p}_s{}", off_tag(off));
                stack.insert(off, LocalVal::join_arms(b, &name, arms, |s| &s.stack[&off]));
            }
        }
        let mut vec_stack = BTreeMap::new();
        for &off in f.vec_stack.keys() {
            if arms.iter().all(|(_, s)| s.vec_stack.contains_key(&off)) {
                let name = format!("{p}_v{}", off_tag(off));
                let bv = join_str_field(arms, |s| &s.vec_stack[&off]).map_or_else(
                    || f.vec_stack[&off].clone(),
                    |e| b.define_bv(&name, 256, &e),
                );
                vec_stack.insert(off, bv);
            }
        }
        Ok(Self {
            regs,
            ymms,
            flags: LocalFlags {
                zf: mf(|fl| &fl.zf),
                sf: mf(|fl| &fl.sf),
                cf: mf(|fl| &fl.cf),
                of: mf(|fl| &fl.of),
            },
            rsp_off: f.rsp_off,
            stack,
            vec_stack,
            mems,
        })
    }
}

fn off_tag(off: i64) -> String {
    if off < 0 {
        format!("n{}", -off)
    } else {
        format!("p{off}")
    }
}

pub(super) fn read_rip_const(
    b: &mut SmtBuilder,
    text: &[u8],
    code_len: usize,
    target_pc: usize,
    bytes: u8,
    tag: &str,
) -> Result<(String, Option<u64>), TvError> {
    if !matches!(bytes, 1 | 2 | 4 | 8 | 16 | 32) {
        return Err(TvError::UnsupportedIr(format!(
            "RipConst width {bytes}B unsupported"
        )));
    }
    let end = target_pc
        .checked_add(usize::from(bytes))
        .ok_or_else(|| TvError::LoweringStructure("RipConst overflow".to_owned()))?;
    if target_pc < code_len || end > text.len() {
        return Err(TvError::LoweringStructure(format!(
            "RipConst [{target_pc}..{end}) outside pool [{code_len}..{})",
            text.len()
        )));
    }
    let s = &text[target_pc..end];
    let bits = u16::from(bytes) * 8;
    if bytes <= 8 {
        let mut buf = [0u8; 8];
        buf[..usize::from(bytes)].copy_from_slice(s);
        let v = u64::from_le_bytes(buf);
        return Ok((
            b.define_bv(&format!("{tag}_rc"), bits, &bv_u64(v, bits)),
            Some(v),
        ));
    }
    let lanes: Vec<String> = s
        .chunks_exact(8)
        .map(|c| bv_u64(u64::from_le_bytes(c.try_into().expect("8B")), 64))
        .collect();
    Ok((
        b.define_bv(&format!("{tag}_rc"), bits, &concat_le_lanes(&lanes)),
        None,
    ))
}

pub(super) fn resolve_mem_elem_idx(
    b: &mut SmtBuilder,
    st: &LocalState,
    ir: &Function,
    addr: MemAddr,
    tag: &str,
) -> Result<(usize, String), TvError> {
    let base_r = addr
        .base
        .ok_or_else(|| TvError::LoweringStructure("mem missing base".to_owned()))?;
    let (b_idx, base_off) = st.regs[usize::from(base_r)]
        .ptr
        .ok_or_else(|| TvError::LoweringStructure(format!("mem access via non-buf r{base_r}")))?;
    let eb = i64::from(
        ir.bufs
            .get(b_idx)
            .ok_or_else(|| TvError::LoweringStructure(format!("bad buf {b_idx}")))?
            .elem_ty
            .bytes(),
    )
    .max(1);
    let disp = base_off + i64::from(addr.disp);
    let idx_bv = if let Some((ir_reg, scale)) = addr.index {
        let (iv, si) = (&st.regs[usize::from(ir_reg)], i64::from(scale));
        if si == eb && disp % eb == 0 {
            let d = disp / eb;
            if d == 0 {
                iv.bv.clone()
            } else {
                b.define_bv(&format!("{tag}_idx"), 64, &bvadd(&iv.bv, &bv_i64(d, 64)))
            }
        } else {
            let sc = bvmul(&iv.bv, &bv_i64(si, 64));
            let boff = if disp == 0 {
                sc
            } else {
                bvadd(&sc, &bv_i64(disp, 64))
            };
            let elem_idx = if eb == 1 {
                boff
            } else {
                bvsdiv(&boff, &bv_i64(eb, 64))
            };
            b.define_bv(&format!("{tag}_idx"), 64, &elem_idx)
        }
    } else {
        b.define_bv(&format!("{tag}_idx"), 64, &bv_i64(disp / eb, 64))
    };
    Ok((b_idx, idx_bv))
}

fn extend_loaded(expr: &str, bits: u16, signed: bool) -> String {
    let w = extract_w(expr, bits);
    if bits >= 64 {
        w
    } else if signed {
        sign_extend(64 - bits, &w)
    } else {
        zero_extend(64 - bits, &w)
    }
}

pub(super) fn read_scalar_rm(
    b: &mut SmtBuilder,
    st: &LocalState,
    ir: &Function,
    text: &[u8],
    code_len: usize,
    rm: RmOperand,
    bytes: u8,
    signed: bool,
    tag: &str,
) -> Result<Option<LocalVal>, TvError> {
    let bits = u16::from(bytes) * 8;
    match rm {
        RmOperand::Reg(r) => {
            let rv = &st.regs[usize::from(r)];
            if bytes == 8 {
                return Ok(Some(rv.clone()));
            }
            let bv = b.define_bv(
                &format!("{tag}_rm"),
                64,
                &extend_loaded(&rv.bv, bits, signed),
            );
            let conc = rv.concrete.map(|v| {
                let m = mask_for_width(v, bits);
                if signed {
                    let sh = 64 - u32::from(bits);
                    (((m << sh) as i64) >> sh) as u64
                } else {
                    m
                }
            });
            Ok(Some(LocalVal {
                bv,
                concrete: conc,
                ptr: None,
                stack_off: None,
            }))
        }
        RmOperand::RipConst { target_pc } => {
            let (raw, conc) = read_rip_const(b, text, code_len, target_pc, bytes, tag)?;
            let bv = if bits < 64 {
                b.define_bv(
                    &format!("{tag}_rcx"),
                    64,
                    &extend_loaded(&raw, bits, signed),
                )
            } else {
                raw
            };
            Ok(Some(LocalVal {
                bv,
                concrete: conc,
                ptr: None,
                stack_off: None,
            }))
        }
        RmOperand::Mem(addr) => match st.classify_mem_addr(addr) {
            MemTarget::NullTrap => Ok(None),
            MemTarget::Stack(soff) => {
                let rv = st.stack.get(&soff).ok_or_else(|| {
                    TvError::LoweringStructure(format!("uninit stack read at {soff}"))
                })?;
                Ok(Some(if bytes == 8 {
                    rv.clone()
                } else {
                    LocalVal::sym(b.define_bv(
                        &format!("{tag}_stk"),
                        64,
                        &extend_loaded(&rv.bv, bits, signed),
                    ))
                }))
            }
            MemTarget::General => {
                let (bi, idx_bv) = resolve_mem_elem_idx(b, st, ir, addr, tag)?;
                let decl = &ir.bufs[bi];
                let elem_bytes = usize::from(decl.elem_ty.bytes()).max(1);
                let req_bytes = usize::from(bytes);
                if req_bytes > elem_bytes && req_bytes.is_multiple_of(elem_bytes) {
                    let elem_bits = u16::try_from(elem_bytes * 8).expect("elem bits fit u16");
                    let n_elems = req_bytes / elem_bytes;
                    let mut lanes = Vec::with_capacity(n_elems);
                    for k in 0..n_elems {
                        let idx_k = if k == 0 {
                            idx_bv.clone()
                        } else {
                            bvadd(&idx_bv, &bv_u64(k as u64, 64))
                        };
                        let raw = arr_select(&st.mems[bi], &idx_k);
                        let canon = cast_bv64_to_elem_ty(&raw, decl.elem_ty);
                        lanes.push(extract_w(&canon, elem_bits));
                    }
                    let packed = concat_le_lanes(&lanes);
                    let wide = if bits >= 64 {
                        packed
                    } else if signed {
                        sign_extend(64 - bits, &packed)
                    } else {
                        zero_extend(64 - bits, &packed)
                    };
                    Ok(Some(LocalVal::sym(b.define_bv(
                        &format!("{tag}_ld"),
                        64,
                        &wide,
                    ))))
                } else {
                    Ok(Some(LocalVal::sym(b.define_bv(
                        &format!("{tag}_ld"),
                        64,
                        &extend_loaded(&arr_select(&st.mems[bi], &idx_bv), bits, signed),
                    ))))
                }
            }
        },
    }
}

pub(super) fn write_scalar_rm(
    b: &mut SmtBuilder,
    st: &mut LocalState,
    ir: &Function,
    rm: RmOperand,
    val: LocalVal,
    bytes: u8,
    tag: &str,
) -> Result<bool, TvError> {
    let bits = u16::from(bytes) * 8;
    match rm {
        RmOperand::Reg(r) => {
            st.regs[usize::from(r)] = if bytes == 8 {
                val
            } else {
                LocalVal {
                    bv: b.define_bv(
                        &format!("{tag}_wr"),
                        64,
                        &zext_to_64(&extract_w(&val.bv, bits), bits),
                    ),
                    concrete: val.concrete.map(|v| mask_for_width(v, bits)),
                    ptr: None,
                    stack_off: None,
                }
            };
            Ok(false)
        }
        RmOperand::RipConst { .. } => {
            Err(TvError::LoweringStructure("write to RipConst".to_owned()))
        }
        RmOperand::Mem(addr) => match st.classify_mem_addr(addr) {
            MemTarget::NullTrap => Ok(true),
            MemTarget::Stack(soff) => {
                st.stack.insert(soff, val);
                Ok(false)
            }
            MemTarget::General => {
                let (bi, idx_bv) = resolve_mem_elem_idx(b, st, ir, addr, tag)?;
                let decl = &ir.bufs[bi];
                if !matches!(decl.access, BufAccess::MutNoAlias) {
                    return Err(TvError::LoweringStructure(format!(
                        "write to read-only buffer {bi}"
                    )));
                }
                let nxt = arr_store(
                    &st.mems[bi],
                    &idx_bv,
                    &cast_bv64_to_elem_ty(&val.bv, decl.elem_ty),
                );
                st.mems[bi] = b.define_array(&format!("{tag}_st"), &nxt);
                Ok(false)
            }
        },
    }
}
