//! 4-byte `0x62` EVEX 512-bit AVX-512 SIMD instruction decoding and `QF_BV` symbolic execution.

use super::decode::{decode_insn, decode_modrm, read_u8};
use super::mem::{read_rm, read_vec_rm_bits, write_vec_rm_bits};
use super::{DecodedInsn, ExecState, RmOperand, StepCtx, X86Op};
use crate::tv::smt2::{TvError, bv_u64, extract, zero_extend};
use crate::tv::x86_bv::evex::{
    EvexIntAlu, EvexPrefix, decode_evex_prefix, encode_evex_broadcast, encode_evex_vec_alu,
    extend_to_zmm512, total_bits_from_ll,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodedMem {
    pub base: Option<u8>,
    pub index: Option<(u8, u8)>,
    pub disp: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodedEvexKind {
    VecAlu {
        dst: u8,
        lhs: u8,
        rm_reg: Option<u8>,
        rm_mem: Option<DecodedMem>,
        lane_bits: u8,
        ll: u8,
    },
    Mov {
        is_store: bool,
        reg: u8,
        rm_reg: Option<u8>,
        rm_mem: Option<DecodedMem>,
        ll: u8,
        scalar_f32: bool,
    },
    Broadcast {
        dst: u8,
        rm_reg: Option<u8>,
        rm_mem: Option<DecodedMem>,
        from_gpr: bool,
        lane_bits: u8,
        ll: u8,
    },
    XorPs {
        dst: u8,
        lhs: u8,
        rm_reg: Option<u8>,
        rm_mem: Option<DecodedMem>,
        ll: u8,
    },
    Fmadd231Ps {
        dst: u8,
        a: u8,
        b_reg: Option<u8>,
        b_mem: Option<DecodedMem>,
        ll: u8,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodedStreamInsn {
    pub offset: usize,
    pub len: usize,
    pub evex: Option<DecodedEvexKind>,
}

pub fn decode_x86_stream(code: &[u8]) -> Result<Vec<DecodedStreamInsn>, TvError> {
    let (mut out, mut pc) = (Vec::new(), 0usize);
    while pc < code.len() {
        let i = decode_insn(code, pc)?;
        if i.next_pc <= pc || i.next_pc > code.len() {
            return Err(TvError::LoweringStructure(format!(
                "invalid decoded instruction span at offset {pc}"
            )));
        }
        let evex = match i.op {
            X86Op::Evex(e) => Some(e.to_public()),
            _ => None,
        };
        out.push(DecodedStreamInsn {
            offset: pc,
            len: i.next_pc - pc,
            evex,
        });
        pc = i.next_pc;
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum EvexOp {
    VecAlu(EvexIntAlu, u8, u8, RmOperand, u8, u8),
    Mov(bool, u8, RmOperand, u8, bool),
    Broadcast(u8, RmOperand, bool, u8, u8),
    XorPs(u8, u8, RmOperand, u8),
    Fmadd231Ps(u8, u8, RmOperand, u8),
}

fn split_rm(rm: RmOperand) -> (Option<u8>, Option<DecodedMem>) {
    match rm {
        RmOperand::Reg(r) => (Some(r), None),
        RmOperand::Mem(m) => (
            None,
            Some(DecodedMem {
                base: m.base,
                index: m.index,
                disp: m.disp,
            }),
        ),
        RmOperand::RipConst { .. } => (None, None),
    }
}

impl EvexOp {
    pub(super) fn to_public(self) -> DecodedEvexKind {
        use DecodedEvexKind as K;
        match self {
            Self::VecAlu(_, dst, lhs, rm, lane_bits, ll) => {
                let (rm_reg, rm_mem) = split_rm(rm);
                K::VecAlu {
                    dst,
                    lhs,
                    rm_reg,
                    rm_mem,
                    lane_bits,
                    ll,
                }
            }
            Self::Mov(is_store, reg, rm, ll, scalar_f32) => {
                let (rm_reg, rm_mem) = split_rm(rm);
                K::Mov {
                    is_store,
                    reg,
                    rm_reg,
                    rm_mem,
                    ll,
                    scalar_f32,
                }
            }
            Self::Broadcast(dst, rm, from_gpr, lane_bits, ll) => {
                let (rm_reg, rm_mem) = split_rm(rm);
                K::Broadcast {
                    dst,
                    rm_reg,
                    rm_mem,
                    from_gpr,
                    lane_bits,
                    ll,
                }
            }
            Self::XorPs(dst, lhs, rm, ll) => {
                let (rm_reg, rm_mem) = split_rm(rm);
                K::XorPs {
                    dst,
                    lhs,
                    rm_reg,
                    rm_mem,
                    ll,
                }
            }
            Self::Fmadd231Ps(dst, a, b, ll) => {
                let (b_reg, b_mem) = split_rm(b);
                K::Fmadd231Ps {
                    dst,
                    a,
                    b_reg,
                    b_mem,
                    ll,
                }
            }
        }
    }
}

const fn disp8_scale(map: u8, pp: u8, opc: u8, w: u8, ll: u8) -> i32 {
    if (map == 2 && pp == 1 && matches!(opc, 0x18 | 0x58))
        || (map == 1 && pp == 2 && matches!(opc, 0x10 | 0x11))
    {
        4
    } else if map == 2 && pp == 1 && opc == 0x59 && w == 1 {
        8
    } else {
        16 << ll
    }
}

pub(super) fn decode_evex_at(bytes: &[u8], pos: usize) -> Result<(DecodedInsn, usize), TvError> {
    if bytes.len() < pos + 4 {
        return Err(TvError::LoweringStructure(format!(
            "truncated EVEX prefix at {pos}"
        )));
    }
    let ev = decode_evex_prefix(&bytes[pos..pos + 4])?;
    Ok((decode_evex_body(bytes, pos + 4, ev)?, pos + 4))
}

fn dec_modrm(
    bytes: &[u8],
    pos: usize,
    ev: EvexPrefix,
    gpr: bool,
    scale: i32,
) -> Result<(u8, RmOperand, usize), TvError> {
    let m = read_u8(bytes, pos)?;
    let md = (m >> 6) & 3;
    if md == 3 {
        let reg = ((m >> 3) & 7) | (ev.r << 3) | (ev.r2 << 4);
        let rm = (m & 7) | (ev.b << 3) | if gpr { 0 } else { ev.x << 4 };
        return Ok((reg, RmOperand::Reg(rm), pos + 1));
    }
    let (rlo, mut rm, nxt) = decode_modrm(bytes, pos, ev.r, ev.x, ev.b)?;
    if md == 1
        && let RmOperand::Mem(a) = &mut rm
    {
        a.disp = a.disp.saturating_mul(scale);
    }
    Ok((rlo | (ev.r2 << 4), rm, nxt))
}

pub(super) fn decode_evex_body(
    bytes: &[u8],
    pos: usize,
    ev: EvexPrefix,
) -> Result<DecodedInsn, TvError> {
    if ev.aaa != 0 || ev.z != 0 || ev.bcast != 0 {
        return Err(TvError::UnsupportedIr(format!(
            "unsupported EVEX masking/broadcast flags aaa={} z={} b={}",
            ev.aaa, ev.z, ev.bcast
        )));
    }
    let _ = total_bits_from_ll(ev.ll)?;
    let (opc, cur) = (read_u8(bytes, pos)?, pos + 1);
    let sc = disp8_scale(ev.map, ev.pp, opc, ev.w, ev.ll);
    let gpr = ev.map == 2 && ev.pp == 1 && opc == 0x7C;
    let (reg, rm, next_pc) = dec_modrm(bytes, cur, ev, gpr, sc)?;
    use EvexIntAlu as A;
    let op = match (ev.map, ev.pp, ev.w, opc) {
        (1, 1, 0, 0xFE) => EvexOp::VecAlu(A::Add, reg, ev.vvvv, rm, 32, ev.ll),
        (1, 1, 1, 0xD4) => EvexOp::VecAlu(A::Add, reg, ev.vvvv, rm, 64, ev.ll),
        (1, 1, 0, 0xFA) => EvexOp::VecAlu(A::Sub, reg, ev.vvvv, rm, 32, ev.ll),
        (1, 1, 1, 0xFB) => EvexOp::VecAlu(A::Sub, reg, ev.vvvv, rm, 64, ev.ll),
        (1, 1, w, 0xEF) => EvexOp::VecAlu(
            A::Xor,
            reg,
            ev.vvvv,
            rm,
            if w == 0 { 32 } else { 64 },
            ev.ll,
        ),
        (1, 1, w, 0xDB) => EvexOp::VecAlu(
            A::And,
            reg,
            ev.vvvv,
            rm,
            if w == 0 { 32 } else { 64 },
            ev.ll,
        ),
        (1, 1, w, 0xEB) => {
            EvexOp::VecAlu(A::Or, reg, ev.vvvv, rm, if w == 0 { 32 } else { 64 }, ev.ll)
        }
        (2, 1, 0, 0x40) => EvexOp::VecAlu(A::MulLow, reg, ev.vvvv, rm, 32, ev.ll),
        (1, 1 | 2, _, 0x6F | 0x7F) => EvexOp::Mov(opc == 0x7F, reg, rm, ev.ll, false),
        (1, 0, 0, 0x10 | 0x11 | 0x28 | 0x29) => {
            EvexOp::Mov(matches!(opc, 0x11 | 0x29), reg, rm, ev.ll, false)
        }
        (1, 2, 0, 0x10 | 0x11) => EvexOp::Mov(opc == 0x11, reg, rm, 0, true),
        (1, 0, 0, 0x57) => EvexOp::XorPs(reg, ev.vvvv, rm, ev.ll),
        (2, 1, 0, 0x18) => EvexOp::Broadcast(reg, rm, false, 32, ev.ll),
        (2, 1, 0, 0xB8) => EvexOp::Fmadd231Ps(reg, ev.vvvv, rm, ev.ll),
        (2, 1, 0, 0x58) | (2, 1, 1, 0x59) => {
            EvexOp::Broadcast(reg, rm, false, if ev.w == 0 { 32 } else { 64 }, ev.ll)
        }
        (2, 1, w, 0x7C) => {
            if !matches!(rm, RmOperand::Reg(_)) {
                return Err(TvError::UnsupportedIr(
                    "EVEX vpbroadcastd/q GPR opcode 0x7C requires mod=3 register".to_owned(),
                ));
            }
            EvexOp::Broadcast(reg, rm, true, if w == 0 { 32 } else { 64 }, ev.ll)
        }
        _ => {
            return Err(TvError::UnsupportedIr(format!(
                "unsupported EVEX opcode map={} pp={} w={} opc={opc:#04x}",
                ev.map, ev.pp, ev.w
            )));
        }
    };
    Ok(DecodedInsn {
        op: X86Op::Evex(op),
        next_pc,
    })
}

fn read_zmm512(st: &ExecState, r: u8) -> String {
    if let Some(z) = st.zmms.get(&r) {
        return z.clone();
    }
    if r < 16 {
        zero_extend(256, &st.ymms[usize::from(r)])
    } else {
        bv_u64(0, 512)
    }
}

fn write_zmm512(ctx: &mut StepCtx<'_>, st: &mut ExecState, dst: u8, val: String, sfx: &str) {
    let def = ctx
        .builder
        .define_bv(&format!("{}_{sfx}", ctx.tag), 512, &val);
    if dst < 16 {
        let lo = ctx.builder.define_bv(
            &format!("{}_{sfx}_lo", ctx.tag),
            256,
            &extract(255, 0, &def),
        );
        st.ymms[usize::from(dst)] = lo;
    }
    st.zmms.insert(dst, def);
}

fn read_rm_evex(
    ctx: &mut StepCtx<'_>,
    st: &ExecState,
    rm: RmOperand,
    nb: u8,
) -> Result<(String, bool), TvError> {
    match rm {
        RmOperand::Reg(r) => {
            let (z, bits) = (read_zmm512(st, r), u16::from(nb) * 8);
            Ok((
                if bits >= 512 {
                    z
                } else {
                    extract(bits - 1, 0, &z)
                },
                false,
            ))
        }
        RmOperand::Mem(_) => read_vec_rm_bits(ctx.builder, st, ctx.ir, rm, nb, None, &ctx.tag),
        RmOperand::RipConst { .. } => Err(TvError::UnsupportedIr(
            "RIP-relative constant operand is disallowed on EVEX".to_owned(),
        )),
    }
}

fn step_alu(
    k: EvexIntAlu,
    dst: u8,
    lhs: u8,
    rm: RmOperand,
    lb: u8,
    ll: u8,
    mut st: ExecState,
    ctx: &mut StepCtx<'_>,
) -> Result<(), TvError> {
    let bits = total_bits_from_ll(ll)?;
    let (rhs, tr) = read_rm_evex(ctx, &st, rm, u8::try_from(bits / 8).expect("evex bytes"))?;
    if tr {
        ctx.push_trap();
        return Ok(());
    }
    let res = encode_evex_vec_alu(
        k,
        &read_zmm512(&st, lhs),
        &extend_to_zmm512(&rhs, bits),
        u16::from(lb),
        bits,
    );
    write_zmm512(ctx, &mut st, dst, res, "evex_alu");
    ctx.push_next(st);
    Ok(())
}

pub(super) fn step_evex(
    op: EvexOp,
    mut st: ExecState,
    ctx: &mut StepCtx<'_>,
) -> Result<(), TvError> {
    match op {
        EvexOp::VecAlu(k, d, l, rm, lb, ll) => step_alu(k, d, l, rm, lb, ll, st, ctx),
        EvexOp::XorPs(d, l, rm, ll) => step_alu(EvexIntAlu::Xor, d, l, rm, 32, ll, st, ctx),
        EvexOp::Mov(is_st, reg, rm, ll, scalar) => {
            if scalar && matches!(rm, RmOperand::Reg(_)) {
                return Err(TvError::UnsupportedIr(
                    "EVEX vmovss reg-reg merge is outside QF_BV memory subset".to_owned(),
                ));
            }
            let bits = if scalar { 32 } else { total_bits_from_ll(ll)? };
            let nb = u8::try_from(bits / 8).expect("evex bytes");
            if is_st {
                let z = read_zmm512(&st, reg);
                let src = if bits >= 512 {
                    z
                } else {
                    extract(bits - 1, 0, &z)
                };
                match rm {
                    RmOperand::Reg(d) => {
                        write_zmm512(ctx, &mut st, d, extend_to_zmm512(&src, bits), "evex_mov")
                    }
                    RmOperand::Mem(_) | RmOperand::RipConst { .. } => {
                        if write_vec_rm_bits(ctx.builder, &mut st, ctx.ir, rm, &src, nb, &ctx.tag)?
                        {
                            ctx.push_trap();
                            return Ok(());
                        }
                    }
                }
            } else {
                let (ld, tr) = read_rm_evex(ctx, &st, rm, nb)?;
                if tr {
                    ctx.push_trap();
                    return Ok(());
                }
                write_zmm512(ctx, &mut st, reg, extend_to_zmm512(&ld, bits), "evex_ld");
            }
            ctx.push_next(st);
            Ok(())
        }
        EvexOp::Broadcast(dst, rm, gpr, lb, ll) => {
            let bits = total_bits_from_ll(ll)?;
            let (src, tr) = if gpr {
                let (rv, tr) = read_rm(
                    ctx.builder,
                    &st,
                    ctx.ir,
                    ctx.inputs,
                    rm,
                    lb / 8,
                    false,
                    &ctx.tag,
                )?;
                (rv.bv, tr)
            } else {
                read_rm_evex(ctx, &st, rm, lb / 8)?
            };
            if tr {
                ctx.push_trap();
                return Ok(());
            }
            write_zmm512(
                ctx,
                &mut st,
                dst,
                encode_evex_broadcast(&src, u16::from(lb), bits),
                "evex_bcast",
            );
            ctx.push_next(st);
            Ok(())
        }
        EvexOp::Fmadd231Ps(..) => Err(TvError::UnsupportedIr(
            "EVEX vfmadd231ps requires QF_FP verifier, not QF_BV".to_owned(),
        )),
    }
}
