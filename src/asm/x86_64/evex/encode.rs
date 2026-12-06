//! 4-byte `0x62` EVEX instruction encoder, `disp8*N` scaling, and decoder.

use super::super::encode::{RBP, RSP, evex4_bytes, modrm, sib};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvexMem {
    pub base: u8,
    pub index: Option<(u8, u8)>,
    pub disp: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvexDecoded {
    pub opcode: u8,
    pub map: u8,
    pub pp: u8,
    pub w: u8,
    pub ll: u8,
    pub reg: u8,
    pub vvvv: u8,
    pub rm: u8,
    pub md: u8,
    pub sib_index: Option<u8>,
    pub disp_raw: i32,
    pub disp_scaled: i32,
    pub len: usize,
}

const EVEX_LL_SCALE: [i32; 3] = [16, 32, 64];

#[must_use]
pub const fn evex_tuple_scale(map: u8, pp: u8, opc: u8, ll: u8) -> i32 {
    let is_scalar_f32 = (map == 2 && pp == 1 && opc == 0x18)
        || (map == 1 && pp == 2 && (opc == 0x10 || opc == 0x11));
    if is_scalar_f32 {
        4
    } else if (ll as usize) < EVEX_LL_SCALE.len() {
        EVEX_LL_SCALE[ll as usize]
    } else {
        16
    }
}

fn encode_evex_mem_core(
    p: [u8; 4],
    opc: u8,
    reg: u8,
    mem: EvexMem,
    tuple_scale: Option<i32>,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(11);
    out.extend_from_slice(&p);
    out.push(opc);
    let disp_i8 = tuple_scale.and_then(|s| {
        (s > 0 && mem.disp % s == 0)
            .then(|| i8::try_from(mem.disp / s).ok())
            .flatten()
    });
    let (md, d8): (u8, Option<i8>) = if mem.disp == 0 {
        if (mem.base & 7) == RBP {
            (1, Some(0))
        } else {
            (0, None)
        }
    } else if let Some(v) = disp_i8 {
        (1, Some(v))
    } else {
        (2, None)
    };
    if mem.index.is_some() || (mem.base & 7) == RSP {
        let (si, sc) = mem.index.unwrap_or((RSP, 0));
        out.extend_from_slice(&[modrm(md, reg, RSP), sib(sc, si, mem.base)]);
    } else {
        out.push(modrm(md, reg, mem.base));
    }
    if let Some(v) = d8 {
        out.push(v as u8);
    } else if md == 2 {
        out.extend_from_slice(&mem.disp.to_le_bytes());
    }
    out
}

#[must_use]
pub fn encode_evex_mem_compressed(
    p: [u8; 4],
    opc: u8,
    reg: u8,
    mem: EvexMem,
    tuple_scale: i32,
) -> Vec<u8> {
    encode_evex_mem_core(p, opc, reg, mem, Some(tuple_scale))
}

#[must_use]
pub fn encode_evex_mem_exact_disp(p: [u8; 4], opc: u8, reg: u8, mem: EvexMem) -> Vec<u8> {
    encode_evex_mem_core(p, opc, reg, mem, None)
}

pub(super) fn encode_evex_mem_op(
    vreg: u8,
    mem: EvexMem,
    spec: [u8; 4],
    exact_disp: bool,
) -> Vec<u8> {
    let [map, pp, opc, ll] = spec;
    let p = evex4_bytes(
        vreg,
        mem.index.map_or(0, |(i, _)| i),
        mem.base,
        0,
        false,
        map,
        0,
        pp,
        ll,
    );
    if exact_disp {
        encode_evex_mem_exact_disp(p, opc, vreg, mem)
    } else {
        encode_evex_mem_compressed(p, opc, vreg, mem, evex_tuple_scale(map, pp, opc, ll))
    }
}

#[must_use]
pub fn encode_evex_vmovups_load(vreg: u8, mem: EvexMem, ll: u8) -> Vec<u8> {
    encode_evex_mem_op(vreg, mem, [1, 0, 0x10, ll], false)
}

#[must_use]
pub fn encode_evex_vmovups_store(mem: EvexMem, vreg: u8, ll: u8) -> Vec<u8> {
    encode_evex_mem_op(vreg, mem, [1, 0, 0x11, ll], false)
}

pub(crate) const fn encode_evex_rr_w(
    dst: u8,
    src1: u8,
    src2: u8,
    map: u8,
    w: u8,
    pp: u8,
    opc: u8,
    ll: u8,
) -> [u8; 6] {
    let p = evex4_bytes(dst, 0, src2, src1, true, map, w, pp, ll);
    [p[0], p[1], p[2], p[3], opc, modrm(3, dst, src2)]
}

#[must_use]
pub const fn encode_evex_vmovups_rr(dst: u8, src: u8, ll: u8) -> [u8; 6] {
    encode_evex_rr_w(dst, 0, src, 1, 0, 0, 0x10, ll)
}

#[must_use]
pub fn encode_evex_vmovss_load(xmm_dst: u8, mem: EvexMem) -> Vec<u8> {
    encode_evex_mem_op(xmm_dst, mem, [1, 2, 0x10, 0], false)
}

#[must_use]
pub fn encode_evex_vmovss_store(mem: EvexMem, xmm_src: u8) -> Vec<u8> {
    encode_evex_mem_op(xmm_src, mem, [1, 2, 0x11, 0], false)
}

#[must_use]
pub fn encode_evex_vbroadcastss_mem(vreg: u8, mem: EvexMem, ll: u8) -> Vec<u8> {
    encode_evex_mem_op(vreg, mem, [2, 1, 0x18, ll], false)
}

#[must_use]
pub const fn encode_evex_vfmadd231ps(dst: u8, src1: u8, src2: u8, ll: u8) -> [u8; 6] {
    encode_evex_rr_w(dst, src1, src2, 2, 0, 1, 0xB8, ll)
}

#[must_use]
pub const fn encode_evex_vxorps(dst: u8, src1: u8, src2: u8, ll: u8) -> [u8; 6] {
    encode_evex_rr_w(dst, src1, src2, 1, 0, 0, 0x57, ll)
}

#[must_use]
pub const fn encode_vzeroupper() -> [u8; 3] {
    [0xC5, 0xF8, 0x77]
}

pub fn decode_evex_insn(slice: &[u8]) -> Result<EvexDecoded, String> {
    if slice.len() < 6 || slice[0] != 0x62 {
        return Err("expected >= 6 byte 0x62 EVEX instruction".to_owned());
    }
    let (p0, p1, p2, opc, modrm_b) = (slice[1], slice[2], slice[3], slice[4], slice[5]);
    if (p0 & 0x0C) != 0 || (p1 & 0x04) == 0 || (p2 & 0x07) != 0 {
        return Err("invalid EVEX fixed header or mask/broadcast bits".to_owned());
    }
    let map = p0 & 3;
    if !matches!(map, 1..=3) {
        return Err(format!("invalid EVEX map={map}"));
    }
    let (r, x, b, r2) = (
        (!p0 >> 7) & 1,
        (!p0 >> 6) & 1,
        (!p0 >> 5) & 1,
        (!p0 >> 4) & 1,
    );
    let (w, pp, ll) = ((p1 >> 7) & 1, p1 & 3, (p2 >> 5) & 3);
    let (md, reg, vvvv) = (
        modrm_b >> 6,
        (r2 << 4) | (r << 3) | ((modrm_b >> 3) & 7),
        (((!p2 >> 3) & 1) << 4) | ((!p1 >> 3) & 0x0F),
    );
    let (rm, sib_index, disp_raw, disp_scaled, len) = if md == 3 {
        ((x << 4) | (b << 3) | (modrm_b & 7), None, 0, 0, 6)
    } else {
        let (rm3, mut pos) = (modrm_b & 7, 6usize);
        let (rm, sib_index, no_base) = if rm3 == 4 {
            let sb = *slice
                .get(pos)
                .ok_or_else(|| "truncated EVEX SIB".to_owned())?;
            pos += 1;
            let idx = (x << 3) | ((sb >> 3) & 7);
            (
                (b << 3) | (sb & 7),
                (idx != RSP).then_some(idx),
                md == 0 && (sb & 7) == 5,
            )
        } else {
            ((b << 3) | rm3, None, md == 0 && rm3 == 5)
        };
        let scale = evex_tuple_scale(map, pp, opc, ll);
        let (dr, ds) = if no_base || md == 2 {
            let s = slice
                .get(pos..pos + 4)
                .ok_or_else(|| "truncated EVEX disp32".to_owned())?;
            pos += 4;
            let d = i32::from_le_bytes([s[0], s[1], s[2], s[3]]);
            (d, d)
        } else if md == 1 {
            let d = i32::from(
                *slice
                    .get(pos)
                    .ok_or_else(|| "truncated EVEX disp8".to_owned())? as i8,
            );
            pos += 1;
            (d, d.saturating_mul(scale))
        } else {
            (0, 0)
        };
        (rm, sib_index, dr, ds, pos)
    };
    Ok(EvexDecoded {
        opcode: opc,
        map,
        pp,
        w,
        ll,
        reg,
        vvvv,
        rm,
        md,
        sib_index,
        disp_raw,
        disp_scaled,
        len,
    })
}
