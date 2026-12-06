use super::super::vex::modrm_tail_len;
use super::{HW_RBP, HW_RSP};

/// Returns `true` if `slice` is a `0x0F 0x18` prefetch opcode (with optional REX prefix).
pub(in crate::tcb::check_lowering) fn is_prefetch_t0_bytes(slice: &[u8]) -> bool {
    let mut pos = 0usize;
    if matches!(slice.get(pos), Some(&b) if (0x40..=0x4F).contains(&b)) {
        pos += 1;
    }
    slice.get(pos) == Some(&0x0F) && slice.get(pos + 1) == Some(&0x18)
}

/// Decodes `(hw_base, hw_index)` from a strict `prefetcht0` (`0x0F 0x18 /1`, `mod != 3`)
/// instruction, returning the total decoded byte length alongside base/index registers.
fn decode_prefetch_t0_full(slice: &[u8]) -> Result<(u8, Option<u8>, usize), String> {
    let mut pos = 0usize;
    let mut rex = 0u8;
    if let Some(&b) = slice.get(pos)
        && (0x40..=0x4F).contains(&b)
    {
        rex = b;
        pos += 1;
    }
    if slice.get(pos) != Some(&0x0F) || slice.get(pos + 1) != Some(&0x18) {
        return Err("expected 0x0F 0x18 prefetcht0 opcode".to_owned());
    }
    pos += 2;
    let rex_r = (rex >> 2) & 1;
    let rex_x = (rex >> 1) & 1;
    let rex_b = rex & 1;
    if rex_r != 0 {
        return Err("prefetcht0 forbids REX.R != 0 (/reg must be 1)".to_owned());
    }
    let modrm = *slice
        .get(pos)
        .ok_or_else(|| "missing ModRM for 0x0F 0x18 prefetcht0".to_owned())?;
    let md = modrm >> 6;
    let reg3 = (modrm >> 3) & 7;
    let rm = modrm & 7;
    if md == 3 {
        return Err("0x0F 0x18 prefetcht0 forbids mod == 3 register operand".to_owned());
    }
    if reg3 != 1 {
        return Err(format!(
            "0x0F 0x18 /{reg3} disallowed: only /1 (prefetcht0) is permitted"
        ));
    }
    let (hw_base, hw_index) = if rm != 4 {
        if md == 0 && rm == 5 {
            return Err("prefetcht0 cannot use RIP-relative disp32 without GPR base".to_owned());
        }
        ((rex_b << 3) | rm, None)
    } else {
        let sib = *slice
            .get(pos + 1)
            .ok_or_else(|| "missing SIB for prefetcht0".to_owned())?;
        if md == 0 && (sib & 7) == 5 {
            return Err("prefetcht0 SIB cannot omit base GPR".to_owned());
        }
        let sib_base = (rex_b << 3) | (sib & 7);
        let sib_idx = (rex_x << 3) | ((sib >> 3) & 7);
        let idx = if sib_idx == HW_RSP {
            None
        } else {
            Some(sib_idx)
        };
        (sib_base, idx)
    };
    let tail = modrm_tail_len(&slice[pos..])?;
    Ok((hw_base, hw_index, pos + tail))
}

/// Validates a `0x0F 0x18` instruction slice in `binary.rs` (`mod != 3` and `/reg == 1`).
pub(in crate::tcb::check_lowering) fn check_prefetch_t0_slice(slice: &[u8]) -> Result<(), String> {
    decode_prefetch_t0_regs(slice).map(|_| ())
}

/// Extracts `(hw_base, hw_index)` from a `0x0F 0x18` instruction for `def_init.rs`.
pub(in crate::tcb::check_lowering) fn decode_prefetch_t0_regs(
    slice: &[u8],
) -> Result<(u8, Option<u8>), String> {
    let (base, idx, decoded) = decode_prefetch_t0_full(slice)?;
    if decoded != slice.len() {
        return Err(format!(
            "prefetcht0 length mismatch: decoded {decoded} != {}",
            slice.len()
        ));
    }
    Ok((base, idx))
}

#[derive(Clone, Copy, Debug)]
pub(super) struct DecodedMemOp {
    pub(super) hw_base: u8,
    pub(super) hw_index: Option<u8>,
    pub(super) scale_shift: u8,
    pub(super) disp: i32,
    pub(super) access_bytes: u32,
}

fn decode_modrm_sib_disp(
    rest: &[u8],
    rex_x: u8,
    rex_b: u8,
) -> Result<(u8, Option<u8>, u8, i32, usize), String> {
    let modrm = *rest
        .first()
        .ok_or_else(|| "missing ModRM for memory operand".to_owned())?;
    let md = modrm >> 6;
    let rm = modrm & 7;
    if md == 3 {
        return Err("memory operand cannot use mod == 3".to_owned());
    }
    let mut pos = 1usize;
    let (hw_base, hw_index, scale_shift, sib_disp32) = if rm == 4 {
        let sib = *rest
            .get(pos)
            .ok_or_else(|| "missing SIB for memory operand".to_owned())?;
        pos += 1;
        let sc = (sib >> 6) & 3;
        let idx_raw = (rex_x << 3) | ((sib >> 3) & 7);
        let base_raw = (rex_b << 3) | (sib & 7);
        let hw_idx = if idx_raw == HW_RSP {
            None
        } else {
            Some(idx_raw)
        };
        (base_raw, hw_idx, sc, md == 0 && (sib & 7) == 5)
    } else {
        if md == 0 && rm == 5 {
            return Err("RIP-relative addressing disallowed for scratch memory op".to_owned());
        }
        ((rex_b << 3) | rm, None, 0, false)
    };
    let disp = if sib_disp32 || md == 2 {
        let raw = rest
            .get(pos..pos + 4)
            .ok_or_else(|| "missing disp32 for memory operand".to_owned())?;
        pos += 4;
        i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])
    } else if md == 1 {
        let b = *rest
            .get(pos)
            .ok_or_else(|| "missing disp8 for memory operand".to_owned())?;
        pos += 1;
        i32::from(b as i8)
    } else {
        0
    };
    Ok((hw_base, hw_index, scale_shift, disp, pos))
}

/// Returns `(access_bytes, disp8_scale)` for an EVEX memory operand per Intel SDM tuple rules.
fn evex_mem_tuple_bytes(
    map: u8,
    pp: u8,
    w: u8,
    ll: u8,
    evex_b: u8,
    opc: u8,
) -> Result<(u32, i32), String> {
    let vec_bytes: u32 = match ll {
        0 => 16,
        1 => 32,
        2 => 64,
        _ => return Err(format!("invalid EVEX vector length ll={ll}")),
    };
    let no_bcast = |bytes: u32| -> Result<(u32, i32), String> {
        if evex_b != 0 {
            return Err(format!(
                "EVEX broadcast b=1 disallowed on map={map} pp={pp} opc={opc:#04x}"
            ));
        }
        Ok((bytes, bytes as i32))
    };
    let fv = |elem: u32| -> Result<(u32, i32), String> {
        let bytes = if evex_b != 0 { elem } else { vec_bytes };
        Ok((bytes, bytes as i32))
    };
    match (map, pp, w, opc) {
        (1, 2, 0, 0x10 | 0x11) | (2, 1, 0, 0x18 | 0x58) | (1, 1, 0, 0x6E | 0x7E) => no_bcast(4),
        (1, 3, 1, 0x10 | 0x11)
        | (2, 1, 1, 0x19 | 0x59)
        | (1, 1, 1, 0x6E | 0x7E | 0xD6)
        | (1, 2, 1, 0x7E) => no_bcast(8),
        (2, 1, 0, 0x78) => no_bcast(1),
        (2, 1, 0, 0x79) => no_bcast(2),
        (1, 0, 0, 0x10 | 0x11 | 0x28 | 0x29)
        | (1, 1, 1, 0x10 | 0x11 | 0x28 | 0x29)
        | (1, 1..=3, _, 0x6F | 0x7F) => no_bcast(vec_bytes),
        (1, 0, 0, 0x54..=0x59 | 0x5C | 0x5E)
        | (1, 1, 0, 0xDB | 0xEB | 0xEF | 0xFA | 0xFE)
        | (2, 1, 0, 0x40 | 0x98 | 0xA8 | 0xB8) => fv(4),
        (1, 1, 1, 0x54..=0x59 | 0x5C | 0x5E | 0xD4 | 0xDB | 0xEB | 0xEF | 0xFB)
        | (2, 1, 1, 0x40 | 0x98 | 0xA8 | 0xB8) => fv(8),
        _ => Err(format!(
            "unsupported EVEX memory opcode map={map} pp={pp} w={w} opc={opc:#04x}"
        )),
    }
}

pub(super) fn decode_mem_access(slice: &[u8]) -> Result<DecodedMemOp, String> {
    if slice.is_empty() {
        return Err("empty memory instruction".to_owned());
    }
    match slice[0] {
        0xC5 => {
            let b1 = *slice.get(1).ok_or_else(|| "truncated VEX2".to_owned())?;
            let opc = *slice
                .get(2)
                .ok_or_else(|| "truncated VEX2 opc".to_owned())?;
            let l = (b1 >> 2) & 1;
            let pp = b1 & 3;
            let (hw_base, hw_index, scale_shift, disp, consumed) =
                decode_modrm_sib_disp(&slice[3..], 0, 0)?;
            if 3 + consumed != slice.len() {
                return Err("VEX2 memory length mismatch".to_owned());
            }
            let access_bytes = if pp == 2 && opc == 0x10 {
                4
            } else if pp == 3 && opc == 0x10 {
                8
            } else if pp == 2 && opc == 0x7E {
                8
            } else if l == 1 {
                32
            } else {
                16
            };
            Ok(DecodedMemOp {
                hw_base,
                hw_index,
                scale_shift,
                disp,
                access_bytes,
            })
        }
        0xC4 => {
            let b1 = *slice.get(1).ok_or_else(|| "truncated VEX3 b1".to_owned())?;
            let b2 = *slice.get(2).ok_or_else(|| "truncated VEX3 b2".to_owned())?;
            let opc = *slice
                .get(3)
                .ok_or_else(|| "truncated VEX3 opc".to_owned())?;
            let map = b1 & 0x1F;
            let x = (!b1 >> 6) & 1;
            let b = (!b1 >> 5) & 1;
            let l = (b2 >> 2) & 1;
            let pp = b2 & 3;
            let (hw_base, hw_index, scale_shift, disp, consumed) =
                decode_modrm_sib_disp(&slice[4..], x, b)?;
            if 4 + consumed != slice.len() {
                return Err("VEX3 memory length mismatch".to_owned());
            }
            let access_bytes = if map == 2 && pp == 1 && opc == 0x18 {
                4
            } else if map == 2 && pp == 1 && opc == 0x19 {
                8
            } else if map == 1 && pp == 2 && opc == 0x10 {
                4
            } else if map == 1 && pp == 3 && opc == 0x10 {
                8
            } else if map == 1 && pp == 2 && opc == 0x7E {
                8
            } else if l == 1 {
                32
            } else {
                16
            };
            Ok(DecodedMemOp {
                hw_base,
                hw_index,
                scale_shift,
                disp,
                access_bytes,
            })
        }
        0x62 => {
            let p0 = *slice.get(1).ok_or_else(|| "truncated EVEX p0".to_owned())?;
            let p1 = *slice.get(2).ok_or_else(|| "truncated EVEX p1".to_owned())?;
            let p2 = *slice.get(3).ok_or_else(|| "truncated EVEX p2".to_owned())?;
            let opc = *slice
                .get(4)
                .ok_or_else(|| "truncated EVEX opc".to_owned())?;
            let modrm = *slice
                .get(5)
                .ok_or_else(|| "truncated EVEX ModRM".to_owned())?;
            if (p0 & 0x0C) != 0 || (p1 & 0x04) == 0 || (p2 & 0x07) != 0 {
                return Err("invalid EVEX fixed header or opmask bits".to_owned());
            }
            let map = p0 & 7;
            if !matches!(map, 1..=3) {
                return Err(format!("invalid EVEX map={map}"));
            }
            let x = (!p0 >> 6) & 1;
            let b = (!p0 >> 5) & 1;
            let w = (p1 >> 7) & 1;
            let pp = p1 & 3;
            let ll = (p2 >> 5) & 3;
            let evex_b = (p2 >> 4) & 1;
            let md = modrm >> 6;
            let (hw_base, hw_index, scale_shift, raw_disp, consumed) =
                decode_modrm_sib_disp(&slice[5..], x, b)?;
            if 5 + consumed != slice.len() {
                return Err("EVEX memory length mismatch".to_owned());
            }
            let (access_bytes, disp8_scale) = evex_mem_tuple_bytes(map, pp, w, ll, evex_b, opc)?;
            let disp = if md == 1 {
                raw_disp
                    .checked_mul(disp8_scale)
                    .ok_or_else(|| "EVEX disp8*N overflow".to_owned())?
            } else {
                raw_disp
            };
            Ok(DecodedMemOp {
                hw_base,
                hw_index,
                scale_shift,
                disp,
                access_bytes,
            })
        }
        _ => {
            let mut pos = 0usize;
            let mut has_66 = false;
            while matches!(slice.get(pos), Some(0x66 | 0xF2 | 0xF3)) {
                if slice[pos] == 0x66 {
                    has_66 = true;
                }
                pos += 1;
            }
            let mut rex_w = false;
            let mut rex_x = 0u8;
            let mut rex_b = 0u8;
            if let Some(&r) = slice.get(pos)
                && (0x40..=0x4F).contains(&r)
            {
                rex_w = (r & 0x08) != 0;
                rex_x = (r >> 1) & 1;
                rex_b = r & 1;
                pos += 1;
            }
            let opc = *slice
                .get(pos)
                .ok_or_else(|| "missing scalar opcode".to_owned())?;
            pos += 1;
            let (is_byte, is_word) = if opc == 0x0F {
                let op2 = *slice
                    .get(pos)
                    .ok_or_else(|| "missing scalar 0x0F opcode".to_owned())?;
                pos += 1;
                (matches!(op2, 0xB6 | 0xBE), matches!(op2, 0xB7 | 0xBF))
            } else {
                (opc == 0x88, has_66)
            };
            let (hw_base, hw_index, scale_shift, disp, consumed) =
                decode_modrm_sib_disp(&slice[pos..], rex_x, rex_b)?;
            if pos + consumed != slice.len() {
                return Err("scalar memory length mismatch".to_owned());
            }
            let access_bytes = if is_byte {
                1
            } else if is_word {
                2
            } else if rex_w {
                8
            } else {
                4
            };
            Ok(DecodedMemOp {
                hw_base,
                hw_index,
                scale_shift,
                disp,
                access_bytes,
            })
        }
    }
}

/// Checks if `slice` is a `NopMarker` callee-saved GPR store `mov [rsp + disp], cs`
/// or restore `mov cs, [rsp + disp]`, returning `(is_store, hw_cs, disp)`.
pub(super) fn decode_callee_save_rsp_mem(slice: &[u8]) -> Option<(bool, u8, i32)> {
    let mut pos = 0usize;
    let rex = match slice.get(pos) {
        Some(&r) if (0x40..=0x4F).contains(&r) && (r & 0x08) != 0 => {
            pos += 1;
            r
        }
        _ => return None,
    };
    let opc = *slice.get(pos)?;
    let is_store = match opc {
        0x89 => true,
        0x8B => false,
        _ => return None,
    };
    pos += 1;
    let modrm = *slice.get(pos)?;
    let rex_r = (rex >> 2) & 1;
    let rex_x = (rex >> 1) & 1;
    let rex_b = rex & 1;
    let hw_reg = (rex_r << 3) | ((modrm >> 3) & 7);
    if !matches!(hw_reg, 3 | 12 | 13 | 14 | 15) {
        return None;
    }
    let (hw_base, hw_index, _, disp, consumed) =
        decode_modrm_sib_disp(&slice[pos..], rex_x, rex_b).ok()?;
    if pos + consumed != slice.len() || hw_base != HW_RSP || hw_index.is_some() {
        return None;
    }
    Some((is_store, hw_reg, disp))
}

/// Returns `true` if a scalar body instruction writes hardware `RSP` (`4`) or `RBP` (`5`).
pub(super) fn scalar_writes_rsp_or_rbp(slice: &[u8]) -> Result<bool, String> {
    if slice.is_empty() || matches!(slice[0], 0xC5 | 0xC4 | 0x62) {
        return Ok(false);
    }
    let mut pos = 0usize;
    while matches!(slice.get(pos), Some(0x66 | 0xF2 | 0xF3)) {
        pos += 1;
    }
    let rex = match slice.get(pos) {
        Some(&b) if (0x40..=0x4F).contains(&b) => {
            pos += 1;
            b
        }
        _ => 0,
    };
    let rex_r = (rex >> 2) & 1;
    let rex_b = rex & 1;
    let opc = *slice.get(pos).ok_or_else(|| "missing opcode".to_owned())?;
    pos += 1;
    let is_sp_bp = |hw: u8| hw == HW_RSP || hw == HW_RBP;
    match opc {
        0x50..=0x5F | 0xC9 => Ok(true),
        0x90 | 0xC3 | 0x70..=0x7F | 0xEB | 0xE8 | 0xE9 => Ok(false),
        0x99 => Ok(false),
        0xB8..=0xBF => Ok(is_sp_bp((rex_b << 3) | (opc & 7))),
        0x0F => {
            let op2 = *slice
                .get(pos)
                .ok_or_else(|| "missing 0x0F op2".to_owned())?;
            pos += 1;
            match op2 {
                0x05 | 0x80..=0x8F | 0x18 | 0x1F | 0xAE => Ok(false),
                0x40..=0x4F | 0xAF | 0xB6..=0xB8 | 0xBC..=0xBF => {
                    let modrm = *slice.get(pos).ok_or_else(|| "missing ModRM".to_owned())?;
                    Ok(is_sp_bp((rex_r << 3) | ((modrm >> 3) & 7)))
                }
                0x90..=0x9F | 0xAD | 0xAC => {
                    let modrm = *slice.get(pos).ok_or_else(|| "missing ModRM".to_owned())?;
                    Ok((modrm >> 6) == 3 && is_sp_bp((rex_b << 3) | (modrm & 7)))
                }
                _ => Ok(false),
            }
        }
        0x39 | 0x85 => Ok(false),
        0x63 | 0x69 | 0x8B => {
            let modrm = *slice.get(pos).ok_or_else(|| "missing ModRM".to_owned())?;
            Ok(is_sp_bp((rex_r << 3) | ((modrm >> 3) & 7)))
        }
        0x01 | 0x09 | 0x21 | 0x29 | 0x2B | 0x31 | 0x33 | 0x88 | 0x89 | 0xD3 => {
            let modrm = *slice.get(pos).ok_or_else(|| "missing ModRM".to_owned())?;
            Ok((modrm >> 6) == 3 && is_sp_bp((rex_b << 3) | (modrm & 7)))
        }
        0x81 | 0x83 => {
            let modrm = *slice.get(pos).ok_or_else(|| "missing ModRM".to_owned())?;
            let subop = (modrm >> 3) & 7;
            if subop == 7 {
                return Ok(false); // cmp
            }
            Ok((modrm >> 6) == 3 && is_sp_bp((rex_b << 3) | (modrm & 7)))
        }
        0xC1 | 0xC7 | 0xD1 => {
            let modrm = *slice.get(pos).ok_or_else(|| "missing ModRM".to_owned())?;
            Ok((modrm >> 6) == 3 && is_sp_bp((rex_b << 3) | (modrm & 7)))
        }
        0xF7 => {
            let modrm = *slice.get(pos).ok_or_else(|| "missing ModRM".to_owned())?;
            let subop = (modrm >> 3) & 7;
            if subop == 0 {
                return Ok(false); // test
            }
            Ok((modrm >> 6) == 3 && is_sp_bp((rex_b << 3) | (modrm & 7)))
        }
        _ => Ok(false),
    }
}

pub(super) fn is_and_rsp_neg32(slice: &[u8]) -> bool {
    slice == [0x48, 0x83, 0xE4, 0xE0] || slice == [0x48, 0x81, 0xE4, 0xE0, 0xFF, 0xFF, 0xFF]
}

pub(super) fn is_mov_rbp_rsp(slice: &[u8]) -> bool {
    slice == [0x48, 0x89, 0xE5] || slice == [0x48, 0x8B, 0xEC]
}

pub(super) fn is_mov_rsp_rbp(slice: &[u8]) -> bool {
    slice == [0x48, 0x89, 0xEC] || slice == [0x48, 0x8B, 0xE5]
}

pub(super) fn decode_sub_rsp_imm(slice: &[u8]) -> Option<u32> {
    if slice.len() == 4 && slice[0..3] == [0x48, 0x83, 0xEC] {
        let imm = i32::from(slice[3] as i8);
        u32::try_from(imm).ok()
    } else if slice.len() == 7 && slice[0..3] == [0x48, 0x81, 0xEC] {
        let imm = i32::from_le_bytes([slice[3], slice[4], slice[5], slice[6]]);
        u32::try_from(imm).ok()
    } else {
        None
    }
}

pub(super) fn is_allowed_body_nop_marker(slice: &[u8]) -> bool {
    if slice == [0x90] || slice == [0xC5, 0xF8, 0x77] {
        return true;
    }
    if slice.len() >= 3
        && slice[0] == 0x0F
        && slice[1] == 0x1F
        && modrm_tail_len(&slice[2..]).is_ok_and(|tail| 2 + tail == slice.len())
    {
        return true;
    }
    is_prefetch_t0_bytes(slice) && check_prefetch_t0_slice(slice).is_ok()
}
