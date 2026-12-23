// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Hardened Apple `MTLBinaryArchive` (`0xcbfebabe`) container parser, builder, and
//! G14X ALU patcher for `CPU_TYPE_APPLE_GPU` (`0x01000013`) `__TEXT,__compute` objects.

use super::isa::{AgxInsn, decode_agx_insn, encode_g14x_alu8};

pub const FAT_MAGIC_BE: u32 = 0xcbfe_babe;
pub const MACHO64_MAGIC_LE: u32 = 0xfeed_facf;
pub const CPU_TYPE_APPLE_GPU: u32 = 0x0100_0013;
pub const CPU_TYPE_AIR64: u32 = 0x0100_0017;
pub const MH_OBJECT: u32 = 0x1;
pub const LC_SEGMENT_64: u32 = 0x19;
pub const LC_SYMTAB: u32 = 0x02;

/// Located `_agc.main` code span inside an Apple `MTLBinaryArchive`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgxCodeSpan {
    pub file_off: usize,
    pub size: usize,
    pub main_rel: usize,
    pub const_rel: Option<usize>,
    pub stats_words: Vec<u32>,
}

fn be_u32(b: &[u8], o: usize) -> Result<u32, String> {
    let sl = b.get(o..o.checked_add(4).ok_or("offset overflow")?).ok_or("truncated u32 BE")?;
    Ok(u32::from_be_bytes([sl[0], sl[1], sl[2], sl[3]]))
}

fn le_u32(b: &[u8], o: usize) -> Result<u32, String> {
    let sl = b.get(o..o.checked_add(4).ok_or("offset overflow")?).ok_or("truncated u32 LE")?;
    Ok(u32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]))
}

fn le_u64(b: &[u8], o: usize) -> Result<u64, String> {
    let sl = b.get(o..o.checked_add(8).ok_or("offset overflow")?).ok_or("truncated u64 LE")?;
    Ok(u64::from_le_bytes([sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]]))
}

fn cstr(b: &[u8]) -> String {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    String::from_utf8_lossy(&b[..end]).into_owned()
}

fn push_name16(out: &mut Vec<u8>, name: &str) {
    let mut buf = [0u8; 16];
    let bytes = name.as_bytes();
    let n = bytes.len().min(16);
    buf[..n].copy_from_slice(&bytes[..n]);
    out.extend_from_slice(&buf);
}

fn write_u32_le_at(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

fn write_u64_le_at(buf: &mut [u8], off: usize, val: u64) {
    buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
}

fn build_inner_compute_macho(code: &[u8]) -> Vec<u8> {
    let header_sz = 32usize;
    let seg_cmd_sz = 72usize + 80usize;
    let sym_cmd_sz = 24usize;
    let tx_rel = header_sz + seg_cmd_sz + sym_cmd_sz;
    let pad = (8 - (code.len() % 8)) % 8;
    let sym_off = tx_rel + code.len() + pad;
    let strtab = b"\0_agc.main\0\0";
    let str_off = sym_off + 16;
    let total = str_off + strtab.len();

    let mut out = vec![0u8; total];
    write_u32_le_at(&mut out, 0, MACHO64_MAGIC_LE);
    write_u32_le_at(&mut out, 4, CPU_TYPE_APPLE_GPU);
    write_u32_le_at(&mut out, 12, MH_OBJECT);
    write_u32_le_at(&mut out, 16, 2);
    write_u32_le_at(&mut out, 20, (seg_cmd_sz + sym_cmd_sz) as u32);

    let seg = header_sz;
    write_u32_le_at(&mut out, seg, LC_SEGMENT_64);
    write_u32_le_at(&mut out, seg + 4, seg_cmd_sz as u32);
    let mut sname = [0u8; 16];
    sname[..6].copy_from_slice(b"__TEXT");
    out[seg + 8..seg + 24].copy_from_slice(&sname);
    write_u64_le_at(&mut out, seg + 32, code.len() as u64);
    write_u64_le_at(&mut out, seg + 40, tx_rel as u64);
    write_u64_le_at(&mut out, seg + 48, code.len() as u64);
    write_u32_le_at(&mut out, seg + 64, 1);

    let sp = seg + 72;
    let mut tmp = Vec::with_capacity(32);
    push_name16(&mut tmp, "__text");
    push_name16(&mut tmp, "__TEXT");
    out[sp..sp + 32].copy_from_slice(&tmp);
    write_u64_le_at(&mut out, sp + 40, code.len() as u64);
    write_u32_le_at(&mut out, sp + 48, tx_rel as u32);

    let symc = seg + seg_cmd_sz;
    write_u32_le_at(&mut out, symc, LC_SYMTAB);
    write_u32_le_at(&mut out, symc + 4, sym_cmd_sz as u32);
    write_u32_le_at(&mut out, symc + 8, sym_off as u32);
    write_u32_le_at(&mut out, symc + 12, 1);
    write_u32_le_at(&mut out, symc + 16, str_off as u32);
    write_u32_le_at(&mut out, symc + 20, strtab.len() as u32);

    out[tx_rel..tx_rel + code.len()].copy_from_slice(code);
    write_u32_le_at(&mut out, sym_off, 1);
    out[sym_off + 4] = 0x0f;
    out[sym_off + 5] = 0x01;
    write_u64_le_at(&mut out, sym_off + 8, 0);
    out[str_off..str_off + strtab.len()].copy_from_slice(strtab);
    out
}

/// Build a minimal, round-trippable Apple `MTLBinaryArchive` (`0xcbfebabe`) wrapping
/// raw G14X AGX machine code inside `CPU_TYPE_APPLE_GPU` -> `__TEXT,__compute` -> `__TEXT,__text` `_agc.main`.
pub fn build_agx_binarch(code: &[u8]) -> Vec<u8> {
    let inner = build_inner_compute_macho(code);
    let outer_hdr_sz = 32usize;
    let outer_seg_sz = 72usize + 80usize;
    let comp_rel = outer_hdr_sz + outer_seg_sz;
    let outer_sz = comp_rel + inner.len();
    let fat_off = 32usize;

    let mut out = vec![0u8; fat_off + outer_sz];
    out[0..4].copy_from_slice(&FAT_MAGIC_BE.to_be_bytes());
    out[4..8].copy_from_slice(&1u32.to_be_bytes());
    out[8..12].copy_from_slice(&CPU_TYPE_APPLE_GPU.to_be_bytes());
    out[12..16].copy_from_slice(&0u32.to_be_bytes());
    out[16..20].copy_from_slice(&(fat_off as u32).to_be_bytes());
    out[20..24].copy_from_slice(&(outer_sz as u32).to_be_bytes());
    out[24..28].copy_from_slice(&5u32.to_be_bytes());

    let sl = &mut out[fat_off..];
    write_u32_le_at(sl, 0, MACHO64_MAGIC_LE);
    write_u32_le_at(sl, 4, CPU_TYPE_APPLE_GPU);
    write_u32_le_at(sl, 12, MH_OBJECT);
    write_u32_le_at(sl, 16, 1);
    write_u32_le_at(sl, 20, outer_seg_sz as u32);

    let seg = outer_hdr_sz;
    write_u32_le_at(sl, seg, LC_SEGMENT_64);
    write_u32_le_at(sl, seg + 4, outer_seg_sz as u32);
    let mut sname = [0u8; 16];
    sname[..6].copy_from_slice(b"__TEXT");
    sl[seg + 8..seg + 24].copy_from_slice(&sname);
    write_u64_le_at(sl, seg + 32, inner.len() as u64);
    write_u64_le_at(sl, seg + 40, comp_rel as u64);
    write_u64_le_at(sl, seg + 48, inner.len() as u64);
    write_u32_le_at(sl, seg + 64, 1);

    let sp = seg + 72;
    let mut tmp = Vec::with_capacity(32);
    push_name16(&mut tmp, "__compute");
    push_name16(&mut tmp, "__TEXT");
    sl[sp..sp + 32].copy_from_slice(&tmp);
    write_u64_le_at(sl, sp + 40, inner.len() as u64);
    write_u32_le_at(sl, sp + 48, comp_rel as u32);
    sl[comp_rel..comp_rel + inner.len()].copy_from_slice(&inner);
    out
}

/// Hardened bounds-checked parser locating `_agc.main` inside an `MTLBinaryArchive` (`0xcbfebabe`).
pub fn locate_agx_code(data: &[u8]) -> Result<AgxCodeSpan, String> {
    if data.len() < 8 || be_u32(data, 0)? != FAT_MAGIC_BE {
        return Err("not an Apple Metal Fat BinaryArchive (0xcbfebabe)".into());
    }
    let nfat = be_u32(data, 4)? as usize;
    let mut gpu_slice: Option<(usize, usize)> = None;
    for i in 0..nfat {
        let e = 8usize.checked_add(i.checked_mul(20).ok_or("fat table overflow")?).ok_or("fat offset overflow")?;
        if e.checked_add(20).ok_or("fat entry overflow")? > data.len() {
            return Err("truncated fat header".into());
        }
        let ct = be_u32(data, e)?;
        let foff = be_u32(data, e + 8)? as usize;
        let fsz = be_u32(data, e + 12)? as usize;
        if ct == CPU_TYPE_APPLE_GPU {
            gpu_slice = Some((foff, fsz));
        } else if ct == CPU_TYPE_AIR64 {
            let _ = fsz;
        }
    }
    let (sl_off, sl_sz) = gpu_slice.ok_or("no CPU_TYPE_APPLE_GPU (0x01000013) slice")?;
    let sl_end = sl_off.checked_add(sl_sz).ok_or("AppleGPU slice overflow")?;
    let sl = data.get(sl_off..sl_end).ok_or("truncated AppleGPU Mach-O slice")?;
    if sl.len() < 32 || le_u32(sl, 0)? != MACHO64_MAGIC_LE {
        return Err("outer AppleGPU slice is not Mach-O 64".into());
    }
    let ncmds = le_u32(sl, 16)? as usize;
    let mut pos = 32usize;
    let mut comp_abs: Option<(usize, usize)> = None;
    for _ in 0..ncmds {
        let cmd = le_u32(sl, pos)?;
        let cmdsz = le_u32(sl, pos + 4)? as usize;
        if cmdsz < 8 {
            return Err("invalid Mach-O load command size".into());
        }
        let next = pos.checked_add(cmdsz).ok_or("Mach-O load command overflow")?;
        if next > sl.len() {
            return Err("truncated Mach-O load command".into());
        }
        if cmd == LC_SEGMENT_64 {
            if cmdsz < 72 {
                return Err("truncated outer LC_SEGMENT_64".into());
            }
            let nsects = le_u32(sl, pos + 64)? as usize;
            let mut sp = pos + 72;
            for _ in 0..nsects {
                let sp_end = sp.checked_add(80).ok_or("section overflow")?;
                if sp_end > next {
                    return Err("truncated outer section_64".into());
                }
                let sname = cstr(&sl[sp..sp + 16]);
                let ssz = le_u64(sl, sp + 40)? as usize;
                let soff = le_u32(sl, sp + 48)? as usize;
                if sname == "__compute" {
                    let abs = sl_off.checked_add(soff).ok_or("__compute offset overflow")?;
                    comp_abs = Some((abs, ssz));
                }
                sp = sp_end;
            }
        }
        pos = next;
    }
    let (c_off, c_sz) = comp_abs.ok_or("no __TEXT,__compute section in AppleGPU slice")?;
    let c_end = c_off.checked_add(c_sz).ok_or("__compute end overflow")?;
    let inner = data.get(c_off..c_end).ok_or("truncated inner __compute object")?;
    if inner.len() < 32 || le_u32(inner, 0)? != MACHO64_MAGIC_LE {
        return Err("inner __compute object is not Mach-O 64".into());
    }
    let ncmds2 = le_u32(inner, 16)? as usize;
    let mut p2 = 32usize;
    let mut tx_rel: Option<usize> = None;
    let mut tx_sz = 0usize;
    let mut sym_off = 0usize;
    let mut nsyms = 0usize;
    let mut str_off = 0usize;
    let mut stats_words = Vec::new();
    for _ in 0..ncmds2 {
        let cmd = le_u32(inner, p2)?;
        let cmdsz = le_u32(inner, p2 + 4)? as usize;
        if cmdsz < 8 {
            return Err("invalid inner load command size".into());
        }
        let next2 = p2.checked_add(cmdsz).ok_or("inner load command overflow")?;
        if next2 > inner.len() {
            return Err("truncated inner load command".into());
        }
        if cmd == LC_SEGMENT_64 {
            if cmdsz < 72 {
                return Err("truncated inner LC_SEGMENT_64".into());
            }
            let nsects = le_u32(inner, p2 + 64)? as usize;
            let mut sp = p2 + 72;
            for _ in 0..nsects {
                let sp_end = sp.checked_add(80).ok_or("inner section overflow")?;
                if sp_end > next2 {
                    return Err("truncated inner section_64".into());
                }
                let sname = cstr(&inner[sp..sp + 16]);
                let sgname = cstr(&inner[sp + 16..sp + 32]);
                let ssz = le_u64(inner, sp + 40)? as usize;
                let soff = le_u32(inner, sp + 48)? as usize;
                if sname == "__text" {
                    let tx_end = soff.checked_add(ssz).ok_or("__text overflow")?;
                    if tx_end > inner.len() {
                        return Err("truncated __TEXT,__text section".into());
                    }
                    tx_rel = Some(soff);
                    tx_sz = ssz;
                } else if sgname == "__GPU_STATS_MD" {
                    if let Some(end) = soff.checked_add(ssz)
                        && end <= inner.len()
                    {
                        let mut k = 0usize;
                        while k + 4 <= ssz {
                            stats_words.push(le_u32(inner, soff + k)?);
                            k += 4;
                        }
                    }
                }
                sp = sp_end;
            }
        } else if cmd == LC_SYMTAB {
            if cmdsz < 24 {
                return Err("truncated inner LC_SYMTAB".into());
            }
            sym_off = le_u32(inner, p2 + 8)? as usize;
            nsyms = le_u32(inner, p2 + 12)? as usize;
            str_off = le_u32(inner, p2 + 16)? as usize;
        }
        p2 = next2;
    }
    let tx_rel = tx_rel.ok_or("no __TEXT,__text section in inner __compute object")?;
    let mut main_rel = 0usize;
    let mut const_rel = None;
    for si in 0..nsyms {
        let so = sym_off.checked_add(si.checked_mul(16).ok_or("symtab overflow")?).ok_or("symtab offset overflow")?;
        if so.checked_add(16).ok_or("sym entry overflow")? > inner.len() {
            return Err("truncated inner symtab entry".into());
        }
        let strx = le_u32(inner, so)? as usize;
        let val = le_u64(inner, so + 8)? as usize;
        let name_off = str_off.checked_add(strx).ok_or("strtab offset overflow")?;
        let tail = inner.get(name_off..).ok_or("truncated inner strtab")?;
        let nm = cstr(tail);
        if nm == "_agc.main" {
            main_rel = val;
        } else if nm == "_agc.main.constant_program" {
            const_rel = Some(val);
        }
    }
    if main_rel > tx_sz {
        return Err("_agc.main offset exceeds __TEXT,__text".into());
    }
    Ok(AgxCodeSpan {
        file_off: c_off.checked_add(tx_rel).ok_or("file_off overflow")?,
        size: tx_sz,
        main_rel,
        const_rel,
        stats_words,
    })
}

/// Patch the first 8-byte `iadd`/`isub` instruction in `_agc.main` of an `MTLBinaryArchive`.
pub fn patch_agx_binarch_op(data: &[u8], op_name: &str) -> Result<(Vec<u8>, usize, [u8; 8]), String> {
    let mut out = data.to_vec();
    let span = locate_agx_code(&out)?;
    let patch = encode_g14x_alu8(op_name)?;
    let base = span.file_off.checked_add(span.main_rel).ok_or("base overflow")?;
    let end = span.file_off.checked_add(span.size).ok_or("end overflow")?;
    let mut off = 0usize;
    while base + off < end {
        let (len, insn) = decode_agx_insn(&out[base..end], off);
        if matches!(insn, AgxInsn::IAdd { .. } | AgxInsn::ISub { .. }) && len == 8 {
            out[base + off..base + off + 8].copy_from_slice(&patch);
            return Ok((out, base + off, patch));
        }
        if len == 0 || matches!(insn, AgxInsn::Stop) {
            break;
        }
        off += len;
    }
    Err("no 8-byte iadd/isub instruction found in _agc.main".into())
}
