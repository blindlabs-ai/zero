// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Hardened Apple `MTLBinaryArchive` (`0xcbfebabe`) container parser, builder, and
//! G14X ALU patcher for `CPU_TYPE_APPLE_GPU` (`0x01000013`) `__TEXT,__compute` objects.

use super::isa::{AgxInsn, decode_agx_insn, encode_g14x_alu8};

pub const FAT_MAGIC_BE: u32 = 0xcbfe_babe;
pub const MACHO64_MAGIC_LE: u32 = 0xfeed_facf;
pub const CPU_TYPE_APPLE_GPU: u32 = 0x0100_0013;
pub const CPU_SUBTYPE_APPLE_G14X: u32 = 0x0000_01b2;
pub const CPU_TYPE_AIR64: u32 = 0x0100_0017;
pub const CPU_SUBTYPE_AIR64_V2: u32 = 0x0000_000d;
pub const MH_OBJECT: u32 = 0x1;
pub const MH_GPU_BINARCH: u32 = 0x0d;
pub const LC_SEGMENT_64: u32 = 0x19;
pub const LC_SYMTAB: u32 = 0x02;
pub const LC_UUID: u32 = 0x1b;
pub const LC_BUILD_VERSION: u32 = 0x32;
pub const LC_AIR_METADATA: u32 = 0x31;

/// Parsed Apple M2 Max driver metadata envelope summary for an `MTLBinaryArchive`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgxDriverEnvelopeInfo {
    pub nfat: usize,
    pub has_air64_slice: bool,
    pub has_apple_gpu_slice: bool,
    pub gpu_cpusubtype: u32,
    pub gpu_filetype: u32,
    pub has_reflection: bool,
    pub has_descriptor: bool,
    pub has_metallib: bool,
    pub has_uuid: bool,
    pub compute_span: AgxCodeSpan,
}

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

/// Inspect the full Apple M2 Max `MTLBinaryArchive` driver envelope structure.
pub fn inspect_agx_binarch_envelope(data: &[u8]) -> Result<AgxDriverEnvelopeInfo, String> {
    let compute_span = locate_agx_code(data)?;
    let nfat = be_u32(data, 4)? as usize;
    let mut has_air64_slice = false;
    let mut has_apple_gpu_slice = false;
    let mut gpu_cpusubtype = 0u32;
    let mut gpu_filetype = 0u32;
    let mut has_reflection = false;
    let mut has_descriptor = false;
    let mut has_metallib = false;
    let mut has_uuid = false;

    for i in 0..nfat {
        let base = 8 + i * 20;
        let ct = be_u32(data, base)?;
        let cst = be_u32(data, base + 4)?;
        let off = be_u32(data, base + 8)? as usize;
        let sz = be_u32(data, base + 12)? as usize;
        if ct == CPU_TYPE_AIR64 {
            has_air64_slice = true;
        } else if ct == CPU_TYPE_APPLE_GPU {
            has_apple_gpu_slice = true;
            gpu_cpusubtype = cst;
            let sl = data
                .get(off..off.checked_add(sz).ok_or("slice end overflow")?)
                .ok_or("truncated AppleGPU slice")?;
            gpu_filetype = le_u32(sl, 12)?;
            let ncmds = le_u32(sl, 16)? as usize;
            let mut pos = 32usize;
            for _ in 0..ncmds {
                let cmd = le_u32(sl, pos)?;
                let cmdsz = le_u32(sl, pos + 4)? as usize;
                let next = pos.checked_add(cmdsz).ok_or("cmd overflow")?;
                if cmd == LC_UUID {
                    has_uuid = true;
                } else if cmd == LC_SEGMENT_64 && cmdsz >= 72 {
                    let nsects = le_u32(sl, pos + 64)? as usize;
                    let mut sp = pos + 72;
                    for _ in 0..nsects {
                        if sp + 80 > next {
                            break;
                        }
                        let sn = cstr(&sl[sp..sp + 16]);
                        if sn == "__reflection" {
                            has_reflection = true;
                        } else if sn == "__descriptor" {
                            has_descriptor = true;
                        } else if sn == "__metallib" {
                            has_metallib = true;
                        }
                        sp += 80;
                    }
                }
                pos = next;
            }
        }
    }
    Ok(AgxDriverEnvelopeInfo {
        nfat,
        has_air64_slice,
        has_apple_gpu_slice,
        gpu_cpusubtype,
        gpu_filetype,
        has_reflection,
        has_descriptor,
        has_metallib,
        has_uuid,
        compute_span,
    })
}

fn align_up(v: usize, align: usize) -> usize {
    if align <= 1 {
        return v;
    }
    let rem = v % align;
    if rem == 0 { v } else { v + (align - rem) }
}

/// Build an Apple M2 Max G14X driver-envelope `MTLBinaryArchive` (`nfat=2`: `AIR64` +
/// `APPLE_GPU` `cpusub=0x1b2` `filetype=13` with `__reflection`, `__compute`,
/// `__descriptor`, `__metallib`, `LC_BUILD_VERSION`, and deterministic `LC_UUID`).
pub fn build_agx_driver_binarch(
    code: &[u8],
    fn_name: &str,
    n_buffers: u32,
    msl_source: &str,
) -> Vec<u8> {
    let inner = build_inner_compute_macho(code);
    let mut air_slice = Vec::with_capacity(64 + msl_source.len());
    air_slice.extend_from_slice(b"MTLB");
    air_slice.extend_from_slice(&[0x02, 0x00, 0x07, 0x00]);
    air_slice.extend_from_slice(&(fn_name.len() as u32).to_le_bytes());
    air_slice.extend_from_slice(&n_buffers.to_le_bytes());
    air_slice.extend_from_slice(fn_name.as_bytes());
    air_slice.push(0);
    air_slice.extend_from_slice(msl_source.as_bytes());
    while air_slice.len() % 16 != 0 {
        air_slice.push(0);
    }

    let mut refl = Vec::with_capacity(64 + fn_name.len());
    refl.extend_from_slice(&0x18u32.to_le_bytes());
    refl.extend_from_slice(b"AIRR");
    refl.extend_from_slice(&n_buffers.to_le_bytes());
    refl.extend_from_slice(&(code.len() as u32).to_le_bytes());
    refl.extend_from_slice(fn_name.as_bytes());
    refl.push(0);
    while refl.len() % 16 != 0 {
        refl.push(0);
    }

    let mut desc = Vec::with_capacity(64 + fn_name.len());
    desc.extend_from_slice(&0x18u32.to_le_bytes());
    desc.extend_from_slice(b"AIRP");
    desc.extend_from_slice(&n_buffers.to_le_bytes());
    desc.extend_from_slice(&32u32.to_le_bytes()); // threadExecutionWidth = 32
    desc.extend_from_slice(fn_name.as_bytes());
    desc.push(0);
    while desc.len() % 16 != 0 {
        desc.push(0);
    }

    // Outer Apple GPU Mach-O (`filetype=13`, 3 load commands: LC_SEGMENT_64(__TEXT, 4 sects), LC_BUILD_VERSION, LC_UUID)
    let hdr_sz = 32usize;
    let seg_sz = 72usize + 4 * 80usize;
    let bver_sz = 40usize;
    let uuid_sz = 24usize;
    let cmds_sz = seg_sz + bver_sz + uuid_sz;
    let refl_off = align_up(hdr_sz + cmds_sz, 16);
    let comp_off = align_up(refl_off + refl.len(), 16);
    let desc_off = align_up(comp_off + inner.len(), 16);
    let mlib_off = align_up(desc_off + desc.len(), 16);
    let gpu_sz = align_up(mlib_off + air_slice.len(), 16);

    let mut gpu = vec![0u8; gpu_sz];
    write_u32_le_at(&mut gpu, 0, MACHO64_MAGIC_LE);
    write_u32_le_at(&mut gpu, 4, CPU_TYPE_APPLE_GPU);
    write_u32_le_at(&mut gpu, 8, CPU_SUBTYPE_APPLE_G14X);
    write_u32_le_at(&mut gpu, 12, MH_GPU_BINARCH);
    write_u32_le_at(&mut gpu, 16, 3);
    write_u32_le_at(&mut gpu, 20, cmds_sz as u32);

    let seg = hdr_sz;
    write_u32_le_at(&mut gpu, seg, LC_SEGMENT_64);
    write_u32_le_at(&mut gpu, seg + 4, seg_sz as u32);
    gpu[seg + 8..seg + 14].copy_from_slice(b"__TEXT");
    let text_file_sz = gpu_sz - refl_off;
    write_u64_le_at(&mut gpu, seg + 32, text_file_sz as u64);
    write_u64_le_at(&mut gpu, seg + 40, refl_off as u64);
    write_u64_le_at(&mut gpu, seg + 48, text_file_sz as u64);
    write_u32_le_at(&mut gpu, seg + 64, 4);

    let sects: [(&str, usize, usize); 4] = [
        ("__reflection", refl_off, refl.len()),
        ("__compute", comp_off, inner.len()),
        ("__descriptor", desc_off, desc.len()),
        ("__metallib", mlib_off, air_slice.len()),
    ];
    for (idx, &(sname, soff, ssz)) in sects.iter().enumerate() {
        let sp = seg + 72 + idx * 80;
        let mut names = Vec::with_capacity(32);
        push_name16(&mut names, sname);
        push_name16(&mut names, "__TEXT");
        gpu[sp..sp + 32].copy_from_slice(&names);
        write_u64_le_at(&mut gpu, sp + 40, ssz as u64);
        write_u32_le_at(&mut gpu, sp + 48, soff as u32);
    }

    let bv = seg + seg_sz;
    write_u32_le_at(&mut gpu, bv, LC_BUILD_VERSION);
    write_u32_le_at(&mut gpu, bv + 4, bver_sz as u32);
    write_u32_le_at(&mut gpu, bv + 8, 1); // PLATFORM_MACOS
    write_u32_le_at(&mut gpu, bv + 12, 0x001b_0300);

    let uu = bv + bver_sz;
    write_u32_le_at(&mut gpu, uu, LC_UUID);
    write_u32_le_at(&mut gpu, uu + 4, uuid_sz as u32);
    let digest = crate::ir::sha256_bytes(code);
    gpu[uu + 8..uu + 24].copy_from_slice(&digest[..16]);

    gpu[refl_off..refl_off + refl.len()].copy_from_slice(&refl);
    gpu[comp_off..comp_off + inner.len()].copy_from_slice(&inner);
    gpu[desc_off..desc_off + desc.len()].copy_from_slice(&desc);
    gpu[mlib_off..mlib_off + air_slice.len()].copy_from_slice(&air_slice);

    let air_off = 48usize; // 8 + 2*20 = 48 (16-byte aligned)
    let gpu_off = align_up(air_off + air_slice.len(), 16);
    let mut out = vec![0u8; gpu_off + gpu.len()];
    out[0..4].copy_from_slice(&FAT_MAGIC_BE.to_be_bytes());
    out[4..8].copy_from_slice(&2u32.to_be_bytes());
    // Slice 0: AIR64
    out[8..12].copy_from_slice(&CPU_TYPE_AIR64.to_be_bytes());
    out[12..16].copy_from_slice(&CPU_SUBTYPE_AIR64_V2.to_be_bytes());
    out[16..20].copy_from_slice(&(air_off as u32).to_be_bytes());
    out[20..24].copy_from_slice(&(air_slice.len() as u32).to_be_bytes());
    out[24..28].copy_from_slice(&4u32.to_be_bytes());
    // Slice 1: APPLE_GPU G14X
    out[28..32].copy_from_slice(&CPU_TYPE_APPLE_GPU.to_be_bytes());
    out[32..36].copy_from_slice(&CPU_SUBTYPE_APPLE_G14X.to_be_bytes());
    out[36..40].copy_from_slice(&(gpu_off as u32).to_be_bytes());
    out[40..44].copy_from_slice(&(gpu.len() as u32).to_be_bytes());
    out[44..48].copy_from_slice(&4u32.to_be_bytes());

    out[air_off..air_off + air_slice.len()].copy_from_slice(&air_slice);
    out[gpu_off..gpu_off + gpu.len()].copy_from_slice(&gpu);
    out
}

/// Inject raw G14X `_agc.main` bytes into an existing Apple M2 Max driver `MTLBinaryArchive`
/// template in place (failing closed if `new_code` exceeds the template `_agc.main` slot).
pub fn inject_agx_code_in_place(template: &[u8], new_code: &[u8]) -> Result<Vec<u8>, String> {
    let span = locate_agx_code(template)?;
    let avail = span.size.saturating_sub(span.main_rel);
    if new_code.is_empty() || new_code.len() > avail {
        return Err(format!(
            "AGX code ({} B) does not fit template _agc.main slot ({avail} B)",
            new_code.len()
        ));
    }
    let start = span.file_off.checked_add(span.main_rel).ok_or("start overflow")?;
    let end = start.checked_add(avail).ok_or("end overflow")?;
    if end > template.len() {
        return Err("template _agc.main span exceeds archive length".into());
    }
    let mut out = template.to_vec();
    out[start..start + new_code.len()].copy_from_slice(new_code);
    // Pad remainder with G14X `stop` (0x88, 0x00) words so trailing bytes cannot fall through.
    let mut p = start + new_code.len();
    while p + 2 <= end {
        out[p] = 0x88;
        out[p + 1] = 0x00;
        p += 2;
    }
    if p < end {
        out[p] = 0x00;
    }
    Ok(out)
}
