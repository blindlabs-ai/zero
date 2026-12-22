//! Authentic `ELF64` (`ET_DYN`) Solana sBPF shared-object emitter and parser.
//!
//! Emits `e_machine = 263` (`EM_SBPF`, default) or `247` (`EM_BPF`) with strict
//! `W^X` program headers (`PT_LOAD` RX for `.text`/`.rodata`, `PT_LOAD` RW for
//! `.dynamic`, `PT_DYNAMIC`), plus `.dynsym` exporting the Solana `entrypoint`
//! symbol (or custom kernel symbol), `.dynstr`, and `.shstrtab`.

#![forbid(unsafe_code)]

use crate::asm::backend_common::mal_bin;
use crate::ir::DangerSignal;
use crate::ir::util::{
    ELF_CLASS_64, ELF_DATA_LSB, ELF_MAGIC, PF_R, PF_W, PF_X, PT_LOAD, SHF_ALLOC, SHF_EXECINSTR,
    SHF_WRITE, SHT_PROGBITS, read_u16_le, read_u32_le, read_u64_le,
};

/// Official ELF `e_machine` for Solana sBPF (`0x0107`).
pub const EM_SBPF: u16 = 263;
/// Legacy ELF `e_machine` for eBPF (`0x00F7`).
pub const EM_BPF: u16 = 247;

const ET_DYN: u16 = 3;
const PT_DYNAMIC: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_DYNAMIC: u32 = 6;
const SHT_DYNSYM: u32 = 11;

const DT_NULL: u64 = 0;
const DT_STRTAB: u64 = 5;
const DT_SYMTAB: u64 = 6;
const DT_STRSZ: u64 = 10;
const DT_SYMENT: u64 = 11;

const PAGE_ALIGN: u64 = 0x1000;
const TEXT_BASE_VADDR: u64 = 0x1000;

/// Parsed view of a verified sBPF `ELF64` shared object.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SbpfElfInfo {
    pub e_machine: u16,
    pub e_entry: u64,
    pub text_offset: usize,
    pub text_len: usize,
    pub text_bytes: Vec<u8>,
    pub rodata_len: usize,
    pub has_dynamic: bool,
    pub has_rodata: bool,
    pub entrypoint_name: String,
    pub entrypoint_vaddr: u64,
    pub wx_enforced: bool,
}

fn push_le(out: &mut Vec<u8>, width: usize, vals: &[u64]) {
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes()[..width]);
    }
}

fn pad_align(out: &mut Vec<u8>, align: usize) {
    let rem = out.len() % align;
    if rem != 0 {
        out.resize(out.len() + (align - rem), 0);
    }
}

fn add_cstr(tab: &mut Vec<u8>, s: &str) -> u32 {
    let off = tab.len() as u32;
    tab.extend_from_slice(s.as_bytes());
    tab.push(0);
    off
}

fn push_phdr(out: &mut Vec<u8>, p_type: u32, p_flags: u32, off: u64, vaddr: u64, filesz: u64, align: u64) {
    push_le(out, 4, &[u64::from(p_type), u64::from(p_flags)]);
    push_le(out, 8, &[off, vaddr, vaddr, filesz, filesz, align]);
}

fn push_shdr(
    out: &mut Vec<u8>,
    name: u32,
    sh_type: u32,
    flags: u64,
    addr: u64,
    off: u64,
    size: u64,
    link: u32,
    info: u32,
    align: u64,
    entsize: u64,
) {
    push_le(out, 4, &[u64::from(name), u64::from(sh_type)]);
    push_le(out, 8, &[flags, addr, off, size]);
    push_le(out, 4, &[u64::from(link), u64::from(info)]);
    push_le(out, 8, &[align, entsize]);
}

/// Emits a valid `ELF64` `ET_DYN` Solana sBPF shared object.
pub fn emit_sbpf_elf(
    e_machine: u16,
    text: &[u8],
    rodata: &[u8],
    entry_sym: &str,
    extra_syms: &[(&str, u64, u64)],
) -> Result<Vec<u8>, DangerSignal> {
    if e_machine != EM_SBPF && e_machine != EM_BPF {
        return Err(mal_bin(format!(
            "unsupported sBPF e_machine {e_machine} (expected 263 EM_SBPF or 247 EM_BPF)"
        )));
    }
    if text.is_empty() || !text.len().is_multiple_of(8) {
        return Err(mal_bin(format!(
            "sBPF .text size {} must be non-empty and divisible by 8",
            text.len()
        )));
    }
    if entry_sym.is_empty() {
        return Err(mal_bin("sBPF ELF requires a non-empty entrypoint symbol name"));
    }

    let mut dynstr = vec![0u8];
    let entry_nm = add_cstr(&mut dynstr, entry_sym);
    let mut dynsym = vec![0u8; 24];
    push_le(&mut dynsym, 4, &[u64::from(entry_nm)]);
    dynsym.extend_from_slice(&[0x12, 0, 1, 0]); // STB_GLOBAL | STT_FUNC, shndx=1 (.text)
    push_le(&mut dynsym, 8, &[TEXT_BASE_VADDR, text.len() as u64]);
    for &(nm, off, sz) in extra_syms {
        if off.saturating_add(sz) > text.len() as u64 {
            return Err(mal_bin(format!("sBPF symbol `{nm}` exceeds .text")));
        }
        let s_nm = add_cstr(&mut dynstr, nm);
        push_le(&mut dynsym, 4, &[u64::from(s_nm)]);
        dynsym.extend_from_slice(&[0x12, 0, 1, 0]);
        push_le(&mut dynsym, 8, &[TEXT_BASE_VADDR + off, sz]);
    }

    let mut shstr = vec![0u8];
    let n_text = add_cstr(&mut shstr, ".text");
    let n_rodata = add_cstr(&mut shstr, ".rodata");
    let n_dynamic = add_cstr(&mut shstr, ".dynamic");
    let n_dynsym = add_cstr(&mut shstr, ".dynsym");
    let n_dynstr = add_cstr(&mut shstr, ".dynstr");
    let n_shstr = add_cstr(&mut shstr, ".shstrtab");

    // Layout:
    //   0x0000: Ehdr (64B) + 3 Phdrs (3*56 = 168B)
    //   0x1000: .text (RX) + .rodata (R) + .dynsym (R) + .dynstr (R)
    //   next 4K page: .dynamic (RW)
    //   .shstrtab (non-alloc) + Shdrs (7 * 64B)
    let mut out = Vec::with_capacity(PAGE_ALIGN as usize * 2 + text.len() + rodata.len() + 1024);
    out.extend_from_slice(&ELF_MAGIC);
    out.extend_from_slice(&[ELF_CLASS_64, ELF_DATA_LSB, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    push_le(&mut out, 2, &[u64::from(ET_DYN), u64::from(e_machine)]);
    push_le(&mut out, 4, &[1]); // e_version
    push_le(&mut out, 8, &[TEXT_BASE_VADDR, 64, 0]); // e_entry, e_phoff, e_shoff (patched)
    push_le(&mut out, 4, &[0]); // e_flags (v0 universal loader compat)
    push_le(&mut out, 2, &[64, 56, 3, 64, 7, 6]); // ehsize, phentsize, phnum, shentsize, shnum, shstrndx

    // Reserve 3 program headers; patch after offsets are computed.
    let ph_pos = out.len();
    out.resize(ph_pos + 3 * 56, 0);

    pad_align(&mut out, PAGE_ALIGN as usize);
    let text_off = out.len() as u64;
    let text_vaddr = text_off;
    out.extend_from_slice(text);
    pad_align(&mut out, 8);

    let rodata_off = out.len() as u64;
    let rodata_vaddr = rodata_off;
    out.extend_from_slice(rodata);
    pad_align(&mut out, 8);

    let dynsym_off = out.len() as u64;
    let dynsym_vaddr = dynsym_off;
    out.extend_from_slice(&dynsym);
    pad_align(&mut out, 8);

    let dynstr_off = out.len() as u64;
    let dynstr_vaddr = dynstr_off;
    out.extend_from_slice(&dynstr);
    let rx_end = out.len() as u64;

    pad_align(&mut out, PAGE_ALIGN as usize);
    let dyn_off = out.len() as u64;
    let dyn_vaddr = dyn_off;
    let dyn_entries: [(u64, u64); 5] = [
        (DT_STRTAB, dynstr_vaddr),
        (DT_SYMTAB, dynsym_vaddr),
        (DT_STRSZ, dynstr.len() as u64),
        (DT_SYMENT, 24),
        (DT_NULL, 0),
    ];
    for (tag, val) in dyn_entries {
        push_le(&mut out, 8, &[tag, val]);
    }
    let dyn_size = (dyn_entries.len() * 16) as u64;

    let shstr_off = out.len() as u64;
    out.extend_from_slice(&shstr);
    pad_align(&mut out, 8);
    let shoff = out.len() as u64;

    // Patch e_entry (24..32) and e_shoff (40..48).
    out[24..32].copy_from_slice(&text_vaddr.to_le_bytes());
    out[40..48].copy_from_slice(&shoff.to_le_bytes());

    // Write program headers.
    let mut ph_buf = Vec::with_capacity(3 * 56);
    push_phdr(&mut ph_buf, PT_LOAD, PF_R | PF_X, text_off, text_vaddr, rx_end - text_off, PAGE_ALIGN);
    push_phdr(&mut ph_buf, PT_LOAD, PF_R | PF_W, dyn_off, dyn_vaddr, dyn_size, PAGE_ALIGN);
    push_phdr(&mut ph_buf, PT_DYNAMIC, PF_R | PF_W, dyn_off, dyn_vaddr, dyn_size, 8);
    out[ph_pos..ph_pos + ph_buf.len()].copy_from_slice(&ph_buf);

    // Section headers: 0=NULL, 1=.text, 2=.rodata, 3=.dynamic, 4=.dynsym, 5=.dynstr, 6=.shstrtab.
    push_shdr(&mut out, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    push_shdr(
        &mut out,
        n_text,
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        text_vaddr,
        text_off,
        text.len() as u64,
        0,
        0,
        8,
        0,
    );
    push_shdr(
        &mut out,
        n_rodata,
        SHT_PROGBITS,
        SHF_ALLOC,
        rodata_vaddr,
        rodata_off,
        rodata.len() as u64,
        0,
        0,
        8,
        0,
    );
    push_shdr(
        &mut out,
        n_dynamic,
        SHT_DYNAMIC,
        SHF_ALLOC | SHF_WRITE,
        dyn_vaddr,
        dyn_off,
        dyn_size,
        5,
        0,
        8,
        16,
    );
    push_shdr(
        &mut out,
        n_dynsym,
        SHT_DYNSYM,
        SHF_ALLOC,
        dynsym_vaddr,
        dynsym_off,
        dynsym.len() as u64,
        5,
        1,
        8,
        24,
    );
    push_shdr(
        &mut out,
        n_dynstr,
        SHT_STRTAB,
        SHF_ALLOC,
        dynstr_vaddr,
        dynstr_off,
        dynstr.len() as u64,
        0,
        0,
        1,
        0,
    );
    push_shdr(
        &mut out,
        n_shstr,
        SHT_STRTAB,
        0,
        0,
        shstr_off,
        shstr.len() as u64,
        0,
        0,
        1,
        0,
    );
    Ok(out)
}

fn read_cstr(tab: &[u8], off: usize) -> Option<String> {
    let slice = tab.get(off..)?;
    let end = slice.iter().position(|&b| b == 0)?;
    std::str::from_utf8(&slice[..end]).ok().map(str::to_owned)
}

/// Parses and structurally validates a Solana sBPF `ELF64` shared object.
pub fn parse_sbpf_elf(bytes: &[u8]) -> Result<SbpfElfInfo, DangerSignal> {
    if bytes.len() < 64 {
        return Err(mal_bin("sBPF ELF truncated before 64-byte header"));
    }
    if bytes[0..4] != ELF_MAGIC {
        return Err(mal_bin("invalid ELF magic"));
    }
    if bytes[4] != ELF_CLASS_64 || bytes[5] != ELF_DATA_LSB {
        return Err(mal_bin("sBPF ELF must be ELFCLASS64 little-endian"));
    }
    let e_type = read_u16_le(bytes, 16)?;
    if e_type != ET_DYN {
        return Err(mal_bin(format!("sBPF ELF e_type {e_type} != ET_DYN (3)")));
    }
    let e_machine = read_u16_le(bytes, 18)?;
    if e_machine != EM_SBPF && e_machine != EM_BPF {
        return Err(mal_bin(format!(
            "sBPF ELF e_machine {e_machine} != EM_SBPF (263) / EM_BPF (247)"
        )));
    }
    let e_entry = read_u64_le(bytes, 24)?;
    let e_phoff = read_u64_le(bytes, 32)? as usize;
    let e_shoff = read_u64_le(bytes, 40)? as usize;
    let e_phentsize = read_u16_le(bytes, 54)? as usize;
    let e_phnum = read_u16_le(bytes, 56)? as usize;
    let e_shentsize = read_u16_le(bytes, 58)? as usize;
    let e_shnum = read_u16_le(bytes, 60)? as usize;
    let e_shstrndx = read_u16_le(bytes, 62)? as usize;

    if e_phentsize < 56 || e_shentsize < 64 || e_shstrndx >= e_shnum {
        return Err(mal_bin("invalid sBPF ELF header table geometry"));
    }
    let ph_end = e_phoff
        .checked_add(e_phnum.checked_mul(e_phentsize).ok_or_else(|| mal_bin("phdr overflow"))?)
        .ok_or_else(|| mal_bin("phdr offset overflow"))?;
    let sh_end = e_shoff
        .checked_add(e_shnum.checked_mul(e_shentsize).ok_or_else(|| mal_bin("shdr overflow"))?)
        .ok_or_else(|| mal_bin("shdr offset overflow"))?;
    if ph_end > bytes.len() || sh_end > bytes.len() {
        return Err(mal_bin("sBPF ELF phdr/shdr table exceeds file length"));
    }

    let mut wx_enforced = true;
    let mut saw_rx_load = false;
    for i in 0..e_phnum {
        let base = e_phoff + i * e_phentsize;
        let p_type = read_u32_le(bytes, base)?;
        let p_flags = read_u32_le(bytes, base + 4)?;
        let p_offset = read_u64_le(bytes, base + 8)? as usize;
        let p_filesz = read_u64_le(bytes, base + 32)? as usize;
        let p_end = p_offset
            .checked_add(p_filesz)
            .ok_or_else(|| mal_bin("PT_LOAD/phdr p_offset+p_filesz overflow"))?;
        if p_end > bytes.len() {
            return Err(mal_bin(format!(
                "phdr[{i}] bytes {p_offset}..{p_end} exceed file size {}",
                bytes.len()
            )));
        }
        if p_type == PT_LOAD {
            if (p_flags & (PF_W | PF_X)) == (PF_W | PF_X) {
                wx_enforced = false;
            }
            if (p_flags & PF_X) != 0 && (p_flags & PF_R) != 0 {
                saw_rx_load = true;
            }
        }
    }
    if !wx_enforced || !saw_rx_load {
        return Err(mal_bin("sBPF ELF violates W^X or lacks PF_R|PF_X PT_LOAD"));
    }

    let shstr_hdr = e_shoff + e_shstrndx * e_shentsize;
    let shstr_off = read_u64_le(bytes, shstr_hdr + 24)? as usize;
    let shstr_sz = read_u64_le(bytes, shstr_hdr + 32)? as usize;
    let shstr = bytes
        .get(shstr_off..shstr_off.saturating_add(shstr_sz))
        .ok_or_else(|| mal_bin(".shstrtab out of bounds"))?;

    let mut text_span: Option<(usize, usize, u64)> = None;
    let mut rodata_len = 0usize;
    let mut has_rodata = false;
    let mut has_dynamic = false;
    let mut dynsym_slice: Option<&[u8]> = None;
    let mut dynstr_slice: Option<&[u8]> = None;

    for i in 0..e_shnum {
        let hdr = e_shoff + i * e_shentsize;
        let nm_off = read_u32_le(bytes, hdr)? as usize;
        let sh_type = read_u32_le(bytes, hdr + 4)?;
        let sh_flags = read_u64_le(bytes, hdr + 8)?;
        let sh_addr = read_u64_le(bytes, hdr + 16)?;
        let sh_off = read_u64_le(bytes, hdr + 24)? as usize;
        let sh_sz = read_u64_le(bytes, hdr + 32)? as usize;
        let sec = bytes
            .get(sh_off..sh_off.checked_add(sh_sz).ok_or_else(|| mal_bin("section overflow"))?)
            .ok_or_else(|| mal_bin("section out of bounds"))?;
        let name = read_cstr(shstr, nm_off).unwrap_or_default();
        match name.as_str() {
            ".text" => {
                if (sh_flags & SHF_EXECINSTR) == 0 || (sh_flags & SHF_WRITE) != 0 {
                    return Err(mal_bin(".text must be SHF_EXECINSTR and non-writable"));
                }
                text_span = Some((sh_off, sh_sz, sh_addr));
            }
            ".rodata" => {
                has_rodata = true;
                rodata_len = sh_sz;
            }
            ".dynamic" if sh_type == SHT_DYNAMIC => {
                has_dynamic = sh_sz >= 16 && sh_sz.is_multiple_of(16);
            }
            ".dynsym" if sh_type == SHT_DYNSYM => {
                dynsym_slice = Some(sec);
            }
            ".dynstr" if sh_type == SHT_STRTAB => {
                dynstr_slice = Some(sec);
            }
            _ => {}
        }
    }

    let (text_offset, text_len, text_vaddr) =
        text_span.ok_or_else(|| mal_bin("sBPF ELF missing .text section"))?;
    if text_len == 0 || !text_len.is_multiple_of(8) {
        return Err(mal_bin(format!(
            "sBPF .text length {text_len} must be non-empty and divisible by 8"
        )));
    }
    if e_entry < text_vaddr || e_entry >= text_vaddr + text_len as u64 {
        return Err(mal_bin("sBPF ELF e_entry lies outside .text"));
    }
    if !has_dynamic || !has_rodata {
        return Err(mal_bin("sBPF ELF missing required .rodata or .dynamic section"));
    }
    let dynsym = dynsym_slice.ok_or_else(|| mal_bin("sBPF ELF missing .dynsym section"))?;
    let dynstr = dynstr_slice.ok_or_else(|| mal_bin("sBPF ELF missing .dynstr section"))?;
    if dynsym.len() < 48 || !dynsym.len().is_multiple_of(24) {
        return Err(mal_bin("sBPF .dynsym table malformed or empty"));
    }

    let mut entrypoint_name = String::new();
    let mut entrypoint_vaddr = 0u64;
    for sym in dynsym.chunks_exact(24).skip(1) {
        let nm_off = read_u32_le(sym, 0)? as usize;
        let val = read_u64_le(sym, 8)?;
        let nm = read_cstr(dynstr, nm_off).unwrap_or_default();
        if nm == "entrypoint" || (entrypoint_name.is_empty() && !nm.is_empty()) {
            entrypoint_name = nm;
            entrypoint_vaddr = val;
            if entrypoint_name == "entrypoint" {
                break;
            }
        }
    }
    if entrypoint_name.is_empty()
        || entrypoint_vaddr < text_vaddr
        || entrypoint_vaddr >= text_vaddr + text_len as u64
        || !(entrypoint_vaddr - text_vaddr).is_multiple_of(8)
    {
        return Err(mal_bin(
            "sBPF ELF lacks valid 8-byte-aligned entrypoint symbol inside .text",
        ));
    }

    let text_bytes = bytes[text_offset..text_offset + text_len].to_vec();
    Ok(SbpfElfInfo {
        e_machine,
        e_entry,
        text_offset,
        text_len,
        text_bytes,
        rodata_len,
        has_dynamic,
        has_rodata,
        entrypoint_name,
        entrypoint_vaddr,
        wx_enforced,
    })
}
