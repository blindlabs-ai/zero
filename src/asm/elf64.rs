//! Shared `ELF64` (`ET_REL` and `ET_EXEC`) binary container builder and verifier
//! supporting both `x86_64` (`EM_X86_64`) and `AArch64` (`EM_AARCH64`) with strict
//! `W^X` and non-executable `PT_GNU_STACK` invariants.

use crate::asm::backend_common::mal_bin;
use crate::ir::DangerSignal;
use crate::ir::util::{
    ELF_CLASS_64, ELF_DATA_LSB, ELF_MAGIC, ET_EXEC, ET_REL, PF_R, PF_W, PF_X, PT_GNU_STACK,
    PT_LOAD, SHF_ALLOC, SHF_EXECINSTR, SHF_WRITE, SHT_PROGBITS, read_u16_le, read_u32_le,
    read_u64_le,
};

pub const ELF_EXEC_BASE: u64 = 0x0040_0000;
pub const ELF_EXEC_TEXT_OFF: u64 = 0x100;
pub const ELF_EXEC_TEXT_VADDR: u64 = ELF_EXEC_BASE + ELF_EXEC_TEXT_OFF;
const PAGE_SIZE: u64 = 0x1000;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;
const SHT_NOBITS: u32 = 8;
const SHF_INFO_LINK: u64 = 0x40;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElfSymbol {
    pub name: String,
    pub offset: u64,
    pub size: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElfReloc {
    pub offset: u64,
    pub sym_idx: u32,
    pub r_type: u32,
    pub addend: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElfObjectSummary {
    pub machine: u16,
    pub text_size: u64,
    pub rela_count: usize,
    pub has_nonexec_gnu_stack: bool,
    pub symbols: Vec<ElfSymbol>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElfExecSummary {
    pub machine: u16,
    pub entry_vaddr: u64,
    pub text_vaddr: u64,
    pub text_size: u64,
    pub data_vaddr: u64,
    pub data_filesz: u64,
    pub data_memsz: u64,
    pub has_nonexec_gnu_stack: bool,
    pub wx_enforced: bool,
    pub symbols: Vec<ElfSymbol>,
}

#[must_use]
pub const fn elf64_exec_data_vaddr(text_len: usize) -> u64 {
    ELF_EXEC_BASE + ((ELF_EXEC_TEXT_OFF + (text_len as u64) + (PAGE_SIZE - 1)) & !(PAGE_SIZE - 1))
}

fn push_le(out: &mut Vec<u8>, width: usize, vals: &[u64]) {
    for &x in vals {
        out.extend_from_slice(&x.to_le_bytes()[..width.min(8)]);
    }
}

fn pad_align(out: &mut Vec<u8>, align: usize) {
    out.resize(out.len().div_ceil(align).saturating_mul(align), 0);
}

fn add_cstr(tab: &mut Vec<u8>, s: &str) -> u32 {
    let off = tab.len() as u32;
    tab.extend_from_slice(s.as_bytes());
    tab.push(0);
    off
}

fn push_ehdr(out: &mut Vec<u8>, et: u16, em: u16, entry: u64, ph: [u64; 3], sh: [u64; 2]) {
    out.extend_from_slice(&ELF_MAGIC);
    out.extend_from_slice(&[ELF_CLASS_64, ELF_DATA_LSB, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    push_le(out, 2, &[u64::from(et), u64::from(em)]);
    push_le(out, 4, &[1]);
    push_le(out, 8, &[entry, ph[0], 0]);
    push_le(out, 4, &[0]);
    push_le(out, 2, &[64, ph[1], ph[2], 64, sh[0], sh[1]]);
}

fn push_phdr(out: &mut Vec<u8>, p_type: u32, p_flags: u32, v: [u64; 5]) {
    push_le(out, 4, &[u64::from(p_type), u64::from(p_flags)]);
    push_le(out, 8, &[v[0], v[1], v[1], v[2], v[3], v[4]]);
}

fn push_sh(out: &mut Vec<u8>, h: [u32; 4], u: [u64; 6]) {
    push_le(out, 4, &[u64::from(h[0]), u64::from(h[1])]);
    push_le(out, 8, &u[0..4]);
    push_le(out, 4, &[u64::from(h[2]), u64::from(h[3])]);
    push_le(out, 8, &u[4..6]);
}

fn build_symtab(
    text_len: usize,
    syms: &[ElfSymbol],
    base_vaddr: u64,
    func_other: u8,
) -> Result<(Vec<u8>, Vec<u8>), DangerSignal> {
    let (mut strtab, mut symtab) = (vec![0u8], vec![0u8; 24]);
    let mut push_sym = |nm: u32, info: u8, other: u8, val: u64, sz: u64| {
        push_le(&mut symtab, 4, &[u64::from(nm)]);
        symtab.extend_from_slice(&[info, other, 1, 0]);
        push_le(&mut symtab, 8, &[val, sz]);
    };
    push_sym(add_cstr(&mut strtab, ""), 0x03, 0, base_vaddr, 0);
    for sym in syms {
        if sym.offset.saturating_add(sym.size) > text_len as u64 {
            return Err(mal_bin(format!("symbol {} exceeds .text", sym.name)));
        }
        let nm = add_cstr(&mut strtab, &sym.name);
        push_sym(
            nm,
            0x12,
            func_other,
            base_vaddr.saturating_add(sym.offset),
            sym.size,
        );
    }
    Ok((symtab, strtab))
}

fn push_tail_tables(out: &mut Vec<u8>, sym: &[u8], strs: &[u8], shstr: &[u8]) -> [u64; 3] {
    pad_align(out, 8);
    let o0 = out.len() as u64;
    out.extend_from_slice(sym);
    let o1 = out.len() as u64;
    out.extend_from_slice(strs);
    let o2 = out.len() as u64;
    out.extend_from_slice(shstr);
    pad_align(out, 8);
    let shoff = out.len() as u64;
    out[40..48].copy_from_slice(&shoff.to_le_bytes());
    [o0, o1, o2]
}

fn push_tail_shdrs(
    out: &mut Vec<u8>,
    nm: [u32; 3],
    str_idx: u32,
    offs: [u64; 3],
    lens: [usize; 3],
) {
    push_sh(
        out,
        [nm[0], SHT_SYMTAB, str_idx, 2],
        [0, 0, offs[0], lens[0] as u64, 8, 24],
    );
    push_sh(
        out,
        [nm[1], SHT_STRTAB, 0, 0],
        [0, 0, offs[1], lens[1] as u64, 1, 0],
    );
    push_sh(
        out,
        [nm[2], SHT_STRTAB, 0, 0],
        [0, 0, offs[2], lens[2] as u64, 1, 0],
    );
}

pub fn emit_elf64_object(
    e_machine: u16,
    text: &[u8],
    syms: &[ElfSymbol],
    relocs: &[ElfReloc],
) -> Result<Vec<u8>, DangerSignal> {
    if text.is_empty() || syms.is_empty() {
        return Err(mal_bin("ET_REL requires non-empty .text and symbols"));
    }
    let mut shstr = vec![0u8];
    let n_text = add_cstr(&mut shstr, ".text");
    let n_rela = if relocs.is_empty() {
        0
    } else {
        add_cstr(&mut shstr, ".rela.text")
    };
    let n_note = add_cstr(&mut shstr, ".note.GNU-stack");
    let tn = [
        add_cstr(&mut shstr, ".symtab"),
        add_cstr(&mut shstr, ".strtab"),
        add_cstr(&mut shstr, ".shstrtab"),
    ];
    let (symtab, strtab) = build_symtab(text.len(), syms, 0, 2)?;
    let mut rela = Vec::with_capacity(relocs.len() * 24);
    for rel in relocs {
        let elf_sym = u64::from(rel.sym_idx) + 2;
        if (elf_sym as usize) * 24 >= symtab.len() {
            return Err(mal_bin("relocation symbol out of bounds"));
        }
        push_le(
            &mut rela,
            8,
            &[
                rel.offset,
                (elf_sym << 32) | u64::from(rel.r_type),
                rel.addend as u64,
            ],
        );
    }
    let has_rela = !rela.is_empty();
    let shnum = if has_rela { 7u64 } else { 6u64 };
    let mut out = Vec::with_capacity(512 + text.len() + symtab.len() + rela.len());
    push_ehdr(&mut out, ET_REL, e_machine, 0, [0; 3], [shnum, shnum - 1]);
    pad_align(&mut out, 64);
    let text_off = out.len() as u64;
    out.extend_from_slice(text);
    pad_align(&mut out, 8);
    let rela_off = out.len() as u64;
    out.extend_from_slice(&rela);
    let note_off = out.len() as u64;
    let offs = push_tail_tables(&mut out, &symtab, &strtab, &shstr);
    let sym_idx = if has_rela { 4u32 } else { 3u32 };
    let rx = SHF_EXECINSTR | SHF_ALLOC;
    push_sh(&mut out, [0; 4], [0; 6]);
    push_sh(
        &mut out,
        [n_text, SHT_PROGBITS, 0, 0],
        [rx, 0, text_off, text.len() as u64, 64, 0],
    );
    if has_rela {
        push_sh(
            &mut out,
            [n_rela, SHT_RELA, sym_idx, 1],
            [SHF_INFO_LINK, 0, rela_off, rela.len() as u64, 8, 24],
        );
    }
    push_sh(
        &mut out,
        [n_note, SHT_PROGBITS, 0, 0],
        [0, 0, note_off, 0, 1, 0],
    );
    push_tail_shdrs(
        &mut out,
        tn,
        sym_idx + 1,
        offs,
        [symtab.len(), strtab.len(), shstr.len()],
    );
    Ok(out)
}

pub fn emit_elf64_executable(
    e_machine: u16,
    text: &[u8],
    entry_off: u64,
    data: &[u8],
    bss_size: usize,
    syms: &[ElfSymbol],
) -> Result<Vec<u8>, DangerSignal> {
    if text.is_empty() || text.len() > 16_777_216 || syms.is_empty() {
        return Err(mal_bin(
            "ET_EXEC requires valid non-empty .text and symbols",
        ));
    }
    if entry_off >= text.len() as u64 {
        return Err(mal_bin("ET_EXEC entry offset exceeds .text"));
    }
    let dv = elf64_exec_data_vaddr(text.len());
    let (doff, tend) = (dv - ELF_EXEC_BASE, ELF_EXEC_TEXT_OFF + text.len() as u64);
    let (rw_fsz, rw_msz) = (
        data.len() as u64,
        data.len().saturating_add(bss_size).max(64) as u64,
    );
    let mut shstr = vec![0u8];
    let (nt, nd, nb) = (
        add_cstr(&mut shstr, ".text"),
        add_cstr(&mut shstr, ".data"),
        add_cstr(&mut shstr, ".bss"),
    );
    let tn = [
        add_cstr(&mut shstr, ".symtab"),
        add_cstr(&mut shstr, ".strtab"),
        add_cstr(&mut shstr, ".shstrtab"),
    ];
    let (symtab, strtab) = build_symtab(text.len(), syms, ELF_EXEC_TEXT_VADDR, 0)?;
    let mut out = Vec::with_capacity((doff as usize) + data.len() + symtab.len() + 512);
    push_ehdr(
        &mut out,
        ET_EXEC,
        e_machine,
        ELF_EXEC_TEXT_VADDR + entry_off,
        [64, 56, 3],
        [7, 6],
    );
    push_phdr(
        &mut out,
        PT_LOAD,
        PF_R | PF_X,
        [0, ELF_EXEC_BASE, tend, tend, PAGE_SIZE],
    );
    push_phdr(
        &mut out,
        PT_LOAD,
        PF_R | PF_W,
        [doff, dv, rw_fsz, rw_msz, PAGE_SIZE],
    );
    push_phdr(&mut out, PT_GNU_STACK, PF_R | PF_W, [0, 0, 0, 0, 16]);
    pad_align(&mut out, 32);
    if out.len() as u64 != ELF_EXEC_TEXT_OFF {
        return Err(mal_bin("ET_EXEC text offset mismatch"));
    }
    out.extend_from_slice(text);
    if (out.len() as u64) > doff {
        return Err(mal_bin("ET_EXEC .text overlaps RW .data page"));
    }
    out.resize(doff as usize, 0);
    out.extend_from_slice(data);
    let offs = push_tail_tables(&mut out, &symtab, &strtab, &shstr);
    let (rx, rw) = (SHF_EXECINSTR | SHF_ALLOC, SHF_WRITE | SHF_ALLOC);
    push_sh(&mut out, [0; 4], [0; 6]);
    push_sh(
        &mut out,
        [nt, SHT_PROGBITS, 0, 0],
        [
            rx,
            ELF_EXEC_TEXT_VADDR,
            ELF_EXEC_TEXT_OFF,
            text.len() as u64,
            64,
            0,
        ],
    );
    push_sh(
        &mut out,
        [nd, SHT_PROGBITS, 0, 0],
        [rw, dv, doff, rw_fsz, 64, 0],
    );
    push_sh(
        &mut out,
        [nb, SHT_NOBITS, 0, 0],
        [rw, dv + rw_fsz, doff + rw_fsz, rw_msz - rw_fsz, 64, 0],
    );
    push_tail_shdrs(
        &mut out,
        tn,
        5,
        offs,
        [symtab.len(), strtab.len(), shstr.len()],
    );
    Ok(out)
}

fn rd_cstr(tab: &[u8], off: u32) -> Result<String, DangerSignal> {
    let tail = tab
        .get(off as usize..)
        .ok_or_else(|| mal_bin("elf64 bad string offset"))?;
    let end = tail
        .iter()
        .position(|&c| c == 0)
        .ok_or_else(|| mal_bin("elf64 unterminated string"))?;
    std::str::from_utf8(&tail[..end])
        .map(str::to_owned)
        .map_err(|_| mal_bin("elf64 non-utf8 string"))
}

fn check_elf64_preamble(bytes: &[u8], expected_type: u16) -> Result<u16, DangerSignal> {
    if bytes.len() < 64
        || bytes[0..4] != ELF_MAGIC
        || bytes[4..7] != [ELF_CLASS_64, ELF_DATA_LSB, 1]
    {
        return Err(mal_bin("invalid ELF64 magic"));
    }
    if read_u16_le(bytes, 16)? != expected_type {
        return Err(mal_bin(format!("expected ELF e_type={expected_type}")));
    }
    read_u16_le(bytes, 18)
}

struct ParsedSec<'a> {
    name: String,
    ty: u32,
    flags: u64,
    addr: u64,
    off: usize,
    slice: &'a [u8],
}

fn read_sections(bytes: &[u8], min_shnum: usize) -> Result<Vec<ParsedSec<'_>>, DangerSignal> {
    let (shoff, shnum, shstrndx) = (
        read_u64_le(bytes, 40)? as usize,
        usize::from(read_u16_le(bytes, 60)?),
        usize::from(read_u16_le(bytes, 62)?),
    );
    if shnum < min_shnum || shstrndx >= shnum {
        return Err(mal_bin("invalid section header table"));
    }
    let h = shoff + shstrndx * 64;
    let (so, ss) = (
        read_u64_le(bytes, h + 24)? as usize,
        read_u64_le(bytes, h + 32)? as usize,
    );
    let shstr = bytes
        .get(so..so.saturating_add(ss))
        .ok_or_else(|| mal_bin("truncated shstrtab"))?;
    let mut out = Vec::with_capacity(shnum);
    for i in 0..shnum {
        let b = shoff + i * 64;
        let (nm, ty) = (read_u32_le(bytes, b)?, read_u32_le(bytes, b + 4)?);
        let (flags, addr) = (read_u64_le(bytes, b + 8)?, read_u64_le(bytes, b + 16)?);
        let (off, sz) = (
            read_u64_le(bytes, b + 24)? as usize,
            read_u64_le(bytes, b + 32)? as usize,
        );
        let slice = if ty == SHT_NOBITS {
            &[][..]
        } else {
            bytes
                .get(off..off.saturating_add(sz))
                .ok_or_else(|| mal_bin("section out of bounds"))?
        };
        out.push(ParsedSec {
            name: rd_cstr(shstr, nm)?,
            ty,
            flags,
            addr,
            off,
            slice,
        });
    }
    Ok(out)
}

pub fn find_text_offset_in_elf(bytes: &[u8]) -> Result<usize, DangerSignal> {
    read_sections(bytes, 1)?
        .into_iter()
        .find(|s| s.name == ".text")
        .map(|s| s.off)
        .ok_or_else(|| mal_bin("missing .text section"))
}

fn parse_elf_symbols(
    sym: &[u8],
    strs: &[u8],
    base_vaddr: u64,
) -> Result<Vec<ElfSymbol>, DangerSignal> {
    let mut out = Vec::new();
    for i in 1..(sym.len() / 24) {
        let b = i * 24;
        if sym[b + 4] == 0x12 {
            let (nm, val, sz) = (
                read_u32_le(sym, b)?,
                read_u64_le(sym, b + 8)?,
                read_u64_le(sym, b + 16)?,
            );
            out.push(ElfSymbol {
                name: rd_cstr(strs, nm)?,
                offset: val.saturating_sub(base_vaddr),
                size: sz,
            });
        }
    }
    Ok(out)
}

pub fn verify_elf64_object(bytes: &[u8]) -> Result<ElfObjectSummary, DangerSignal> {
    let machine = check_elf64_preamble(bytes, ET_REL)?;
    let secs = read_sections(bytes, 5)?;
    let (mut text_size, mut rela_count, mut has_nx) = (0u64, 0usize, false);
    let (mut sym_s, mut str_s) = (&[][..], &[][..]);
    for s in &secs {
        let sz = s.slice.len();
        match s.name.as_str() {
            ".text" if s.ty == SHT_PROGBITS && (s.flags & SHF_EXECINSTR) != 0 => {
                text_size = sz as u64
            }
            ".rela.text" if s.ty == SHT_RELA && sz.is_multiple_of(24) => {
                rela_count = (((sz as u64) as u128 * 0xAAAA_AAAA_AAAA_AAABu128) >> 68) as usize;
            }
            ".note.GNU-stack" if (s.flags & SHF_EXECINSTR) == 0 => has_nx = true,
            ".symtab" if s.ty == SHT_SYMTAB && sz.is_multiple_of(24) => sym_s = s.slice,
            ".strtab" if s.ty == SHT_STRTAB => str_s = s.slice,
            _ => {}
        }
    }
    if text_size == 0 || !has_nx || sym_s.is_empty() {
        return Err(mal_bin("missing mandatory ET_REL section"));
    }
    Ok(ElfObjectSummary {
        machine,
        text_size,
        rela_count,
        has_nonexec_gnu_stack: has_nx,
        symbols: parse_elf_symbols(sym_s, str_s, 0)?,
    })
}

pub fn verify_elf64_executable(bytes: &[u8]) -> Result<ElfExecSummary, DangerSignal> {
    let machine = check_elf64_preamble(bytes, ET_EXEC)?;
    let (entry, phoff) = (read_u64_le(bytes, 24)?, read_u64_le(bytes, 32)? as usize);
    let (phent, phnum) = (
        usize::from(read_u16_le(bytes, 54)?),
        usize::from(read_u16_le(bytes, 56)?),
    );
    if phent != 56 || phnum < 2 {
        return Err(mal_bin("invalid program header table"));
    }
    let ph_end = phoff
        .checked_add(phnum * 56)
        .ok_or_else(|| mal_bin("program header table overflow"))?;
    let ph_tab = bytes
        .get(phoff..ph_end)
        .ok_or_else(|| mal_bin("truncated phdrs"))?;
    let (mut rx_seg, mut rw_seg, mut has_nx) = (None, None, false);
    for i in 0..phnum {
        let b = i * 56;
        let (pty, pfl) = (read_u32_le(ph_tab, b)?, read_u32_le(ph_tab, b + 4)?);
        let (poff, pv) = (read_u64_le(ph_tab, b + 8)?, read_u64_le(ph_tab, b + 16)?);
        let (pfsz, pmsz, pal) = (
            read_u64_le(ph_tab, b + 32)?,
            read_u64_le(ph_tab, b + 40)?,
            read_u64_le(ph_tab, b + 48)?,
        );
        if pty == PT_LOAD {
            if (pfl & (PF_X | PF_W)) == (PF_X | PF_W) {
                return Err(mal_bin("W^X violation on PT_LOAD"));
            }
            if pfsz > pmsz || poff.saturating_add(pfsz) > bytes.len() as u64 {
                return Err(mal_bin("PT_LOAD out of bounds"));
            }
            if pal < PAGE_SIZE || (poff % PAGE_SIZE) != (pv % PAGE_SIZE) {
                return Err(mal_bin("PT_LOAD not page-congruent"));
            }
            if (pfl & PF_X) != 0 {
                if (pfl & PF_R) == 0 {
                    return Err(mal_bin("RX segment missing PF_R"));
                }
                rx_seg = Some((pv, pmsz));
            } else if (pfl & PF_W) != 0 {
                rw_seg = Some((pv, pfsz, pmsz));
            }
        } else if pty == PT_GNU_STACK {
            if (pfl & PF_X) != 0 {
                return Err(mal_bin("executable PT_GNU_STACK"));
            }
            has_nx = true;
        }
    }
    let (rx_v, rx_m) = rx_seg.ok_or_else(|| mal_bin("missing RX PT_LOAD"))?;
    let (dv, dfs, dms) = rw_seg.ok_or_else(|| mal_bin("missing RW PT_LOAD"))?;
    if !has_nx || entry < rx_v || entry >= rx_v.saturating_add(rx_m) {
        return Err(mal_bin("invalid stack NX or entry_vaddr"));
    }
    let secs = read_sections(bytes, 1)?;
    let (mut text_vaddr, mut text_size, mut has_text) = (0u64, 0u64, false);
    let (mut sym_s, mut str_s) = (&[][..], &[][..]);
    for s in &secs {
        match s.name.as_str() {
            ".text" => {
                (text_vaddr, text_size, has_text) = (s.addr, s.slice.len() as u64, true);
            }
            ".symtab" if s.ty == SHT_SYMTAB => sym_s = s.slice,
            ".strtab" if s.ty == SHT_STRTAB => str_s = s.slice,
            _ => {}
        }
    }
    if !has_text {
        return Err(mal_bin("missing .text section"));
    }
    Ok(ElfExecSummary {
        machine,
        entry_vaddr: entry,
        text_vaddr,
        text_size,
        data_vaddr: dv,
        data_filesz: dfs,
        data_memsz: dms,
        has_nonexec_gnu_stack: has_nx,
        wx_enforced: true,
        symbols: parse_elf_symbols(sym_s, str_s, text_vaddr)?,
    })
}
