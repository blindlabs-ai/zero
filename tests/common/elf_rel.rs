#![forbid(unsafe_code)]

use zero::ir::util::{
    ELF_CLASS_64, ELF_DATA_LSB, ELF_MAGIC, EM_X86_64, ET_REL, SHF_ALLOC, SHF_EXECINSTR,
    SHT_PROGBITS,
};

pub fn build_elf64_rel_x86(text: &[u8]) -> (Vec<u8>, usize) {
    let ehdr_size = 64usize;
    let shdr_size = 64usize;
    let text_off = ehdr_size;
    let shstrtab: &[u8] = b"\0.text\0.note.GNU-stack\0.shstrtab\0";
    let shstr_off = (text_off + text.len() + 7) & !7;
    let shdr_off = (shstr_off + shstrtab.len() + 7) & !7;
    let total = shdr_off + 4 * shdr_size;

    let mut out = vec![0u8; total];
    out[0..4].copy_from_slice(&ELF_MAGIC);
    out[4] = ELF_CLASS_64;
    out[5] = ELF_DATA_LSB;
    out[6] = 1;
    out[16..18].copy_from_slice(&ET_REL.to_le_bytes());
    out[18..20].copy_from_slice(&EM_X86_64.to_le_bytes());
    out[20..24].copy_from_slice(&1u32.to_le_bytes());
    out[40..48].copy_from_slice(&(shdr_off as u64).to_le_bytes());
    out[52..54].copy_from_slice(&(ehdr_size as u16).to_le_bytes());
    out[58..60].copy_from_slice(&(shdr_size as u16).to_le_bytes());
    out[60..62].copy_from_slice(&4u16.to_le_bytes());
    out[62..64].copy_from_slice(&3u16.to_le_bytes());

    out[text_off..text_off + text.len()].copy_from_slice(text);
    out[shstr_off..shstr_off + shstrtab.len()].copy_from_slice(shstrtab);

    let mut write_shdr = |idx: usize, name: u32, ty: u32, flags: u64, off: u64, size: u64| {
        let base = shdr_off + idx * shdr_size;
        out[base..base + 4].copy_from_slice(&name.to_le_bytes());
        out[base + 4..base + 8].copy_from_slice(&ty.to_le_bytes());
        out[base + 8..base + 16].copy_from_slice(&flags.to_le_bytes());
        out[base + 24..base + 32].copy_from_slice(&off.to_le_bytes());
        out[base + 32..base + 40].copy_from_slice(&size.to_le_bytes());
        out[base + 48..base + 56].copy_from_slice(&16u64.to_le_bytes());
    };
    write_shdr(
        1,
        1,
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        text_off as u64,
        text.len() as u64,
    );
    write_shdr(2, 7, SHT_PROGBITS, 0x0, 0, 0);
    write_shdr(3, 23, 3, 0x0, shstr_off as u64, shstrtab.len() as u64);
    (out, text_off)
}
