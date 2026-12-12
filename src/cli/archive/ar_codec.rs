//! Pure safe Rust GNU Unix `ar` archive writer, `/` symbol index, and
//! manifest integrity verifier. Zero external `ar`/`ranlib`.

use std::collections::BTreeSet;

use crate::asm::verify_elf64_object;
use crate::ir::util::sha256_hex;

use super::ensure;

const AR_MAGIC: &[u8; 8] = b"!<arch>\n";
const AR_HDR: usize = 60;

/// Verified member record returned by [`verify_unix_ar_archive`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedArMember {
    pub name: String,
    pub header_offset: usize,
    pub elf_sha256: String,
    pub global_symbols: Vec<String>,
}

/// Summary returned by [`verify_unix_ar_archive`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedArchiveSummary {
    pub members: Vec<VerifiedArMember>,
    pub archive_sha256: String,
}

/// Extracts all defined `STB_GLOBAL` symbols from an ELF64 `ET_REL` object.
pub fn extract_elf64_global_symbols(elf: &[u8]) -> Result<Vec<String>, String> {
    Ok(verify_elf64_object(elf)
        .map_err(|e| format!("invalid ELF64: {e}"))?
        .symbols
        .into_iter()
        .map(|s| s.name)
        .collect())
}

fn push_ar_member(out: &mut Vec<u8>, name: &str, mode: &str, data: &[u8]) -> Result<(), String> {
    ensure!(
        name.len() <= 16 && name.is_ascii(),
        format!("invalid ar name `{name}`")
    );
    let sz = data.len().to_string();
    ensure!(sz.len() <= 10, "ar size overflow");
    let mut hdr = [b' '; AR_HDR];
    hdr[..name.len()].copy_from_slice(name.as_bytes());
    (hdr[16], hdr[28], hdr[34]) = (b'0', b'0', b'0');
    let mb = mode.as_bytes();
    hdr[40..40 + mb.len()].copy_from_slice(mb);
    hdr[48..48 + sz.len()].copy_from_slice(sz.as_bytes());
    hdr[58..60].copy_from_slice(b"`\n");
    out.extend_from_slice(&hdr);
    out.extend_from_slice(data);
    if data.len() % 2 == 1 {
        out.push(b'\n');
    }
    Ok(())
}

/// Emits a deterministic Unix `ar` archive with GNU `/` symbol index and optional `//` longnames.
pub fn emit_unix_ar_archive(members: &[(&str, &[u8])]) -> Result<Vec<u8>, String> {
    ensure!(!members.is_empty(), "empty ar archive");
    let (mut msyms, mut long, mut hnames) = (Vec::new(), Vec::new(), Vec::new());
    for &(name, bytes) in members {
        ensure!(
            !name.is_empty() && name.is_ascii() && !name.contains(['/', '\n']),
            format!("invalid member `{name}`")
        );
        msyms.push(extract_elf64_global_symbols(bytes)?);
        let hn = if name.len() < 16 {
            format!("{name}/")
        } else {
            let o = long.len();
            long.extend_from_slice(name.as_bytes());
            long.extend_from_slice(b"/\n");
            format!("/{o}")
        };
        hnames.push(hn);
    }
    let nsyms: usize = msyms.iter().map(Vec::len).sum();
    let sbytes: usize = msyms.iter().flatten().map(|s| s.len() + 1).sum();
    let st_len = 4 + 4 * nsyms + sbytes;
    let l_tot = if long.is_empty() {
        0
    } else {
        AR_HDR + long.len() + (long.len() % 2)
    };
    let mut cur = AR_MAGIC.len() + AR_HDR + st_len + (st_len % 2) + l_tot;
    let mut offs = Vec::with_capacity(members.len());
    for &(_, b) in members {
        offs.push(cur);
        cur = cur
            .checked_add(AR_HDR + b.len() + (b.len() % 2))
            .ok_or("ar overflow")?;
    }
    let mut symtab = Vec::with_capacity(st_len);
    symtab.extend_from_slice(&u32::try_from(nsyms).map_err(|_| "sym > u32")?.to_be_bytes());
    for (i, syms) in msyms.iter().enumerate() {
        let off = u32::try_from(offs[i])
            .map_err(|_| "off > u32")?
            .to_be_bytes();
        for _ in syms {
            symtab.extend_from_slice(&off);
        }
    }
    for s in msyms.iter().flatten() {
        symtab.extend_from_slice(s.as_bytes());
        symtab.push(0);
    }
    let mut out = Vec::with_capacity(cur);
    out.extend_from_slice(AR_MAGIC);
    push_ar_member(&mut out, "/", "0", &symtab)?;
    if !long.is_empty() {
        push_ar_member(&mut out, "//", "0", &long)?;
    }
    for (i, &(_, b)) in members.iter().enumerate() {
        push_ar_member(&mut out, &hnames[i], "100644", b)?;
    }
    Ok(out)
}

fn rd_str<'a>(bytes: &'a [u8], term: u8, err: &str) -> Result<(&'a str, usize), String> {
    let end = bytes.iter().position(|&b| b == term || b == 0).ok_or(err)?;
    Ok((utf8(&bytes[..end], err)?, end + 1))
}

fn be_u32(b: &[u8]) -> usize {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize
}

fn utf8<'a>(b: &'a [u8], e: &str) -> Result<&'a str, String> {
    std::str::from_utf8(b).map_err(|_| e.to_owned())
}

/// Verifies Unix `ar` framing, GNU `/` symbol index consistency, and embedded ELF64 `.o` members.
pub fn verify_unix_ar_archive(ar: &[u8]) -> Result<VerifiedArchiveSummary, String> {
    ensure!(ar.len() >= 8 && &ar[..8] == AR_MAGIC, "invalid ar magic");
    let (mut pos, mut sym_idx, mut long) = (8usize, None, &[][..]);
    let (mut members, mut expected) = (Vec::new(), BTreeSet::new());
    while pos < ar.len() {
        let hoff = pos;
        let hdr = ar.get(pos..pos + AR_HDR).ok_or("truncated ar hdr")?;
        ensure!(&hdr[58..60] == b"`\n", "corrupt ar hdr");
        let rname = utf8(&hdr[..16], "bad ar name")?.trim_end_matches(' ');
        let size: usize = utf8(&hdr[48..58], "bad ar size")?
            .trim()
            .parse()
            .map_err(|_| "bad ar size")?;
        pos += AR_HDR;
        let pay = ar
            .get(pos..pos.saturating_add(size))
            .ok_or("truncated ar payload")?;
        pos += size + (size % 2);
        ensure!(
            size % 2 == 0 || ar.get(pos - 1) == Some(&b'\n'),
            "missing odd pad"
        );
        if rname == "/" {
            ensure!(
                sym_idx.is_none() && hoff == 8 && pay.len() >= 4,
                "bad GNU `/` symtab"
            );
            let n = be_u32(pay);
            let tend = n
                .checked_mul(4)
                .and_then(|v| v.checked_add(4))
                .ok_or("symtab overflow")?;
            ensure!(pay.len() >= tend, "truncated `/` offsets");
            let (mut cur, mut ents) = (tend, BTreeSet::new());
            for i in 0..n {
                let (sym, adv) = rd_str(pay.get(cur..).ok_or("bad `/`")?, 0, "bad `/` sym")?;
                ensure!(
                    ents.insert((be_u32(&pay[4 + i * 4..]), sym.to_owned())),
                    "dup `/` sym"
                );
                cur += adv;
            }
            sym_idx = Some(ents);
            continue;
        }
        if rname == "//" {
            long = pay;
            continue;
        }
        let name = match rname.strip_prefix('/') {
            Some(o) if !o.is_empty() && o.bytes().all(|b| b.is_ascii_digit()) => {
                let off: usize = o.parse().map_err(|_| "bad long off")?;
                rd_str(long.get(off..).ok_or("long OOB")?, b'\n', "bad longname")?.0
            }
            _ => rname,
        }
        .trim_end_matches('/')
        .to_owned();
        let syms = extract_elf64_global_symbols(pay)?;
        expected.extend(syms.iter().map(|s| (hoff, s.clone())));
        members.push(VerifiedArMember {
            name,
            header_offset: hoff,
            elf_sha256: sha256_hex(pay),
            global_symbols: syms,
        });
    }
    ensure!(sym_idx == Some(expected), "GNU `/` symtab mismatch");
    Ok(VerifiedArchiveSummary {
        members,
        archive_sha256: sha256_hex(ar),
    })
}

/// Verifies an archive against its emitted `<name>_manifest.json` SHA-256 digests.
pub fn verify_archive_against_manifest(
    ar: &[u8],
    manifest: &str,
) -> Result<VerifiedArchiveSummary, String> {
    let sum = verify_unix_ar_archive(ar)?;
    ensure!(
        manifest.contains(&format!("\"archive_sha256\":\"{}\"", sum.archive_sha256)),
        "archive SHA-256 tamper"
    );
    for m in &sum.members {
        ensure!(
            manifest.contains(&format!("\"elf_sha256\":\"{}\"", m.elf_sha256)),
            format!("member `{}` SHA-256 tamper", m.name)
        );
    }
    Ok(sum)
}
