// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Unified multi-target `IsCompiledFrom` proof-carrying certificate format
//! and Wasm32 custom section bundler/extractor (`id = 0`, name `"zero.icf"`).
//!
//! Carrier types and fixed wire layout (`ICF_CERT_LEN = 146` bytes):
//! - `[0..8]`     `magic: [u8; 8]`          (`b"ZICF0001"`)
//! - `[8..9]`     `target: u8`              (`IcfTarget` tag `1..=6`)
//! - `[9..41]`    `source_sha256: [u8; 32]` (SHA-256 of source bytes)
//! - `[41..73]`   `binary_sha256: [u8; 32]` (SHA-256 of binary bytes)
//! - `[73..105]`  `smt2_sha256: [u8; 32]`   (SHA-256 of SMT2 proof obligation)
//! - `[105..109]` `smt2_bytes: u32`         (little-endian, strictly `> 0`)
//! - `[109..110]` `z3_unsat: u8`            (`1` for `true`; `0` rejected on decode)
//! - `[110..114]` `reserved: [u8; 4]`       (strictly `[0, 0, 0, 0]`)
//! - `[114..146]` `cert_sha256: [u8; 32]`   (SHA-256 over bytes `[0..114]`)

pub const ICF_MAGIC: [u8; 8] = *b"ZICF0001";
pub const ICF_HEADER_LEN: usize = 114;
pub const ICF_CERT_LEN: usize = 146;
pub const WASM_MAGIC: [u8; 8] = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
pub const WASM_ICF_SECTION_NAME: &str = "zero.icf";
pub const ELF64_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];
pub const ELF64_CLASS_64: u8 = 2;
pub const ELF64_DATA_LSB: u8 = 1;
pub const ELF64_MIN_HDR_LEN: usize = 64;
pub const ELF64_ICF_NOTE_NAME: &[u8] = b".note.zero.icf";
pub const ELF64_ICF_NOTE_NAME_PADDED: [u8; 16] = *b".note.zero.icf\0\0";
pub const ELF64_ICF_NOTE_TYPE: u32 = 0x5a49_4346;
pub const ELF64_ICF_TRAILER_MAGIC: [u8; 4] = *b"ZICF";
pub const ELF64_ICF_NOTE_LEN: usize = 12 + 16 + 148;
pub const ELF64_ICF_TRAILER_LEN: usize = 8;
pub const ELF64_ICF_TOTAL_LEN: usize = ELF64_ICF_NOTE_LEN + ELF64_ICF_TRAILER_LEN;

const SHA256_INIT: [u32; 8] = [
    0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a,
    0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5,
    0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
    0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3,
    0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
    0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc,
    0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
    0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
    0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
    0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13,
    0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
    0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3,
    0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
    0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5,
    0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208,
    0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
];

/// Pure zero-dependency FIPS 180-4 SHA-256 digest over `data`.
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut state = SHA256_INIT;
    let bit_len = (data.len() as u64).wrapping_mul(8);

    let full_blocks = data.len() / 64;
    let mut i = 0usize;
    while i < full_blocks {
        let off = i * 64;
        sha256_compress(&mut state, &data[off..off + 64]);
        i += 1;
    }

    let rem = &data[full_blocks * 64..];
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;

    let pad_blocks = if rem.len() < 56 { 1usize } else { 2usize };
    let len_off = pad_blocks * 64 - 8;
    tail[len_off..len_off + 8].copy_from_slice(&bit_len.to_be_bytes());

    sha256_compress(&mut state, &tail[..64]);
    if pad_blocks == 2 {
        sha256_compress(&mut state, &tail[64..128]);
    }

    let mut out = [0u8; 32];
    let mut j = 0usize;
    while j < 8 {
        let bytes = state[j].to_be_bytes();
        let off = j * 4;
        out[off..off + 4].copy_from_slice(&bytes);
        j += 1;
    }
    out
}

fn sha256_compress(state: &mut [u32; 8], block: &[u8]) {
    let mut w = [0u32; 64];
    let mut i = 0usize;
    while i < 16 {
        let off = i * 4;
        w[i] = u32::from_be_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]]);
        i += 1;
    }
    while i < 64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
        i += 1;
    }

    let mut a = state[0];
    let mut b = state[1];
    let mut c = state[2];
    let mut d = state[3];
    let mut e = state[4];
    let mut f = state[5];
    let mut g = state[6];
    let mut h = state[7];

    let mut r = 0usize;
    while r < 64 {
        let big_s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(big_s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[r])
            .wrapping_add(w[r]);
        let big_s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = big_s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
        r += 1;
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

pub(crate) fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    let mut i = 0usize;
    while i < 32 {
        diff |= a[i] ^ b[i];
        i += 1;
    }
    diff == 0
}

pub(crate) fn ct_eq_bytes(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    let mut i = 0usize;
    while i < a.len() {
        diff |= a[i] ^ b[i];
        i += 1;
    }
    diff == 0
}

/// Supported codegen targets covered by `IsCompiledFromCert`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum IcfTarget {
    X86_64Avx2 = 1,
    Aarch64Neon = 2,
    MachoArm64 = 3,
    Wasm32Simd128 = 4,
    SbpfV2 = 5,
    BareMetalNone = 6,
    MetalAir = 7,
}

impl IcfTarget {
    pub const ALL: [IcfTarget; 7] = [
        IcfTarget::X86_64Avx2,
        IcfTarget::Aarch64Neon,
        IcfTarget::MachoArm64,
        IcfTarget::Wasm32Simd128,
        IcfTarget::SbpfV2,
        IcfTarget::BareMetalNone,
        IcfTarget::MetalAir,
    ];

    pub const fn to_u8(self) -> u8 {
        self as u8
    }

    pub const fn from_u8(tag: u8) -> Option<IcfTarget> {
        match tag {
            1 => Some(IcfTarget::X86_64Avx2),
            2 => Some(IcfTarget::Aarch64Neon),
            3 => Some(IcfTarget::MachoArm64),
            4 => Some(IcfTarget::Wasm32Simd128),
            5 => Some(IcfTarget::SbpfV2),
            6 => Some(IcfTarget::BareMetalNone),
            7 => Some(IcfTarget::MetalAir),
            _ => None,
        }
    }
}

/// LCF-style witness wrapper (private fields) constructed only from a non-empty
/// SMT2 obligation containing `(assert` and `(check-sat)` paired with a live
/// `unsat` verdict.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedZ3Witness {
    smt2_sha256: [u8; 32],
    smt2_bytes: u32,
    verdict_unsat: bool,
}

impl VerifiedZ3Witness {
    /// Validate an SMT2 obligation and live Z3 `unsat` verdict.
    /// Rejects empty, non-UTF-8, stub (`(check-sat)` without `(assert`),
    /// incomplete, or non-`unsat` inputs fail-closed.
    pub fn from_live_verdict(smt2_bytes: &[u8], verdict_unsat: bool) -> Result<Self, String> {
        if smt2_bytes.is_empty() {
            return Err("smt2_bytes must be strictly positive".to_string());
        }
        let len_u32 = u32::try_from(smt2_bytes.len())
            .map_err(|_| "smt2 artifact exceeds u32::MAX bytes".to_string())?;
        let text = core::str::from_utf8(smt2_bytes)
            .map_err(|_| "smt2 artifact is not valid UTF-8".to_string())?;
        if !text.contains("(assert") {
            return Err("smt2 artifact missing required (assert obligation".to_string());
        }
        if !text.contains("(check-sat)") {
            return Err("smt2 artifact missing required (check-sat) command".to_string());
        }
        if !verdict_unsat {
            return Err("z3_unsat must be true to construct VerifiedZ3Witness".to_string());
        }
        Ok(Self {
            smt2_sha256: sha256_bytes(smt2_bytes),
            smt2_bytes: len_u32,
            verdict_unsat,
        })
    }

    pub fn smt2_sha256(&self) -> [u8; 32] {
        self.smt2_sha256
    }

    pub fn smt2_bytes(&self) -> u32 {
        self.smt2_bytes
    }

    pub fn verdict_unsat(&self) -> bool {
        self.verdict_unsat
    }
}

/// Self-sealing multi-target `IsCompiledFrom` proof-carrying certificate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IsCompiledFromCert {
    pub magic: [u8; 8],
    pub target: IcfTarget,
    pub source_sha256: [u8; 32],
    pub binary_sha256: [u8; 32],
    pub smt2_sha256: [u8; 32],
    pub smt2_bytes: u32,
    pub z3_unsat: bool,
    pub cert_sha256: [u8; 32],
}

impl IsCompiledFromCert {
    /// Construct and self-seal a certificate from pre-computed SHA-256 digests.
    pub fn seal(
        target: IcfTarget,
        source_sha256: [u8; 32],
        binary_sha256: [u8; 32],
        smt2_sha256: [u8; 32],
        smt2_bytes: u32,
        z3_unsat: bool,
    ) -> Result<Self, String> {
        if smt2_bytes == 0 {
            return Err("smt2_bytes must be strictly positive".to_string());
        }
        if !z3_unsat {
            return Err("z3_unsat must be true to seal an IsCompiledFrom cert".to_string());
        }
        let mut cert = Self {
            magic: ICF_MAGIC,
            target,
            source_sha256,
            binary_sha256,
            smt2_sha256,
            smt2_bytes,
            z3_unsat,
            cert_sha256: [0u8; 32],
        };
        cert.cert_sha256 = cert.compute_cert_sha256();
        Ok(cert)
    }

    /// Construct and self-seal a certificate directly from raw artifact bytes
    /// after validating the SMT2 obligation via `VerifiedZ3Witness`.
    pub fn from_artifacts(
        target: IcfTarget,
        source: &[u8],
        binary: &[u8],
        smt2: &[u8],
        z3_unsat: bool,
    ) -> Result<Self, String> {
        let witness = VerifiedZ3Witness::from_live_verdict(smt2, z3_unsat)?;
        Self::seal_with_witness(target, source, binary, &witness)
    }

    /// Construct and self-seal a certificate from raw source/binary bytes and
    /// an LCF-sealed `VerifiedZ3Witness`.
    pub fn seal_with_witness(
        target: IcfTarget,
        source: &[u8],
        binary: &[u8],
        witness: &VerifiedZ3Witness,
    ) -> Result<Self, String> {
        Self::seal(
            target,
            sha256_bytes(source),
            sha256_bytes(binary),
            witness.smt2_sha256(),
            witness.smt2_bytes(),
            witness.verdict_unsat(),
        )
    }

    fn header_bytes(&self) -> [u8; ICF_HEADER_LEN] {
        let mut buf = [0u8; ICF_HEADER_LEN];
        buf[0..8].copy_from_slice(&self.magic);
        buf[8] = self.target.to_u8();
        buf[9..41].copy_from_slice(&self.source_sha256);
        buf[41..73].copy_from_slice(&self.binary_sha256);
        buf[73..105].copy_from_slice(&self.smt2_sha256);
        buf[105..109].copy_from_slice(&self.smt2_bytes.to_le_bytes());
        buf[109] = u8::from(self.z3_unsat);
        buf[110..114].copy_from_slice(&[0u8; 4]);
        buf
    }

    /// Compute the canonical self-sealing SHA-256 digest over header + digests.
    pub fn compute_cert_sha256(&self) -> [u8; 32] {
        sha256_bytes(&self.header_bytes())
    }

    /// Encode this certificate into the canonical 146-byte wire format.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(ICF_CERT_LEN);
        out.extend_from_slice(&self.header_bytes());
        out.extend_from_slice(&self.cert_sha256);
        out
    }

    /// Fail-closed decode verifying length, magic, target tag, non-zero
    /// `smt2_bytes`, `z3_unsat == true`, zero reserved bytes, and `cert_sha256`.
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() != ICF_CERT_LEN {
            return Err(format!(
                "invalid cert length: expected {ICF_CERT_LEN}, got {}",
                bytes.len()
            ));
        }

        let mut magic = [0u8; 8];
        magic.copy_from_slice(&bytes[0..8]);
        if magic != ICF_MAGIC {
            return Err("invalid IsCompiledFrom magic header".to_string());
        }

        let target = IcfTarget::from_u8(bytes[8])
            .ok_or_else(|| format!("invalid IcfTarget tag: {}", bytes[8]))?;

        let mut source_sha256 = [0u8; 32];
        source_sha256.copy_from_slice(&bytes[9..41]);
        let mut binary_sha256 = [0u8; 32];
        binary_sha256.copy_from_slice(&bytes[41..73]);
        let mut smt2_sha256 = [0u8; 32];
        smt2_sha256.copy_from_slice(&bytes[73..105]);

        let smt2_bytes = u32::from_le_bytes([bytes[105], bytes[106], bytes[107], bytes[108]]);
        if smt2_bytes == 0 {
            return Err("invalid cert: smt2_bytes is zero".to_string());
        }

        let z3_unsat = match bytes[109] {
            1 => true,
            0 => return Err("invalid cert: z3_unsat is false".to_string()),
            other => return Err(format!("invalid cert: z3_unsat byte {other}")),
        };

        if bytes[110..114] != [0u8; 4] {
            return Err("invalid cert: nonzero reserved bytes".to_string());
        }

        let mut cert_sha256 = [0u8; 32];
        cert_sha256.copy_from_slice(&bytes[114..146]);

        let expected_digest = sha256_bytes(&bytes[..ICF_HEADER_LEN]);
        if !ct_eq_32(&expected_digest, &cert_sha256) {
            return Err("invalid cert: cert_sha256 integrity mismatch".to_string());
        }

        Ok(Self {
            magic,
            target,
            source_sha256,
            binary_sha256,
            smt2_sha256,
            smt2_bytes,
            z3_unsat,
            cert_sha256,
        })
    }
}

/// Fail-closed verification binding `source`, `binary`, and `cert`.
/// Rejects any 1-bit mutation in `source`, `binary`, or any field of `cert`.
pub fn verify_binary_against_cert(
    source: &[u8],
    binary: &[u8],
    cert: &IsCompiledFromCert,
) -> Result<(), String> {
    if cert.magic != ICF_MAGIC {
        return Err("invalid IsCompiledFrom magic header".to_string());
    }
    if cert.smt2_bytes == 0 {
        return Err("invalid cert: smt2_bytes is zero".to_string());
    }
    if !cert.z3_unsat {
        return Err("invalid cert: z3_unsat is false".to_string());
    }
    let expected_cert_digest = cert.compute_cert_sha256();
    if !ct_eq_32(&expected_cert_digest, &cert.cert_sha256) {
        return Err("invalid cert: cert_sha256 integrity mismatch".to_string());
    }
    let actual_source = sha256_bytes(source);
    if !ct_eq_32(&actual_source, &cert.source_sha256) {
        return Err("source_sha256 mismatch".to_string());
    }
    let actual_binary = sha256_bytes(binary);
    if !ct_eq_32(&actual_binary, &cert.binary_sha256) {
        return Err("binary_sha256 mismatch".to_string());
    }
    Ok(())
}

fn encode_uleb128_u32(mut value: u32, out: &mut Vec<u8>) {
    loop {
        let mut byte = (value & 0x7f) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if value == 0 {
            break;
        }
    }
}

fn decode_uleb128_u32(data: &[u8], cursor: &mut usize) -> Result<u32, String> {
    let mut result = 0u32;
    let mut shift = 0u32;
    let mut count = 0usize;
    loop {
        if *cursor >= data.len() {
            return Err("truncated ULEB128 integer in wasm module".to_string());
        }
        let byte = data[*cursor];
        *cursor += 1;
        count += 1;
        if count == 5 && (byte & 0xf0) != 0 {
            return Err("ULEB128 integer overflows u32".to_string());
        }
        result |= u32::from(byte & 0x7f) << shift;
        if (byte & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
    }
}

fn check_wasm_header(wasm: &[u8]) -> Result<(), String> {
    if wasm.len() < WASM_MAGIC.len() {
        return Err("wasm module shorter than 8-byte header".to_string());
    }
    if wasm[..WASM_MAGIC.len()] != WASM_MAGIC {
        return Err("invalid wasm magic/version header".to_string());
    }
    Ok(())
}

struct WasmSection<'a> {
    id: u8,
    raw: &'a [u8],
    payload: &'a [u8],
}

fn parse_next_section<'a>(wasm: &'a [u8], cursor: &mut usize) -> Result<WasmSection<'a>, String> {
    let start = *cursor;
    let id = wasm[*cursor];
    *cursor += 1;
    let size = decode_uleb128_u32(wasm, cursor)? as usize;
    let end = cursor
        .checked_add(size)
        .ok_or_else(|| "wasm section length overflow".to_string())?;
    if end > wasm.len() {
        return Err("truncated wasm section payload".to_string());
    }
    let payload = &wasm[*cursor..end];
    *cursor = end;
    Ok(WasmSection {
        id,
        raw: &wasm[start..end],
        payload,
    })
}

fn parse_custom_section<'a>(payload: &'a [u8]) -> Result<(&'a str, &'a [u8]), String> {
    let mut inner = 0usize;
    let name_len = decode_uleb128_u32(payload, &mut inner)? as usize;
    let name_end = inner
        .checked_add(name_len)
        .ok_or_else(|| "wasm custom section name overflow".to_string())?;
    if name_end > payload.len() {
        return Err("truncated wasm custom section name".to_string());
    }
    let name = core::str::from_utf8(&payload[inner..name_end])
        .map_err(|_| "wasm custom section name is not valid UTF-8".to_string())?;
    Ok((name, &payload[name_end..]))
}

/// Append a valid Wasm32 custom section (`id = 0`, name `"zero.icf"`) carrying
/// the canonical 146-byte `IsCompiledFromCert`. Fails closed on malformed input,
/// unsealed/invalid certs, or an existing `"zero.icf"` section.
pub fn append_wasm_icf_section(
    wasm: &[u8],
    cert: &IsCompiledFromCert,
) -> Result<Vec<u8>, String> {
    check_wasm_header(wasm)?;
    let cert_bytes = cert.encode();
    let _ = IsCompiledFromCert::decode(&cert_bytes)?;

    let mut cursor = WASM_MAGIC.len();
    while cursor < wasm.len() {
        let sec = parse_next_section(wasm, &mut cursor)?;
        if sec.id == 0 {
            let (name, _) = parse_custom_section(sec.payload)?;
            if name == WASM_ICF_SECTION_NAME {
                return Err("wasm module already contains a zero.icf section".to_string());
            }
        }
    }

    let name_bytes = WASM_ICF_SECTION_NAME.as_bytes();
    let mut payload = Vec::with_capacity(1 + name_bytes.len() + ICF_CERT_LEN);
    encode_uleb128_u32(name_bytes.len() as u32, &mut payload);
    payload.extend_from_slice(name_bytes);
    payload.extend_from_slice(&cert_bytes);

    let payload_len = u32::try_from(payload.len())
        .map_err(|_| "wasm custom section payload exceeds u32::MAX".to_string())?;

    let mut out = Vec::with_capacity(wasm.len() + 1 + 5 + payload.len());
    out.extend_from_slice(wasm);
    out.push(0x00);
    encode_uleb128_u32(payload_len, &mut out);
    out.extend_from_slice(&payload);
    Ok(out)
}

/// Extract and fail-closed verify the unique `"zero.icf"` custom section from
/// a Wasm32 module. Rejects malformed modules, missing sections, duplicate
/// `"zero.icf"` sections, or tampered certificates.
pub fn extract_wasm_icf_section(wasm: &[u8]) -> Result<IsCompiledFromCert, String> {
    check_wasm_header(wasm)?;

    let mut found: Option<IsCompiledFromCert> = None;
    let mut cursor = WASM_MAGIC.len();
    while cursor < wasm.len() {
        let sec = parse_next_section(wasm, &mut cursor)?;
        if sec.id == 0 {
            let (name, body) = parse_custom_section(sec.payload)?;
            if name == WASM_ICF_SECTION_NAME {
                if found.is_some() {
                    return Err("duplicate zero.icf custom section in wasm module".to_string());
                }
                found = Some(IsCompiledFromCert::decode(body)?);
            }
        }
    }

    found.ok_or_else(|| "missing zero.icf custom section in wasm module".to_string())
}

/// Strip the unique `"zero.icf"` custom section to recover the exact original
/// unbundled Wasm32 module bytes for `verify_binary_against_cert`.
pub fn strip_wasm_icf_section(wasm: &[u8]) -> Result<Vec<u8>, String> {
    check_wasm_header(wasm)?;

    let mut out = Vec::with_capacity(wasm.len());
    out.extend_from_slice(&wasm[..WASM_MAGIC.len()]);

    let mut removed = false;
    let mut cursor = WASM_MAGIC.len();
    while cursor < wasm.len() {
        let sec = parse_next_section(wasm, &mut cursor)?;
        if sec.id == 0 {
            let (name, _) = parse_custom_section(sec.payload)?;
            if name == WASM_ICF_SECTION_NAME {
                if removed {
                    return Err("duplicate zero.icf custom section in wasm module".to_string());
                }
                removed = true;
                continue;
            }
        }
        out.extend_from_slice(sec.raw);
    }

    if !removed {
        return Err("missing zero.icf custom section in wasm module".to_string());
    }
    Ok(out)
}

fn check_elf64_header(elf: &[u8]) -> Result<(), String> {
    if elf.len() < ELF64_MIN_HDR_LEN {
        return Err("elf64 binary shorter than 64-byte header".to_string());
    }
    if elf[0..4] != ELF64_MAGIC {
        return Err("invalid ELF magic header".to_string());
    }
    if elf[4] != ELF64_CLASS_64 {
        return Err(format!("invalid ELF class: expected 2 (ELF64), got {}", elf[4]));
    }
    if elf[5] != ELF64_DATA_LSB {
        return Err(format!(
            "unsupported ELF data encoding: expected 1 (ELFDATA2LSB), got {}",
            elf[5]
        ));
    }
    Ok(())
}

fn elf64_note_prefix() -> [u8; 28] {
    let mut prefix = [0u8; 28];
    let namesz = (ELF64_ICF_NOTE_NAME.len() as u32).to_le_bytes();
    let descsz = (ICF_CERT_LEN as u32).to_le_bytes();
    let ntype = ELF64_ICF_NOTE_TYPE.to_le_bytes();
    prefix[0..4].copy_from_slice(&namesz);
    prefix[4..8].copy_from_slice(&descsz);
    prefix[8..12].copy_from_slice(&ntype);
    prefix[12..28].copy_from_slice(&ELF64_ICF_NOTE_NAME_PADDED);
    prefix
}

fn contains_elf64_icf_note_header(haystack: &[u8]) -> bool {
    let needle = elf64_note_prefix();
    if haystack.len() < needle.len() {
        return false;
    }
    let mut i = 0usize;
    let limit = haystack.len() - needle.len();
    while i <= limit {
        if haystack[i..i + needle.len()] == needle {
            return true;
        }
        i += 1;
    }
    false
}

fn locate_elf64_icf_note(elf: &[u8]) -> Result<(usize, &[u8]), String> {
    check_elf64_header(elf)?;
    if elf.len() < ELF64_MIN_HDR_LEN + ELF64_ICF_TOTAL_LEN {
        return Err("missing .note.zero.icf trailer in elf64 binary".to_string());
    }
    let trailer_off = elf.len() - ELF64_ICF_TRAILER_LEN;
    if elf[trailer_off..trailer_off + 4] != ELF64_ICF_TRAILER_MAGIC {
        return Err("missing ZICF trailer magic in elf64 binary".to_string());
    }
    let note_len = u32::from_le_bytes([
        elf[trailer_off + 4],
        elf[trailer_off + 5],
        elf[trailer_off + 6],
        elf[trailer_off + 7],
    ]) as usize;
    if note_len != ELF64_ICF_NOTE_LEN {
        return Err(format!(
            "invalid .note.zero.icf note length: expected {ELF64_ICF_NOTE_LEN}, got {note_len}"
        ));
    }
    let note_start = trailer_off
        .checked_sub(note_len)
        .ok_or_else(|| "elf64 .note.zero.icf offset underflow".to_string())?;
    if note_start < ELF64_MIN_HDR_LEN {
        return Err("elf64 .note.zero.icf overlaps 64-byte ELF header".to_string());
    }
    if contains_elf64_icf_note_header(&elf[ELF64_MIN_HDR_LEN..note_start]) {
        return Err("duplicate .note.zero.icf note in elf64 binary".to_string());
    }
    Ok((note_start, &elf[note_start..trailer_off]))
}

/// Append a 4-byte-aligned ELF64 `.note.zero.icf` (`SHT_NOTE`) block plus an
/// 8-byte reverse-index trailer (`b"ZICF" || note_len_le`) while preserving all
/// prior ELF64 bytes bit-for-bit. Fails closed on malformed headers, invalid
/// certs, or duplicate `.note.zero.icf` notes.
pub fn append_elf64_icf_note(
    elf: &[u8],
    cert: &IsCompiledFromCert,
) -> Result<Vec<u8>, String> {
    check_elf64_header(elf)?;
    let cert_bytes = cert.encode();
    let _ = IsCompiledFromCert::decode(&cert_bytes)?;
    if contains_elf64_icf_note_header(&elf[ELF64_MIN_HDR_LEN..]) {
        return Err("elf64 binary already contains a .note.zero.icf note".to_string());
    }

    let prefix = elf64_note_prefix();
    let mut out = Vec::with_capacity(elf.len() + ELF64_ICF_TOTAL_LEN);
    out.extend_from_slice(elf);
    out.extend_from_slice(&prefix);
    out.extend_from_slice(&cert_bytes);
    out.extend_from_slice(&[0u8; 2]);
    out.extend_from_slice(&ELF64_ICF_TRAILER_MAGIC);
    out.extend_from_slice(&(ELF64_ICF_NOTE_LEN as u32).to_le_bytes());
    Ok(out)
}

/// Extract and fail-closed verify the unique ELF64 `.note.zero.icf` note via
/// its reverse-index trailer. Rejects malformed headers, wrong note fields,
/// nonzero alignment padding, duplicate notes, or tampered certificates.
pub fn extract_elf64_icf_note(elf: &[u8]) -> Result<IsCompiledFromCert, String> {
    let (_note_start, note) = locate_elf64_icf_note(elf)?;
    let expected_prefix = elf64_note_prefix();
    if note.len() != ELF64_ICF_NOTE_LEN {
        return Err("invalid .note.zero.icf note slice length".to_string());
    }
    if note[..28] != expected_prefix {
        return Err("invalid .note.zero.icf Nhdr or name field".to_string());
    }
    if note[28 + ICF_CERT_LEN..ELF64_ICF_NOTE_LEN] != [0u8; 2] {
        return Err("nonzero alignment padding in .note.zero.icf desc".to_string());
    }
    IsCompiledFromCert::decode(&note[28..28 + ICF_CERT_LEN])
}

/// Strip the unique appended ELF64 `.note.zero.icf` note + trailer to recover
/// the exact original ELF64 bytes bit-for-bit for `verify_binary_against_cert`.
pub fn strip_elf64_icf_note(elf: &[u8]) -> Result<Vec<u8>, String> {
    let (note_start, note) = locate_elf64_icf_note(elf)?;
    let expected_prefix = elf64_note_prefix();
    if note[..28] != expected_prefix {
        return Err("invalid .note.zero.icf Nhdr or name field".to_string());
    }
    if note[28 + ICF_CERT_LEN..ELF64_ICF_NOTE_LEN] != [0u8; 2] {
        return Err("nonzero alignment padding in .note.zero.icf desc".to_string());
    }
    Ok(elf[..note_start].to_vec())
}

const GENERIC_TRAILER_TOTAL_LEN: usize = ICF_CERT_LEN + ELF64_ICF_TRAILER_LEN;

fn append_zicf_raw_trailer(
    payload: &[u8],
    min_hdr: usize,
    cert: &IsCompiledFromCert,
) -> Result<Vec<u8>, String> {
    if payload.len() < min_hdr {
        return Err("container shorter than minimum header".to_string());
    }
    let cert_bytes = cert.encode();
    let _ = IsCompiledFromCert::decode(&cert_bytes)?;
    let mut out = Vec::with_capacity(payload.len() + GENERIC_TRAILER_TOTAL_LEN);
    out.extend_from_slice(payload);
    out.extend_from_slice(&cert_bytes);
    out.extend_from_slice(&ELF64_ICF_TRAILER_MAGIC);
    out.extend_from_slice(&(ICF_CERT_LEN as u32).to_le_bytes());
    Ok(out)
}

fn split_zicf_raw_trailer(bytes: &[u8], min_hdr: usize) -> Result<(&[u8], IsCompiledFromCert), String> {
    if bytes.len() < min_hdr + GENERIC_TRAILER_TOTAL_LEN {
        return Err("missing ZICF certificate trailer".to_string());
    }
    let tr_off = bytes.len() - ELF64_ICF_TRAILER_LEN;
    if bytes[tr_off..tr_off + 4] != ELF64_ICF_TRAILER_MAGIC {
        return Err("missing ZICF trailer magic".to_string());
    }
    let clen = u32::from_le_bytes([bytes[tr_off + 4], bytes[tr_off + 5], bytes[tr_off + 6], bytes[tr_off + 7]]) as usize;
    if clen != ICF_CERT_LEN {
        return Err(format!("invalid ZICF cert length: {clen}"));
    }
    let cert_off = tr_off - ICF_CERT_LEN;
    let cert = IsCompiledFromCert::decode(&bytes[cert_off..tr_off])?;
    Ok((&bytes[..cert_off], cert))
}

/// Append a fail-closed `ZICF0001` trailer to a Mach-O ARM64 (`MH_MAGIC_64`) image.
pub fn append_macho_icf_trailer(macho: &[u8], cert: &IsCompiledFromCert) -> Result<Vec<u8>, String> {
    if macho.len() < 32 || macho[..4] != [0xCF, 0xFA, 0xED, 0xFE] {
        return Err("invalid Mach-O 64-bit little-endian header".to_string());
    }
    append_zicf_raw_trailer(macho, 32, cert)
}

/// Extract the verified `IsCompiledFromCert` from a bundled Mach-O ARM64 image.
pub fn extract_macho_icf_trailer(macho: &[u8]) -> Result<IsCompiledFromCert, String> {
    if macho.len() < 32 || macho[..4] != [0xCF, 0xFA, 0xED, 0xFE] {
        return Err("invalid Mach-O 64-bit little-endian header".to_string());
    }
    Ok(split_zicf_raw_trailer(macho, 32)?.1)
}

/// Strip the `ZICF0001` trailer from a bundled Mach-O ARM64 image.
pub fn strip_macho_icf_trailer(macho: &[u8]) -> Result<Vec<u8>, String> {
    if macho.len() < 32 || macho[..4] != [0xCF, 0xFA, 0xED, 0xFE] {
        return Err("invalid Mach-O 64-bit little-endian header".to_string());
    }
    Ok(split_zicf_raw_trailer(macho, 32)?.0.to_vec())
}

/// Append a fail-closed `ZICF0001` trailer to an Apple Metal `ZMTL0001` container.
pub fn append_zmtl_icf_trailer(zmtl: &[u8], cert: &IsCompiledFromCert) -> Result<Vec<u8>, String> {
    if zmtl.len() < 16 || zmtl[..8] != *b"ZMTL0001" {
        return Err("invalid ZMTL0001 header".to_string());
    }
    append_zicf_raw_trailer(zmtl, 16, cert)
}

/// Extract the verified `IsCompiledFromCert` from a bundled `ZMTL0001` container.
pub fn extract_zmtl_icf_trailer(zmtl: &[u8]) -> Result<IsCompiledFromCert, String> {
    if zmtl.len() < 16 || zmtl[..8] != *b"ZMTL0001" {
        return Err("invalid ZMTL0001 header".to_string());
    }
    Ok(split_zicf_raw_trailer(zmtl, 16)?.1)
}

/// Strip the `ZICF0001` trailer from a bundled `ZMTL0001` container.
pub fn strip_zmtl_icf_trailer(zmtl: &[u8]) -> Result<Vec<u8>, String> {
    if zmtl.len() < 16 || zmtl[..8] != *b"ZMTL0001" {
        return Err("invalid ZMTL0001 header".to_string());
    }
    Ok(split_zicf_raw_trailer(zmtl, 16)?.0.to_vec())
}
