// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

use zero::tv::is_compiled_from::{
    append_elf64_icf_note, append_wasm_icf_section, extract_elf64_icf_note,
    extract_wasm_icf_section, sha256_bytes, strip_elf64_icf_note, strip_wasm_icf_section,
    verify_binary_against_cert, IcfTarget, IsCompiledFromCert, VerifiedZ3Witness,
    ELF64_CLASS_64, ELF64_DATA_LSB, ELF64_ICF_NOTE_LEN, ELF64_ICF_NOTE_NAME,
    ELF64_ICF_NOTE_NAME_PADDED, ELF64_ICF_NOTE_TYPE, ELF64_ICF_TOTAL_LEN,
    ELF64_ICF_TRAILER_MAGIC, ELF64_MAGIC, ELF64_MIN_HDR_LEN, ICF_CERT_LEN, ICF_MAGIC,
    WASM_ICF_SECTION_NAME, WASM_MAGIC,
};

fn hex32(digest: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for byte in digest {
        use core::fmt::Write;
        let _ = write!(&mut s, "{byte:02x}");
    }
    s
}

/// Minimal valid Wasm32 v1 module exporting `() -> i32` returning `42`.
fn sample_wasm_module() -> Vec<u8> {
    vec![
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + version 1
        0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f,       // type section: () -> i32
        0x03, 0x02, 0x01, 0x00,                         // func section: [type 0]
        0x07, 0x05, 0x01, 0x01, b'f', 0x00, 0x00,       // export section: "f" -> func 0
        0x0a, 0x06, 0x01, 0x04, 0x00, 0x41, 0x2a, 0x0b, // code section: i32.const 42; end
    ]
}

/// Minimal valid ELF64 LE x86_64 header + synthetic `.text` bytes.
fn sample_elf64_binary() -> Vec<u8> {
    let mut elf = vec![0u8; ELF64_MIN_HDR_LEN];
    elf[0..4].copy_from_slice(&ELF64_MAGIC);
    elf[4] = ELF64_CLASS_64;
    elf[5] = ELF64_DATA_LSB;
    elf[6] = 1; // EV_CURRENT
    elf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    elf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
    elf[20..24].copy_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
    elf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    elf.extend_from_slice(&[0xb8, 0x2a, 0x00, 0x00, 0x00, 0xc3]); // mov eax, 42; ret
    elf
}

fn sample_cert(target: IcfTarget, source: &[u8], binary: &[u8], smt2: &[u8]) -> IsCompiledFromCert {
    IsCompiledFromCert::from_artifacts(target, source, binary, smt2, true)
        .expect("valid cert must seal")
}

#[test]
fn test_sha256_nist_vectors() {
    assert_eq!(
        hex32(&sha256_bytes(b"")),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        hex32(&sha256_bytes(b"abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        hex32(&sha256_bytes(
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
        )),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    assert_ne!(sha256_bytes(b"abc"), sha256_bytes(b"abd"));
}

#[test]
fn test_roundtrip_all_six_targets() {
    let source = b"pub fn answer() -> i32 { 42 }";
    let binary = sample_wasm_module();
    let smt2 = b"(set-logic QF_BV)(assert false)(check-sat)";

    assert_eq!(IcfTarget::ALL.len(), 6);
    for (idx, &target) in IcfTarget::ALL.iter().enumerate() {
        assert_eq!(target.to_u8(), (idx + 1) as u8);
        assert_eq!(IcfTarget::from_u8(target.to_u8()), Some(target));

        let cert = sample_cert(target, source, &binary, smt2);
        assert_eq!(cert.magic, ICF_MAGIC);
        assert_eq!(cert.target, target);
        assert_eq!(cert.smt2_bytes, smt2.len() as u32);
        assert!(cert.z3_unsat);

        let wire = cert.encode();
        assert_eq!(wire.len(), ICF_CERT_LEN);
        let decoded = IsCompiledFromCert::decode(&wire).expect("round-trip decode must succeed");
        assert_eq!(decoded, cert);
        verify_binary_against_cert(source, &binary, &decoded)
            .expect("verify must pass for matching artifacts");
    }

    assert_eq!(IcfTarget::from_u8(0), None);
    assert_eq!(IcfTarget::from_u8(7), None);

    let c1 = sample_cert(IcfTarget::X86_64Avx2, source, &binary, smt2);
    let c2 = sample_cert(IcfTarget::Wasm32Simd128, source, &binary, smt2);
    assert_ne!(c1.cert_sha256, c2.cert_sha256);
    assert_ne!(c1.encode(), c2.encode());
}

#[test]
fn test_wasm32_custom_section_bundle_extract_and_verify() {
    let source = b"pub fn f() -> i32 { 42 }";
    let wasm = sample_wasm_module();
    assert_eq!(&wasm[..WASM_MAGIC.len()], &WASM_MAGIC);
    let smt2 = b"(set-logic QF_BV)(declare-const r (_ BitVec 32))(assert (not (= r r)))(check-sat)";
    let cert = sample_cert(IcfTarget::Wasm32Simd128, source, &wasm, smt2);

    let bundled = append_wasm_icf_section(&wasm, &cert).expect("bundling must succeed");
    assert_ne!(bundled, wasm);

    // Check exact wire framing of appended custom section:
    // id(0) + uleb128(155 = 0x9b, 0x01) + uleb128(8) + "zero.icf" + 146 B cert = 158 B
    let section = &bundled[wasm.len()..];
    assert_eq!(section.len(), 158);
    assert_eq!(section[0], 0x00);
    assert_eq!(&section[1..3], &[0x9b, 0x01]);
    assert_eq!(section[3] as usize, WASM_ICF_SECTION_NAME.len());
    assert_eq!(
        &section[4..4 + WASM_ICF_SECTION_NAME.len()],
        WASM_ICF_SECTION_NAME.as_bytes()
    );
    assert_eq!(
        &section[4 + WASM_ICF_SECTION_NAME.len()..],
        cert.encode().as_slice()
    );

    let extracted = extract_wasm_icf_section(&bundled).expect("extraction must succeed");
    assert_eq!(extracted, cert);

    let stripped = strip_wasm_icf_section(&bundled).expect("stripping must succeed");
    assert_eq!(stripped, wasm);
    verify_binary_against_cert(source, &stripped, &extracted)
        .expect("end-to-end verification must pass on unbundled bytes");

    // Duplicate section append and missing section extract must fail closed.
    assert!(append_wasm_icf_section(&bundled, &cert).is_err());
    assert!(extract_wasm_icf_section(&wasm).is_err());
    assert!(strip_wasm_icf_section(&wasm).is_err());
}

#[test]
fn test_wasm32_rejects_malformed_and_duplicate_sections() {
    let source = b"fn g() -> i32 { 7 }";
    let wasm = sample_wasm_module();
    let smt2 = b"(set-logic QF_BV)(assert false)(check-sat)";
    let cert = sample_cert(IcfTarget::Wasm32Simd128, source, &wasm, smt2);

    // Bad magic and truncated header.
    assert!(append_wasm_icf_section(b"\x00asm", &cert).is_err());
    let mut bad_magic = wasm.clone();
    bad_magic[0] ^= 0x01;
    assert!(append_wasm_icf_section(&bad_magic, &cert).is_err());
    assert!(extract_wasm_icf_section(&bad_magic).is_err());

    // Truncated section payload.
    let mut truncated = wasm.clone();
    truncated.pop();
    assert!(append_wasm_icf_section(&truncated, &cert).is_err());
    assert!(extract_wasm_icf_section(&truncated).is_err());

    // Manually duplicate the appended custom section to test anti-smuggling.
    let bundled = append_wasm_icf_section(&wasm, &cert).expect("bundle ok");
    let raw_section = &bundled[wasm.len()..];
    let mut smuggled = bundled.clone();
    smuggled.extend_from_slice(raw_section);
    assert!(extract_wasm_icf_section(&smuggled).is_err());
    assert!(strip_wasm_icf_section(&smuggled).is_err());
}

#[test]
fn test_counterfactual_tamper_knockouts() {
    let source = b"pub fn kernel(x: i32) -> i32 { x + 1 }";
    let binary = sample_wasm_module();
    let smt2 = b"(set-logic QF_BV)(assert (distinct #x00 #x00))(check-sat)";
    let cert = sample_cert(IcfTarget::Wasm32Simd128, source, &binary, smt2);
    let wire = cert.encode();

    // Baseline passes.
    assert!(verify_binary_against_cert(source, &binary, &cert).is_ok());
    assert!(IsCompiledFromCert::decode(&wire).is_ok());

    // 1. Flip 1 bit in source -> must fail closed and diverge from clean hash.
    let mut bad_source = source.to_vec();
    bad_source[0] ^= 0x01;
    assert_ne!(sha256_bytes(&bad_source), cert.source_sha256);
    assert!(verify_binary_against_cert(&bad_source, &binary, &cert).is_err());

    // 2. Flip 1 bit in binary -> must fail closed and diverge from clean hash.
    let mut bad_binary = binary.clone();
    let last = bad_binary.len() - 1;
    bad_binary[last] ^= 0x01;
    assert_ne!(sha256_bytes(&bad_binary), cert.binary_sha256);
    assert!(verify_binary_against_cert(source, &bad_binary, &cert).is_err());

    // 3. Flip 1 bit in every single byte position of the 146-byte encoded cert.
    let mut pos = 0usize;
    while pos < wire.len() {
        let mut tampered = wire.clone();
        tampered[pos] ^= 0x01;
        assert_ne!(tampered, wire);
        assert!(
            IsCompiledFromCert::decode(&tampered).is_err(),
            "decode must reject 1-bit tamper at byte offset {pos}"
        );
        pos += 1;
    }

    // 4. Direct struct tamper: z3_unsat = false and smt2_bytes = 0 (even if re-hashed).
    let mut not_unsat = cert;
    not_unsat.z3_unsat = false;
    assert_ne!(not_unsat.z3_unsat, cert.z3_unsat);
    assert!(verify_binary_against_cert(source, &binary, &not_unsat).is_err());
    not_unsat.cert_sha256 = not_unsat.compute_cert_sha256();
    assert!(IsCompiledFromCert::decode(&not_unsat.encode()).is_err());
    assert!(verify_binary_against_cert(source, &binary, &not_unsat).is_err());
    assert!(append_wasm_icf_section(&binary, &not_unsat).is_err());

    let mut zero_smt2 = cert;
    zero_smt2.smt2_bytes = 0;
    assert_ne!(zero_smt2.smt2_bytes, cert.smt2_bytes);
    assert!(verify_binary_against_cert(source, &binary, &zero_smt2).is_err());
    zero_smt2.cert_sha256 = zero_smt2.compute_cert_sha256();
    assert!(IsCompiledFromCert::decode(&zero_smt2.encode()).is_err());
    assert!(verify_binary_against_cert(source, &binary, &zero_smt2).is_err());
    assert!(append_wasm_icf_section(&binary, &zero_smt2).is_err());

    // 5. Constructor rejects invalid inputs fail-closed.
    assert!(IsCompiledFromCert::from_artifacts(
        IcfTarget::Wasm32Simd128,
        source,
        &binary,
        b"",
        true
    )
    .is_err());
    assert!(IsCompiledFromCert::from_artifacts(
        IcfTarget::Wasm32Simd128,
        source,
        &binary,
        smt2,
        false
    )
    .is_err());

    // 6. Bundled wasm tamper inside cert payload fails extraction.
    let mut bundled = append_wasm_icf_section(&binary, &cert).expect("bundle ok");
    let end = bundled.len() - 1;
    bundled[end] ^= 0x01;
    assert!(extract_wasm_icf_section(&bundled).is_err());

    // 7. Wrong length / bad magic / invalid target / invalid reserved bytes.
    assert!(IsCompiledFromCert::decode(&wire[..wire.len() - 1]).is_err());
    let mut bad_cert_magic = cert;
    bad_cert_magic.magic = *b"BADMAGIC";
    bad_cert_magic.cert_sha256 = bad_cert_magic.compute_cert_sha256();
    assert!(IsCompiledFromCert::decode(&bad_cert_magic.encode()).is_err());
    assert!(verify_binary_against_cert(source, &binary, &bad_cert_magic).is_err());
}

#[test]
fn test_elf64_note_bundle_extract_strip_and_tamper() {
    let source = b"pub fn kernel() -> i32 { 42 }";
    let elf = sample_elf64_binary();
    let smt2 = b"(set-logic QF_BV)(declare-const x (_ BitVec 32))(assert (not (= x x)))(check-sat)";
    let witness = VerifiedZ3Witness::from_live_verdict(smt2, true)
        .expect("valid SMT2 unsat witness must construct");
    let cert = IsCompiledFromCert::seal_with_witness(IcfTarget::X86_64Avx2, source, &elf, &witness)
        .expect("seal_with_witness must succeed");

    let bundled = append_elf64_icf_note(&elf, &cert).expect("ELF64 bundling must succeed");
    assert_eq!(bundled.len(), elf.len() + ELF64_ICF_TOTAL_LEN);
    assert_eq!(&bundled[..elf.len()], elf.as_slice());

    // Check exact 4-byte-aligned Nhdr + name + desc + trailer framing.
    let note = &bundled[elf.len()..elf.len() + ELF64_ICF_NOTE_LEN];
    assert_eq!(
        u32::from_le_bytes([note[0], note[1], note[2], note[3]]) as usize,
        ELF64_ICF_NOTE_NAME.len()
    );
    assert_eq!(
        u32::from_le_bytes([note[4], note[5], note[6], note[7]]) as usize,
        ICF_CERT_LEN
    );
    assert_eq!(
        u32::from_le_bytes([note[8], note[9], note[10], note[11]]),
        ELF64_ICF_NOTE_TYPE
    );
    assert_eq!(&note[12..28], &ELF64_ICF_NOTE_NAME_PADDED);
    assert_eq!(&note[28..28 + ICF_CERT_LEN], cert.encode().as_slice());
    assert_eq!(&note[28 + ICF_CERT_LEN..], &[0u8; 2]);

    let trailer = &bundled[elf.len() + ELF64_ICF_NOTE_LEN..];
    assert_eq!(&trailer[0..4], &ELF64_ICF_TRAILER_MAGIC);
    assert_eq!(
        u32::from_le_bytes([trailer[4], trailer[5], trailer[6], trailer[7]]) as usize,
        ELF64_ICF_NOTE_LEN
    );

    let extracted = extract_elf64_icf_note(&bundled).expect("ELF64 extract must succeed");
    assert_eq!(extracted, cert);

    let stripped = strip_elf64_icf_note(&bundled).expect("ELF64 strip must succeed");
    assert_eq!(stripped, elf);
    verify_binary_against_cert(source, &stripped, &extracted)
        .expect("end-to-end ELF64 verification must pass");

    // Duplicate note append and manual concatenation must fail closed.
    assert!(append_elf64_icf_note(&bundled, &cert).is_err());
    let mut smuggled = bundled.clone();
    smuggled.extend_from_slice(&bundled[elf.len()..]);
    assert!(extract_elf64_icf_note(&smuggled).is_err());
    assert!(strip_elf64_icf_note(&smuggled).is_err());

    // Missing trailer and malformed headers must fail closed.
    assert!(extract_elf64_icf_note(&elf).is_err());
    assert!(strip_elf64_icf_note(&elf).is_err());
    assert!(append_elf64_icf_note(b"\x7fELF\x02\x01", &cert).is_err());

    let mut bad_class = elf.clone();
    bad_class[4] = 1; // ELF32
    assert!(append_elf64_icf_note(&bad_class, &cert).is_err());

    // 1-bit tamper inside ELF64 .text must fail verify_binary_against_cert.
    let mut tampered = bundled.clone();
    let text_byte = ELF64_MIN_HDR_LEN + 1;
    tampered[text_byte] ^= 0x01;
    let extracted_tampered = extract_elf64_icf_note(&tampered).expect("note itself untouched");
    let stripped_tampered = strip_elf64_icf_note(&tampered).expect("strip returns tampered text");
    assert_ne!(stripped_tampered, elf);
    assert!(verify_binary_against_cert(source, &stripped_tampered, &extracted_tampered).is_err());

    // 1-bit tamper inside alignment pad or cert desc must fail extraction.
    let mut bad_pad = bundled.clone();
    let pad_off = elf.len() + ELF64_ICF_NOTE_LEN - 1;
    bad_pad[pad_off] ^= 0x01;
    assert!(extract_elf64_icf_note(&bad_pad).is_err());
    assert!(strip_elf64_icf_note(&bad_pad).is_err());

    let mut bad_desc = bundled.clone();
    bad_desc[elf.len() + 28] ^= 0x01;
    assert!(extract_elf64_icf_note(&bad_desc).is_err());
}

#[test]
fn test_verified_z3_witness_anti_stub_knockouts() {
    let source = b"pub fn id(x: u32) -> u32 { x }";
    let elf = sample_elf64_binary();

    // Stub SMT2 without (assert ...) must fail closed.
    assert!(VerifiedZ3Witness::from_live_verdict(b"(check-sat)", true).is_err());
    assert!(IsCompiledFromCert::from_artifacts(
        IcfTarget::X86_64Avx2,
        source,
        &elf,
        b"(check-sat)",
        true
    )
    .is_err());

    // Missing (check-sat), empty, non-UTF-8, and non-unsat verdicts must fail closed.
    assert!(VerifiedZ3Witness::from_live_verdict(b"(assert false)", true).is_err());
    assert!(VerifiedZ3Witness::from_live_verdict(b"", true).is_err());
    assert!(VerifiedZ3Witness::from_live_verdict(&[0xff, 0xfe], true).is_err());
    assert!(
        VerifiedZ3Witness::from_live_verdict(b"(assert false)(check-sat)", false).is_err()
    );

    // Real (assert ...)(check-sat) with live unsat verdict succeeds and diverges on distinct SMT2.
    let w1 = VerifiedZ3Witness::from_live_verdict(
        b"(set-logic QF_BV)(assert false)(check-sat)",
        true,
    )
    .expect("real SMT2 witness must succeed");
    let w2 = VerifiedZ3Witness::from_live_verdict(
        b"(set-logic QF_BV)(assert (= #x00 #x01))(check-sat)",
        true,
    )
    .expect("distinct SMT2 witness must succeed");
    assert_ne!(w1.smt2_sha256(), w2.smt2_sha256());
    assert_ne!(w1.smt2_bytes(), w2.smt2_bytes());
    assert!(w1.verdict_unsat());

    let c1 = IsCompiledFromCert::seal_with_witness(IcfTarget::X86_64Avx2, source, &elf, &w1)
        .expect("seal c1");
    let c2 = IsCompiledFromCert::seal_with_witness(IcfTarget::X86_64Avx2, source, &elf, &w2)
        .expect("seal c2");
    assert_ne!(c1.cert_sha256, c2.cert_sha256);
    verify_binary_against_cert(source, &elf, &c1).expect("c1 verifies");
}
