// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! CLI helper and in-memory verifier for `zero verify-icf`.
//!
//! Auto-detects proof-carrying `ELF64` (`.note.zero.icf` + `ZICF` trailer),
//! `Wasm32` (`"zero.icf"` custom section), `Mach-O ARM64` (`ZICF` trailer),
//! and `Metal ZMTL` (`ZMTL0001` + `ZICF` trailer) binaries, verifies the
//! embedded `IsCompiledFromCert` and unbundled `binary_sha256` unconditionally,
//! and runs full `verify_binary_against_cert` when `--source` is provided.

use crate::tv::arm64_machine::{MACHO_CPU_TYPE_ARM64, MACHO_MAGIC_64, MACHO_MIN_HDR_LEN};
use crate::tv::is_compiled_from::{
    ELF64_MAGIC, ELF64_MIN_HDR_LEN, IcfTarget, IsCompiledFromCert, WASM_MAGIC, ct_eq_32,
    extract_elf64_icf_note, extract_macho_icf_trailer, extract_wasm_icf_section,
    extract_zmtl_icf_trailer, sha256_bytes, strip_elf64_icf_note, strip_macho_icf_trailer,
    strip_wasm_icf_section, strip_zmtl_icf_trailer, verify_binary_against_cert,
};
use crate::tv::metal_machine::{ZMTL_HEADER_LEN, ZMTL_MAGIC};

const EM_X86_64: u16 = 62;
const EM_AARCH64: u16 = 183;
const EM_BPF: u16 = 247;
const EM_SBPF: u16 = 263;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

/// Parsed options for `zero verify-icf`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyIcfOptions {
    pub binary_path: PathBuf,
    pub source_path: Option<PathBuf>,
    pub json: bool,
}

/// Container format detected from binary magic bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IcfContainer {
    Elf64,
    Wasm32,
    MachoArm64,
    MetalZmtl,
}

impl IcfContainer {
    /// Canonical lowercase ASCII container identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Elf64 => "elf64",
            Self::Wasm32 => "wasm32",
            Self::MachoArm64 => "macho-arm64",
            Self::MetalZmtl => "metal-zmtl",
        }
    }
}

/// Verified summary extracted from a bundled `ELF64`, `Wasm32`, `Mach-O ARM64`,
/// or `Metal ZMTL` artifact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IcfVerifySummary {
    pub container: IcfContainer,
    pub target: IcfTarget,
    pub smt2_bytes: u32,
    pub z3_unsat: bool,
    pub binary_sha256: [u8; 32],
    pub source_sha256: [u8; 32],
    pub source_checked: bool,
    pub cert_sha256: [u8; 32],
}

/// Canonical lowercase ASCII name for an `IcfTarget`.
pub const fn icf_target_name(target: IcfTarget) -> &'static str {
    match target {
        IcfTarget::X86_64Avx2 => "x86_64-avx2",
        IcfTarget::Aarch64Neon => "aarch64-neon",
        IcfTarget::MachoArm64 => "macho-arm64",
        IcfTarget::Wasm32Simd128 => "wasm32-simd128",
        IcfTarget::SbpfV2 => "sbpf-v2",
        IcfTarget::BareMetalNone => "bare-metal-none",
        IcfTarget::MetalAir => "metal-air",
    }
}

fn hex_sha256(digest: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

fn parse_format_value(raw: &str) -> Result<bool, String> {
    match raw {
        "json" => Ok(true),
        "text" => Ok(false),
        other => Err(format!(
            "unsupported --format value `{other}` for verify-icf (expected json or text)"
        )),
    }
}

fn set_json_mode(slot: &mut Option<bool>, next: bool) -> Result<(), String> {
    if let Some(prev) = *slot
        && prev != next
    {
        return Err("conflicting output format flags for verify-icf".to_string());
    }
    *slot = Some(next);
    Ok(())
}

fn validate_source_path(flag: &str, val: &str) -> Result<PathBuf, String> {
    if val.is_empty() || val.starts_with('-') {
        return Err(format!("{flag} requires a non-empty <source_path>"));
    }
    Ok(PathBuf::from(val))
}

fn check_container_target_bijection(
    container: IcfContainer,
    stripped: &[u8],
    target: IcfTarget,
) -> Result<(), String> {
    match container {
        IcfContainer::Wasm32 => {
            if target != IcfTarget::Wasm32Simd128 {
                return Err(format!(
                    "container/target mismatch: wasm32 container cannot carry target `{}`",
                    icf_target_name(target)
                ));
            }
            Ok(())
        }
        IcfContainer::Elf64 => {
            if stripped.len() < ELF64_MIN_HDR_LEN {
                return Err("elf64 stripped binary shorter than 64-byte header".to_string());
            }
            let e_machine = u16::from_le_bytes([stripped[18], stripped[19]]);
            let ok = match target {
                IcfTarget::X86_64Avx2 => e_machine == EM_X86_64,
                IcfTarget::Aarch64Neon => e_machine == EM_AARCH64,
                IcfTarget::SbpfV2 => e_machine == EM_SBPF || e_machine == EM_BPF,
                IcfTarget::BareMetalNone => e_machine == EM_X86_64 || e_machine == EM_AARCH64,
                IcfTarget::Wasm32Simd128 | IcfTarget::MachoArm64 | IcfTarget::MetalAir => false,
            };
            if !ok {
                return Err(format!(
                    "container/target mismatch: elf64 e_machine={e_machine} cannot carry target `{}`",
                    icf_target_name(target)
                ));
            }
            Ok(())
        }
        IcfContainer::MachoArm64 => {
            if stripped.len() < MACHO_MIN_HDR_LEN {
                return Err("macho64 stripped binary shorter than 32-byte header".to_string());
            }
            let cputype = u32::from_le_bytes([stripped[4], stripped[5], stripped[6], stripped[7]]);
            if cputype != MACHO_CPU_TYPE_ARM64 || target != IcfTarget::MachoArm64 {
                return Err(format!(
                    "container/target mismatch: macho cputype=0x{cputype:x} cannot carry target `{}`",
                    icf_target_name(target)
                ));
            }
            Ok(())
        }
        IcfContainer::MetalZmtl => {
            if stripped.len() < ZMTL_HEADER_LEN {
                return Err("metal-zmtl stripped binary shorter than 16-byte header".to_string());
            }
            if target != IcfTarget::MetalAir {
                return Err(format!(
                    "container/target mismatch: metal-zmtl container cannot carry target `{}`",
                    icf_target_name(target)
                ));
            }
            Ok(())
        }
    }
}

/// Parse arguments after `verify-icf`:
/// `<binary_path> [--source <source_path>] [--json | --format json|text]`.
///
/// Fails closed on missing binary path, empty values, duplicate or conflicting
/// flags, missing flag arguments, extra positional arguments, or unknown flags.
pub fn parse_verify_icf_args(args: &[String]) -> Result<VerifyIcfOptions, String> {
    let mut binary_path: Option<PathBuf> = None;
    let mut source_path: Option<PathBuf> = None;
    let mut json_mode: Option<bool> = None;

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--source" {
            if source_path.is_some() {
                return Err("duplicate --source flag for verify-icf".to_string());
            }
            let val = args
                .get(i + 1)
                .ok_or_else(|| "--source requires a non-empty <source_path>".to_string())?;
            source_path = Some(validate_source_path("--source", val)?);
            i += 2;
        } else if let Some(val) = arg.strip_prefix("--source=") {
            if source_path.is_some() {
                return Err("duplicate --source flag for verify-icf".to_string());
            }
            source_path = Some(validate_source_path("--source=", val)?);
            i += 1;
        } else if arg == "--json" {
            set_json_mode(&mut json_mode, true)?;
            i += 1;
        } else if arg == "--format" {
            let val = args
                .get(i + 1)
                .ok_or_else(|| "--format requires json|text".to_string())?;
            set_json_mode(&mut json_mode, parse_format_value(val)?)?;
            i += 2;
        } else if let Some(val) = arg.strip_prefix("--format=") {
            set_json_mode(&mut json_mode, parse_format_value(val)?)?;
            i += 1;
        } else if arg.starts_with('-') {
            return Err(format!("unknown flag `{arg}` for verify-icf"));
        } else if arg.is_empty() {
            return Err("verify-icf <binary_path> must not be empty".to_string());
        } else if binary_path.is_none() {
            binary_path = Some(PathBuf::from(arg));
            i += 1;
        } else {
            return Err(format!(
                "unexpected extra positional argument `{arg}` for verify-icf"
            ));
        }
    }

    let binary_path =
        binary_path.ok_or_else(|| "verify-icf requires <binary_path>".to_string())?;

    Ok(VerifyIcfOptions {
        binary_path,
        source_path,
        json: json_mode.unwrap_or(false),
    })
}

fn detect_container(bytes: &[u8]) -> Result<IcfContainer, String> {
    if bytes.len() >= ELF64_MAGIC.len() && bytes[..ELF64_MAGIC.len()] == ELF64_MAGIC {
        return Ok(IcfContainer::Elf64);
    }
    if bytes.len() >= WASM_MAGIC.len() && bytes[..WASM_MAGIC.len()] == WASM_MAGIC {
        return Ok(IcfContainer::Wasm32);
    }
    if bytes.len() >= MACHO_MAGIC_64.len() && bytes[..MACHO_MAGIC_64.len()] == MACHO_MAGIC_64 {
        return Ok(IcfContainer::MachoArm64);
    }
    if bytes.len() >= ZMTL_MAGIC.len() && bytes[..ZMTL_MAGIC.len()] == ZMTL_MAGIC {
        return Ok(IcfContainer::MetalZmtl);
    }
    Err("unsupported binary container format (expected ELF64, Wasm32, Mach-O ARM64, or Metal ZMTL)".to_string())
}

/// Single-source-of-truth in-memory verifier for bundled `ELF64`, `Wasm32`,
/// `Mach-O ARM64`, and `Metal ZMTL` artifacts returning both the summary and
/// the validated [`IsCompiledFromCert`].
///
/// Always extracts and validates the certificate, checks
/// `sha256_bytes(&stripped) == cert.binary_sha256`, and enforces exact
/// container-to-target bijection. When `source_bytes` is `Some`, additionally
/// enforces `verify_binary_against_cert`.
pub fn verify_icf_bytes_with_cert(
    binary_bytes: &[u8],
    source_bytes: Option<&[u8]>,
) -> Result<(IcfVerifySummary, IsCompiledFromCert), String> {
    let container = detect_container(binary_bytes)?;
    let (cert, stripped) = match container {
        IcfContainer::Elf64 => (
            extract_elf64_icf_note(binary_bytes)?,
            strip_elf64_icf_note(binary_bytes)?,
        ),
        IcfContainer::Wasm32 => (
            extract_wasm_icf_section(binary_bytes)?,
            strip_wasm_icf_section(binary_bytes)?,
        ),
        IcfContainer::MachoArm64 => (
            extract_macho_icf_trailer(binary_bytes)?,
            strip_macho_icf_trailer(binary_bytes)?,
        ),
        IcfContainer::MetalZmtl => (
            extract_zmtl_icf_trailer(binary_bytes)?,
            strip_zmtl_icf_trailer(binary_bytes)?,
        ),
    };

    let actual_binary_sha256 = sha256_bytes(&stripped);
    if !ct_eq_32(&actual_binary_sha256, &cert.binary_sha256) {
        return Err("binary_sha256 mismatch".to_string());
    }

    check_container_target_bijection(container, &stripped, cert.target)?;

    let source_checked = match source_bytes {
        Some(src) => {
            verify_binary_against_cert(src, &stripped, &cert)?;
            true
        }
        None => false,
    };

    let summary = IcfVerifySummary {
        container,
        target: cert.target,
        smt2_bytes: cert.smt2_bytes,
        z3_unsat: cert.z3_unsat,
        binary_sha256: cert.binary_sha256,
        source_sha256: cert.source_sha256,
        source_checked,
        cert_sha256: cert.cert_sha256,
    };
    Ok((summary, cert))
}

/// Pure in-memory verifier for bundled `ELF64`, `Wasm32`, `Mach-O ARM64`, and
/// `Metal ZMTL` artifacts.
///
/// Delegates directly to [`verify_icf_bytes_with_cert`].
pub fn verify_icf_bytes(
    binary_bytes: &[u8],
    source_bytes: Option<&[u8]>,
) -> Result<IcfVerifySummary, String> {
    verify_icf_bytes_with_cert(binary_bytes, source_bytes).map(|(summary, _)| summary)
}

/// Render a 100% 7-bit ASCII verification report in `text` or `json` format.
pub fn format_icf_report(summary: &IcfVerifySummary, json: bool) -> String {
    let container = summary.container.as_str();
    let target = icf_target_name(summary.target);
    let smt2_bytes = summary.smt2_bytes;
    let z3_unsat = summary.z3_unsat;
    let source_checked = summary.source_checked;
    let binary_sha256 = hex_sha256(&summary.binary_sha256);
    let source_sha256 = hex_sha256(&summary.source_sha256);
    let cert_sha256 = hex_sha256(&summary.cert_sha256);

    if json {
        format!(
            "{{\"status\":\"PASS\",\"container\":\"{container}\",\"target\":\"{target}\",\"smt2_bytes\":{smt2_bytes},\"z3_unsat\":{z3_unsat},\"binary_sha256\":\"{binary_sha256}\",\"source_sha256\":\"{source_sha256}\",\"source_checked\":{source_checked},\"cert_sha256\":\"{cert_sha256}\"}}"
        )
    } else {
        format!(
            "[ZERO-VERIFY-ICF] status=PASS container={container} target={target} smt2_bytes={smt2_bytes} z3_unsat={z3_unsat} binary_sha256={binary_sha256} source_sha256={source_sha256} source_checked={source_checked} cert_sha256={cert_sha256}"
        )
    }
}

/// Execute `zero verify-icf` against files on disk and return the formatted report.
pub fn run_verify_icf(opts: &VerifyIcfOptions) -> Result<String, String> {
    let binary_bytes = fs::read(&opts.binary_path).map_err(|e| {
        format!(
            "failed to read binary `{}`: {e}",
            opts.binary_path.display()
        )
    })?;
    let source_bytes = match &opts.source_path {
        Some(path) => Some(
            fs::read(path)
                .map_err(|e| format!("failed to read source `{}`: {e}", path.display()))?,
        ),
        None => None,
    };
    let summary = verify_icf_bytes(&binary_bytes, source_bytes.as_deref())?;
    Ok(format_icf_report(&summary, opts.json))
}
