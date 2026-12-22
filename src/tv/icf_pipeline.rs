// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! End-to-end mechanical RVSDG -> multi-target `IsCompiledFrom` certification
//! pipeline for AArch64 (`ELF64` `.note.zero.icf`) and Wasm32 (`"zero.icf"`).
//!
//! Eliminates hand-written raw SMT-LIB2 spec strings by lowering pure scalar
//! `i64` `zero::ir::Function` graphs directly into linear-size nested
//! `let`-bound canonical `QF_BV` expressions over ABI parameters `p0..p{k-1}`,
//! binding AArch64 machine words strictly to the unique ELF64 `.text` section
//! (`EM_AARCH64`), executing live Z3 byte-decoded translation validation,
//! sealing an LCF-backed `VerifiedZ3Witness` and `IsCompiledFromCert`, and
//! bundling/verifying the container fail-closed.

use std::collections::BTreeMap;

use crate::cli::icf_cli::verify_icf_bytes_with_cert;
use crate::ir::{ElemTy, Function, NodeId, Op, RegionKind};
use crate::tv::aarch64_tv::{emit_aarch64_tv_smt2, verify_aarch64_bytes_z3};
use crate::tv::formal_isa::{
    AppleMetal4Isa, Arm64NeonIsa, CertifiedIsaReceipt, FormalTargetIsa, Wasm32SimdIsa,
    X86_64Avx2Isa, certify_function_on_isa,
};
use crate::tv::is_compiled_from::{
    ELF64_CLASS_64, ELF64_DATA_LSB, ELF64_MAGIC, ELF64_MIN_HDR_LEN, IcfTarget, IsCompiledFromCert,
    VerifiedZ3Witness, append_elf64_icf_note, append_wasm_icf_section, ct_eq_32, sha256_bytes,
};
use crate::tv::wasm32_tv::{
    TvVerdict as WasmTvVerdict, decode_wasm32_body, emit_wasm32_tv_smt2, verify_wasm32_bytes_z3,
};

/// Maximum canonical ABI parameters aliasable as `p0..p7` in `aarch64_tv`.
const MAX_AARCH64_ABI_PARAMS: usize = 8;

/// ELF64 `e_machine` constant for AArch64 (`EM_AARCH64 = 183`).
const EM_AARCH64: u16 = 183;

/// Standard ELF64 Section Header size (`sizeof(Elf64_Shdr)`).
const ELF64_SHDR_LEN: usize = 64;

/// ELF64 section header types used during strict `.text` extraction.
const SHT_NULL: u32 = 0;
const SHT_PROGBITS: u32 = 1;
const SHT_STRTAB: u32 = 3;

/// Upper bound on canonical SMT-LIB2 `let`-bound spec size (linear in `|V|`).
const MAX_CANONICAL_SPEC_BYTES: usize = 65_536;

/// Receipt produced by end-to-end RVSDG certification and container bundling.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IcfPipelineReceipt {
    pub cert: IsCompiledFromCert,
    pub bundled_bytes: Vec<u8>,
    pub smt2_bytes: usize,
    pub z3_unsat: bool,
}

fn lookup_binding<'a>(
    env: &'a BTreeMap<NodeId, String>,
    id: NodeId,
    owner: NodeId,
) -> Result<&'a str, String> {
    env.get(&id)
        .map(String::as_str)
        .ok_or_else(|| format!("missing canonical SMT-LIB2 binding for operand {id} of node {owner}"))
}

fn encode_binop(
    env: &BTreeMap<NodeId, String>,
    nid: NodeId,
    smt_op: &str,
    a: NodeId,
    b: NodeId,
) -> Result<String, String> {
    let lhs = lookup_binding(env, a, nid)?;
    let rhs = lookup_binding(env, b, nid)?;
    Ok(format!("({smt_op} {lhs} {rhs})"))
}

fn encode_shift_mod64(
    env: &BTreeMap<NodeId, String>,
    nid: NodeId,
    smt_op: &str,
    a: NodeId,
    b: NodeId,
) -> Result<String, String> {
    let lhs = lookup_binding(env, a, nid)?;
    let rhs = lookup_binding(env, b, nid)?;
    Ok(format!("({smt_op} {lhs} (bvand {rhs} #x000000000000003f))"))
}

/// Mechanically lower a pure scalar `i64` `zero::ir::Function` into its exact
/// linear-size nested `let`-bound SMT-LIB2 `QF_BV` expression over ABI
/// parameters `p0..p{k-1}`.
///
/// Each RVSDG node binds a fresh `rv{i}` symbol in topological order so DAGs
/// (including deep doubling chains) serialize in `O(|V|)` bytes rather than
/// expanding exponentially.
///
/// Supported RVSDG node ops:
/// - `Op::RegionArg` (root parameters `p0..p{k-1}`, all `ElemTy::I64`)
/// - `Op::ConstInt(i64)` (emitted as 64-bit hex bitvector `#x{:016x}`)
/// - `Op::Add`, `Op::Sub`, `Op::Mul`
/// - `Op::BitAnd`, `Op::BitOr`, `Op::BitXor`
/// - `Op::Shl`, `Op::Ushr` (masked mod 64 with `#x000000000000003f`)
pub fn lower_rvsdg_to_canonical_spec(func: &Function) -> Result<String, String> {
    func.validate()
        .map_err(|err| format!("invalid RVSDG function: {err:?}"))?;

    if !func.bufs.is_empty() {
        return Err("pure scalar i64 lowering rejects buffer declarations".to_string());
    }
    if func.regions.len() != 1 {
        return Err(format!(
            "pure scalar i64 lowering requires exactly 1 root region, found {}",
            func.regions.len()
        ));
    }
    if func.return_tys.len() != 1 || func.return_tys[0] != ElemTy::I64 {
        return Err(format!(
            "pure scalar i64 lowering requires return_tys == [ElemTy::I64], found {:?}",
            func.return_tys
        ));
    }

    let root = func
        .regions
        .get(func.root_region)
        .ok_or_else(|| "missing root region in RVSDG function".to_string())?;
    if !matches!(root.kind, RegionKind::Root) {
        return Err("root region must have RegionKind::Root".to_string());
    }
    if root.results.len() != 1 {
        return Err(format!(
            "pure scalar i64 lowering requires exactly 1 root result, found {}",
            root.results.len()
        ));
    }
    if root.arguments.len() != func.params.len() {
        return Err(format!(
            "root argument count {} does not match param count {}",
            root.arguments.len(),
            func.params.len()
        ));
    }

    let mut env: BTreeMap<NodeId, String> = BTreeMap::new();
    for (idx, &arg_id) in root.arguments.iter().enumerate() {
        let param = &func.params[idx];
        if param.ty != ElemTy::I64 || param.buf.is_some() {
            return Err(format!(
                "param {idx} ({}) must be pure scalar ElemTy::I64",
                param.name
            ));
        }
        let node = func
            .nodes
            .get(arg_id)
            .ok_or_else(|| format!("missing argument node {arg_id}"))?;
        if node.ty != ElemTy::I64 {
            return Err(format!(
                "argument node {arg_id} must have ElemTy::I64, found {:?}",
                node.ty
            ));
        }
        match node.op {
            Op::RegionArg { region, index } if region == func.root_region && index == idx => {}
            _ => {
                return Err(format!(
                    "argument node {arg_id} is not RegionArg({}, {idx})",
                    func.root_region
                ));
            }
        }
        env.insert(arg_id, format!("p{idx}"));
    }

    let mut bindings: Vec<(String, String)> = Vec::with_capacity(root.nodes.len());
    for (bind_idx, &nid) in root.nodes.iter().enumerate() {
        let node = func
            .nodes
            .get(nid)
            .ok_or_else(|| format!("missing node {nid} in root region"))?;
        if node.ty != ElemTy::I64 {
            return Err(format!(
                "node {nid} must have ElemTy::I64 in pure scalar lowering, found {:?}",
                node.ty
            ));
        }
        let rhs = match node.op {
            Op::ConstInt(val) => format!("#x{:016x}", val as u64),
            Op::Add(a, b) => encode_binop(&env, nid, "bvadd", a, b)?,
            Op::Sub(a, b) => encode_binop(&env, nid, "bvsub", a, b)?,
            Op::Mul(a, b) => encode_binop(&env, nid, "bvmul", a, b)?,
            Op::BitAnd(a, b) => encode_binop(&env, nid, "bvand", a, b)?,
            Op::BitOr(a, b) => encode_binop(&env, nid, "bvor", a, b)?,
            Op::BitXor(a, b) => encode_binop(&env, nid, "bvxor", a, b)?,
            Op::Shl(a, b) => encode_shift_mod64(&env, nid, "bvshl", a, b)?,
            Op::Ushr(a, b) => encode_shift_mod64(&env, nid, "bvlshr", a, b)?,
            ref other => {
                return Err(format!(
                    "unsupported op in pure scalar i64 RVSDG lowering at node {nid}: {other:?}"
                ));
            }
        };
        let sym = format!("rv{bind_idx}");
        env.insert(nid, sym.clone());
        bindings.push((sym, rhs));
    }

    let ret_id = root.results[0];
    let ret_sym = lookup_binding(&env, ret_id, ret_id)?;
    if bindings.is_empty() {
        return Ok(ret_sym.to_owned());
    }

    let mut out = String::with_capacity(bindings.len() * 48 + ret_sym.len());
    for (sym, rhs) in &bindings {
        out.push_str("(let ((");
        out.push_str(sym);
        out.push(' ');
        out.push_str(rhs);
        out.push_str(")) ");
        if out.len() > MAX_CANONICAL_SPEC_BYTES {
            return Err(format!(
                "canonical SMT-LIB2 spec exceeds {MAX_CANONICAL_SPEC_BYTES} bytes"
            ));
        }
    }
    out.push_str(ret_sym);
    for _ in 0..bindings.len() {
        out.push(')');
    }
    if out.len() > MAX_CANONICAL_SPEC_BYTES {
        return Err(format!(
            "canonical SMT-LIB2 spec exceeds {MAX_CANONICAL_SPEC_BYTES} bytes"
        ));
    }
    Ok(out)
}

fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16, String> {
    let end = off
        .checked_add(2)
        .ok_or_else(|| "ELF64 u16 read offset overflow".to_string())?;
    let slice = bytes
        .get(off..end)
        .ok_or_else(|| format!("ELF64 truncated at offset {off}"))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, String> {
    let end = off
        .checked_add(4)
        .ok_or_else(|| "ELF64 u32 read offset overflow".to_string())?;
    let slice = bytes
        .get(off..end)
        .ok_or_else(|| format!("ELF64 truncated at offset {off}"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64_le(bytes: &[u8], off: usize) -> Result<u64, String> {
    let end = off
        .checked_add(8)
        .ok_or_else(|| "ELF64 u64 read offset overflow".to_string())?;
    let slice = bytes
        .get(off..end)
        .ok_or_else(|| format!("ELF64 truncated at offset {off}"))?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn read_shdr_fields(
    elf: &[u8],
    shoff: usize,
    shentsize: usize,
    idx: usize,
) -> Result<(u32, u32, usize, usize), String> {
    let rel = idx
        .checked_mul(shentsize)
        .ok_or_else(|| "ELF64 section header index overflow".to_string())?;
    let base = shoff
        .checked_add(rel)
        .ok_or_else(|| "ELF64 section header offset overflow".to_string())?;
    let sh_name = read_u32_le(elf, base)?;
    let sh_type = read_u32_le(elf, base + 4)?;
    let sh_offset_u64 = read_u64_le(elf, base + 24)?;
    let sh_size_u64 = read_u64_le(elf, base + 32)?;
    let sh_offset = usize::try_from(sh_offset_u64)
        .map_err(|_| "ELF64 section offset exceeds usize".to_string())?;
    let sh_size = usize::try_from(sh_size_u64)
        .map_err(|_| "ELF64 section size exceeds usize".to_string())?;
    Ok((sh_name, sh_type, sh_offset, sh_size))
}

fn read_cstr<'a>(strtab: &'a [u8], name_off: u32) -> Result<&'a str, String> {
    let start = usize::try_from(name_off)
        .map_err(|_| "ELF64 sh_name offset exceeds usize".to_string())?;
    let tail = strtab
        .get(start..)
        .ok_or_else(|| format!("ELF64 sh_name offset {start} out of .shstrtab bounds"))?;
    let nul = tail
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| "ELF64 section name in .shstrtab is not NUL-terminated".to_string())?;
    core::str::from_utf8(&tail[..nul])
        .map_err(|_| "ELF64 section name in .shstrtab is not valid UTF-8".to_string())
}

/// Strictly parse an ELF64 LE binary's header and Section Header Table to
/// return `(e_machine, text_section_bytes)`.
///
/// Fails closed on malformed headers, truncated or overflowing section tables,
/// invalid `.shstrtab`, overlapping headers, non-`SHT_PROGBITS` `.text`,
/// missing `.text`, or duplicate `.text` sections.
pub fn extract_elf64_text_and_machine(elf: &[u8]) -> Result<(u16, &[u8]), String> {
    if elf.len() < ELF64_MIN_HDR_LEN {
        return Err(format!(
            "ELF64 binary shorter than {ELF64_MIN_HDR_LEN} bytes"
        ));
    }
    if elf[0..4] != ELF64_MAGIC {
        return Err("invalid ELF64 magic header".to_string());
    }
    if elf[4] != ELF64_CLASS_64 {
        return Err(format!("expected ELFCLASS64 (2), got {}", elf[4]));
    }
    if elf[5] != ELF64_DATA_LSB {
        return Err(format!("expected ELFDATA2LSB (1), got {}", elf[5]));
    }

    let e_machine = read_u16_le(elf, 18)?;
    let e_shoff = read_u64_le(elf, 40)?;
    let e_ehsize = read_u16_le(elf, 52)?;
    let e_shentsize = read_u16_le(elf, 58)?;
    let e_shnum = read_u16_le(elf, 60)?;
    let e_shstrndx = read_u16_le(elf, 62)?;

    if usize::from(e_ehsize) < ELF64_MIN_HDR_LEN {
        return Err(format!("invalid ELF64 e_ehsize: {e_ehsize}"));
    }
    if usize::from(e_shentsize) != ELF64_SHDR_LEN {
        return Err(format!(
            "invalid ELF64 e_shentsize: expected {ELF64_SHDR_LEN}, got {e_shentsize}"
        ));
    }
    if e_shnum < 2 {
        return Err(format!("ELF64 e_shnum too small for .text/.shstrtab: {e_shnum}"));
    }
    if e_shstrndx == 0 || e_shstrndx >= e_shnum {
        return Err(format!(
            "invalid ELF64 e_shstrndx={e_shstrndx} for e_shnum={e_shnum}"
        ));
    }

    let shoff = usize::try_from(e_shoff)
        .map_err(|_| "ELF64 e_shoff exceeds usize".to_string())?;
    if shoff < ELF64_MIN_HDR_LEN {
        return Err(format!("ELF64 e_shoff={shoff} overlaps 64-byte header"));
    }
    let shentsize = usize::from(e_shentsize);
    let shnum = usize::from(e_shnum);
    let sh_table_len = shnum
        .checked_mul(shentsize)
        .ok_or_else(|| "ELF64 section header table size overflow".to_string())?;
    let sh_table_end = shoff
        .checked_add(sh_table_len)
        .ok_or_else(|| "ELF64 section header table end overflow".to_string())?;
    if sh_table_end > elf.len() {
        return Err("ELF64 section header table extends past EOF".to_string());
    }

    let (_, strtab_type, strtab_off, strtab_size) =
        read_shdr_fields(elf, shoff, shentsize, usize::from(e_shstrndx))?;
    if strtab_type != SHT_STRTAB {
        return Err(format!(
            "ELF64 .shstrtab section must be SHT_STRTAB (3), got {strtab_type}"
        ));
    }
    if strtab_off < ELF64_MIN_HDR_LEN {
        return Err("ELF64 .shstrtab overlaps 64-byte header".to_string());
    }
    let strtab_end = strtab_off
        .checked_add(strtab_size)
        .ok_or_else(|| "ELF64 .shstrtab end overflow".to_string())?;
    let shstrtab = elf
        .get(strtab_off..strtab_end)
        .ok_or_else(|| "ELF64 .shstrtab extends past EOF".to_string())?;

    let mut found_text: Option<&[u8]> = None;
    for idx in 0..shnum {
        let (sh_name, sh_type, sec_off, sec_size) =
            read_shdr_fields(elf, shoff, shentsize, idx)?;
        if idx == 0 && sh_type == SHT_NULL {
            continue;
        }
        let name = read_cstr(shstrtab, sh_name)?;
        if name == ".text" {
            if found_text.is_some() {
                return Err("duplicate .text section in ELF64 binary".to_string());
            }
            if sh_type != SHT_PROGBITS {
                return Err(format!(
                    "ELF64 .text section must be SHT_PROGBITS (1), got {sh_type}"
                ));
            }
            if sec_off < ELF64_MIN_HDR_LEN {
                return Err("ELF64 .text section overlaps 64-byte header".to_string());
            }
            let sec_end = sec_off
                .checked_add(sec_size)
                .ok_or_else(|| "ELF64 .text section end overflow".to_string())?;
            if sec_end > elf.len() {
                return Err("ELF64 .text section extends past EOF".to_string());
            }
            if sec_off < sh_table_end && sec_end > shoff {
                return Err("ELF64 .text section overlaps section header table".to_string());
            }
            found_text = Some(&elf[sec_off..sec_end]);
        }
    }

    match found_text {
        Some(text) => Ok((e_machine, text)),
        None => Err("missing .text section in ELF64 binary".to_string()),
    }
}

fn seal_verified_witness(
    target: IcfTarget,
    source_bytes: &[u8],
    container_bytes: &[u8],
    smt2_text: &str,
) -> Result<IsCompiledFromCert, String> {
    let smt2_raw = smt2_text.as_bytes();
    let expected_digest = sha256_bytes(smt2_raw);
    let witness = VerifiedZ3Witness::from_live_verdict(smt2_raw, true)?;
    if !ct_eq_32(&witness.smt2_sha256(), &expected_digest) {
        return Err("LCF witness smt2_sha256 mismatch".to_string());
    }
    if usize::try_from(witness.smt2_bytes()).ok() != Some(smt2_raw.len()) {
        return Err("LCF witness smt2_bytes length mismatch".to_string());
    }
    let cert = IsCompiledFromCert::seal_with_witness(target, source_bytes, container_bytes, &witness)?;
    if !ct_eq_32(&cert.smt2_sha256, &expected_digest) {
        return Err("sealed cert smt2_sha256 mismatch".to_string());
    }
    Ok(cert)
}

/// Mechanically lower `func`, strictly bind `code_bytes` to the unique
/// `EM_AARCH64` ELF64 `.text` section, run live Z3 `QF_BV` byte-decoded
/// translation validation over `code_bytes`, seal an LCF-backed
/// `IsCompiledFromCert`, and bundle `.note.zero.icf` into the `ELF64` binary.
pub fn certify_aarch64_from_rvsdg(
    func: &Function,
    source_bytes: &[u8],
    elf_or_code: &[u8],
    code_bytes: &[u8],
) -> Result<IcfPipelineReceipt, String> {
    if func.params.len() > MAX_AARCH64_ABI_PARAMS {
        return Err(format!(
            "AArch64 canonical ABI supports at most {MAX_AARCH64_ABI_PARAMS} params, got {}",
            func.params.len()
        ));
    }

    let (e_machine, text_bytes) = extract_elf64_text_and_machine(elf_or_code)?;
    if e_machine != EM_AARCH64 {
        return Err(format!(
            "ELF64 e_machine mismatch: expected EM_AARCH64 ({EM_AARCH64}), got {e_machine}"
        ));
    }
    if text_bytes != code_bytes {
        return Err(
            "ELF64 .text section bytes do not exactly match verified code_bytes".to_string(),
        );
    }

    let spec_expr = lower_rvsdg_to_canonical_spec(func)?;
    let smt2 = emit_aarch64_tv_smt2(text_bytes, &spec_expr)?;
    let tv_receipt = verify_aarch64_bytes_z3(text_bytes, &spec_expr)?;
    if tv_receipt.verdict != "unsat" {
        return Err(format!(
            "AArch64 live Z3 TV rejected binary with verdict {:?} (expected \"unsat\")",
            tv_receipt.verdict
        ));
    }
    if tv_receipt.smt2_bytes != smt2.len() {
        return Err(format!(
            "AArch64 SMT-LIB2 byte count mismatch: emitted {}, solved {}",
            smt2.len(),
            tv_receipt.smt2_bytes
        ));
    }

    let cert = seal_verified_witness(IcfTarget::Aarch64Neon, source_bytes, elf_or_code, &smt2)?;
    let bundled_bytes = append_elf64_icf_note(elf_or_code, &cert)?;
    Ok(IcfPipelineReceipt {
        cert,
        bundled_bytes,
        smt2_bytes: smt2.len(),
        z3_unsat: true,
    })
}

/// Mechanically lower `func`, run live Z3 `QF_BV` byte-decoded translation
/// validation over `wasm_bytes`, seal an LCF-backed `IsCompiledFromCert`, and
/// bundle the `"zero.icf"` custom section into the Wasm32 module.
pub fn certify_wasm32_from_rvsdg(
    func: &Function,
    source_bytes: &[u8],
    wasm_bytes: &[u8],
) -> Result<IcfPipelineReceipt, String> {
    let spec_expr = lower_rvsdg_to_canonical_spec(func)?;
    let decoded = decode_wasm32_body(wasm_bytes)?;
    if usize::from(decoded.arity) != func.params.len() {
        return Err(format!(
            "Wasm32 arity {} does not match RVSDG param count {}",
            decoded.arity,
            func.params.len()
        ));
    }

    let smt2 = emit_wasm32_tv_smt2(wasm_bytes, &spec_expr)?;
    let tv_receipt = verify_wasm32_bytes_z3(wasm_bytes, &spec_expr)?;
    if tv_receipt.verdict != WasmTvVerdict::Unsat {
        return Err(format!(
            "Wasm32 live Z3 TV rejected module with verdict {:?} (expected Unsat)",
            tv_receipt.verdict
        ));
    }
    if tv_receipt.smt2_bytes != smt2.len() {
        return Err(format!(
            "Wasm32 SMT-LIB2 byte count mismatch: emitted {}, solved {}",
            smt2.len(),
            tv_receipt.smt2_bytes
        ));
    }

    let cert = seal_verified_witness(IcfTarget::Wasm32Simd128, source_bytes, wasm_bytes, &smt2)?;
    let bundled_bytes = append_wasm_icf_section(wasm_bytes, &cert)?;
    Ok(IcfPipelineReceipt {
        cert,
        bundled_bytes,
        smt2_bytes: smt2.len(),
        z3_unsat: true,
    })
}

/// Certify a pure scalar RVSDG function on a single [`FormalTargetIsa`]
/// adapter via the unified `compile_scalar -> live_eval_parity -> verify_z3_tv
/// -> seal_icf -> verify_icf_bytes` pipeline.
pub fn certify_rvsdg_on_formal_isa<T: FormalTargetIsa>(
    isa: &T,
    func: &Function,
    source_bytes: &[u8],
    probes: &[Vec<u64>],
) -> Result<CertifiedIsaReceipt, String> {
    certify_function_on_isa(isa, func, source_bytes, probes)
}

/// Certify a pure scalar RVSDG function across all four silicon
/// [`FormalTargetIsa`] adapters (`X86_64Avx2Isa`, `Arm64NeonIsa`,
/// `AppleMetal4Isa`, `Wasm32SimdIsa`), returning per-target results without
/// aborting sibling targets when a narrower carrier (such as Metal `Z/2^32`)
/// fails closed.
pub fn certify_rvsdg_all_formal_isas(
    func: &Function,
    source_bytes: &[u8],
    probes: &[Vec<u64>],
) -> Vec<(IcfTarget, Result<CertifiedIsaReceipt, String>)> {
    let x86 = X86_64Avx2Isa;
    let arm64 = Arm64NeonIsa;
    let metal = AppleMetal4Isa;
    let wasm32 = Wasm32SimdIsa;
    vec![
        (
            x86.icf_target(),
            certify_rvsdg_on_formal_isa(&x86, func, source_bytes, probes),
        ),
        (
            arm64.icf_target(),
            certify_rvsdg_on_formal_isa(&arm64, func, source_bytes, probes),
        ),
        (
            metal.icf_target(),
            certify_rvsdg_on_formal_isa(&metal, func, source_bytes, probes),
        ),
        (
            wasm32.icf_target(),
            certify_rvsdg_on_formal_isa(&wasm32, func, source_bytes, probes),
        ),
    ]
}

/// Auto-detect `ELF64`, `Wasm32`, `Mach-O ARM64`, or `Metal ZMTL`, extract and
/// validate the embedded `IsCompiledFromCert`, enforce exact container-to-target
/// bijection, strip the note/section/trailer to recover exact original
/// container bytes, and verify via the unified SSOT verifier
/// (`verify_icf_bytes_with_cert`) fail-closed.
pub fn verify_bundled_container(
    source_bytes: &[u8],
    bundled_bytes: &[u8],
) -> Result<IsCompiledFromCert, String> {
    let (_, cert) = verify_icf_bytes_with_cert(bundled_bytes, Some(source_bytes))?;
    Ok(cert)
}
