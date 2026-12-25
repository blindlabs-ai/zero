// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! WebAssembly `wide-arithmetic` (`i64.add128`, `i64.sub128`, `i64.mul_wide_s`,
//! `i64.mul_wide_u`) binary emitter, fail-closed instruction decoder, exact
//! stack-machine evaluator, live Z3 `QF_BV` 128-bit translation validator, and
//! `ZICF0001` (`IcfTarget::Wasm32Simd128`) certificate sealer.
//!
//! Carrier contract:
//! - Input operands: `i64` bitvectors in `Z / 2^64 Z`
//! - Intermediate and result width: `128` bits (`lo: u64`, `hi: u64`)
//! - Wire opcodes: `0xFC` misc prefix + canonical ULEB128 sub-opcode `0x13..=0x16`

use crate::asm::wasm32::verify::{push_section, push_uleb128};
use crate::ir::util::{WASM_MAGIC, WASM_MAGIC_VERSION, WASM_VERSION};
use crate::tv::is_compiled_from::{
    IcfTarget, IsCompiledFromCert, VerifiedZ3Witness, append_wasm_icf_section,
};
use crate::tv::smt2::{invoke_z3_with, resolve_z3_bin};

/// WebAssembly `i64.add128`: `(lo1, hi1, lo2, hi2) -> (lo, hi)`.
pub const WASM_OP_I64_ADD128: [u8; 2] = [0xFC, 0x13];
/// WebAssembly `i64.sub128`: `(lo1, hi1, lo2, hi2) -> (lo, hi)`.
pub const WASM_OP_I64_SUB128: [u8; 2] = [0xFC, 0x14];
/// WebAssembly `i64.mul_wide_s`: `(a, b) -> (lo, hi)` (signed 64x64 -> 128).
pub const WASM_OP_I64_MUL_WIDE_S: [u8; 2] = [0xFC, 0x15];
/// WebAssembly `i64.mul_wide_u`: `(a, b) -> (lo, hi)` (unsigned 64x64 -> 128).
pub const WASM_OP_I64_MUL_WIDE_U: [u8; 2] = [0xFC, 0x16];

const WASM_MISC_PREFIX: u8 = 0xFC;
const WASM_OP_LOCAL_GET: u8 = 0x20;
const WASM_OP_END: u8 = 0x0B;
const WASM_TYPE_FUNC: u8 = 0x60;
const WASM_VALTYPE_I64: u8 = 0x7E;
const WASM_EXPORT_FUNC: u8 = 0x00;

/// Supported WebAssembly `wide-arithmetic` proposal operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WasmWideOp {
    Add128,
    Sub128,
    MulWideS,
    MulWideU,
}

impl WasmWideOp {
    /// All four stabilized WebAssembly `wide-arithmetic` operations.
    pub const ALL: [WasmWideOp; 4] = [
        Self::Add128,
        Self::Sub128,
        Self::MulWideS,
        Self::MulWideU,
    ];

    /// Exact 2-byte Wasm encoding `[0xFC, sub_opcode]`.
    #[must_use]
    pub const fn opcode_bytes(self) -> [u8; 2] {
        match self {
            Self::Add128 => WASM_OP_I64_ADD128,
            Self::Sub128 => WASM_OP_I64_SUB128,
            Self::MulWideS => WASM_OP_I64_MUL_WIDE_S,
            Self::MulWideU => WASM_OP_I64_MUL_WIDE_U,
        }
    }

    /// Canonical ULEB128 sub-opcode byte following `0xFC`.
    #[must_use]
    pub const fn sub_opcode(self) -> u8 {
        self.opcode_bytes()[1]
    }

    /// Number of `i64` parameters consumed from locals `0..arity`.
    #[must_use]
    pub const fn arity(self) -> usize {
        match self {
            Self::Add128 | Self::Sub128 => 4,
            Self::MulWideS | Self::MulWideU => 2,
        }
    }

    /// Canonical exported Wasm function symbol name.
    #[must_use]
    pub const fn export_name(self) -> &'static str {
        match self {
            Self::Add128 => "i64_add128",
            Self::Sub128 => "i64_sub128",
            Self::MulWideS => "i64_mul_wide_s",
            Self::MulWideU => "i64_mul_wide_u",
        }
    }

    /// Decodes a canonical `0xFC` sub-opcode byte into a `WasmWideOp`.
    #[must_use]
    pub const fn from_sub_opcode(sub: u8) -> Option<Self> {
        match sub {
            0x13 => Some(Self::Add128),
            0x14 => Some(Self::Sub128),
            0x15 => Some(Self::MulWideS),
            0x16 => Some(Self::MulWideU),
            _ => None,
        }
    }
}

/// Decoded instruction inside a pure WebAssembly wide-arithmetic body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WasmWideInsn {
    LocalGet(u32),
    Wide(WasmWideOp),
    End,
}

/// Emitted standalone zero-import Wasm32 wide-arithmetic module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledWasmWideArith {
    pub op: WasmWideOp,
    pub export_name: String,
    pub arity: usize,
    /// Raw function body instruction bytes (without the local-decl count prefix).
    pub body_bytes: Vec<u8>,
    /// Complete binary Wasm32 module bytes (`\0asm\x01\0\0\0`).
    pub wasm_bytes: Vec<u8>,
}

/// Proof-carrying receipt produced by live Z3 `QF_BV` translation validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WasmWideZ3Receipt {
    pub op: WasmWideOp,
    pub export_name: String,
    pub decoded_insns: Vec<WasmWideInsn>,
    pub smt2: String,
    pub z3_unsat: bool,
    /// 146-byte `ZICF0001` certificate bound to `(raw_src, wasm_bytes, smt2)`.
    pub cert: IsCompiledFromCert,
    /// Input Wasm module with the trailing `zero.icf` custom section attached.
    pub sealed_wasm: Vec<u8>,
}

#[derive(Debug)]
struct ParsedWideModule<'a> {
    export_name: String,
    body_bytes: &'a [u8],
}

/// Emits a valid zero-import, zero-local Wasm32 binary module implementing `op`
/// with multi-value `(i64, i64)` return order `(lo, hi)`.
#[must_use]
pub fn emit_wasm32_wide_arith_module(op: WasmWideOp) -> CompiledWasmWideArith {
    let arity = op.arity();
    let export_name = op.export_name();

    let mut body_bytes = Vec::with_capacity(arity * 2 + 3);
    for idx in 0..arity {
        body_bytes.push(WASM_OP_LOCAL_GET);
        push_uleb128(&mut body_bytes, idx);
    }
    body_bytes.extend_from_slice(&op.opcode_bytes());
    body_bytes.push(WASM_OP_END);

    // Type section: 1 func type `(i64 * arity) -> (i64, i64)`.
    let mut type_sec = Vec::with_capacity(5 + arity);
    type_sec.push(0x01);
    type_sec.push(WASM_TYPE_FUNC);
    push_uleb128(&mut type_sec, arity);
    for _ in 0..arity {
        type_sec.push(WASM_VALTYPE_I64);
    }
    type_sec.push(0x02);
    type_sec.push(WASM_VALTYPE_I64);
    type_sec.push(WASM_VALTYPE_I64);

    // Function section: 1 function of type index 0.
    let func_sec = [0x01u8, 0x00u8];

    // Export section: export function 0 under `export_name`.
    let mut export_sec = Vec::with_capacity(4 + export_name.len());
    export_sec.push(0x01);
    push_uleb128(&mut export_sec, export_name.len());
    export_sec.extend_from_slice(export_name.as_bytes());
    export_sec.push(WASM_EXPORT_FUNC);
    export_sec.push(0x00);

    // Code section: 1 function body with 0 local declarations.
    let mut code_sec = Vec::with_capacity(4 + body_bytes.len());
    code_sec.push(0x01);
    push_uleb128(&mut code_sec, 1 + body_bytes.len());
    code_sec.push(0x00);
    code_sec.extend_from_slice(&body_bytes);

    let mut wasm_bytes =
        Vec::with_capacity(8 + type_sec.len() + func_sec.len() + export_sec.len() + code_sec.len() + 12);
    wasm_bytes.extend_from_slice(&WASM_MAGIC_VERSION);
    push_section(&mut wasm_bytes, 1, &type_sec);
    push_section(&mut wasm_bytes, 3, &func_sec);
    push_section(&mut wasm_bytes, 7, &export_sec);
    push_section(&mut wasm_bytes, 10, &code_sec);

    CompiledWasmWideArith {
        op,
        export_name: export_name.to_owned(),
        arity,
        body_bytes,
        wasm_bytes,
    }
}

fn read_canonical_uleb128_u32(bytes: &[u8], pos: &mut usize) -> Result<u32, String> {
    let start = *pos;
    let mut result: u32 = 0;
    let mut shift: u32 = 0;
    loop {
        let &byte = bytes
            .get(*pos)
            .ok_or_else(|| format!("truncated ULEB128 at byte offset {start}"))?;
        *pos += 1;
        let low = u32::from(byte & 0x7F);
        let cont = (byte & 0x80) != 0;
        if shift == 28 && low > 0x0F {
            return Err(format!("ULEB128 u32 overflow at byte offset {start}"));
        }
        if !cont && (*pos - start) > 1 && low == 0 {
            return Err(format!("non-canonical ULEB128 encoding at byte offset {start}"));
        }
        result |= low << shift;
        if !cont {
            return Ok(result);
        }
        shift += 7;
        if shift > 28 {
            return Err(format!("ULEB128 u32 exceeds 5 bytes at byte offset {start}"));
        }
    }
}

/// Fail-closed decoder for raw WebAssembly wide-arithmetic instruction bytes.
/// Accepts only `local.get`, `0xFC 0x13..=0x16`, and a single terminating `end`.
pub fn decode_wasm_wide_body(body: &[u8]) -> Result<Vec<WasmWideInsn>, String> {
    if body.is_empty() {
        return Err("empty wasm wide-arithmetic body".to_owned());
    }
    let mut insns = Vec::new();
    let mut pos = 0usize;
    let mut saw_end = false;
    while pos < body.len() {
        let opc_off = pos;
        let opc = body[pos];
        pos += 1;
        match opc {
            WASM_OP_LOCAL_GET => {
                let idx = read_canonical_uleb128_u32(body, &mut pos)?;
                insns.push(WasmWideInsn::LocalGet(idx));
            }
            WASM_MISC_PREFIX => {
                if pos >= body.len() {
                    return Err(format!(
                        "truncated 0xFC misc opcode at byte offset {opc_off}"
                    ));
                }
                let sub = read_canonical_uleb128_u32(body, &mut pos)?;
                let sub_u8 = u8::try_from(sub).map_err(|_| {
                    format!(
                        "unsupported wasm wide-arithmetic opcode 0xFC 0x{sub:X} at byte offset {opc_off}"
                    )
                })?;
                let op = WasmWideOp::from_sub_opcode(sub_u8).ok_or_else(|| {
                    format!(
                        "unsupported wasm wide-arithmetic opcode 0xFC 0x{sub_u8:02X} at byte offset {opc_off}"
                    )
                })?;
                insns.push(WasmWideInsn::Wide(op));
            }
            WASM_OP_END => {
                if pos != body.len() {
                    return Err(format!(
                        "trailing bytes after wasm end opcode at byte offset {opc_off}"
                    ));
                }
                insns.push(WasmWideInsn::End);
                saw_end = true;
            }
            other => {
                return Err(format!(
                    "unsupported wasm opcode 0x{other:02X} at byte offset {opc_off}"
                ));
            }
        }
    }
    if !saw_end {
        return Err("wasm wide-arithmetic body missing terminating end (0x0B)".to_owned());
    }
    Ok(insns)
}

fn pop_u64(stack: &mut Vec<u64>, ctx: &str) -> Result<u64, String> {
    stack
        .pop()
        .ok_or_else(|| format!("wasm wide-arithmetic stack underflow in {ctx}"))
}

fn push_u128_pair(stack: &mut Vec<u64>, val: u128) {
    stack.push(val as u64);
    stack.push((val >> 64) as u64);
}

/// Exact stack-machine evaluator for decoded WebAssembly wide-arithmetic bytes.
/// Returns `(lo, hi)` matching WebAssembly multi-value `(i64, i64)` return order.
pub fn eval_wasm_wide_body(body: &[u8], args: &[u64]) -> Result<(u64, u64), String> {
    let insns = decode_wasm_wide_body(body)?;
    let mut stack: Vec<u64> = Vec::with_capacity(8);
    let mut ended = false;
    for insn in insns {
        match insn {
            WasmWideInsn::LocalGet(idx) => {
                let val = args.get(idx as usize).copied().ok_or_else(|| {
                    format!(
                        "local.get {idx} out of bounds for {} args",
                        args.len()
                    )
                })?;
                stack.push(val);
            }
            WasmWideInsn::Wide(WasmWideOp::Add128) => {
                let hi2 = pop_u64(&mut stack, "i64.add128 hi2")?;
                let lo2 = pop_u64(&mut stack, "i64.add128 lo2")?;
                let hi1 = pop_u64(&mut stack, "i64.add128 hi1")?;
                let lo1 = pop_u64(&mut stack, "i64.add128 lo1")?;
                let x = (u128::from(hi1) << 64) | u128::from(lo1);
                let y = (u128::from(hi2) << 64) | u128::from(lo2);
                push_u128_pair(&mut stack, x.wrapping_add(y));
            }
            WasmWideInsn::Wide(WasmWideOp::Sub128) => {
                let hi2 = pop_u64(&mut stack, "i64.sub128 hi2")?;
                let lo2 = pop_u64(&mut stack, "i64.sub128 lo2")?;
                let hi1 = pop_u64(&mut stack, "i64.sub128 hi1")?;
                let lo1 = pop_u64(&mut stack, "i64.sub128 lo1")?;
                let x = (u128::from(hi1) << 64) | u128::from(lo1);
                let y = (u128::from(hi2) << 64) | u128::from(lo2);
                push_u128_pair(&mut stack, x.wrapping_sub(y));
            }
            WasmWideInsn::Wide(WasmWideOp::MulWideS) => {
                let b = pop_u64(&mut stack, "i64.mul_wide_s b")?;
                let a = pop_u64(&mut stack, "i64.mul_wide_s a")?;
                let x = i128::from(a as i64);
                let y = i128::from(b as i64);
                push_u128_pair(&mut stack, x.wrapping_mul(y) as u128);
            }
            WasmWideInsn::Wide(WasmWideOp::MulWideU) => {
                let b = pop_u64(&mut stack, "i64.mul_wide_u b")?;
                let a = pop_u64(&mut stack, "i64.mul_wide_u a")?;
                let x = u128::from(a);
                let y = u128::from(b);
                push_u128_pair(&mut stack, x.wrapping_mul(y));
            }
            WasmWideInsn::End => {
                ended = true;
                break;
            }
        }
    }
    if !ended || stack.len() != 2 {
        return Err(format!(
            "wasm wide-arithmetic return stack mismatch: expected 2 i64 values, got {}",
            stack.len()
        ));
    }
    Ok((stack[0], stack[1]))
}

fn parse_type_section(sec: &[u8], expected_arity: usize) -> Result<bool, String> {
    let mut pos = 0usize;
    let count = read_canonical_uleb128_u32(sec, &mut pos)?;
    if count != 1 {
        return Err(format!(
            "expected exactly 1 wasm type entry, got {count}"
        ));
    }
    let tag = *sec
        .get(pos)
        .ok_or_else(|| "truncated wasm function type tag".to_owned())?;
    pos += 1;
    if tag != WASM_TYPE_FUNC {
        return Err(format!("expected wasm functype tag 0x60, got 0x{tag:02X}"));
    }
    let n_params = read_canonical_uleb128_u32(sec, &mut pos)? as usize;
    if n_params != expected_arity {
        return Err(format!(
            "wasm parameter arity mismatch: expected {expected_arity}, got {n_params}"
        ));
    }
    for i in 0..n_params {
        let ty = *sec
            .get(pos)
            .ok_or_else(|| format!("truncated wasm param type at index {i}"))?;
        pos += 1;
        if ty != WASM_VALTYPE_I64 {
            return Err(format!(
                "wasm param {i} type mismatch: expected i64 (0x7E), got 0x{ty:02X}"
            ));
        }
    }
    let n_results = read_canonical_uleb128_u32(sec, &mut pos)? as usize;
    if n_results != 2 {
        return Err(format!(
            "wasm multi-value result arity mismatch: expected 2, got {n_results}"
        ));
    }
    for i in 0..n_results {
        let ty = *sec
            .get(pos)
            .ok_or_else(|| format!("truncated wasm result type at index {i}"))?;
        pos += 1;
        if ty != WASM_VALTYPE_I64 {
            return Err(format!(
                "wasm result {i} type mismatch: expected i64 (0x7E), got 0x{ty:02X}"
            ));
        }
    }
    if pos != sec.len() {
        return Err("trailing bytes in wasm type section".to_owned());
    }
    Ok(true)
}

fn parse_func_section(sec: &[u8]) -> Result<bool, String> {
    let mut pos = 0usize;
    let count = read_canonical_uleb128_u32(sec, &mut pos)?;
    if count != 1 {
        return Err(format!(
            "expected exactly 1 wasm function declaration, got {count}"
        ));
    }
    let type_idx = read_canonical_uleb128_u32(sec, &mut pos)?;
    if type_idx != 0 {
        return Err(format!("expected wasm type index 0, got {type_idx}"));
    }
    if pos != sec.len() {
        return Err("trailing bytes in wasm function section".to_owned());
    }
    Ok(true)
}

fn parse_export_section(sec: &[u8]) -> Result<String, String> {
    let mut pos = 0usize;
    let count = read_canonical_uleb128_u32(sec, &mut pos)?;
    if count != 1 {
        return Err(format!("expected exactly 1 wasm export, got {count}"));
    }
    let name_len = read_canonical_uleb128_u32(sec, &mut pos)? as usize;
    let name_end = pos
        .checked_add(name_len)
        .ok_or_else(|| "wasm export name length overflow".to_owned())?;
    let name_bytes = sec
        .get(pos..name_end)
        .ok_or_else(|| "truncated wasm export name".to_owned())?;
    pos = name_end;
    let name = core::str::from_utf8(name_bytes)
        .map_err(|_| "non-UTF-8 wasm export name".to_owned())?
        .to_owned();
    let kind = *sec
        .get(pos)
        .ok_or_else(|| "truncated wasm export kind".to_owned())?;
    pos += 1;
    if kind != WASM_EXPORT_FUNC {
        return Err(format!(
            "expected wasm function export kind 0x00, got 0x{kind:02X}"
        ));
    }
    let func_idx = read_canonical_uleb128_u32(sec, &mut pos)?;
    if func_idx != 0 {
        return Err(format!("expected exported function index 0, got {func_idx}"));
    }
    if pos != sec.len() {
        return Err("trailing bytes in wasm export section".to_owned());
    }
    Ok(name)
}

fn parse_code_section(sec: &[u8]) -> Result<&[u8], String> {
    let mut pos = 0usize;
    let count = read_canonical_uleb128_u32(sec, &mut pos)?;
    if count != 1 {
        return Err(format!("expected exactly 1 wasm code body, got {count}"));
    }
    let body_len = read_canonical_uleb128_u32(sec, &mut pos)? as usize;
    let body_end = pos
        .checked_add(body_len)
        .ok_or_else(|| "wasm code body length overflow".to_owned())?;
    let body = sec
        .get(pos..body_end)
        .ok_or_else(|| "truncated wasm code body".to_owned())?;
    if body_end != sec.len() {
        return Err("trailing bytes in wasm code section".to_owned());
    }
    let mut bp = 0usize;
    let local_groups = read_canonical_uleb128_u32(body, &mut bp)?;
    if local_groups != 0 {
        return Err(format!(
            "expected zero local declarations in pure wide-arith body, got {local_groups}"
        ));
    }
    body.get(bp..)
        .ok_or_else(|| "truncated wasm code instructions".to_owned())
}

fn parse_wasm_wide_module(
    wasm_bytes: &[u8],
    expected_arity: usize,
) -> Result<ParsedWideModule<'_>, String> {
    if wasm_bytes.len() < 8
        || wasm_bytes[0..4] != WASM_MAGIC
        || wasm_bytes[4..8] != WASM_VERSION
    {
        return Err("invalid wasm magic or version header".to_owned());
    }
    let mut pos = 8usize;
    let mut last_sec_id = 0u8;
    let mut has_type = false;
    let mut has_func = false;
    let mut export_name: Option<String> = None;
    let mut body_bytes: Option<&[u8]> = None;

    while pos < wasm_bytes.len() {
        let sec_id = wasm_bytes[pos];
        pos += 1;
        let sec_len = read_canonical_uleb128_u32(wasm_bytes, &mut pos)? as usize;
        let sec_end = pos
            .checked_add(sec_len)
            .ok_or_else(|| "wasm section length overflow".to_owned())?;
        let sec = wasm_bytes
            .get(pos..sec_end)
            .ok_or_else(|| "wasm section truncated past EOF".to_owned())?;
        if sec_id != 0 {
            if sec_id <= last_sec_id {
                return Err(format!(
                    "out-of-order or duplicate wasm section id {sec_id}"
                ));
            }
            last_sec_id = sec_id;
        }
        match sec_id {
            0 => {
                // Validate custom section name length prefix is in bounds.
                let mut cp = 0usize;
                let nlen = read_canonical_uleb128_u32(sec, &mut cp)? as usize;
                let nend = cp
                    .checked_add(nlen)
                    .ok_or_else(|| "wasm custom section name length overflow".to_owned())?;
                let _ = sec
                    .get(cp..nend)
                    .ok_or_else(|| "truncated wasm custom section name".to_owned())?;
            }
            1 => has_type = parse_type_section(sec, expected_arity)?,
            2 => return Err("wasm wide-arithmetic module must have zero imports".to_owned()),
            3 => has_func = parse_func_section(sec)?,
            7 => export_name = Some(parse_export_section(sec)?),
            10 => body_bytes = Some(parse_code_section(sec)?),
            other => {
                return Err(format!(
                    "unexpected wasm section id {other} in pure wide-arith module"
                ));
            }
        }
        pos = sec_end;
    }

    if !has_type || !has_func {
        return Err("missing required wasm type or function section".to_owned());
    }
    let export_name = export_name.ok_or_else(|| "missing wasm export section".to_owned())?;
    let body_bytes = body_bytes.ok_or_else(|| "missing wasm code section".to_owned())?;
    Ok(ParsedWideModule {
        export_name,
        body_bytes,
    })
}

fn pop_sym(stack: &mut Vec<String>, ctx: &str) -> Result<String, String> {
    stack
        .pop()
        .ok_or_else(|| format!("symbolic wasm stack underflow in {ctx}"))
}

/// Builds the complete `QF_BV` SMT-LIB2 equivalence-negation query comparing
/// decoded Wasm instructions against the exact 128-bit specification of `op`.
pub fn build_wasm_wide_tv_smt2(
    op: WasmWideOp,
    insns: &[WasmWideInsn],
) -> Result<String, String> {
    let arity = op.arity();
    let mut smt = String::with_capacity(1024);
    smt.push_str("(set-logic QF_BV)\n");
    smt.push_str("(set-option :timeout 15000)\n");
    for i in 0..arity {
        smt.push_str(&format!("(declare-const p{i} (_ BitVec 64))\n"));
    }

    let mut stack: Vec<String> = Vec::with_capacity(8);
    let mut tmp_idx = 0usize;
    let mut ended = false;
    for insn in insns {
        match *insn {
            WasmWideInsn::LocalGet(idx) => {
                if (idx as usize) >= arity {
                    return Err(format!(
                        "local.get {idx} out of bounds for {op:?} arity {arity}"
                    ));
                }
                stack.push(format!("p{idx}"));
            }
            WasmWideInsn::Wide(wop) => {
                let expr = match wop {
                    WasmWideOp::Add128 => {
                        let hi2 = pop_sym(&mut stack, "i64.add128 hi2")?;
                        let lo2 = pop_sym(&mut stack, "i64.add128 lo2")?;
                        let hi1 = pop_sym(&mut stack, "i64.add128 hi1")?;
                        let lo1 = pop_sym(&mut stack, "i64.add128 lo1")?;
                        format!("(bvadd (concat {hi1} {lo1}) (concat {hi2} {lo2}))")
                    }
                    WasmWideOp::Sub128 => {
                        let hi2 = pop_sym(&mut stack, "i64.sub128 hi2")?;
                        let lo2 = pop_sym(&mut stack, "i64.sub128 lo2")?;
                        let hi1 = pop_sym(&mut stack, "i64.sub128 hi1")?;
                        let lo1 = pop_sym(&mut stack, "i64.sub128 lo1")?;
                        format!("(bvsub (concat {hi1} {lo1}) (concat {hi2} {lo2}))")
                    }
                    WasmWideOp::MulWideS => {
                        let b = pop_sym(&mut stack, "i64.mul_wide_s b")?;
                        let a = pop_sym(&mut stack, "i64.mul_wide_s a")?;
                        format!("(bvmul ((_ sign_extend 64) {a}) ((_ sign_extend 64) {b}))")
                    }
                    WasmWideOp::MulWideU => {
                        let b = pop_sym(&mut stack, "i64.mul_wide_u b")?;
                        let a = pop_sym(&mut stack, "i64.mul_wide_u a")?;
                        format!("(bvmul ((_ zero_extend 64) {a}) ((_ zero_extend 64) {b}))")
                    }
                };
                let tname = format!("t{tmp_idx}");
                tmp_idx += 1;
                smt.push_str(&format!("(declare-const {tname} (_ BitVec 128))\n"));
                smt.push_str(&format!("(assert (= {tname} {expr}))\n"));
                stack.push(format!("((_ extract 63 0) {tname})"));
                stack.push(format!("((_ extract 127 64) {tname})"));
            }
            WasmWideInsn::End => {
                ended = true;
                break;
            }
        }
    }
    if !ended || stack.len() != 2 {
        return Err(format!(
            "symbolic wasm stack mismatch at end: expected 2 i64 results, got {}",
            stack.len()
        ));
    }

    let got_hi = pop_sym(&mut stack, "result hi")?;
    let got_lo = pop_sym(&mut stack, "result lo")?;
    smt.push_str("(declare-const got_128 (_ BitVec 128))\n");
    smt.push_str(&format!("(assert (= got_128 (concat {got_hi} {got_lo})))\n"));

    let spec_expr = match op {
        WasmWideOp::Add128 => "(bvadd (concat p1 p0) (concat p3 p2))",
        WasmWideOp::Sub128 => "(bvsub (concat p1 p0) (concat p3 p2))",
        WasmWideOp::MulWideS => "(bvmul ((_ sign_extend 64) p0) ((_ sign_extend 64) p1))",
        WasmWideOp::MulWideU => "(bvmul ((_ zero_extend 64) p0) ((_ zero_extend 64) p1))",
    };
    smt.push_str("(declare-const spec_128 (_ BitVec 128))\n");
    smt.push_str(&format!("(assert (= spec_128 {spec_expr}))\n"));
    smt.push_str("(assert (not (= got_128 spec_128)))\n");
    smt.push_str("(check-sat)\n");
    Ok(smt)
}

/// Parses raw Wasm binary bytes, decodes every wide-arithmetic instruction,
/// verifies exact 128-bit equivalence via live Z3 `QF_BV` (failing closed on
/// `SAT`, `UNKNOWN`, decode error, or solver error), and seals a 146-byte
/// `ZICF0001` (`IcfTarget::Wasm32Simd128`) certificate.
pub fn verify_wasm32_wide_arith_z3(
    op: WasmWideOp,
    wasm_bytes: &[u8],
    raw_src: &[u8],
) -> Result<WasmWideZ3Receipt, String> {
    let parsed = parse_wasm_wide_module(wasm_bytes, op.arity())?;
    let decoded_insns = decode_wasm_wide_body(parsed.body_bytes)?;
    let smt2 = build_wasm_wide_tv_smt2(op, &decoded_insns)?;

    let z3_bin = resolve_z3_bin(None).map_err(|e| format!("Z3 resolve failed: {e}"))?;
    let stdout = invoke_z3_with(&z3_bin, &smt2).map_err(|e| format!("Z3 invoke failed: {e}"))?;
    let verdict = stdout
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("");
    match verdict {
        "unsat" => {}
        "sat" => {
            let model_query = format!("{smt2}(get-model)\n");
            let model_note = invoke_z3_with(&z3_bin, &model_query)
                .map(|m| m.trim().replace('\n', " "))
                .unwrap_or_default();
            return Err(format!(
                "Z3 returned SAT counterexample for {op:?}: {model_note}"
            ));
        }
        other => {
            return Err(format!(
                "Z3 failed closed for {op:?}: verdict '{other}'"
            ));
        }
    }

    let witness = VerifiedZ3Witness::from_live_verdict(smt2.as_bytes(), true)?;
    let cert = IsCompiledFromCert::seal_with_witness(
        IcfTarget::Wasm32Simd128,
        raw_src,
        wasm_bytes,
        &witness,
    )?;
    let sealed_wasm = append_wasm_icf_section(wasm_bytes, &cert)?;

    Ok(WasmWideZ3Receipt {
        op,
        export_name: parsed.export_name,
        decoded_insns,
        smt2,
        z3_unsat: true,
        cert,
        sealed_wasm,
    })
}
