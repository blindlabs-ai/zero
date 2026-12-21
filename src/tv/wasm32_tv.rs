// Copyright 2026 BlindLabs
//! Wasm32 MVP bytecode decoder -> live Z3 `QF_BV` translation validation.
//!
//! Parses a Wasm32 MVP binary module, decodes `i64` stack-machine instructions
//! directly from the Code section (`id = 10`), symbolically executes them into
//! SMT-LIB2 `QF_BV` bitvector expressions, and verifies equivalence against a
//! specification expression using a live Z3 subprocess.

#![forbid(unsafe_code)]

use std::io::Write;
use std::process::{Command, Stdio};

/// Wasm32 MVP binary header: magic `\0asm` followed by little-endian version `1`.
pub const WASM_MAGIC_VERSION: [u8; 8] = [0x00, b'a', b's', b'm', 0x01, 0x00, 0x00, 0x00];

const SEC_CUSTOM: u8 = 0;
const SEC_TYPE: u8 = 1;
const SEC_FUNCTION: u8 = 3;
const SEC_EXPORT: u8 = 7;
const SEC_CODE: u8 = 10;
const SEC_MAX_MVP: u8 = 11;

const VALTYPE_I32: u8 = 0x7F;
const VALTYPE_I64: u8 = 0x7E;
const VALTYPE_F32: u8 = 0x7D;
const VALTYPE_F64: u8 = 0x7C;
const VALTYPE_V128: u8 = 0x7B;
const FUNC_TYPE_TAG: u8 = 0x60;
const EXPORT_KIND_FUNC: u8 = 0x00;
const MAX_DECLARED_LOCALS: u32 = 1024;

const OP_END: u8 = 0x0B;
const OP_LOCAL_GET: u8 = 0x20;
const OP_LOCAL_SET: u8 = 0x21;
const OP_LOCAL_TEE: u8 = 0x22;
const OP_I64_CONST: u8 = 0x42;
const OP_I64_ADD: u8 = 0x7C;
const OP_I64_SUB: u8 = 0x7D;
const OP_I64_MUL: u8 = 0x7E;
const OP_I64_AND: u8 = 0x83;
const OP_I64_OR: u8 = 0x84;
const OP_I64_XOR: u8 = 0x85;
const OP_I64_SHL: u8 = 0x86;
const OP_I64_SHR_U: u8 = 0x88;

/// Wasm32 MVP + SIMD128 value types accepted in local declarations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WasmValType {
    I32,
    I64,
    F32,
    F64,
    V128,
}

fn parse_valtype(byte: u8) -> Result<WasmValType, String> {
    match byte {
        VALTYPE_I32 => Ok(WasmValType::I32),
        VALTYPE_I64 => Ok(WasmValType::I64),
        VALTYPE_F32 => Ok(WasmValType::F32),
        VALTYPE_F64 => Ok(WasmValType::F64),
        VALTYPE_V128 => Ok(WasmValType::V128),
        other => Err(format!("unknown Wasm32 local valtype 0x{:02x}", other)),
    }
}

/// Decoded Wasm32 MVP stack-machine instruction in the supported `i64` subset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WasmOp {
    LocalGet(u32),
    LocalSet(u32),
    LocalTee(u32),
    I64Const(i64),
    I64Add,
    I64Sub,
    I64Mul,
    I64And,
    I64Or,
    I64Xor,
    I64Shl,
    I64ShrU,
    End,
}

/// Decoded single-function Wasm32 body, parameter arity, and declared locals.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedWasmBody {
    pub arity: u8,
    pub declared_locals: Vec<WasmValType>,
    pub ops: Vec<WasmOp>,
}

/// Z3 satisfiability verdict for the negated equivalence query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TvVerdict {
    Unsat,
    Sat,
}

/// Live Z3 translation-validation receipt for byte-decoded Wasm32 code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Wasm32TvReceipt {
    pub verdict: TvVerdict,
    pub raw_output: String,
    pub smt2_bytes: usize,
    pub op_count: usize,
    pub arity: u8,
    pub z3_bin: String,
}

/// Encode an unsigned 32-bit integer as LEB128.
pub fn encode_uleb128(mut value: u32, out: &mut Vec<u8>) {
    loop {
        let mut byte = (value & 0x7F) as u8;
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

/// Decode an unsigned 32-bit integer from LEB128 with overflow checks.
pub fn decode_uleb128(bytes: &[u8], pos: &mut usize) -> Result<u32, String> {
    let mut result: u32 = 0;
    let mut shift: u32 = 0;
    for i in 0..5 {
        let byte = *bytes
            .get(*pos)
            .ok_or_else(|| "truncated ULEB128 integer".to_string())?;
        *pos += 1;
        if i == 4 && (byte & 0xF0) != 0 {
            return Err("ULEB128 u32 overflow".to_string());
        }
        result |= u32::from(byte & 0x7F) << shift;
        if (byte & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
    }
    Err("ULEB128 u32 exceeded 5 bytes".to_string())
}

/// Encode a signed 64-bit integer as SLEB128.
pub fn encode_sleb128_i64(mut value: i64, out: &mut Vec<u8>) {
    loop {
        let mut byte = (value & 0x7F) as u8;
        value >>= 7;
        let sign_bit = (byte & 0x40) != 0;
        let done = (value == 0 && !sign_bit) || (value == -1 && sign_bit);
        if !done {
            byte |= 0x80;
        }
        out.push(byte);
        if done {
            break;
        }
    }
}

/// Decode a signed 64-bit integer from SLEB128 with overflow checks.
pub fn decode_sleb128_i64(bytes: &[u8], pos: &mut usize) -> Result<i64, String> {
    let mut result: i64 = 0;
    let mut shift: u32 = 0;
    for i in 0..10 {
        let byte = *bytes
            .get(*pos)
            .ok_or_else(|| "truncated SLEB128 i64".to_string())?;
        *pos += 1;
        if i == 9 && byte != 0x00 && byte != 0x7F {
            return Err("SLEB128 i64 overflow".to_string());
        }
        result |= i64::from(byte & 0x7F) << shift;
        shift += 7;
        if (byte & 0x80) == 0 {
            if shift < 64 && (byte & 0x40) != 0 {
                result |= !0i64 << shift;
            }
            return Ok(result);
        }
    }
    Err("SLEB128 i64 exceeded 10 bytes".to_string())
}

fn push_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    let len = u32::try_from(payload.len()).expect("section payload fits in u32");
    encode_uleb128(len, out);
    out.extend_from_slice(payload);
}

/// Build a valid Wasm32 MVP binary exporting function `"f": (i64^arity) -> i64`
/// with a caller-supplied raw local declarations header (`local_decl_count` +
/// `(count, valtype)*` pairs).
///
/// `body_ops` is emitted verbatim so callers may supply either complete bodies
/// ending in `0x0B` or malformed bodies for fail-closed negative testing.
pub fn build_wasm32_i64_module_with_locals(
    arity: u8,
    locals_header: &[u8],
    body_ops: &[u8],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(32 + usize::from(arity) + locals_header.len() + body_ops.len());
    out.extend_from_slice(&WASM_MAGIC_VERSION);

    let mut type_sec = Vec::with_capacity(4 + usize::from(arity));
    type_sec.push(0x01);
    type_sec.push(FUNC_TYPE_TAG);
    encode_uleb128(u32::from(arity), &mut type_sec);
    for _ in 0..arity {
        type_sec.push(VALTYPE_I64);
    }
    type_sec.push(0x01);
    type_sec.push(VALTYPE_I64);
    push_section(&mut out, SEC_TYPE, &type_sec);

    let func_sec = [0x01u8, 0x00u8];
    push_section(&mut out, SEC_FUNCTION, &func_sec);

    let export_sec = [0x01u8, 0x01u8, b'f', EXPORT_KIND_FUNC, 0x00u8];
    push_section(&mut out, SEC_EXPORT, &export_sec);

    let body_len = locals_header.len() + body_ops.len();
    let mut code_sec = Vec::with_capacity(6 + body_len);
    code_sec.push(0x01);
    let body_len_u32 = u32::try_from(body_len).expect("function body fits in u32");
    encode_uleb128(body_len_u32, &mut code_sec);
    code_sec.extend_from_slice(locals_header);
    code_sec.extend_from_slice(body_ops);
    push_section(&mut out, SEC_CODE, &code_sec);

    out
}

/// Build a valid Wasm32 MVP binary exporting function `"f": (i64^arity) -> i64`
/// with zero declared extra locals.
pub fn build_wasm32_i64_module(arity: u8, body_ops: &[u8]) -> Vec<u8> {
    build_wasm32_i64_module_with_locals(arity, &[0x00], body_ops)
}

fn parse_type_section(sec: &[u8]) -> Result<Vec<u8>, String> {
    let mut pos = 0usize;
    let count = decode_uleb128(sec, &mut pos)? as usize;
    let mut arities = Vec::with_capacity(count);
    for _ in 0..count {
        let tag = *sec
            .get(pos)
            .ok_or_else(|| "truncated type section entry".to_string())?;
        pos += 1;
        if tag != FUNC_TYPE_TAG {
            return Err(format!("expected func type tag 0x60, got 0x{:02x}", tag));
        }
        let param_count = decode_uleb128(sec, &mut pos)?;
        let arity = u8::try_from(param_count)
            .map_err(|_| format!("function arity {} exceeds u8 max", param_count))?;
        for _ in 0..param_count {
            let ty = *sec
                .get(pos)
                .ok_or_else(|| "truncated param valtype in type section".to_string())?;
            pos += 1;
            if ty != VALTYPE_I64 {
                return Err(format!("unsupported param valtype 0x{:02x} (expected i64)", ty));
            }
        }
        let result_count = decode_uleb128(sec, &mut pos)?;
        if result_count != 1 {
            return Err(format!("expected exactly 1 i64 result, got {}", result_count));
        }
        let rty = *sec
            .get(pos)
            .ok_or_else(|| "truncated result valtype in type section".to_string())?;
        pos += 1;
        if rty != VALTYPE_I64 {
            return Err(format!("unsupported result valtype 0x{:02x} (expected i64)", rty));
        }
        arities.push(arity);
    }
    if pos != sec.len() {
        return Err("trailing bytes in Type section".to_string());
    }
    Ok(arities)
}

fn parse_function_section(sec: &[u8]) -> Result<Vec<usize>, String> {
    let mut pos = 0usize;
    let count = decode_uleb128(sec, &mut pos)? as usize;
    let mut type_indices = Vec::with_capacity(count);
    for _ in 0..count {
        let idx = decode_uleb128(sec, &mut pos)? as usize;
        type_indices.push(idx);
    }
    if pos != sec.len() {
        return Err("trailing bytes in Function section".to_string());
    }
    Ok(type_indices)
}

fn decode_code_section(sec: &[u8]) -> Result<(Vec<WasmValType>, Vec<WasmOp>), String> {
    let mut pos = 0usize;
    let func_count = decode_uleb128(sec, &mut pos)?;
    if func_count != 1 {
        return Err(format!("expected exactly 1 function body, got {}", func_count));
    }
    let body_size = decode_uleb128(sec, &mut pos)? as usize;
    let body_end = pos
        .checked_add(body_size)
        .ok_or_else(|| "function body size overflow".to_string())?;
    if body_end > sec.len() {
        return Err("function body truncated past Code section end".to_string());
    }
    if body_end != sec.len() {
        return Err("trailing bytes after function body in Code section".to_string());
    }

    let body = &sec[pos..body_end];
    let mut bpos = 0usize;
    let local_decl_count = decode_uleb128(body, &mut bpos)?;
    if local_decl_count > MAX_DECLARED_LOCALS {
        return Err(format!(
            "local declaration group count {} exceeds limit {}",
            local_decl_count, MAX_DECLARED_LOCALS
        ));
    }

    let mut declared_locals = Vec::new();
    let mut total_locals: u32 = 0;
    for _ in 0..local_decl_count {
        let count = decode_uleb128(body, &mut bpos)?;
        let vt_byte = *body
            .get(bpos)
            .ok_or_else(|| "truncated local declaration valtype".to_string())?;
        bpos += 1;
        let vt = parse_valtype(vt_byte)?;
        total_locals = total_locals
            .checked_add(count)
            .ok_or_else(|| "declared local count overflow".to_string())?;
        if total_locals > MAX_DECLARED_LOCALS {
            return Err(format!(
                "total declared locals {} exceeds limit {}",
                total_locals, MAX_DECLARED_LOCALS
            ));
        }
        declared_locals.reserve(count as usize);
        for _ in 0..count {
            declared_locals.push(vt);
        }
    }

    let mut ops = Vec::new();
    let mut saw_end = false;
    while bpos < body.len() {
        let opcode = body[bpos];
        bpos += 1;
        match opcode {
            OP_LOCAL_GET => {
                let idx = decode_uleb128(body, &mut bpos)?;
                ops.push(WasmOp::LocalGet(idx));
            }
            OP_LOCAL_SET => {
                let idx = decode_uleb128(body, &mut bpos)?;
                ops.push(WasmOp::LocalSet(idx));
            }
            OP_LOCAL_TEE => {
                let idx = decode_uleb128(body, &mut bpos)?;
                ops.push(WasmOp::LocalTee(idx));
            }
            OP_I64_CONST => {
                let val = decode_sleb128_i64(body, &mut bpos)?;
                ops.push(WasmOp::I64Const(val));
            }
            OP_I64_ADD => ops.push(WasmOp::I64Add),
            OP_I64_SUB => ops.push(WasmOp::I64Sub),
            OP_I64_MUL => ops.push(WasmOp::I64Mul),
            OP_I64_AND => ops.push(WasmOp::I64And),
            OP_I64_OR => ops.push(WasmOp::I64Or),
            OP_I64_XOR => ops.push(WasmOp::I64Xor),
            OP_I64_SHL => ops.push(WasmOp::I64Shl),
            OP_I64_SHR_U => ops.push(WasmOp::I64ShrU),
            OP_END => {
                ops.push(WasmOp::End);
                saw_end = true;
                break;
            }
            other => {
                return Err(format!("unknown or unsupported Wasm32 opcode 0x{:02x}", other));
            }
        }
    }

    if !saw_end {
        return Err("missing 0x0B end opcode in function body".to_string());
    }
    if bpos != body.len() {
        return Err(format!(
            "trailing {} byte(s) after 0x0B end opcode",
            body.len() - bpos
        ));
    }
    Ok((declared_locals, ops))
}

fn local_op_index(op: WasmOp) -> Option<u32> {
    match op {
        WasmOp::LocalGet(idx) | WasmOp::LocalSet(idx) | WasmOp::LocalTee(idx) => Some(idx),
        _ => None,
    }
}

/// Parse a Wasm32 MVP binary module and decode its Code section (`id = 10`).
pub fn decode_wasm32_body(wasm_bytes: &[u8]) -> Result<DecodedWasmBody, String> {
    if wasm_bytes.len() < WASM_MAGIC_VERSION.len() {
        return Err("Wasm32 binary shorter than 8-byte header".to_string());
    }
    if wasm_bytes[..8] != WASM_MAGIC_VERSION {
        return Err("invalid Wasm32 magic or version header".to_string());
    }

    let mut pos = 8usize;
    let mut type_arities: Option<Vec<u8>> = None;
    let mut func_types: Option<Vec<usize>> = None;
    let mut decoded_code: Option<(Vec<WasmValType>, Vec<WasmOp>)> = None;

    while pos < wasm_bytes.len() {
        let sec_id = wasm_bytes[pos];
        pos += 1;
        if sec_id > SEC_MAX_MVP {
            return Err(format!("invalid Wasm32 MVP section id {}", sec_id));
        }
        let sec_len = decode_uleb128(wasm_bytes, &mut pos)? as usize;
        let sec_end = pos
            .checked_add(sec_len)
            .ok_or_else(|| "Wasm32 section length overflow".to_string())?;
        if sec_end > wasm_bytes.len() {
            return Err(format!("truncated Wasm32 section id {}", sec_id));
        }
        let sec = &wasm_bytes[pos..sec_end];
        pos = sec_end;

        match sec_id {
            SEC_CUSTOM => {}
            SEC_TYPE => {
                if type_arities.is_some() {
                    return Err("duplicate Type section".to_string());
                }
                type_arities = Some(parse_type_section(sec)?);
            }
            SEC_FUNCTION => {
                if func_types.is_some() {
                    return Err("duplicate Function section".to_string());
                }
                func_types = Some(parse_function_section(sec)?);
            }
            SEC_CODE => {
                if decoded_code.is_some() {
                    return Err("duplicate Code section".to_string());
                }
                decoded_code = Some(decode_code_section(sec)?);
            }
            _ => {}
        }
    }

    let (declared_locals, ops) =
        decoded_code.ok_or_else(|| "missing Code section (id=10)".to_string())?;

    let arity = match (type_arities, func_types) {
        (Some(arities), Some(ftypes)) => {
            let type_idx = *ftypes
                .first()
                .ok_or_else(|| "Function section has no entries".to_string())?;
            let a = *arities
                .get(type_idx)
                .ok_or_else(|| format!("function type index {} out of bounds", type_idx))?;
            let total_locals = u64::from(a) + (declared_locals.len() as u64);
            for op in &ops {
                if let Some(idx) = local_op_index(*op) {
                    if u64::from(idx) >= total_locals {
                        return Err(format!(
                            "local index {} out of bounds for {} total locals (arity={})",
                            idx, total_locals, a
                        ));
                    }
                    let vt = if u64::from(idx) < u64::from(a) {
                        WasmValType::I64
                    } else {
                        declared_locals[(idx as usize) - usize::from(a)]
                    };
                    if vt != WasmValType::I64 {
                        return Err(format!(
                            "local index {} has type {:?}, unsupported in i64 op",
                            idx, vt
                        ));
                    }
                }
            }
            a
        }
        (None, None) => {
            if !declared_locals.is_empty() {
                return Err(
                    "declared locals require Type/Function sections to determine arity".to_string(),
                );
            }
            let mut max_needed: u32 = 0;
            for op in &ops {
                if let Some(idx) = local_op_index(*op) {
                    let needed = idx
                        .checked_add(1)
                        .ok_or_else(|| "local index overflow".to_string())?;
                    if needed > max_needed {
                        max_needed = needed;
                    }
                }
            }
            u8::try_from(max_needed)
                .map_err(|_| format!("inferred arity {} exceeds u8 max", max_needed))?
        }
        _ => {
            return Err("incomplete Type/Function section metadata".to_string());
        }
    };

    Ok(DecodedWasmBody {
        arity,
        declared_locals,
        ops,
    })
}

fn pop_operand(stack: &mut Vec<String>, op_name: &str) -> Result<String, String> {
    stack
        .pop()
        .ok_or_else(|| format!("stack underflow on {}", op_name))
}

fn exec_binop(stack: &mut Vec<String>, op_name: &str, smt_op: &str) -> Result<(), String> {
    let rhs = pop_operand(stack, op_name)?;
    let lhs = pop_operand(stack, op_name)?;
    stack.push(format!("({} {} {})", smt_op, lhs, rhs));
    Ok(())
}

fn exec_shift(stack: &mut Vec<String>, op_name: &str, smt_op: &str) -> Result<(), String> {
    let rhs = pop_operand(stack, op_name)?;
    let lhs = pop_operand(stack, op_name)?;
    stack.push(format!(
        "({} {} (bvand {} #x000000000000003f))",
        smt_op, lhs, rhs
    ));
    Ok(())
}

fn get_i64_local(local_env: &[Option<String>], idx: u32) -> Result<String, String> {
    let slot = local_env
        .get(idx as usize)
        .ok_or_else(|| format!("local index {} out of bounds", idx))?;
    slot.clone()
        .ok_or_else(|| format!("local index {} is non-i64", idx))
}

fn bind_i64_local(
    local_env: &mut [Option<String>],
    ssa_defs: &mut String,
    ssa_counter: &mut usize,
    idx: u32,
    expr: String,
) -> Result<String, String> {
    let slot = local_env
        .get_mut(idx as usize)
        .ok_or_else(|| format!("local index {} out of bounds", idx))?;
    if slot.is_none() {
        return Err(format!("local index {} is non-i64", idx));
    }
    let sym = format!("s{}", *ssa_counter);
    *ssa_counter += 1;
    ssa_defs.push_str(&format!(
        "(declare-const {} (_ BitVec 64))\n(assert (= {} {}))\n",
        sym, sym, expr
    ));
    *slot = Some(sym.clone());
    Ok(sym)
}

/// Symbolically execute decoded Wasm32 bytecode into SMT-LIB2 `QF_BV`.
pub fn emit_wasm32_tv_smt2(wasm_bytes: &[u8], spec_expr: &str) -> Result<String, String> {
    let trimmed_spec = spec_expr.trim();
    if trimmed_spec.is_empty() {
        return Err("empty spec_expr".to_string());
    }

    let decoded = decode_wasm32_body(wasm_bytes)?;
    let mut local_env: Vec<Option<String>> =
        Vec::with_capacity(usize::from(decoded.arity) + decoded.declared_locals.len());
    for i in 0..decoded.arity {
        local_env.push(Some(format!("p{}", i)));
    }
    for vt in &decoded.declared_locals {
        if *vt == WasmValType::I64 {
            local_env.push(Some("#x0000000000000000".to_string()));
        } else {
            local_env.push(None);
        }
    }

    let mut stack: Vec<String> = Vec::new();
    let mut ssa_defs = String::new();
    let mut ssa_counter = 0usize;
    let mut finished = false;

    for op in &decoded.ops {
        match *op {
            WasmOp::LocalGet(idx) => {
                let sym = get_i64_local(&local_env, idx)?;
                stack.push(sym);
            }
            WasmOp::LocalSet(idx) => {
                let val = pop_operand(&mut stack, "local.set")?;
                let bound = bind_i64_local(&mut local_env, &mut ssa_defs, &mut ssa_counter, idx, val)?;
                debug_assert!(!bound.is_empty());
            }
            WasmOp::LocalTee(idx) => {
                let val = pop_operand(&mut stack, "local.tee")?;
                let sym = bind_i64_local(&mut local_env, &mut ssa_defs, &mut ssa_counter, idx, val)?;
                stack.push(sym);
            }
            WasmOp::I64Const(val) => {
                let bits = val as u64;
                stack.push(format!("#x{:016x}", bits));
            }
            WasmOp::I64Add => exec_binop(&mut stack, "i64.add", "bvadd")?,
            WasmOp::I64Sub => exec_binop(&mut stack, "i64.sub", "bvsub")?,
            WasmOp::I64Mul => exec_binop(&mut stack, "i64.mul", "bvmul")?,
            WasmOp::I64And => exec_binop(&mut stack, "i64.and", "bvand")?,
            WasmOp::I64Or => exec_binop(&mut stack, "i64.or", "bvor")?,
            WasmOp::I64Xor => exec_binop(&mut stack, "i64.xor", "bvxor")?,
            WasmOp::I64Shl => exec_shift(&mut stack, "i64.shl", "bvshl")?,
            WasmOp::I64ShrU => exec_shift(&mut stack, "i64.shr_u", "bvlshr")?,
            WasmOp::End => {
                finished = true;
                break;
            }
        }
    }

    if !finished {
        return Err("missing 0x0B end opcode during symbolic execution".to_string());
    }
    if stack.len() != 1 {
        return Err(format!(
            "expected stack depth 1 at 0x0B end, got {}",
            stack.len()
        ));
    }

    let top = stack.pop().ok_or_else(|| "internal empty stack".to_string())?;
    let mut smt2 = String::with_capacity(192 + ssa_defs.len() + top.len() + trimmed_spec.len());
    smt2.push_str("(set-logic QF_BV)\n");
    for i in 0..decoded.arity {
        smt2.push_str(&format!("(declare-const p{} (_ BitVec 64))\n", i));
    }
    smt2.push_str(&ssa_defs);
    smt2.push_str(&format!("(assert (not (= {} {})))\n", top, trimmed_spec));
    smt2.push_str("(check-sat)\n");
    Ok(smt2)
}

fn z3_candidates() -> Vec<String> {
    let mut out = Vec::with_capacity(3);
    if let Ok(env_bin) = std::env::var("Z3_BIN") {
        let trimmed = env_bin.trim();
        if !trimmed.is_empty() {
            out.push(trimmed.to_string());
        }
    }
    out.push("z3".to_string());
    out.push("/usr/bin/z3".to_string());
    out
}

fn run_z3_smt2(smt2: &str) -> Result<(TvVerdict, String, String), String> {
    let mut last_err = String::new();
    for bin in z3_candidates() {
        let spawn = Command::new(&bin)
            .args(["-smt2", "-in"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn();
        let mut child = match spawn {
            Ok(c) => c,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                last_err = format!("{} not found", bin);
                continue;
            }
            Err(e) => return Err(format!("failed to spawn {}: {}", bin, e)),
        };

        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(smt2.as_bytes())
                .map_err(|e| format!("failed writing SMT-LIB2 to {}: {}", bin, e))?;
        }
        let output = child
            .wait_with_output()
            .map_err(|e| format!("failed waiting for {}: {}", bin, e))?;
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        if !output.status.success() {
            return Err(format!(
                "z3 ({}) exited {}: stderr={} stdout={}",
                bin,
                output.status,
                stderr.trim(),
                stdout.trim()
            ));
        }

        let first_line = stdout
            .lines()
            .map(str::trim)
            .find(|line| !line.is_empty())
            .ok_or_else(|| format!("z3 ({}) produced empty output", bin))?;
        let verdict = match first_line {
            "unsat" => TvVerdict::Unsat,
            "sat" => TvVerdict::Sat,
            other => return Err(format!("unexpected z3 verdict: {}", other)),
        };
        return Ok((verdict, stdout, bin));
    }
    Err(format!("no usable z3 executable found ({})", last_err))
}

/// Byte-decode a Wasm32 MVP module and verify equivalence against `spec_expr` via live Z3.
pub fn verify_wasm32_bytes_z3(
    wasm_bytes: &[u8],
    spec_expr: &str,
) -> Result<Wasm32TvReceipt, String> {
    let decoded = decode_wasm32_body(wasm_bytes)?;
    let smt2 = emit_wasm32_tv_smt2(wasm_bytes, spec_expr)?;
    let smt2_bytes = smt2.len();
    let (verdict, raw_output, z3_bin) = run_z3_smt2(&smt2)?;
    Ok(Wasm32TvReceipt {
        verdict,
        raw_output,
        smt2_bytes,
        op_count: decoded.ops.len(),
        arity: decoded.arity,
        z3_bin,
    })
}
