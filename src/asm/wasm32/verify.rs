//! `WASM32` module section encoder and zero-import verifier.

use crate::asm::backend_common::mal_bin;
use crate::ir::util::{WASM_MAGIC, WASM_MAGIC_VERSION, WASM_VERSION, read_uleb128};
use crate::ir::{DangerSignal, ElemTy};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WasmSummary {
    pub function_count: usize,
    pub export_name: String,
    pub code_bytes_len: usize,
    pub has_memory: bool,
    pub has_simd128: bool,
}

pub(super) fn push_uleb128(out: &mut Vec<u8>, mut val: usize) {
    loop {
        let mut b = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            b |= 0x80;
        }
        out.push(b);
        if val == 0 {
            break;
        }
    }
}

pub(super) fn push_sleb128(out: &mut Vec<u8>, mut val: i64) {
    loop {
        let b = (val & 0x7F) as u8;
        val >>= 7;
        let done = (val == 0 && (b & 0x40) == 0) || (val == -1 && (b & 0x40) != 0);
        out.push(if done { b } else { b | 0x80 });
        if done {
            break;
        }
    }
}

pub(super) fn push_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    push_uleb128(out, payload.len());
    out.extend_from_slice(payload);
}

pub(super) const fn wasm_valtype(ty: ElemTy) -> u8 {
    match ty {
        ElemTy::F32 => 0x7D,
        ElemTy::I64 | ElemTy::U64 => 0x7E,
        _ => 0x7F,
    }
}

pub(super) fn assemble_wasm_module(
    sym_name: &str,
    param_tys: &[u8],
    result_tys: &[u8],
    body_code: &[u8],
) -> (Vec<u8>, usize) {
    let mut type_sec = vec![0x01, 0x60];
    push_uleb128(&mut type_sec, param_tys.len());
    type_sec.extend_from_slice(param_tys);
    push_uleb128(&mut type_sec, result_tys.len());
    type_sec.extend_from_slice(result_tys);

    let mut export_sec = b"\x02\x06memory\x02\x00".to_vec();
    push_uleb128(&mut export_sec, sym_name.len());
    export_sec.extend_from_slice(sym_name.as_bytes());
    export_sec.extend_from_slice(&[0x00, 0x00]);

    // 32 i64 (GPR), 32 v128, 2 i32, 64 i64 (stack slots).
    const LOCALS: [u8; 9] = [0x04, 32, 0x7E, 32, 0x7B, 2, 0x7F, 64, 0x7E];
    let mut code_sec = vec![0x01];
    push_uleb128(&mut code_sec, LOCALS.len() + body_code.len());
    let instr_rel = code_sec.len() + LOCALS.len();
    code_sec.extend_from_slice(&LOCALS);
    code_sec.extend_from_slice(body_code);

    let mut wasm = Vec::with_capacity(64 + code_sec.len());
    wasm.extend_from_slice(&WASM_MAGIC_VERSION);
    push_section(&mut wasm, 1, &type_sec);
    push_section(&mut wasm, 3, &[0x01, 0x00]);
    push_section(&mut wasm, 5, &[0x01, 0x00, 0x01]);
    push_section(&mut wasm, 7, &export_sec);
    wasm.push(10);
    push_uleb128(&mut wasm, code_sec.len());
    let code_offset = wasm.len() + instr_rel;
    wasm.extend_from_slice(&code_sec);
    (wasm, code_offset)
}

pub fn verify_wasm_module(bytes: &[u8]) -> Result<WasmSummary, DangerSignal> {
    if bytes.len() < 8 || bytes[0..4] != WASM_MAGIC || bytes[4..8] != WASM_VERSION {
        return Err(mal_bin("invalid WASM32 magic or version header"));
    }
    let (mut pos, mut function_count, mut code_bytes_len) = (8usize, 0usize, 0usize);
    let (mut export_name, mut has_memory, mut has_simd128) = (String::new(), false, false);
    while pos < bytes.len() {
        let sec_id = bytes[pos];
        pos += 1;
        let sec_len = read_uleb128(bytes, &mut pos)?;
        let sec_end = pos
            .checked_add(sec_len)
            .ok_or_else(|| mal_bin("WASM32 section length overflow"))?;
        let sec = bytes
            .get(pos..sec_end)
            .ok_or_else(|| mal_bin("WASM32 section truncated past EOF"))?;
        match sec_id {
            2 => return Err(mal_bin("WASM32 module must have zero imports")),
            3 => function_count = read_uleb128(sec, &mut 0usize)?,
            5 => has_memory = true,
            7 => {
                let mut sp = 0usize;
                for _ in 0..read_uleb128(sec, &mut sp)? {
                    let slen = read_uleb128(sec, &mut sp)?;
                    let nb = sec
                        .get(sp..sp + slen)
                        .ok_or_else(|| mal_bin("truncated WASM32 export name"))?;
                    sp += slen;
                    let kind = *sec
                        .get(sp)
                        .ok_or_else(|| mal_bin("truncated WASM32 export kind"))?;
                    sp += 1;
                    let _ = read_uleb128(sec, &mut sp)?;
                    if kind == 0x00 && export_name.is_empty() {
                        export_name = std::str::from_utf8(nb)
                            .map_err(|_| mal_bin("non-utf8 WASM32 export name"))?
                            .to_owned();
                    }
                }
            }
            10 => {
                code_bytes_len = sec.len();
                has_simd128 = sec.contains(&0xFD);
            }
            _ => {}
        }
        pos = sec_end;
    }
    if function_count == 0 || code_bytes_len == 0 || export_name.is_empty() {
        return Err(mal_bin("incomplete WASM32 module sections"));
    }
    Ok(WasmSummary {
        function_count,
        export_name,
        code_bytes_len,
        has_memory,
        has_simd128,
    })
}
