//! Shared cryptographic digest, ELF64/WASM32 container constants, and checked
//! little-endian binary readers shared across `zero-asm`, `zero-tcb`, and `zero-cli`.

use std::collections::BTreeSet;
use std::fmt::Write;

use crate::ir::lattice::{NodeId, ReducedState, RegionId, ValueDomain};
use crate::ir::rvsdg::{ElemTy, Function, Node, Op};
use crate::ir::witness::{DangerSignal, ParallelMove, PhysReg};

/// Byte width of one function pointer slot in the System V host dispatch table.
pub const HOST_TABLE_SLOT_BYTES: u64 = 8;
/// Exclusive upper bound (`2^31`) for signed 32-bit `disp32` host-table offsets.
pub const MAX_HOST_DISP32: u64 = 1u64 << 31;

/// Standard 4-byte ELF identification magic (`\x7fELF`).
pub const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];
/// ELF 64-bit class (`ELFCLASS64`).
pub const ELF_CLASS_64: u8 = 2;
/// ELF little-endian data encoding (`ELFDATA2LSB`).
pub const ELF_DATA_LSB: u8 = 1;
/// ELF relocatable object type (`ET_REL`).
pub const ET_REL: u16 = 1;
/// ELF executable file type (`ET_EXEC`).
pub const ET_EXEC: u16 = 2;
/// ELF machine code for AMD64 / x86_64 (`EM_X86_64`).
pub const EM_X86_64: u16 = 62;
/// ELF machine code for AArch64 (`EM_AARCH64`).
pub const EM_AARCH64: u16 = 183;
/// ELF loadable segment program header type (`PT_LOAD`).
pub const PT_LOAD: u32 = 1;
/// ELF stack permissions program header type (`PT_GNU_STACK`).
pub const PT_GNU_STACK: u32 = 0x6474_E551;
/// ELF segment executable permission bit (`PF_X`).
pub const PF_X: u32 = 1;
/// ELF segment writable permission bit (`PF_W`).
pub const PF_W: u32 = 2;
/// ELF segment readable permission bit (`PF_R`).
pub const PF_R: u32 = 4;
/// ELF section type for program-defined data (`SHT_PROGBITS`).
pub const SHT_PROGBITS: u32 = 1;
/// ELF section writable flag (`SHF_WRITE`).
pub const SHF_WRITE: u64 = 1;
/// ELF section allocated in memory flag (`SHF_ALLOC`).
pub const SHF_ALLOC: u64 = 2;
/// ELF section executable instructions flag (`SHF_EXECINSTR`).
pub const SHF_EXECINSTR: u64 = 4;

/// WebAssembly binary magic header (`\0asm`).
pub const WASM_MAGIC: [u8; 4] = [0x00, b'a', b's', b'm'];
/// WebAssembly binary version 1 (`0x01 0x00 0x00 0x00`).
pub const WASM_VERSION: [u8; 4] = [0x01, 0x00, 0x00, 0x00];
/// Combined 8-byte WebAssembly magic + version 1 preamble.
pub const WASM_MAGIC_VERSION: [u8; 8] = [0x00, b'a', b's', b'm', 0x01, 0x00, 0x00, 0x00];

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

/// Computes the raw 32-byte FIPS 180-4 SHA-256 digest of `data`.
#[must_use]
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, word) in w[..16].iter_mut().enumerate() {
            let b = i * 4;
            *word = u32::from_be_bytes([chunk[b], chunk[b + 1], chunk[b + 2], chunk[b + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (acc, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *acc = acc.wrapping_add(delta);
        }
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Computes the lowercase 64-character hexadecimal FIPS 180-4 SHA-256 digest of `data`.
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    let digest = sha256_bytes(data);
    let mut out = String::with_capacity(64);
    for b in digest {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn read_le_bytes<const N: usize>(
    bytes: &[u8],
    off: usize,
    ty_name: &str,
) -> Result<[u8; N], DangerSignal> {
    let end = off
        .checked_add(N)
        .ok_or_else(|| DangerSignal::MalformedBinary {
            detail: format!("{ty_name} offset overflow"),
        })?;
    let slice = bytes
        .get(off..end)
        .ok_or_else(|| DangerSignal::MalformedBinary {
            detail: format!("truncated {ty_name} at offset {off}"),
        })?;
    let mut out = [0u8; N];
    out.copy_from_slice(slice);
    Ok(out)
}

/// Reads a little-endian `u16` at `off`, returning `MalformedBinary` on truncation.
pub fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16, DangerSignal> {
    read_le_bytes::<2>(bytes, off, "u16").map(u16::from_le_bytes)
}

/// Reads a little-endian `u32` at `off`, returning `MalformedBinary` on truncation.
pub fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, DangerSignal> {
    read_le_bytes::<4>(bytes, off, "u32").map(u32::from_le_bytes)
}

/// Reads a little-endian `u64` at `off`, returning `MalformedBinary` on truncation.
pub fn read_u64_le(bytes: &[u8], off: usize) -> Result<u64, DangerSignal> {
    read_le_bytes::<8>(bytes, off, "u64").map(u64::from_le_bytes)
}

/// Reads an unsigned LEB128 integer at `*pos` and advances `*pos`.
pub fn read_uleb128(bytes: &[u8], pos: &mut usize) -> Result<usize, DangerSignal> {
    let mut result = 0usize;
    let mut shift = 0u32;
    loop {
        let byte = *bytes
            .get(*pos)
            .ok_or_else(|| DangerSignal::MalformedBinary {
                detail: "truncated LEB128 in WASM32 module".to_owned(),
            })?;
        *pos += 1;
        result |= usize::from(byte & 0x7F).checked_shl(shift).ok_or_else(|| {
            DangerSignal::MalformedBinary {
                detail: "LEB128 shift overflow in WASM32 module".to_owned(),
            }
        })?;
        if (byte & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
        if shift >= 35 {
            return Err(DangerSignal::MalformedBinary {
                detail: "overlong LEB128 in WASM32 module".to_owned(),
            });
        }
    }
}

/// Sequentializes simultaneous register transfers (`dst <- src`), breaking
/// permutation cycles using `scratch` (which must not alias any move operand).
#[must_use]
pub fn sequentialize_parallel_moves(moves: &[ParallelMove], scratch: PhysReg) -> Vec<ParallelMove> {
    let mut pending: Vec<ParallelMove> = moves.iter().copied().filter(|m| m.dst != m.src).collect();
    let mut ordered = Vec::with_capacity(pending.len() + 2);

    while !pending.is_empty() {
        if let Some(pos) = pending
            .iter()
            .position(|m| pending.iter().all(|other| other.src != m.dst))
        {
            ordered.push(pending.remove(pos));
            continue;
        }
        let first = pending[0];
        ordered.push(ParallelMove {
            dst: scratch,
            src: first.src,
        });
        let saved_src = first.src;
        for m in &mut pending {
            if m.src == saved_src {
                m.src = scratch;
            }
        }
    }
    ordered
}

/// Convenience wrapper for `sequentialize_parallel_moves` from `(dst, src)` pairs.
#[must_use]
pub fn sequentialize_move_pairs(
    moves: &[(PhysReg, PhysReg)],
    scratch: PhysReg,
) -> Vec<ParallelMove> {
    let packed: Vec<ParallelMove> = moves
        .iter()
        .map(|&(dst, src)| ParallelMove { dst, src })
        .collect();
    sequentialize_parallel_moves(&packed, scratch)
}

/// Computes `op_tag * 8` as a signed non-negative `disp32` (`< 2^31`), failing closed on overflow.
pub fn checked_host_table_disp32(op_tag: usize) -> Result<u32, DangerSignal> {
    let disp = u64::try_from(op_tag)
        .ok()
        .and_then(|tag| tag.checked_mul(HOST_TABLE_SLOT_BYTES))
        .ok_or_else(|| DangerSignal::MalformedBinary {
            detail: "host_call op_tag * 8 arithmetic overflow".to_owned(),
        })?;
    if disp >= MAX_HOST_DISP32 {
        return Err(DangerSignal::MalformedBinary {
            detail: format!("host_call disp32 {disp} exceeds 2^31 signed displacement bound"),
        });
    }
    u32::try_from(disp).map_err(|_| DangerSignal::MalformedBinary {
        detail: "host_call disp32 conversion overflow".to_owned(),
    })
}

/// Derives a tight `[0, min(dx.hi, dd.hi - 1)]` range for Euclidean remainder
/// patterns `x - (x / d) * d` when `x >= 0`, `d >= 1`, and intermediate widths do not wrap.
#[must_use]
pub fn euclidean_rem_range(
    func: &Function,
    state: &ReducedState,
    node: &Node,
) -> Option<ValueDomain> {
    if !node.ty.is_int() || node.ty == ElemTy::Bool {
        return None;
    }
    let Op::Sub(x, prod) = node.op else {
        return None;
    };
    let prod_node = func.nodes.get(prod)?;
    if !prod_node.ty.is_int() || prod_node.ty == ElemTy::Bool {
        return None;
    }
    let Op::Mul(m1, m2) = prod_node.op else {
        return None;
    };
    let match_div = |cand_div: NodeId, cand_d: NodeId| -> Option<(NodeId, &Node)> {
        let div_node = func.nodes.get(cand_div)?;
        let Op::Div(qx, qd) = div_node.op else {
            return None;
        };
        if qx == x && qd == cand_d {
            Some((cand_d, div_node))
        } else {
            None
        }
    };
    let (d, div_node) = match_div(m1, m2).or_else(|| match_div(m2, m1))?;
    if !div_node.ty.is_int() || div_node.ty == ElemTy::Bool {
        return None;
    }
    let dx = state.domain(x);
    let dd = state.domain(d);
    if dx.is_empty() || dd.is_empty() || dx.lo < 0 || dd.lo < 1 {
        return None;
    }
    let nat = node.ty.natural_domain();
    let div_nat = div_node.ty.natural_domain();
    let prod_nat = prod_node.ty.natural_domain();
    if dx.hi > nat.hi || dx.hi > div_nat.hi || dd.hi > div_nat.hi || dx.hi > prod_nat.hi {
        return None;
    }
    Some(ValueDomain::range(0, dx.hi.min(dd.hi - 1)))
}

/// Returns `true` iff `guard_id` is a valid proof-guard node in `func`.
#[must_use]
pub fn is_valid_guard_node(func: &Function, guard_id: NodeId) -> bool {
    let Some(node) = func.nodes.get(guard_id) else {
        return false;
    };
    matches!(
        node.op,
        Op::BoundsCheck { .. }
            | Op::SafetyAssert { .. }
            | Op::CheckGen { .. }
            | Op::Cmp(..)
            | Op::Gamma { .. }
            | Op::RegionArg { .. }
    ) || (node.ty == ElemTy::Bool
        && matches!(
            node.op,
            Op::BitAnd(..) | Op::BitOr(..) | Op::BitNot(..) | Op::Select { .. } | Op::Cast { .. }
        ))
}

/// Returns `true` iff `id` is a non-constant integer (non-Bool) DBM variable.
#[must_use]
pub fn is_dbm_int_var(func: &Function, id: NodeId) -> bool {
    func.nodes
        .get(id)
        .is_some_and(|n| n.ty.is_int() && n.ty != ElemTy::Bool && !matches!(n.op, Op::ConstInt(_)))
}

/// Resolves a loop-invariant integer constant inside `Op::Theta` `body` using
/// caller-supplied passthrough unwrapping and constant resolution callbacks.
#[must_use]
pub fn resolve_theta_const_with<U, R>(
    func: &Function,
    body: RegionId,
    inputs: &[NodeId],
    nid: NodeId,
    unwrap_node: U,
    resolve_const: R,
) -> Option<i128>
where
    U: Fn(NodeId) -> NodeId,
    R: Fn(RegionId, NodeId) -> Option<i128>,
{
    let nid = unwrap_node(nid);
    let node = func.nodes.get(nid)?;
    if let Op::RegionArg { region, index } = node.op
        && region == body
    {
        let body_reg = func.regions.get(body)?;
        let back_ok = body_reg
            .results
            .get(1 + index)
            .is_some_and(|&r| unwrap_node(r) == nid);
        if back_ok && let Some(&parent_in) = inputs.get(index) {
            return resolve_const(func.nodes[parent_in].region, parent_in);
        }
        return None;
    }
    resolve_const(body, nid)
}

/// Resolves a loop-invariant integer constant inside `Op::Theta` `body` without passthrough unwrapping.
#[must_use]
pub fn resolve_theta_const<R>(
    func: &Function,
    body: RegionId,
    inputs: &[NodeId],
    nid: NodeId,
    resolve_const: R,
) -> Option<i128>
where
    R: Fn(RegionId, NodeId) -> Option<i128>,
{
    resolve_theta_const_with(func, body, inputs, nid, |id| id, resolve_const)
}

/// Returns `true` iff `nid` provably evaluates to a boolean (`0` or `1`) value.
#[must_use]
pub fn is_bool_expr_with_domain(
    func: &Function,
    nid: NodeId,
    domain_of: impl FnOnce(ElemTy) -> ValueDomain,
) -> bool {
    let Some(node) = func.nodes.get(nid) else {
        return false;
    };
    if node.ty == ElemTy::Bool || matches!(node.op, Op::Cmp(..)) {
        return true;
    }
    let dom = domain_of(node.ty);
    if !dom.is_empty() && dom.lo >= 0 && dom.hi <= 1 {
        return true;
    }
    if let Op::Cast { val, .. } = node.op
        && let Some(inner) = func.nodes.get(val)
    {
        return inner.ty == ElemTy::Bool || matches!(inner.op, Op::Cmp(..));
    }
    false
}

/// Unwraps a single `Op::Cast` layer if present and returns the inner `Op`.
#[must_use]
pub fn unwrap_cast_op(func: &Function, nid: NodeId) -> Option<&Op> {
    match &func.nodes.get(nid)?.op {
        Op::Cast { val, .. } => func.nodes.get(*val).map(|n| &n.op),
        op => Some(op),
    }
}

/// Resolves an integer constant directly or through a single `Op::Cast`.
#[must_use]
pub fn const_i64(func: &Function, nid: NodeId) -> Option<i64> {
    let node = func.nodes.get(nid)?;
    if let Op::ConstInt(c) = node.op {
        return Some(c);
    }
    if let Op::Cast { val, to, .. } = node.op
        && let Some(Op::ConstInt(c)) = func.nodes.get(val).map(|n| &n.op)
    {
        return Some(to.cast_i64(*c));
    }
    None
}

/// Collects all regions transitively reachable from `start` via `Gamma`/`Theta`.
#[must_use]
pub fn reachable_regions_from(func: &Function, start: RegionId) -> Vec<RegionId> {
    let mut visited = BTreeSet::new();
    let mut stack = vec![start];
    let mut order = Vec::new();
    while let Some(rid) = stack.pop() {
        if !visited.insert(rid) {
            continue;
        }
        order.push(rid);
        for &nid in &func.regions[rid].nodes {
            match &func.nodes[nid].op {
                Op::Gamma { branches, .. } => stack.extend(branches.iter().copied()),
                Op::Theta { body, .. } => stack.push(*body),
                _ => {}
            }
        }
    }
    order
}

/// Strips surrounding matching single or double quotes from a trimmed TOML string scalar.
#[must_use]
pub fn unquote_toml(s: &str) -> String {
    let t = s.trim();
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')))
    {
        t[1..t.len() - 1].to_owned()
    } else {
        t.to_owned()
    }
}
