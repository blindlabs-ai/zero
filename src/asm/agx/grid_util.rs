// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Pure type/operator mapping helpers shared by AGX RVSDG grid lowering and MSL emission.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use crate::ir::{BufAccess, CmpKind, ElemTy, Function};

use super::isa::{
    AGX_FMT_F32, AGX_FMT_I8, AGX_FMT_I16, AGX_FMT_U8, AGX_FMT_U16, AGX_FMT_U32, AGX_SR_GID_X,
    AGX_SR_GID_Y, AGX_SR_GID_Z, AGX_SR_GRID_SIZE_X, AGX_SR_GRID_SIZE_Y, AGX_SR_GRID_SIZE_Z,
    AGX_SR_LANE_ID, AGX_SR_LID_X, AGX_SR_LID_Y, AGX_SR_LID_Z, AGX_SR_SIMD_ID, AGX_SR_TG_ID_X,
    AGX_SR_TG_ID_Y, AGX_SR_TG_ID_Z, AGX_SR_TG_SIZE_X, AGX_SR_TG_SIZE_Y, AGX_SR_TG_SIZE_Z,
    AGX_SR_THREAD_IN_TG, FCMP_OEQ, FCMP_OGE, FCMP_OGT, FCMP_OLE, FCMP_OLT, FCMP_ONE, ICMP_EQ,
    ICMP_GES, ICMP_GEU, ICMP_GTS, ICMP_GTU, ICMP_LES, ICMP_LEU, ICMP_LTS, ICMP_LTU, ICMP_NE,
    encode_agx_mov,
};

pub const MSL_ATTR_GID: &str = "[[thread_position_in_grid]]";
pub const MSL_ATTR_LID: &str = "[[thread_position_in_threadgroup]]";
pub const MSL_ATTR_TGID: &str = "[[threadgroup_position_in_grid]]";
pub const MSL_ATTR_LANE_ID: &str = "[[thread_index_in_simdgroup]]";
pub const MSL_ATTR_SIMD_ID: &str = "[[simdgroup_index_in_threadgroup]]";
pub const MSL_ATTR_THREAD_IN_TG: &str = "[[thread_index_in_threadgroup]]";
pub const MSL_ATTR_TG_SIZE: &str = "[[threads_per_threadgroup]]";
pub const MSL_ATTR_GRID_SIZE: &str = "[[threads_per_grid]]";

/// Ordered Metal kernel parameter declarations for all 8 thread-hierarchy attributes.
pub(crate) const MSL_SR_PARAM_DECLS: &[(&str, &str)] = &[
    (MSL_ATTR_GID, "uint3 _gid [[thread_position_in_grid]]"),
    (MSL_ATTR_LID, "uint3 _lid [[thread_position_in_threadgroup]]"),
    (MSL_ATTR_TGID, "uint3 _tgid [[threadgroup_position_in_grid]]"),
    (MSL_ATTR_LANE_ID, "uint _lane_id [[thread_index_in_simdgroup]]"),
    (MSL_ATTR_SIMD_ID, "uint _simd_id [[simdgroup_index_in_threadgroup]]"),
    (MSL_ATTR_THREAD_IN_TG, "uint _thread_in_tg [[thread_index_in_threadgroup]]"),
    (MSL_ATTR_TG_SIZE, "uint3 _tg_size [[threads_per_threadgroup]]"),
    (MSL_ATTR_GRID_SIZE, "uint3 _grid_size [[threads_per_grid]]"),
];

/// Map a kernel scalar parameter name to its Apple G14X hardware special register
/// `(AGX_SR_*, msl_attr, msl_expr)`.
#[must_use]
pub fn param_name_to_agx_sr(name: &str) -> Option<(u8, &'static str, &'static str)> {
    match name {
        "gid" | "gid_x" | "gx" | "global_id" => Some((AGX_SR_GID_X, MSL_ATTR_GID, "_gid.x")),
        "gid_y" | "gy" => Some((AGX_SR_GID_Y, MSL_ATTR_GID, "_gid.y")),
        "gid_z" | "gz" => Some((AGX_SR_GID_Z, MSL_ATTR_GID, "_gid.z")),
        "tid" | "tid_x" | "lid_x" => Some((AGX_SR_LID_X, MSL_ATTR_LID, "_lid.x")),
        "tid_y" | "lid_y" => Some((AGX_SR_LID_Y, MSL_ATTR_LID, "_lid.y")),
        "tid_z" | "lid_z" => Some((AGX_SR_LID_Z, MSL_ATTR_LID, "_lid.z")),
        "tgid" | "tgid_x" | "tg_id_x" => Some((AGX_SR_TG_ID_X, MSL_ATTR_TGID, "_tgid.x")),
        "tgid_y" | "tg_id_y" => Some((AGX_SR_TG_ID_Y, MSL_ATTR_TGID, "_tgid.y")),
        "tgid_z" | "tg_id_z" => Some((AGX_SR_TG_ID_Z, MSL_ATTR_TGID, "_tgid.z")),
        "lane_id" | "simd_lane_id" => Some((AGX_SR_LANE_ID, MSL_ATTR_LANE_ID, "_lane_id")),
        "simd_id" | "simdgroup_id" => Some((AGX_SR_SIMD_ID, MSL_ATTR_SIMD_ID, "_simd_id")),
        "thread_in_tg" | "tidx" => {
            Some((AGX_SR_THREAD_IN_TG, MSL_ATTR_THREAD_IN_TG, "_thread_in_tg"))
        }
        "tg_size_x" | "ntid_x" => Some((AGX_SR_TG_SIZE_X, MSL_ATTR_TG_SIZE, "_tg_size.x")),
        "tg_size_y" | "ntid_y" => Some((AGX_SR_TG_SIZE_Y, MSL_ATTR_TG_SIZE, "_tg_size.y")),
        "tg_size_z" | "ntid_z" => Some((AGX_SR_TG_SIZE_Z, MSL_ATTR_TG_SIZE, "_tg_size.z")),
        "grid_size_x" => Some((AGX_SR_GRID_SIZE_X, MSL_ATTR_GRID_SIZE, "_grid_size.x")),
        "grid_size_y" => Some((AGX_SR_GRID_SIZE_Y, MSL_ATTR_GRID_SIZE, "_grid_size.y")),
        "grid_size_z" => Some((AGX_SR_GRID_SIZE_Z, MSL_ATTR_GRID_SIZE, "_grid_size.z")),
        _ => None,
    }
}

pub(crate) fn elem_ty_to_agx_fmt(ty: ElemTy) -> u8 {
    match ty {
        ElemTy::U8 | ElemTy::Bool => AGX_FMT_U8,
        ElemTy::I8 => AGX_FMT_I8,
        ElemTy::U16 => AGX_FMT_U16,
        ElemTy::I16 => AGX_FMT_I16,
        ElemTy::F32 | ElemTy::F64 => AGX_FMT_F32,
        _ => AGX_FMT_U32,
    }
}

pub(crate) fn cmp_to_agx_fcond(kind: CmpKind) -> u8 {
    match kind {
        CmpKind::Eq => FCMP_OEQ,
        CmpKind::Ne => FCMP_ONE,
        CmpKind::Lt | CmpKind::Ult => FCMP_OLT,
        CmpKind::Le | CmpKind::Ule => FCMP_OLE,
        CmpKind::Gt | CmpKind::Ugt => FCMP_OGT,
        CmpKind::Ge | CmpKind::Uge => FCMP_OGE,
    }
}

pub(crate) fn msl_elem_ty(ty: ElemTy) -> &'static str {
    match ty {
        ElemTy::I8 => "char",
        ElemTy::U8 => "uchar",
        ElemTy::I16 => "short",
        ElemTy::U16 => "ushort",
        ElemTy::I32 | ElemTy::I64 => "int",
        ElemTy::U32 | ElemTy::U64 | ElemTy::Bool => "uint",
        ElemTy::F32 | ElemTy::F64 => "float",
        ElemTy::Ptr | ElemTy::MemToken => "uint",
    }
}

pub(crate) fn cmp_to_agx_cond(kind: CmpKind, signed: bool) -> u8 {
    match (kind, signed) {
        (CmpKind::Eq, _) => ICMP_EQ,
        (CmpKind::Ne, _) => ICMP_NE,
        (CmpKind::Lt, true) => ICMP_LTS,
        (CmpKind::Le, true) => ICMP_LES,
        (CmpKind::Gt, true) => ICMP_GTS,
        (CmpKind::Ge, true) => ICMP_GES,
        (CmpKind::Lt, false) | (CmpKind::Ult, _) => ICMP_LTU,
        (CmpKind::Le, false) | (CmpKind::Ule, _) => ICMP_LEU,
        (CmpKind::Gt, false) | (CmpKind::Ugt, _) => ICMP_GTU,
        (CmpKind::Ge, false) | (CmpKind::Uge, _) => ICMP_GEU,
    }
}

pub(crate) fn cmp_to_msl_op(kind: CmpKind) -> &'static str {
    match kind {
        CmpKind::Eq => "==",
        CmpKind::Ne => "!=",
        CmpKind::Lt | CmpKind::Ult => "<",
        CmpKind::Le | CmpKind::Ule => "<=",
        CmpKind::Gt | CmpKind::Ugt => ">",
        CmpKind::Ge | CmpKind::Uge => ">=",
    }
}

pub(crate) const AGX_TG_SRAM_WORDS: usize = 2048;

/// Assemble executable Metal Shading Language kernel emitting only referenced SR attributes.
pub(crate) fn assemble_msl_kernel(
    func: &Function,
    has_uniforms: bool,
    used_sr_attrs: &BTreeSet<&'static str>,
    uses_tg_mem: bool,
    msl_body: &str,
) -> String {
    let mut msl = String::with_capacity(msl_body.len() + 512);
    msl.push_str("#include <metal_stdlib>\nusing namespace metal;\n\n");
    let _ = writeln!(&mut msl, "kernel void {}(", func.name);
    let mut params = Vec::new();
    for b in &func.bufs {
        let qual = match b.access {
            BufAccess::ReadOnly | BufAccess::LookupTable(_) => "device const",
            BufAccess::MutNoAlias => "device",
        };
        params.push(format!("{qual} {}* buf{} [[buffer({})]]", msl_elem_ty(b.elem_ty), b.id, b.id));
    }
    if has_uniforms {
        let u_idx = func.bufs.iter().map(|b| usize::from(b.id) + 1).max().unwrap_or(0);
        params.push(format!("constant uint* _zero_u [[buffer({u_idx})]]"));
    }
    for &(attr, decl) in MSL_SR_PARAM_DECLS {
        if used_sr_attrs.contains(attr) {
            params.push(decl.to_owned());
        }
    }
    for (idx, p) in params.iter().enumerate() {
        let comma = if idx + 1 < params.len() { "," } else { "" };
        let _ = writeln!(&mut msl, "    {p}{comma}");
    }
    msl.push_str(") {\n");
    if uses_tg_mem {
        let _ = writeln!(&mut msl, "    threadgroup uint _zero_tg[{AGX_TG_SRAM_WORDS}];");
    }
    msl.push_str(msl_body);
    msl.push_str("}\n");
    msl
}

/// Emit an atomic parallel register copy `(dst_i <- src_i)` breaking cycles via scratch `r30`.
pub(crate) fn emit_parallel_copy_agx(
    pairs: &[(u8, u8)],
    code: &mut Vec<u8>,
    insns: &mut usize,
) -> Result<(), String> {
    let mut pending: Vec<(u8, u8)> = pairs.iter().copied().filter(|(d, s)| d != s).collect();
    while !pending.is_empty() {
        let ready = pending
            .iter()
            .position(|(d, _)| !pending.iter().any(|(_, s)| s == d));
        if let Some(idx) = ready {
            let (dst, src) = pending.swap_remove(idx);
            code.extend_from_slice(&encode_agx_mov(dst, src)?);
            *insns += 1;
        } else {
            let saved_src = pending[0].1;
            code.extend_from_slice(&encode_agx_mov(30, saved_src)?);
            *insns += 1;
            for (_, s) in &mut pending {
                if *s == saved_src {
                    *s = 30;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use crate::ir::host_effect::{
        GPU_TAG_ATOMIC_ADD_U32, GPU_TAG_FCOS32, GPU_TAG_FEXP32, GPU_TAG_FLOG32, GPU_TAG_FRSQRT32,
        GPU_TAG_FSIN32, GPU_TAG_SIMD_BALLOT, GPU_TAG_SIMD_BROADCAST, GPU_TAG_SIMD_MAX_F32,
        GPU_TAG_SIMD_MIN_F32, GPU_TAG_SIMD_PREFIX_SUM_U32, GPU_TAG_SIMD_SHUFFLE_XOR,
        GPU_TAG_SIMD_SUM_F32, GPU_TAG_SIMD_SUM_U32, GPU_TAG_TG_ATOMIC_ADD_U32, GPU_TAG_TG_BARRIER,
        GPU_TAG_TG_LOAD_F32, GPU_TAG_TG_STORE_F32,
    };
    use crate::ir::{BufAccess, BufDecl, CmpKind, ElemTy, Function, Op, RegionKind, ValueDomain};

    use super::super::device::{AgxDevice, AgxDispatchConfig};
    use super::super::device_mem::AgxBuffer;
    use super::super::grid_lower::compile_grid_rvsdg_to_agx_g14x;
    use super::super::isa::{
        AGX_SR_GID_X, AGX_SR_GID_Y, AGX_SR_GID_Z, AGX_SR_GRID_SIZE_X, AGX_SR_GRID_SIZE_Y,
        AGX_SR_GRID_SIZE_Z, AGX_SR_LANE_ID, AGX_SR_LID_X, AGX_SR_LID_Y, AGX_SR_LID_Z,
        AGX_SR_SIMD_ID, AGX_SR_TG_ID_X, AGX_SR_TG_ID_Y, AGX_SR_TG_ID_Z, AGX_SR_TG_SIZE_X,
        AGX_SR_TG_SIZE_Y, AGX_SR_TG_SIZE_Z, AGX_SR_THREAD_IN_TG, AgxInsn, decode_agx_insn,
    };
    use super::{MSL_SR_PARAM_DECLS, param_name_to_agx_sr};

    fn decl_buf(f: &mut Function, id: u8, name: &str, access: BufAccess, elem_ty: ElemTy) {
        f.add_buf(BufDecl {
            id,
            name: name.to_owned(),
            access,
            elem_ty,
            lanes: 0,
            static_len: None,
            domain: ValueDomain::top(),
            pre_init: true,
            alias_group: u16::from(id),
        });
    }

    #[test]
    fn all_18_hardware_srs_lower_with_minimal_msl_signature_and_knockout() {
        let all_srs: [(&str, u8, &str); 18] = [
            ("gid_x", AGX_SR_GID_X, "_gid.x"),
            ("gid_y", AGX_SR_GID_Y, "_gid.y"),
            ("gid_z", AGX_SR_GID_Z, "_gid.z"),
            ("tid_x", AGX_SR_LID_X, "_lid.x"),
            ("tid_y", AGX_SR_LID_Y, "_lid.y"),
            ("tid_z", AGX_SR_LID_Z, "_lid.z"),
            ("tgid_x", AGX_SR_TG_ID_X, "_tgid.x"),
            ("tgid_y", AGX_SR_TG_ID_Y, "_tgid.y"),
            ("tgid_z", AGX_SR_TG_ID_Z, "_tgid.z"),
            ("lane_id", AGX_SR_LANE_ID, "_lane_id"),
            ("simd_id", AGX_SR_SIMD_ID, "_simd_id"),
            ("thread_in_tg", AGX_SR_THREAD_IN_TG, "_thread_in_tg"),
            ("tg_size_x", AGX_SR_TG_SIZE_X, "_tg_size.x"),
            ("tg_size_y", AGX_SR_TG_SIZE_Y, "_tg_size.y"),
            ("tg_size_z", AGX_SR_TG_SIZE_Z, "_tg_size.z"),
            ("grid_size_x", AGX_SR_GRID_SIZE_X, "_grid_size.x"),
            ("grid_size_y", AGX_SR_GRID_SIZE_Y, "_grid_size.y"),
            ("grid_size_z", AGX_SR_GRID_SIZE_Z, "_grid_size.z"),
        ];
        assert!(param_name_to_agx_sr("plain_scalar").is_none());
        let mut f = Function::new("all_18_srs_kernel");
        decl_buf(&mut f, 0, "out", BufAccess::MutNoAlias, ElemTy::U32);
        let mem0 = f.push_node(0, ElemTy::MemToken, Op::MemInit);
        let mut acc = f.push_node(0, ElemTy::U32, Op::ConstInt(0));
        let mut idx_gid = 0;
        for (i, &(name, sr, expr)) in all_srs.iter().enumerate() {
            let mapped = param_name_to_agx_sr(name).expect("sr mapping");
            assert_eq!((mapped.0, mapped.2), (sr, expr));
            let p = f.add_param(name, ElemTy::U32, ValueDomain::top());
            if i == 0 {
                idx_gid = p;
            }
            acc = f.push_node(0, ElemTy::U32, Op::Add(acc, p));
        }
        let st = f.push_node(
            0,
            ElemTy::MemToken,
            Op::Store { mem: mem0, buf: 0, idx: idx_gid, val: acc },
        );
        f.regions[0].results = vec![st];
        f.return_tys = vec![ElemTy::MemToken];

        let art = compile_grid_rvsdg_to_agx_g14x(&f).expect("compile all 18 SRs");
        for &(attr, _) in MSL_SR_PARAM_DECLS {
            assert!(art.msl.contains(attr), "missing MSL attr {attr}");
        }
        let mut found_srs = BTreeSet::new();
        let mut off = 0usize;
        while off < art.agx_code.len() {
            let (len, insn) = decode_agx_insn(&art.agx_code, off);
            if let AgxInsn::GetSr { sr, .. } = insn {
                found_srs.insert(sr);
            }
            off += len;
        }
        assert_eq!(found_srs.len(), 18);

        let mut f1 = Function::new("only_gid");
        decl_buf(&mut f1, 0, "out", BufAccess::MutNoAlias, ElemTy::U32);
        let m1 = f1.push_node(0, ElemTy::MemToken, Op::MemInit);
        let g1 = f1.add_param("gid", ElemTy::U32, ValueDomain::top());
        let s1 = f1.push_node(0, ElemTy::MemToken, Op::Store { mem: m1, buf: 0, idx: g1, val: g1 });
        f1.regions[0].results = vec![s1];
        f1.return_tys = vec![ElemTy::MemToken];
        let art1 = compile_grid_rvsdg_to_agx_g14x(&f1).expect("compile only gid");
        assert!(art1.msl.contains("[[thread_position_in_grid]]"));
        assert!(!art1.msl.contains("[[thread_index_in_simdgroup]]"));
        assert!(!art1.msl.contains("threadgroup uint _zero_tg"));

        let mut d1 = AgxDevice::new();
        d1.bind_buffer(0, AgxBuffer::zeroed(64 * 4));
        d1.dispatch(&art.agx_code, AgxDispatchConfig::threadgroups([1, 1, 1], [64, 1, 1], 0))
            .unwrap();
        let mut d2 = AgxDevice::new();
        d2.bind_buffer(0, AgxBuffer::zeroed(64 * 4));
        d2.dispatch(&art.agx_code, AgxDispatchConfig::threadgroups([1, 1, 2], [64, 1, 1], 0))
            .unwrap();
        assert_ne!(d1.buffer(0).unwrap().to_u32_vec(), d2.buffer(0).unwrap().to_u32_vec());
    }

    #[test]
    fn sixty_node_kernel_recycles_gprs_below_20_and_matches_reference() {
        let mut f = Function::new("chain_60_nodes");
        decl_buf(&mut f, 0, "inp", BufAccess::ReadOnly, ElemTy::F32);
        decl_buf(&mut f, 1, "out", BufAccess::MutNoAlias, ElemTy::F32);
        let gid = f.add_param("gid", ElemTy::U32, ValueDomain::top());
        let mem0 = f.push_node(0, ElemTy::MemToken, Op::MemInit);
        let mut cur = f.push_node(0, ElemTy::F32, Op::Load { mem: mem0, buf: 0, idx: gid });
        let step_c = f.push_node(0, ElemTy::F32, Op::ConstF32(0.25f32.to_bits()));
        let mul_c = f.push_node(0, ElemTy::F32, Op::ConstF32(1.01f32.to_bits()));
        for i in 0..30usize {
            cur = f.push_node(0, ElemTy::F32, Op::Add(cur, step_c));
            cur = f.push_node(0, ElemTy::F32, Op::Mul(cur, mul_c));
            if i % 5 == 0 {
                let _dead = f.push_node(0, ElemTy::F32, Op::Sub(cur, step_c));
            }
        }
        let st =
            f.push_node(0, ElemTy::MemToken, Op::Store { mem: mem0, buf: 1, idx: gid, val: cur });
        f.regions[0].results = vec![st];
        f.return_tys = vec![ElemTy::MemToken];

        assert!(f.nodes.len() >= 60);
        let art = compile_grid_rvsdg_to_agx_g14x(&f).expect("compile 60+ node kernel");
        assert!(art.peak_live_gprs < 20, "peak_live_gprs={}", art.peak_live_gprs);

        let inp: Vec<f32> = (0..32).map(|i| i as f32 * 0.5).collect();
        let mut dev = AgxDevice::new();
        dev.bind_buffer(0, AgxBuffer::from_f32(&inp));
        dev.bind_buffer(1, AgxBuffer::zeroed(32 * 4));
        dev.dispatch(&art.agx_code, AgxDispatchConfig::threads([32, 1, 1], [32, 1, 1], 0))
            .unwrap();
        let got = dev.buffer(1).unwrap().to_f32_vec();
        let expected: Vec<f32> = inp
            .iter()
            .map(|&x| {
                let mut v = x;
                for _ in 0..30 {
                    v = (v + 0.25f32) * 1.01f32;
                }
                v
            })
            .collect();
        assert_eq!(got, expected);

        let mut inp2 = inp;
        inp2[0] += 3.0;
        let mut dev2 = AgxDevice::new();
        dev2.bind_buffer(0, AgxBuffer::from_f32(&inp2));
        dev2.bind_buffer(1, AgxBuffer::zeroed(32 * 4));
        dev2.dispatch(&art.agx_code, AgxDispatchConfig::threads([32, 1, 1], [32, 1, 1], 0))
            .unwrap();
        assert_ne!(dev2.buffer(1).unwrap().to_f32_vec(), got);
    }

    #[test]
    fn gpu_intrinsics_and_loop_liveness_execute_with_knockout() {
        let mut f = Function::new("full_gpu_intrinsics");
        decl_buf(&mut f, 0, "xs", BufAccess::ReadOnly, ElemTy::F32);
        decl_buf(&mut f, 1, "out", BufAccess::MutNoAlias, ElemTy::F32);
        decl_buf(&mut f, 2, "cnt", BufAccess::MutNoAlias, ElemTy::U32);
        let gid = f.add_param("gid", ElemTy::U32, ValueDomain::top());
        let lid = f.add_param("lid_x", ElemTy::U32, ValueDomain::top());
        let mem0 = f.push_node(0, ElemTy::MemToken, Op::MemInit);
        let x = f.push_node(0, ElemTy::F32, Op::Load { mem: mem0, buf: 0, idx: gid });
        let r0 = f.push_node(0, ElemTy::F32, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_FRSQRT32, args: vec![x] });
        let r1 = f.push_node(0, ElemTy::F32, Op::HostEffect { mem: r0, op_tag: GPU_TAG_FEXP32, args: vec![r0] });
        let r2 = f.push_node(0, ElemTy::F32, Op::HostEffect { mem: r1, op_tag: GPU_TAG_FLOG32, args: vec![r1] });
        let r3 = f.push_node(0, ElemTy::F32, Op::HostEffect { mem: r2, op_tag: GPU_TAG_FSIN32, args: vec![r2] });
        let r4 = f.push_node(0, ElemTy::F32, Op::HostEffect { mem: r3, op_tag: GPU_TAG_FCOS32, args: vec![r3] });
        let s_sum = f.push_node(0, ElemTy::F32, Op::HostEffect { mem: r4, op_tag: GPU_TAG_SIMD_SUM_F32, args: vec![r4] });
        let s_max = f.push_node(0, ElemTy::F32, Op::HostEffect { mem: s_sum, op_tag: GPU_TAG_SIMD_MAX_F32, args: vec![r4] });
        let s_min = f.push_node(0, ElemTy::F32, Op::HostEffect { mem: s_max, op_tag: GPU_TAG_SIMD_MIN_F32, args: vec![r4] });
        let c1 = f.push_node(0, ElemTy::U32, Op::ConstInt(1));
        let c0 = f.push_node(0, ElemTy::U32, Op::ConstInt(0));
        let c2 = f.push_node(0, ElemTy::U32, Op::ConstInt(2));
        let s_xor = f.push_node(0, ElemTy::F32, Op::HostEffect { mem: s_min, op_tag: GPU_TAG_SIMD_SHUFFLE_XOR, args: vec![r4, c1] });
        let s_bc = f.push_node(0, ElemTy::F32, Op::HostEffect { mem: s_xor, op_tag: GPU_TAG_SIMD_BROADCAST, args: vec![s_max, c0] });
        let tst = f.push_node(0, ElemTy::MemToken, Op::HostEffect { mem: s_bc, op_tag: GPU_TAG_TG_STORE_F32, args: vec![lid, s_sum] });
        let tbar = f.push_node(0, ElemTy::MemToken, Op::HostEffect { mem: tst, op_tag: GPU_TAG_TG_BARRIER, args: vec![] });
        let tld = f.push_node(0, ElemTy::F32, Op::HostEffect { mem: tbar, op_tag: GPU_TAG_TG_LOAD_F32, args: vec![lid] });
        let a1 = f.push_node(0, ElemTy::F32, Op::Add(tld, s_min));
        let a2 = f.push_node(0, ElemTy::F32, Op::Add(a1, s_bc));
        let a3 = f.push_node(0, ElemTy::F32, Op::Add(a2, s_xor));
        let st = f.push_node(0, ElemTy::MemToken, Op::Store { mem: tbar, buf: 1, idx: gid, val: a3 });
        let ad = f.push_node(0, ElemTy::U32, Op::HostEffect { mem: st, op_tag: GPU_TAG_ATOMIC_ADD_U32, args: vec![c2, c0, c1] });
        let at = f.push_node(0, ElemTy::U32, Op::HostEffect { mem: ad, op_tag: GPU_TAG_TG_ATOMIC_ADD_U32, args: vec![c0, c1] });
        let su = f.push_node(0, ElemTy::U32, Op::HostEffect { mem: at, op_tag: GPU_TAG_SIMD_SUM_U32, args: vec![c1] });
        let sp = f.push_node(0, ElemTy::U32, Op::HostEffect { mem: su, op_tag: GPU_TAG_SIMD_PREFIX_SUM_U32, args: vec![c1] });
        let sb = f.push_node(0, ElemTy::U32, Op::HostEffect { mem: sp, op_tag: GPU_TAG_SIMD_BALLOT, args: vec![c1] });
        f.regions[0].results = vec![sb];
        f.return_tys = vec![ElemTy::U32];

        let art = compile_grid_rvsdg_to_agx_g14x(&f).expect("compile full GPU intrinsics");
        assert!(art.uses_tg_mem && art.uses_simd && art.uses_atomics && art.peak_live_gprs < 20);
        for tok in [
            "rsqrt(", "exp(", "log(", "sin(", "cos(", "simd_sum(", "simd_max(", "simd_min(",
            "simd_shuffle_xor(", "simd_broadcast(", "simd_prefix_exclusive_sum(", "simd_ballot(",
            "threadgroup uint _zero_tg[2048];", "threadgroup_barrier(mem_flags::mem_threadgroup);",
            "atomic_fetch_add_explicit((device atomic_uint*)&buf2",
            "atomic_fetch_add_explicit((threadgroup atomic_uint*)&_zero_tg",
        ] {
            assert!(art.msl.contains(tok), "MSL missing `{tok}`");
        }

        let xs: Vec<f32> = (0..32).map(|i| (i as f32) * 0.1 + 1.0).collect();
        let mut dev = AgxDevice::new();
        dev.bind_buffer(0, AgxBuffer::from_f32(&xs));
        dev.bind_buffer(1, AgxBuffer::zeroed(32 * 4));
        dev.bind_buffer(2, AgxBuffer::zeroed(4));
        let stats = dev
            .dispatch(&art.agx_code, AgxDispatchConfig::threadgroups([1, 1, 1], [32, 1, 1], 256))
            .expect("dispatch full GPU intrinsics");
        assert_eq!(stats.barrier_rendezvous, 1);
        assert_eq!(dev.buffer(2).unwrap().to_u32_vec()[0], 32);

        let mut xs2 = xs;
        xs2[3] += 2.0;
        let mut dev2 = AgxDevice::new();
        dev2.bind_buffer(0, AgxBuffer::from_f32(&xs2));
        dev2.bind_buffer(1, AgxBuffer::zeroed(32 * 4));
        dev2.bind_buffer(2, AgxBuffer::zeroed(4));
        dev2.dispatch(&art.agx_code, AgxDispatchConfig::threadgroups([1, 1, 1], [32, 1, 1], 256))
            .unwrap();
        assert_ne!(dev2.buffer(1).unwrap().to_f32_vec(), dev.buffer(1).unwrap().to_f32_vec());

        // Counterfactual Theta + Gamma with dead temporaries: outer live value must survive.
        let mut fl = Function::new("theta_recycle_guard");
        decl_buf(&mut fl, 0, "out", BufAccess::MutNoAlias, ElemTy::U32);
        let g = fl.add_param("gid", ElemTy::U32, ValueDomain::top());
        let outer_bias = fl.push_node(0, ElemTy::U32, Op::ConstInt(7));
        let ml = fl.push_node(0, ElemTy::MemToken, Op::MemInit);
        let z = fl.push_node(0, ElemTy::U32, Op::ConstInt(0));
        let body = fl.new_region(0, RegionKind::ThetaBody { theta_node: 0 });
        let bi = fl.add_region_arg(body, ElemTy::U32, None);
        let bacc = fl.add_region_arg(body, ElemTy::U32, None);
        let one = fl.push_node(body, ElemTy::U32, Op::ConstInt(1));
        let mut dead = fl.push_node(body, ElemTy::U32, Op::Add(bi, one));
        for _ in 0..20 {
            dead = fl.push_node(body, ElemTy::U32, Op::Add(dead, one));
        }
        let ni = fl.push_node(body, ElemTy::U32, Op::Add(bi, one));
        let nacc = fl.push_node(body, ElemTy::U32, Op::Add(bacc, outer_bias));
        let lim = fl.push_node(body, ElemTy::U32, Op::ConstInt(4));
        let cont = fl.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, ni, lim));
        fl.regions[body].results = vec![cont, ni, nacc];
        let th = fl.push_node(
            0,
            ElemTy::U32,
            Op::Theta { inputs: vec![z, z], body, output_tys: vec![ElemTy::U32, ElemTy::U32] },
        );
        fl.regions[body].kind = RegionKind::ThetaBody { theta_node: th };
        let res = fl.push_node(0, ElemTy::U32, Op::Project { owner: th, index: 1 });
        let stl = fl.push_node(0, ElemTy::MemToken, Op::Store { mem: ml, buf: 0, idx: g, val: res });
        fl.regions[0].results = vec![stl];
        fl.return_tys = vec![ElemTy::MemToken];
        let lart = compile_grid_rvsdg_to_agx_g14x(&fl).expect("compile theta recycle");
        assert!(lart.peak_live_gprs < 20);
        let mut dl = AgxDevice::new();
        dl.bind_buffer(0, AgxBuffer::zeroed(32 * 4));
        dl.dispatch(&lart.agx_code, AgxDispatchConfig::threads([32, 1, 1], [32, 1, 1], 0))
            .unwrap();
        assert_eq!(dl.buffer(0).unwrap().to_u32_vec(), vec![28u32; 32]);
        assert_ne!(dl.buffer(0).unwrap().to_u32_vec()[0], 0);

        // Counterfactual parallel-copy cycle: Theta swaps (a, b) <- (b, a) 3 times + checks odd/even!
        let mut fs = Function::new("theta_swap_cycle");
        decl_buf(&mut fs, 0, "out_a", BufAccess::MutNoAlias, ElemTy::U32);
        decl_buf(&mut fs, 1, "out_b", BufAccess::MutNoAlias, ElemTy::U32);
        let gs = fs.add_param("gid", ElemTy::U32, ValueDomain::top());
        let ms = fs.push_node(0, ElemTy::MemToken, Op::MemInit);
        let c0 = fs.push_node(0, ElemTy::U32, Op::ConstInt(0));
        let ca = fs.push_node(0, ElemTy::U32, Op::ConstInt(11));
        let cb = fs.push_node(0, ElemTy::U32, Op::ConstInt(29));
        let sb = fs.new_region(0, RegionKind::ThetaBody { theta_node: 0 });
        let si = fs.add_region_arg(sb, ElemTy::U32, None);
        let sa = fs.add_region_arg(sb, ElemTy::U32, None);
        let sb_arg = fs.add_region_arg(sb, ElemTy::U32, None);
        let s1 = fs.push_node(sb, ElemTy::U32, Op::ConstInt(1));
        let s3 = fs.push_node(sb, ElemTy::U32, Op::ConstInt(3));
        let sni = fs.push_node(sb, ElemTy::U32, Op::Add(si, s1));
        let scont = fs.push_node(sb, ElemTy::Bool, Op::Cmp(CmpKind::Ult, sni, s3));
        fs.regions[sb].results = vec![scont, sni, sb_arg, sa];
        let sth = fs.push_node(
            0,
            ElemTy::U32,
            Op::Theta {
                inputs: vec![c0, ca, cb],
                body: sb,
                output_tys: vec![ElemTy::U32, ElemTy::U32, ElemTy::U32],
            },
        );
        fs.regions[sb].kind = RegionKind::ThetaBody { theta_node: sth };
        let pa = fs.push_node(0, ElemTy::U32, Op::Project { owner: sth, index: 1 });
        let pb = fs.push_node(0, ElemTy::U32, Op::Project { owner: sth, index: 2 });
        let sta = fs.push_node(0, ElemTy::MemToken, Op::Store { mem: ms, buf: 0, idx: gs, val: pa });
        let stb = fs.push_node(0, ElemTy::MemToken, Op::Store { mem: sta, buf: 1, idx: gs, val: pb });
        fs.regions[0].results = vec![stb];
        fs.return_tys = vec![ElemTy::MemToken];
        let sart = compile_grid_rvsdg_to_agx_g14x(&fs).expect("compile theta swap cycle");
        let mut ds = AgxDevice::new();
        ds.bind_buffer(0, AgxBuffer::zeroed(32 * 4));
        ds.bind_buffer(1, AgxBuffer::zeroed(32 * 4));
        ds.dispatch(&sart.agx_code, AgxDispatchConfig::threads([32, 1, 1], [32, 1, 1], 0))
            .unwrap();
        assert_eq!(ds.buffer(0).unwrap().to_u32_vec(), vec![29u32; 32]);
        assert_eq!(ds.buffer(1).unwrap().to_u32_vec(), vec![11u32; 32]);
        assert_ne!(ds.buffer(0).unwrap().to_u32_vec(), ds.buffer(1).unwrap().to_u32_vec());
    }

    #[test]
    fn device_atomic_rejects_readonly_and_undeclared_buffers() {
        let build_atomic = |access: BufAccess, target_buf: i64| {
            let mut f = Function::new("bad_atomic");
            decl_buf(&mut f, 0, "buf", access, ElemTy::U32);
            let m = f.push_node(0, ElemTy::MemToken, Op::MemInit);
            let cb = f.push_node(0, ElemTy::U32, Op::ConstInt(target_buf));
            let c0 = f.push_node(0, ElemTy::U32, Op::ConstInt(0));
            let c1 = f.push_node(0, ElemTy::U32, Op::ConstInt(1));
            let a = f.push_node(
                0,
                ElemTy::U32,
                Op::HostEffect { mem: m, op_tag: GPU_TAG_ATOMIC_ADD_U32, args: vec![cb, c0, c1] },
            );
            f.regions[0].results = vec![a];
            f.return_tys = vec![ElemTy::U32];
            f
        };
        let ro_err = compile_grid_rvsdg_to_agx_g14x(&build_atomic(BufAccess::ReadOnly, 0))
            .expect_err("ReadOnly device atomic must fail closed");
        assert!(ro_err.contains("MutNoAlias"), "unexpected err: {ro_err}");
        let oob_err = compile_grid_rvsdg_to_agx_g14x(&build_atomic(BufAccess::MutNoAlias, 99))
            .expect_err("undeclared buf_id device atomic must fail closed");
        assert!(oob_err.contains("undeclared"), "unexpected err: {oob_err}");
        let ok = compile_grid_rvsdg_to_agx_g14x(&build_atomic(BufAccess::MutNoAlias, 0))
            .expect("MutNoAlias declared buf_id must compile");
        assert!(ok.uses_atomics);
    }

    #[test]
    fn captured_outer_scalar_released_after_theta_and_gamma_memtoken_atomic_tolerance() {
        // Outer scalar `cap` is captured directly inside a Gamma branch (not in `inputs`),
        // with its last use inside that Gamma. After Gamma exits, its GPR MUST be released
        // so the subsequent chain reuses it without increasing peak GPR count.
        let mut f = Function::new("capture_release_gamma");
        decl_buf(&mut f, 0, "out", BufAccess::MutNoAlias, ElemTy::U32);
        let gid = f.add_param("gid", ElemTy::U32, ValueDomain::top());
        let mem0 = f.push_node(0, ElemTy::MemToken, Op::MemInit);
        let c0 = f.push_node(0, ElemTy::U32, Op::ConstInt(0));
        let c1 = f.push_node(0, ElemTy::U32, Op::ConstInt(1));
        let mut cap_regs = Vec::new();
        for k in 0..10i64 {
            cap_regs.push(f.push_node(0, ElemTy::U32, Op::ConstInt(100 + k)));
        }
        let pred = f.push_node(0, ElemTy::Bool, Op::Cmp(CmpKind::Ult, gid, c1));
        let b_else = f.new_region(0, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 0 });
        let b_then = f.new_region(0, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 1 });
        let _ = f.add_region_arg(b_else, ElemTy::MemToken, None);
        let t_mem = f.add_region_arg(b_then, ElemTy::MemToken, None);
        // Atomic HostEffect (ty=U32) chained directly into a MemToken Gamma return slot.
        let at = f.push_node(
            b_then,
            ElemTy::U32,
            Op::HostEffect { mem: t_mem, op_tag: GPU_TAG_ATOMIC_ADD_U32, args: vec![c0, c0, c1] },
        );
        let mut sum_t = at;
        for &cap in &cap_regs {
            sum_t = f.push_node(b_then, ElemTy::U32, Op::Add(sum_t, cap));
        }
        let _st_t = f.push_node(
            b_then,
            ElemTy::MemToken,
            Op::Store { mem: at, buf: 0, idx: gid, val: sum_t },
        );
        f.regions[b_else].results = vec![mem0];
        f.regions[b_then].results = vec![at];
        let g = f.push_node(
            0,
            ElemTy::MemToken,
            Op::Gamma {
                pred,
                inputs: vec![mem0],
                branches: vec![b_else, b_then],
                output_tys: vec![ElemTy::MemToken],
            },
        );
        f.regions[b_else].kind = RegionKind::GammaBranch { gamma_node: g, branch_idx: 0 };
        f.regions[b_then].kind = RegionKind::GammaBranch { gamma_node: g, branch_idx: 1 };
        // Post-Gamma: allocate 18 fresh live temporaries -- MUST stay <= 26 GPRs iff all 10
        // captured outer scalars were freed immediately after Gamma!
        let mut post = Vec::new();
        for k in 0..18i64 {
            post.push(f.push_node(0, ElemTy::U32, Op::ConstInt(200 + k)));
        }
        let mut acc = post[0];
        for &p in &post[1..] {
            acc = f.push_node(0, ElemTy::U32, Op::Add(acc, p));
        }
        let st_end = f.push_node(0, ElemTy::MemToken, Op::Store { mem: g, buf: 0, idx: c0, val: acc });
        f.regions[0].results = vec![st_end];
        f.return_tys = vec![ElemTy::MemToken];
        let art = compile_grid_rvsdg_to_agx_g14x(&f).expect("compile capture release + atomic mem");
        assert!(
            art.peak_live_gprs <= 26,
            "expected outer captures recycled after Gamma (<= 26 GPRs), got {}",
            art.peak_live_gprs
        );
        assert_ne!(art.peak_live_gprs, 0);
    }
}
