// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Pure type/operator mapping helpers shared by AGX RVSDG grid lowering and MSL emission.

use crate::ir::{CmpKind, ElemTy};

use super::isa::{
    AGX_FMT_F32, AGX_FMT_I8, AGX_FMT_I16, AGX_FMT_U8, AGX_FMT_U16, AGX_FMT_U32, FCMP_OEQ,
    FCMP_OGE, FCMP_OGT, FCMP_OLE, FCMP_OLT, FCMP_ONE, ICMP_EQ, ICMP_GES, ICMP_GEU, ICMP_GTS,
    ICMP_GTU, ICMP_LES, ICMP_LEU, ICMP_LTS, ICMP_LTU, ICMP_NE,
};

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

pub(crate) fn is_gid_x_name(name: &str) -> bool {
    matches!(name, "gid" | "gid_x" | "gx" | "tid" | "tid_x" | "global_id")
}

pub(crate) fn is_gid_y_name(name: &str) -> bool {
    matches!(name, "gid_y" | "gy" | "tid_y")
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
