#![forbid(unsafe_code)]

use zero::ir::{BufAccess, BufDecl, ElemTy, ValueDomain};

pub fn dyn_buf(
    id: u8,
    name: &str,
    access: BufAccess,
    elem_ty: ElemTy,
    domain: ValueDomain,
) -> BufDecl {
    BufDecl {
        id,
        name: name.to_owned(),
        access,
        elem_ty,
        lanes: 0,
        static_len: None,
        domain,
        pre_init: true,
        alias_group: u16::from(id),
    }
}

pub fn static_buf(
    id: u8,
    name: &str,
    access: BufAccess,
    elem_ty: ElemTy,
    len: usize,
    domain: ValueDomain,
) -> BufDecl {
    BufDecl {
        id,
        name: name.to_owned(),
        access,
        elem_ty,
        lanes: len as u16,
        static_len: Some(len),
        domain,
        pre_init: true,
        alias_group: u16::from(id),
    }
}
