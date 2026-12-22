//! Ben L. Titzer's *Virgil III* (`PLDI 2013`) `SsaNormalizer` flat-struct boundary
//! lowering and idiomatic slice-length threading helpers for `zero-fe`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use crate::fe::FrontendError;
use crate::fe::builder::canonical_slice_len;
use crate::ir::{ElemTy, Function, NodeId, Op, RegionId, ValueDomain};

/// Minimum number of scalar fields required for flat-struct ABI normalization.
pub(crate) const MIN_FLAT_FIELDS: usize = 1;

/// Maximum number of scalar fields permitted in a flat value struct.
pub(crate) const MAX_FLAT_FIELDS: usize = 4;

/// System V AMD64 integer/pointer argument register cap (`rdi, rsi, rdx, rcx, r8, r9`).
pub(crate) const SYSV_MAX_GPR_ARGS: usize = 6;

/// System V AMD64 floating-point argument register cap (`xmm0..xmm7`).
pub(crate) const SYSV_MAX_XMM_ARGS: usize = 8;

/// Single primitive field inside a Virgil III flat value struct schema.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlatField {
    pub name: String,
    pub ty: ElemTy,
}

/// Canonical schema for a flat value struct with `1..=4` primitive scalar fields.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlatStructSchema {
    pub name: String,
    pub fields: Vec<FlatField>,
    pub is_repr_c: bool,
    pub is_tuple: bool,
}

impl FlatStructSchema {
    /// Returns the canonical 0-based index of `field`, if present.
    #[must_use]
    pub fn field_index(&self, field: &str) -> Option<usize> {
        self.fields.iter().position(|f| f.name == field)
    }

    /// Returns the `ElemTy` of `field`, if present.
    #[must_use]
    pub fn field_ty(&self, field: &str) -> Option<ElemTy> {
        self.fields.iter().find(|f| f.name == field).map(|f| f.ty)
    }

    /// Canonical flattened SSA parameter name (`p__field`).
    #[must_use]
    pub fn flattened_param_name(param: &str, field: &str) -> String {
        format!("{param}__{field}")
    }

    /// Returns the flattened `(p__field_i, ElemTy)` pairs in declaration order.
    #[must_use]
    pub fn flattened_params(&self, param: &str) -> Vec<(String, ElemTy)> {
        self.fields
            .iter()
            .map(|f| (Self::flattened_param_name(param, &f.name), f.ty))
            .collect()
    }

    /// Reorders struct literal `(field_name, val)` entries into canonical field order.
    pub fn resolve_literal_order<T>(
        &self,
        entries: Vec<(String, T)>,
    ) -> Result<Vec<(String, T)>, FrontendError> {
        let mut slots: Vec<Option<T>> = (0..self.fields.len()).map(|_| None).collect();
        for (fname, val) in entries {
            let Some(idx) = self.field_index(&fname) else {
                return Err(FrontendError::new(format!(
                    "unknown field `{fname}` on struct `{}`",
                    self.name
                )));
            };
            if slots[idx].is_some() {
                return Err(FrontendError::new(format!(
                    "duplicate field `{fname}` on struct `{}`",
                    self.name
                )));
            }
            slots[idx] = Some(val);
        }
        let mut out = Vec::with_capacity(self.fields.len());
        for (f, slot) in self.fields.iter().zip(slots) {
            let val = slot.ok_or_else(|| {
                FrontendError::new(format!(
                    "missing field `{}` on struct `{}`",
                    f.name, self.name
                ))
            })?;
            out.push((f.name.clone(), val));
        }
        Ok(out)
    }
}

/// Parameter classification used to enforce System V register caps after flattening.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FlatParamKind {
    Scalar(ElemTy),
    Buf { static_len: Option<usize> },
    FlatStruct(String),
}

/// Module-local registry of validated flat structs and fail-closed rejected structs.
#[derive(Clone, Debug, Default)]
pub struct FlatStructEnv {
    structs: BTreeMap<String, FlatStructSchema>,
    rejected: BTreeSet<String>,
}

impl FlatStructEnv {
    /// Creates an empty struct environment.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Parses a primitive scalar type name allowed inside a flat value struct.
    #[must_use]
    pub fn parse_primitive_scalar(name: &str) -> Option<ElemTy> {
        match name {
            "ptr" | "mem" => None,
            _ => ElemTy::from_rust_name(name),
        }
    }

    /// Validates and registers a struct declaration; rejects non-flat structs fail-closed.
    pub fn register_struct(
        &mut self,
        name: String,
        is_repr_c: bool,
        has_generics: bool,
        is_braced: bool,
        raw_fields: &[(String, Vec<String>)],
    ) -> bool {
        if has_generics || !(MIN_FLAT_FIELDS..=MAX_FLAT_FIELDS).contains(&raw_fields.len()) {
            self.structs.remove(&name);
            self.rejected.insert(name);
            return false;
        }
        let mut seen = BTreeSet::new();
        let mut fields = Vec::with_capacity(raw_fields.len());
        for (idx, (fname, ty_parts)) in raw_fields.iter().enumerate() {
            let valid_name = is_braced || *fname == idx.to_string();
            if !valid_name || ty_parts.len() != 1 || !seen.insert(fname.as_str()) {
                self.structs.remove(&name);
                self.rejected.insert(name);
                return false;
            }
            let Some(ty) = Self::parse_primitive_scalar(&ty_parts[0]) else {
                self.structs.remove(&name);
                self.rejected.insert(name);
                return false;
            };
            fields.push(FlatField {
                name: fname.clone(),
                ty,
            });
        }
        self.rejected.remove(&name);
        self.structs.insert(
            name.clone(),
            FlatStructSchema {
                name,
                fields,
                is_repr_c,
                is_tuple: !is_braced,
            },
        );
        true
    }

    /// Validates and registers a `1..=4`-field tuple/newtype struct schema.
    pub fn register_tuple_struct(
        &mut self,
        name: String,
        is_repr_c: bool,
        has_generics: bool,
        raw_field_tys: &[Vec<String>],
    ) -> bool {
        let raw_fields: Vec<(String, Vec<String>)> = raw_field_tys
            .iter()
            .enumerate()
            .map(|(i, tys)| (i.to_string(), tys.clone()))
            .collect();
        self.register_struct(name, is_repr_c, has_generics, false, &raw_fields)
    }

    /// Looks up a validated flat struct schema by name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&FlatStructSchema> {
        self.structs.get(name)
    }

    /// Returns `true` if `name` was declared as a non-flat / rejected struct.
    #[must_use]
    pub fn is_rejected(&self, name: &str) -> bool {
        self.rejected.contains(name)
    }

    /// Enforces System V register caps (`<= 6` GPR, `<= 8` XMM) after flat-struct expansion.
    pub fn check_sysv_caps(
        &self,
        params: &[FlatParamKind],
    ) -> Result<(usize, usize), FrontendError> {
        let (mut gprs, mut xmms) = (0usize, 0usize);
        for p in params {
            match p {
                FlatParamKind::Scalar(ty) => {
                    if ty.is_float() {
                        xmms += 1;
                    } else {
                        gprs += 1;
                    }
                }
                FlatParamKind::Buf { static_len } => {
                    gprs += 1 + usize::from(static_len.is_none());
                }
                FlatParamKind::FlatStruct(sname) => {
                    let schema = self.structs.get(sname).ok_or_else(|| {
                        FrontendError::new(format!("non-flat or unknown struct `{sname}`"))
                    })?;
                    for f in &schema.fields {
                        if f.ty.is_float() {
                            xmms += 1;
                        } else {
                            gprs += 1;
                        }
                    }
                }
            }
        }
        if gprs > SYSV_MAX_GPR_ARGS || xmms > SYSV_MAX_XMM_ARGS {
            return Err(FrontendError::new(format!(
                "flat ABI SysV register cap exceeded: gpr={gprs}/{SYSV_MAX_GPR_ARGS}, xmm={xmms}/{SYSV_MAX_XMM_ARGS}"
            )));
        }
        Ok((gprs, xmms))
    }
}

/// Virgil III `SsaNormalizer` for scalarizing flat struct boundaries and slice lengths.
pub struct SsaNormalizer;

impl SsaNormalizer {
    /// Expands a flat struct parameter `p: S` into `k` scalar SSA parameters `p__field_i`.
    pub fn normalize_struct_param(
        func: &mut Function,
        schema: &FlatStructSchema,
        param_name: &str,
        domain_override: Option<ValueDomain>,
    ) -> Vec<(String, NodeId, ElemTy)> {
        schema
            .fields
            .iter()
            .map(|field| {
                let ssa_name = FlatStructSchema::flattened_param_name(param_name, &field.name);
                let dom = domain_override.unwrap_or_else(|| field.ty.natural_domain());
                let nid = func.add_param(ssa_name, field.ty, dom);
                (field.name.clone(), nid, field.ty)
            })
            .collect()
    }

    /// Returns flattened RVSDG return types for a flat struct return value.
    #[must_use]
    pub fn normalize_struct_return_tys(schema: &FlatStructSchema) -> Vec<ElemTy> {
        schema.fields.iter().map(|f| f.ty).collect()
    }

    /// Rewrites a flat struct field projection `p.field_i` directly to its scalar SSA node.
    pub fn normalize_field_proj(
        fields: &[(String, NodeId, ElemTy)],
        field_name: &str,
    ) -> Result<(NodeId, ElemTy), FrontendError> {
        fields
            .iter()
            .find(|(fname, _, _)| fname == field_name)
            .map(|(_, nid, ty)| (*nid, *ty))
            .ok_or_else(|| FrontendError::new(format!("unknown flat struct field `{field_name}`")))
    }

    /// Threads runtime `Op::SliceLen` nodes across `bufs` via `Op::Min` for DBM bounds discharge.
    pub fn normalize_slice_len_min(
        func: &mut Function,
        reg: RegionId,
        bufs: &[u8],
    ) -> Result<NodeId, FrontendError> {
        let Some((&first, rest)) = bufs.split_first() else {
            return Err(FrontendError::new(
                "normalize_slice_len_min requires >= 1 buffer",
            ));
        };
        let mut acc = canonical_slice_len(func, first);
        for &buf in rest {
            let len_n = canonical_slice_len(func, buf);
            acc = func.push_node(reg, ElemTy::U64, Op::Min(acc, len_n));
        }
        Ok(acc)
    }

    /// Reorders, validates, and type-coerces literal fields into canonical struct layout.
    pub fn build_struct_fields(
        func: &mut Function,
        reg: RegionId,
        env: &FlatStructEnv,
        name: &str,
        raw: Vec<(String, (NodeId, ElemTy))>,
    ) -> Result<Vec<(String, NodeId, ElemTy)>, FrontendError> {
        if env.is_rejected(name) {
            return Err(FrontendError::new(format!(
                "non-flat struct `{name}` rejected"
            )));
        }
        let schema = env
            .get(name)
            .ok_or_else(|| FrontendError::new(format!("unknown struct `{name}`")))?;
        let ordered = schema.resolve_literal_order(raw)?;
        let mut fields = Vec::with_capacity(ordered.len());
        for (fname, (vn, vt)) in ordered {
            let exp_ty = schema.field_ty(&fname).unwrap_or(vt);
            let nid = if vt != exp_ty {
                let signed = exp_ty.is_signed();
                func.push_node(
                    reg,
                    exp_ty,
                    Op::Cast {
                        val: vn,
                        to: exp_ty,
                        signed,
                    },
                )
            } else {
                vn
            };
            fields.push((fname, nid, exp_ty));
        }
        Ok(fields)
    }
}
