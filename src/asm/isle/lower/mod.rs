//! General RVSDG region lowering (`GeneralLowerCtx` + `lower_region`).

mod consts;
mod ops;
pub(super) mod spc_alias;
pub(super) mod spc_cfg;
pub(super) mod spc_const;
pub(super) mod spc_verify;
pub(super) mod types;
mod zerod_coalesce;
pub(super) mod zerod_state;

pub(super) use ops::const_cast_i64;
pub(super) use types::{GeneralLowerCtx, class_for_elem};
