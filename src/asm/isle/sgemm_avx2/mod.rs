//! Cache-tiled `B`-packed `MR=6 x NR=16` (`k_unroll=8`) AVX2+FMA3 SGEMM lowering.

mod kernel_4x24;
mod kernel_4x24_goto;
mod kernel_4x24_tail;

use crate::ir::{ArchProfile, Function, RegMap, SafetyWitness};

use super::patterns::LoweredFunction;
use super::sgemm_common::{ARCH_AVX2_6X16, lower_sgemm_2col_panel, validate_sgemm_entry};
use super::sgemm_detect::DimRef;

pub(super) const KC: i64 = 128;
pub(super) const PANEL_BYTES: i64 = KC * 64;
pub(super) const FRAME_BYTES: u32 = (PANEL_BYTES as u32) + 64;

/// Attempts to lower a triple-nested `ElemTy::F32` SGEMM `Op::Theta` kernel to AVX2+FMA3.
pub(super) fn try_select_sgemm_avx2(
    func: &Function,
    safety: Option<&SafetyWitness>,
    map: &RegMap,
    profile: ArchProfile,
) -> Option<LoweredFunction> {
    if profile != ArchProfile::X86_64Avx2 {
        return None;
    }
    let spec = validate_sgemm_entry(func, safety, map)?;
    if matches!(spec.n_dim, DimRef::Const(n) if n >= 256) {
        if let Some(f) = kernel_4x24_goto::try_lower_sgemm_goto(func, map, profile, &spec) {
            return Some(f);
        }
        if let Some(f) = kernel_4x24::try_lower_sgemm_4x24(func, map, profile, &spec) {
            return Some(f);
        }
    }
    lower_sgemm_2col_panel(
        func,
        map,
        profile,
        &spec,
        ARCH_AVX2_6X16,
        KC,
        FRAME_BYTES,
        6,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{BufAccess, BufDecl, ElemTy, Op, RegionKind, ValueDomain};

    #[test]
    fn try_select_sgemm_avx2_rejects_none_safety() {
        let mut f = Function::new("sgemm_none_safety");
        for (id, access) in [
            (0u8, BufAccess::ReadOnly),
            (1u8, BufAccess::ReadOnly),
            (2u8, BufAccess::MutNoAlias),
        ] {
            f.add_buf(BufDecl {
                id,
                name: format!("b{id}"),
                access,
                elem_ty: ElemTy::F32,
                lanes: 0,
                static_len: None,
                domain: ValueDomain::top(),
                pre_init: true,
                alias_group: u16::from(id),
            });
        }
        let r = f.root_region;
        let _ = (
            f.push_node(r, ElemTy::MemToken, Op::MemInit),
            f.push_node(r, ElemTy::U64, Op::ConstInt(0)),
        );
        let c64 = f.push_node(r, ElemTy::U64, Op::ConstInt(64));
        let i_b = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
        let ib_m = f.add_region_arg(i_b, ElemTy::MemToken, None);
        let ib_i = f.add_region_arg(i_b, ElemTy::U64, None);
        f.set_results(i_b, vec![c64, ib_m, ib_i]);
        assert!(
            try_select_sgemm_avx2(&f, None, &RegMap::default(), ArchProfile::X86_64Avx2).is_none()
        );
    }
}
