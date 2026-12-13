// GENERATED DIRECTLY BY CUBICAL AGDA (--cubical --safe --guardedness)
// Source: agda/ZeroTcbBasis.agda -- DO NOT HAND-EDIT.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum VexBasisClass {
    LoadMem,
    LoadReg,
    StoreMem,
    FmaF32Scalar,
    FmaF32Packed,
    FmaF64Scalar,
    FmaF64Packed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct VexBasisRule {
    pub cls: VexBasisClass,
    pub map: u8,
    pub pp_mask: u8,
    pub l_mask: u8,
    pub w: u8,
    pub opc: u8,
    pub kind_mask: u8,
    pub rm_mode: u8,
}

pub(super) const FP_CARRIER_SCALAR_F32: (u8, u8, u8) = (2, 0, 0);
pub(super) const FP_CARRIER_PACKED_F32: (u8, u8, u8) = (0, 1, 0);
pub(super) const FP_CARRIER_SCALAR_F64: (u8, u8, u8) = (3, 0, 1);
pub(super) const FP_CARRIER_PACKED_F64: (u8, u8, u8) = (1, 1, 1);

pub(super) const VEX_BASIS_RULES: &[VexBasisRule] = &[
    VexBasisRule { cls: VexBasisClass::LoadMem, map: 1, pp_mask: 15, l_mask: 7, w: 0, opc: 16, kind_mask: 3, rm_mode: 0 },
    VexBasisRule { cls: VexBasisClass::LoadMem, map: 1, pp_mask: 4, l_mask: 7, w: 0, opc: 111, kind_mask: 3, rm_mode: 0 },
    VexBasisRule { cls: VexBasisClass::LoadMem, map: 1, pp_mask: 4, l_mask: 7, w: 0, opc: 126, kind_mask: 3, rm_mode: 0 },
    VexBasisRule { cls: VexBasisClass::LoadMem, map: 2, pp_mask: 2, l_mask: 7, w: 0, opc: 19, kind_mask: 3, rm_mode: 0 },
    VexBasisRule { cls: VexBasisClass::LoadMem, map: 2, pp_mask: 2, l_mask: 7, w: 0, opc: 24, kind_mask: 3, rm_mode: 0 },
    VexBasisRule { cls: VexBasisClass::LoadMem, map: 2, pp_mask: 2, l_mask: 7, w: 0, opc: 32, kind_mask: 3, rm_mode: 0 },
    VexBasisRule { cls: VexBasisClass::LoadMem, map: 2, pp_mask: 2, l_mask: 7, w: 0, opc: 48, kind_mask: 3, rm_mode: 0 },
    VexBasisRule { cls: VexBasisClass::LoadMem, map: 2, pp_mask: 2, l_mask: 7, w: 0, opc: 51, kind_mask: 3, rm_mode: 0 },
    VexBasisRule { cls: VexBasisClass::LoadMem, map: 2, pp_mask: 2, l_mask: 7, w: 0, opc: 53, kind_mask: 3, rm_mode: 0 },
    VexBasisRule { cls: VexBasisClass::LoadMem, map: 2, pp_mask: 2, l_mask: 7, w: 0, opc: 88, kind_mask: 3, rm_mode: 0 },
    VexBasisRule { cls: VexBasisClass::LoadMem, map: 2, pp_mask: 2, l_mask: 7, w: 0, opc: 89, kind_mask: 3, rm_mode: 0 },
    VexBasisRule { cls: VexBasisClass::LoadMem, map: 2, pp_mask: 2, l_mask: 7, w: 0, opc: 120, kind_mask: 3, rm_mode: 0 },
    VexBasisRule { cls: VexBasisClass::LoadMem, map: 2, pp_mask: 2, l_mask: 7, w: 0, opc: 121, kind_mask: 3, rm_mode: 0 },
    VexBasisRule { cls: VexBasisClass::LoadReg, map: 1, pp_mask: 2, l_mask: 1, w: 0, opc: 110, kind_mask: 3, rm_mode: 1 },
    VexBasisRule { cls: VexBasisClass::LoadReg, map: 2, pp_mask: 2, l_mask: 1, w: 0, opc: 19, kind_mask: 3, rm_mode: 2 },
    VexBasisRule { cls: VexBasisClass::StoreMem, map: 1, pp_mask: 15, l_mask: 7, w: 0, opc: 17, kind_mask: 3, rm_mode: 0 },
    VexBasisRule { cls: VexBasisClass::StoreMem, map: 1, pp_mask: 2, l_mask: 7, w: 0, opc: 214, kind_mask: 3, rm_mode: 0 },
    VexBasisRule { cls: VexBasisClass::StoreMem, map: 1, pp_mask: 4, l_mask: 7, w: 0, opc: 127, kind_mask: 3, rm_mode: 0 },
    VexBasisRule { cls: VexBasisClass::FmaF32Scalar, map: 2, pp_mask: 2, l_mask: 1, w: 0, opc: 153, kind_mask: 1, rm_mode: 0 },
    VexBasisRule { cls: VexBasisClass::FmaF32Scalar, map: 2, pp_mask: 2, l_mask: 1, w: 0, opc: 169, kind_mask: 1, rm_mode: 0 },
    VexBasisRule { cls: VexBasisClass::FmaF32Scalar, map: 2, pp_mask: 2, l_mask: 1, w: 0, opc: 185, kind_mask: 1, rm_mode: 0 },
    VexBasisRule { cls: VexBasisClass::FmaF32Packed, map: 2, pp_mask: 2, l_mask: 2, w: 0, opc: 152, kind_mask: 1, rm_mode: 0 },
    VexBasisRule { cls: VexBasisClass::FmaF32Packed, map: 2, pp_mask: 2, l_mask: 2, w: 0, opc: 168, kind_mask: 1, rm_mode: 0 },
    VexBasisRule { cls: VexBasisClass::FmaF32Packed, map: 2, pp_mask: 2, l_mask: 2, w: 0, opc: 184, kind_mask: 1, rm_mode: 0 },
    VexBasisRule { cls: VexBasisClass::FmaF32Packed, map: 2, pp_mask: 2, l_mask: 7, w: 0, opc: 184, kind_mask: 2, rm_mode: 0 },
    VexBasisRule { cls: VexBasisClass::FmaF64Scalar, map: 2, pp_mask: 2, l_mask: 1, w: 1, opc: 153, kind_mask: 1, rm_mode: 0 },
    VexBasisRule { cls: VexBasisClass::FmaF64Scalar, map: 2, pp_mask: 2, l_mask: 1, w: 1, opc: 169, kind_mask: 1, rm_mode: 0 },
    VexBasisRule { cls: VexBasisClass::FmaF64Scalar, map: 2, pp_mask: 2, l_mask: 1, w: 1, opc: 185, kind_mask: 1, rm_mode: 0 },
    VexBasisRule { cls: VexBasisClass::FmaF64Packed, map: 2, pp_mask: 2, l_mask: 2, w: 1, opc: 152, kind_mask: 1, rm_mode: 0 },
    VexBasisRule { cls: VexBasisClass::FmaF64Packed, map: 2, pp_mask: 2, l_mask: 2, w: 1, opc: 168, kind_mask: 1, rm_mode: 0 },
    VexBasisRule { cls: VexBasisClass::FmaF64Packed, map: 2, pp_mask: 2, l_mask: 2, w: 1, opc: 184, kind_mask: 1, rm_mode: 0 },
];
