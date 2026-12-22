//! Titzer Packed Algebraic Data Types (`<= 64b` disjoint bit-interval solver + RVSDG encode/decode).

pub mod rewrite;
pub mod solver;
pub mod types;

pub use rewrite::{
    build_decode_function, build_encode_function, build_gamma_roundtrip_function,
    build_roundtrip_function, emit_decode_field_node, emit_decode_tag_node,
    emit_encode_variant_nodes,
};
pub use solver::{VariantPackingSolver, solve_adt_packing, validate_plan};
pub use types::{
    AdtPackError, AdtSchema, BitInterval, FieldNiche, FieldSchema, MAX_ADT_VARIANTS,
    MAX_SCALAR_BITS, MAX_VARIANT_FIELDS, PackedAdtPlan, PackedFieldSpec, PackedVariantSpec,
    TagEncoding, VariantSchema, ceil_log2_u8, default_elem_ty, low_bit_mask,
    max_unsigned_for_width,
};
