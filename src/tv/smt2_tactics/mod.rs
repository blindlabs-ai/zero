//! Sound SMT-LIB2 bitvector DAG CSE, algebraic/array normalization, and
//! Z3 4.15.1 tactic portfolio for `SmtBuilder`.

use std::collections::{HashMap, HashSet};

use crate::tv::smt2_bv_norm::BvLaneNorm;

mod normalize;
mod simplify_bv;
mod tactic_cmd;

pub(crate) use normalize::{
    parse_extend_op, parse_extend_parts, parse_extract_op, parse_extract_parts, simplify_not,
};
pub(crate) use tactic_cmd::check_sat_tactic_cmd;

/// Result of preparing a bitvector or array definition for DAG hash-consing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DefinePlan {
    Reuse(String),
    Emit { canonical: String },
}

/// Per-`SmtBuilder` hash-consing, alias, width, and array-store tracker.
#[derive(Clone, Debug, Default)]
pub(crate) struct SmtNormalizer {
    aliases: HashMap<String, String>,
    widths: HashMap<String, u16>,
    bv_cse: HashMap<(u16, String), String>,
    bool_cse: HashMap<String, String>,
    arr_cse: HashMap<String, String>,
    arr_stores: HashMap<String, (String, String, String)>,
    arr_consts: HashMap<String, String>,
    sign_masks: HashMap<String, (String, u16)>,
    lanes: BvLaneNorm,
    seen_assertions: HashSet<String>,
    nowrap_strides: HashMap<(String, u16), u128>,
    unsigned_upper_bounds: Vec<(String, u16, u128, String)>,
    uses_fp: bool,
    simd_bv_tactic: bool,
}
