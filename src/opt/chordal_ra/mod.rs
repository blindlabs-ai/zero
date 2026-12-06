//! Exact RVSDG SSA liveness, O(V + E) Maximum Cardinality Search (MCS) chordal
//! graph coloring, cost-guided rematerialization, and cycle-broken `Theta`
//! back-edge parallel-move sequentialization.

mod consts;
mod ops;
mod types;

#[cfg(test)]
mod tests;

pub(crate) use ops::abi::{classify_buf_len_liveness, node_reg_class};
pub(crate) use ops::alloc::allocate_registers_prevalidated;
pub use ops::alloc::{allocate_module_registers, allocate_registers};
pub(crate) use types::LivenessGraph;
