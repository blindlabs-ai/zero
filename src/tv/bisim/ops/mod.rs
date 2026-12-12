//! Operations for `QF_BV` symbolic loop-step execution and Z3 bisimulation verification.

pub mod mem_buf;
pub mod online_algebra;
pub mod online_bridge;
pub mod online_elf;
pub mod online_mutate;
pub mod step_smt;
pub mod step_vex;
pub mod verify;

pub use online_algebra::vec_algebra_kind_tag;
pub use online_elf::{OnlineElfBisimReport, verify_compiled_monoid_online_elf};
pub use online_mutate::{
    VecMutationSite, find_live_vec_mutation_site, patch_elf64_exec_text_byte,
    patch_elf64_rel_text_byte, phys_to_hw_gpr,
};
pub use verify::verify_step_bisim;
