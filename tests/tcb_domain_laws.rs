#![forbid(unsafe_code)]

#[path = "common/elf_rel.rs"]
mod elf_rel;
#[path = "common/rng.rs"]
mod rng;

#[path = "tcb_domain/helpers.rs"]
mod helpers;
#[path = "tcb_domain/host_evex_laws.rs"]
mod host_evex_laws;
#[path = "tcb_domain/lowering_frame_laws.rs"]
mod lowering_frame_laws;
#[path = "tcb_domain/rewrite_barrett_laws.rs"]
mod rewrite_barrett_laws;
#[path = "tcb_domain/safety_dbm_laws.rs"]
mod safety_dbm_laws;
#[path = "tcb_domain/vex_mem_isa_laws.rs"]
mod vex_mem_isa_laws;
