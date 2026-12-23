//! Operations submodules for `--h2h-soma-replay` and `B_inner` branch scanning.

#![forbid(unsafe_code)]

pub mod branch_scan;
pub mod discover;
pub mod energy;
pub mod replay;
pub mod report;

pub use branch_scan::count_inner_loop_cond_branches;
pub use discover::{discover_native_elf_candidates, resolve_replay_dir};
pub use energy::{
    ENERGY_SOURCE_RAPL_HW, ENERGY_SOURCE_ZEN2_MODEL, EnergyTelemetry, RAPL_ENERGY_UJ_PATH,
    compute_energy_from_counts, compute_x86_energy_telemetry, probe_rapl_energy_uj,
    rapl_delta_pj, read_rapl_energy_uj, select_energy_telemetry,
};
pub use replay::{execute_soma_replay, replay_one_candidate};
pub use report::{format_soma_replay_report, run_soma_replay_cli};
