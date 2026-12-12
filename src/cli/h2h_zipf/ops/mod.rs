//! Operations submodules for the Zipfian `no_std`/systems benchmark suite.

#![forbid(unsafe_code)]

pub mod driver_c;
mod driver_c_hdr;
pub mod driver_rustc;
pub mod kernels_nostd;
pub mod kernels_rans_proxy;
pub mod kernels_soma;
pub mod report;
pub mod runner;

pub use kernels_nostd::*;
pub use kernels_rans_proxy::*;
pub use kernels_soma::*;
pub use report::format_zipf_h2h_section;
pub use runner::{
    compute_zipf_summary, execute_zipf_h2h_bench, execute_zipf_h2h_bench_with_mode,
    run_zipf_h2h_bench, run_zipf_h2h_bench_with_mode, splitmix64,
};
