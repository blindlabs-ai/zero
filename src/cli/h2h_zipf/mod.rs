//! Zipfian-weighted `no_std`/systems head-to-head benchmark suite grounded in
//! SOMA, `zero-rans`, `zero-proxy`, and `no_std` core byte-scanning kernels.

#![forbid(unsafe_code)]

pub mod consts;
pub mod ops;
pub mod types;

pub use consts::{
    ZIPF_BENCHMARKED_DOMAIN_FNS, ZIPF_CORPUS_TOTAL_FNS, ZIPF_DOMAIN_NOSTD_FNS,
    ZIPF_DOMAIN_SOMA_FNS, ZIPF_DOMAIN_ZPROXY_FNS, ZIPF_DOMAIN_ZRANS_FNS, ZIPF_H2H_KERNELS,
};
pub use ops::{
    compute_zipf_summary, execute_zipf_h2h_bench, execute_zipf_h2h_bench_with_mode,
    format_zipf_h2h_section, run_zipf_h2h_bench, run_zipf_h2h_bench_with_mode, splitmix64,
};
pub use types::{
    ZipfDomain, ZipfH2hReport, ZipfH2hRow, ZipfH2hSummary, ZipfKernelShape, ZipfKernelSpec,
    ZipfSqFiberRow,
};
