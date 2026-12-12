//! Empirical corpus constants and the 10-kernel Zipfian catalog.

#![forbid(unsafe_code)]

use super::ops::{
    NOSTD_HEX_ENCODE_SRC, NOSTD_MEMCHR_U8_SRC, NOSTD_UTF8_ASCII_SCAN_SRC,
    SOMA_COW_DIRTY_BITMAP_SRC, SOMA_MEMORY_LAYOUT_ALIGN_SRC, SOMA_VIRTIO_QUEUE_AVAIL_SRC,
    ZPROXY_NTT_BUTTERFLY_SRC, ZPROXY_XDP_CKSUM_SRC, ZRANS_CRC32C_SW_SRC, ZRANS_RANS_STEP_SRC,
};
use super::types::{ZipfDomain, ZipfKernelShape, ZipfKernelSpec};

/// Total functions in the 5-repo audit corpus (`/tmp/soma-audit`, `zero-rans`, `zero-proxy`, `zero`, `zero-sentinel`).
pub const ZIPF_CORPUS_TOTAL_FNS: usize = 12_538;

/// Sum of functions across the 4 benchmarked systems/`no_std` domains (`8422 + 1256 + 760 + 1979`).
pub const ZIPF_BENCHMARKED_DOMAIN_FNS: usize = 12_417;

pub const ZIPF_DOMAIN_SOMA_FNS: usize = 8_422;
pub const ZIPF_DOMAIN_ZRANS_FNS: usize = 1_256;
pub const ZIPF_DOMAIN_ZPROXY_FNS: usize = 760;
pub const ZIPF_DOMAIN_NOSTD_FNS: usize = 1_979;

/// Ten Zipfian-weighted `no_std`/systems kernels across SOMA, `zero-rans`, `zero-proxy`, and `no_std` core.
///
/// Weights reflect each domain's measured corpus share split by within-domain Zipfian `1/rank` decay,
/// normalized to `1000` permille (`1.000`).
pub const ZIPF_H2H_KERNELS: &[ZipfKernelSpec] = &[
    ZipfKernelSpec {
        name: "soma_virtio_queue_avail",
        domain: ZipfDomain::Soma,
        weight_permille: 370,
        weight: 0.370,
        shape: ZipfKernelShape::SliceLoop,
        elems: 256,
        use_mir_fe: false,
        source: SOMA_VIRTIO_QUEUE_AVAIL_SRC,
    },
    ZipfKernelSpec {
        name: "soma_cow_dirty_bitmap",
        domain: ZipfDomain::Soma,
        weight_permille: 185,
        weight: 0.185,
        shape: ZipfKernelShape::SliceLoop,
        elems: 1024,
        use_mir_fe: false,
        source: SOMA_COW_DIRTY_BITMAP_SRC,
    },
    ZipfKernelSpec {
        name: "soma_memory_layout_align",
        domain: ZipfDomain::Soma,
        weight_permille: 123,
        weight: 0.123,
        shape: ZipfKernelShape::Batch8,
        elems: 8,
        use_mir_fe: false,
        source: SOMA_MEMORY_LAYOUT_ALIGN_SRC,
    },
    ZipfKernelSpec {
        name: "zrans_crc32c_sw",
        domain: ZipfDomain::ZeroRans,
        weight_permille: 68,
        weight: 0.068,
        shape: ZipfKernelShape::SliceLoop,
        elems: 256,
        use_mir_fe: false,
        source: ZRANS_CRC32C_SW_SRC,
    },
    ZipfKernelSpec {
        name: "zrans_rans_step",
        domain: ZipfDomain::ZeroRans,
        weight_permille: 33,
        weight: 0.033,
        shape: ZipfKernelShape::Batch8ZeroD,
        elems: 8,
        use_mir_fe: false,
        source: ZRANS_RANS_STEP_SRC,
    },
    ZipfKernelSpec {
        name: "zproxy_ntt_butterfly",
        domain: ZipfDomain::ZeroProxy,
        weight_permille: 41,
        weight: 0.041,
        shape: ZipfKernelShape::Batch8ZeroD,
        elems: 8,
        use_mir_fe: false,
        source: ZPROXY_NTT_BUTTERFLY_SRC,
    },
    ZipfKernelSpec {
        name: "zproxy_xdp_cksum",
        domain: ZipfDomain::ZeroProxy,
        weight_permille: 21,
        weight: 0.021,
        shape: ZipfKernelShape::SliceLoop,
        elems: 256,
        use_mir_fe: false,
        source: ZPROXY_XDP_CKSUM_SRC,
    },
    ZipfKernelSpec {
        name: "nostd_memchr_u8",
        domain: ZipfDomain::NostdCore,
        weight_permille: 87,
        weight: 0.087,
        shape: ZipfKernelShape::SliceLoop,
        elems: 1024,
        use_mir_fe: false,
        source: NOSTD_MEMCHR_U8_SRC,
    },
    ZipfKernelSpec {
        name: "nostd_hex_encode",
        domain: ZipfDomain::NostdCore,
        weight_permille: 43,
        weight: 0.043,
        shape: ZipfKernelShape::Batch8,
        elems: 8,
        use_mir_fe: false,
        source: NOSTD_HEX_ENCODE_SRC,
    },
    ZipfKernelSpec {
        name: "nostd_utf8_ascii_scan",
        domain: ZipfDomain::NostdCore,
        weight_permille: 29,
        weight: 0.029,
        shape: ZipfKernelShape::SliceLoop,
        elems: 1024,
        use_mir_fe: false,
        source: NOSTD_UTF8_ASCII_SCAN_SRC,
    },
];
