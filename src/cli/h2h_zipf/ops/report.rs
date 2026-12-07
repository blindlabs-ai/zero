//! Markdown/Text and JSON formatting for the Zipfian-weighted `no_std`/systems
//! head-to-head benchmark suite with 6-tuple SQ-Fiber telemetry (`B_inner`, `H_spill`).

#![forbid(unsafe_code)]

use std::fmt::Write as _;

use crate::cli::bench_h2h::opt_f64_json;

use super::super::types::{ZipfH2hReport, ZipfSqFiberRow};

fn write_fiber_json(s: &mut String, fibers: &[ZipfSqFiberRow]) {
    s.push_str(",\"fiber_metrics\":[");
    for (idx, f) in fibers.iter().enumerate() {
        if idx > 0 {
            s.push(',');
        }
        let _ = write!(
            s,
            "{{\"kernel\":\"{}\",\"s_zero_us\":{:.2},\"s_rustc_us\":{:.2},\"q_vs_rustc\":{:.4},\"b_inner\":{},\"h_spill\":{},\"oracle_type\":\"{}\"}}",
            f.kernel, f.s_zero_us, f.s_rustc_us, f.q_vs_rustc, f.b_inner, f.h_spill, f.oracle_type
        );
    }
    s.push(']');
}

/// Formats the Zipfian-weighted section as Markdown/Text or JSON fragment.
#[must_use]
pub fn format_zipf_h2h_section(rep: &ZipfH2hReport, as_json: bool) -> String {
    if as_json {
        let mut s = format!(
            "\"zipf_corpus_fns\":{},\"zipf_benchmarked_domain_fns\":{},\"zipf_rows\":[",
            rep.summary.corpus_total_fns, rep.summary.benchmarked_domain_fns
        );
        for (idx, r) in rep.rows.iter().enumerate() {
            if idx > 0 {
                s.push(',');
            }
            let _ = write!(
                s,
                "{{\"domain\":\"{}\",\"kernel\":\"{}\",\"weight_permille\":{},\"weight\":{:.3},\"elems\":{},\"rustc_ns\":{:.4},\"zero_ns\":{:.4},\"speedup_vs_rustc\":{:.4},\"zero_cc_ns\":{},\"zero_cc_note\":\"{}\",\"zero_compile_us\":{:.2},\"zero_cc_compile_us\":{},\"tcb_us\":{:.2},\"insns\":{},\"vex_c4\":{},\"spills\":{},\"proof_tier\":\"{}\",\"outcome\":\"{}\"}}",
                r.domain,
                r.kernel,
                r.weight_permille,
                r.weight,
                r.elems,
                r.rustc_ns,
                r.zero_ns,
                r.speedup_vs_rustc,
                opt_f64_json(r.zero_cc_ns, 4),
                r.zero_cc_note,
                r.zero_compile_us,
                opt_f64_json(r.zero_cc_compile_us, 2),
                r.tcb_us,
                r.insns,
                r.vex_c4,
                r.spills,
                r.proof_tier.as_str(),
                r.outcome
            );
        }
        s.push(']');
        write_fiber_json(&mut s, &rep.fiber_metrics);
        let _ = write!(
            s,
            ",\"zipf_summary\":{{\"total_weight_permille\":{},\"geomean_vs_rustc\":{:.4},\"winsorized_geomean_vs_rustc\":{:.4},\"min_kernel_ratio\":{:.4},\"p10_kernel_ratio\":{:.4},\"pure_native_zero_min_ratio\":{:.4},\"pure_native_zero_geomean\":{:.4},\"global_local_composite_min_ratio\":{:.4},\"global_local_composite_geomean\":{:.4},\"setup_ratio_s_zero_over_rustc\":{:.4},\"memchr_vs_simd_peer\":{:.4},\"strict_simd_geomean_vs_rustc\":{:.4},\"strict_simd_winsorized_geomean\":{:.4},\"strict_simd\":{},\"geomean_vs_zcc\":{},\"zcc_supported_count\":{},\"zero_total_compile_us\":{:.2},\"rustc_total_compile_us\":{:.2},\"zero_cc_total_compile_us\":{},\"wins\":{},\"ties\":{},\"losses\":{},\"max_b_inner\":{},\"total_h_spill\":{}}}",
            rep.summary.total_weight_permille,
            rep.summary.geomean_vs_rustc,
            rep.summary.winsorized_geomean_vs_rustc,
            rep.summary.min_kernel_ratio,
            rep.summary.p10_kernel_ratio,
            rep.summary.pure_native_zero_min_ratio,
            rep.summary.pure_native_zero_geomean,
            rep.summary.global_local_composite_min_ratio,
            rep.summary.global_local_composite_geomean,
            rep.summary.setup_ratio_s_zero_over_rustc,
            rep.summary.memchr_vs_simd_peer,
            rep.summary.strict_simd_geomean_vs_rustc,
            rep.summary.strict_simd_winsorized_geomean,
            rep.summary.strict_simd,
            opt_f64_json(rep.summary.geomean_vs_zcc, 4),
            rep.summary.zcc_supported_count,
            rep.summary.zero_total_compile_us,
            rep.summary.rustc_total_compile_us,
            opt_f64_json(rep.summary.zero_cc_total_compile_us, 2),
            rep.summary.wins,
            rep.summary.ties,
            rep.summary.losses,
            rep.summary.max_b_inner,
            rep.summary.total_h_spill
        );
        return s;
    }

    let mut s = String::new();
    let _ = writeln!(
        s,
        "\n## Zipfian-Weighted no_std/Systems Suite (corpus_fns={}, domain_fns={}, zero_cc={})\n",
        rep.summary.corpus_total_fns, rep.summary.benchmarked_domain_fns, rep.zero_cc_available
    );
    let _ = writeln!(
        s,
        "Zipfian-weighted `no_std`/systems microkernels modeled on audited SOMA/`zero-rans`/`zero-proxy`/`zero` domains (distilled single-kernel benchmarks weighted by empirical corpus counts; distinct from whole-crate unmodified SOMA `native_elf` binaries).\n"
    );
    let _ = writeln!(
        s,
        "| Domain | Kernel | Zipf Weight | Elems | rustc -O3 (ns) | zero (ns) | zero vs rustc | zero-cc (ns) | zero S (us) | zcc S (us) | Verdict | Proof Tier | TCB (us) | Insns | 0xC4 VEX | Spills | B_inner | H_spill |"
    );
    let _ = writeln!(
        s,
        "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|---:|---:|:---:|---:|---:|---:|"
    );
    for (idx, r) in rep.rows.iter().enumerate() {
        let zcc_str = match r.zero_cc_ns {
            Some(v) => format!("{v:.3}"),
            None => r.zero_cc_note.clone(),
        };
        let zcc_s_str = match r.zero_cc_compile_us {
            Some(us) => format!("{us:.1}"),
            None => "N/A".to_owned(),
        };
        let (b_inner, h_spill) = rep
            .fiber_metrics
            .get(idx)
            .map_or((0, r.spills), |f| (f.b_inner, f.h_spill));
        let _ = writeln!(
            s,
            "| `{}` | `{}` | {:.3} ({} permille) | {} | {:.3} | {:.3} | {:.2}x | {} | {:.1} | {} | {} | `{}` | {:.1} | {} | {} | {} | {} | {} |",
            r.domain,
            r.kernel,
            r.weight,
            r.weight_permille,
            r.elems,
            r.rustc_ns,
            r.zero_ns,
            r.speedup_vs_rustc,
            zcc_str,
            r.zero_compile_us,
            zcc_s_str,
            r.outcome,
            r.proof_tier.as_str(),
            r.tcb_us,
            r.insns,
            if r.vex_c4 { "YES" } else { "NO" },
            r.spills,
            b_inner,
            h_spill
        );
    }
    let zcc_gm = rep
        .summary
        .geomean_vs_zcc
        .map_or_else(|| "N/A".to_owned(), |g| format!("{g:.3}x"));
    let zcc_s_tot = rep
        .summary
        .zero_cc_total_compile_us
        .map_or_else(|| "N/A".to_owned(), |us| format!("{us:.1} us"));
    let _ = writeln!(
        s,
        "\nZipfian Summary: weight_sum={} permille, zipf_geomean_vs_rustc={:.3}x, winsorized_geomean_4x={:.3}x, min_kernel_ratio={:.3}x, p10_kernel_ratio={:.3}x, pure_native_zero_min_ratio={:.3}x, pure_native_zero_geomean={:.3}x, global_local_composite_min_ratio={:.3}x, global_local_composite_geomean={:.3}x, memchr_vs_simd_peer={:.3}x, strict_simd_geomean={:.3}x (winsorized={:.3}x, strict_simd={}), zipf_geomean_vs_zero_cc={} (supported={}/10), wins={}, ties={}, losses={}, max_b_inner={}, total_h_spill={}",
        rep.summary.total_weight_permille,
        rep.summary.geomean_vs_rustc,
        rep.summary.winsorized_geomean_vs_rustc,
        rep.summary.min_kernel_ratio,
        rep.summary.p10_kernel_ratio,
        rep.summary.pure_native_zero_min_ratio,
        rep.summary.pure_native_zero_geomean,
        rep.summary.global_local_composite_min_ratio,
        rep.summary.global_local_composite_geomean,
        rep.summary.memchr_vs_simd_peer,
        rep.summary.strict_simd_geomean_vs_rustc,
        rep.summary.strict_simd_winsorized_geomean,
        rep.summary.strict_simd,
        zcc_gm,
        rep.summary.zcc_supported_count,
        rep.summary.wins,
        rep.summary.ties,
        rep.summary.losses,
        rep.summary.max_b_inner,
        rep.summary.total_h_spill
    );
    let _ = writeln!(
        s,
        "2D SQ-Space Setup S: zero_total_compile_us={:.1} us (includes zero-tcb), rustc_staticlib_10fn_us={:.1} us, setup_ratio_s_zero_over_rustc={:.4}, zero_cc_supported_total_us={}",
        rep.summary.zero_total_compile_us,
        rep.summary.rustc_total_compile_us,
        rep.summary.setup_ratio_s_zero_over_rustc,
        zcc_s_tot
    );
    s
}
