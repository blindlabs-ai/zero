//! Multi-corpus Zipfian blocker aggregation and per-file tail-latency collector.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use crate::ir::ArchProfile;

use crate::audit::catalyze::{
    CatalyzeOptions, CatalyzeReport, catalyze_dir, catalyze_source, weighted_m_obs_permille,
};
use crate::audit::scanner::{load_crate_sources, parallel_map_indexed};

use super::super::types::{FileTailEntry, ZipfBucket, ZipfConfig, ZipfProfileReport};
use super::canon::canonicalize_blocker;

struct BucketAccum {
    kind: String,
    template: String,
    fn_count: usize,
    total_weight: u64,
    sample_weight: u64,
    sample_file: String,
    sample_fn: String,
    sample_line: usize,
}

fn accumulate_report(
    agg: &mut ZipfProfileReport,
    rep: &CatalyzeReport,
    buckets: &mut BTreeMap<String, BucketAccum>,
) -> bool {
    agg.files_scanned += rep.files_scanned;
    agg.lines_scanned += rep.lines_scanned;
    agg.total_fns += rep.fns_scanned;
    agg.tcb_compiled_fns += rep.tcb_compiled_fns;
    agg.native_elf_fns += rep.native_elf_fns;
    agg.mir_barrier_tcb_fns += rep.mir_barrier_tcb_fns;
    agg.fe_fallback_tcb_fns += rep.fe_fallback_tcb_fns;
    agg.static_prover_fns += rep.static_prover_fns;
    agg.async_mealy_fns += rep.async_mealy_fns;
    agg.host_shell_fns += rep.host_shell_fns;
    agg.proven_fns += rep.proven_fns;
    agg.censored_fns += rep.censored_fns;
    agg.proven_weight = agg.proven_weight.saturating_add(rep.proven_weight);
    agg.total_censored_weight = agg
        .total_censored_weight
        .saturating_add(rep.censored_weight);
    for b in &rep.blockers {
        let (kind, template) = canonicalize_blocker(b.kind, &b.detail);
        let key = format!("{kind}:{template}");
        let e = buckets.entry(key).or_insert_with(|| BucketAccum {
            kind,
            template,
            fn_count: 0,
            total_weight: 0,
            sample_weight: 0,
            sample_file: b.file.clone(),
            sample_fn: b.fn_name.clone(),
            sample_line: b.line,
        });
        e.fn_count += 1;
        e.total_weight = e.total_weight.saturating_add(b.weight);
        let better = b.weight > e.sample_weight
            || (b.weight == e.sample_weight
                && (&b.file, b.line, &b.fn_name) < (&e.sample_file, e.sample_line, &e.sample_fn));
        if better {
            e.sample_weight = b.weight;
            e.sample_file = b.file.clone();
            e.sample_fn = b.fn_name.clone();
            e.sample_line = b.line;
        }
    }
    rep.tiers_conserved()
}

struct FastPermille {
    denom: u64,
    mul: u128,
    shift: u32,
    is_pow2: bool,
}

#[cold]
fn permille_slow(w: u64, denom: u64) -> u32 {
    ((u128::from(w) * 1000) / u128::from(denom)) as u32
}

impl FastPermille {
    fn new(total_w: u64) -> Self {
        if total_w == 0 {
            return Self {
                denom: 0,
                mul: 0,
                shift: 0,
                is_pow2: true,
            };
        }
        if total_w.is_power_of_two() {
            return Self {
                denom: total_w,
                mul: 0,
                shift: total_w.trailing_zeros(),
                is_pow2: true,
            };
        }
        let s = total_w.leading_zeros();
        let d_n = total_w << s;
        let mul = (1000u128 << 116) / u128::from(d_n);
        Self {
            denom: total_w,
            mul,
            shift: s,
            is_pow2: false,
        }
    }

    #[inline]
    fn eval(&self, w: u64) -> u32 {
        if self.denom == 0 {
            return 0;
        }
        if self.is_pow2 {
            return ((u128::from(w) * 1000) >> self.shift) as u32;
        }
        if w > self.denom {
            return permille_slow(w, self.denom);
        }
        let w_n = u128::from(w << self.shift);
        let mut q = (w_n * self.mul) >> 116;
        if (q + 1) * u128::from(self.denom) <= u128::from(w) * 1000 {
            q += 1;
        }
        q as u32
    }
}

fn finalize_buckets(
    map: BTreeMap<String, BucketAccum>,
    total_w: u64,
    top_k: usize,
) -> (usize, Vec<ZipfBucket>) {
    let mut list: Vec<(String, BucketAccum)> = map.into_iter().collect();
    list.sort_by(|(ka, a), (kb, b)| {
        b.total_weight
            .cmp(&a.total_weight)
            .then_with(|| b.fn_count.cmp(&a.fn_count))
            .then_with(|| ka.cmp(kb))
    });
    let total_buckets = list.len();
    let pm = FastPermille::new(total_w);
    let mut running_w = 0u64;
    let mut out = Vec::new();
    for (idx, (key, acc)) in list.into_iter().enumerate() {
        running_w = running_w.saturating_add(acc.total_weight);
        if top_k > 0 && idx >= top_k {
            continue;
        }
        let share_permille = pm.eval(acc.total_weight);
        let cum_permille = pm.eval(running_w);
        out.push(ZipfBucket {
            rank: idx + 1,
            key,
            kind: acc.kind,
            template: acc.template,
            fn_count: acc.fn_count,
            total_weight: acc.total_weight,
            share_permille,
            cum_permille,
            sample_file: acc.sample_file,
            sample_fn: acc.sample_fn,
            sample_line: acc.sample_line,
        });
    }
    (total_buckets, out)
}

fn finalize_tail_latencies(
    mut entries: Vec<FileTailEntry>,
    tail_k: usize,
) -> (u64, u64, u64, Vec<FileTailEntry>) {
    if entries.is_empty() {
        return (0, 0, 0, Vec::new());
    }
    let mut walls: Vec<u64> = entries.iter().map(|e| e.wall_us).collect();
    walls.sort_unstable();
    let n = walls.len();
    let median = if n % 2 == 1 {
        walls[n / 2]
    } else {
        (walls[n / 2 - 1] + walls[n / 2]) / 2
    };
    entries.sort_by(|a, b| b.wall_us.cmp(&a.wall_us).then_with(|| a.file.cmp(&b.file)));
    let max_wall = entries[0].wall_us;
    let ratio = if median > 0 {
        ((max_wall as u128 * 1000) / median as u128) as u64
    } else {
        max_wall.saturating_mul(1000)
    };
    if tail_k > 0 && entries.len() > tail_k {
        entries.truncate(tail_k);
    }
    for (idx, item) in entries.iter_mut().enumerate() {
        item.rank = idx + 1;
    }
    (max_wall, median, ratio, entries)
}

/// Runs the Zipfian narrow-body profiler across one or more directory/file paths.
pub fn collect_zipf_profile(
    paths: &[PathBuf],
    cfg: &ZipfConfig,
) -> Result<ZipfProfileReport, String> {
    if paths.is_empty() {
        return Err("at least one target path is required for --zipf-profile".to_owned());
    }
    let t0 = Instant::now();
    let cat_opts = CatalyzeOptions {
        arch: ArchProfile::X86_64Avx2,
        exclude_cfg_test: cfg.exclude_cfg_test,
        audit_external: cfg.audit_external,
        include_perf: cfg.include_perf,
        skip_files: cfg.skip_files.clone(),
    };
    let exclude_tests = cat_opts.exclude_cfg_test || cat_opts.audit_external;
    let mut report = ZipfProfileReport {
        paths: paths.iter().map(|p| p.display().to_string()).collect(),
        audit_external: cfg.audit_external,
        ..ZipfProfileReport::default()
    };
    let (mut buckets_map, mut all_tails, mut all_conserved) = (BTreeMap::new(), Vec::new(), true);
    for path in paths {
        let rep = catalyze_dir(path, &cat_opts)?;
        all_conserved &= accumulate_report(&mut report, &rep, &mut buckets_map);
        let files = load_crate_sources(path, &cat_opts.skip_files, exclude_tests)?;
        all_tails.extend(parallel_map_indexed(&files, |_, (fp, src)| {
            let sub = catalyze_source(fp, src, &cat_opts);
            FileTailEntry {
                rank: 0,
                file: fp.clone(),
                fns_scanned: sub.fns_scanned,
                censored_fns: sub.censored_fns,
                wall_us: sub.elapsed_us,
            }
        }));
    }
    let proven_sum = report.tcb_compiled_fns
        + report.static_prover_fns
        + report.async_mealy_fns
        + report.host_shell_fns;
    let evidence_sum =
        report.native_elf_fns + report.mir_barrier_tcb_fns + report.fe_fallback_tcb_fns;
    report.conserved = all_conserved
        && proven_sum == report.proven_fns
        && report.proven_fns + report.censored_fns == report.total_fns
        && evidence_sum == report.tcb_compiled_fns;
    report.m_obs_permille = weighted_m_obs_permille(
        report.proven_weight,
        report.total_censored_weight,
        report.proven_fns,
        report.censored_fns,
    );
    report.count_permille = if report.total_fns > 0 {
        ((report.proven_fns as u128 * 1000) / report.total_fns as u128) as u32
    } else {
        0
    };
    let (total_buckets, buckets) =
        finalize_buckets(buckets_map, report.total_censored_weight, cfg.top_k);
    report.total_buckets = total_buckets;
    report.buckets = buckets;
    let (max_w, med_w, ratio, tails) = finalize_tail_latencies(all_tails, cfg.tail_k);
    report.max_wall_us = max_w;
    report.median_wall_us = med_w;
    report.spectral_ratio_permille = ratio;
    report.tail_files = tails;
    report.elapsed_us = t0.elapsed().as_micros() as u64;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::FastPermille;

    #[test]
    fn fast_permille_exact_boundaries() {
        assert_eq!(FastPermille::new(0).eval(42), 0);
        for denom in [
            1u64,
            2,
            3,
            7,
            19,
            999,
            1000,
            1001,
            65_535,
            65_536,
            (1u64 << 63) - 1,
            1u64 << 63,
            (1u64 << 63) + 1,
            u64::MAX - 1,
            u64::MAX,
        ] {
            let pm = FastPermille::new(denom);
            for w in [0u64, 1, 2, denom / 2, denom.saturating_sub(1), denom] {
                let expected = ((u128::from(w) * 1000) / u128::from(denom)) as u32;
                assert_eq!(pm.eval(w), expected, "w={w} denom={denom}");
            }
        }
        let pm = FastPermille::new(1000);
        assert_ne!(pm.eval(100), pm.eval(101));
    }
}
