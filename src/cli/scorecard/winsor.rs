//! Pure statistical and operator-norm helpers for robust benchmark aggregation:
//! - Winsorized geometric mean (`cap = 4.0x` upper tail cap without mutating downside floor)
//! - Worst-case (`min_kernel_ratio`) and `p10_kernel_ratio` edge summaries
//! - Dudect Welch two-sample `|t|` timing leakage test (`|t| >= 4.5` threshold)

#![forbid(unsafe_code)]

/// Default upper winsorization cap (`4.0x`) preventing single-outlier geomean inflation.
pub const DEFAULT_WINSOR_CAP: f64 = 4.0;

/// Standard Dudect Welch `|t|` leakage threshold (`4.5` ~ 99.999% confidence).
pub const DUDECT_T_THRESHOLD: f64 = 4.5;

/// Weighted geometric mean over `(weight, ratio)` pairs, optionally capping ratios at `cap`.
///
/// Ratios are clamped only from below at `1e-9` to prevent `ln(0)` and capped from above
/// at `cap` when `cap > 0.0` (never lifting downside losses below `1.0`).
#[must_use]
pub fn weighted_geomean_capped(pairs: &[(f64, f64)], cap: Option<f64>) -> f64 {
    let mut w_sum = 0.0_f64;
    let mut log_sum = 0.0_f64;
    for &(w, raw_ratio) in pairs {
        if w <= 0.0 {
            continue;
        }
        let mut r = raw_ratio.max(1e-9);
        if let Some(c) = cap
            && c > 0.0
            && r > c
        {
            r = c;
        }
        w_sum += w;
        log_sum += w * r.ln();
    }
    if w_sum > 0.0 {
        (log_sum / w_sum).exp()
    } else {
        1.0
    }
}

/// Unweighted raw geometric mean over `ratios`.
#[must_use]
pub fn raw_geomean(ratios: &[f64]) -> f64 {
    winsorized_geomean(ratios, 0.0)
}

/// Unweighted winsorized geometric mean capping upside ratios at `cap` (`4.0x`; `<= 0.0` disables cap).
#[must_use]
pub fn winsorized_geomean(ratios: &[f64], cap: f64) -> f64 {
    if ratios.is_empty() {
        return 1.0;
    }
    let log_sum: f64 = ratios
        .iter()
        .map(|&r| {
            let floored = r.max(1e-9);
            let capped = if cap > 0.0 && floored > cap {
                cap
            } else {
                floored
            };
            capped.ln()
        })
        .sum();
    (log_sum / (ratios.len() as f64)).exp()
}

/// Returns `(min_ratio, p10_ratio)` across `ratios` (`(1.0, 1.0)` when empty).
#[must_use]
pub fn min_and_p10_ratio(ratios: &[f64]) -> (f64, f64) {
    if ratios.is_empty() {
        return (1.0, 1.0);
    }
    let mut sorted: Vec<f64> = ratios.iter().copied().filter(|x| x.is_finite()).collect();
    if sorted.is_empty() {
        return (1.0, 1.0);
    }
    sorted.sort_by(|a, b| a.total_cmp(b));
    let min_val = sorted[0];
    if sorted.len() == 1 {
        return (min_val, min_val);
    }
    let pos = 0.10 * ((sorted.len() - 1) as f64);
    let lo_idx = pos.floor() as usize;
    let hi_idx = (lo_idx + 1).min(sorted.len() - 1);
    let frac = pos - (lo_idx as f64);
    let p10 = sorted[lo_idx] + frac * (sorted[hi_idx] - sorted[lo_idx]);
    (min_val, p10)
}

/// Computes sample mean and unbiased sample variance (`ddof = 1`).
fn mean_and_var(samples: &[f64]) -> Option<(f64, f64)> {
    let n = samples.len();
    if n < 2 {
        return None;
    }
    let nf = n as f64;
    let mean = samples.iter().sum::<f64>() / nf;
    let ss: f64 = samples.iter().map(|&x| (x - mean) * (x - mean)).sum();
    Some((mean, ss / ((n - 1) as f64)))
}

/// Computes Welch's two-sample `|t|` statistic (Dudect timing side-channel detector).
///
/// Returns `0.0` when fewer than 2 samples exist in either class or when both classes
/// are identical constants; returns a large finite sentinel (`1e6`) when classes are
/// distinct zero-variance constants.
#[must_use]
pub fn welch_t_abs(class_a: &[f64], class_b: &[f64]) -> f64 {
    let (Some((ma, va)), Some((mb, vb))) = (mean_and_var(class_a), mean_and_var(class_b)) else {
        return 0.0;
    };
    let diff = (ma - mb).abs();
    let se_sq = (va / (class_a.len() as f64)) + (vb / (class_b.len() as f64));
    if se_sq <= 1e-18 {
        if diff <= 1e-12 { 0.0 } else { 1_000_000.0 }
    } else {
        diff / se_sq.sqrt()
    }
}

/// Trims top-5% OS scheduler preemption spikes per class and computes Dudect Welch `|t|`.
#[must_use]
pub fn dudect_trimmed_welch_t(class_a: &[f64], class_b: &[f64]) -> f64 {
    fn trim_upper(vals: &[f64]) -> Vec<f64> {
        let mut s: Vec<f64> = vals.iter().copied().filter(|x| x.is_finite()).collect();
        s.sort_by(|a, b| a.total_cmp(b));
        if s.len() >= 20 {
            let keep = (s.len() * 19) / 20;
            s.truncate(keep.max(2));
        }
        s
    }
    let ta = trim_upper(class_a);
    let tb = trim_upper(class_b);
    welch_t_abs(&ta, &tb)
}
