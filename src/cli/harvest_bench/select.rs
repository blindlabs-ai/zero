//! Stratified pure-kernel corpus harvester with fail-closed `H_50 + exclusions` membrane.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::audit::scanner::{load_crate_sources, scan_module_items};
use crate::cli::bench_h2h::TempDirGuard;
use crate::cli::h2h_zipf::splitmix64;
use crate::cli::offload_tier::{
    compile_and_classify_native_elf, function_has_host_effects, parse_scanned_fn,
};
use crate::cli::verify_x86_bundle_bytes;
use crate::fe::parse_rust_fn_permissive;
use crate::ir::closed_loop::function_structural_hash;
use crate::ir::util::sha256_hex;
use crate::ir::{BufAccess, Function, Op};

use super::taxonomy::is_supported_harvest_sig;
use super::types::{HarvestBenchConfig, HarvestSelectionResult, HarvestedKernel, Stratum};

static HARVEST_TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

/// Fail-closed dual-hash blind-holdout (`H_50`) and retired-exclusion (`E_987`) filter.
#[derive(Clone, Debug)]
pub struct ExclusionMembrane {
    h50_hashes: BTreeSet<String>,
    e987_names: BTreeSet<String>,
}

/// Normalizes a crate filename/directory/package name by trimming, lowercasing,
/// stripping `.crate`, and stripping a trailing `-<semver>` suffix.
#[must_use]
pub fn normalize_crate_stem(raw: &str) -> String {
    let mut s = raw.trim().to_ascii_lowercase();
    if let Some(stripped) = s.strip_suffix(".crate") {
        s = stripped.to_owned();
    }
    let bytes = s.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'-' && i > 0 {
            let tail = &s[i + 1..];
            if tail.as_bytes().first().is_some_and(u8::is_ascii_digit) {
                let first_seg = tail.split('-').next().unwrap_or("");
                if first_seg.contains('.') {
                    return s[..i].to_owned();
                }
            }
        }
    }
    s
}

/// Returns all three canonical spellings `{c, c.replace('-', "_"), c.replace('_', "-")}`.
#[must_use]
pub fn canonical_spellings(norm: &str) -> [String; 3] {
    [
        norm.to_owned(),
        norm.replace('-', "_"),
        norm.replace('_', "-"),
    ]
}

impl ExclusionMembrane {
    /// Loads BOTH `H_50` SHA-256 hashes and `E_987` exclusion names, failing CLOSED if either
    /// file is missing, unreadable, malformed, or empty.
    pub fn load(h50_path: &Path, e987_path: &Path) -> Result<Self, String> {
        let h50_raw = fs::read_to_string(h50_path).map_err(|e| {
            format!(
                "fail-closed: cannot read holdout sha256 {}: {e}",
                h50_path.display()
            )
        })?;
        let mut h50_hashes = BTreeSet::new();
        for line in h50_raw.lines() {
            let hex = line.trim().to_ascii_lowercase();
            if hex.is_empty() {
                continue;
            }
            if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(format!(
                    "fail-closed: invalid sha256 line in {}",
                    h50_path.display()
                ));
            }
            h50_hashes.insert(hex);
        }
        if h50_hashes.is_empty() {
            return Err(format!(
                "fail-closed: empty holdout sha256 file {}",
                h50_path.display()
            ));
        }

        let e987_raw = fs::read_to_string(e987_path).map_err(|e| {
            format!(
                "fail-closed: cannot read exclusion list {}: {e}",
                e987_path.display()
            )
        })?;
        let mut e987_names = BTreeSet::new();
        for line in e987_raw.lines() {
            let norm = line.trim().to_ascii_lowercase();
            if !norm.is_empty() {
                e987_names.insert(norm);
            }
        }
        if e987_names.is_empty() {
            return Err(format!(
                "fail-closed: empty exclusion list {}",
                e987_path.display()
            ));
        }

        Ok(Self {
            h50_hashes,
            e987_names,
        })
    }

    /// Returns `Some(spelling)` if `candidate` matches `H_50` via raw OR `\n` SHA-256 digest
    /// across `{c, c->_, _->-}`.
    #[must_use]
    pub fn check_h50_hit(&self, candidate: &str) -> Option<String> {
        let norm = normalize_crate_stem(candidate);
        for v in canonical_spellings(&norm) {
            let raw_hex = sha256_hex(v.as_bytes());
            let nl_hex = sha256_hex(format!("{v}\n").as_bytes());
            if self.h50_hashes.contains(&raw_hex) || self.h50_hashes.contains(&nl_hex) {
                return Some(v);
            }
        }
        None
    }

    /// Returns `Some(spelling)` if `candidate` matches `E_987` case-insensitively across `{c, c->_, _->-}`.
    #[must_use]
    pub fn check_e987_hit(&self, candidate: &str) -> Option<String> {
        let norm = normalize_crate_stem(candidate);
        for v in canonical_spellings(&norm) {
            if self.e987_names.contains(&v) {
                return Some(v);
            }
        }
        None
    }

    /// Fails closed with `Err` if `candidate` matches either `H_50` or `E_987`.
    pub fn check_crate_allowed(&self, candidate: &str) -> Result<(), String> {
        if let Some(hit) = self.check_h50_hit(candidate) {
            return Err(format!(
                "holdout membrane blocked `{candidate}` (matched H_50 digest as `{hit}`)"
            ));
        }
        if let Some(hit) = self.check_e987_hit(candidate) {
            return Err(format!(
                "exclusion membrane blocked `{candidate}` (matched exclusions entry `{hit}`)"
            ));
        }
        Ok(())
    }

    /// Fails closed if `dir` has a `zero_holdout` marker or its crate package/dir name is excluded.
    pub fn check_dir_allowed(&self, dir: &Path) -> Result<(), String> {
        if !dir.exists() {
            return Err(format!("corpus_dir does not exist: {}", dir.display()));
        }
        if dir.join("zero_holdout").exists() || dir.join(".zero_holdout").exists() {
            return Err(format!("holdout marker detected inside {}", dir.display()));
        }
        if let Some(name) = dir.file_name().and_then(|n| n.to_str()) {
            if name.to_ascii_lowercase().contains("zero_holdout") {
                return Err(format!("holdout directory name rejected: {name}"));
            }
            if dir.join("Cargo.toml").is_file() || has_direct_rs_files(dir) {
                self.check_crate_allowed(name)?;
            }
        }
        if let Some(pkg_name) = read_cargo_package_name(dir) {
            self.check_crate_allowed(&pkg_name)?;
        }
        Ok(())
    }
}

fn has_direct_rs_files(dir: &Path) -> bool {
    fs::read_dir(dir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .any(|e| e.path().extension().is_some_and(|x| x == "rs"))
}

fn read_cargo_package_name(dir: &Path) -> Option<String> {
    let toml = fs::read_to_string(dir.join("Cargo.toml")).ok()?;
    let mut in_pkg = false;
    for line in toml.lines() {
        let t = line.trim();
        if t.starts_with('[') {
            in_pkg = t == "[package]";
            continue;
        }
        if in_pkg
            && let Some(rest) = t.strip_prefix("name")
            && let Some(rhs) = rest.trim_start().strip_prefix('=')
        {
            let val = rhs.trim().trim_matches('"').trim_matches('\'');
            if !val.is_empty() {
                return Some(val.to_owned());
            }
        }
    }
    None
}

fn is_pure_harvest_ir(func: &Function) -> bool {
    if function_has_host_effects(func) || func.validate().is_err() {
        return false;
    }
    let has_data_input = func
        .params
        .iter()
        .any(|p| p.buf.is_some() || (!p.ty.is_mem_token() && !p.ty.is_ptr()));
    if !has_data_input {
        return false;
    }
    if func.params.iter().any(|p| p.buf.is_none() && p.ty.is_ptr()) {
        return false;
    }
    if func
        .bufs
        .iter()
        .any(|b| !b.elem_ty.is_int() && !b.elem_ty.is_float())
    {
        return false;
    }
    match func.return_tys.as_slice() {
        [] => func
            .bufs
            .iter()
            .any(|b| matches!(b.access, BufAccess::MutNoAlias)),
        [ty] => ty.is_int() || ty.is_float(),
        _ => false,
    }
}

fn sanitize_c_ident(raw: &str) -> String {
    let s: String = raw
        .bytes()
        .take(28)
        .map(|b| {
            if b.is_ascii_alphanumeric() || b == b'_' {
                b as char
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() { "fn".to_owned() } else { s }
}

fn is_crate_bench_or_test_path(path: &str) -> bool {
    let norm = path.replace('\\', "/");
    norm.contains("/tests/") || norm.contains("/benches/") || norm.contains("/examples/")
}

struct PoolCollector {
    seen_hashes: BTreeSet<u64>,
    duplicates_deduped: usize,
    frontend_lowering_gaps: usize,
    s_pool: Vec<HarvestedKernel>,
    m_pool: Vec<HarvestedKernel>,
    l_pool: Vec<HarvestedKernel>,
    verify_tv: bool,
    target_s: usize,
    target_m: usize,
    target_l: usize,
}

impl PoolCollector {
    fn quotas_saturated(&self) -> bool {
        self.s_pool.len() >= self.target_s
            && self.m_pool.len() >= self.target_m
            && self.l_pool.len() >= self.target_l
    }

    fn scan_crate_dir(&mut self, crate_name: &str, crate_rank: usize, dir: &Path) {
        let scan_root = if dir.join("src").is_dir() {
            dir.join("src")
        } else {
            dir.to_path_buf()
        };
        let Ok(sources) = load_crate_sources(&scan_root, &[], true) else {
            return;
        };
        for (file, src) in sources {
            if self.quotas_saturated() {
                break;
            }
            if is_crate_bench_or_test_path(&file) {
                continue;
            }
            let scan = scan_module_items(&src, true);
            let ls: Vec<&str> = src.lines().collect();
            let consts = super::harvest_module_consts(&src, &ls, &scan.fns);
            for sf in &scan.fns {
                if self.quotas_saturated() {
                    break;
                }
                let st = sf.doc_start_line.saturating_sub(1).min(ls.len());
                let en = sf.end_line.min(ls.len());
                let fn_source = ls[st..en].join("\n");
                if super::has_unresolved_harvest_refs(&fn_source, &sf.short_name) {
                    self.frontend_lowering_gaps += 1;
                    continue;
                }
                let Ok(func) = parse_scanned_fn(&src, &ls, &consts, sf, false).or_else(|_| {
                    parse_rust_fn_permissive(&format!("{consts}{fn_source}")).map_err(|e| e.message)
                }) else {
                    self.frontend_lowering_gaps += 1;
                    continue;
                };
                if !is_pure_harvest_ir(&func) || !is_supported_harvest_sig(&fn_source, &func) {
                    self.frontend_lowering_gaps += 1;
                    continue;
                }
                let h = function_structural_hash(&func);
                if !self.seen_hashes.insert(h) {
                    self.duplicates_deduped += 1;
                    continue;
                }
                let Ok((mut bundle, _elf, assess)) = compile_and_classify_native_elf(&func) else {
                    self.frontend_lowering_gaps += 1;
                    continue;
                };
                if self.verify_tv && verify_x86_bundle_bytes(&mut bundle, 5_000).is_err() {
                    self.frontend_lowering_gaps += 1;
                    continue;
                }
                let has_theta = bundle.lowered.has_theta
                    || func.nodes.iter().any(|n| matches!(n.op, Op::Theta { .. }));
                let has_simd = bundle.lowered.packed_info.is_some()
                    || func.nodes.iter().any(|n| {
                        matches!(
                            n.op,
                            Op::Broadcast { .. } | Op::Shuffle { .. } | Op::NarrowPack { .. }
                        )
                    });
                let stratum = if has_theta || has_simd {
                    Stratum::LoopSimd
                } else if assess.direct_insns < 20 {
                    Stratum::SmallScalar
                } else if assess.direct_insns <= 200 {
                    Stratum::MediumBranch
                } else {
                    Stratum::MediumBranch
                };
                let (cur_len, target_cap) = match stratum {
                    Stratum::SmallScalar => (self.s_pool.len(), self.target_s),
                    Stratum::MediumBranch => (self.m_pool.len(), self.target_m),
                    Stratum::LoopSimd => (self.l_pool.len(), self.target_l),
                };
                if cur_len >= target_cap {
                    continue;
                }
                let idx = self.s_pool.len() + self.m_pool.len() + self.l_pool.len();
                let id = format!("h{idx:03}_{}", sanitize_c_ident(&sf.short_name));
                let mut renamed = func;
                renamed.name = id.clone();
                let pool = match stratum {
                    Stratum::SmallScalar => &mut self.s_pool,
                    Stratum::MediumBranch => &mut self.m_pool,
                    Stratum::LoopSimd => &mut self.l_pool,
                };
                pool.push(HarvestedKernel {
                    id,
                    crate_name: crate_name.to_owned(),
                    crate_rank,
                    fn_name: sf.full_name.clone(),
                    source_file: file.clone(),
                    line: sf.line,
                    consts_source: consts.clone(),
                    fn_source,
                    stratum,
                    structural_hash: h,
                    direct_insns: assess.direct_insns,
                    has_theta,
                    has_simd,
                    hot_spills: bundle.opt.reg_map.hot_spills,
                    moves: bundle
                        .opt
                        .reg_map
                        .loop_back_edges
                        .values()
                        .map(Vec::len)
                        .sum(),
                    candidates_evaluated: 1,
                    func: renamed,
                    lowered: bundle.lowered,
                });
            }
        }
    }
}

fn shuffle_and_take(pool: &mut Vec<HarvestedKernel>, rng: &mut u64, cap: usize) {
    pool.sort_by(|a, b| {
        a.crate_rank
            .cmp(&b.crate_rank)
            .then_with(|| a.crate_name.cmp(&b.crate_name))
            .then_with(|| a.fn_name.cmp(&b.fn_name))
    });
    let n = pool.len();
    for i in (1..n).rev() {
        let j = ((u128::from(splitmix64(rng)) * ((i + 1) as u128)) >> 64) as usize;
        pool.swap(i, j);
    }
    if pool.len() > cap {
        pool.truncate(cap);
    }
}

fn collect_corpus_entries(dir: &Path, want_tarballs: bool) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for entry in fs::read_dir(dir).ok().into_iter().flatten().flatten() {
        let p = entry.path();
        let hit = if want_tarballs {
            p.is_file() && p.extension().is_some_and(|x| x == "crate")
        } else {
            p.is_dir() && p.join("Cargo.toml").is_file()
        };
        if hit {
            out.push(p);
        }
    }
    out.sort();
    out
}

fn extract_crate_tarball(tarball: &Path, dst: &Path) -> Result<PathBuf, String> {
    let out = Command::new("tar")
        .arg("-xzf")
        .arg(tarball)
        .arg("-C")
        .arg(dst)
        .output()
        .map_err(|e| format!("spawn tar: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "tar extract failed for {}: {}",
            tarball.display(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let mut subdirs: Vec<PathBuf> = fs::read_dir(dst)
        .map_err(|e| format!("read unpacked {}: {e}", dst.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    subdirs.sort();
    subdirs
        .into_iter()
        .next()
        .ok_or_else(|| format!("empty tarball {}", tarball.display()))
}

/// Discovers, exclusion-filters, compiles, and stratifies `S/M/L` kernels from `cfg.corpus_dir`.
pub fn harvest_stratified_kernels(
    cfg: &HarvestBenchConfig,
) -> Result<HarvestSelectionResult, String> {
    let membrane = ExclusionMembrane::load(&cfg.holdout_sha256_path, &cfg.exclusions_txt_path)?;
    membrane.check_dir_allowed(&cfg.corpus_dir)?;

    let mut collector = PoolCollector {
        seen_hashes: BTreeSet::new(),
        duplicates_deduped: 0,
        frontend_lowering_gaps: 0,
        s_pool: Vec::new(),
        m_pool: Vec::new(),
        l_pool: Vec::new(),
        verify_tv: cfg.verify_tv,
        target_s: cfg.min_s.saturating_add(8),
        target_m: cfg.min_m.saturating_add(8),
        target_l: cfg.min_l.saturating_add(8),
    };

    let mut total_crates_scanned = 0usize;
    let mut excluded_e987_skipped = 0usize;

    let tarballs = collect_corpus_entries(&cfg.corpus_dir, true);
    if !tarballs.is_empty() {
        let pid = std::process::id();
        for (rank, tb) in tarballs.into_iter().take(cfg.max_crates.max(1)).enumerate() {
            if collector.quotas_saturated() {
                break;
            }
            let stem = tb
                .file_name()
                .and_then(|n| n.to_str())
                .map(normalize_crate_stem)
                .unwrap_or_default();
            if let Some(hit) = membrane.check_h50_hit(&stem) {
                return Err(format!(
                    "holdout membrane blocked tarball `{stem}` (matched H_50 digest as `{hit}`)"
                ));
            }
            if membrane.check_e987_hit(&stem).is_some() {
                excluded_e987_skipped += 1;
                continue;
            }
            let seq = HARVEST_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_dir = std::env::temp_dir().join(format!("zero_harv_unpack_{pid}_{seq}"));
            fs::create_dir_all(&tmp_dir).map_err(|e| format!("mkdir unpack: {e}"))?;
            let _guard = TempDirGuard(tmp_dir.clone());
            if let Ok(unpacked) = extract_crate_tarball(&tb, &tmp_dir) {
                total_crates_scanned += 1;
                collector.scan_crate_dir(&stem, rank + 1, &unpacked);
            }
        }
    } else {
        let subcrates = collect_corpus_entries(&cfg.corpus_dir, false);
        if !subcrates.is_empty() && !cfg.corpus_dir.join("Cargo.toml").is_file() {
            for (rank, sub) in subcrates
                .into_iter()
                .take(cfg.max_crates.max(1))
                .enumerate()
            {
                if collector.quotas_saturated() {
                    break;
                }
                let raw_name = read_cargo_package_name(&sub).unwrap_or_else(|| {
                    sub.file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("crate")
                        .to_owned()
                });
                let stem = normalize_crate_stem(&raw_name);
                if let Some(hit) = membrane.check_h50_hit(&stem) {
                    return Err(format!(
                        "holdout membrane blocked `{stem}` (matched H_50 digest as `{hit}`)"
                    ));
                }
                if membrane.check_e987_hit(&stem).is_some() {
                    excluded_e987_skipped += 1;
                    continue;
                }
                total_crates_scanned += 1;
                collector.scan_crate_dir(&stem, rank + 1, &sub);
            }
        } else {
            let crate_name = read_cargo_package_name(&cfg.corpus_dir).unwrap_or_else(|| {
                cfg.corpus_dir
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(normalize_crate_stem)
                    .unwrap_or_else(|| "corpus".to_owned())
            });
            membrane.check_crate_allowed(&crate_name)?;
            total_crates_scanned = 1;
            collector.scan_crate_dir(&crate_name, 1, &cfg.corpus_dir);
        }
    }

    let mut rng = cfg.seed ^ 0xA5A5_5A5A_1357_2468u64;
    shuffle_and_take(&mut collector.s_pool, &mut rng, collector.target_s);
    shuffle_and_take(&mut collector.m_pool, &mut rng, collector.target_m);
    shuffle_and_take(&mut collector.l_pool, &mut rng, collector.target_l);

    let count_s = collector.s_pool.len();
    let count_m = collector.m_pool.len();
    let count_l = collector.l_pool.len();

    let mut kernels = Vec::with_capacity(count_s + count_m + count_l);
    kernels.extend(collector.s_pool);
    kernels.extend(collector.m_pool);
    kernels.extend(collector.l_pool);

    // Reassign sequential deterministic C-safe IDs (`h000_...`) after final selection.
    let mut id_counts: BTreeMap<String, usize> = BTreeMap::new();
    for (idx, k) in kernels.iter_mut().enumerate() {
        let base = sanitize_c_ident(&k.func.name);
        let n = id_counts.entry(base.clone()).or_insert(0);
        *n += 1;
        let id = format!("h{idx:03}_{base}");
        k.id = id.clone();
        k.func.name = id;
    }

    Ok(HarvestSelectionResult {
        kernels,
        total_crates_scanned,
        excluded_e987_skipped,
        frontend_lowering_gaps: collector.frontend_lowering_gaps,
        duplicates_deduped: collector.duplicates_deduped,
        count_s,
        count_m,
        count_l,
    })
}
