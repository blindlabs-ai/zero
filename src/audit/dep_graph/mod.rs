//! Pure-Rust `Cargo.toml` + `Cargo.lock` dependency DAG resolver with
//! RFC 6234 SHA-256 `.crate` tarball verification via `zero_ir::util::sha256_hex`
//! and fail-closed Kahn topological bottom-up auditing.

mod manifest;
mod workspace;

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::ir::util::sha256_hex;

use manifest::effective_package_version;
pub use manifest::{parse_cargo_lock, parse_cargo_toml, resolve_package_version};
pub use workspace::{
    expand_workspace_members, glob_match_segment, glob_match_segments, locate_git_checkout_crate,
};

use crate::audit::catalyze::{CatalyzeOptions, catalyze_dir};
use crate::audit::scanner::parallel_map_indexed;

/// Provenance origin of a resolved crate in the dependency DAG.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DepOrigin {
    Root,
    WorkspacePath,
    RegistryCached,
    RegistryUncached,
}

impl DepOrigin {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Root => "root",
            Self::WorkspacePath => "workspace",
            Self::RegistryCached => "registry_cached",
            Self::RegistryUncached => "registry_uncached",
        }
    }
}

/// Verification status of a `.crate` tarball SHA-256 against `Cargo.lock`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LockSha256Status {
    Verified,
    Mismatch,
    NoTarball,
    Local,
}

impl LockSha256Status {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Verified => "verified",
            Self::Mismatch => "mismatch",
            Self::NoTarball => "no_tarball",
            Self::Local => "local",
        }
    }
}

/// Overall audit status of one crate node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DepStatus {
    Clean,
    Findings,
    Tampered,
    Uncached,
    Error,
}

const DEP_STATUS_NAMES: [&str; 5] = ["clean", "findings", "tampered", "uncached", "error"];

impl DepStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        DEP_STATUS_NAMES[self as usize]
    }
}

/// Dependency entry parsed from `[dependencies]`, `[dev-dependencies]`,
/// `[build-dependencies]`, `[target.'cfg(...)'.*]`, or `[workspace.dependencies]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CargoDepSpec {
    pub name: String,
    pub package: Option<String>,
    pub path: Option<String>,
    pub optional: bool,
    pub default_features: bool,
    pub features: Vec<String>,
    pub target_cfg: Option<String>,
    pub workspace: bool,
}

impl CargoDepSpec {
    #[must_use]
    pub fn new(name: String) -> Self {
        Self {
            name,
            package: None,
            path: None,
            optional: false,
            default_features: true,
            features: Vec::new(),
            target_cfg: None,
            workspace: false,
        }
    }
}

/// Minimal pure-Rust representation of `Cargo.toml`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CargoManifest {
    pub package_name: Option<String>,
    pub lib_name: Option<String>,
    pub package_version: Option<String>,
    pub package_version_workspace: bool,
    pub workspace_version: Option<String>,
    pub workspace_members: Vec<String>,
    pub workspace_exclude: Vec<String>,
    pub workspace_default_members: Vec<String>,
    pub deps: Vec<CargoDepSpec>,
    pub dev_deps: Vec<CargoDepSpec>,
    pub build_deps: Vec<CargoDepSpec>,
    pub workspace_deps: BTreeMap<String, CargoDepSpec>,
    pub workspace_rust_lints: BTreeMap<String, String>,
    pub lints_workspace: bool,
    pub features: BTreeMap<String, Vec<String>>,
}

/// Single `[[package]]` entry parsed from `Cargo.lock`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LockPackage {
    pub name: String,
    pub version: String,
    pub source: Option<String>,
    pub checksum: Option<String>,
    pub dependencies: Vec<String>,
}

/// Resolved node in the Cargo dependency DAG.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DepCrateNode {
    pub id: String,
    pub name: String,
    pub version: String,
    pub origin: DepOrigin,
    pub src_dir: Option<PathBuf>,
    pub crate_file: Option<PathBuf>,
    pub lock_checksum: Option<String>,
    pub deps: Vec<String>,
}

/// Per-crate bottom-up audit row in topological order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DepCrateAuditRow {
    pub topo_index: usize,
    pub id: String,
    pub name: String,
    pub version: String,
    pub origin: DepOrigin,
    pub sha256_status: LockSha256Status,
    pub status: DepStatus,
    pub tcb_compiled_fns: usize,
    pub static_prover_fns: usize,
    pub async_mealy_fns: usize,
    pub host_shell_fns: usize,
    pub proven_fns: usize,
    pub censored_fns: usize,
    pub safety_errors: usize,
    pub spill_count: usize,
    pub m_obs_permille: u32,
}

/// Supply-chain integrity or audit finding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SupplyChainFinding {
    pub crate_id: String,
    pub file: String,
    pub line: usize,
    pub code: String,
    pub detail: String,
}

/// Options controlling `resolve_dep_graph` and `audit_dep_graph`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DepAuditOptions {
    pub cargo_home: Option<PathBuf>,
    pub features: Vec<String>,
    pub include_dev_deps: bool,
    pub audit_external: bool,
}

/// Complete bottom-up dependency DAG audit report.
#[derive(Clone, Debug, Default)]
pub struct DepGraphReport {
    pub root_target: String,
    pub total_crates: usize,
    pub verified_tarballs: usize,
    pub tampered_tarballs: usize,
    pub uncached_crates: usize,
    pub total_tcb_compiled_fns: usize,
    pub total_static_prover_fns: usize,
    pub total_async_mealy_fns: usize,
    pub total_host_shell_fns: usize,
    pub total_proven_fns: usize,
    pub total_censored_fns: usize,
    pub total_safety_errors: usize,
    pub total_spills: usize,
    pub overall_m_obs_permille: u32,
    pub elapsed_us: u64,
    pub rows: Vec<DepCrateAuditRow>,
    pub findings: Vec<SupplyChainFinding>,
}

fn split_lock_dep_spec(spec: &str) -> (&str, Option<&str>, Option<&str>) {
    let mut it = spec.split_whitespace();
    let name = it.next().unwrap_or("");
    let t2 = it.next();
    let t3 = it.next();
    let (ver, raw_src) = match t2 {
        Some(s) if s.starts_with('(') => (None, Some(s)),
        Some(v) => (Some(v), t3),
        None => (None, None),
    };
    let src = raw_src.map(|s| s.trim_start_matches('(').trim_end_matches(')'));
    (name, ver, src)
}

fn list_subdirs(dir: &Path) -> Vec<PathBuf> {
    let Ok(rd) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    out.sort();
    out
}

/// Deterministic bottom-up Kahn topological sort (leaves first, root last).
/// Fails closed if any dependency cycle is detected.
pub fn kahn_topo_sort(nodes: &[DepCrateNode]) -> Result<Vec<String>, String> {
    let valid: BTreeSet<&str> = nodes.iter().map(|n| n.id.as_str()).collect();
    let mut in_deg: BTreeMap<&str, usize> = BTreeMap::new();
    let mut rev_adj: BTreeMap<&str, Vec<&str>> = BTreeMap::new();

    for n in nodes {
        in_deg.entry(n.id.as_str()).or_insert(0);
        for dep in &n.deps {
            if valid.contains(dep.as_str()) {
                *in_deg.entry(n.id.as_str()).or_insert(0) += 1;
                rev_adj.entry(dep.as_str()).or_default().push(n.id.as_str());
            }
        }
    }

    let mut ready = BTreeSet::new();
    for (&id, &deg) in &in_deg {
        if deg == 0 {
            ready.insert(id);
        }
    }

    let mut q: VecDeque<&str> = ready.into_iter().collect();
    let mut order = Vec::with_capacity(nodes.len());
    while let Some(u) = q.pop_front() {
        order.push(u.to_owned());
        if let Some(parents) = rev_adj.get(u) {
            let mut next_ready = Vec::new();
            for &p in parents {
                if let Some(d) = in_deg.get_mut(p) {
                    *d = d.saturating_sub(1);
                    if *d == 0 {
                        next_ready.push(p);
                    }
                }
            }
            next_ready.sort_unstable();
            for p in next_ready {
                q.push_back(p);
            }
        }
    }

    if order.len() != nodes.len() {
        return Err(format!(
            "dependency cycle detected in Cargo DAG ({} of {} nodes ordered)",
            order.len(),
            nodes.len()
        ));
    }
    Ok(order)
}

/// Resolves the reachable dependency DAG and topological bottom-up order for `target`.
pub fn resolve_dep_graph(
    target: &Path,
    opts: &DepAuditOptions,
) -> Result<(Vec<DepCrateNode>, Vec<String>), String> {
    resolve_dep_graph_for_packages(target, opts, &[])
}

/// Resolves the reachable dependency DAG for `target`, optionally restricted to
/// specific workspace package names (`-p <pkg>`).
pub fn resolve_dep_graph_for_packages(
    target: &Path,
    opts: &DepAuditOptions,
    selected_packages: &[String],
) -> Result<(Vec<DepCrateNode>, Vec<String>), String> {
    let root_dir = if target.is_file() {
        target.parent().unwrap_or(target).to_path_buf()
    } else {
        target.to_path_buf()
    };
    let manifest_path = root_dir.join("Cargo.toml");
    let manifest_raw = fs::read_to_string(&manifest_path)
        .map_err(|e| format!("read '{}': {e}", manifest_path.display()))?;
    let root_manifest = parse_cargo_toml(&manifest_raw);
    let mut workspace_version = root_manifest.workspace_version.clone();
    let mut ws_root_dir = root_dir.clone();
    let mut ws_deps = root_manifest.workspace_deps.clone();
    if root_manifest.workspace_members.is_empty() {
        let mut ws_dir = root_dir.parent();
        for _ in 0..8usize {
            let Some(d) = ws_dir else {
                break;
            };
            let cand = d.join("Cargo.toml");
            if cand.is_file() {
                if let Ok(raw) = fs::read_to_string(&cand) {
                    let parsed = parse_cargo_toml(&raw);
                    if !parsed.workspace_members.is_empty() || parsed.workspace_version.is_some() {
                        ws_root_dir = d.to_path_buf();
                        if workspace_version.is_none() {
                            workspace_version = parsed.workspace_version;
                        }
                        if ws_deps.is_empty() {
                            ws_deps = parsed.workspace_deps;
                        }
                        break;
                    }
                }
            }
            ws_dir = d.parent();
        }
    }

    let mut lock_found = None;
    let mut cur_dir = Some(root_dir.as_path());
    for _ in 0..8usize {
        let Some(d) = cur_dir else {
            break;
        };
        let cand = d.join("Cargo.lock");
        if cand.is_file() {
            lock_found = Some(cand);
            break;
        }
        cur_dir = d.parent();
    }
    let lock_path = lock_found.ok_or_else(|| {
        format!(
            "missing Cargo.lock within 8 parent directories of '{}'",
            root_dir.display()
        )
    })?;
    let lock_raw = fs::read_to_string(&lock_path)
        .map_err(|e| format!("read '{}': {e}", lock_path.display()))?;
    let lock_pkgs = parse_cargo_lock(&lock_raw);
    if lock_pkgs.is_empty() {
        return Err(format!(
            "corrupt Cargo.lock '{}': zero [[package]] entries",
            lock_path.display()
        ));
    }

    for p in &lock_pkgs {
        if p.name.trim().is_empty() || p.version.trim().is_empty() {
            return Err(format!(
                "corrupt Cargo.lock '{}': missing package name or version",
                lock_path.display()
            ));
        }
        if let Some(cs) = &p.checksum {
            let t = cs.trim();
            if t.len() != 64 || !t.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(format!(
                    "corrupt Cargo.lock '{}': invalid SHA-256 checksum for {}@{}",
                    lock_path.display(),
                    p.name,
                    p.version
                ));
            }
        } else if p
            .source
            .as_deref()
            .is_some_and(|s| s.starts_with("registry+"))
        {
            return Err(format!(
                "corrupt Cargo.lock '{}': registry package {}@{} missing checksum",
                lock_path.display(),
                p.name,
                p.version
            ));
        }
    }

    let mut by_name: BTreeMap<String, Vec<&LockPackage>> = BTreeMap::new();
    for p in &lock_pkgs {
        by_name.entry(p.name.clone()).or_default().push(p);
    }

    let resolve_lock_pkg = |name: &str,
                            ver: Option<&str>,
                            src: Option<&str>|
     -> Result<Option<&LockPackage>, String> {
        let Some(list) = by_name.get(name) else {
            return Ok(None);
        };
        if let Some(v) = ver {
            let mut matched = list.iter().copied().filter(|p| {
                p.version == v
                    && match src {
                        Some(s) => p.source.as_deref() == Some(s),
                        None => true,
                    }
            });
            let Some(first) = matched.next() else {
                return Ok(None);
            };
            if matched.next().is_some() {
                return Err(format!(
                    "ambiguous dependency '{name} {v}' in '{}'",
                    lock_path.display()
                ));
            }
            return Ok(Some(first));
        }
        if list.len() > 1 {
            return Err(format!(
                "ambiguous bare dependency '{name}' in '{}': {} locked versions",
                lock_path.display(),
                list.len()
            ));
        }
        Ok(list.first().copied())
    };

    let cargo_home = if let Some(p) = opts.cargo_home.as_deref() {
        Some(p.to_path_buf())
    } else if let Some(ch) = env::var("CARGO_HOME").ok().filter(|s| !s.trim().is_empty()) {
        Some(PathBuf::from(ch))
    } else {
        env::var("HOME")
            .ok()
            .map(|h| PathBuf::from(h).join(".cargo"))
    };
    let reg_src_dirs = cargo_home
        .as_ref()
        .map_or_else(Vec::new, |h| list_subdirs(&h.join("registry").join("src")));
    let reg_cache_dirs = cargo_home.as_ref().map_or_else(Vec::new, |h| {
        list_subdirs(&h.join("registry").join("cache"))
    });

    let mut root_dirs = Vec::new();
    let mut cand_members = Vec::new();
    let mut seen_cand_canon = BTreeSet::new();
    if root_manifest.package_name.is_some() {
        let canon = fs::canonicalize(&root_dir).unwrap_or_else(|_| root_dir.clone());
        if seen_cand_canon.insert(canon) {
            cand_members.push(root_dir.clone());
        }
    }
    for md in expand_workspace_members(
        &root_dir,
        &root_manifest.workspace_members,
        &root_manifest.workspace_exclude,
    ) {
        let canon = fs::canonicalize(&md).unwrap_or_else(|_| md.clone());
        if seen_cand_canon.insert(canon) {
            cand_members.push(md);
        }
    }
    if cand_members.is_empty() {
        return Err(format!(
            "'{}' has neither [package] nor [workspace] members",
            manifest_path.display()
        ));
    }

    let mut ws_pkg_dirs: BTreeMap<String, PathBuf> = BTreeMap::new();
    for md in &cand_members {
        let mp = md.join("Cargo.toml");
        if let Ok(raw) = fs::read_to_string(&mp)
            && let Some(pn) = parse_cargo_toml(&raw).package_name
        {
            ws_pkg_dirs.entry(pn).or_insert_with(|| md.clone());
        }
    }

    if selected_packages.is_empty() {
        if !root_manifest.workspace_default_members.is_empty() {
            let defaults = expand_workspace_members(
                &root_dir,
                &root_manifest.workspace_default_members,
                &root_manifest.workspace_exclude,
            );
            root_dirs = if defaults.is_empty() {
                cand_members
            } else {
                defaults
            };
        } else if root_manifest.package_name.is_some() && !root_manifest.workspace_members.is_empty()
        {
            // Cargo default for a root `[package]` that is also a `[workspace]` is the root package.
            root_dirs.push(root_dir.clone());
        } else {
            root_dirs = cand_members;
        }
    } else {
        let want: BTreeSet<&str> = selected_packages.iter().map(String::as_str).collect();
        let mut found = BTreeSet::new();
        for md in cand_members {
            let mp = md.join("Cargo.toml");
            if let Ok(raw) = fs::read_to_string(&mp) {
                let pm = parse_cargo_toml(&raw);
                if let Some(pn) = pm.package_name.as_deref()
                    && want.contains(pn)
                {
                    found.insert(pn.to_owned());
                    root_dirs.push(md);
                }
            }
        }
        for req in &want {
            if !found.contains(*req) {
                return Err(format!(
                    "package '{req}' not found in workspace '{}'",
                    manifest_path.display()
                ));
            }
        }
    }

    let root_count = root_dirs.len();
    let mut skipped_unlocked_root: Option<String> = None;
    let mut nodes: BTreeMap<String, DepCrateNode> = BTreeMap::new();
    let mut lock_queue: Vec<(String, String, Option<String>)> = Vec::new();
    let mut path_queue: Vec<(PathBuf, DepOrigin)> = root_dirs
        .into_iter()
        .map(|d| (d, DepOrigin::Root))
        .collect();
    let mut visited_paths = BTreeSet::new();

    while let Some((crate_dir, origin)) = path_queue.pop() {
        let canon = fs::canonicalize(&crate_dir).unwrap_or_else(|_| crate_dir.clone());
        if !visited_paths.insert(canon) {
            continue;
        }
        let m_path = crate_dir.join("Cargo.toml");
        let m_raw =
            fs::read_to_string(&m_path).map_err(|e| format!("read '{}': {e}", m_path.display()))?;
        let m = parse_cargo_toml(&m_raw);
        let name = m.package_name.clone().unwrap_or_else(|| {
            crate_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("crate")
                .to_owned()
        });
        let resolved_ver =
            effective_package_version(&m, workspace_version.as_deref()).map(str::to_owned);
        let ver = resolved_ver.clone().unwrap_or_else(|| "0.0.0".to_owned());
        if !by_name.contains_key(&name) {
            if origin == DepOrigin::Root && selected_packages.is_empty() && root_count > 1 {
                skipped_unlocked_root.get_or_insert(name);
                continue;
            }
            return Err(format!(
                "stale Cargo.lock '{}': package '{name}' missing",
                lock_path.display()
            ));
        }

        let id = format!("{name}@{ver}");
        let src_cand = crate_dir.join("src");
        let src_dir = if src_cand.is_dir() {
            Some(src_cand)
        } else {
            Some(crate_dir.clone())
        };

        let mut feat_seeds: Vec<String> = opts
            .features
            .iter()
            .filter(|s| !s.is_empty())
            .cloned()
            .collect();
        if m.features.contains_key("default") {
            feat_seeds.push("default".to_owned());
        }
        let mut feat_visited = BTreeSet::new();
        let mut active_opts = BTreeSet::new();
        let opt_names: BTreeSet<&str> = m
            .deps
            .iter()
            .filter(|d| d.optional)
            .map(|d| d.name.as_str())
            .collect();
        while let Some(feat) = feat_seeds.pop() {
            if !feat_visited.insert(feat.clone()) {
                continue;
            }
            if opt_names.contains(feat.as_str()) {
                active_opts.insert(feat.clone());
            }
            if let Some(items) = m.features.get(&feat) {
                for item in items {
                    if let Some(dep) = item.strip_prefix("dep:") {
                        active_opts.insert(dep.to_owned());
                    } else if let Some((lhs, _)) = item.split_once('/') {
                        if !lhs.ends_with('?') {
                            active_opts.insert(lhs.to_owned());
                        }
                    } else {
                        if opt_names.contains(item.as_str()) {
                            active_opts.insert(item.clone());
                        }
                        if m.features.contains_key(item) {
                            feat_seeds.push(item.clone());
                        }
                    }
                }
            }
        }

        let has_non_opt = m.deps.iter().any(|d| !d.optional);
        let include_locked_opts =
            opts.features.is_empty() && !has_non_opt && active_opts.is_empty();
        let mut root_lock_deps: BTreeMap<String, Vec<(Option<String>, Option<String>)>> =
            BTreeMap::new();
        if let Some(lp) = resolve_lock_pkg(&name, resolved_ver.as_deref(), None)? {
            for s in &lp.dependencies {
                let (dn, dv, ds) = split_lock_dep_spec(s);
                root_lock_deps
                    .entry(dn.to_owned())
                    .or_default()
                    .push((dv.map(str::to_owned), ds.map(str::to_owned)));
            }
        }

        let mut dep_ids = Vec::new();
        let mut all_local_deps: Vec<(&CargoDepSpec, bool)> = m
            .deps
            .iter()
            .chain(m.build_deps.iter())
            .map(|d| (d, false))
            .collect();
        if opts.include_dev_deps && origin == DepOrigin::Root {
            all_local_deps.extend(m.dev_deps.iter().map(|d| (d, true)));
        }
        for (dep, is_dev) in all_local_deps {
            let ws_base = dep.workspace.then(|| ws_deps.get(&dep.name)).flatten();
            let pkg_nm = dep
                .package
                .as_deref()
                .or_else(|| ws_base.and_then(|w| w.package.as_deref()))
                .unwrap_or(dep.name.as_str());
            if pkg_nm == name {
                continue;
            }
            if dep.optional && !active_opts.contains(&dep.name) {
                let lock_has_dep = root_lock_deps.contains_key(pkg_nm);
                if !((include_locked_opts || origin == DepOrigin::WorkspacePath) && lock_has_dep) {
                    continue;
                }
            }
            let path_info = dep
                .path
                .as_deref()
                .map(|r| (crate_dir.as_path(), r))
                .or_else(|| {
                    ws_base
                        .and_then(|w| w.path.as_deref())
                        .map(|r| (ws_root_dir.as_path(), r))
                });
            if let Some((base_dir, rel)) = path_info {
                let dep_dir = base_dir.join(rel);
                let dm_path = dep_dir.join("Cargo.toml");
                if !dm_path.is_file() {
                    return Err(format!(
                        "missing path dependency manifest '{}'",
                        dm_path.display()
                    ));
                }
                let dm_raw = fs::read_to_string(&dm_path)
                    .map_err(|e| format!("read '{}': {e}", dm_path.display()))?;
                let dm = parse_cargo_toml(&dm_raw);
                let dn = dm.package_name.clone().unwrap_or_else(|| pkg_nm.to_owned());
                let dv = resolve_package_version(&dm, workspace_version.as_deref());
                let did = format!("{dn}@{dv}");
                if !is_dev && did != id {
                    dep_ids.push(did);
                }
                path_queue.push((dep_dir, DepOrigin::WorkspacePath));
                continue;
            }
            let default_spec = [(None, None)];
            let specs: &[(Option<String>, Option<String>)] = root_lock_deps
                .get(pkg_nm)
                .filter(|v| !v.is_empty())
                .map_or(&default_spec, Vec::as_slice);
            for (vh, sh) in specs {
                let Some(lp) = resolve_lock_pkg(pkg_nm, vh.as_deref(), sh.as_deref())? else {
                    // Target-specific deps for another OS/arch may be absent from Cargo.lock.
                    if dep.target_cfg.is_some() {
                        continue;
                    }
                    return Err(format!(
                        "stale Cargo.lock '{}': active dependency '{pkg_nm}' of '{name}' missing",
                        lock_path.display()
                    ));
                };
                let did = format!("{}@{}", lp.name, lp.version);
                if did != id {
                    if !is_dev {
                        dep_ids.push(did);
                    }
                    lock_queue.push((lp.name.clone(), lp.version.clone(), lp.source.clone()));
                }
            }
        }
        dep_ids.sort();
        dep_ids.dedup();
        nodes.insert(
            id.clone(),
            DepCrateNode {
                id,
                name,
                version: ver,
                origin,
                src_dir,
                crate_file: None,
                lock_checksum: None,
                deps: dep_ids,
            },
        );
    }

    if nodes.is_empty()
        && let Some(missing_name) = skipped_unlocked_root
    {
        return Err(format!(
            "stale Cargo.lock '{}': package '{missing_name}' missing",
            lock_path.display()
        ));
    }

    while let Some((nm, vr, src)) = lock_queue.pop() {
        let id = format!("{nm}@{vr}");
        if nodes.contains_key(&id) {
            continue;
        }
        let Some(lp) = resolve_lock_pkg(&nm, Some(&vr), src.as_deref())? else {
            continue;
        };
        let folder = format!("{nm}-{vr}");
        let tarball = format!("{folder}.crate");
        let mut crate_src_dir = reg_src_dirs.iter().find_map(|base| {
            let root = base.join(&folder);
            let s = root.join("src");
            if s.is_dir() {
                Some(s)
            } else if root.is_dir() {
                Some(root)
            } else {
                None
            }
        });
        let mut is_ws_local = false;
        if crate_src_dir.is_none()
            && let Some(lp_src) = lp.source.as_deref()
            && lp_src.starts_with("git+")
            && let Some(ch) = cargo_home.as_deref()
        {
            crate_src_dir = locate_git_checkout_crate(ch, &lp.name, lp_src);
        }
        if crate_src_dir.is_none()
            && lp.source.is_none()
            && let Some(ws_dir) = ws_pkg_dirs.get(&lp.name)
        {
            let s = ws_dir.join("src");
            crate_src_dir = Some(if s.is_dir() { s } else { ws_dir.clone() });
            is_ws_local = true;
        }
        let crate_file = reg_cache_dirs
            .iter()
            .map(|base| base.join(&tarball))
            .find(|p| p.is_file());
        let origin = if is_ws_local {
            DepOrigin::WorkspacePath
        } else if crate_src_dir.is_some() {
            DepOrigin::RegistryCached
        } else {
            DepOrigin::RegistryUncached
        };

        let mut dep_ids = Vec::new();
        for s in &lp.dependencies {
            let (dn, dv, ds) = split_lock_dep_spec(s);
            if let Some(dlp) = resolve_lock_pkg(dn, dv, ds)? {
                let did = format!("{}@{}", dlp.name, dlp.version);
                if did != id {
                    dep_ids.push(did);
                    lock_queue.push((dlp.name.clone(), dlp.version.clone(), dlp.source.clone()));
                }
            }
        }
        dep_ids.sort();
        dep_ids.dedup();
        nodes.insert(
            id.clone(),
            DepCrateNode {
                id,
                name: lp.name.clone(),
                version: lp.version.clone(),
                origin,
                src_dir: crate_src_dir,
                crate_file,
                lock_checksum: lp.checksum.clone(),
                deps: dep_ids,
            },
        );
    }

    let node_vec: Vec<DepCrateNode> = nodes.into_values().collect();
    let order = kahn_topo_sort(&node_vec)?;
    Ok((node_vec, order))
}

fn verify_tarball_sha256(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|e| format!("read '{}': {e}", path.display()))?;
    Ok(sha256_hex(&bytes))
}

/// Resolves and audits the entire dependency DAG bottom-up from leaves to root.
pub fn audit_dep_graph(target: &Path, opts: &DepAuditOptions) -> Result<DepGraphReport, String> {
    let t0 = Instant::now();
    let (nodes, topo_order) = resolve_dep_graph(target, opts)?;
    let by_id: BTreeMap<String, &DepCrateNode> = nodes.iter().map(|n| (n.id.clone(), n)).collect();
    let ordered: Vec<&DepCrateNode> = topo_order
        .iter()
        .filter_map(|id| by_id.get(id).copied())
        .collect();

    let per_crate = parallel_map_indexed(&ordered, |topo_idx, node| {
        let mut crate_findings = Vec::new();
        let sha_status = match (&node.origin, &node.crate_file, &node.lock_checksum) {
            (DepOrigin::Root | DepOrigin::WorkspacePath, _, _) => LockSha256Status::Local,
            (_, Some(cf), Some(expected)) => match verify_tarball_sha256(cf) {
                Ok(actual) if actual.eq_ignore_ascii_case(expected.trim()) => {
                    LockSha256Status::Verified
                }
                Ok(actual) => {
                    crate_findings.push(SupplyChainFinding {
                        crate_id: node.id.clone(),
                        file: "Cargo.lock".to_owned(),
                        line: 1,
                        code: "SUPPLY-CHAIN-SHA256".to_owned(),
                        detail: format!(
                            "tarball SHA-256 mismatch: expected {}.. got {}..",
                            &expected[..expected.len().min(12)],
                            &actual[..actual.len().min(12)]
                        ),
                    });
                    LockSha256Status::Mismatch
                }
                Err(e) => {
                    crate_findings.push(SupplyChainFinding {
                        crate_id: node.id.clone(),
                        file: cf.display().to_string(),
                        line: 1,
                        code: "SUPPLY-CHAIN-IO".to_owned(),
                        detail: e,
                    });
                    LockSha256Status::Mismatch
                }
            },
            _ => LockSha256Status::NoTarball,
        };

        let Some(src_dir) = &node.src_dir else {
            let row = DepCrateAuditRow {
                topo_index: topo_idx,
                id: node.id.clone(),
                name: node.name.clone(),
                version: node.version.clone(),
                origin: node.origin,
                sha256_status: sha_status,
                status: if sha_status == LockSha256Status::Mismatch {
                    DepStatus::Tampered
                } else {
                    DepStatus::Uncached
                },
                tcb_compiled_fns: 0,
                static_prover_fns: 0,
                async_mealy_fns: 0,
                host_shell_fns: 0,
                proven_fns: 0,
                censored_fns: 0,
                safety_errors: 0,
                spill_count: 0,
                m_obs_permille: 0,
            };
            return (row, crate_findings);
        };

        let is_local = matches!(node.origin, DepOrigin::Root | DepOrigin::WorkspacePath);
        let cat_opts = if is_local && !opts.audit_external {
            CatalyzeOptions::self_audit()
        } else {
            CatalyzeOptions::external_audit()
        };

        match catalyze_dir(src_dir, &cat_opts) {
            Ok(cat) => {
                for b in &cat.blockers {
                    crate_findings.push(SupplyChainFinding {
                        crate_id: node.id.clone(),
                        file: b.file.clone(),
                        line: b.line.max(1),
                        code: b.kind.code().to_owned(),
                        detail: b.detail.clone(),
                    });
                }
                let status = if sha_status == LockSha256Status::Mismatch {
                    DepStatus::Tampered
                } else if cat.safety_errors > 0 || cat.censored_fns > 0 || cat.spill_count > 0 {
                    DepStatus::Findings
                } else {
                    DepStatus::Clean
                };
                let row = DepCrateAuditRow {
                    topo_index: topo_idx,
                    id: node.id.clone(),
                    name: node.name.clone(),
                    version: node.version.clone(),
                    origin: node.origin,
                    sha256_status: sha_status,
                    status,
                    tcb_compiled_fns: cat.tcb_compiled_fns,
                    static_prover_fns: cat.static_prover_fns,
                    async_mealy_fns: cat.async_mealy_fns,
                    host_shell_fns: cat.host_shell_fns,
                    proven_fns: cat.proven_fns,
                    censored_fns: cat.censored_fns,
                    safety_errors: cat.safety_errors,
                    spill_count: cat.spill_count,
                    m_obs_permille: cat.m_obs_permille,
                };
                (row, crate_findings)
            }
            Err(e) => {
                crate_findings.push(SupplyChainFinding {
                    crate_id: node.id.clone(),
                    file: src_dir.display().to_string(),
                    line: 1,
                    code: "AUDIT-IO".to_owned(),
                    detail: e,
                });
                let row = DepCrateAuditRow {
                    topo_index: topo_idx,
                    id: node.id.clone(),
                    name: node.name.clone(),
                    version: node.version.clone(),
                    origin: node.origin,
                    sha256_status: sha_status,
                    status: DepStatus::Error,
                    tcb_compiled_fns: 0,
                    static_prover_fns: 0,
                    async_mealy_fns: 0,
                    host_shell_fns: 0,
                    proven_fns: 0,
                    censored_fns: 0,
                    safety_errors: 1,
                    spill_count: 0,
                    m_obs_permille: 0,
                };
                (row, crate_findings)
            }
        }
    });

    let mut report = DepGraphReport {
        root_target: target.display().to_string(),
        ..DepGraphReport::default()
    };

    let mut proven_sum = 0u64;
    let mut censored_sum = 0u64;
    for (row, crate_findings) in per_crate {
        match row.sha256_status {
            LockSha256Status::Verified => report.verified_tarballs += 1,
            LockSha256Status::Mismatch => report.tampered_tarballs += 1,
            LockSha256Status::NoTarball | LockSha256Status::Local => {}
        }
        if row.status == DepStatus::Uncached {
            report.uncached_crates += 1;
        }
        report.total_tcb_compiled_fns += row.tcb_compiled_fns;
        report.total_static_prover_fns += row.static_prover_fns;
        report.total_async_mealy_fns += row.async_mealy_fns;
        report.total_host_shell_fns += row.host_shell_fns;
        report.total_proven_fns += row.proven_fns;
        report.total_censored_fns += row.censored_fns;
        report.total_safety_errors += row.safety_errors;
        report.total_spills += row.spill_count;
        proven_sum = proven_sum.saturating_add(row.proven_fns as u64);
        censored_sum = censored_sum.saturating_add(row.censored_fns as u64);
        report.rows.push(row);
        report.findings.extend(crate_findings);
    }

    report.total_crates = report.rows.len();
    let total_fns = proven_sum.saturating_add(censored_sum);
    report.overall_m_obs_permille = if total_fns > 0 {
        ((proven_sum as u128 * 1000) / total_fns as u128) as u32
    } else {
        0
    };
    report.elapsed_us = t0.elapsed().as_micros() as u64;
    Ok(report)
}

/// Fail-closed exit code for `--deps`: `0` only if zero tampered tarballs and zero error crates.
#[must_use]
pub fn dep_graph_exit_code(rep: &DepGraphReport) -> i32 {
    if rep.tampered_tarballs > 0
        || rep
            .rows
            .iter()
            .any(|r| matches!(r.status, DepStatus::Tampered | DepStatus::Error))
    {
        1
    } else {
        0
    }
}
