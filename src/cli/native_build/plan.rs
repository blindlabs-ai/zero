//! Dependency DAG and target discovery composing directly on `crate::audit::dep_graph`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::audit::dep_graph::{
    CargoDepSpec, CargoManifest, DepAuditOptions, DepCrateNode, DepOrigin,
    expand_workspace_members, parse_cargo_lock, parse_cargo_toml, resolve_dep_graph_for_packages,
};

use super::cfg_eval::HostCfg;
use super::plan_local::{
    crate_dir_from_node, find_upward, find_workspace_info,
    materialize_external_workspace_inheritance, resolve_local_graph_without_lock,
};
use super::plan_targets::{discover_targets, scan_manifest_extras};
use super::unify::{UnifyCrateInput, unify_workspace_graph};

/// Library target metadata for a crate node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LibTarget {
    pub name: String,
    pub path: PathBuf,
    pub proc_macro: bool,
}

/// Binary target metadata for a crate node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BinTarget {
    pub name: String,
    pub path: PathBuf,
}

/// Integration test file discovered under `tests/`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntTestTarget {
    pub name: String,
    pub path: PathBuf,
}

/// Directed edge from a crate's Rust extern alias to a resolved DAG node ID.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DepEdge {
    pub alias: String,
    pub node_id: String,
}

/// Profile compiler flags parsed from `[profile.release]` or `[profile.dev]`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProfileSettings {
    pub opt_level: Option<String>,
    pub lto: Option<String>,
    pub codegen_units: Option<u32>,
    pub overflow_checks: Option<bool>,
    pub debug_assertions: Option<bool>,
    pub panic: Option<String>,
    pub strip: Option<String>,
}

/// Fully planned crate node ready for wave-parallel compilation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuildPlanNode {
    pub id: String,
    pub name: String,
    pub version: String,
    pub origin: DepOrigin,
    pub crate_dir: PathBuf,
    pub edition: String,
    pub links: Option<String>,
    pub lib: Option<LibTarget>,
    pub bins: Vec<BinTarget>,
    pub integration_tests: Vec<IntTestTarget>,
    pub build_script: Option<PathBuf>,
    pub deps: Vec<DepEdge>,
    pub dev_deps: Vec<DepEdge>,
    pub build_deps: Vec<DepEdge>,
    pub rust_lints: BTreeMap<String, String>,
    pub active_features: Vec<String>,
    pub is_root: bool,
    pub level: usize,
}

/// Deterministic Kahn-ordered topological build plan for a Cargo workspace or crate.
#[derive(Clone, Debug)]
pub struct BuildPlan {
    pub workspace_root: PathBuf,
    pub manifest_path: PathBuf,
    pub target_dir: PathBuf,
    pub nodes: BTreeMap<String, BuildPlanNode>,
    pub waves: Vec<Vec<String>>,
    pub root_ids: Vec<String>,
    pub release_profile: ProfileSettings,
    pub dev_profile: ProfileSettings,
}

/// Builds a deterministic wave-partitioned DAG plan for a Cargo manifest or directory.
pub fn plan_workspace(
    manifest_opt: Option<&Path>,
    target_dir_opt: Option<&Path>,
    features: &[String],
    no_default_features: bool,
    include_dev_deps: bool,
) -> Result<BuildPlan, String> {
    let default_host = HostCfg::from_triple_fallback("x86_64-unknown-linux-gnu");
    plan_workspace_for_host(
        manifest_opt,
        target_dir_opt,
        &[],
        features,
        no_default_features,
        include_dev_deps,
        &default_host,
    )
}

/// Builds a deterministic wave-partitioned DAG plan with host `cfg(...)`
/// evaluation, Knaster-Tarski feature/edge unification, and `-p` package filtering.
pub fn plan_workspace_for_host(
    manifest_opt: Option<&Path>,
    target_dir_opt: Option<&Path>,
    selected_packages: &[String],
    features: &[String],
    no_default_features: bool,
    include_dev_deps: bool,
    host_cfg: &HostCfg,
) -> Result<BuildPlan, String> {
    let cwd = std::env::current_dir().map_err(|e| format!("resolve cwd: {e}"))?;
    let raw_manifest = match manifest_opt {
        Some(p) if p.is_dir() => p.join("Cargo.toml"),
        Some(p) => p.to_path_buf(),
        None => cwd.join("Cargo.toml"),
    };
    let abs_manifest = if raw_manifest.is_absolute() {
        raw_manifest
    } else {
        cwd.join(raw_manifest)
    };
    let manifest_path = fs::canonicalize(&abs_manifest).unwrap_or(abs_manifest);
    if !manifest_path.is_file() {
        return Err(format!("manifest not found: '{}'", manifest_path.display()));
    }
    let root_dir = manifest_path.parent().unwrap_or(&cwd);
    let (workspace_root, ws_ver, ws_ed) = find_workspace_info(root_dir);
    let target_dir_env = std::env::var_os("CARGO_TARGET_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let target_dir = target_dir_opt
        .map(Path::to_path_buf)
        .or(target_dir_env)
        .map_or_else(
            || workspace_root.join("target"),
            |p| if p.is_absolute() { p } else { cwd.join(p) },
        );

    let mut release_profile = ProfileSettings::default();
    let mut dev_profile = ProfileSettings::default();
    let mut ws_deps = BTreeMap::new();
    let mut ws_rust_lints = BTreeMap::new();
    if let Ok(ws_raw) = fs::read_to_string(workspace_root.join("Cargo.toml")) {
        let ws_m = parse_cargo_toml(&ws_raw);
        let ws_ex = scan_manifest_extras(&ws_raw);
        ws_deps = ws_m.workspace_deps;
        ws_rust_lints = ws_m.workspace_rust_lints;
        if ws_ex.release_prof != ProfileSettings::default() {
            release_profile = ws_ex.release_prof;
        }
        if ws_ex.dev_prof != ProfileSettings::default() {
            dev_profile = ws_ex.dev_prof;
        }
    }

    let lock_opt = find_upward(root_dir, "Cargo.lock");
    let (dep_nodes, topo_order) = if lock_opt.is_some() {
        let opts = DepAuditOptions {
            cargo_home: None,
            features: features.to_vec(),
            include_dev_deps,
            audit_external: false,
        };
        resolve_dep_graph_for_packages(&manifest_path, &opts, selected_packages)?
    } else {
        resolve_local_graph_without_lock(&manifest_path, ws_ver.as_deref(), include_dev_deps)?
    };

    let root_ws_members: BTreeSet<PathBuf> = fs::read_to_string(&manifest_path)
        .map(|s| {
            let rm = parse_cargo_toml(&s);
            expand_workspace_members(root_dir, &rm.workspace_members, &rm.workspace_exclude)
                .into_iter()
                .map(|md| fs::canonicalize(&md).unwrap_or(md))
                .collect()
        })
        .unwrap_or_default();
    let want_pkgs: BTreeSet<&str> = selected_packages.iter().map(String::as_str).collect();
    let by_id: BTreeMap<String, DepCrateNode> = dep_nodes
        .iter()
        .map(|n| (n.id.clone(), n.clone()))
        .collect();
    let _ = parse_cargo_lock;

    let mut unify_inputs: BTreeMap<String, UnifyCrateInput> = BTreeMap::new();
    let mut extras_map = BTreeMap::new();
    let mut dir_map: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut deferred_uncached: BTreeMap<String, String> = BTreeMap::new();
    let mut ext_ws_cache: BTreeMap<PathBuf, (BTreeMap<String, CargoDepSpec>, Option<String>)> =
        BTreeMap::new();
    let mut root_ids = Vec::new();

    for id in &topo_order {
        let Some(dn) = by_id.get(id) else {
            continue;
        };
        let crate_dir = match crate_dir_from_node(dn) {
            Ok(d) if d.join("Cargo.toml").is_file() => d,
            Ok(d) => {
                deferred_uncached.insert(
                    id.clone(),
                    format!("missing manifest '{}/Cargo.toml'", d.display()),
                );
                unify_inputs.insert(
                    id.clone(),
                    UnifyCrateInput {
                        id: id.clone(),
                        name: dn.name.clone(),
                        manifest: CargoManifest::default(),
                        lock_dep_ids: dn.deps.clone(),
                        is_root: false,
                    },
                );
                continue;
            }
            Err(err) => {
                // Defer uncached dependency failure until Knaster-Tarski host cfg / feature
                // unification determines whether this node is reachable on the host target.
                deferred_uncached.insert(id.clone(), err);
                unify_inputs.insert(
                    id.clone(),
                    UnifyCrateInput {
                        id: id.clone(),
                        name: dn.name.clone(),
                        manifest: CargoManifest::default(),
                        lock_dep_ids: dn.deps.clone(),
                        is_root: false,
                    },
                );
                continue;
            }
        };
        let m_raw = fs::read_to_string(crate_dir.join("Cargo.toml"))
            .map_err(|e| format!("read '{}/Cargo.toml': {e}", crate_dir.display()))?;
        let mut m = parse_cargo_toml(&m_raw);
        let mut ex = scan_manifest_extras(&m_raw);
        if dn.origin == DepOrigin::RegistryCached {
            materialize_external_workspace_inheritance(
                &crate_dir,
                &workspace_root,
                &mut m,
                &mut ex,
                &mut ext_ws_cache,
            );
        }
        let is_ws_member = root_ws_members
            .contains(&fs::canonicalize(&crate_dir).unwrap_or_else(|_| crate_dir.clone()));
        let is_root = if want_pkgs.is_empty() {
            dn.origin == DepOrigin::Root
        } else {
            (dn.origin == DepOrigin::Root || is_ws_member) && want_pkgs.contains(dn.name.as_str())
        };
        if is_root {
            root_ids.push(id.clone());
            if ex.release_prof != ProfileSettings::default() {
                release_profile = ex.release_prof.clone();
            }
            if ex.dev_prof != ProfileSettings::default() {
                dev_profile = ex.dev_prof.clone();
            }
        }
        unify_inputs.insert(
            id.clone(),
            UnifyCrateInput {
                id: id.clone(),
                name: dn.name.clone(),
                manifest: m,
                lock_dep_ids: dn.deps.clone(),
                is_root,
            },
        );
        extras_map.insert(id.clone(), ex);
        dir_map.insert(id.clone(), crate_dir);
    }

    let unified = unify_workspace_graph(
        &unify_inputs,
        &ws_deps,
        &root_ids,
        features,
        no_default_features,
        include_dev_deps,
        host_cfg,
    );

    // Fail closed if any host-reachable dependency is missing from the local cache.
    for id in &unified.reachable {
        if let Some(err) = deferred_uncached.get(id) {
            return Err(err.clone());
        }
    }

    let mut nodes: BTreeMap<String, BuildPlanNode> = BTreeMap::new();
    for id in &topo_order {
        if !unified.reachable.contains(id) {
            continue;
        }
        let Some(dn) = by_id.get(id) else {
            continue;
        };
        let Some(ui) = unify_inputs.get(id) else {
            continue;
        };
        let Some(ex) = extras_map.get(id) else {
            continue;
        };
        let Some(crate_dir) = dir_map.get(id).cloned() else {
            continue;
        };
        let edition = if ex.edition_ws {
            ws_ed.clone().unwrap_or_else(|| "2021".to_owned())
        } else {
            ex.edition.clone().unwrap_or_else(|| "2015".to_owned())
        };
        let (lib, bins, integration_tests, build_script) =
            discover_targets(&crate_dir, &dn.name, ex);
        let rust_lints = if ui.manifest.lints_workspace {
            ws_rust_lints.clone()
        } else {
            BTreeMap::new()
        };
        nodes.insert(
            id.clone(),
            BuildPlanNode {
                id: id.clone(),
                name: dn.name.clone(),
                version: dn.version.clone(),
                origin: dn.origin,
                crate_dir,
                edition,
                links: ex.links.clone(),
                lib,
                bins,
                integration_tests,
                build_script,
                deps: unified.active_deps.get(id).cloned().unwrap_or_default(),
                dev_deps: unified.active_dev_deps.get(id).cloned().unwrap_or_default(),
                build_deps: unified
                    .active_build_deps
                    .get(id)
                    .cloned()
                    .unwrap_or_default(),
                rust_lints,
                active_features: unified.active_features.get(id).cloned().unwrap_or_default(),
                is_root: ui.is_root,
                level: 0,
            },
        );
    }

    let reachable_order: Vec<String> = topo_order
        .into_iter()
        .filter(|id| nodes.contains_key(id))
        .collect();
    let mut level_map: BTreeMap<String, usize> = BTreeMap::new();
    let mut max_lvl = 0usize;
    for id in &reachable_order {
        let lvl = nodes
            .get(id)
            .map(|n| {
                n.deps
                    .iter()
                    .chain(n.build_deps.iter())
                    .filter_map(|e| level_map.get(&e.node_id))
                    .map(|l| l + 1)
                    .max()
                    .unwrap_or(0)
            })
            .unwrap_or(0);
        level_map.insert(id.clone(), lvl);
        if let Some(n) = nodes.get_mut(id) {
            n.level = lvl;
        }
        if lvl > max_lvl {
            max_lvl = lvl;
        }
    }
    let mut waves = vec![Vec::new(); max_lvl + 1];
    for id in &reachable_order {
        if let Some(&lvl) = level_map.get(id) {
            waves[lvl].push(id.clone());
        }
    }
    for w in &mut waves {
        w.sort();
    }
    root_ids.sort();

    Ok(BuildPlan {
        workspace_root,
        manifest_path,
        target_dir,
        nodes,
        waves,
        root_ids,
        release_profile,
        dev_profile,
    })
}
