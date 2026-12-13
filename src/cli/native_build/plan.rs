//! Dependency DAG and target discovery composing directly on `crate::audit::dep_graph`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::audit::dep_graph::{
    DepAuditOptions, DepCrateNode, DepOrigin, parse_cargo_lock, parse_cargo_toml, resolve_dep_graph,
};

use super::plan_local::{
    collect_features, crate_dir_from_node, find_upward, find_workspace_info,
    resolve_local_graph_without_lock,
};
use super::plan_targets::{discover_targets, scan_manifest_extras};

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
    pub lib: Option<LibTarget>,
    pub bins: Vec<BinTarget>,
    pub integration_tests: Vec<IntTestTarget>,
    pub build_script: Option<PathBuf>,
    pub deps: Vec<DepEdge>,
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
    let target_dir = target_dir_opt.map_or_else(
        || workspace_root.join("target"),
        |p| {
            if p.is_absolute() {
                p.to_path_buf()
            } else {
                cwd.join(p)
            }
        },
    );

    let lock_opt = find_upward(root_dir, "Cargo.lock");
    let (dep_nodes, topo_order) = if lock_opt.is_some() {
        let opts = DepAuditOptions {
            cargo_home: None,
            features: features.to_vec(),
            include_dev_deps,
            audit_external: false,
        };
        resolve_dep_graph(&manifest_path, &opts)?
    } else {
        resolve_local_graph_without_lock(&manifest_path, ws_ver.as_deref(), include_dev_deps)?
    };

    let root_ws_members: BTreeSet<PathBuf> = fs::read_to_string(&manifest_path)
        .map(|s| {
            parse_cargo_toml(&s)
                .workspace_members
                .into_iter()
                .map(|mem| {
                    let md = root_dir.join(mem);
                    fs::canonicalize(&md).unwrap_or(md)
                })
                .collect()
        })
        .unwrap_or_default();
    let by_id: BTreeMap<String, DepCrateNode> = dep_nodes
        .iter()
        .map(|n| (n.id.clone(), n.clone()))
        .collect();
    let _ = parse_cargo_lock;
    let mut nodes: BTreeMap<String, BuildPlanNode> = BTreeMap::new();
    let mut propagated_feats: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut root_ids = Vec::new();
    let mut release_profile = ProfileSettings::default();
    let mut dev_profile = ProfileSettings::default();

    for id in topo_order.iter().rev() {
        let Some(dn) = by_id.get(id) else {
            continue;
        };
        let crate_dir = crate_dir_from_node(dn)?;
        let m_raw = fs::read_to_string(crate_dir.join("Cargo.toml"))
            .map_err(|e| format!("read '{}/Cargo.toml': {e}", crate_dir.display()))?;
        let m = parse_cargo_toml(&m_raw);
        let ex = scan_manifest_extras(&m_raw);
        let is_ws_member = root_ws_members
            .contains(&fs::canonicalize(&crate_dir).unwrap_or_else(|_| crate_dir.clone()));
        let is_root = dn.origin == DepOrigin::Root || is_ws_member;
        if is_root {
            root_ids.push(id.clone());
            if ex.release_prof.opt_level.is_some()
                || ex.release_prof.overflow_checks.is_some()
                || ex.release_prof.lto.is_some()
            {
                release_profile = ex.release_prof.clone();
            }
            if ex.dev_prof.opt_level.is_some() {
                dev_profile = ex.dev_prof.clone();
            }
        }
        let seeds = if is_root {
            features.to_vec()
        } else {
            propagated_feats.get(id).cloned().unwrap_or_default()
        };
        let inc_def = if is_root { !no_default_features } else { true };
        let (active_features, dep_f) = collect_features(&m, &seeds, inc_def);

        let mut deps = Vec::new();
        for dep_spec in &m.deps {
            let pkg_nm = dep_spec
                .package
                .as_deref()
                .unwrap_or(dep_spec.name.as_str());
            let alias = dep_spec.name.replace('-', "_");
            if let Some(target_id) = dn
                .deps
                .iter()
                .find(|did| by_id.get(*did).is_some_and(|child| child.name == pkg_nm))
            {
                if let Some(extra) = dep_f.get(&alias) {
                    propagated_feats
                        .entry(target_id.clone())
                        .or_default()
                        .extend(extra.iter().cloned());
                }
                deps.push(DepEdge {
                    alias,
                    node_id: target_id.clone(),
                });
            }
        }
        if is_root && include_dev_deps {
            for ds in &ex.dev_deps {
                let pkg_nm = ds.package.as_deref().unwrap_or(ds.name.as_str());
                let alias = ds.name.replace('-', "_");
                if let Some(target_id) = dn
                    .deps
                    .iter()
                    .find(|did| by_id.get(*did).is_some_and(|child| child.name == pkg_nm))
                {
                    deps.push(DepEdge {
                        alias,
                        node_id: target_id.clone(),
                    });
                }
            }
        }

        let edition = if ex.edition_ws {
            ws_ed.clone().unwrap_or_else(|| "2021".to_owned())
        } else {
            ex.edition.clone().unwrap_or_else(|| "2021".to_owned())
        };
        let (lib, bins, integration_tests, build_script) =
            discover_targets(&crate_dir, &dn.name, &ex);
        nodes.insert(
            id.clone(),
            BuildPlanNode {
                id: id.clone(),
                name: dn.name.clone(),
                version: dn.version.clone(),
                origin: dn.origin,
                crate_dir,
                edition,
                lib,
                bins,
                integration_tests,
                build_script,
                deps,
                active_features,
                is_root,
                level: 0,
            },
        );
    }

    let mut level_map: BTreeMap<String, usize> = BTreeMap::new();
    let mut max_lvl = 0usize;
    for id in &topo_order {
        let lvl = nodes
            .get(id)
            .map(|n| {
                n.deps
                    .iter()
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
    for id in &topo_order {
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
