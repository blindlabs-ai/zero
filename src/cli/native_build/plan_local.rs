//! Lockless local path DAG fallback, feature closure, and workspace metadata helpers.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::audit::dep_graph::{
    CargoDepSpec, CargoManifest, DepCrateNode, DepOrigin, expand_workspace_members,
    kahn_topo_sort, parse_cargo_toml, resolve_package_version,
};

use super::plan_targets::{ManifestExtras, scan_manifest_extras};

pub(super) fn find_upward(start: &Path, file_name: &str) -> Option<PathBuf> {
    let mut cur = Some(start);
    for _ in 0..8usize {
        let d = cur?;
        let cand = d.join(file_name);
        if cand.is_file() {
            return Some(cand);
        }
        cur = d.parent();
    }
    None
}

pub(super) fn find_workspace_info(root_dir: &Path) -> (PathBuf, Option<String>, Option<String>) {
    let mut cur = Some(root_dir);
    let mut ws_root = root_dir.to_path_buf();
    let mut ws_ver = None;
    let mut ws_ed = None;
    for _ in 0..8usize {
        let Some(d) = cur else {
            break;
        };
        let cand = d.join("Cargo.toml");
        if cand.is_file()
            && let Ok(raw) = fs::read_to_string(&cand)
        {
            let m = parse_cargo_toml(&raw);
            let ex = scan_manifest_extras(&raw);
            if !m.workspace_members.is_empty() || m.workspace_version.is_some() {
                ws_root = d.to_path_buf();
                if m.workspace_version.is_some() {
                    ws_ver = m.workspace_version;
                }
                if ex.ws_edition.is_some() {
                    ws_ed = ex.ws_edition;
                }
                break;
            }
        }
        cur = d.parent();
    }
    (ws_root, ws_ver, ws_ed)
}

pub(super) fn resolve_local_graph_without_lock(
    manifest_path: &Path,
    ws_ver: Option<&str>,
    include_dev_deps: bool,
) -> Result<(Vec<DepCrateNode>, Vec<String>), String> {
    let root_dir = manifest_path.parent().unwrap_or(manifest_path);
    let raw = fs::read_to_string(manifest_path)
        .map_err(|e| format!("read '{}': {e}", manifest_path.display()))?;
    let root_m = parse_cargo_toml(&raw);
    let mut queue = Vec::new();
    if root_m.package_name.is_some() {
        queue.push((root_dir.to_path_buf(), DepOrigin::Root));
    } else if !root_m.workspace_members.is_empty() {
        for md in expand_workspace_members(
            root_dir,
            &root_m.workspace_members,
            &root_m.workspace_exclude,
        ) {
            queue.push((md, DepOrigin::Root));
        }
    } else {
        return Err(format!(
            "'{}' has neither [package] nor [workspace] members",
            manifest_path.display()
        ));
    }

    let mut visited: BTreeMap<PathBuf, DepOrigin> = BTreeMap::new();
    let mut nodes: BTreeMap<String, DepCrateNode> = BTreeMap::new();
    while let Some((dir, origin)) = queue.pop() {
        let canon = fs::canonicalize(&dir).unwrap_or_else(|_| dir.clone());
        if let Some(prev) = visited.get_mut(&canon) {
            if origin == DepOrigin::Root && *prev != DepOrigin::Root {
                *prev = DepOrigin::Root;
                for n in nodes.values_mut() {
                    let nd = n
                        .src_dir
                        .as_ref()
                        .and_then(|s| s.parent())
                        .unwrap_or(&canon);
                    if fs::canonicalize(nd).ok().as_ref() == Some(&canon)
                        || n.src_dir
                            .as_ref()
                            .and_then(|s| fs::canonicalize(s).ok())
                            .as_ref()
                            == Some(&canon)
                    {
                        n.origin = DepOrigin::Root;
                    }
                }
            }
            continue;
        }
        visited.insert(canon, origin);
        let mp = dir.join("Cargo.toml");
        let mr = fs::read_to_string(&mp).map_err(|e| format!("read '{}': {e}", mp.display()))?;
        let m = parse_cargo_toml(&mr);
        let name = m.package_name.clone().unwrap_or_else(|| {
            dir.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("crate")
                .to_owned()
        });
        let ver = resolve_package_version(&m, ws_ver);
        let id = format!("{name}@{ver}");
        let mut dep_specs = m.deps.clone();
        if include_dev_deps && origin == DepOrigin::Root {
            dep_specs.extend(m.dev_deps.clone());
        }
        let mut dep_ids = Vec::new();
        for d in &dep_specs {
            if d.optional {
                continue;
            }
            let Some(rel) = &d.path else {
                return Err(format!(
                    "dependency '{}' of '{name}' requires Cargo.lock when no path is given",
                    d.name
                ));
            };
            let dep_dir = dir.join(rel);
            let dp = dep_dir.join("Cargo.toml");
            let dr =
                fs::read_to_string(&dp).map_err(|e| format!("read '{}': {e}", dp.display()))?;
            let dm = parse_cargo_toml(&dr);
            let dn = dm
                .package_name
                .clone()
                .unwrap_or_else(|| d.package.clone().unwrap_or_else(|| d.name.clone()));
            let dv = resolve_package_version(&dm, ws_ver);
            let did = format!("{dn}@{dv}");
            if did != id {
                dep_ids.push(did);
            }
            queue.push((dep_dir, DepOrigin::WorkspacePath));
        }
        dep_ids.sort();
        dep_ids.dedup();
        let src_dir = if dir.join("src").is_dir() {
            Some(dir.join("src"))
        } else {
            Some(dir)
        };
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
    let vec: Vec<DepCrateNode> = nodes.into_values().collect();
    let order = kahn_topo_sort(&vec)?;
    Ok((vec, order))
}

pub(super) fn materialize_external_workspace_inheritance(
    crate_dir: &Path,
    workspace_root: &Path,
    m: &mut CargoManifest,
    ex: &mut ManifestExtras,
    ext_ws_cache: &mut BTreeMap<PathBuf, (BTreeMap<String, CargoDepSpec>, Option<String>)>,
) {
    let needs_ws = ex.edition_ws
        || m.deps
            .iter()
            .chain(m.build_deps.iter())
            .chain(m.dev_deps.iter())
            .any(|d| d.workspace);
    if !needs_ws {
        return;
    }
    let (ext_ws_root, _, ext_ws_ed) = find_workspace_info(crate_dir);
    if ext_ws_root == crate_dir || ext_ws_root == workspace_root {
        return;
    }
    let (ext_deps, ext_ed) = ext_ws_cache.entry(ext_ws_root.clone()).or_insert_with(|| {
        let deps = fs::read_to_string(ext_ws_root.join("Cargo.toml"))
            .map(|s| parse_cargo_toml(&s).workspace_deps)
            .unwrap_or_default();
        (deps, ext_ws_ed)
    });
    for d in m
        .deps
        .iter_mut()
        .chain(m.build_deps.iter_mut())
        .chain(m.dev_deps.iter_mut())
    {
        if d.workspace
            && let Some(w) = ext_deps.get(&d.name)
        {
            if d.package.is_none() {
                d.package = w.package.clone();
            }
            d.default_features = w.default_features && d.default_features;
            let mut merged = w.features.clone();
            for f in &d.features {
                if !merged.contains(f) {
                    merged.push(f.clone());
                }
            }
            d.features = merged;
            d.workspace = false;
        }
    }
    if ex.edition_ws
        && let Some(ed) = ext_ed.clone()
    {
        ex.edition = Some(ed);
        ex.edition_ws = false;
    }
}

pub(super) fn crate_dir_from_node(node: &DepCrateNode) -> Result<PathBuf, String> {
    let Some(sd) = node.src_dir.as_ref() else {
        return Err(format!(
            "uncached registry dependency '{}' (missing in ~/.cargo/registry/src)",
            node.id
        ));
    };
    if sd.join("Cargo.toml").is_file() {
        return Ok(sd.clone());
    }
    if let Some(p) = sd.parent()
        && p.join("Cargo.toml").is_file()
    {
        return Ok(p.to_path_buf());
    }
    Ok(sd.clone())
}
