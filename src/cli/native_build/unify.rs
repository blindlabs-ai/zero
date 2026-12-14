//! Knaster-Tarski monotone feature/edge unifier implementing
//! `agda/ZeroNativeBuildUnification.agda`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use crate::audit::dep_graph::{CargoDepSpec, CargoManifest};

use super::cfg_eval::{HostCfg, eval_target_cfg};
use super::plan::DepEdge;

/// Static manifest inputs for one crate in the workspace/lock DAG.
#[derive(Clone, Debug)]
pub struct UnifyCrateInput {
    pub id: String,
    pub name: String,
    pub manifest: CargoManifest,
    pub lock_dep_ids: Vec<String>,
    pub is_root: bool,
}

/// Fixed-point output of [`unify_workspace_graph`].
#[derive(Clone, Debug, Default)]
pub struct UnifyGraphResult {
    pub reachable: BTreeSet<String>,
    pub active_features: BTreeMap<String, Vec<String>>,
    pub active_deps: BTreeMap<String, Vec<DepEdge>>,
    pub active_dev_deps: BTreeMap<String, Vec<DepEdge>>,
    pub active_build_deps: BTreeMap<String, Vec<DepEdge>>,
}

/// Computes the unique Knaster-Tarski least fixed point of reachable crates,
/// default-feature gating, `dep:` / `d/g` / `d?/g` feature propagation, and
/// host `cfg(...)`-filtered `--extern` edges.
#[must_use]
pub fn unify_workspace_graph(
    crates: &BTreeMap<String, UnifyCrateInput>,
    ws_deps: &BTreeMap<String, CargoDepSpec>,
    root_ids: &[String],
    root_features: &[String],
    no_default_features: bool,
    include_dev_deps: bool,
    host: &HostCfg,
) -> UnifyGraphResult {
    let mut name_to_ids: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for c in crates.values() {
        name_to_ids
            .entry(c.name.clone())
            .or_default()
            .push(c.id.clone());
    }

    let mut reachable: BTreeSet<String> = BTreeSet::new();
    let mut default_on: BTreeSet<String> = BTreeSet::new();
    let mut feats: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut opt_on: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

    for rid in root_ids {
        if crates.contains_key(rid) {
            reachable.insert(rid.clone());
            if !no_default_features {
                default_on.insert(rid.clone());
            }
            let entry = feats.entry(rid.clone()).or_default();
            for rf in root_features {
                if !rf.is_empty() {
                    entry.insert(rf.clone());
                }
            }
        }
    }

    let resolve_dep = |dep: &CargoDepSpec| -> (String, bool, Vec<String>) {
        let ws = dep.workspace.then(|| ws_deps.get(&dep.name)).flatten();
        let pkg = dep
            .package
            .as_deref()
            .or_else(|| ws.and_then(|w| w.package.as_deref()))
            .unwrap_or(dep.name.as_str())
            .to_owned();
        let def_f = ws.map_or(dep.default_features, |w| {
            w.default_features && dep.default_features
        });
        let mut fs = ws.map_or_else(Vec::new, |w| w.features.clone());
        fs.extend(dep.features.iter().cloned());
        (pkg, def_f, fs)
    };

    let find_target = |src: &UnifyCrateInput, pkg_nm: &str| -> Option<String> {
        src.lock_dep_ids
            .iter()
            .find(|did| crates.get(*did).is_some_and(|c| c.name == pkg_nm))
            .cloned()
            .or_else(|| {
                name_to_ids
                    .get(pkg_nm)
                    .and_then(|ids| (ids.len() == 1).then(|| ids[0].clone()))
            })
    };

    let mut changed = true;
    while changed {
        changed = false;
        let cur_reach: Vec<String> = reachable.iter().cloned().collect();
        for uid in cur_reach {
            let Some(c) = crates.get(&uid) else {
                continue;
            };
            let m = &c.manifest;
            if default_on.contains(&uid)
                && m.features.contains_key("default")
                && feats
                    .entry(uid.clone())
                    .or_default()
                    .insert("default".to_owned())
            {
                changed = true;
            }

            let dep_syntax_opt: BTreeSet<String> = m
                .features
                .values()
                .flat_map(|vs| vs.iter())
                .filter_map(|it| it.strip_prefix("dep:").map(str::to_owned))
                .collect();
            let opt_dep_names: BTreeSet<String> = m
                .deps
                .iter()
                .filter(|d| d.optional)
                .map(|d| d.name.clone())
                .collect();
            let cur_feats: Vec<String> = feats
                .get(&uid)
                .map(|s| s.iter().cloned().collect())
                .unwrap_or_default();

            for f in cur_feats {
                if opt_dep_names.contains(&f)
                    && !dep_syntax_opt.contains(&f)
                    && opt_on.entry(uid.clone()).or_default().insert(f.clone())
                {
                    changed = true;
                }
                if let Some(items) = m.features.get(&f) {
                    for item in items {
                        if let Some(d) = item.strip_prefix("dep:") {
                            if opt_on.entry(uid.clone()).or_default().insert(d.to_owned()) {
                                changed = true;
                            }
                        } else if let Some((lhs, rhs)) = item.split_once('/') {
                            let (dep_nm, weak) = match lhs.strip_suffix('?') {
                                Some(d) => (d, true),
                                None => (lhs, false),
                            };
                            if !weak && opt_dep_names.contains(dep_nm) {
                                if opt_on
                                    .entry(uid.clone())
                                    .or_default()
                                    .insert(dep_nm.to_owned())
                                {
                                    changed = true;
                                }
                                if (m.features.contains_key(dep_nm)
                                    || !dep_syntax_opt.contains(dep_nm))
                                    && feats
                                        .entry(uid.clone())
                                        .or_default()
                                        .insert(dep_nm.to_owned())
                                {
                                    changed = true;
                                }
                            }
                            let dep_is_active = !opt_dep_names.contains(dep_nm)
                                || opt_on.get(&uid).is_some_and(|s| s.contains(dep_nm));
                            if !weak || dep_is_active {
                                for d in m
                                    .deps
                                    .iter()
                                    .chain(m.build_deps.iter())
                                    .filter(|d| d.name == dep_nm)
                                {
                                    let cfg_ok = d
                                        .target_cfg
                                        .as_deref()
                                        .is_none_or(|e| eval_target_cfg(e, host));
                                    if !cfg_ok {
                                        continue;
                                    }
                                    let (pkg_nm, _, _) = resolve_dep(d);
                                    if let Some(tid) = find_target(c, &pkg_nm)
                                        && feats.entry(tid).or_default().insert(rhs.to_owned())
                                    {
                                        changed = true;
                                    }
                                }
                            }
                        } else {
                            if (m.features.contains_key(item)
                                || (opt_dep_names.contains(item)
                                    && !dep_syntax_opt.contains(item)))
                                && feats
                                    .entry(uid.clone())
                                    .or_default()
                                    .insert(item.clone())
                            {
                                changed = true;
                            }
                            if opt_dep_names.contains(item)
                                && !dep_syntax_opt.contains(item)
                                && opt_on
                                    .entry(uid.clone())
                                    .or_default()
                                    .insert(item.clone())
                            {
                                changed = true;
                            }
                        }
                    }
                }
            }

            let mut active_spec_list: Vec<&CargoDepSpec> =
                m.deps.iter().chain(m.build_deps.iter()).collect();
            if c.is_root && include_dev_deps {
                active_spec_list.extend(m.dev_deps.iter());
            }
            for d in active_spec_list {
                let cfg_ok = d
                    .target_cfg
                    .as_deref()
                    .is_none_or(|e| eval_target_cfg(e, host));
                if !cfg_ok {
                    continue;
                }
                let opt_ok = !d.optional
                    || opt_on.get(&uid).is_some_and(|s| s.contains(&d.name));
                if !opt_ok {
                    continue;
                }
                let (pkg_nm, def_f, edge_feats) = resolve_dep(d);
                if let Some(tid) = find_target(c, &pkg_nm) {
                    if reachable.insert(tid.clone()) {
                        changed = true;
                    }
                    if def_f && default_on.insert(tid.clone()) {
                        changed = true;
                    }
                    for ef in edge_feats {
                        if feats.entry(tid.clone()).or_default().insert(ef) {
                            changed = true;
                        }
                    }
                }
            }
        }
    }

    let mut out = UnifyGraphResult {
        reachable: reachable.clone(),
        ..UnifyGraphResult::default()
    };
    for uid in &reachable {
        let Some(c) = crates.get(uid) else {
            continue;
        };
        let m = &c.manifest;
        let uf: Vec<String> = feats
            .get(uid)
            .map(|s| s.iter().cloned().collect())
            .unwrap_or_default();
        out.active_features.insert(uid.clone(), uf);

        let collect_edges = |specs: &[CargoDepSpec]| -> Vec<DepEdge> {
            let mut seen = BTreeSet::new();
            let mut edges = Vec::new();
            for d in specs {
                let cfg_ok = d
                    .target_cfg
                    .as_deref()
                    .is_none_or(|e| eval_target_cfg(e, host));
                if !cfg_ok {
                    continue;
                }
                let opt_ok = !d.optional
                    || opt_on.get(uid).is_some_and(|s| s.contains(&d.name));
                if !opt_ok {
                    continue;
                }
                let (pkg_nm, _, _) = resolve_dep(d);
                if let Some(tid) = find_target(c, &pkg_nm)
                    && tid != *uid
                {
                    let alias = if d.name != pkg_nm {
                        d.name.replace('-', "_")
                    } else {
                        crates
                            .get(&tid)
                            .and_then(|tc| tc.manifest.lib_name.as_deref())
                            .unwrap_or(d.name.as_str())
                            .replace('-', "_")
                    };
                    if seen.insert((alias.clone(), tid.clone())) {
                        edges.push(DepEdge { alias, node_id: tid });
                    }
                }
            }
            edges
        };

        out.active_deps.insert(uid.clone(), collect_edges(&m.deps));
        let dev_edges = if c.is_root && include_dev_deps {
            collect_edges(&m.dev_deps)
        } else {
            Vec::new()
        };
        out.active_dev_deps.insert(uid.clone(), dev_edges);
        out.active_build_deps
            .insert(uid.clone(), collect_edges(&m.build_deps));
    }
    out
}
