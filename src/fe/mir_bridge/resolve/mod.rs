//! Three-stage offline MIR crate resolver (`cargo rustc`, `--no-default-features`,
//! and direct recursive `.rlib`/`.so` dependency compilation with `build.rs` support).

mod build_script;
mod manifest;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

use super::batch::fnv1a_bytes;
use crate::fe::FrontendError;
pub(crate) use build_script::tool_command_for_dir;
use build_script::{BuildScriptOutput, run_build_script};
use manifest::{
    DepSpec, ManifestInfo, cfg_matches_host, manifest_has_package, parse_manifest,
    parse_semver_tuple, version_matches_req,
};
pub(super) use manifest::{find_manifest, parse_crate_edition, parse_crate_edition_or};

pub(super) fn resolve_crate_mir(manifest: &Path, fp: u64) -> Result<String, FrontendError> {
    let info = parse_manifest(manifest)?;
    let crate_dir = manifest.parent().unwrap_or(manifest);
    let reg_roots = discover_registry_src_roots();
    let preflight_ok = if !has_cargo_vendor_config(crate_dir) {
        preflight_offline_deps(crate_dir, &info, &reg_roots)?;
        true
    } else {
        false
    };
    let key = fnv1a_bytes(manifest.to_string_lossy().as_bytes()) ^ fp;
    let target_dir = std::env::temp_dir()
        .join("zero_fe_mir_cache")
        .join(format!("{}_{key:016x}", info.crate_ident()));
    let finish_offline = |err: FrontendError| {
        if preflight_ok {
            resolve_stage3_direct_rustc(manifest, crate_dir, &info, &target_dir).map_err(|_| err)
        } else {
            Err(err)
        }
    };
    match run_cargo_rustc_stage(manifest, crate_dir, &info, &target_dir, false) {
        Ok(mir) => Ok(mir),
        Err(err) if err.message.starts_with("offline_missing_dep:") => finish_offline(err),
        Err(_) => match run_cargo_rustc_stage(manifest, crate_dir, &info, &target_dir, true) {
            Ok(mir) => Ok(mir),
            Err(err) if err.message.starts_with("offline_missing_dep:") => finish_offline(err),
            Err(_) => resolve_stage3_direct_rustc(manifest, crate_dir, &info, &target_dir),
        },
    }
}

fn config_has_vendor_source(path: &Path) -> bool {
    fs::read_to_string(path).is_ok_and(|text| {
        text.contains("vendored-sources")
            || text.contains("replace-with")
            || text.contains("directory")
    })
}

fn has_cargo_vendor_config(crate_dir: &Path) -> bool {
    let mut cur = Some(crate_dir);
    for _ in 0..8 {
        let Some(dir) = cur else { break };
        if dir.join("vendor").is_dir()
            || config_has_vendor_source(&dir.join(".cargo/config.toml"))
            || config_has_vendor_source(&dir.join(".cargo/config"))
        {
            return true;
        }
        cur = dir.parent();
    }
    false
}

fn preflight_offline_deps(
    root_dir: &Path,
    root_info: &ManifestInfo,
    reg_roots: &[PathBuf],
) -> Result<(), FrontendError> {
    let root_canon = fs::canonicalize(root_dir).unwrap_or_else(|_| root_dir.to_path_buf());
    let mut visited = BTreeSet::from([root_canon.clone()]);
    let mut queue = vec![(root_canon, root_info.clone())];
    while let Some((cur_dir, cur_info)) = queue.pop() {
        let bdeps: &[DepSpec] = if cur_info.build_script.is_some() {
            &cur_info.build_deps
        } else {
            &[]
        };
        for dep in cur_info.deps.iter().chain(bdeps) {
            if dep.optional
                || dep.from_workspace
                || dep
                    .target_cfg
                    .as_ref()
                    .is_some_and(|c| !cfg_matches_host(c, &[]))
            {
                continue;
            }
            let explicit_path = dep
                .abs_path
                .clone()
                .or_else(|| dep.rel_path.as_ref().map(|r| cur_dir.join(r)));
            if let Some(ref p) = explicit_path
                && !p.join("Cargo.toml").exists()
                && dep.version_req == "*"
            {
                return Err(FrontendError::new(format!(
                    "offline_missing_dep: `{}` (path `{}`) not found for {}",
                    dep.pkg_name,
                    p.display(),
                    cur_info.pkg_name
                )));
            }
            let Some(dep_dir) = find_dep_dir(&cur_dir, dep, reg_roots) else {
                return Err(FrontendError::new(format!(
                    "offline_missing_dep: `{}` ({}) not found for {}",
                    dep.pkg_name, dep.version_req, cur_info.pkg_name
                )));
            };
            let dcanon = fs::canonicalize(&dep_dir).unwrap_or(dep_dir);
            if visited.insert(dcanon.clone()) {
                let dinfo = parse_manifest(&dcanon.join("Cargo.toml"))?;
                queue.push((dcanon, dinfo));
            }
        }
    }
    Ok(())
}

pub(super) fn resolve_crate_collection_mir(dir: &Path, fp: u64) -> Option<String> {
    let mut subs: Vec<PathBuf> = fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir() && p.join("Cargo.toml").exists())
        .collect();
    subs.sort();
    let mut combined = String::new();
    for m in subs
        .into_iter()
        .map(|s| s.join("Cargo.toml"))
        .filter(|m| manifest_has_package(m))
    {
        if let Ok(text) = resolve_crate_mir(&m, fp) {
            if !combined.is_empty() {
                combined.push('\n');
            }
            combined.push_str(&text);
        }
    }
    (!combined.is_empty()).then_some(combined)
}

fn is_offline_missing_dep_stderr(stderr: &str) -> bool {
    let low = stderr.to_ascii_lowercase();
    low.contains("no matching package")
        || low.contains("failed to select a version")
        || low.contains("offline mode")
        || low.contains("without internet")
        || low.contains("unable to update registry")
        || low.contains("failed to get")
        || low.contains("failed to load source")
        || low.contains("could not find")
        || (low.contains("--offline")
            && (low.contains("not ")
                || low.contains("cannot ")
                || low.contains("unable ")
                || low.contains("failed")))
}

fn run_cargo_rustc_stage(
    manifest: &Path,
    crate_dir: &Path,
    info: &ManifestInfo,
    target_dir: &Path,
    no_default: bool,
) -> Result<String, FrontendError> {
    let ident = info.crate_ident();
    let run_target = |extra: &[&str]| -> Result<String, FrontendError> {
        let mut cmd = tool_command_for_dir(true, crate_dir);
        cmd.env("CARGO_TARGET_DIR", target_dir)
            .args(["rustc", "--offline", "--manifest-path"])
            .arg(manifest);
        if no_default {
            cmd.arg("--no-default-features");
        }
        cmd.args(extra)
            .args(["--", "--emit=mir", "-C", "opt-level=0", "-A", "warnings"]);
        let out = cmd
            .output()
            .map_err(|e| FrontendError::new(format!("spawn cargo rustc: {e}")))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            if is_offline_missing_dep_stderr(&stderr) {
                let first = stderr.lines().next().unwrap_or("offline missing dep");
                return Err(FrontendError::new(format!(
                    "offline_missing_dep: {}: {first}",
                    info.pkg_name
                )));
            }
            return Err(FrontendError::new(format!(
                "cargo rustc --emit=mir failed for {}: {stderr}",
                info.pkg_name,
            )));
        }
        find_crate_mir_file(&target_dir.join("debug/deps"), &ident)
    };
    let mut tried_lib = false;
    if info.lib_path.is_some() {
        tried_lib = true;
        match run_target(&["--lib"]) {
            Ok(mir) => return Ok(mir),
            Err(err) if err.message.starts_with("offline_missing_dep:") => return Err(err),
            Err(_) => {}
        }
    }
    let mut tried_bin_name = None;
    if let Some((bname, _)) = info.bins.first() {
        tried_bin_name = Some(bname.as_str());
        match run_target(&["--bin", bname]) {
            Ok(mir) => return Ok(mir),
            Err(err) if err.message.starts_with("offline_missing_dep:") => return Err(err),
            Err(_) => {}
        }
    }
    let lib_res = if !tried_lib {
        match run_target(&["--lib"]) {
            Ok(mir) => return Ok(mir),
            Err(err) if err.message.starts_with("offline_missing_dep:") => return Err(err),
            Err(err) => Err(err),
        }
    } else {
        Err(FrontendError::new("cargo rustc --lib failed"))
    };
    if tried_bin_name == Some(info.pkg_name.as_str()) {
        return lib_res;
    }
    run_target(&["--bin", &info.pkg_name])
}

struct Stage3Ctx<'a> {
    registry_roots: &'a [PathBuf],
    deps_dir: &'a Path,
    built: &'a mut BTreeMap<PathBuf, PathBuf>,
    build_outputs: &'a mut BTreeMap<PathBuf, (Vec<String>, BuildScriptOutput)>,
    unified_feats: &'a BTreeMap<PathBuf, Vec<String>>,
    stack: &'a mut BTreeSet<PathBuf>,
}

fn feat_hash_tag(canon: &Path, feats: &[String]) -> String {
    let mut bytes = canon.to_string_lossy().as_bytes().to_vec();
    for f in feats {
        bytes.push(b'|');
        bytes.extend_from_slice(f.as_bytes());
    }
    format!("{:08x}", fnv1a_bytes(&bytes) as u32)
}

fn ensure_build_script(
    canon: &Path,
    info: &ManifestInfo,
    bs_rel: &Path,
    enabled_feats: &[String],
    ctx: &mut Stage3Ctx<'_>,
) -> Result<BuildScriptOutput, FrontendError> {
    if let Some((cf, co)) = ctx.build_outputs.get(canon)
        && cf == enabled_feats
    {
        return Ok(co.clone());
    }
    let (_, bdeps) = resolve_dep_list(
        canon,
        &info.build_deps,
        enabled_feats,
        &FeatureSel::default(),
        info,
        ctx.registry_roots,
        &[],
    )?;
    let mut bexterns = Vec::with_capacity(bdeps.len());
    for (bd, bdir, bf) in bdeps {
        bexterns.push((
            bd.alias.replace('-', "_"),
            compile_dep_artifact_recursive(&bdir, &bf, ctx)?,
        ));
    }
    let tag = feat_hash_tag(canon, enabled_feats);
    let out = run_build_script(
        canon,
        info,
        bs_rel,
        enabled_feats,
        &bexterns,
        ctx.deps_dir,
        &tag,
    )?;
    ctx.build_outputs
        .insert(canon.to_path_buf(), (enabled_feats.to_vec(), out.clone()));
    Ok(out)
}

fn collect_unified_features(
    root_canon: &Path,
    root_info: &ManifestInfo,
    registry_roots: &[PathBuf],
    deps_dir: &Path,
    build_outputs: &mut BTreeMap<PathBuf, (Vec<String>, BuildScriptOutput)>,
) -> Result<BTreeMap<PathBuf, Vec<String>>, FrontendError> {
    let mut manifests = BTreeMap::from([(root_canon.to_path_buf(), root_info.clone())]);
    let mut unified: BTreeMap<PathBuf, BTreeSet<String>> = BTreeMap::new();
    let root_set = unified.entry(root_canon.to_path_buf()).or_default();
    if root_info.features.contains_key("default") {
        root_set.insert("default".to_owned());
    }
    let (mut tmp_built, empty_uf) = (BTreeMap::new(), BTreeMap::new());
    for _ in 0..64 {
        let (mut changed, mut visited, mut queue) =
            (false, BTreeSet::new(), vec![root_canon.to_path_buf()]);
        while let Some(canon) = queue.pop() {
            if !visited.insert(canon.clone()) {
                continue;
            }
            if !manifests.contains_key(&canon) {
                manifests.insert(canon.clone(), parse_manifest(&canon.join("Cargo.toml"))?);
            }
            let info = manifests[&canon].clone();
            let req: Vec<String> = unified
                .get(&canon)
                .map(|s| s.iter().cloned().collect())
                .unwrap_or_default();
            let has_tcfg = info
                .deps
                .iter()
                .chain(&info.build_deps)
                .any(|d| d.target_cfg.is_some());
            let extra_cfgs = if let Some(ref bs_rel) = info.build_script
                && has_tcfg
            {
                let (bf, _) =
                    resolve_features_and_deps(&canon, &info, false, &req, registry_roots, &[])?;
                let mut stack = BTreeSet::new();
                let mut tctx = Stage3Ctx {
                    registry_roots,
                    deps_dir,
                    built: &mut tmp_built,
                    build_outputs,
                    unified_feats: &empty_uf,
                    stack: &mut stack,
                };
                ensure_build_script(&canon, &info, bs_rel, &bf, &mut tctx)?.cfgs
            } else {
                Vec::new()
            };
            let (efeats, rdeps) =
                resolve_features_and_deps(&canon, &info, false, &req, registry_roots, &extra_cfgs)?;
            let (_, bdeps) = resolve_dep_list(
                &canon,
                &info.build_deps,
                &efeats,
                &FeatureSel::default(),
                &info,
                registry_roots,
                &extra_cfgs,
            )?;
            for (_, dep_dir, cfeats) in rdeps.into_iter().chain(bdeps) {
                let dcanon = fs::canonicalize(&dep_dir).unwrap_or(dep_dir);
                if !unified.contains_key(&dcanon) {
                    changed = true;
                }
                let entry = unified.entry(dcanon.clone()).or_default();
                for f in cfeats {
                    changed |= entry.insert(f);
                }
                queue.push(dcanon);
            }
        }
        if !changed {
            break;
        }
    }
    Ok(unified
        .into_iter()
        .map(|(k, v)| (k, v.into_iter().collect()))
        .collect())
}

fn prepare_crate_build_and_deps(
    crate_dir: &Path,
    info: &ManifestInfo,
    include_default: bool,
    req_feats: &[String],
    ctx: &mut Stage3Ctx<'_>,
) -> Result<
    (
        Vec<String>,
        Vec<(String, PathBuf)>,
        Option<BuildScriptOutput>,
    ),
    FrontendError,
> {
    let canon = fs::canonicalize(crate_dir).unwrap_or_else(|_| crate_dir.to_path_buf());
    let (efeats, _) = resolve_features_and_deps(
        &canon,
        info,
        include_default,
        req_feats,
        ctx.registry_roots,
        &[],
    )?;
    let bs_out = match info.build_script {
        Some(ref rel) => Some(ensure_build_script(&canon, info, rel, &efeats, ctx)?),
        None => None,
    };
    let cfgs: &[String] = bs_out.as_ref().map_or(&[], |b| &b.cfgs);
    let (final_feats, rdeps) = resolve_features_and_deps(
        &canon,
        info,
        include_default,
        req_feats,
        ctx.registry_roots,
        cfgs,
    )?;
    let mut externs = Vec::with_capacity(rdeps.len());
    for (dep, ddir, dfeats) in rdeps {
        externs.push((
            dep.alias.replace('-', "_"),
            compile_dep_artifact_recursive(&ddir, &dfeats, ctx)?,
        ));
    }
    Ok((final_feats, externs, bs_out))
}

pub(super) fn base_rustc_cmd(
    cwd: &Path,
    ctype: &str,
    cname: &str,
    ed: &str,
    deps_dir: &Path,
) -> Command {
    let mut cmd = tool_command_for_dir(false, cwd);
    cmd.current_dir(cwd).args([
        "--crate-type",
        ctype,
        "--crate-name",
        cname,
        "--edition",
        ed,
        "-C",
        "opt-level=0",
        "-A",
        "warnings",
        "--cap-lints",
        "allow",
    ]);
    cmd.arg("-L")
        .arg(format!("dependency={}", deps_dir.display()));
    cmd
}

fn resolve_stage3_direct_rustc(
    manifest: &Path,
    crate_dir: &Path,
    info: &ManifestInfo,
    target_dir: &Path,
) -> Result<String, FrontendError> {
    let deps_dir = target_dir.join("stage3_deps");
    fs::create_dir_all(&deps_dir)
        .map_err(|e| FrontendError::new(format!("create {}: {e}", deps_dir.display())))?;
    let reg_roots = discover_registry_src_roots();
    let root_canon = fs::canonicalize(crate_dir).unwrap_or_else(|_| crate_dir.to_path_buf());
    let mut build_outputs = BTreeMap::new();
    let unified_feats =
        collect_unified_features(&root_canon, info, &reg_roots, &deps_dir, &mut build_outputs)?;
    let root_feats = unified_feats.get(&root_canon).cloned().unwrap_or_default();
    let (mut built, mut stack) = (BTreeMap::new(), BTreeSet::new());
    let mut ctx = Stage3Ctx {
        registry_roots: &reg_roots,
        deps_dir: &deps_dir,
        built: &mut built,
        build_outputs: &mut build_outputs,
        unified_feats: &unified_feats,
        stack: &mut stack,
    };
    let (efeats, externs, bs_out) =
        prepare_crate_build_and_deps(&root_canon, info, true, &root_feats, &mut ctx)?;
    let (ctype, cname, entry_rs) = select_entry_target(info, &root_canon).ok_or_else(|| {
        FrontendError::new(format!(
            "cannot locate lib or bin entry for {}",
            manifest.display()
        ))
    })?;
    let mir_path = deps_dir.join(format!("{cname}.mir"));
    let mut cmd = base_rustc_cmd(&root_canon, ctype, &cname, &info.edition, &deps_dir);
    cmd.arg("--emit=mir");
    apply_pkg_env(&mut cmd, &root_canon, info);
    apply_build_script_env(
        &mut cmd,
        &efeats,
        bs_out.as_ref(),
        &externs,
        info.lib_proc_macro,
    );
    let out = cmd
        .arg("-o")
        .arg(&mir_path)
        .arg(&entry_rs)
        .output()
        .map_err(|e| FrontendError::new(format!("spawn stage3 rustc: {e}")))?;
    if !out.status.success() {
        return Err(FrontendError::new(format!(
            "stage3 rustc --emit=mir failed for {}: {}",
            info.pkg_name,
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    fs::read_to_string(&mir_path)
        .map_err(|e| FrontendError::new(format!("read {}: {e}", mir_path.display())))
}

fn compile_dep_artifact_recursive(
    dep_dir: &Path,
    extra_feats: &[String],
    ctx: &mut Stage3Ctx<'_>,
) -> Result<PathBuf, FrontendError> {
    let canon = fs::canonicalize(dep_dir).unwrap_or_else(|_| dep_dir.to_path_buf());
    if let Some(existing) = ctx.built.get(&canon) {
        return Ok(existing.clone());
    }
    if !ctx.stack.insert(canon.clone()) {
        return Err(FrontendError::new(format!(
            "cyclic dependency detected at {}",
            canon.display()
        )));
    }
    let mut merged = ctx.unified_feats.get(&canon).cloned().unwrap_or_default();
    merged.extend(extra_feats.iter().cloned());
    merged.sort();
    merged.dedup();
    let info = parse_manifest(&canon.join("Cargo.toml"))?;
    let (efeats, externs, bs_out) =
        match prepare_crate_build_and_deps(&canon, &info, false, &merged, ctx) {
            Ok(v) => v,
            Err(e) => {
                ctx.stack.remove(&canon);
                return Err(e);
            }
        };
    let ident = info.lib_ident();
    let entry_rs = info
        .lib_path
        .as_ref()
        .map(|p| canon.join(p))
        .filter(|p| p.exists())
        .or_else(|| crate::fe::rattle::resolve_crate_entry_with_rattle(&canon, "src/lib.rs", "src/lib.rt"))
        .unwrap_or_else(|| canon.join("src/lib.rs"));
    if !entry_rs.exists() {
        ctx.stack.remove(&canon);
        return Err(FrontendError::new(format!(
            "dependency {} missing lib entry {}",
            info.pkg_name,
            entry_rs.display()
        )));
    }
    let entry_rs = crate::fe::rattle::stage_path_if_rattle(&entry_rs)?;
    let meta = feat_hash_tag(&canon, &efeats);
    let (ctype, art_name) = if info.lib_proc_macro {
        (
            "proc-macro",
            format!(
                "{}{ident}-{meta}{}",
                std::env::consts::DLL_PREFIX,
                std::env::consts::DLL_SUFFIX
            ),
        )
    } else {
        ("lib", format!("lib{ident}-{meta}.rlib"))
    };
    let art_path = ctx.deps_dir.join(art_name);
    let mut cmd = base_rustc_cmd(&canon, ctype, &ident, &info.edition, ctx.deps_dir);
    cmd.args([
        "--emit=link",
        "-C",
        &format!("metadata={meta}"),
        "-C",
        &format!("extra-filename=-{meta}"),
    ])
    .arg("--out-dir")
    .arg(ctx.deps_dir);
    apply_pkg_env(&mut cmd, &canon, &info);
    apply_build_script_env(
        &mut cmd,
        &efeats,
        bs_out.as_ref(),
        &externs,
        info.lib_proc_macro,
    );
    let out = cmd
        .arg(&entry_rs)
        .output()
        .map_err(|e| FrontendError::new(format!("spawn rustc dep {}: {e}", info.pkg_name)))?;
    ctx.stack.remove(&canon);
    if !out.status.success() {
        return Err(FrontendError::new(format!(
            "stage3 dep build failed for {}: {}",
            info.pkg_name,
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    ctx.built.insert(canon, art_path.clone());
    Ok(art_path)
}

fn apply_build_script_env(
    cmd: &mut Command,
    enabled_feats: &[String],
    bs_out: Option<&BuildScriptOutput>,
    externs: &[(String, PathBuf)],
    is_proc_macro: bool,
) {
    for feat in enabled_feats {
        cmd.args(["--cfg", &format!("feature=\"{feat}\"")]);
    }
    if is_proc_macro {
        cmd.args(["--extern", "proc_macro"]);
    }
    if let Some(bs) = bs_out {
        cmd.env("OUT_DIR", &bs.out_dir)
            .envs(bs.envs.iter().map(|(k, v)| (k, v)));
        for cfg in &bs.cfgs {
            cmd.args(["--cfg", cfg]);
        }
        for lp in &bs.link_paths {
            cmd.arg("-L").arg(lp);
        }
    }
    for (alias, art) in externs {
        cmd.args(["--extern", &format!("{alias}={}", art.display())]);
    }
}

#[derive(Default)]
struct FeatureSel {
    enabled_deps: BTreeSet<String>,
    dep_extra_feats: BTreeMap<String, BTreeSet<String>>,
    cond_dep_feats: BTreeMap<String, BTreeSet<String>>,
}

fn resolve_features_and_deps(
    crate_dir: &Path,
    info: &ManifestInfo,
    include_default: bool,
    requested_feats: &[String],
    registry_roots: &[PathBuf],
    extra_cfgs: &[String],
) -> Result<(Vec<String>, Vec<(DepSpec, PathBuf, Vec<String>)>), FrontendError> {
    let (mut efeats, mut vis) = (BTreeSet::new(), BTreeSet::new());
    let mut sel = FeatureSel::default();
    let mut queue = requested_feats.to_vec();
    if include_default && info.features.contains_key("default") {
        queue.push("default".to_owned());
    }
    while let Some(raw) = queue.pop() {
        let item = raw.trim();
        if item.is_empty() {
            continue;
        }
        if let Some(alias) = item.strip_prefix("dep:") {
            sel.enabled_deps.insert(alias.to_owned());
        } else if let Some((dep_raw, sub)) = item.split_once('/') {
            if let Some(alias) = dep_raw.strip_suffix('?') {
                sel.cond_dep_feats
                    .entry(alias.to_owned())
                    .or_default()
                    .insert(sub.to_owned());
            } else {
                sel.enabled_deps.insert(dep_raw.to_owned());
                sel.dep_extra_feats
                    .entry(dep_raw.to_owned())
                    .or_default()
                    .insert(sub.to_owned());
            }
        } else if vis.insert(item.to_owned()) {
            if let Some(rhs) = info.features.get(item) {
                efeats.insert(item.to_owned());
                queue.extend(rhs.iter().cloned());
            } else if info.deps.iter().any(|d| d.optional && d.alias == item) {
                sel.enabled_deps.insert(item.to_owned());
            } else {
                efeats.insert(item.to_owned());
            }
        }
    }
    let base: Vec<String> = efeats.into_iter().collect();
    resolve_dep_list(
        crate_dir,
        &info.deps,
        &base,
        &sel,
        info,
        registry_roots,
        extra_cfgs,
    )
}

fn resolve_dep_list(
    crate_dir: &Path,
    deps: &[DepSpec],
    base_feats: &[String],
    sel: &FeatureSel,
    info: &ManifestInfo,
    registry_roots: &[PathBuf],
    extra_cfgs: &[String],
) -> Result<(Vec<String>, Vec<(DepSpec, PathBuf, Vec<String>)>), FrontendError> {
    let mut efeats: BTreeSet<String> = base_feats.iter().cloned().collect();
    let mut resolved = Vec::new();
    for dep in deps {
        if dep
            .target_cfg
            .as_ref()
            .is_some_and(|c| !cfg_matches_host(c, extra_cfgs))
            || (dep.optional && !sel.enabled_deps.contains(&dep.alias))
        {
            continue;
        }
        let Some(dep_dir) = find_dep_dir(crate_dir, dep, registry_roots) else {
            if dep.optional {
                efeats.remove(&dep.alias);
                continue;
            }
            return Err(FrontendError::new(format!(
                "offline dependency `{}` ({}) not found for {}",
                dep.pkg_name, dep.version_req, info.pkg_name
            )));
        };
        let mut cfeats: BTreeSet<String> = dep.features.iter().cloned().collect();
        if dep.default_features {
            cfeats.insert("default".to_owned());
        }
        for map in [&sel.dep_extra_feats, &sel.cond_dep_feats] {
            if let Some(extra) = map.get(&dep.alias) {
                cfeats.extend(extra.iter().cloned());
            }
        }
        if dep.optional
            && (info.features.contains_key(&dep.alias) || sel.enabled_deps.contains(&dep.alias))
        {
            efeats.insert(dep.alias.clone());
        }
        resolved.push((dep.clone(), dep_dir, cfeats.into_iter().collect()));
    }
    Ok((efeats.into_iter().collect(), resolved))
}

fn find_dep_dir(crate_dir: &Path, dep: &DepSpec, registry_roots: &[PathBuf]) -> Option<PathBuf> {
    if let Some(cand) = dep
        .abs_path
        .as_ref()
        .filter(|p| p.join("Cargo.toml").exists())
    {
        return Some(cand.clone());
    }
    if let Some(cand) = dep
        .rel_path
        .as_ref()
        .map(|r| crate_dir.join(r))
        .filter(|p| p.join("Cargo.toml").exists())
    {
        return Some(cand);
    }
    let vendor_roots: Vec<PathBuf> = crate_dir
        .ancestors()
        .take(8)
        .map(|d| d.join("vendor"))
        .filter(|v| v.is_dir())
        .collect();
    if dep.pkg_name.contains("..") || dep.pkg_name.contains('/') || dep.pkg_name.contains('\\') {
        return None;
    }
    let pkg_ident = dep.pkg_name.replace('-', "_");
    for vroot in &vendor_roots {
        for cand in [vroot.join(&dep.pkg_name), vroot.join(&pkg_ident)] {
            if cand.join("Cargo.toml").exists() {
                return Some(cand);
            }
        }
    }
    let (p1, p2) = (format!("{}-", dep.pkg_name), format!("{pkg_ident}-"));
    let mut best: Option<((u64, u64, u64), PathBuf)> = None;
    for entry in vendor_roots
        .iter()
        .chain(registry_roots.iter())
        .filter_map(|r| fs::read_dir(r).ok())
        .flatten()
        .flatten()
    {
        let p = entry.path();
        let Some(name) = p
            .is_dir()
            .then(|| p.file_name().and_then(|s| s.to_str()))
            .flatten()
        else {
            continue;
        };
        let Some(vs) = name.strip_prefix(&p1).or_else(|| name.strip_prefix(&p2)) else {
            continue;
        };
        let Some(ver) =
            parse_semver_tuple(vs).filter(|&v| version_matches_req(v, &dep.version_req))
        else {
            continue;
        };
        if best.as_ref().is_none_or(|(bv, _)| ver > *bv) {
            best = Some((ver, p));
        }
    }
    best.map(|(_, p)| p)
}

fn discover_registry_src_roots() -> Vec<PathBuf> {
    let home = std::env::var_os("CARGO_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cargo")));
    let Some(rd) = home.and_then(|h| fs::read_dir(h.join("registry/src")).ok()) else {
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

fn select_entry_target(
    info: &ManifestInfo,
    crate_dir: &Path,
) -> Option<(&'static str, String, PathBuf)> {
    let ltype = if info.lib_proc_macro {
        "proc-macro"
    } else {
        "lib"
    };
    if let Some(full) = info
        .lib_path
        .as_ref()
        .map(|lp| crate_dir.join(lp))
        .filter(|p| p.exists())
    {
        return Some((ltype, info.lib_ident(), full));
    }
    if let Some(def_lib) =
        crate::fe::rattle::resolve_crate_entry_with_rattle(crate_dir, "src/lib.rs", "src/lib.rt")
    {
        return Some((ltype, info.lib_ident(), def_lib));
    }
    for (bname, bpath) in &info.bins {
        let full = crate_dir.join(bpath);
        if full.exists() {
            return Some(("bin", bname.replace('-', "_"), full));
        }
    }
    crate::fe::rattle::resolve_crate_entry_with_rattle(crate_dir, "src/main.rs", "src/main.rt")
        .map(|def_bin| ("bin", info.crate_ident(), def_bin))
}

fn apply_pkg_env(cmd: &mut Command, crate_dir: &Path, info: &ManifestInfo) {
    cmd.env("CARGO_PKG_NAME", &info.pkg_name)
        .env("CARGO_PKG_VERSION", &info.pkg_version)
        .env("CARGO_MANIFEST_DIR", crate_dir);
    if let Some((maj, min, pat)) = parse_semver_tuple(&info.pkg_version) {
        cmd.envs([
            ("CARGO_PKG_VERSION_MAJOR", maj.to_string()),
            ("CARGO_PKG_VERSION_MINOR", min.to_string()),
            ("CARGO_PKG_VERSION_PATCH", pat.to_string()),
        ]);
    }
}

fn find_crate_mir_file(deps_dir: &Path, crate_ident: &str) -> Result<String, FrontendError> {
    let entries = fs::read_dir(deps_dir)
        .map_err(|e| FrontendError::new(format!("read {}: {e}", deps_dir.display())))?;
    let (prefix, exact) = (format!("{crate_ident}-"), format!("{crate_ident}.mir"));
    let mut best: Option<(SystemTime, PathBuf)> = None;
    for entry in entries.flatten() {
        let p = entry.path();
        let Some(f) = p
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|f| f.ends_with(".mir"))
        else {
            continue;
        };
        if f == exact || f.starts_with(&prefix) {
            let mt = entry
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(SystemTime::UNIX_EPOCH);
            if best.as_ref().is_none_or(|(bt, _)| mt >= *bt) {
                best = Some((mt, p));
            }
        }
    }
    let (_, mir_path) = best.ok_or_else(|| {
        FrontendError::new(format!(
            "no .mir file for `{crate_ident}` in {}",
            deps_dir.display()
        ))
    })?;
    fs::read_to_string(&mir_path)
        .map_err(|e| FrontendError::new(format!("read {}: {e}", mir_path.display())))
}
