//! Offline `Cargo.toml` parser, semver matcher, and `cfg(...)` evaluator.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::fe::FrontendError;
use crate::ir::util::unquote_toml as unquote_toml_str;

#[derive(Clone, Debug)]
pub(super) struct DepSpec {
    pub(super) alias: String,
    pub(super) pkg_name: String,
    pub(super) version_req: String,
    pub(super) rel_path: Option<String>,
    pub(super) abs_path: Option<PathBuf>,
    pub(super) optional: bool,
    pub(super) default_features: bool,
    pub(super) from_workspace: bool,
    pub(super) features: Vec<String>,
    pub(super) target_cfg: Option<String>,
}

impl DepSpec {
    fn blank(alias: &str, target_cfg: Option<String>) -> Self {
        Self {
            alias: alias.to_owned(),
            pkg_name: alias.to_owned(),
            version_req: "*".to_owned(),
            rel_path: None,
            abs_path: None,
            optional: false,
            default_features: true,
            from_workspace: false,
            features: Vec::new(),
            target_cfg,
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct ManifestInfo {
    pub(super) pkg_name: String,
    pub(super) pkg_version: String,
    pub(super) edition: String,
    pub(super) build_script: Option<PathBuf>,
    pub(super) lib_name: Option<String>,
    pub(super) lib_path: Option<PathBuf>,
    pub(super) lib_proc_macro: bool,
    pub(super) bins: Vec<(String, PathBuf)>,
    pub(super) features: BTreeMap<String, Vec<String>>,
    pub(super) deps: Vec<DepSpec>,
    pub(super) build_deps: Vec<DepSpec>,
}

impl ManifestInfo {
    pub(super) fn crate_ident(&self) -> String {
        self.pkg_name.replace('-', "_")
    }
    pub(super) fn lib_ident(&self) -> String {
        self.lib_name
            .as_deref()
            .unwrap_or(&self.pkg_name)
            .replace('-', "_")
    }
}

pub(in super::super) fn find_manifest(path: &Path) -> Option<PathBuf> {
    if path.file_name().and_then(|s| s.to_str()) == Some("Cargo.toml") && path.exists() {
        return Some(path.to_path_buf());
    }
    if path.is_dir() {
        let direct = path.join("Cargo.toml");
        if direct.exists() && manifest_has_package(&direct) {
            return Some(direct);
        }
        if path.file_name().and_then(|s| s.to_str()) == Some("src")
            && let Some(up) = path.parent().map(|p| p.join("Cargo.toml"))
            && up.exists()
            && manifest_has_package(&up)
        {
            return Some(up);
        }
        return None;
    }
    let mut cur = path.parent();
    for _ in 0..3 {
        let dir = cur?;
        let cand = dir.join("Cargo.toml");
        if cand.exists() && manifest_has_package(&cand) {
            return Some(cand);
        }
        cur = dir.parent();
    }
    None
}

pub(super) fn manifest_has_package(manifest: &Path) -> bool {
    fs::read_to_string(manifest).is_ok_and(|t| t.lines().any(|l| l.trim() == "[package]"))
}

#[derive(Clone, Debug)]
enum Section {
    Other,
    Package,
    PackageEdition,
    Lib,
    Bin,
    Features,
    Deps(Option<String>, bool),
    SubDep(String, Option<String>, bool),
}

pub(super) fn parse_manifest(manifest: &Path) -> Result<ManifestInfo, FrontendError> {
    let text = fs::read_to_string(manifest)
        .map_err(|e| FrontendError::new(format!("read {}: {e}", manifest.display())))?;
    let mut pkg_name = String::new();
    let mut pkg_version = "0.0.0".to_owned();
    let mut edition = String::new();
    let (mut ed_ws, mut build_off, mut lib_proc_macro) = (false, false, false);
    let (mut build_exp, mut lib_name, mut lib_path) = (None, None, None);
    let mut bins: Vec<(String, PathBuf)> = Vec::new();
    let mut cur_bin: Option<(Option<String>, Option<PathBuf>)> = None;
    let mut features = BTreeMap::new();
    let mut deps_map: BTreeMap<(String, Option<String>), DepSpec> = BTreeMap::new();
    let mut build_deps_map: BTreeMap<(String, Option<String>), DepSpec> = BTreeMap::new();
    let mut sec = Section::Other;

    for raw in collect_toml_statements(&text) {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') {
            if let Some((Some(n), Some(p))) = cur_bin.take() {
                bins.push((n, p));
            }
            sec = classify_section(line.trim_matches(['[', ']']).trim());
            if matches!(sec, Section::Bin) {
                cur_bin = Some((None, None));
            } else if let Section::SubDep(ref alias, ref tcfg, is_b) = sec {
                let map = if is_b {
                    &mut build_deps_map
                } else {
                    &mut deps_map
                };
                map.entry((alias.clone(), tcfg.clone()))
                    .or_insert_with(|| DepSpec::blank(alias, tcfg.clone()));
            }
            continue;
        }
        let Some((k_raw, v_raw)) = split_toml_kv(line) else {
            continue;
        };
        let (key, val) = (unquote_toml_str(k_raw.trim()), v_raw.trim());
        match &sec {
            Section::Package => match key.as_str() {
                "name" => pkg_name = unquote_toml_str(val),
                "version" => pkg_version = unquote_toml_str(val),
                "edition" => {
                    if let Some(ws) = parse_inline_workspace_flag(val) {
                        ed_ws = ws;
                    } else {
                        edition = unquote_toml_str(val);
                    }
                }
                "edition.workspace" => ed_ws = val == "true",
                "build" if val == "false" => build_off = true,
                "build" if val != "true" => {
                    let s = unquote_toml_str(val);
                    if !s.is_empty() {
                        build_exp = Some(PathBuf::from(s));
                    }
                }
                _ => {}
            },
            Section::PackageEdition => {
                if key == "workspace" {
                    ed_ws = val == "true";
                }
            }
            Section::Lib => match key.as_str() {
                "name" => lib_name = Some(unquote_toml_str(val)),
                "path" => lib_path = Some(PathBuf::from(unquote_toml_str(val))),
                "proc-macro" | "proc_macro" => lib_proc_macro = val == "true",
                _ => {}
            },
            Section::Bin => {
                if let Some((ref mut bn, ref mut bp)) = cur_bin {
                    match key.as_str() {
                        "name" => *bn = Some(unquote_toml_str(val)),
                        "path" => *bp = Some(PathBuf::from(unquote_toml_str(val))),
                        _ => {}
                    }
                }
            }
            Section::Features => {
                features.insert(key, parse_toml_string_array(val));
            }
            Section::Deps(tcfg, is_b) => {
                let mut spec = parse_inline_dep(&key, val, tcfg.clone());
                let map = if *is_b {
                    &mut build_deps_map
                } else {
                    &mut deps_map
                };
                map.insert((key, spec.target_cfg.take().or_else(|| tcfg.clone())), spec);
            }
            Section::SubDep(alias, tcfg, is_b) => {
                let map = if *is_b {
                    &mut build_deps_map
                } else {
                    &mut deps_map
                };
                if let Some(dep) = map.get_mut(&(alias.clone(), tcfg.clone())) {
                    apply_dep_field(dep, &key, val);
                }
            }
            Section::Other => {}
        }
    }
    if let Some((Some(n), Some(p))) = cur_bin.take() {
        bins.push((n, p));
    }
    if pkg_name.is_empty() {
        return Err(FrontendError::new(format!(
            "missing [package] name in {}",
            manifest.display()
        )));
    }
    if edition.is_empty() && ed_ws {
        edition = find_workspace_edition(manifest).unwrap_or_else(|| "2021".to_owned());
    }
    if edition.is_empty() {
        edition = "2015".to_owned();
    }
    let crate_dir = manifest.parent().unwrap_or(manifest);
    if lib_path.is_none() {
        if crate_dir.join("src/lib.rs").exists() {
            lib_path = Some(PathBuf::from("src/lib.rs"));
        } else if crate_dir.join("src/lib.rt").exists() {
            lib_path = Some(PathBuf::from("src/lib.rt"));
        }
    }
    let bs_cand = build_exp.unwrap_or_else(|| PathBuf::from("build.rs"));
    let build_script = (!build_off && crate_dir.join(&bs_cand).exists()).then_some(bs_cand);
    let fix_tcfg = |(k, tcfg): ((String, Option<String>), DepSpec)| -> DepSpec {
        let mut d = tcfg;
        if d.target_cfg.is_none() {
            d.target_cfg = k.1;
        }
        d
    };
    let mut deps: Vec<DepSpec> = deps_map.into_iter().map(fix_tcfg).collect();
    let mut build_deps: Vec<DepSpec> = build_deps_map.into_iter().map(fix_tcfg).collect();
    expand_workspace_deps(manifest, &mut deps, &mut build_deps);
    Ok(ManifestInfo {
        pkg_name,
        pkg_version,
        edition,
        build_script,
        lib_name,
        lib_path,
        lib_proc_macro,
        bins,
        features,
        deps,
        build_deps,
    })
}

fn expand_workspace_deps(manifest: &Path, deps: &mut [DepSpec], build_deps: &mut [DepSpec]) {
    if !deps
        .iter()
        .chain(build_deps.iter())
        .any(|d| d.from_workspace)
    {
        return;
    }
    let Some((ws_root, ws_deps)) = find_workspace_deps(manifest) else {
        return;
    };
    for dep in deps.iter_mut().chain(build_deps.iter_mut()) {
        if !dep.from_workspace {
            continue;
        }
        let Some(ws) = ws_deps
            .get(&dep.alias)
            .or_else(|| ws_deps.get(&dep.pkg_name))
        else {
            continue;
        };
        if ws.pkg_name != ws.alias {
            dep.pkg_name = ws.pkg_name.clone();
        }
        if dep.version_req == "*" && ws.version_req != "*" {
            dep.version_req = ws.version_req.clone();
        }
        if let Some(ref rel) = ws.rel_path {
            dep.abs_path = Some(ws_root.join(rel));
        }
        for feat in &ws.features {
            if !dep.features.contains(feat) {
                dep.features.push(feat.clone());
            }
        }
        if !ws.default_features {
            dep.default_features = false;
        }
        dep.from_workspace = false;
    }
}

fn find_workspace_deps(manifest: &Path) -> Option<(PathBuf, BTreeMap<String, DepSpec>)> {
    let mut cur = manifest.parent().and_then(Path::parent);
    for _ in 0..8 {
        let dir = cur?;
        let cand = dir.join("Cargo.toml");
        if let Ok(text) = fs::read_to_string(&cand) {
            let map = parse_workspace_deps_table(&text);
            if !map.is_empty() {
                return Some((dir.to_path_buf(), map));
            }
        }
        cur = dir.parent();
    }
    None
}

fn parse_workspace_deps_table(text: &str) -> BTreeMap<String, DepSpec> {
    let mut out = BTreeMap::new();
    let mut active_sub: Option<String> = None;
    let mut in_ws_deps = false;
    for raw in collect_toml_statements(text) {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') {
            let hdr = line.trim_matches(['[', ']']).trim();
            in_ws_deps = hdr == "workspace.dependencies";
            let parts = classify_section_parts(hdr);
            active_sub =
                (parts.len() == 3 && parts[0] == "workspace" && parts[1] == "dependencies")
                    .then(|| parts[2].clone());
            if let Some(ref alias) = active_sub {
                out.entry(alias.clone())
                    .or_insert_with(|| DepSpec::blank(alias, None));
            }
            continue;
        }
        let Some((k_raw, v_raw)) = split_toml_kv(line) else {
            continue;
        };
        let (key, val) = (unquote_toml_str(k_raw.trim()), v_raw.trim());
        if in_ws_deps {
            out.insert(key.clone(), parse_inline_dep(&key, val, None));
        } else if let Some(ref alias) = active_sub
            && let Some(dep) = out.get_mut(alias)
        {
            apply_dep_field(dep, &key, val);
        }
    }
    out
}

pub(in crate::fe::mir_bridge) fn parse_crate_edition_or(
    manifest: &Path,
    default_edition: &str,
) -> String {
    parse_manifest(manifest).map_or_else(|_| default_edition.to_owned(), |info| info.edition)
}

pub(in super::super) fn parse_crate_edition(manifest: &Path) -> String {
    parse_crate_edition_or(manifest, "2021")
}

fn parse_inline_workspace_flag(val: &str) -> Option<bool> {
    let inner = val.trim().strip_prefix('{')?.strip_suffix('}')?;
    for item in split_comma_aware(inner) {
        if let Some((k, v)) = split_toml_kv(&item)
            && unquote_toml_str(k.trim()) == "workspace"
        {
            return Some(v.trim() == "true");
        }
    }
    None
}

fn find_workspace_edition(manifest: &Path) -> Option<String> {
    let mut cur = manifest.parent().and_then(Path::parent);
    for _ in 0..5 {
        let dir = cur?;
        if let Ok(text) = fs::read_to_string(dir.join("Cargo.toml")) {
            let mut in_ws = false;
            for raw in text.lines() {
                let stripped = strip_toml_comment(raw);
                let t = stripped.trim();
                if t.starts_with('[') {
                    in_ws = t == "[workspace.package]";
                } else if in_ws
                    && let Some((k, r)) = split_toml_kv(t)
                    && unquote_toml_str(k.trim()) == "edition"
                {
                    let ed = unquote_toml_str(r.trim());
                    if !ed.is_empty() {
                        return Some(ed);
                    }
                }
            }
        }
        cur = dir.parent();
    }
    None
}

fn classify_section_parts(header: &str) -> Vec<String> {
    let (mut parts, mut cur, mut quote) = (Vec::new(), String::new(), None);
    for ch in header.chars() {
        match quote {
            Some(q) if ch == q => quote = None,
            Some(_) => cur.push(ch),
            None if ch == '"' || ch == '\'' => quote = Some(ch),
            None if ch == '.' => {
                if !cur.trim().is_empty() {
                    parts.push(cur.trim().to_owned());
                }
                cur.clear();
            }
            None => cur.push(ch),
        }
    }
    if !cur.trim().is_empty() {
        parts.push(cur.trim().to_owned());
    }
    parts
}

fn classify_section(header: &str) -> Section {
    let is_b = |s: &str| matches!(s, "build-dependencies" | "build_dependencies");
    match header {
        "package" => return Section::Package,
        "package.edition" => return Section::PackageEdition,
        "lib" => return Section::Lib,
        "bin" => return Section::Bin,
        "features" => return Section::Features,
        "dependencies" => return Section::Deps(None, false),
        s if is_b(s) => return Section::Deps(None, true),
        _ => {}
    }
    let p = classify_section_parts(header);
    if p.len() == 2 && (p[0] == "dependencies" || is_b(&p[0])) {
        return Section::SubDep(p[1].clone(), None, is_b(&p[0]));
    }
    if p.len() >= 3 && p[0] == "target" && (p[2] == "dependencies" || is_b(&p[2])) {
        let (tcfg, b) = (Some(p[1].clone()), is_b(&p[2]));
        return match p.len() {
            3 => Section::Deps(tcfg, b),
            4 => Section::SubDep(p[3].clone(), tcfg, b),
            _ => Section::Other,
        };
    }
    Section::Other
}

fn collect_toml_statements(text: &str) -> Vec<String> {
    let (mut out, mut cur, mut brk, mut brc) = (Vec::new(), String::new(), 0usize, 0usize);
    for raw_line in text.lines() {
        let trimmed = strip_toml_comment(raw_line);
        let trimmed = trimmed.trim();
        if trimmed.is_empty() && brk == 0 && brc == 0 {
            continue;
        }
        let (mut quote, mut esc) = (None, false);
        for ch in trimmed.chars() {
            if esc {
                esc = false;
                continue;
            }
            match quote {
                Some('"') if ch == '\\' => esc = true,
                Some(q) if ch == q => quote = None,
                Some(_) => {}
                None if ch == '"' || ch == '\'' => quote = Some(ch),
                None if ch == '[' => brk += 1,
                None if ch == ']' => brk = brk.saturating_sub(1),
                None if ch == '{' => brc += 1,
                None if ch == '}' => brc = brc.saturating_sub(1),
                None => {}
            }
        }
        if !cur.is_empty() {
            cur.push(' ');
        }
        cur.push_str(trimmed);
        if brk == 0 && brc == 0 {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn strip_toml_comment(line: &str) -> String {
    let (mut out, mut quote, mut esc) = (String::with_capacity(line.len()), None, false);
    for ch in line.chars() {
        if esc {
            out.push(ch);
            esc = false;
            continue;
        }
        match quote {
            Some('"') if ch == '\\' => {
                out.push(ch);
                esc = true;
            }
            Some(q) if ch == q => {
                out.push(ch);
                quote = None;
            }
            Some(_) => out.push(ch),
            None if ch == '"' || ch == '\'' => {
                out.push(ch);
                quote = Some(ch);
            }
            None if ch == '#' => break,
            None => out.push(ch),
        }
    }
    out
}

fn split_toml_kv(line: &str) -> Option<(&str, &str)> {
    let (mut quote, mut esc) = (None, false);
    for (idx, ch) in line.char_indices() {
        if esc {
            esc = false;
            continue;
        }
        match quote {
            Some('"') if ch == '\\' => esc = true,
            Some(q) if ch == q => quote = None,
            Some(_) => {}
            None if ch == '"' || ch == '\'' => quote = Some(ch),
            None if ch == '=' => return Some((&line[..idx], &line[idx + 1..])),
            None => {}
        }
    }
    None
}

fn parse_toml_string_array(val: &str) -> Vec<String> {
    let t = val.trim();
    let inner = t
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(t);
    split_comma_aware(inner)
        .into_iter()
        .map(|s| unquote_toml_str(&s))
        .filter(|s| !s.is_empty())
        .collect()
}

pub(super) fn split_comma_aware(s: &str) -> Vec<String> {
    let (mut out, mut cur, mut quote, mut depth, mut esc) =
        (Vec::new(), String::new(), None, 0usize, false);
    for ch in s.chars() {
        if esc {
            cur.push(ch);
            esc = false;
            continue;
        }
        match quote {
            Some('"') if ch == '\\' => {
                cur.push(ch);
                esc = true;
            }
            Some(q) if ch == q => {
                cur.push(ch);
                quote = None;
            }
            Some(_) => cur.push(ch),
            None if ch == '"' || ch == '\'' => {
                cur.push(ch);
                quote = Some(ch);
            }
            None if matches!(ch, '[' | '{' | '(') => {
                depth += 1;
                cur.push(ch);
            }
            None if matches!(ch, ']' | '}' | ')') => {
                depth = depth.saturating_sub(1);
                cur.push(ch);
            }
            None if ch == ',' && depth == 0 => {
                if !cur.trim().is_empty() {
                    out.push(cur.trim().to_owned());
                }
                cur.clear();
            }
            None => cur.push(ch),
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_owned());
    }
    out
}

fn parse_inline_dep(alias: &str, val: &str, target_cfg: Option<String>) -> DepSpec {
    let mut dep = DepSpec::blank(alias, target_cfg);
    let t = val.trim();
    if let Some(inner) = t.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
        for item in split_comma_aware(inner) {
            if let Some((k, v)) = split_toml_kv(&item) {
                apply_dep_field(&mut dep, &unquote_toml_str(k.trim()), v.trim());
            }
        }
    } else {
        dep.version_req = unquote_toml_str(t);
    }
    dep
}

fn apply_dep_field(dep: &mut DepSpec, key: &str, val: &str) {
    match key {
        "package" => dep.pkg_name = unquote_toml_str(val),
        "version" => dep.version_req = unquote_toml_str(val),
        "path" => dep.rel_path = Some(unquote_toml_str(val)),
        "optional" => dep.optional = val == "true",
        "workspace" => dep.from_workspace = val == "true",
        "default-features" | "default_features" => dep.default_features = val == "true",
        "features" => dep.features = parse_toml_string_array(val),
        _ => {}
    }
}

pub(super) fn cfg_matches_host(raw: &str, extra_cfgs: &[String]) -> bool {
    let expr = raw.trim();
    let inner = expr
        .strip_prefix("cfg(")
        .and_then(|s| s.strip_suffix(')'))
        .map(str::trim)
        .unwrap_or(expr);
    eval_cfg_expr(inner, extra_cfgs)
}

fn eval_cfg_expr(expr: &str, extra_cfgs: &[String]) -> bool {
    let t = expr.trim();
    if let Some(s) = t.strip_prefix("not(").and_then(|s| s.strip_suffix(')')) {
        return !eval_cfg_expr(s, extra_cfgs);
    }
    if let Some(s) = t.strip_prefix("all(").and_then(|s| s.strip_suffix(')')) {
        return split_comma_aware(s)
            .iter()
            .all(|p| eval_cfg_expr(p, extra_cfgs));
    }
    if let Some(s) = t.strip_prefix("any(").and_then(|s| s.strip_suffix(')')) {
        return split_comma_aware(s)
            .iter()
            .any(|p| eval_cfg_expr(p, extra_cfgs));
    }
    if let Some((k, v)) = t.split_once('=') {
        let (key, val) = (k.trim(), unquote_toml_str(v.trim()));
        let host = match (key, val.as_str()) {
            ("target_os", "linux") => cfg!(target_os = "linux"),
            ("target_os", "windows") => cfg!(target_os = "windows"),
            ("target_os", "macos") => cfg!(target_os = "macos"),
            ("target_family", "unix") => cfg!(unix),
            ("target_family", "windows") => cfg!(windows),
            ("target_arch", "x86_64") => cfg!(target_arch = "x86_64"),
            ("target_arch", "aarch64") => cfg!(target_arch = "aarch64"),
            ("target_pointer_width", "64") => cfg!(target_pointer_width = "64"),
            ("target_pointer_width", "32") => cfg!(target_pointer_width = "32"),
            ("target_endian", "little") => cfg!(target_endian = "little"),
            ("target_endian", "big") => cfg!(target_endian = "big"),
            ("target_env", "gnu") => cfg!(target_env = "gnu"),
            ("target_env", "musl") => cfg!(target_env = "musl"),
            ("target_env", "msvc") => cfg!(target_env = "msvc"),
            _ => false,
        };
        return host
            || extra_cfgs.iter().any(|c| {
                c.split_once('=')
                    .is_some_and(|(ck, cv)| ck.trim() == key && unquote_toml_str(cv.trim()) == val)
            });
    }
    match t {
        "unix" => cfg!(unix),
        "windows" => cfg!(windows),
        _ => extra_cfgs.iter().any(|c| c.trim() == t),
    }
}

pub(super) fn parse_semver_tuple(raw: &str) -> Option<(u64, u64, u64)> {
    let mut p = raw
        .split(['+', '-'])
        .next()
        .unwrap_or(raw)
        .trim()
        .split('.');
    Some((
        p.next()?.parse().ok()?,
        p.next().unwrap_or("0").parse().ok()?,
        p.next().unwrap_or("0").parse().ok()?,
    ))
}

pub(super) fn version_matches_req(ver: (u64, u64, u64), req_raw: &str) -> bool {
    let req = req_raw.trim();
    if req.is_empty() || req == "*" {
        return true;
    }
    for clause in req
        .split(',')
        .map(str::trim)
        .filter(|c| !c.is_empty() && *c != "*")
    {
        if let Some(r) = clause.strip_prefix(">=") {
            let Some(rv) = parse_semver_tuple(r) else {
                return false;
            };
            if ver < rv {
                return false;
            }
        } else if let Some(r) = clause.strip_prefix('<') {
            let Some(rv) = parse_semver_tuple(r.strip_prefix('=').unwrap_or(r)) else {
                return false;
            };
            if ver > rv {
                return false;
            }
        } else {
            let bare = clause.trim_start_matches(['^', '~', '=']);
            let dots = bare.bytes().filter(|&b| b == b'.').count();
            let Some(rv) = parse_semver_tuple(bare) else {
                return false;
            };
            let ok = match (dots == 0, rv.0 > 0, rv.1 > 0) {
                (true, _, _) => ver.0 == rv.0,
                (false, true, _) => ver.0 == rv.0 && ver >= rv,
                (false, false, true) => ver.0 == 0 && ver.1 == rv.1 && ver >= rv,
                _ => ver == rv,
            };
            if !ok {
                return false;
            }
        }
    }
    true
}
