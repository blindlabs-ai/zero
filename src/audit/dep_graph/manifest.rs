//! Pure-Rust `Cargo.toml` and `Cargo.lock` parsers plus deterministic
//! Markdown and JSON formatters for `DepGraphReport`.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::audit::catalyze::report::{json_escape, md_cell};

use super::{CargoDepSpec, CargoManifest, DepGraphReport, LockPackage};

fn strip_toml_comment(line: &str) -> &str {
    let mut in_dq = false;
    let mut in_sq = false;
    let mut esc = false;
    for (idx, ch) in line.char_indices() {
        if esc {
            esc = false;
            continue;
        }
        if in_dq {
            if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_dq = false;
            }
        } else if in_sq {
            if ch == '\'' {
                in_sq = false;
            }
        } else {
            match ch {
                '"' => in_dq = true,
                '\'' => in_sq = true,
                '#' => return &line[..idx],
                _ => {}
            }
        }
    }
    line
}

use crate::ir::util::unquote_toml;

fn parse_toml_string_list(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut esc = false;
    for ch in raw.chars() {
        if esc {
            cur.push(ch);
            esc = false;
            continue;
        }
        if let Some(q) = quote {
            if ch == '\\' && q == '"' {
                esc = true;
            } else if ch == q {
                out.push(cur.clone());
                cur.clear();
                quote = None;
            } else {
                cur.push(ch);
            }
        } else if ch == '"' || ch == '\'' {
            quote = Some(ch);
        }
    }
    out
}

fn split_inline_table_pairs(body: &str) -> Vec<(&str, &str)> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut in_q: Option<char> = None;
    let mut depth = 0usize;
    let bytes = body.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        if let Some(q) = in_q {
            if b as char == q && (idx == 0 || bytes[idx - 1] != b'\\') {
                in_q = None;
            }
            continue;
        }
        match b {
            b'"' | b'\'' => in_q = Some(b as char),
            b'{' | b'[' => depth += 1,
            b'}' | b']' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                if let Some((k, v)) = body[start..idx].split_once('=') {
                    out.push((k.trim(), v.trim()));
                }
                start = idx + 1;
            }
            _ => {}
        }
    }
    if start < body.len() {
        if let Some((k, v)) = body[start..].split_once('=') {
            out.push((k.trim(), v.trim()));
        }
    }
    out
}

fn split_dotted_key(raw_key: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut in_q: Option<char> = None;
    let mut esc = false;
    for ch in raw_key.chars() {
        if esc {
            cur.push(ch);
            esc = false;
            continue;
        }
        if let Some(q) = in_q {
            if ch == '\\' && q == '"' {
                esc = true;
            } else if ch == q {
                in_q = None;
            } else {
                cur.push(ch);
            }
            continue;
        }
        match ch {
            '"' | '\'' => in_q = Some(ch),
            '.' => {
                parts.push(cur.trim().to_owned());
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    parts.push(cur.trim().to_owned());
    parts
}

fn is_dotted_pair(raw_key: &str, lhs: &str, rhs: &str) -> bool {
    let parts = split_dotted_key(raw_key);
    parts.len() == 2 && parts[0] == lhs && parts[1] == rhs
}

pub(super) fn effective_package_version<'a>(
    manifest: &'a CargoManifest,
    workspace_version: Option<&'a str>,
) -> Option<&'a str> {
    if let Some(v) = manifest.package_version.as_deref() {
        Some(v)
    } else if manifest.package_version_workspace {
        workspace_version.or(manifest.workspace_version.as_deref())
    } else {
        None
    }
}

/// Resolves a crate's effective package version, inheriting `[workspace.package].version`
/// when `version.workspace = true` (or `version = { workspace = true }`), and falling
/// back to `"0.0.0"` only when no explicit or inherited version is available.
#[must_use]
pub fn resolve_package_version(
    manifest: &CargoManifest,
    workspace_version: Option<&str>,
) -> String {
    effective_package_version(manifest, workspace_version)
        .map_or_else(|| "0.0.0".to_owned(), str::to_owned)
}

/// Parses `[package]`, `[workspace]`, `[workspace.package]`, `[dependencies]`, and `[features]` from `Cargo.toml`.
#[must_use]
pub fn parse_cargo_toml(raw: &str) -> CargoManifest {
    let mut out = CargoManifest::default();
    let mut section = String::new();
    let lines: Vec<&str> = raw.lines().collect();
    let mut idx = 0usize;
    while idx < lines.len() {
        let cleaned = strip_toml_comment(lines[idx]).trim();
        if cleaned.is_empty() {
            idx += 1;
            continue;
        }
        if cleaned.starts_with("[[") && cleaned.ends_with("]]") {
            section = format!("[[{}]]", cleaned[2..cleaned.len() - 2].trim());
            idx += 1;
            continue;
        }
        if cleaned.starts_with('[') && cleaned.ends_with(']') {
            section = cleaned[1..cleaned.len() - 1].trim().to_owned();
            idx += 1;
            continue;
        }
        let Some((k, v_head)) = cleaned.split_once('=') else {
            idx += 1;
            continue;
        };
        let key = unquote_toml(k);
        let raw_v_head = lines[idx]
            .split_once('=')
            .map(|(_, rhs)| rhs.trim_start())
            .unwrap_or("");
        if let Some(delim) = if raw_v_head.starts_with("\"\"\"") {
            Some("\"\"\"")
        } else if raw_v_head.starts_with("'''") {
            Some("'''")
        } else {
            None
        } {
            let after_open = &raw_v_head[3..];
            if !after_open.contains(delim) {
                idx += 1;
                while idx < lines.len() && !lines[idx].contains(delim) {
                    idx += 1;
                }
            }
            idx += 1;
            continue;
        }
        let mut val = v_head.trim().to_owned();
        let balance = |s: &str| -> (isize, isize) {
            let mut br = 0isize;
            let mut bc = 0isize;
            let mut q: Option<char> = None;
            for ch in s.chars() {
                if let Some(qc) = q {
                    if ch == qc {
                        q = None;
                    }
                    continue;
                }
                match ch {
                    '"' | '\'' => q = Some(ch),
                    '[' => br += 1,
                    ']' => br -= 1,
                    '{' => bc += 1,
                    '}' => bc -= 1,
                    _ => {}
                }
            }
            (br, bc)
        };
        loop {
            let (br, bc) = balance(&val);
            if br <= 0 && bc <= 0 {
                break;
            }
            idx += 1;
            if idx >= lines.len() {
                break;
            }
            val.push(' ');
            val.push_str(strip_toml_comment(lines[idx]).trim());
        }

        match section.as_str() {
            "package" => {
                if key == "name" {
                    out.package_name = Some(unquote_toml(&val));
                } else if key == "version" {
                    let vt = val.trim();
                    if vt.starts_with('{') && vt.ends_with('}') {
                        for (pk, pv) in split_inline_table_pairs(&vt[1..vt.len() - 1]) {
                            if unquote_toml(pk) == "workspace" && pv.trim() == "true" {
                                out.package_version = None;
                                out.package_version_workspace = true;
                            }
                        }
                    } else {
                        out.package_version = Some(unquote_toml(&val));
                        out.package_version_workspace = false;
                    }
                } else if is_dotted_pair(k.trim(), "version", "workspace") && val.trim() == "true" {
                    out.package_version = None;
                    out.package_version_workspace = true;
                }
            }
            _ if is_dotted_pair(&section, "package", "version") => {
                if key == "workspace" && val.trim() == "true" {
                    out.package_version = None;
                    out.package_version_workspace = true;
                }
            }
            _ if is_dotted_pair(&section, "workspace", "package") => {
                if key == "version" {
                    out.workspace_version = Some(unquote_toml(&val));
                }
            }
            "workspace" => {
                if key == "members" {
                    out.workspace_members = parse_toml_string_list(&val);
                } else if key == "exclude" {
                    out.workspace_exclude = parse_toml_string_list(&val);
                } else if key == "default-members" {
                    out.workspace_default_members = parse_toml_string_list(&val);
                } else if is_dotted_pair(k.trim(), "package", "version") {
                    out.workspace_version = Some(unquote_toml(&val));
                }
            }
            "lib" if key == "name" => {
                out.lib_name = Some(unquote_toml(&val));
            }
            "features" => {
                out.features.insert(key, parse_toml_string_list(&val));
            }
            "lints" if key == "workspace" && val.trim() == "true" => {
                out.lints_workspace = true;
            }
            "workspace.lints.rust" => {
                let lvl = extract_lint_level(&val);
                if !lvl.is_empty() {
                    out.workspace_rust_lints.insert(key, lvl);
                }
            }
            _ => {
                if let Some((kind, target_cfg, sub_dep)) = classify_dep_section(&section) {
                    apply_dep_entry(&mut out, kind, target_cfg, sub_dep.as_deref(), k.trim(), &val);
                }
            }
        }
        idx += 1;
    }
    let _ = BTreeMap::<String, String>::new();
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DepSecKind {
    Normal,
    Dev,
    Build,
    Workspace,
}

fn extract_lint_level(raw: &str) -> String {
    let vt = raw.trim();
    if vt.starts_with('{') && vt.ends_with('}') {
        for (pk, pv) in split_inline_table_pairs(&vt[1..vt.len() - 1]) {
            if unquote_toml(pk) == "level" {
                return unquote_toml(pv);
            }
        }
        return String::new();
    }
    unquote_toml(vt)
}

fn classify_dep_section(section: &str) -> Option<(DepSecKind, Option<String>, Option<String>)> {
    let (target_cfg, rest) = if let Some(after) = section.strip_prefix("target.") {
        let parts = split_dotted_key(after);
        if parts.len() < 2 {
            return None;
        }
        let cfg = unquote_toml(&parts[0]);
        let tail = parts[1..].join(".");
        (Some(cfg), tail)
    } else {
        (None, section.to_owned())
    };
    let (kind, sub) = if rest == "dependencies" {
        (DepSecKind::Normal, None)
    } else if let Some(d) = rest.strip_prefix("dependencies.") {
        (DepSecKind::Normal, Some(unquote_toml(d)))
    } else if rest == "dev-dependencies" {
        (DepSecKind::Dev, None)
    } else if let Some(d) = rest.strip_prefix("dev-dependencies.") {
        (DepSecKind::Dev, Some(unquote_toml(d)))
    } else if rest == "build-dependencies" {
        (DepSecKind::Build, None)
    } else if let Some(d) = rest.strip_prefix("build-dependencies.") {
        (DepSecKind::Build, Some(unquote_toml(d)))
    } else if target_cfg.is_none() && rest == "workspace.dependencies" {
        (DepSecKind::Workspace, None)
    } else if target_cfg.is_none()
        && let Some(d) = rest.strip_prefix("workspace.dependencies.")
    {
        (DepSecKind::Workspace, Some(unquote_toml(d)))
    } else {
        return None;
    };
    Some((kind, target_cfg, sub))
}

fn apply_dep_kv(spec: &mut CargoDepSpec, k: &str, v: &str) {
    match k {
        "package" => spec.package = Some(unquote_toml(v)),
        "path" => spec.path = Some(unquote_toml(v)),
        "optional" => spec.optional = v.trim() == "true",
        "default-features" | "default_features" => spec.default_features = v.trim() != "false",
        "features" => spec.features = parse_toml_string_list(v),
        "workspace" => spec.workspace = v.trim() == "true",
        _ => {}
    }
}

fn apply_dep_inline(spec: &mut CargoDepSpec, val: &str) {
    let vt = val.trim();
    if vt.starts_with('{') && vt.ends_with('}') {
        for (pk, pv) in split_inline_table_pairs(&vt[1..vt.len() - 1]) {
            let clean_k = unquote_toml(pk);
            apply_dep_kv(spec, &clean_k, pv);
        }
    }
}

fn apply_dep_entry(
    out: &mut CargoManifest,
    kind: DepSecKind,
    target_cfg: Option<String>,
    sub_dep: Option<&str>,
    raw_key: &str,
    val: &str,
) {
    // Support TOML dotted dependency keys inside `[dependencies]`, `[dev-dependencies]`,
    // `[build-dependencies]`, `[workspace.dependencies]`, and `[target.'...'.*]`, e.g.
    // `ordered-float.workspace = true` or `foo.features = ["a"]`.
    let dotted_owned: Option<(String, String)> = if sub_dep.is_none() {
        let parts = split_dotted_key(raw_key);
        if parts.len() == 2 && !parts[0].is_empty() && !parts[1].is_empty() {
            Some((parts[0].clone(), parts[1].clone()))
        } else {
            None
        }
    } else {
        None
    };
    let eff_sub: Option<&str> = sub_dep.or_else(|| dotted_owned.as_ref().map(|(d, _)| d.as_str()));
    let key_owned = match &dotted_owned {
        Some((_, field)) => field.clone(),
        None => unquote_toml(raw_key),
    };
    let key = key_owned.as_str();

    if kind == DepSecKind::Workspace {
        if let Some(dn) = eff_sub {
            let entry = out
                .workspace_deps
                .entry(dn.to_owned())
                .or_insert_with(|| CargoDepSpec::new(dn.to_owned()));
            apply_dep_kv(entry, key, val);
        } else {
            let entry = out
                .workspace_deps
                .entry(key.to_owned())
                .or_insert_with(|| CargoDepSpec::new(key.to_owned()));
            apply_dep_inline(entry, val);
        }
        return;
    }
    let list = match kind {
        DepSecKind::Normal => &mut out.deps,
        DepSecKind::Dev => &mut out.dev_deps,
        DepSecKind::Build => &mut out.build_deps,
        DepSecKind::Workspace => unreachable!(),
    };
    if let Some(dn) = eff_sub {
        let entry = if let Some(pos) = list
            .iter()
            .position(|d| d.name == dn && d.target_cfg == target_cfg)
        {
            &mut list[pos]
        } else {
            let mut spec = CargoDepSpec::new(dn.to_owned());
            spec.target_cfg = target_cfg;
            list.push(spec);
            let last = list.len() - 1;
            &mut list[last]
        };
        apply_dep_kv(entry, key, val);
    } else {
        let entry = if let Some(pos) = list
            .iter()
            .position(|d| d.name == key && d.target_cfg == target_cfg)
        {
            &mut list[pos]
        } else {
            let mut spec = CargoDepSpec::new(key.to_owned());
            spec.target_cfg = target_cfg;
            list.push(spec);
            let last = list.len() - 1;
            &mut list[last]
        };
        apply_dep_inline(entry, val);
    }
}

/// Parses `[[package]]` records from a `Cargo.lock` file.
#[must_use]
pub fn parse_cargo_lock(raw: &str) -> Vec<LockPackage> {
    let mut pkgs = Vec::new();
    let mut cur: Option<LockPackage> = None;
    let lines: Vec<&str> = raw.lines().collect();
    let mut idx = 0usize;
    while idx < lines.len() {
        let cleaned = strip_toml_comment(lines[idx]).trim();
        if cleaned.is_empty() {
            idx += 1;
            continue;
        }
        if cleaned == "[[package]]" {
            if let Some(p) = cur.take() {
                pkgs.push(p);
            }
            cur = Some(LockPackage::default());
            idx += 1;
            continue;
        }
        if cleaned.starts_with('[') {
            if let Some(p) = cur.take() {
                pkgs.push(p);
            }
            idx += 1;
            continue;
        }
        if let Some(pkg) = cur.as_mut() {
            if let Some((k, v_head)) = cleaned.split_once('=') {
                let key = k.trim();
                let mut val = v_head.trim().to_owned();
                if val.starts_with('[') && !val.ends_with(']') {
                    while idx + 1 < lines.len() {
                        idx += 1;
                        let nxt = strip_toml_comment(lines[idx]).trim();
                        val.push(' ');
                        val.push_str(nxt);
                        if nxt.ends_with(']') {
                            break;
                        }
                    }
                }
                match key {
                    "name" => pkg.name = unquote_toml(&val),
                    "version" => pkg.version = unquote_toml(&val),
                    "source" => pkg.source = Some(unquote_toml(&val)),
                    "checksum" => pkg.checksum = Some(unquote_toml(&val)),
                    "dependencies" => pkg.dependencies = parse_toml_string_list(&val),
                    _ => {}
                }
            }
        }
        idx += 1;
    }
    if let Some(p) = cur.take() {
        pkgs.push(p);
    }
    pkgs
}

impl DepGraphReport {
    /// Deterministic Markdown report with zero blank table cells.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "# Dependency DAG Audit (`zero-audit --deps`)");
        let _ = writeln!(s);
        let _ = writeln!(s, "| Metric | Value |");
        let _ = writeln!(s, "| --- | --- |");
        let _ = writeln!(s, "| Target | `{}` |", md_cell(&self.root_target));
        let _ = writeln!(s, "| Crates | {} |", self.total_crates);
        let _ = writeln!(s, "| Verified Tarballs | {} |", self.verified_tarballs);
        let _ = writeln!(s, "| Tampered Tarballs | {} |", self.tampered_tarballs);
        let _ = writeln!(s, "| Uncached Crates | {} |", self.uncached_crates);
        let _ = writeln!(s, "| TCB Compiled Fns | {} |", self.total_tcb_compiled_fns);
        let _ = writeln!(
            s,
            "| Static Prover Fns | {} |",
            self.total_static_prover_fns
        );
        let _ = writeln!(s, "| Async Mealy Fns | {} |", self.total_async_mealy_fns);
        let _ = writeln!(s, "| Host Shell Fns | {} |", self.total_host_shell_fns);
        let _ = writeln!(s, "| Proven Fns | {} |", self.total_proven_fns);
        let _ = writeln!(s, "| Censored Fns | {} |", self.total_censored_fns);
        let _ = writeln!(s, "| Spills | {} |", self.total_spills);
        let _ = writeln!(
            s,
            "| Overall M_obs (permille) | {} |",
            self.overall_m_obs_permille
        );
        let _ = writeln!(s);
        let _ = writeln!(
            s,
            "| # | Crate | Version | Origin | SHA-256 | Status | Proven | Censored | M_obs |"
        );
        let _ = writeln!(s, "| --- | --- | --- | --- | --- | --- | --- | --- | --- |");
        for r in &self.rows {
            let _ = writeln!(
                s,
                "| {} | `{}` | `{}` | `{}` | `{}` | `{}` | {} | {} | {} |",
                r.topo_index + 1,
                md_cell(&r.name),
                md_cell(&r.version),
                r.origin.as_str(),
                r.sha256_status.as_str(),
                r.status.as_str(),
                r.proven_fns,
                r.censored_fns,
                r.m_obs_permille
            );
        }
        s
    }

    /// Deterministic JSON report.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut s = String::new();
        let _ = write!(
            s,
            "{{\"root_target\":{},\"total_crates\":{},\"verified_tarballs\":{},\"tampered_tarballs\":{},\"uncached_crates\":{},\"total_tcb_compiled_fns\":{},\"total_static_prover_fns\":{},\"total_async_mealy_fns\":{},\"total_host_shell_fns\":{},\"total_proven_fns\":{},\"total_censored_fns\":{},\"total_safety_errors\":{},\"total_spills\":{},\"overall_m_obs_permille\":{},\"elapsed_us\":{},\"rows\":[",
            json_escape(&self.root_target),
            self.total_crates,
            self.verified_tarballs,
            self.tampered_tarballs,
            self.uncached_crates,
            self.total_tcb_compiled_fns,
            self.total_static_prover_fns,
            self.total_async_mealy_fns,
            self.total_host_shell_fns,
            self.total_proven_fns,
            self.total_censored_fns,
            self.total_safety_errors,
            self.total_spills,
            self.overall_m_obs_permille,
            self.elapsed_us
        );
        for (idx, r) in self.rows.iter().enumerate() {
            if idx > 0 {
                s.push(',');
            }
            let _ = write!(
                s,
                "{{\"topo_index\":{},\"id\":{},\"name\":{},\"version\":{},\"origin\":{},\"sha256_status\":{},\"status\":{},\"tcb_compiled_fns\":{},\"static_prover_fns\":{},\"async_mealy_fns\":{},\"host_shell_fns\":{},\"proven_fns\":{},\"censored_fns\":{},\"safety_errors\":{},\"spill_count\":{},\"m_obs_permille\":{}}}",
                r.topo_index,
                json_escape(&r.id),
                json_escape(&r.name),
                json_escape(&r.version),
                json_escape(r.origin.as_str()),
                json_escape(r.sha256_status.as_str()),
                json_escape(r.status.as_str()),
                r.tcb_compiled_fns,
                r.static_prover_fns,
                r.async_mealy_fns,
                r.host_shell_fns,
                r.proven_fns,
                r.censored_fns,
                r.safety_errors,
                r.spill_count,
                r.m_obs_permille
            );
        }
        s.push_str("]}");
        s
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::audit::dep_graph::{DepAuditOptions, resolve_dep_graph};

    #[test]
    fn workspace_version_inheritance_and_fallback_counterfactual() {
        let root_toml = r#"
[workspace]
resolver = "2"
members = ["crates/alpha", "crates/beta"]

[workspace.package]
version = "0.0.4"
edition = "2024"
"#;
        let root = parse_cargo_toml(root_toml);
        assert_eq!(root.workspace_version.as_deref(), Some("0.0.4"));

        let dotted_member = parse_cargo_toml(
            r#"
[package]
name = "alpha"
version.workspace = true
edition = "2024"
"#,
        );
        assert!(dotted_member.package_version_workspace);
        assert_eq!(dotted_member.package_version, None);
        let alpha_ver = resolve_package_version(&dotted_member, root.workspace_version.as_deref());
        assert_eq!(alpha_ver, "0.0.4");
        assert_ne!(alpha_ver, "0.0.0");

        let inline_member = parse_cargo_toml(
            r#"
[package]
name = "beta"
version = { workspace = true }
edition = "2024"
"#,
        );
        assert!(inline_member.package_version_workspace);
        let beta_ver = resolve_package_version(&inline_member, root.workspace_version.as_deref());
        assert_eq!(beta_ver, "0.0.4");
        assert_ne!(beta_ver, "0.0.0");

        let standalone_unversioned = parse_cargo_toml(
            r#"
[package]
name = "standalone"
edition = "2024"
"#,
        );
        assert!(!standalone_unversioned.package_version_workspace);
        assert_eq!(
            resolve_package_version(&standalone_unversioned, root.workspace_version.as_deref()),
            "0.0.0"
        );
        assert_eq!(resolve_package_version(&dotted_member, None), "0.0.0");
    }

    #[test]
    fn resolve_dep_graph_inherits_workspace_version_end_to_end() {
        let base =
            std::env::temp_dir().join(format!("zero_audit_ws_ver_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let crate_a = base.join("crates/crate-a/src");
        let crate_b = base.join("crates/crate-b/src");
        fs::create_dir_all(&crate_a).expect("mkdir crate-a");
        fs::create_dir_all(&crate_b).expect("mkdir crate-b");

        fs::write(
            base.join("Cargo.toml"),
            "[workspace]\nmembers = [\"crates/crate-a\", \"crates/crate-b\"]\n\n[workspace.package]\nversion = \"0.0.4\"\n",
        )
        .expect("write root Cargo.toml");
        fs::write(
            base.join("crates/crate-a/Cargo.toml"),
            "[package]\nname = \"crate-a\"\nversion.workspace = true\n",
        )
        .expect("write crate-a Cargo.toml");
        fs::write(
            base.join("crates/crate-b/Cargo.toml"),
            "[package]\nname = \"crate-b\"\nversion = { workspace = true }\n\n[dependencies]\ncrate-a = { path = \"../crate-a\" }\n",
        )
        .expect("write crate-b Cargo.toml");
        fs::write(
            base.join("Cargo.lock"),
            "version = 4\n\n[[package]]\nname = \"crate-a\"\nversion = \"0.0.4\"\n\n[[package]]\nname = \"crate-b\"\nversion = \"0.0.4\"\ndependencies = [\n \"crate-a\",\n]\n",
        )
        .expect("write Cargo.lock");
        fs::write(crate_a.join("lib.rs"), "pub fn a() -> u32 { 1 }\n").expect("write a lib.rs");
        fs::write(crate_b.join("lib.rs"), "pub fn b() -> u32 { 2 }\n").expect("write b lib.rs");

        let (nodes, order) =
            resolve_dep_graph(&base, &DepAuditOptions::default()).expect("resolve ws dep graph");
        assert_eq!(order, vec!["crate-a@0.0.4", "crate-b@0.0.4"]);
        for node in &nodes {
            assert_eq!(node.version, "0.0.4");
            assert_ne!(node.version, "0.0.0");
        }

        let (sub_nodes, _) =
            resolve_dep_graph(&base.join("crates/crate-b"), &DepAuditOptions::default())
                .expect("resolve member crate dep graph");
        assert!(sub_nodes.iter().all(|n| n.version == "0.0.4"));

        let _ = fs::remove_dir_all(&base);
    }
}
