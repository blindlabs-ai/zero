//! Manifest target discovery (`lib`, `bin`, `tests/*.rs`, `build.rs`, profiles).

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use crate::audit::dep_graph::CargoDepSpec;
use crate::ir::util::unquote_toml;

use super::plan::{BinTarget, IntTestTarget, LibTarget, ProfileSettings};

#[derive(Default)]
pub(super) struct ManifestExtras {
    pub edition: Option<String>,
    pub edition_ws: bool,
    pub ws_edition: Option<String>,
    pub build_flag: Option<String>,
    pub build_disabled: bool,
    pub autobins: bool,
    pub lib_name: Option<String>,
    pub lib_path: Option<String>,
    pub lib_proc_macro: bool,
    pub has_lib_sec: bool,
    pub bins: Vec<(Option<String>, Option<String>)>,
    pub dev_deps: Vec<CargoDepSpec>,
    pub release_prof: ProfileSettings,
    pub dev_prof: ProfileSettings,
}

pub(super) fn scan_manifest_extras(raw: &str) -> ManifestExtras {
    let mut ex = ManifestExtras {
        autobins: true,
        ..ManifestExtras::default()
    };
    let mut sec = String::new();
    let mut cur_bin: Option<(Option<String>, Option<String>)> = None;
    for line in raw.lines() {
        let t = line.split('#').next().unwrap_or("").trim();
        if t.is_empty() {
            continue;
        }
        if t.starts_with("[[") && t.ends_with("]]") {
            if let Some(b) = cur_bin.take() {
                ex.bins.push(b);
            }
            sec = t[2..t.len() - 2].trim().to_owned();
            if sec == "bin" {
                cur_bin = Some((None, None));
            }
            continue;
        }
        if t.starts_with('[') && t.ends_with(']') {
            if let Some(b) = cur_bin.take() {
                ex.bins.push(b);
            }
            sec = t[1..t.len() - 1].trim().to_owned();
            if sec == "lib" {
                ex.has_lib_sec = true;
            }
            continue;
        }
        let Some((k_raw, v_raw)) = t.split_once('=') else {
            continue;
        };
        let k = unquote_toml(k_raw);
        let v = v_raw.trim();
        match sec.as_str() {
            "package" => match k.as_str() {
                "edition" if v.starts_with('{') => ex.edition_ws = v.contains("workspace"),
                "edition.workspace" => ex.edition_ws = v == "true",
                "edition" => ex.edition = Some(unquote_toml(v)),
                "build" if v == "false" => ex.build_disabled = true,
                "build" => ex.build_flag = Some(unquote_toml(v)),
                "autobins" => ex.autobins = v != "false",
                _ => {}
            },
            "workspace.package" if k == "edition" => ex.ws_edition = Some(unquote_toml(v)),
            "lib" => match k.as_str() {
                "name" => ex.lib_name = Some(unquote_toml(v)),
                "path" => ex.lib_path = Some(unquote_toml(v)),
                "proc-macro" | "proc_macro" => ex.lib_proc_macro = v == "true",
                "crate-type" if v.contains("proc-macro") => ex.lib_proc_macro = true,
                _ => {}
            },
            "bin" => {
                if let Some((bn, bp)) = cur_bin.as_mut() {
                    if k == "name" {
                        *bn = Some(unquote_toml(v));
                    } else if k == "path" {
                        *bp = Some(unquote_toml(v));
                    }
                }
            }
            "dev-dependencies" => {
                let mut sp = CargoDepSpec::new(k);
                if v.starts_with('{') && v.ends_with('}') {
                    for pair in v[1..v.len() - 1].split(',') {
                        if let Some((pk, pv)) = pair.split_once('=') {
                            match unquote_toml(pk).as_str() {
                                "package" => sp.package = Some(unquote_toml(pv)),
                                "path" => sp.path = Some(unquote_toml(pv)),
                                "optional" => sp.optional = pv.trim() == "true",
                                "default-features" | "default_features" => {
                                    sp.default_features = pv.trim() != "false";
                                }
                                "workspace" => sp.workspace = pv.trim() == "true",
                                _ => {}
                            }
                        }
                    }
                }
                ex.dev_deps.push(sp);
            }
            "profile.release" => apply_profile_kv(&mut ex.release_prof, &k, v),
            "profile.dev" => apply_profile_kv(&mut ex.dev_prof, &k, v),
            _ => {}
        }
    }
    if let Some(b) = cur_bin.take() {
        ex.bins.push(b);
    }
    ex
}

fn apply_profile_kv(p: &mut ProfileSettings, k: &str, v: &str) {
    match k {
        "opt-level" => p.opt_level = Some(unquote_toml(v)),
        "lto" => p.lto = Some(unquote_toml(v)),
        "codegen-units" => p.codegen_units = unquote_toml(v).parse::<u32>().ok(),
        "overflow-checks" => p.overflow_checks = Some(v == "true"),
        "debug-assertions" => p.debug_assertions = Some(v == "true"),
        "panic" => p.panic = Some(unquote_toml(v)),
        "strip" => p.strip = Some(unquote_toml(v)),
        _ => {}
    }
}

pub(super) fn discover_targets(
    crate_dir: &Path,
    pkg_name: &str,
    ex: &ManifestExtras,
) -> (
    Option<LibTarget>,
    Vec<BinTarget>,
    Vec<IntTestTarget>,
    Option<PathBuf>,
) {
    let def_lib = crate_dir.join("src").join("lib.rs");
    let lib = if ex.has_lib_sec || def_lib.is_file() {
        let lp = ex
            .lib_path
            .as_ref()
            .map(|p| crate_dir.join(p))
            .unwrap_or(def_lib);
        lp.is_file().then(|| LibTarget {
            name: ex.lib_name.as_deref().unwrap_or(pkg_name).replace('-', "_"),
            path: lp,
            proc_macro: ex.lib_proc_macro,
        })
    } else {
        None
    };

    let mut bins = Vec::new();
    let mut seen_bin = BTreeSet::new();
    for (bn, bp) in &ex.bins {
        let name = bn.clone().unwrap_or_else(|| pkg_name.to_owned());
        let path = if let Some(p) = bp {
            crate_dir.join(p)
        } else if name == pkg_name && crate_dir.join("src/main.rs").is_file() {
            crate_dir.join("src/main.rs")
        } else {
            crate_dir.join(format!("src/bin/{name}.rs"))
        };
        if path.is_file() && seen_bin.insert(name.clone()) {
            bins.push(BinTarget { name, path });
        }
    }
    if ex.autobins {
        let main_rs = crate_dir.join("src").join("main.rs");
        if main_rs.is_file() && seen_bin.insert(pkg_name.to_owned()) {
            bins.push(BinTarget {
                name: pkg_name.to_owned(),
                path: main_rs,
            });
        }
        let bin_dir = crate_dir.join("src").join("bin");
        if let Ok(rd) = fs::read_dir(&bin_dir) {
            let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
            entries.sort();
            for p in entries {
                if p.extension().is_some_and(|e| e == "rs") {
                    if let Some(stem) = p.file_stem().and_then(|s| s.to_str())
                        && seen_bin.insert(stem.to_owned())
                    {
                        bins.push(BinTarget {
                            name: stem.to_owned(),
                            path: p,
                        });
                    }
                } else if p.is_dir() && p.join("main.rs").is_file() {
                    if let Some(stem) = p.file_name().and_then(|s| s.to_str())
                        && seen_bin.insert(stem.to_owned())
                    {
                        bins.push(BinTarget {
                            name: stem.to_owned(),
                            path: p.join("main.rs"),
                        });
                    }
                }
            }
        }
    }

    let mut int_tests = Vec::new();
    let tests_dir = crate_dir.join("tests");
    if let Ok(rd) = fs::read_dir(&tests_dir) {
        let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        entries.sort();
        for p in entries {
            if p.extension().is_some_and(|e| e == "rs") {
                if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                    int_tests.push(IntTestTarget {
                        name: stem.to_owned(),
                        path: p,
                    });
                }
            } else if p.is_dir() && p.join("main.rs").is_file() {
                if let Some(stem) = p.file_name().and_then(|s| s.to_str()) {
                    int_tests.push(IntTestTarget {
                        name: stem.to_owned(),
                        path: p.join("main.rs"),
                    });
                }
            }
        }
    }

    let build_script = if ex.build_disabled {
        None
    } else if let Some(b) = &ex.build_flag {
        let p = crate_dir.join(b);
        p.is_file().then_some(p)
    } else {
        let p = crate_dir.join("build.rs");
        p.is_file().then_some(p)
    };

    (lib, bins, int_tests, build_script)
}
