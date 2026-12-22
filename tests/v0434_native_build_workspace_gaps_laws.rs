//! Laws for the 4 Cargo-free `native_build` workspace gaps:
//! 1. Workspace member globs (`crates/*`, `**`), `exclude`, and `default-members`
//! 2. TOML array-table (`[[bin]]`/`[[test]]`) + multiline-string isolation and
//!    non-locked multi-member tolerance (while failing closed on explicit `-p` or 0 locked)
//! 3. Dotted-key dependency syntax (`ordered-float.workspace = true`, `foo.features = [...]`)
//!    and `[lib] name` `--extern` alias resolution
//! 4. Lazy host-target `cfg(...)` pruning of uncached registry deps (e.g. `wasm32` `js-sys`)
//!    with fail-closed counterfactual knockout, git-checkout lookup, and `--offline`/`--frozen`

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use zero::audit::dep_graph::{
    DepAuditOptions, expand_workspace_members, locate_git_checkout_crate, parse_cargo_toml,
    resolve_dep_graph_for_packages,
};
use zero::cli::native_build::NativeBuildKind;
use zero::cli::native_build::cfg_eval::HostCfg;
use zero::cli::native_build::plan::plan_workspace_for_host;
use zero::cli::native_build::runner::parse_native_build_args;
use zero::cli::native_build::unify::{UnifyCrateInput, unify_workspace_graph};

fn temp_ws(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("zero_v0434_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("mkdir temp ws");
    dir
}

#[test]
fn law1_workspace_glob_exclude_and_default_members_counterfactual() {
    let ws = temp_ws("glob_exclude");
    for rel in [
        "crates/app-cli/src",
        "crates/core-lib/src",
        "crates/excluded-nightly/src",
        "extra/nested/tool/src",
        "extra/ignored/sub/src",
    ] {
        fs::create_dir_all(ws.join(rel)).expect("mkdir member");
    }

    fs::write(
        ws.join("Cargo.toml"),
        r#"[workspace]
members = ["crates/*", "extra/**"]
exclude = ["crates/excluded-nightly", "extra/ignored"]
default-members = ["crates/app-cli"]

[workspace.package]
version = "0.2.0"
edition = "2024"

[workspace.dependencies]
core-lib = { path = "crates/core-lib" }
"#,
    )
    .expect("write root manifest");

    fs::write(
        ws.join("crates/app-cli/Cargo.toml"),
        "[package]\nname = \"app-cli\"\nversion.workspace = true\nedition.workspace = true\n[dependencies]\ncore-lib.workspace = true\n",
    )
    .expect("write app-cli");
    fs::write(ws.join("crates/app-cli/src/main.rs"), "fn main() {}\n").expect("write main");

    fs::write(
        ws.join("crates/core-lib/Cargo.toml"),
        "[package]\nname = \"core-lib\"\nversion.workspace = true\nedition.workspace = true\n",
    )
    .expect("write core-lib");
    fs::write(ws.join("crates/core-lib/src/lib.rs"), "pub fn id(x: u32) -> u32 { x }\n")
        .expect("write core lib");

    fs::write(
        ws.join("crates/excluded-nightly/Cargo.toml"),
        "[package]\nname = \"excluded-nightly\"\nversion = \"0.1.0\"\n",
    )
    .expect("write excluded");
    fs::write(ws.join("crates/excluded-nightly/src/lib.rs"), "").expect("write excl lib");

    fs::write(
        ws.join("extra/nested/tool/Cargo.toml"),
        "[package]\nname = \"tool\"\nversion.workspace = true\nedition.workspace = true\n",
    )
    .expect("write tool");
    fs::write(ws.join("extra/nested/tool/src/lib.rs"), "pub fn t() -> u32 { 7 }\n")
        .expect("write tool lib");

    fs::write(
        ws.join("extra/ignored/sub/Cargo.toml"),
        "[package]\nname = \"ignored-sub\"\nversion = \"0.1.0\"\n",
    )
    .expect("write ignored-sub");
    fs::write(ws.join("extra/ignored/sub/src/lib.rs"), "").expect("write ign lib");

    fs::write(
        ws.join("Cargo.lock"),
        r#"version = 4

[[package]]
name = "core-lib"
version = "0.2.0"

[[package]]
name = "app-cli"
version = "0.2.0"
dependencies = ["core-lib"]

[[package]]
name = "tool"
version = "0.2.0"
"#,
    )
    .expect("write Cargo.lock");

    let members = vec!["crates/*".to_owned(), "extra/**".to_owned()];
    let exclude = vec![
        "crates/excluded-nightly".to_owned(),
        "extra/ignored".to_owned(),
    ];
    let with_exclude = expand_workspace_members(&ws, &members, &exclude);
    let without_exclude = expand_workspace_members(&ws, &members, &[]);

    assert_eq!(with_exclude.len(), 3);
    assert_ne!(with_exclude, without_exclude);
    assert_eq!(without_exclude.len(), 5);
    assert!(
        !with_exclude
            .iter()
            .any(|p| p.ends_with("excluded-nightly") || p.ends_with("ignored/sub"))
    );

    let host = HostCfg::from_triple_fallback("x86_64-unknown-linux-gnu");
    let plan_def = plan_workspace_for_host(Some(&ws), None, &[], &[], false, false, &host)
        .expect("default-members plan");
    assert_eq!(plan_def.root_ids, vec!["app-cli@0.2.0".to_owned()]);
    assert!(plan_def.nodes.contains_key("core-lib@0.2.0"));
    assert!(!plan_def.nodes.contains_key("tool@0.2.0"));

    let plan_tool = plan_workspace_for_host(
        Some(&ws),
        None,
        &["tool".to_owned()],
        &[],
        false,
        false,
        &host,
    )
    .expect("explicit -p tool plan");
    assert_eq!(plan_tool.root_ids, vec!["tool@0.2.0".to_owned()]);
    assert_ne!(plan_def.root_ids, plan_tool.root_ids);

    let _ = fs::remove_dir_all(&ws);
}

#[test]
fn law2_array_tables_multiline_strings_and_non_locked_member_tolerance() {
    let rg_like = r#"
[package]
name = "ripgrep"
version = "16.0.0"
description = """
[package]
name = "not-a-package"
"""
edition.workspace = true
autotests = false

[[bin]]
name = "rg"
path = "crates/core/main.rs"

[[test]]
name = "integration"
path = "tests/tests.rs"

[workspace]
members = ["crates/*"]
"#;
    let parsed = parse_cargo_toml(rg_like);
    assert_eq!(parsed.package_name.as_deref(), Some("ripgrep"));
    assert_ne!(parsed.package_name.as_deref(), Some("integration"));
    assert_ne!(parsed.package_name.as_deref(), Some("rg"));
    assert_ne!(parsed.package_name.as_deref(), Some("not-a-package"));
    assert_eq!(parsed.package_version.as_deref(), Some("16.0.0"));

    let ws = temp_ws("non_locked_mem");
    fs::create_dir_all(ws.join("crates/locked-a/src")).expect("mkdir locked-a");
    fs::create_dir_all(ws.join("crates/unlocked-b/src")).expect("mkdir unlocked-b");
    fs::write(ws.join("Cargo.toml"), "[workspace]\nmembers = [\"crates/*\"]\n")
        .expect("write root");
    fs::write(
        ws.join("crates/locked-a/Cargo.toml"),
        "[package]\nname = \"locked-a\"\nversion = \"0.1.0\"\n",
    )
    .expect("write locked-a");
    fs::write(ws.join("crates/locked-a/src/lib.rs"), "pub fn ok() -> u32 { 1 }\n")
        .expect("write lib a");
    fs::write(
        ws.join("crates/unlocked-b/Cargo.toml"),
        "[package]\nname = \"unlocked-b\"\nversion = \"0.1.0\"\n",
    )
    .expect("write unlocked-b");
    fs::write(ws.join("crates/unlocked-b/src/lib.rs"), "pub fn nope() -> u32 { 0 }\n")
        .expect("write lib b");
    fs::write(
        ws.join("Cargo.lock"),
        "version = 4\n\n[[package]]\nname = \"locked-a\"\nversion = \"0.1.0\"\n",
    )
    .expect("write lock");

    let opts = DepAuditOptions::default();
    let res_all = resolve_dep_graph_for_packages(&ws, &opts, &[]);
    let all_ok = res_all.is_ok();
    assert!(all_ok, "multi-member scan tolerates unlocked sibling: {res_all:?}");
    let (_, order) = res_all.expect("ok graph");
    assert_eq!(order, vec!["locked-a@0.1.0".to_owned()]);

    // Counterfactual fail-closed knockout: explicit `-p unlocked-b` MUST fail closed.
    let res_explicit = resolve_dep_graph_for_packages(&ws, &opts, &["unlocked-b".to_owned()]);
    assert_ne!(all_ok, res_explicit.is_ok());
    let err = res_explicit.expect_err("must reject stale lock");
    assert!(err.contains("stale Cargo.lock"), "unexpected err: {err}");

    let _ = fs::remove_dir_all(&ws);
}

#[test]
fn law3_dotted_key_dependencies_and_lib_name_alias_unification() {
    let manifest_raw = r#"
[package]
name = "streaming_diff"
version = "0.1.0"

[dependencies]
ordered-float.workspace = true
helper.workspace = true
helper.features = ["simd"]
helper.optional = true
freya-skia-safe = { workspace = true }
my-skia = { package = "freya-skia-safe", version = "0.105.0" }

[dev-dependencies]
criterion.workspace = true

[target.'cfg(unix)'.dependencies]
libc.workspace = true
"#;
    let m = parse_cargo_toml(manifest_raw);
    let of = m
        .deps
        .iter()
        .find(|d| d.name == "ordered-float")
        .expect("ordered-float parsed from dotted key");
    assert!(of.workspace);
    assert!(m.deps.iter().all(|d| !d.name.ends_with(".workspace")));

    let helper_count = m.deps.iter().filter(|d| d.name == "helper").count();
    assert_eq!(helper_count, 1, "multiple dotted keys for one dep must merge");
    let helper = m.deps.iter().find(|d| d.name == "helper").expect("helper");
    assert!(helper.workspace);
    assert!(helper.optional);
    assert_eq!(helper.features, vec!["simd".to_owned()]);

    let crit = m
        .dev_deps
        .iter()
        .find(|d| d.name == "criterion")
        .expect("criterion dev-dep");
    assert!(crit.workspace);

    let libc = m
        .deps
        .iter()
        .find(|d| d.name == "libc")
        .expect("target-gated dotted dep");
    assert!(libc.workspace);
    assert_eq!(libc.target_cfg.as_deref(), Some("cfg(unix)"));

    // Verify `[lib] name = "skia_safe"` extern alias vs explicit rename `my-skia`.
    let skia_m = parse_cargo_toml(
        "[package]\nname = \"freya-skia-safe\"\nversion = \"0.105.0\"\n[lib]\nname = \"skia_safe\"\n",
    );
    assert_eq!(skia_m.lib_name.as_deref(), Some("skia_safe"));

    let host = HostCfg::from_triple_fallback("x86_64-unknown-linux-gnu");
    let mut crates = BTreeMap::new();
    crates.insert(
        "engine@0.1.0".to_owned(),
        UnifyCrateInput {
            id: "engine@0.1.0".to_owned(),
            name: "engine".to_owned(),
            manifest: parse_cargo_toml(
                "[package]\nname = \"engine\"\nversion = \"0.1.0\"\n[dependencies]\nfreya-skia-safe = \"0.105.0\"\nmy-skia = { package = \"freya-skia-safe\", version = \"0.105.0\" }\n",
            ),
            lock_dep_ids: vec!["freya-skia-safe@0.105.0".to_owned()],
            is_root: true,
        },
    );
    crates.insert(
        "freya-skia-safe@0.105.0".to_owned(),
        UnifyCrateInput {
            id: "freya-skia-safe@0.105.0".to_owned(),
            name: "freya-skia-safe".to_owned(),
            manifest: skia_m,
            lock_dep_ids: Vec::new(),
            is_root: false,
        },
    );
    let unified = unify_workspace_graph(
        &crates,
        &BTreeMap::new(),
        &["engine@0.1.0".to_owned()],
        &[],
        false,
        false,
        &host,
    );
    let aliases: Vec<&str> = unified.active_deps["engine@0.1.0"]
        .iter()
        .map(|e| e.alias.as_str())
        .collect();
    assert!(aliases.contains(&"skia_safe"), "expected skia_safe in {aliases:?}");
    assert!(aliases.contains(&"my_skia"), "expected my_skia in {aliases:?}");
    assert!(!aliases.contains(&"freya_skia_safe"));
    assert_ne!(aliases[0], aliases[1]);
}

#[test]
fn law4_lazy_target_gated_uncached_dep_pruning_and_git_checkout_counterfactual() {
    let ws = temp_ws("lazy_wasm_prune");
    fs::create_dir_all(ws.join("src")).expect("mkdir src");
    fs::write(
        ws.join("Cargo.toml"),
        r#"[package]
name = "host-app"
version = "0.1.0"
edition = "2024"

[target.'cfg(target_arch = "wasm32")'.dependencies]
js-sys = "0.3.103"
"#,
    )
    .expect("write host-app");
    fs::write(ws.join("src/lib.rs"), "pub fn ping() -> u32 { 42 }\n").expect("write lib");
    fs::write(
        ws.join("Cargo.lock"),
        r#"version = 4

[[package]]
name = "host-app"
version = "0.1.0"
dependencies = [
 "js-sys",
]

[[package]]
name = "js-sys"
version = "0.3.103"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
"#,
    )
    .expect("write Cargo.lock");

    let linux_host = HostCfg::from_triple_fallback("x86_64-unknown-linux-gnu");
    let wasm_host = HostCfg::from_triple_fallback("wasm32-unknown-unknown");

    let linux_res = plan_workspace_for_host(Some(&ws), None, &[], &[], false, false, &linux_host);
    let linux_ok = linux_res.is_ok();
    assert!(linux_ok, "linux host must prune uncached wasm32 dep: {linux_res:?}");
    let linux_plan = linux_res.expect("linux plan");
    assert!(linux_plan.nodes.contains_key("host-app@0.1.0"));
    assert!(!linux_plan.nodes.contains_key("js-sys@0.3.103"));

    // Counterfactual host knockout: wasm32 host MUST reach `js-sys` and fail closed as uncached.
    let wasm_res = plan_workspace_for_host(Some(&ws), None, &[], &[], false, false, &wasm_host);
    assert_ne!(linux_ok, wasm_res.is_ok());
    let wasm_err = wasm_res.expect_err("wasm32 host must fail closed on uncached js-sys");
    assert!(
        wasm_err.contains("js-sys@0.3.103") && wasm_err.contains("uncached"),
        "unexpected wasm err: {wasm_err}"
    );

    // Verify `~/.cargo/git/checkouts` workspace member discovery.
    let fake_home = ws.join("cargo_home");
    let git_crate = fake_home.join("git/checkouts/codex-aa81a4b306813040/2e43ab9/crates/codex-core/src");
    fs::create_dir_all(&git_crate).expect("mkdir fake git checkout");
    fs::write(
        fake_home.join("git/checkouts/codex-aa81a4b306813040/2e43ab9/Cargo.toml"),
        "[workspace]\nmembers = [\"crates/*\"]\n",
    )
    .expect("write git ws toml");
    fs::write(
        fake_home.join("git/checkouts/codex-aa81a4b306813040/2e43ab9/crates/codex-core/Cargo.toml"),
        "[package]\nname = \"codex-core\"\nversion = \"0.1.0\"\n",
    )
    .expect("write git pkg toml");
    let src_url = "git+https://github.com/typst/codex?rev=2e43ab9#2e43ab90079cf9f9fa670d421c8c38233143b376";
    let found_git = locate_git_checkout_crate(&fake_home, "codex-core", src_url);
    let missing_git = locate_git_checkout_crate(&fake_home, "nonexistent-pkg", src_url);
    assert_eq!(found_git.as_deref(), Some(git_crate.as_path()));
    assert_ne!(found_git, missing_git);

    // Verify `--offline` and `--frozen` native_build CLI flags.
    let args: Vec<String> = ["--release", "--offline", "--frozen", "-p", "typst-cli"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let cmd = parse_native_build_args(NativeBuildKind::Build, &args).expect("parse offline/frozen");
    assert!(cmd.release);
    assert!(cmd.locked);
    assert_eq!(cmd.packages, vec!["typst-cli".to_owned()]);

    let _ = fs::remove_dir_all(&ws);
}

#[test]
fn law5_links_dep_metadata_forwarding_end_to_end_counterfactual() {
    use zero::cli::native_build::NativeBuildCmd;
    use zero::cli::native_build::runner::run_native_build;

    let run_case = |with_links: bool| -> Result<usize, String> {
        let tag = if with_links { "links_on" } else { "links_off" };
        let ws = temp_ws(tag);
        fs::create_dir_all(ws.join("sys-crate/src")).expect("mkdir sys");
        fs::create_dir_all(ws.join("wrap-crate/src")).expect("mkdir wrap");

        let links_line = if with_links {
            "links = \"my-native\"\n"
        } else {
            ""
        };
        fs::write(
            ws.join("sys-crate/Cargo.toml"),
            format!("[package]\nname = \"sys-crate\"\nversion = \"0.1.0\"\nedition = \"2021\"\n{links_line}"),
        )
        .expect("write sys Cargo.toml");
        fs::write(
            ws.join("sys-crate/build.rs"),
            "fn main() {\n    println!(\"cargo:version_num=3000\");\n    println!(\"cargo::metadata=include-dir=/opt/native/include\");\n}\n",
        )
        .expect("write sys build.rs");
        fs::write(ws.join("sys-crate/src/lib.rs"), "pub fn sys_ok() -> u32 { 7 }\n")
            .expect("write sys lib.rs");

        fs::write(
            ws.join("wrap-crate/Cargo.toml"),
            "[package]\nname = \"wrap-crate\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nsys-crate = { path = \"../sys-crate\" }\n",
        )
        .expect("write wrap Cargo.toml");
        fs::write(
            ws.join("wrap-crate/build.rs"),
            r#"fn main() {
    let v = std::env::var("DEP_MY_NATIVE_VERSION_NUM").expect("missing DEP_MY_NATIVE_VERSION_NUM");
    let inc = std::env::var("DEP_MY_NATIVE_INCLUDE_DIR").expect("missing DEP_MY_NATIVE_INCLUDE_DIR");
    assert_eq!(v, "3000");
    assert_eq!(inc, "/opt/native/include");
    println!("cargo::rustc-cfg=native_v3");
}
"#,
        )
        .expect("write wrap build.rs");
        fs::write(
            ws.join("wrap-crate/src/lib.rs"),
            "#[cfg(native_v3)]\npub fn check() -> u32 { sys_crate::sys_ok() + 1 }\n#[cfg(test)]\nmod t {\n    #[test]\n    fn ok() { assert_eq!(super::check(), 8); }\n}\n",
        )
        .expect("write wrap lib.rs");

        let cmd = NativeBuildCmd {
            kind: NativeBuildKind::Test,
            manifest_path: Some(ws.join("wrap-crate/Cargo.toml")),
            target_dir: Some(ws.join("target")),
            release: false,
            ..NativeBuildCmd::default()
        };
        let res = run_native_build(&cmd).map(|r| r.tests_passed);
        let _ = fs::remove_dir_all(&ws);
        res
    };

    let with_links_res = run_case(true);
    let without_links_res = run_case(false);
    assert_eq!(with_links_res, Ok(1), "links metadata must pass: {with_links_res:?}");
    assert!(without_links_res.is_err(), "removing links must fail DEP_* lookup");
    assert_ne!(with_links_res.is_ok(), without_links_res.is_ok());
}
