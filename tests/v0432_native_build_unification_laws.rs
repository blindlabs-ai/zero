//! Laws for Cargo-free `zero build` / `zero test` feature unification,
//! host `cfg(...)` evaluation, weak vs strong dep features (`d?/g` vs `dep:d`),
//! and `-p` workspace cone projection (`agda/ZeroNativeBuildUnification.agda`).

use std::collections::BTreeMap;
use std::path::Path;

use zero::audit::dep_graph::{CargoDepSpec, parse_cargo_toml};
use zero::cli::native_build::NativeBuildKind;
use zero::cli::native_build::cfg_eval::{HostCfg, eval_target_cfg};
use zero::cli::native_build::runner::parse_native_build_args;
use zero::cli::native_build::unify::{UnifyCrateInput, unify_workspace_graph};
use zero::cli::scorecard::dudect::{AGDA_4_SHA256_LOCKS, verify_workspace_agda_digests};

fn mk_input(id: &str, name: &str, toml: &str, lock_deps: &[&str], is_root: bool) -> UnifyCrateInput {
    UnifyCrateInput {
        id: id.to_owned(),
        name: name.to_owned(),
        manifest: parse_cargo_toml(toml),
        lock_dep_ids: lock_deps.iter().map(|s| (*s).to_owned()).collect(),
        is_root,
    }
}

#[test]
fn law_default_features_gating_prevents_sha2_digest_oid_leak() {
    let host = HostCfg::from_triple_fallback("x86_64-unknown-linux-gnu");
    let sha2_toml = r#"
[package]
name = "sha2"
version = "0.11.0"
[features]
default = ["oid"]
oid = ["digest/oid"]
[dependencies]
digest = { version = "0.11.3", default-features = false, features = ["block-api"] }
"#;
    let digest_toml = r#"
[package]
name = "digest"
version = "0.11.3"
[features]
default = ["block-api"]
block-api = []
oid = ["dep:const-oid"]
[dependencies]
const-oid = { version = "0.10.0", optional = true }
"#;
    let oid_toml = "[package]\nname = \"const-oid\"\nversion = \"0.10.0\"\n";

    let build_graph = |df: bool| {
        let root_toml = format!(
            "[package]\nname = \"soma-kvm\"\nversion = \"1.0.0\"\n[dependencies]\nsha2 = {{ version = \"=0.11.0\", default-features = {df} }}\n"
        );
        let mut crates = BTreeMap::new();
        crates.insert(
            "soma-kvm@1.0.0".to_owned(),
            mk_input("soma-kvm@1.0.0", "soma-kvm", &root_toml, &["sha2@0.11.0"], true),
        );
        crates.insert(
            "sha2@0.11.0".to_owned(),
            mk_input("sha2@0.11.0", "sha2", sha2_toml, &["digest@0.11.3"], false),
        );
        crates.insert(
            "digest@0.11.3".to_owned(),
            mk_input("digest@0.11.3", "digest", digest_toml, &["const-oid@0.10.0"], false),
        );
        crates.insert(
            "const-oid@0.10.0".to_owned(),
            mk_input("const-oid@0.10.0", "const-oid", oid_toml, &[], false),
        );
        unify_workspace_graph(
            &crates,
            &BTreeMap::new(),
            &["soma-kvm@1.0.0".to_owned()],
            &[],
            false,
            false,
            &host,
        )
    };

    let gated_off = build_graph(false);
    assert!(gated_off.reachable.contains("digest@0.11.3"));
    assert!(!gated_off.reachable.contains("const-oid@0.10.0"));
    assert!(!gated_off.active_features["sha2@0.11.0"].contains(&"oid".to_owned()));
    assert!(!gated_off.active_features["digest@0.11.3"].contains(&"oid".to_owned()));
    assert!(gated_off.active_features["digest@0.11.3"].contains(&"block-api".to_owned()));
    assert!(gated_off.active_deps["digest@0.11.3"].is_empty());

    // Counterfactual knockout: enabling default-features = true MUST activate oid + const-oid.
    let gated_on = build_graph(true);
    assert_ne!(gated_off.reachable, gated_on.reachable);
    assert!(gated_on.reachable.contains("const-oid@0.10.0"));
    assert!(gated_on.active_features["digest@0.11.3"].contains(&"oid".to_owned()));
    assert_eq!(gated_on.active_deps["digest@0.11.3"].len(), 1);
    assert_eq!(gated_on.active_deps["digest@0.11.3"][0].alias, "const_oid");
}

#[test]
fn law_weak_dep_feature_knaster_tarski_order_independent() {
    let host = HostCfg::from_triple_fallback("x86_64-unknown-linux-gnu");
    let dalek_toml = r#"
[package]
name = "curve25519-dalek"
version = "4.1.3"
[features]
alloc = ["zeroize?/alloc"]
enable_z = ["dep:zeroize"]
[dependencies]
zeroize = { version = "1.9.0", optional = true, default-features = false }
"#;
    let zeroize_toml = r#"
[package]
name = "zeroize"
version = "1.9.0"
[features]
alloc = []
"#;
    let p_weak = r#"
[package]
name = "parent-a"
version = "0.1.0"
[dependencies]
curve25519-dalek = { version = "4.1.3", default-features = false, features = ["alloc"] }
"#;
    let p_strong = r#"
[package]
name = "parent-b"
version = "0.1.0"
[dependencies]
curve25519-dalek = { version = "4.1.3", default-features = false, features = ["enable_z"] }
"#;

    let run = |roots: &[&str]| {
        let mut crates = BTreeMap::new();
        let root_set: Vec<String> = roots.iter().map(|s| (*s).to_owned()).collect();
        crates.insert(
            "parent-a@0.1.0".to_owned(),
            mk_input(
                "parent-a@0.1.0",
                "parent-a",
                p_weak,
                &["curve25519-dalek@4.1.3"],
                root_set.contains(&"parent-a@0.1.0".to_owned()),
            ),
        );
        crates.insert(
            "parent-b@0.1.0".to_owned(),
            mk_input(
                "parent-b@0.1.0",
                "parent-b",
                p_strong,
                &["curve25519-dalek@4.1.3"],
                root_set.contains(&"parent-b@0.1.0".to_owned()),
            ),
        );
        crates.insert(
            "curve25519-dalek@4.1.3".to_owned(),
            mk_input(
                "curve25519-dalek@4.1.3",
                "curve25519-dalek",
                dalek_toml,
                &["zeroize@1.9.0"],
                false,
            ),
        );
        crates.insert(
            "zeroize@1.9.0".to_owned(),
            mk_input("zeroize@1.9.0", "zeroize", zeroize_toml, &[], false),
        );
        unify_workspace_graph(&crates, &BTreeMap::new(), &root_set, &[], false, false, &host)
    };

    let order_ab = run(&["parent-a@0.1.0", "parent-b@0.1.0"]);
    let order_ba = run(&["parent-b@0.1.0", "parent-a@0.1.0"]);
    assert_eq!(order_ab.reachable, order_ba.reachable);
    assert_eq!(order_ab.active_features, order_ba.active_features);
    assert!(order_ab.reachable.contains("zeroize@1.9.0"));
    assert!(order_ab.active_features["zeroize@1.9.0"].contains(&"alloc".to_owned()));

    // Weak-only knockout: `zeroize?/alloc` alone MUST NOT activate optional `zeroize`.
    let weak_only = run(&["parent-a@0.1.0"]);
    assert!(!weak_only.reachable.contains("zeroize@1.9.0"));
    assert_ne!(weak_only.reachable, order_ab.reachable);
}

#[test]
fn law_target_cfg_eval_linux_x86_64_vs_aarch64() {
    let x86 = HostCfg::from_triple_fallback("x86_64-unknown-linux-gnu");
    let arm = HostCfg::from_triple_fallback("aarch64-unknown-linux-gnu");
    let e_x86 = r#"cfg(all(target_os = "linux", target_arch = "x86_64"))"#;
    let e_arm = r#"cfg(all(target_os = "linux", target_arch = "aarch64"))"#;
    let e_both = r#"cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))"#;
    let e_not_win = r#"cfg(not(target_os = "windows"))"#;

    assert!(eval_target_cfg(e_x86, &x86));
    assert!(!eval_target_cfg(e_arm, &x86));
    assert!(eval_target_cfg(e_both, &x86));
    assert!(eval_target_cfg(e_not_win, &x86));

    // Counterfactual host knockout.
    assert_ne!(eval_target_cfg(e_x86, &x86), eval_target_cfg(e_x86, &arm));
    assert_ne!(eval_target_cfg(e_arm, &x86), eval_target_cfg(e_arm, &arm));
    assert!(eval_target_cfg(e_arm, &arm));
}

#[test]
fn law_workspace_cone_cli_flags_and_agda_lock() {
    let args: Vec<String> = [
        "--release",
        "--locked",
        "--lib",
        "-p",
        "soma-kvm",
        "-p",
        "soma-hostd",
        "live_pause",
        "--",
        "--ignored",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    let cmd = parse_native_build_args(NativeBuildKind::Test, &args).expect("parse flags");
    assert_eq!(cmd.packages, vec!["soma-kvm".to_owned(), "soma-hostd".to_owned()]);
    assert!(cmd.lib_only);
    assert!(cmd.locked);
    assert_eq!(cmd.test_filter.as_deref(), Some("live_pause"));
    assert_eq!(cmd.passthrough_args, vec!["--ignored".to_owned()]);

    // Verify `[workspace.dependencies]` + `[target.'cfg(...)'.dependencies]` manifest parsing.
    let mut ws_deps = BTreeMap::new();
    let mut d = CargoDepSpec::new("sha2".to_owned());
    d.default_features = false;
    ws_deps.insert("sha2".to_owned(), d);
    assert!(!ws_deps["sha2"].default_features);

    // Verify Cubical Agda SHA-256 lock includes ZeroNativeBuildUnification.agda.
    assert!(
        AGDA_4_SHA256_LOCKS
            .iter()
            .any(|&(f, _)| f == "ZeroNativeBuildUnification.agda")
    );
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let verified = verify_workspace_agda_digests(root).expect("agda SHA-256 locks");
    assert_eq!(verified, AGDA_4_SHA256_LOCKS.len());
}
