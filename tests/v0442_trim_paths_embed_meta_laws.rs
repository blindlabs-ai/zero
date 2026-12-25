// Copyright 2026 BlindLabs
//! Verification laws for Rust 1.101.0 `-C embed-metadata=no`, canonical
//! `--remap-path-prefix` path trimming, fail-closed binary path-leak auditing,
//! and native `git` CLI fetch argument validation.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use zero::cli::native_build::build_script::resolve_rustc_toolchain;
use zero::cli::native_build::plan::ProfileSettings;
use zero::cli::native_build::runner::parse_native_build_args;
use zero::cli::native_build::trim_meta::{
    Rustc1101Caps, audit_binary_path_leaks, build_trim_path_args, caps_from_probe_outputs,
    embed_metadata_args, git_cli_fetch_command_args, probe_rustc_1101_caps,
};
use zero::cli::native_build::{NativeBuildKind, NativePolicy};
use zero::ir::util::sha256_hex;

fn svec(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_owned()).collect()
}

fn unique_tmp_root(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("zero_u2_{tag}_{}_{nanos}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp root");
    dir
}

#[test]
fn reproducible_trimmed_binaries_and_path_leak_counterfactual() {
    let tc = resolve_rustc_toolchain(None).expect("resolve host rustc");
    let root = unique_tmp_root("repro");
    let dir_a = root.join("alpha_src_a");
    let dir_b = root.join("beta_longer_src_b");
    fs::create_dir_all(dir_a.join("src")).expect("mkdir dir_a/src");
    fs::create_dir_all(dir_b.join("src")).expect("mkdir dir_b/src");

    let src_code = concat!(
        "fn trigger_panic() -> ! { panic!(\"boom at {}\", file!()); }\n",
        "fn main() {\n",
        "    println!(\"{} {}\", file!(), std::env::args().len());\n",
        "    if std::env::args().len() > 99 { trigger_panic(); }\n",
        "}\n",
    );
    let main_a = dir_a.join("src/main.rs");
    let main_b = dir_b.join("src/main.rs");
    fs::write(&main_a, src_code).expect("write main_a");
    fs::write(&main_b, src_code).expect("write main_b");

    let untrimmed_a = root.join("out_untrimmed/probe_bin");
    let trimmed_a = root.join("out_trimmed_a/probe_bin");
    let trimmed_b = root.join("out_trimmed_b/probe_bin");
    for p in [&untrimmed_a, &trimmed_a, &trimmed_b] {
        fs::create_dir_all(p.parent().expect("out parent")).expect("mkdir out dir");
    }

    let compile_case = |src: &Path, out: &Path, extra_args: &[String]| {
        let mut cmd = Command::new(&tc.rustc_bin);
        cmd.args([
            "--crate-name",
            "probe_bin",
            "--edition",
            "2021",
            "-C",
            "opt-level=2",
            "-C",
            "codegen-units=1",
        ])
        .args(extra_args)
        .arg("-o")
        .arg(out)
        .arg(src);
        let st = cmd.status().expect("spawn rustc");
        assert!(st.success(), "rustc failed for {}: {st}", src.display());
    };

    // Untrimmed baseline from dir_a.
    compile_case(&main_a, &untrimmed_a, &[]);
    // Trimmed builds from dir_a and dir_b with enclosing `root` also passed as user_home
    // so exact longest-prefix shadowing is exercised live against host rustc.
    let args_a = build_trim_path_args(&dir_a, None, None, Some(&root));
    let args_b = build_trim_path_args(&dir_b, None, None, Some(&root));
    compile_case(&main_a, &trimmed_a, &args_a);
    compile_case(&main_b, &trimmed_b, &args_b);

    let bytes_untrimmed_a = fs::read(&untrimmed_a).expect("read untrimmed_a");
    let bytes_trimmed_a = fs::read(&trimmed_a).expect("read trimmed_a");
    let bytes_trimmed_b = fs::read(&trimmed_b).expect("read trimmed_b");

    let dir_a_str = dir_a.to_str().expect("dir_a utf8");
    let dir_b_str = dir_b.to_str().expect("dir_b utf8");
    let root_str = root.to_str().expect("root utf8");

    let audit_untrimmed = audit_binary_path_leaks(&bytes_untrimmed_a, &[dir_a_str, root_str]);
    let audit_trimmed_a = audit_binary_path_leaks(&bytes_trimmed_a, &[dir_a_str, root_str]);
    let audit_trimmed_b = audit_binary_path_leaks(&bytes_trimmed_b, &[dir_b_str, root_str]);

    assert!(
        !audit_untrimmed.clean && audit_untrimmed.leak_count > 0,
        "expected untrimmed binary to leak {dir_a_str}, got {audit_untrimmed:?}"
    );
    assert!(
        audit_trimmed_a.clean && audit_trimmed_a.leak_count == 0,
        "expected trimmed_a clean, got {audit_trimmed_a:?}"
    );
    assert!(
        audit_trimmed_b.clean && audit_trimmed_b.leak_count == 0,
        "expected trimmed_b clean, got {audit_trimmed_b:?}"
    );
    assert_ne!(audit_untrimmed.leak_count, audit_trimmed_a.leak_count);

    let sha_untrimmed = sha256_hex(&bytes_untrimmed_a);
    let sha_a = sha256_hex(&bytes_trimmed_a);
    let sha_b = sha256_hex(&bytes_trimmed_b);
    assert_ne!(sha_untrimmed, sha_a);
    assert_eq!(
        sha_a, sha_b,
        "trimmed binaries from distinct paths must be bit-for-bit identical"
    );

    // Confirm exact longest-prefix shadowing mapped ws_root -> /zero-src, not /zero-home/...
    let run_out = Command::new(&trimmed_a).output().expect("run trimmed_a");
    assert!(run_out.status.success());
    let stdout = String::from_utf8_lossy(&run_out.stdout);
    assert!(
        stdout.starts_with("/zero-src/src/main.rs "),
        "expected /zero-src/src/main.rs, got `{stdout}`"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn probe_rustc_1101_caps_live_and_embed_metadata_counterfactual() {
    let tc = resolve_rustc_toolchain(None).expect("resolve host rustc");
    let live = probe_rustc_1101_caps(&tc.rustc_bin);
    assert!(live.version_major >= 1, "unexpected live caps: {live:?}");
    assert!(live.remap_path_prefix, "host rustc must support --remap-path-prefix");
    if live.version_major == 1 && live.version_minor < 101 {
        assert!(!live.embed_metadata_no);
    }

    let caps_191 = caps_from_probe_outputs(
        "rustc 1.91.0 (f8297e351 2025-10-28)",
        "    -C embed-bitcode=val -- emit bitcode in rlibs (default: yes)\n",
        "        --remap-path-prefix <FROM>=<TO>\n",
    );
    assert_eq!((caps_191.version_major, caps_191.version_minor), (1, 91));
    assert!(!caps_191.embed_metadata_no);
    assert!(caps_191.remap_path_prefix);

    let caps_1101 = caps_from_probe_outputs(
        "rustc 1.101.0 (012345678 2026-12-01)",
        "    -C embed-metadata=val -- emit metadata in rlibs (default: yes)\n",
        "        --remap-path-prefix <FROM>=<TO>\n",
    );
    assert_eq!((caps_1101.version_major, caps_1101.version_minor), (1, 101));
    assert!(caps_1101.embed_metadata_no);
    assert!(caps_1101.remap_path_prefix);

    // Fail-closed: version >= 1.101 without `-C embed-metadata` in help keeps it disabled.
    let caps_1101_missing = caps_from_probe_outputs(
        "rustc 1.101.0 (012345678 2026-12-01)",
        "    -C embed-bitcode=val -- emit bitcode in rlibs\n",
        "        --remap-path-prefix <FROM>=<TO>\n",
    );
    assert!(!caps_1101_missing.embed_metadata_no);

    let bin_1101 = embed_metadata_args(false, &caps_1101, false);
    let bin_191 = embed_metadata_args(false, &caps_191, false);
    assert_eq!(bin_1101, svec(&["-C", "embed-metadata=no"]));
    assert!(bin_191.is_empty());
    assert_ne!(bin_1101, bin_191);

    let rlib_split_1101 = embed_metadata_args(true, &caps_1101, true);
    let rlib_nosplit_1101 = embed_metadata_args(true, &caps_1101, false);
    assert_eq!(rlib_split_1101, svec(&["-C", "embed-metadata=no"]));
    assert!(rlib_nosplit_1101.is_empty());
    assert_ne!(rlib_split_1101, rlib_nosplit_1101);
    assert!(embed_metadata_args(true, &caps_191, true).is_empty());
}

#[test]
fn native_policy_trim_paths_flag_and_cache_tag_isolation() {
    let prof = ProfileSettings::default();
    let default_rel = NativePolicy::for_release(true);
    let default_dev = NativePolicy::for_release(false);
    assert!(default_rel.trim_paths);
    assert!(default_dev.trim_paths);
    assert!(!default_rel.embed_metadata_no);

    let (clean, parsed_off) =
        NativePolicy::parse_universal_flags(&svec(&["zero", "build", "--no-trim-paths"]))
            .expect("parse --no-trim-paths");
    assert!(!parsed_off.trim_paths);
    assert_eq!(clean, svec(&["zero", "build"]));
    assert_ne!(
        default_rel.cache_tag(Some("native"), &prof),
        parsed_off.cache_tag(Some("native"), &prof)
    );

    let (clean_sep, parsed_sep) = NativePolicy::parse_universal_flags(&svec(&[
        "zero",
        "build",
        "--",
        "--no-trim-paths",
    ]))
    .expect("parse after --");
    assert!(parsed_sep.trim_paths);
    assert_eq!(clean_sep, svec(&["zero", "build", "--", "--no-trim-paths"]));

    let caps_1101 = Rustc1101Caps {
        version_major: 1,
        version_minor: 101,
        embed_metadata_no: true,
        remap_path_prefix: true,
    };
    let with_emeta = default_rel.with_rustc_caps(&caps_1101);
    assert!(with_emeta.embed_metadata_no);
    assert_ne!(
        default_rel.cache_tag(Some("native"), &prof),
        with_emeta.cache_tag(Some("native"), &prof)
    );

    let cmd_def = parse_native_build_args(NativeBuildKind::Build, &[]).expect("default cmd");
    let cmd_off = parse_native_build_args(NativeBuildKind::Build, &svec(&["--no-trim-paths"]))
        .expect("no-trim-paths cmd");
    assert!(cmd_def.trim_paths);
    assert!(!cmd_off.trim_paths);
    assert_ne!(cmd_def.trim_paths, cmd_off.trim_paths);
}

#[test]
fn git_cli_fetch_command_args_fail_closed_security() {
    let dest = Path::new("/tmp/zero_git_dest");
    let ok_https = git_cli_fetch_command_args(
        "https://github.com/blindlabs/sample.git",
        "0123456789abcdef0123456789abcdef01234567",
        dest,
    );
    assert!(ok_https.is_ok(), "expected valid https fetch: {ok_https:?}");
    let args = ok_https.as_ref().expect("ok args");
    assert!(args.contains(&"protocol.ext.allow=never".to_owned()));
    assert!(args.contains(&"core.hooksPath=/dev/null".to_owned()));
    assert!(args.contains(&"--".to_owned()));

    let ok_ssh = git_cli_fetch_command_args("git@github.com:blindlabs/sample.git", "v1.2.3", dest);
    assert!(ok_ssh.is_ok(), "expected valid ssh fetch: {ok_ssh:?}");

    let bad_flag_url = git_cli_fetch_command_args("--upload-pack=/bin/sh", "main", dest);
    assert!(bad_flag_url.is_err());
    assert_ne!(ok_https.is_ok(), bad_flag_url.is_ok());

    // Reject SSH authority/host flag-injection (`-oProxyCommand`) and malformed SCP remotes.
    let bad_ssh_host = git_cli_fetch_command_args("ssh://-oProxyCommand=id/repo", "main", dest);
    assert!(bad_ssh_host.is_err());
    assert_ne!(ok_ssh.is_ok(), bad_ssh_host.is_ok());

    let bad_ssh_user_host =
        git_cli_fetch_command_args("ssh://git@-oProxyCommand=id/repo", "main", dest);
    assert!(bad_ssh_user_host.is_err());
    assert_ne!(ok_ssh.is_ok(), bad_ssh_user_host.is_ok());

    let bad_scp_host =
        git_cli_fetch_command_args("git@-oProxyCommand=id:org/repo.git", "main", dest);
    assert!(bad_scp_host.is_err());
    assert_ne!(ok_ssh.is_ok(), bad_scp_host.is_ok());

    assert!(git_cli_fetch_command_args("ssh://-git@github.com/org/repo.git", "main", dest).is_err());
    assert!(git_cli_fetch_command_args("ssh://git@/repo", "main", dest).is_err());
    assert!(git_cli_fetch_command_args("ssh://a@-b@github.com/repo", "main", dest).is_err());
    assert!(git_cli_fetch_command_args("git@github.com:-oProxyCommand=id", "main", dest).is_err());
    assert!(git_cli_fetch_command_args("@github.com:org/repo.git", "main", dest).is_err());
    assert!(git_cli_fetch_command_args("git@:org/repo.git", "main", dest).is_err());

    assert!(git_cli_fetch_command_args("https://github.com/a/b.git", "--upload-pack=/bin/sh", dest).is_err());
    assert!(git_cli_fetch_command_args("ext::sh -c id", "main", dest).is_err());
    assert!(git_cli_fetch_command_args("fd::3", "main", dest).is_err());
    assert!(git_cli_fetch_command_args("https://github.com/a/b.git", "main..HEAD", dest).is_err());
    assert!(git_cli_fetch_command_args("https://github.com/a/b.git", "HEAD@{0}", dest).is_err());
    assert!(git_cli_fetch_command_args("https://github.com/a/b.git", "main", Path::new("-bad")).is_err());
}

#[test]
fn build_trim_path_args_dedupes_and_audit_edge_cases() {
    let args_nested = build_trim_path_args(
        Path::new("/home/alice/cargo/ws/"),
        Some(Path::new("/home/alice/cargo")),
        Some(Path::new("/opt/rustup")),
        Some(Path::new("/home/alice")),
    );
    // Ordered shortest-prefix-first for rustc's reverse (last-match-wins) lookup.
    assert_eq!(
        args_nested,
        svec(&[
            "--remap-path-prefix",
            "/home/alice=/zero-home",
            "--remap-path-prefix",
            "/opt/rustup=/zero-rustup",
            "--remap-path-prefix",
            "/home/alice/cargo=/zero-cargo",
            "--remap-path-prefix",
            "/home/alice/cargo/ws=/zero-src",
        ])
    );

    // Duplicate path prefers highest priority label (`/zero-src`).
    let args_dup = build_trim_path_args(
        Path::new("/home/alice"),
        None,
        None,
        Some(Path::new("/home/alice/")),
    );
    assert_eq!(args_dup, svec(&["--remap-path-prefix", "/home/alice=/zero-src"]));

    // Audit skips empty / bare `/` prefixes and counts non-overlapping occurrences.
    let audit = audit_binary_path_leaks(
        b"xx/home/alice/a.rsyy/home/alice/b.rszz",
        &["", "/", "/home/alice/"],
    );
    assert!(!audit.clean);
    assert_eq!(audit.leak_count, 2);
    assert_eq!(audit.matched_prefixes, svec(&["/home/alice"]));
}
