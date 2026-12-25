// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! macOS Seatbelt SBPL profile and pinned `zero-agx-dispatch` worker planning/receipt verification.

use super::binarch::{build_agx_binarch, locate_agx_code};
use super::device::{AGX_MAX_TG_THREADS, AgxDispatchConfig};

fn ct_eq_bytes(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

fn is_safe_sbpl_path(p: &str) -> bool {
    !p.is_empty()
        && p.starts_with('/')
        && !p.contains("..")
        && !p.bytes().any(|b| {
            matches!(
                b,
                b'"' | b'(' | b')' | b';' | b'|' | b'&' | b'$' | b'`' | b'\0' | b'\n' | b'\r'
            )
        })
}

fn is_forbidden_shell(bin: &str) -> bool {
    matches!(
        bin.rsplit('/').next().unwrap_or(bin),
        "sh" | "bash" | "zsh" | "dash" | "fish" | "ash" | "ksh"
    )
}

/// Build macOS Seatbelt SBPL profile: `(deny default)(deny network*)`,
/// single pinned `dispatch_bin`, writes restricted to `scratch_dir`.
pub fn build_macos_seatbelt_profile(
    scratch_dir: &str,
    dispatch_bin: &str,
) -> Result<String, String> {
    if !is_safe_sbpl_path(scratch_dir)
        || !is_safe_sbpl_path(dispatch_bin)
        || is_forbidden_shell(dispatch_bin)
    {
        return Err("invalid or forbidden Seatbelt path/binary".into());
    }
    Ok(format!(
        "(version 1)(deny default)(deny network*)(allow process-exec (literal \"{dispatch_bin}\"))(allow process-fork)(allow sysctl-read)(allow mach-lookup)(allow iokit-open)(allow iokit-get-properties)(allow file-read*)(allow file-issue-extension)(allow file-write* (subpath \"{scratch_dir}\") (subpath \"/private{scratch_dir}\") (literal \"/dev/null\") (subpath \"/private/var/folders\"))"
    ))
}

/// Build zero-shell `/usr/bin/sandbox-exec` argv for Seatbelt-bounded Metal AGX `reload-exec`.
pub fn build_seatbelt_agx_worker_argv(
    scratch_dir: &str,
    dispatch_bin: &str,
    metal_path: &str,
    entry: &str,
    binarch_path: &str,
    expected_sha256_hex: &str,
    cfg: AgxDispatchConfig,
) -> Result<Vec<String>, String> {
    let sbpl = build_macos_seatbelt_profile(scratch_dir, dispatch_bin)?;
    if !is_safe_sbpl_path(metal_path)
        || !is_safe_sbpl_path(binarch_path)
        || entry.is_empty()
        || is_forbidden_shell(entry)
        || !entry.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        || expected_sha256_hex.len() != 64
        || !expected_sha256_hex
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        || cfg.grid_threads[0] == 0
        || cfg.tg_threads[0] == 0
        || (cfg.tg_threads[0] as usize) > AGX_MAX_TG_THREADS
    {
        return Err("invalid Seatbelt AGX worker arguments".into());
    }
    Ok(vec![
        "/usr/bin/sandbox-exec".into(),
        "-p".into(),
        sbpl,
        dispatch_bin.into(),
        "reload-exec".into(),
        metal_path.into(),
        entry.into(),
        binarch_path.into(),
        cfg.grid_threads[0].to_string(),
        cfg.grid_threads[1].max(1).to_string(),
        cfg.tg_threads[0].to_string(),
        cfg.tg_threads[1].max(1).to_string(),
        "--expect-sha256".into(),
        expected_sha256_hex.into(),
    ])
}

/// Direct G14X AGX `0xcbfebabe` emit (zero `xcrun metal`) + constant-time `SHA-256` pin + Seatbelt argv.
pub fn emit_pinned_agx_binarch_and_seatbelt_plan(
    code: &[u8],
    scratch_dir: &str,
    dispatch_bin: &str,
    metal_path: &str,
    entry: &str,
    binarch_path: &str,
    cfg: AgxDispatchConfig,
) -> Result<(Vec<u8>, [u8; 32], Vec<String>), String> {
    if code.is_empty() || code.len() % 2 != 0 {
        return Err("invalid G14X AGX code slice".into());
    }
    let binarch = build_agx_binarch(code);
    let _ = locate_agx_code(&binarch)?;
    let pin = crate::ir::util::sha256_bytes(&binarch);
    let hex = crate::ir::util::sha256_hex(&binarch);
    let argv = build_seatbelt_agx_worker_argv(
        scratch_dir,
        dispatch_bin,
        metal_path,
        entry,
        binarch_path,
        &hex,
        cfg,
    )?;
    Ok((binarch, pin, argv))
}

/// Fail-closed verifier for Seatbelt-bounded `zero-agx-dispatch reload-exec` stdout receipts.
pub fn verify_seatbelt_worker_receipt(
    stdout: &str,
    expected_sha256_hex: &str,
    expected_fn: &str,
) -> Result<String, String> {
    if stdout.contains("ARCHIVE_MAGIC_REJECTED") || stdout.contains("ARCHIVE_SHA256_MISMATCH") {
        return Err("Seatbelt worker archive tamper".into());
    }
    let line = stdout
        .lines()
        .find(|l| l.contains("ZERO_AGX_GPU_OK"))
        .ok_or("missing ZERO_AGX_GPU_OK")?;
    let want_fn = format!("fn={expected_fn}");
    if !line.contains("mode=reload-exec") || !line.split_whitespace().any(|t| t == want_fn) {
        return Err("Seatbelt receipt mode/fn mismatch".into());
    }
    let got_sha = line
        .split_whitespace()
        .find_map(|t| t.strip_prefix("binarch_sha256="))
        .ok_or("missing binarch_sha256")?;
    if expected_sha256_hex.len() != 64
        || !ct_eq_bytes(got_sha.as_bytes(), expected_sha256_hex.as_bytes())
    {
        return Err("Seatbelt receipt sha256 mismatch".into());
    }
    Ok(crate::ir::util::sha256_hex(line.as_bytes()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::device::AgxDevice;
    use super::super::isa::{encode_agx_mov, encode_agx_stop};

    #[test]
    fn agx_device_pinned_binarch_and_seatbelt_worker_knockouts() {
        let mut code = Vec::new();
        code.extend_from_slice(&encode_agx_mov(0, 7).expect("mov"));
        code.extend_from_slice(&encode_agx_stop());
        let cfg = AgxDispatchConfig::threads([32, 1, 1], [32, 1, 1], 0);
        let d = "/usr/local/bin/zero-agx-dispatch";
        let (binarch, good_sha, argv) = emit_pinned_agx_binarch_and_seatbelt_plan(
            &code, "/tmp/sb1", d, "/tmp/sb1/k.metal", "add1_k", "/tmp/sb1/k.binarch", cfg,
        )
        .expect("direct emit");
        assert!(emit_pinned_agx_binarch_and_seatbelt_plan(
            &[], "/tmp/a", d, "/tmp/a/k.metal", "add1_k", "/tmp/a/k.binarch", cfg,
        )
        .is_err());
        assert!(emit_pinned_agx_binarch_and_seatbelt_plan(
            &[0u8; 3], "/tmp/a", d, "/tmp/a/k.metal", "add1_k", "/tmp/a/k.binarch", cfg,
        )
        .is_err());
        let mut code2 = Vec::new();
        code2.extend_from_slice(&encode_agx_mov(0, 9).expect("mov2"));
        code2.extend_from_slice(&encode_agx_stop());
        let (_, sha2, argv2) = emit_pinned_agx_binarch_and_seatbelt_plan(
            &code2, "/tmp/sb1", d, "/tmp/sb1/k.metal", "add1_k", "/tmp/sb1/k.binarch", cfg,
        )
        .expect("emit2");
        assert_ne!(good_sha, sha2);
        assert_ne!(argv.last(), argv2.last());
        let mut dev = AgxDevice::new();
        assert_eq!(
            dev.dispatch_binarch_pinned(&binarch, &good_sha, cfg)
                .expect("pinned")
                .threadgroups_executed,
            1
        );
        let mut bad_sha = good_sha;
        bad_sha[0] ^= 0x01;
        assert!(dev.dispatch_binarch_pinned(&binarch, &bad_sha, cfg).is_err());
        let mut dg = binarch.clone();
        dg[1] = 0xca;
        assert!(dev
            .dispatch_binarch_pinned(&dg, &crate::ir::util::sha256_bytes(&dg), cfg)
            .is_err());
        let hex = crate::ir::util::sha256_hex(&binarch);
        assert_eq!(argv[0], "/usr/bin/sandbox-exec");
        assert!(argv[2].contains("(deny default)(deny network*)"));
        let ok_out = format!(
            "ZERO_AGX_GPU_OK gpu=\"Apple M2 Max\" mode=reload-exec fn=add1_k binarch_sha256={hex} gpu_ms=0.808"
        );
        let r1 = verify_seatbelt_worker_receipt(&ok_out, &hex, "add1_k").expect("receipt ok");
        assert_ne!(r1, hex);
        assert!(verify_seatbelt_worker_receipt(
            &ok_out.replace("reload-exec", "dispatch"),
            &hex,
            "add1_k"
        )
        .is_err());
        assert!(verify_seatbelt_worker_receipt(&ok_out, &hex, "other_k").is_err());
        assert!(verify_seatbelt_worker_receipt(
            &ok_out,
            &crate::ir::util::sha256_hex(b"other"),
            "add1_k"
        )
        .is_err());
        assert!(verify_seatbelt_worker_receipt(
            "ARCHIVE_MAGIC_REJECTED=cbcababe",
            &hex,
            "add1_k"
        )
        .is_err());
        for (s, b, m, h) in [
            ("/tmp/a", "/bin/sh", "/tmp/a/k.metal", hex.as_str()),
            ("/tmp/a\") (allow network*)", d, "/tmp/a/k.metal", hex.as_str()),
            ("/tmp/a", d, "/tmp/../etc/passwd", hex.as_str()),
            ("/tmp/a", d, "/tmp/a/k.metal", "deadbeef"),
        ] {
            assert!(build_seatbelt_agx_worker_argv(
                s, b, m, "add1_k", "/tmp/a/k.binarch", h, cfg
            )
            .is_err());
        }
    }
}
