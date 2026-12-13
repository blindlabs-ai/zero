//! Streamed `rustc` execution capturing `.rmeta` artifact readiness notifications.

#![forbid(unsafe_code)]

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Extracts `"artifact":"..."` from a rustc `--json=artifacts` metadata line.
pub(crate) fn parse_rustc_rmeta_artifact(line: &str) -> Option<PathBuf> {
    if !line.contains("\"$message_type\":\"artifact\"") || !line.contains("\"emit\":\"metadata\"") {
        return None;
    }
    let key = "\"artifact\":\"";
    let start = line.find(key)? + key.len();
    let rest = &line[start..];
    let mut path = String::with_capacity(rest.len());
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        if c == '"' {
            break;
        }
        if c == '\\' {
            if let Some(esc) = chars.next() {
                path.push(esc);
            }
        } else {
            path.push(c);
        }
    }
    (!path.is_empty()).then(|| PathBuf::from(path))
}

/// Runs `rustc` streaming JSON stderr lines so `on_rmeta` fires immediately on `.rmeta` emission.
pub(crate) fn run_rustc_streamed(
    rustc_bin: &Path,
    args: &[String],
    envs: &[(String, String)],
    on_rmeta: Option<&(dyn Fn(PathBuf) + Sync)>,
) -> Result<(), String> {
    let mut cmd = Command::new(rustc_bin);
    cmd.args(args).envs(envs.iter().cloned());
    if let Some(cb) = on_rmeta {
        let mut child = cmd
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("spawn rustc: {e}"))?;
        let mut diag = String::new();
        let mut emitted = false;
        if let Some(stderr) = child.stderr.take() {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                if !emitted
                    && let Some(p) = parse_rustc_rmeta_artifact(&line)
                {
                    emitted = true;
                    cb(p);
                } else if !line.contains("\"$message_type\":\"artifact\"") {
                    if !diag.is_empty() {
                        diag.push('\n');
                    }
                    diag.push_str(&line);
                }
            }
        }
        let status = child.wait().map_err(|e| format!("wait rustc: {e}"))?;
        if !status.success() {
            return Err(format!("rustc exited with {status}:\n{diag}"));
        }
        Ok(())
    } else {
        let out = cmd.output().map_err(|e| format!("spawn rustc: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "rustc exited with {}:\n{}",
                out.status,
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        Ok(())
    }
}
