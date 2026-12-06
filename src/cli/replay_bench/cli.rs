//! CLI argument parser and runner for `zero --replay-bench`.

#![forbid(unsafe_code)]

use std::env;
use std::path::PathBuf;

use crate::cli::bench_h2h::H2hFormat;
use crate::cli::parse_u64_seed_str;

use super::runner::{execute_replay_bench, format_replay_report, run_replay_self_check};
use super::types::ReplayBenchConfig;

/// Parsed `--replay-bench` CLI action.
#[derive(Debug, PartialEq, Eq)]
pub enum ReplayCliAction {
    Run(ReplayBenchConfig),
    SelfCheck { seed: u64, mutate_1bit: bool },
}

fn take_opt<'a>(args: &'a [String], idx: &mut usize, name: &str) -> Result<&'a str, String> {
    let val = args
        .get(*idx + 1)
        .ok_or_else(|| format!("{name} requires an argument"))?;
    *idx += 2;
    Ok(val.as_str())
}

/// Attempts to parse `--replay-bench` / `replay-bench` CLI flags.
/// Returns `Ok(None)` when `args[1]` is a different command.
pub fn try_parse_replay_cli(args: &[String]) -> Result<Option<ReplayCliAction>, String> {
    let cmd = match args.get(1).map(String::as_str) {
        Some("--replay-bench" | "replay-bench") => true,
        _ => false,
    };
    if !cmd {
        return Ok(None);
    }
    let mut cfg = ReplayBenchConfig::default();
    let mut mutate_1bit = false;
    let mut idx = 2usize;
    while idx < args.len() {
        let cur = args[idx].as_str();
        if cur == "--strict-simd" {
            cfg.strict_simd = true;
            idx += 1;
        } else if cur == "--self-check" {
            cfg.self_check = true;
            idx += 1;
        } else if cur == "--inject-1bit-fault" {
            mutate_1bit = true;
            idx += 1;
        } else if cur == "--corpus" {
            cfg.corpus_dir = Some(PathBuf::from(take_opt(args, &mut idx, cur)?));
        } else if cur == "--zero-cc-bin" {
            cfg.zero_cc_bin = Some(PathBuf::from(take_opt(args, &mut idx, cur)?));
        } else if cur == "--seed" {
            cfg.seed = parse_u64_seed_str(take_opt(args, &mut idx, cur)?)?;
        } else if cur == "--format" {
            cfg.format = H2hFormat::parse(take_opt(args, &mut idx, cur)?)?;
        } else {
            return Err(format!("unknown flag `{cur}` for --replay-bench"));
        }
    }
    if mutate_1bit {
        return Ok(Some(ReplayCliAction::SelfCheck {
            seed: cfg.seed,
            mutate_1bit: true,
        }));
    }
    Ok(Some(ReplayCliAction::Run(cfg)))
}

/// Executes a parsed [`ReplayCliAction`] and prints its side-by-side report.
pub fn run_replay_cli_action(action: ReplayCliAction) -> Result<(), String> {
    match action {
        ReplayCliAction::SelfCheck { seed, mutate_1bit } => {
            run_replay_self_check(seed, mutate_1bit)?;
            println!("[REPLAY-SELF-CHECK] pass seed=0x{seed:016x}");
            Ok(())
        }
        ReplayCliAction::Run(mut cfg) => {
            if cfg.zero_cc_bin.is_none() {
                cfg.zero_cc_bin = env::var_os("ZERO_CC_BIN")
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from);
            }
            let rep = execute_replay_bench(&cfg)?;
            println!("{}", format_replay_report(&rep, cfg.format));
            if !rep.no_masking_invariant {
                return Err(
                    "replay-bench failed closed: J_legacy/J_cal invariant violated".to_owned(),
                );
            }
            Ok(())
        }
    }
}
