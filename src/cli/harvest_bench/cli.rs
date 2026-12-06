//! CLI argument parser and dispatcher for `zero --harvest-bench`.

#![forbid(unsafe_code)]

use std::path::PathBuf;

use crate::cli::bench_h2h::H2hFormat;
use crate::cli::parse_u64_seed_str;

use super::run_harvest_bench;
use super::run_harvest_self_check;
use super::taxonomy::format_harvest_report;
use super::types::HarvestBenchConfig;

/// Parsed `--harvest-bench` CLI action.
#[derive(Debug, PartialEq, Eq)]
pub enum HarvestCliAction {
    Run(HarvestBenchConfig),
    SelfCheckOnly { seed: u64, mutate_1bit: bool },
}

fn next_arg<'a>(it: &mut std::slice::Iter<'a, String>, flag: &str) -> Result<&'a str, String> {
    it.next()
        .map(String::as_str)
        .ok_or_else(|| format!("{flag} requires a value"))
}

/// Attempts to parse `--harvest-bench` / `harvest-bench` CLI arguments.
/// Returns `Ok(None)` when `args[1]` belongs to another command.
pub fn try_parse_harvest_cli(args: &[String]) -> Result<Option<HarvestCliAction>, String> {
    let Some(cmd) = args.get(1).map(String::as_str) else {
        return Ok(None);
    };
    if cmd != "--harvest-bench" && cmd != "harvest-bench" {
        return Ok(None);
    }
    let mut corpus: Option<PathBuf> = None;
    let mut cfg = HarvestBenchConfig::with_corpus(PathBuf::new());
    let mut mutate_1bit = false;
    let mut it = args[2..].iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--out" => cfg.out_dir = PathBuf::from(next_arg(&mut it, "--out")?),
            "--seed" => cfg.seed = parse_u64_seed_str(next_arg(&mut it, "--seed")?)?,
            "--min-total" => {
                let raw = next_arg(&mut it, "--min-total")?;
                cfg.min_total = raw
                    .parse()
                    .map_err(|e| format!("invalid --min-total `{raw}`: {e}"))?;
            }
            "--max-crates" => {
                let raw = next_arg(&mut it, "--max-crates")?;
                cfg.max_crates = raw
                    .parse()
                    .map_err(|e| format!("invalid --max-crates `{raw}`: {e}"))?;
            }
            "--exclusions" => {
                cfg.exclusions_txt_path = PathBuf::from(next_arg(&mut it, "--exclusions")?);
            }
            "--holdout-sha256" => {
                cfg.holdout_sha256_path = PathBuf::from(next_arg(&mut it, "--holdout-sha256")?);
            }
            "--tv" => cfg.verify_tv = true,
            "--self-check" => cfg.self_check = true,
            "--inject-1bit-fault" => mutate_1bit = true,
            "--format" => cfg.format = H2hFormat::parse(next_arg(&mut it, "--format")?)?,
            other if !other.starts_with('-') && corpus.is_none() => {
                corpus = Some(PathBuf::from(other));
            }
            other => return Err(format!("unknown flag `{other}` for --harvest-bench")),
        }
    }
    if let Some(dir) = corpus {
        cfg.corpus_dir = dir;
        if mutate_1bit {
            return Ok(Some(HarvestCliAction::SelfCheckOnly {
                seed: cfg.seed,
                mutate_1bit: true,
            }));
        }
        return Ok(Some(HarvestCliAction::Run(cfg)));
    }
    if cfg.self_check || mutate_1bit {
        return Ok(Some(HarvestCliAction::SelfCheckOnly {
            seed: cfg.seed,
            mutate_1bit,
        }));
    }
    Err("--harvest-bench requires <corpus_dir> (or --self-check)".to_owned())
}

/// Executes a parsed [`HarvestCliAction`] and prints its report.
pub fn run_harvest_cli_action(action: HarvestCliAction) -> Result<(), String> {
    match action {
        HarvestCliAction::SelfCheckOnly { seed, mutate_1bit } => {
            run_harvest_self_check(seed, mutate_1bit)?;
            println!("[HARVEST-SELF-CHECK] pass seed=0x{seed:016x}");
            Ok(())
        }
        HarvestCliAction::Run(cfg) => {
            let rep = run_harvest_bench(&cfg)?;
            println!("{}", format_harvest_report(&rep, cfg.format));
            if !rep.gate_pass {
                return Err(format!(
                    "harvest-bench failed closed: {}",
                    rep.failure_reasons.join(", ")
                ));
            }
            Ok(())
        }
    }
}
