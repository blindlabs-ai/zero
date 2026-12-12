//! CLI argument parser and command dispatchers for v0.3.0 verification scorecard flags
//! (`--scorecard`, `--corpus-funnel`, `--fuzz-monoid-tv`, `--commutator-audit`,
//! `--h2h-zipf --strict-simd`, and `check-tcb --full-chain`), keeping `main.rs` lean.

#![forbid(unsafe_code)]

use std::env;
use std::path::{Path, PathBuf};

use crate::cli::bench_h2h::H2hFormat;
use crate::cli::h2h_zipf::run_zipf_h2h_bench_with_mode;
use crate::cli::parse_u64_seed_str;
use crate::cli::scorecard::dudect::{format_full_chain_tcb, run_check_tcb_full_chain};
use crate::cli::scorecard::funnel::{compute_corpus_funnel, format_corpus_funnel};
use crate::cli::scorecard::runner::{
    execute_zero_scorecard, format_commutator_audit_report, format_monoid_fuzz_report,
    format_zero_scorecard, run_commutator_live, run_monoid_fuzz_live,
};

/// Parsed v0.3.0 scorecard / audit CLI action.
#[derive(Debug, PartialEq, Eq)]
pub enum ScorecardCliAction {
    Scorecard {
        corpus_dir: Option<PathBuf>,
        zero_cc_bin: Option<PathBuf>,
        seed: u64,
        count: usize,
        z3_timeout_ms: u64,
        format: H2hFormat,
    },
    CorpusFunnel {
        dir: PathBuf,
        format: H2hFormat,
    },
    FuzzMonoidTv {
        seed: u64,
        count: usize,
        z3_timeout_ms: u64,
        format: H2hFormat,
    },
    CommutatorAudit {
        seed: u64,
        format: H2hFormat,
    },
    H2hZipfStrictSimd {
        zero_cc_bin: Option<PathBuf>,
        format: H2hFormat,
        strict_simd: bool,
    },
    CheckTcbFullChain {
        format: H2hFormat,
    },
}

fn parse_u64_seed_arg(raw: &str) -> Result<u64, String> {
    parse_u64_seed_str(raw)
}

fn parse_fmt_arg(val: &str) -> Result<H2hFormat, String> {
    H2hFormat::parse(val)
}

/// Attempts to parse v0.3.0 scorecard/funnel/monoid/commutator/full-chain CLI flags.
/// Returns `Ok(None)` when `args[1]` belongs to legacy CLI handling.
pub fn try_parse_scorecard_cli(args: &[String]) -> Result<Option<ScorecardCliAction>, String> {
    let Some(cmd) = args.get(1).map(String::as_str) else {
        return Ok(None);
    };
    match cmd {
        "--scorecard" | "scorecard" => {
            let mut corpus_dir = None;
            let mut zero_cc_bin = None;
            let mut seed = 0x5EED_0030_5AFE_0001u64;
            let mut count = 64usize;
            let mut z3_timeout_ms = 5_000u64;
            let mut format = H2hFormat::Md;
            let mut i = 2;
            while let Some(arg) = args.get(i) {
                match arg.as_str() {
                    "--corpus" | "--dir" => {
                        let v = args.get(i + 1).ok_or("--corpus requires <dir>")?;
                        corpus_dir = Some(PathBuf::from(v));
                        i += 2;
                    }
                    "--zero-cc-bin" => {
                        let v = args.get(i + 1).ok_or("--zero-cc-bin requires <path>")?;
                        zero_cc_bin = Some(PathBuf::from(v));
                        i += 2;
                    }
                    "--seed" => {
                        let v = args.get(i + 1).ok_or("--seed requires <u64|0xhex>")?;
                        seed = parse_u64_seed_arg(v)?;
                        i += 2;
                    }
                    "--count" => {
                        let v = args.get(i + 1).ok_or("--count requires <N>")?;
                        count = v.parse().map_err(|e| format!("invalid count `{v}`: {e}"))?;
                        i += 2;
                    }
                    "--z3-timeout-ms" => {
                        let v = args.get(i + 1).ok_or("--z3-timeout-ms requires <ms>")?;
                        z3_timeout_ms = v
                            .parse()
                            .map_err(|e| format!("invalid timeout `{v}`: {e}"))?;
                        i += 2;
                    }
                    "--format" => {
                        let v = args.get(i + 1).ok_or("--format requires md|json|text")?;
                        format = parse_fmt_arg(v)?;
                        i += 2;
                    }
                    other => return Err(format!("unknown flag `{other}` for --scorecard")),
                }
            }
            Ok(Some(ScorecardCliAction::Scorecard {
                corpus_dir,
                zero_cc_bin,
                seed,
                count,
                z3_timeout_ms,
                format,
            }))
        }
        "--corpus-funnel" | "corpus-funnel" => {
            let mut dir = None;
            let mut format = H2hFormat::Md;
            let mut i = 2;
            while let Some(arg) = args.get(i) {
                if arg == "--format" {
                    let v = args.get(i + 1).ok_or("--format requires md|json|text")?;
                    format = parse_fmt_arg(v)?;
                    i += 2;
                } else if !arg.starts_with('-') && dir.is_none() {
                    dir = Some(PathBuf::from(arg));
                    i += 1;
                } else {
                    return Err(format!("unknown flag `{arg}` for --corpus-funnel"));
                }
            }
            let dir = dir.ok_or("--corpus-funnel requires <dir>")?;
            Ok(Some(ScorecardCliAction::CorpusFunnel { dir, format }))
        }
        "--fuzz-monoid-tv" | "fuzz-monoid-tv" => {
            let mut seed = None;
            let mut count = 64usize;
            let mut z3_timeout_ms = 5_000u64;
            let mut format = H2hFormat::Text;
            let mut i = 2;
            while let Some(arg) = args.get(i) {
                match arg.as_str() {
                    "--seed" => {
                        let v = args.get(i + 1).ok_or("--seed requires <u64|0xhex>")?;
                        seed = Some(parse_u64_seed_arg(v)?);
                        i += 2;
                    }
                    "--count" => {
                        let v = args.get(i + 1).ok_or("--count requires <N>")?;
                        count = v.parse().map_err(|e| format!("invalid count `{v}`: {e}"))?;
                        if count == 0 {
                            return Err("--count must be >= 1".to_owned());
                        }
                        i += 2;
                    }
                    "--z3-timeout-ms" => {
                        let v = args.get(i + 1).ok_or("--z3-timeout-ms requires <ms>")?;
                        z3_timeout_ms = v
                            .parse()
                            .map_err(|e| format!("invalid timeout `{v}`: {e}"))?;
                        i += 2;
                    }
                    "--format" => {
                        let v = args.get(i + 1).ok_or("--format requires md|json|text")?;
                        format = parse_fmt_arg(v)?;
                        i += 2;
                    }
                    other => return Err(format!("unknown flag `{other}` for --fuzz-monoid-tv")),
                }
            }
            let seed = seed.ok_or("--fuzz-monoid-tv requires --seed <u64|0xhex>")?;
            Ok(Some(ScorecardCliAction::FuzzMonoidTv {
                seed,
                count,
                z3_timeout_ms,
                format,
            }))
        }
        "--commutator-audit" | "commutator-audit" => {
            let mut seed = 0xC0DE_0030_1145_0001u64;
            let mut format = H2hFormat::Text;
            let mut i = 2;
            while let Some(arg) = args.get(i) {
                match arg.as_str() {
                    "--seed" => {
                        let v = args.get(i + 1).ok_or("--seed requires <u64|0xhex>")?;
                        seed = parse_u64_seed_arg(v)?;
                        i += 2;
                    }
                    "--format" => {
                        let v = args.get(i + 1).ok_or("--format requires md|json|text")?;
                        format = parse_fmt_arg(v)?;
                        i += 2;
                    }
                    other => return Err(format!("unknown flag `{other}` for --commutator-audit")),
                }
            }
            Ok(Some(ScorecardCliAction::CommutatorAudit { seed, format }))
        }
        "--h2h-zipf" | "h2h-zipf" if args.iter().any(|a| a == "--strict-simd") => {
            let mut zero_cc_bin = None;
            let mut format = H2hFormat::Md;
            let mut i = 2;
            while let Some(arg) = args.get(i) {
                match arg.as_str() {
                    "--strict-simd" => i += 1,
                    "--zero-cc-bin" => {
                        let v = args.get(i + 1).ok_or("--zero-cc-bin requires <path>")?;
                        zero_cc_bin = Some(PathBuf::from(v));
                        i += 2;
                    }
                    "--format" => {
                        let v = args.get(i + 1).ok_or("--format requires md|json|text")?;
                        format = parse_fmt_arg(v)?;
                        i += 2;
                    }
                    other => return Err(format!("unknown flag `{other}` for --h2h-zipf")),
                }
            }
            Ok(Some(ScorecardCliAction::H2hZipfStrictSimd {
                zero_cc_bin,
                format,
                strict_simd: true,
            }))
        }
        "check-tcb" if args.iter().any(|a| a == "--full-chain") => {
            let mut format = H2hFormat::Text;
            let mut i = 2;
            while let Some(arg) = args.get(i) {
                match arg.as_str() {
                    "--full-chain" => i += 1,
                    "--format" => {
                        let v = args.get(i + 1).ok_or("--format requires md|json|text")?;
                        format = parse_fmt_arg(v)?;
                        i += 2;
                    }
                    other => return Err(format!("unknown flag `{other}` for check-tcb")),
                }
            }
            Ok(Some(ScorecardCliAction::CheckTcbFullChain { format }))
        }
        _ => Ok(None),
    }
}

/// Executes a parsed [`ScorecardCliAction`] and prints its report to stdout.
pub fn run_scorecard_cli_action(
    action: ScorecardCliAction,
    workspace_root: &Path,
) -> Result<(), String> {
    match action {
        ScorecardCliAction::Scorecard {
            corpus_dir,
            zero_cc_bin,
            seed,
            count,
            z3_timeout_ms,
            format,
        } => {
            let zcc = zero_cc_bin.or_else(|| {
                env::var_os("ZERO_CC_BIN")
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
            });
            let sc = execute_zero_scorecard(
                workspace_root,
                corpus_dir.as_deref(),
                zcc.as_deref(),
                seed,
                count,
                z3_timeout_ms,
            )?;
            println!("{}", format_zero_scorecard(&sc, format));
            if !sc.overall_pass {
                return Err(format!(
                    "scorecard failed closed: {}",
                    sc.failure_reasons.join(", ")
                ));
            }
            Ok(())
        }
        ScorecardCliAction::CorpusFunnel { dir, format } => {
            let rep = compute_corpus_funnel(&dir)?;
            println!("{}", format_corpus_funnel(&rep, format));
            if !rep.counts.is_monotonic() {
                return Err("corpus funnel violated monotonicity".to_owned());
            }
            Ok(())
        }
        ScorecardCliAction::FuzzMonoidTv {
            seed,
            count,
            z3_timeout_ms,
            format,
        } => {
            let slice = run_monoid_fuzz_live(seed, count, z3_timeout_ms)?;
            println!("{}", format_monoid_fuzz_report(&slice, format));
            if !slice.pass {
                return Err(format!(
                    "monoid fuzz TV failed closed ({}, p_sup={:.4})",
                    crate::cli::scorecard::runner::monoid_support_banner(&slice),
                    slice.p_sup_monoid_avx2
                ));
            }
            Ok(())
        }
        ScorecardCliAction::CommutatorAudit { seed, format } => {
            let rep = run_commutator_live(seed)?;
            println!("{}", format_commutator_audit_report(&rep, format));
            if !rep.pass {
                return Err(format!(
                    "commutator audit failed closed (defects={}/{})",
                    rep.defect_count, rep.total_trials
                ));
            }
            Ok(())
        }
        ScorecardCliAction::H2hZipfStrictSimd {
            zero_cc_bin,
            format,
            strict_simd,
        } => {
            let zcc = zero_cc_bin.or_else(|| {
                env::var_os("ZERO_CC_BIN")
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
            });
            let out = run_zipf_h2h_bench_with_mode(zcc.as_deref(), format, strict_simd)?;
            println!("{out}");
            Ok(())
        }
        ScorecardCliAction::CheckTcbFullChain { format } => {
            let rep = run_check_tcb_full_chain(workspace_root)?;
            println!("{}", format_full_chain_tcb(&rep, format));
            if !rep.pass {
                return Err(format!(
                    "check-tcb --full-chain failed (structural={}, bisim={}/{}, dudect_ct={})",
                    rep.structural_tcb_pass,
                    rep.online_elf_bisim_unsat,
                    rep.online_elf_bisim_checked,
                    rep.dudect_constant_time_pass
                ));
            }
            Ok(())
        }
    }
}
