// Copyright 2026 BlindLabs
//! In-process zero-dependency hot-loop stack-spill auditor for `zero`.
//!
//! Supports two exact inspection backends:
//! 1. Direct x86-64 machine-code decoding via `crate::tv::x86_decode` (used for
//!    `zero`'s own lowered byte streams during `compile` / `verify`).
//! 2. External ELF binary/object inspection via `objdump -d` (used for `rustc`
//!    artifacts produced by `zero build` / `zero run` / `zero test`).

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::tv::smt2_fp_mem::VexFpOp;
use crate::tv::x86_decode::{
    DecodedEvexKind, DecodedMem, MemAddr, RBP, RSP, RmOperand, X86Op, decode_one_insn,
    decode_x86_stream,
};

/// One stack-frame memory access detected inside a hot loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpillSite {
    pub func: String,
    pub offset: usize,
    pub detail: String,
}

/// Per-function hot-loop stack-spill statistics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FunctionSpillReport {
    pub name: String,
    pub total_insns: usize,
    pub loop_insns: usize,
    pub rsp_mem: usize,
    pub sites: Vec<SpillSite>,
}

/// Aggregate spill-audit report returned by in-process or ELF audits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpillReport {
    pub source: String,
    pub target: String,
    pub total_insns: usize,
    pub loop_insns: usize,
    pub rsp_mem: usize,
    pub functions: Vec<FunctionSpillReport>,
    pub sites: Vec<SpillSite>,
}

impl SpillReport {
    /// Formats a compact machine-readable receipt line.
    #[must_use]
    pub fn format_summary(&self) -> String {
        let status = if self.rsp_mem == 0 { "ok" } else { "spill" };
        format!(
            "SPILL_AUDIT target={} source={} fns={} total_insns={} loop_insns={} rsp_mem={} status={status}",
            self.target,
            self.source,
            self.functions.len(),
            self.total_insns,
            self.loop_insns,
            self.rsp_mem
        )
    }

    /// Merges another report into `self`.
    pub fn merge(&mut self, other: SpillReport) {
        self.total_insns += other.total_insns;
        self.loop_insns += other.loop_insns;
        self.rsp_mem += other.rsp_mem;
        self.functions.extend(other.functions);
        self.sites.extend(other.sites);
    }
}

/// Fails closed when any guarded hot loop touches stack-frame memory (`rsp_mem > 0`).
pub fn enforce_zero_spills(report: &SpillReport) -> Result<(), String> {
    if report.rsp_mem == 0 {
        return Ok(());
    }
    let offenders: Vec<String> = report
        .functions
        .iter()
        .filter(|f| f.rsp_mem > 0)
        .map(|f| format!("{}(rsp_mem={})", f.name, f.rsp_mem))
        .collect();
    let list = if offenders.is_empty() {
        report.target.clone()
    } else {
        offenders.join(", ")
    };
    let sample = report
        .sites
        .first()
        .map(|s| format!("; first site {}+0x{:x}: {}", s.func, s.offset, s.detail))
        .unwrap_or_default();
    Err(format!(
        "hot-loop stack spill audit failed closed (rsp_mem={}) in {list}{sample} (hint: reduce register pressure in the hot loop or pass --portable)",
        report.rsp_mem
    ))
}

/// Runs in-process x86-64 spill audit, optionally emits summary to `stderr`, and enforces
/// `rsp_mem == 0` when `fail_on_spill` is `true`.
pub fn audit_and_report_x86(
    fn_name: &str,
    code: &[u8],
    fail_on_spill: bool,
    emit_summary: bool,
) -> Result<SpillReport, String> {
    let rep = audit_x86_code_bytes(fn_name, code)?;
    if emit_summary || fail_on_spill {
        eprintln!("{}", rep.format_summary());
    }
    if fail_on_spill {
        enforce_zero_spills(&rep)?;
    }
    Ok(rep)
}

fn mem_touches_stack(m: MemAddr) -> bool {
    matches!(m.base, Some(RSP) | Some(RBP))
}

fn decoded_mem_touches_stack(m: DecodedMem) -> bool {
    matches!(m.base, Some(RSP) | Some(RBP))
}

fn rm_touches_stack(rm: RmOperand) -> Option<MemAddr> {
    match rm {
        RmOperand::Mem(m) if mem_touches_stack(m) => Some(m),
        _ => None,
    }
}

fn vex_fp_rm(op: VexFpOp) -> RmOperand {
    match op {
        VexFpOp::MovssLoad { rm, .. }
        | VexFpOp::MovssStore { rm, .. }
        | VexFpOp::MovVec { rm, .. }
        | VexFpOp::MovVecStore { rm, .. }
        | VexFpOp::Unpcklps { rm, .. }
        | VexFpOp::ScalarAlu { rm, .. }
        | VexFpOp::PackedAlu { rm, .. }
        | VexFpOp::ScalarFma { rm, .. }
        | VexFpOp::PackedFma { rm, .. }
        | VexFpOp::Ucomiss { rm, .. }
        | VexFpOp::BitwisePs { rm, .. }
        | VexFpOp::Cvt { rm, .. } => rm,
    }
}

fn evex_mem_operand(kind: DecodedEvexKind) -> Option<DecodedMem> {
    match kind {
        DecodedEvexKind::VecAlu { rm_mem, .. }
        | DecodedEvexKind::Mov { rm_mem, .. }
        | DecodedEvexKind::Broadcast { rm_mem, .. }
        | DecodedEvexKind::XorPs { rm_mem, .. } => rm_mem,
        DecodedEvexKind::Fmadd231Ps { b_mem, .. } => b_mem,
    }
}

fn op_stack_touch_detail(op: &X86Op, insn_bytes: &[u8]) -> Option<String> {
    let check_rm = |tag: &str, rm: RmOperand| -> Option<String> {
        let m = rm_touches_stack(rm)?;
        let base = if m.base == Some(RBP) { "rbp" } else { "rsp" };
        Some(format!("{tag} [{base}{:+}]", m.disp))
    };
    match *op {
        // Explicit prologue/epilogue / non-dereferencing ops are excluded.
        X86Op::Nop
        | X86Op::Vzeroupper { .. }
        | X86Op::Ret
        | X86Op::Push(_)
        | X86Op::Pop(_)
        | X86Op::Leave
        | X86Op::Lea { .. }
        | X86Op::MovImm { .. }
        | X86Op::Cqo
        | X86Op::Jmp { .. }
        | X86Op::Jcc { .. }
        | X86Op::VexPmovmskb { .. }
        | X86Op::VexVecShiftImm { .. } => None,

        X86Op::MovRmImm32 { rm, .. } => check_rm("mov_rm_imm", rm),
        X86Op::MovRmReg { rm, .. } => check_rm("mov_store", rm),
        X86Op::MovRegRm { rm, .. } => check_rm("mov_load", rm),
        X86Op::AluRmReg { rm, .. } => check_rm("alu_rm_reg", rm),
        X86Op::AluRegRm { rm, .. } => check_rm("alu_reg_rm", rm),
        X86Op::AluRmImm { rm, .. } => check_rm("alu_rm_imm", rm),
        X86Op::TestRmReg { rm, .. } => check_rm("test_rm_reg", rm),
        X86Op::TestRmImm { rm, .. } => check_rm("test_rm_imm", rm),
        X86Op::ShiftImm { rm, .. } => check_rm("shift_imm", rm),
        X86Op::ShiftCl { rm, .. } => check_rm("shift_cl", rm),
        X86Op::ShrdImm { rm, .. } => check_rm("shrd_imm", rm),
        X86Op::ShrdCl { rm, .. } => check_rm("shrd_cl", rm),
        X86Op::Not { rm, .. } => check_rm("not", rm),
        X86Op::Neg { rm, .. } => check_rm("neg", rm),
        X86Op::MulU64 { rm } => check_rm("mul", rm),
        X86Op::ImulI64 { rm } => check_rm("imul", rm),
        X86Op::DivU64 { rm } => check_rm("div", rm),
        X86Op::IdivI64 { rm } => check_rm("idiv", rm),
        X86Op::Imul2 { rm, .. } => check_rm("imul2", rm),
        X86Op::Imul3 { rm, .. } => check_rm("imul3", rm),
        X86Op::Cmovcc { rm, .. } => check_rm("cmovcc", rm),
        X86Op::Setcc { rm, .. } => check_rm("setcc", rm),
        X86Op::Popcnt { rm, .. } => check_rm("popcnt", rm),
        X86Op::Tzcnt { rm, .. } => check_rm("tzcnt", rm),
        X86Op::Lzcnt { rm, .. } => check_rm("lzcnt", rm),

        X86Op::VexMovGprToXmm { rm, .. } => check_rm("vex_mov_gpr_xmm", rm),
        X86Op::VexMovXmmToGpr { rm, .. } => check_rm("vex_mov_xmm_gpr", rm),
        X86Op::VexLoad { rm, .. } => check_rm("vex_load", rm),
        X86Op::VexStore { rm, .. } => check_rm("vex_store", rm),
        X86Op::VexBroadcast { rm, .. } => check_rm("vex_broadcast", rm),
        X86Op::VexExtend { rm, .. } => check_rm("vex_extend", rm),
        X86Op::VexVecAlu { rm, .. } => check_rm("vex_alu", rm),
        X86Op::VexVecAbs { rm, .. } => check_rm("vex_abs", rm),
        X86Op::VexVecPack { rm, .. } => check_rm("vex_pack", rm),
        X86Op::VexPshufd { rm, .. } => check_rm("vex_pshufd", rm),
        X86Op::VexVpermq { rm, .. } => check_rm("vex_vpermq", rm),
        X86Op::VexVpblendvb { rm, .. } => check_rm("vex_vpblendvb", rm),
        X86Op::VexVblendvps { rm, .. } => check_rm("vex_vblendvps", rm),
        X86Op::VexVpblendd { rm, .. } => check_rm("vex_vpblendd", rm),
        X86Op::VexVpblendw { rm, .. } => check_rm("vex_vpblendw", rm),
        X86Op::VexUnpack { rm, .. } => check_rm("vex_unpack", rm),
        X86Op::VexPshufb { rm, .. } => check_rm("vex_pshufb", rm),
        X86Op::VexVarShift { rm, .. } => check_rm("vex_var_shift", rm),
        X86Op::VexPextr { rm, .. } => check_rm("vex_pextr", rm),
        X86Op::VexPinsr { rm, .. } => check_rm("vex_pinsr", rm),
        X86Op::VexInsertI128 { rm, .. } => check_rm("vex_insert_i128", rm),
        X86Op::VexExtractI128 { rm, .. } => check_rm("vex_extract_i128", rm),
        X86Op::VexPerm2I128 { rm, .. } => check_rm("vex_perm2i128", rm),
        X86Op::VexPsadbw { rm, .. } => check_rm("vex_psadbw", rm),

        X86Op::VexFp(fp_op) => check_rm("vex_fp", vex_fp_rm(fp_op)),
        X86Op::Evex(_) => {
            let decoded = decode_x86_stream(insn_bytes).ok()?;
            let first = decoded.first()?;
            let kind = first.evex?;
            let mem = evex_mem_operand(kind)?;
            if decoded_mem_touches_stack(mem) {
                let base = if mem.base == Some(RBP) { "rbp" } else { "rsp" };
                Some(format!("evex [{base}{:+}]", mem.disp))
            } else {
                None
            }
        }
    }
}

/// Inspects a raw x86-64 machine-code byte stream directly via `crate::tv::x86_decode`.
///
/// Counts `[rsp+disp]` and `[rbp+disp]` memory touches inside inner loops (defined by
/// backward `jmp` / `jcc` edges), excluding prologue/epilogue `push`/`pop`/`leave`/`ret`
/// and non-dereferencing `sub rsp, imm` / `add rsp, imm` / `lea` instructions.
pub fn audit_x86_code_bytes(fn_name: &str, code: &[u8]) -> Result<SpillReport, String> {
    let mut decoded = Vec::new();
    let mut pc = 0usize;
    let mut saw_ret = false;
    while pc < code.len() {
        match decode_one_insn(code, pc) {
            Ok(insn) if insn.next_pc > pc && insn.next_pc <= code.len() => {
                if matches!(insn.op, X86Op::Ret) {
                    saw_ret = true;
                }
                let next_pc = insn.next_pc;
                decoded.push((pc, next_pc, insn.op));
                pc = next_pc;
            }
            Ok(_) => {
                return Err(format!(
                    "spill-audit invalid instruction span at {fn_name}+0x{pc:x}"
                ));
            }
            Err(e) => {
                // Allow trailing constant-pool or alignment bytes after `ret`.
                if saw_ret {
                    break;
                }
                return Err(format!(
                    "spill-audit x86 decode error at {fn_name}+0x{pc:x}: {e}"
                ));
            }
        }
    }

    let mut loops: Vec<(usize, usize)> = Vec::new();
    for &(off, next_pc, ref op) in &decoded {
        let back_target = match *op {
            X86Op::Jmp { target } | X86Op::Jcc { target, .. } if target <= off => Some(target),
            _ => None,
        };
        if let Some(lo) = back_target {
            loops.push((lo, next_pc));
        }
    }

    let mut loop_insns = 0usize;
    let mut sites = Vec::new();
    for &(off, next_pc, ref op) in &decoded {
        if !loops.iter().any(|&(lo, hi)| off >= lo && off < hi) {
            continue;
        }
        loop_insns += 1;
        if let Some(detail) = op_stack_touch_detail(op, &code[off..next_pc]) {
            sites.push(SpillSite {
                func: fn_name.to_owned(),
                offset: off,
                detail,
            });
        }
    }

    let fn_rep = FunctionSpillReport {
        name: fn_name.to_owned(),
        total_insns: decoded.len(),
        loop_insns,
        rsp_mem: sites.len(),
        sites: sites.clone(),
    };
    Ok(SpillReport {
        source: "x86_decode".to_owned(),
        target: fn_name.to_owned(),
        total_insns: decoded.len(),
        loop_insns,
        rsp_mem: sites.len(),
        functions: vec![fn_rep],
        sites,
    })
}

fn is_jump_mnemonic(m: &str) -> bool {
    matches!(
        m,
        "jmp"
            | "jmpq"
            | "je"
            | "jne"
            | "jz"
            | "jnz"
            | "jl"
            | "jle"
            | "jg"
            | "jge"
            | "ja"
            | "jae"
            | "jb"
            | "jbe"
            | "js"
            | "jns"
            | "jo"
            | "jno"
            | "jc"
            | "jnc"
            | "jp"
            | "jnp"
            | "jpe"
            | "jpo"
            | "jcxz"
            | "jecxz"
            | "jrcxz"
            | "loop"
            | "loope"
            | "loopne"
    )
}

fn is_excluded_stack_mnemonic(m: &str) -> bool {
    matches!(
        m,
        "push" | "pushq" | "pop" | "popq" | "leave" | "leaveq" | "ret" | "retq" | "lea" | "leaq"
            | "leal" | "call" | "callq" | "nop" | "nopl" | "nopw" | "endbr64" | "ud2"
    )
}

fn operands_touch_stack_mem(operands: &str) -> bool {
    let lower = operands.to_ascii_lowercase();
    lower.contains("(%rsp)")
        || lower.contains("(%rsp,")
        || lower.contains("(%rbp)")
        || lower.contains("(%rbp,")
        || lower.contains("[rsp")
        || lower.contains("[rbp")
}

fn is_runtime_or_stdlib_sym(sym: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "_start",
        "_init",
        "_fini",
        "__libc_",
        "__do_global_",
        "deregister_tm_clones",
        "register_tm_clones",
        "frame_dummy",
        "__rust_",
        "_RNvCs",
        "std::",
        "core::",
        "alloc::",
        "rustc_",
        "gimli::",
        "addr2line::",
        "object::",
        "miniz_oxide::",
        "hashbrown::",
        "memchr::",
        "<std::",
        "<core::",
        "<alloc::",
        "<&std::",
        "<&core::",
    ];
    sym.ends_with("@plt") || PREFIXES.iter().any(|p| sym.starts_with(p))
}

fn sym_matches_filter(sym: &str, target_fns: &[String]) -> bool {
    if target_fns.is_empty() {
        return !is_runtime_or_stdlib_sym(sym);
    }
    let clean = sym.split('<').next().unwrap_or(sym);
    target_fns.iter().any(|want| {
        sym == want
            || clean == want
            || clean.ends_with(&format!("::{want}"))
            || clean
                .rsplit_once("::h")
                .is_some_and(|(head, _)| head == want || head.ends_with(&format!("::{want}")))
    })
}

fn parse_objdump_fn_header(line: &str) -> Option<&str> {
    let trimmed = line.trim();
    if !trimmed.ends_with(">:") {
        return None;
    }
    let lt = trimmed.find('<')?;
    let name = &trimmed[lt + 1..trimmed.len() - 2];
    if name.is_empty() { None } else { Some(name) }
}

fn parse_objdump_insn(line: &str) -> Option<(u64, &str, &str)> {
    let trimmed = line.trim();
    let (addr_s, rest) = trimmed.split_once(':')?;
    if addr_s.is_empty() || !addr_s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let addr = u64::from_str_radix(addr_s, 16).ok()?;
    let mut cols = rest.split('\t');
    let _ = cols.next()?;
    let _ = cols.next()?;
    let text = cols.next()?.trim();
    if text.is_empty() {
        return None;
    }
    let mut parts = text.split_whitespace();
    let mnemonic = parts.next()?;
    let operands = text[mnemonic.len()..].trim();
    Some((addr, mnemonic, operands))
}

fn parse_jump_target(operands: &str) -> Option<u64> {
    let tok = operands.split_whitespace().next()?;
    let hex = tok.strip_prefix("0x").unwrap_or(tok);
    if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u64::from_str_radix(hex, 16).ok()
}

/// Parses `objdump -d` disassembly text and counts stack-frame memory accesses inside inner loops.
#[must_use]
pub fn audit_objdump_text(target: &str, disasm: &str, target_fns: &[String]) -> SpillReport {
    let mut cur_name: Option<String> = None;
    let mut cur_insns: Vec<(u64, String, String)> = Vec::new();
    let mut functions = Vec::new();
    let mut all_sites = Vec::new();
    let mut total_insns = 0usize;
    let mut total_loop_insns = 0usize;
    let mut total_rsp_mem = 0usize;

    let flush = |name: Option<String>,
                 insns: &mut Vec<(u64, String, String)>,
                 functions: &mut Vec<FunctionSpillReport>,
                 all_sites: &mut Vec<SpillSite>,
                 total_insns: &mut usize,
                 total_loop_insns: &mut usize,
                 total_rsp_mem: &mut usize| {
        let Some(fname) = name else {
            insns.clear();
            return;
        };
        if !sym_matches_filter(&fname, target_fns) || insns.is_empty() {
            insns.clear();
            return;
        }
        let mut loops: Vec<(u64, u64)> = Vec::new();
        for (addr, mnem, ops) in insns.iter() {
            if is_jump_mnemonic(mnem)
                && let Some(dst) = parse_jump_target(ops)
                && dst <= *addr
            {
                loops.push((dst, *addr));
            }
        }
        let base_addr = insns[0].0;
        let mut loop_insns = 0usize;
        let mut fn_sites = Vec::new();
        for (addr, mnem, ops) in insns.iter() {
            if !loops.iter().any(|&(lo, hi)| *addr >= lo && *addr <= hi) {
                continue;
            }
            loop_insns += 1;
            if !is_excluded_stack_mnemonic(mnem) && operands_touch_stack_mem(ops) {
                fn_sites.push(SpillSite {
                    func: fname.clone(),
                    offset: usize::try_from(addr.saturating_sub(base_addr)).unwrap_or(0),
                    detail: format!("{mnem} {ops}"),
                });
            }
        }
        *total_insns += insns.len();
        *total_loop_insns += loop_insns;
        *total_rsp_mem += fn_sites.len();
        all_sites.extend(fn_sites.clone());
        functions.push(FunctionSpillReport {
            name: fname,
            total_insns: insns.len(),
            loop_insns,
            rsp_mem: fn_sites.len(),
            sites: fn_sites,
        });
        insns.clear();
    };

    for line in disasm.lines() {
        if let Some(hdr) = parse_objdump_fn_header(line) {
            flush(
                cur_name.take(),
                &mut cur_insns,
                &mut functions,
                &mut all_sites,
                &mut total_insns,
                &mut total_loop_insns,
                &mut total_rsp_mem,
            );
            cur_name = Some(hdr.to_owned());
        } else if cur_name.is_some()
            && let Some((addr, mnem, ops)) = parse_objdump_insn(line)
        {
            cur_insns.push((addr, mnem.to_ascii_lowercase(), ops.to_owned()));
        }
    }
    flush(
        cur_name.take(),
        &mut cur_insns,
        &mut functions,
        &mut all_sites,
        &mut total_insns,
        &mut total_loop_insns,
        &mut total_rsp_mem,
    );

    SpillReport {
        source: "objdump".to_owned(),
        target: target.to_owned(),
        total_insns,
        loop_insns: total_loop_insns,
        rsp_mem: total_rsp_mem,
        functions,
        sites: all_sites,
    }
}

/// Inspects an external ELF binary or object file using `objdump -d -C`.
pub fn audit_elf_binary(path: &Path, target_fns: &[String]) -> Result<SpillReport, String> {
    if !path.is_file() {
        return Err(format!("spill-audit artifact not found: {}", path.display()));
    }
    let out = Command::new("objdump")
        .args(["-d", "-C"])
        .arg(path)
        .output()
        .map_err(|e| format!("spawn objdump for '{}': {e}", path.display()))?;
    if !out.status.success() {
        return Err(format!(
            "objdump failed on '{}': {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let txt = String::from_utf8_lossy(&out.stdout);
    Ok(audit_objdump_text(&path.display().to_string(), &txt, target_fns))
}

fn collect_source_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        if p.is_dir() {
            let nm = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if nm != "target" && nm != ".git" {
                collect_source_files(&p, out);
            }
        } else if matches!(
            p.extension().and_then(|e| e.to_str()),
            Some("rs") | Some("rt")
        ) {
            out.push(p);
        }
    }
}

fn line_has_zero_nd_attr(line: &str) -> bool {
    let t = line.trim();
    t.starts_with("#[")
        && (t.contains("zero_nd]")
            || t.contains("zero_nd,")
            || t.contains("zero_nd)")
            || t.contains("zero_nd(")
            || t.contains("zero::zero_nd"))
}

fn extract_fn_ident(line: &str) -> Option<String> {
    let mut toks = line.split_whitespace().peekable();
    while let Some(tok) = toks.next() {
        if tok == "fn" {
            let raw = toks.next()?;
            let name: String = raw
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            return (!name.is_empty()).then_some(name);
        }
    }
    None
}

/// Discovers `#[zero_nd]`-annotated function names across the given crate directories.
#[must_use]
pub fn discover_zero_nd_functions(crate_dirs: &[PathBuf]) -> Vec<String> {
    let mut found = BTreeSet::new();
    let mut files = Vec::new();
    for dir in crate_dirs {
        let src = dir.join("src");
        if src.is_dir() {
            collect_source_files(&src, &mut files);
        } else {
            collect_source_files(dir, &mut files);
        }
    }
    for file in files {
        let Ok(txt) = fs::read_to_string(&file) else {
            continue;
        };
        let mut armed = false;
        for line in txt.lines() {
            let t = line.trim();
            if t.is_empty() || t.starts_with("//") {
                continue;
            }
            if line_has_zero_nd_attr(t) {
                armed = true;
                if let Some(nm) = extract_fn_ident(t) {
                    found.insert(nm);
                    armed = false;
                }
                continue;
            }
            if armed {
                if t.starts_with("#[") {
                    continue;
                }
                if let Some(nm) = extract_fn_ident(t) {
                    found.insert(nm);
                }
                armed = false;
            }
        }
    }
    found.into_iter().collect()
}

/// Audits a compiled ELF binary for hot-loop stack spills against `#[zero_nd]` functions
/// (or all non-stdlib user functions when `audit_all_if_unannotated` is `true`).
pub fn audit_crate_binary(
    bin_path: &Path,
    crate_dirs: &[PathBuf],
    audit_all_if_unannotated: bool,
) -> Result<SpillReport, String> {
    let annotated = discover_zero_nd_functions(crate_dirs);
    if annotated.is_empty() && !audit_all_if_unannotated {
        return Ok(SpillReport {
            source: "objdump".to_owned(),
            target: bin_path.display().to_string(),
            total_insns: 0,
            loop_insns: 0,
            rsp_mem: 0,
            functions: Vec::new(),
            sites: Vec::new(),
        });
    }
    audit_elf_binary(bin_path, &annotated)
}
