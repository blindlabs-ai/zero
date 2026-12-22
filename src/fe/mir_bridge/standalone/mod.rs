//! Verbatim standalone pure-item MIR extractor for workspaces with unfetchable external deps.

mod extract;

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io::{ErrorKind, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use super::batch::{cached_by_fp, fnv1a_bytes};
use super::parse_mir_crate_text;
use super::resolve::{parse_crate_edition_or, tool_command_for_dir};
use crate::fe::FrontendError;
use crate::ir::Function;
use extract::{SynthItem, extract_file_items, is_impl_start};

static STANDALONE_COUNTER: AtomicU64 = AtomicU64::new(0);
static STANDALONE_CACHE: OnceLock<Mutex<BTreeMap<String, (u64, Vec<(String, Function)>)>>> =
    OnceLock::new();

struct SynthSpan {
    item_idx: usize,
    start_line: usize,
    end_line: usize,
    synth_impl_line: Option<usize>,
    orig_rel_path: String,
    orig_impl_line: Option<usize>,
}

/// Computes crate-relative Rust module path segments for a canonicalized source file.
pub(crate) fn crate_rel_mod_segs(crate_root: &Path, canon_file: &Path) -> Vec<String> {
    let rel = canon_file.strip_prefix(crate_root).unwrap_or(canon_file);
    let mut comps: Vec<String> = rel
        .components()
        .filter_map(|c| match c {
            std::path::Component::Normal(s) => s.to_str().map(str::to_owned),
            _ => None,
        })
        .collect();
    if let Some(src_pos) = comps.iter().rposition(|s| s == "src")
        && (crate_root.as_os_str().is_empty() || src_pos == 0)
    {
        comps.drain(..=src_pos);
    }
    if let Some(last) = comps.last_mut() {
        if let Some(stem) = last.strip_suffix(".rs").or_else(|| last.strip_suffix(".rt")) {
            *last = stem.to_owned();
        }
        if matches!(last.as_str(), "lib" | "main" | "mod") {
            comps.pop();
        }
    }
    comps
}

/// Compiles surviving pure items verbatim via host `rustc --emit=mir` when full crate
/// resolution fails on missing external dependencies.
pub fn compile_standalone_pure_mir(
    crate_root: &Path,
    files: &[(String, String)],
) -> Result<Vec<(String, Function)>, FrontendError> {
    cached_by_fp(
        &STANDALONE_CACHE,
        crate_root,
        |r| fingerprint_files(r, files),
        |r, _| compile_standalone_uncached(r, files),
    )
}

fn fingerprint_files(root: &Path, files: &[(String, String)]) -> u64 {
    let mut h = fnv1a_bytes(root.to_string_lossy().as_bytes());
    for (p, s) in files {
        h = (h ^ fnv1a_bytes(p.as_bytes())).wrapping_mul(0x0100_0000_01b3);
        h = (h ^ (s.len() as u64)).wrapping_mul(0x0100_0000_01b3);
    }
    h
}

struct StandaloneTempDir(PathBuf);

impl StandaloneTempDir {
    fn create(base: &Path, stem: &str) -> Result<Self, FrontendError> {
        for _ in 0..64 {
            let seq = STANDALONE_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = base.join(format!("{stem}_dir_{seq}"));
            let mut builder = fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            match builder.create(&dir) {
                Ok(()) => return Ok(Self(dir)),
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(FrontendError::new(format!(
                        "create standalone temp dir {}: {e}",
                        dir.display()
                    )));
                }
            }
        }
        Err(FrontendError::new(
            "failed to allocate unique standalone temp dir after retries",
        ))
    }
}

impl Drop for StandaloneTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn compile_standalone_uncached(
    canon_root: &Path,
    files: &[(String, String)],
) -> Result<Vec<(String, Function)>, FrontendError> {
    let manifest = canon_root.join("Cargo.toml");
    let edition = parse_crate_edition_or(&manifest, "2024");
    let mut items = Vec::new();
    for (path_str, src) in files {
        let p = Path::new(path_str);
        let canon_file = fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
        let rel = canon_file.strip_prefix(canon_root).unwrap_or(&canon_file);
        let rel_str = rel.to_string_lossy().replace('\\', "/");
        if !rel_str.starts_with("src/") && rel_str != "src/lib.rs" && rel_str != "src/lib.rt" {
            continue;
        }
        let mod_segs = crate_rel_mod_segs(canon_root, &canon_file);
        extract_file_items(src, &rel_str, &mod_segs, &mut items);
    }
    if items.is_empty() {
        return Err(FrontendError::new("no standalone pure items found"));
    }

    let id = STANDALONE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let stem = format!("zero_sa_{}_{id}", std::process::id());
    let tmp_guard = StandaloneTempDir::create(&std::env::temp_dir(), &stem)?;
    let rs_name = format!("{stem}.rs");
    let rs_path = tmp_guard.0.join(&rs_name);
    let mir_path = tmp_guard.0.join(format!("{stem}.mir"));

    let mut mir_result = None;
    for _pass in 0..16 {
        let (synth_src, spans) = render_synth_crate(&items);
        if spans.is_empty() {
            break;
        }
        let tmp_seq = STANDALONE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let rs_tmp = tmp_guard.0.join(format!("{stem}.tmp.{tmp_seq}.rs"));
        let mut opts = fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts
            .open(&rs_tmp)
            .map_err(|e| FrontendError::new(format!("create standalone rs: {e}")))?;
        if let Err(e) = f.write_all(synth_src.as_bytes()) {
            drop(f);
            let _ = fs::remove_file(&rs_tmp);
            return Err(FrontendError::new(format!("write standalone rs: {e}")));
        }
        drop(f);
        if let Err(e) = fs::rename(&rs_tmp, &rs_path) {
            let _ = fs::remove_file(&rs_tmp);
            return Err(FrontendError::new(format!("rename standalone rs: {e}")));
        }
        let out = tool_command_for_dir(false, canon_root)
            .args([
                "--crate-type",
                "lib",
                "--crate-name",
                &stem,
                "--edition",
                &edition,
                "--emit=mir",
                "--error-format=json",
                "-C",
                "opt-level=0",
                "-A",
                "warnings",
            ])
            .arg("-o")
            .arg(&mir_path)
            .arg(&rs_path)
            .output()
            .map_err(|e| FrontendError::new(format!("spawn standalone rustc: {e}")))?;
        if out.status.success() {
            let mir_text = fs::read_to_string(&mir_path)
                .map_err(|e| FrontendError::new(format!("read standalone mir: {e}")))?;
            mir_result = Some(rewrite_mir_impl_spans(&mir_text, &rs_name, &spans));
            break;
        }
        let stderr = String::from_utf8_lossy(&out.stderr);
        let err_ranges = parse_json_error_lines(&stderr, &rs_name);
        if err_ranges.is_empty() {
            break;
        }
        let mut pruned_any = false;
        for sp in &spans {
            let hits = err_ranges
                .iter()
                .any(|&(es, ee)| sp.start_line <= ee && es <= sp.end_line);
            if hits && !items[sp.item_idx].pruned {
                items[sp.item_idx].pruned = true;
                pruned_any = true;
            }
        }
        if !pruned_any {
            break;
        }
    }
    drop(tmp_guard);
    let mir_text = mir_result.ok_or_else(|| {
        FrontendError::new("standalone pure-item MIR compilation failed after pruning")
    })?;
    parse_mir_crate_text(&mir_text)
}

#[derive(Default)]
struct ModTree {
    items: Vec<usize>,
    children: BTreeMap<String, ModTree>,
}

fn render_synth_crate(items: &[SynthItem]) -> (String, Vec<SynthSpan>) {
    let mut root = ModTree::default();
    for (idx, item) in items.iter().enumerate() {
        if item.pruned {
            continue;
        }
        let mut node = &mut root;
        for seg in &item.mod_segs {
            node = node.children.entry(seg.clone()).or_default();
        }
        node.items.push(idx);
    }
    let mut out = String::new();
    let mut spans = Vec::new();
    let mut line = 1usize;
    render_mod_tree(&root, items, &mut out, &mut spans, &mut line);
    (out, spans)
}

fn render_mod_tree(
    node: &ModTree,
    items: &[SynthItem],
    out: &mut String,
    spans: &mut Vec<SynthSpan>,
    line: &mut usize,
) {
    for &idx in &node.items {
        let it = &items[idx];
        let start_line = *line;
        let mut synth_impl_line = None;
        for raw_line in it.code.lines() {
            if synth_impl_line.is_none()
                && it.orig_impl_line.is_some()
                && is_impl_start(raw_line.trim())
            {
                synth_impl_line = Some(*line);
            }
            out.push_str(raw_line);
            out.push('\n');
            *line += 1;
        }
        let end_line = (*line).saturating_sub(1).max(start_line);
        spans.push(SynthSpan {
            item_idx: idx,
            start_line,
            end_line,
            synth_impl_line,
            orig_rel_path: it.orig_rel_path.clone(),
            orig_impl_line: it.orig_impl_line,
        });
    }
    for (name, child) in &node.children {
        let _ = writeln!(out, "pub mod {name} {{");
        *line += 1;
        render_mod_tree(child, items, out, spans, line);
        out.push_str("}\n");
        *line += 1;
    }
}

fn rewrite_mir_impl_spans(mir_text: &str, rs_name: &str, spans: &[SynthSpan]) -> String {
    let mut line_map: BTreeMap<usize, (&str, usize)> = BTreeMap::new();
    for sp in spans {
        if let (Some(sl), Some(ol)) = (sp.synth_impl_line, sp.orig_impl_line) {
            line_map.insert(sl, (sp.orig_rel_path.as_str(), ol));
        }
    }
    if line_map.is_empty() {
        return mir_text.to_owned();
    }
    let mut out = String::with_capacity(mir_text.len());
    let mut rest = mir_text;
    while let Some(pos) = rest.find("<impl at ") {
        out.push_str(&rest[..pos + 9]);
        let after = &rest[pos + 9..];
        let Some(gt) = after.find('>') else {
            out.push_str(after);
            return out;
        };
        let loc = &after[..gt];
        if let Some(replaced) = rewrite_one_impl_loc(loc, rs_name, &line_map) {
            out.push_str(&replaced);
        } else {
            out.push_str(loc);
        }
        out.push('>');
        rest = &after[gt + 1..];
    }
    out.push_str(rest);
    out
}

fn rewrite_one_impl_loc(
    loc: &str,
    rs_name: &str,
    line_map: &BTreeMap<usize, (&str, usize)>,
) -> Option<String> {
    let mut parts = loc.splitn(3, ':');
    let path_part = parts.next()?;
    let line_part = parts.next()?;
    let tail = parts.next().unwrap_or("1");
    if !path_part.ends_with(rs_name) {
        return None;
    }
    let sline: usize = line_part.trim().parse().ok()?;
    let &(orig_rel, orig_line) = line_map.get(&sline)?;
    Some(format!("{orig_rel}:{orig_line}:{tail}"))
}

fn parse_json_error_lines(stderr: &str, rs_name: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for line in stderr.lines() {
        if !line.contains("\"level\":\"error\"") {
            continue;
        }
        let top_spans = line.split("\"children\":").next().unwrap_or(line);
        let mut primary = Vec::new();
        let mut fallback = Vec::new();
        let mut cursor = top_spans;
        while let Some(fn_pos) = cursor.find("\"file_name\":\"") {
            let after_fn = &cursor[fn_pos + 13..];
            let Some(fn_end) = after_fn.find('"') else {
                break;
            };
            let fname = &after_fn[..fn_end];
            cursor = &after_fn[fn_end + 1..];
            if !fname.ends_with(rs_name) {
                continue;
            }
            let next_fn = cursor.find("\"file_name\":\"").unwrap_or(cursor.len());
            let span_win = &cursor[..next_fn];
            if let Some(ls) = extract_json_usize(span_win, "\"line_start\":") {
                let le = extract_json_usize(span_win, "\"line_end\":").unwrap_or(ls);
                if span_win.contains("\"is_primary\":true") {
                    primary.push((ls, le));
                } else {
                    fallback.push((ls, le));
                }
            }
        }
        if !primary.is_empty() {
            out.extend(primary);
        } else {
            out.extend(fallback);
        }
    }
    out
}

fn extract_json_usize(s: &str, key: &str) -> Option<usize> {
    let pos = s.find(key)?;
    let after = &s[pos + key.len()..];
    let digits: String = after
        .chars()
        .skip_while(|c| c.is_ascii_whitespace())
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse().ok()
}
