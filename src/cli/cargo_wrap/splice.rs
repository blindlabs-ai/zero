//! Line-number-preserving shadow `.rs` emitter inside `--out-dir`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

use super::discover::CrateTree;

/// One function body replacement to apply in the shadow source tree.
#[derive(Clone, Debug)]
pub struct BodySplice {
    pub fn_idx: usize,
    pub replacement_body: String,
    pub preserve_param_mut: bool,
    pub inject_inline: bool,
}

/// One arbitrary line-preserving source span replacement (e.g. inner loop transport).
#[derive(Clone, Debug)]
pub struct SpanSplice {
    pub file_idx: usize,
    pub start: usize,
    pub end: usize,
    pub replacement: String,
}

/// Output of [`write_shadow_tree`].
#[derive(Clone, Debug)]
pub struct ShadowTreePlan {
    pub shadow_root_input: PathBuf,
    pub shadow_src_root: PathBuf,
    pub path_pairs: Vec<(PathBuf, PathBuf)>,
}

fn sanitize_rel_path(file_idx: usize, rel_path: &Path) -> PathBuf {
    let clean = rel_path.is_relative()
        && !rel_path
            .components()
            .any(|c| matches!(c, Component::ParentDir | Component::RootDir));
    if clean && !rel_path.as_os_str().is_empty() {
        rel_path.to_path_buf()
    } else {
        let fname = rel_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("mod.rs");
        PathBuf::from(format!("ext_{file_idx}_{fname}"))
    }
}

fn apply_edits(src: &str, mut edits: Vec<(usize, usize, String)>) -> Result<String, String> {
    edits.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    let mut bytes = src.as_bytes().to_vec();
    let mut last_start = bytes.len();
    for (s, e, rep) in edits {
        if s > e || e > bytes.len() || e > last_start {
            return Err(format!(
                "overlapping shadow edit {s}..{e} (prev {last_start})"
            ));
        }
        bytes.splice(s..e, rep.as_bytes().iter().copied());
        last_start = s;
    }
    String::from_utf8(bytes).map_err(|e| format!("non-utf8 shadow edit: {e}"))
}

/// Writes line-preserving shadowed `.rs` files into `shadow_dir` without modifying user sources.
pub fn write_shadow_tree(
    tree: &CrateTree,
    shadow_dir: &Path,
    splices: &[BodySplice],
) -> Result<ShadowTreePlan, String> {
    write_shadow_tree_with_spans(tree, shadow_dir, splices, &[])
}

/// Writes line-preserving shadowed `.rs` files with both function-body and span splices.
pub fn write_shadow_tree_with_spans(
    tree: &CrateTree,
    shadow_dir: &Path,
    splices: &[BodySplice],
    span_splices: &[SpanSplice],
) -> Result<ShadowTreePlan, String> {
    if tree.files.is_empty() {
        return Err("empty CrateTree".into());
    }
    let path_to_idx: BTreeMap<PathBuf, usize> = tree
        .files
        .iter()
        .enumerate()
        .map(|(i, f)| (f.orig_path.clone(), i))
        .collect();

    let mut shadowed = vec![false; tree.files.len()];
    shadowed[0] = true;
    for sp in splices {
        let f_idx = tree.fns[sp.fn_idx].file_idx;
        shadowed[f_idx] = true;
    }
    for sp in span_splices {
        shadowed[sp.file_idx] = true;
    }

    let mut has_child_refs = vec![false; tree.files.len()];
    for md in &tree.mod_decls {
        if !md.is_cfg_test {
            has_child_refs[md.file_idx] = true;
        }
    }
    for ir in &tree.include_refs {
        let lit = &tree.files[ir.file_idx].source[ir.lit_start..ir.lit_end];
        if super::lex::unquote_str(lit).is_some_and(|s| Path::new(&s).is_relative()) {
            has_child_refs[ir.file_idx] = true;
        }
    }

    let mut changed = true;
    while changed {
        changed = false;
        for md in &tree.mod_decls {
            if !md.is_cfg_test
                && let Some(&target_idx) = path_to_idx.get(&md.target_path)
            {
                if shadowed[target_idx] && !shadowed[md.file_idx] {
                    shadowed[md.file_idx] = true;
                    changed = true;
                } else if shadowed[md.file_idx]
                    && !shadowed[target_idx]
                    && md.target_path.file_name().and_then(|s| s.to_str()) != Some("mod.rs")
                    && has_child_refs[target_idx]
                {
                    shadowed[target_idx] = true;
                    changed = true;
                }
            }
        }
        for ir in &tree.include_refs {
            if ir.is_code_include
                && let Some(&target_idx) = path_to_idx.get(&ir.target_path)
                && shadowed[target_idx]
                && !shadowed[ir.file_idx]
            {
                shadowed[ir.file_idx] = true;
                changed = true;
            }
        }
    }

    let shadow_src_root = shadow_dir.join("shadow_src");
    let mut shadow_paths: Vec<Option<PathBuf>> = vec![None; tree.files.len()];
    for (idx, f) in tree.files.iter().enumerate() {
        if shadowed[idx] {
            shadow_paths[idx] = Some(shadow_src_root.join(sanitize_rel_path(idx, &f.rel_path)));
        }
    }

    let mut per_file_edits: Vec<Vec<(usize, usize, String)>> = vec![Vec::new(); tree.files.len()];
    let mut used_fn_indices = BTreeSet::new();
    for sp in splices {
        if !used_fn_indices.insert(sp.fn_idx) {
            return Err("duplicate fn splice".into());
        }
        let df = &tree.fns[sp.fn_idx];
        let edits = &mut per_file_edits[df.file_idx];
        if sp.inject_inline {
            edits.push((
                df.item_insert_pos,
                df.item_insert_pos,
                "#[inline] ".to_owned(),
            ));
        }
        edits.push((df.body_start, df.body_end, sp.replacement_body.clone()));
        if !sp.preserve_param_mut {
            for p in &df.params {
                if let Some((ms, me)) = p.mut_kw_span {
                    edits.push((ms, me, " ".repeat(me - ms)));
                }
            }
        }
    }
    for sp in span_splices {
        per_file_edits[sp.file_idx].push((sp.start, sp.end, sp.replacement.clone()));
    }

    let resolve_target = |orig: &Path, is_code: bool| -> PathBuf {
        if is_code
            && let Some(&t_idx) = path_to_idx.get(orig)
            && let Some(ref sp) = shadow_paths[t_idx]
        {
            return sp.clone();
        }
        orig.to_path_buf()
    };

    for md in &tree.mod_decls {
        if !shadowed[md.file_idx] || md.is_cfg_test {
            continue;
        }
        let target = resolve_target(&md.target_path, true);
        let edits = &mut per_file_edits[md.file_idx];
        if let Some((ls, le)) = md.attr_path_lit {
            edits.push((ls, le, format!("{target:?}")));
        } else {
            edits.push((
                md.insert_pos,
                md.insert_pos,
                format!("#[path = {target:?}] "),
            ));
        }
    }

    for ir in &tree.include_refs {
        if !shadowed[ir.file_idx] {
            continue;
        }
        let target = resolve_target(&ir.target_path, ir.is_code_include);
        per_file_edits[ir.file_idx].push((ir.lit_start, ir.lit_end, format!("{target:?}")));
    }

    let mut path_pairs = Vec::new();
    for (idx, f) in tree.files.iter().enumerate() {
        let Some(ref sh_path) = shadow_paths[idx] else {
            continue;
        };
        if !sh_path.starts_with(&shadow_src_root)
            || sh_path
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
        {
            return Err(format!(
                "shadow path escapes root {}: {}",
                shadow_src_root.display(),
                sh_path.display()
            ));
        }
        if let Some(parent) = sh_path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir shadow: {e}"))?;
        }
        let edits = std::mem::take(&mut per_file_edits[idx]);
        let rendered = apply_edits(&f.source, edits)?;
        let orig_nl = f.source.bytes().filter(|&b| b == b'\n').count();
        let sh_nl = rendered.bytes().filter(|&b| b == b'\n').count();
        if orig_nl != sh_nl {
            return Err(format!(
                "shadow line drift in {}: orig={orig_nl} shadow={sh_nl}",
                f.rel_path.display()
            ));
        }
        fs::write(sh_path, rendered)
            .map_err(|e| format!("write shadow {}: {e}", sh_path.display()))?;
        path_pairs.push((sh_path.clone(), f.orig_path.clone()));
    }

    let shadow_root_input = shadow_paths[0]
        .clone()
        .ok_or_else(|| "missing shadowed root input".to_owned())?;
    Ok(ShadowTreePlan {
        shadow_root_input,
        shadow_src_root,
        path_pairs,
    })
}
