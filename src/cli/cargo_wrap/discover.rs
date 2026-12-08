//! Lexical Rust source tree discovery for `zero cargo`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use super::lex::{
    ItemAttrs, Tok, TokKind, find_match, parse_params, scan_attr, tokenize_rust, txt, unquote_str,
};

/// One parameter of a discovered free Rust function.
#[derive(Clone, Debug)]
pub struct DiscoveredParam {
    pub name: String,
    pub ty: String,
    pub mut_kw_span: Option<(usize, usize)>,
}

/// One free function discovered in the crate source tree.
#[derive(Clone, Debug)]
pub struct DiscoveredFn {
    pub file_idx: usize,
    pub mod_path: Vec<String>,
    pub fn_name: String,
    pub qualified_mir_name: String,
    pub body_start: usize,
    pub body_end: usize,
    pub params: Vec<DiscoveredParam>,
    pub ret_ty: String,
    pub eligible: bool,
}

/// External `mod name;` declaration in a discovered source file.
#[derive(Clone, Debug)]
pub struct ModDecl {
    pub file_idx: usize,
    pub insert_pos: usize,
    pub attr_path_lit: Option<(usize, usize)>,
    pub target_path: PathBuf,
    pub is_cfg_test: bool,
}

/// Literal `include!` / `include_str!` / `include_bytes!` path reference.
#[derive(Clone, Debug)]
pub struct IncludeRef {
    pub file_idx: usize,
    pub lit_start: usize,
    pub lit_end: usize,
    pub target_path: PathBuf,
    pub is_code_include: bool,
}

/// One Rust source file in the discovered crate module graph.
#[derive(Clone, Debug)]
pub struct SourceFileEntry {
    pub orig_path: PathBuf,
    pub rel_path: PathBuf,
    pub source: String,
}

/// Complete crate source tree discovered from the root `.rs` input.
#[derive(Clone, Debug)]
pub struct CrateTree {
    pub orig_root_dir: PathBuf,
    pub forbid_unsafe: bool,
    pub files: Vec<SourceFileEntry>,
    pub fns: Vec<DiscoveredFn>,
    pub mod_decls: Vec<ModDecl>,
    pub include_refs: Vec<IncludeRef>,
}

struct DiscoverState {
    tree: CrateTree,
    visited: BTreeMap<PathBuf, usize>,
    mod_keys: BTreeSet<(usize, String)>,
}

impl DiscoverState {
    fn scan_file(&mut self, orig: &Path, mp: &[String], is_root: bool) -> Result<usize, String> {
        let canon = fs::canonicalize(orig).unwrap_or_else(|_| orig.to_path_buf());
        if let Some(&idx) = self.visited.get(&canon) {
            return Ok(idx);
        }
        let source =
            fs::read_to_string(orig).map_err(|e| format!("read {}: {e}", orig.display()))?;
        let rel_path = canon
            .strip_prefix(&self.tree.orig_root_dir)
            .unwrap_or(&canon)
            .to_path_buf();
        let file_idx = self.tree.files.len();
        self.tree.files.push(SourceFileEntry {
            orig_path: canon.clone(),
            rel_path,
            source: source.clone(),
        });
        self.visited.insert(canon.clone(), file_idx);
        let toks = tokenize_rust(&source);
        self.scan_tokens(file_idx, &source, &toks, &canon, mp, is_root);
        Ok(file_idx)
    }

    fn scan_tokens(
        &mut self,
        file_idx: usize,
        src: &str,
        toks: &[Tok],
        fpath: &Path,
        base_mp: &[String],
        is_root: bool,
    ) {
        let fdir = fpath.parent().unwrap_or(fpath);
        let stem = fpath.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        let is_dir_root = is_root || matches!(stem, "mod" | "lib" | "main");
        let (mut mstack, mut sstack, mut skip) =
            (base_mp.to_vec(), Vec::<Option<String>>::new(), 0usize);
        let (mut attrs, mut quals, mut vis_st, mut i) =
            (ItemAttrs::default(), [false; 4], None::<usize>, 0usize);
        let reset = |a: &mut ItemAttrs, q: &mut [bool; 4], v: &mut Option<usize>| {
            *a = ItemAttrs::default();
            *q = [false; 4];
            *v = None;
        };

        while i < toks.len() {
            let t = &toks[i];
            if t.kind == TokKind::Punct(b'#') {
                i = if skip == 0 {
                    scan_attr(src, toks, i, &mut attrs, &mut self.tree.forbid_unsafe)
                } else {
                    i + 1
                };
                continue;
            }
            if t.kind == TokKind::Ident
                && matches!(txt(src, t), "include" | "include_str" | "include_bytes")
                && toks
                    .get(i + 1)
                    .is_some_and(|x| x.kind == TokKind::Punct(b'!'))
                && toks
                    .get(i + 2)
                    .is_some_and(|x| x.kind == TokKind::Punct(b'('))
            {
                let rp = find_match(toks, i + 2, b'(', b')');
                if rp == i + 4
                    && toks[i + 3].kind == TokKind::Str
                    && let Some(rel) = unquote_str(txt(src, &toks[i + 3]))
                {
                    let tgt = fdir.join(&rel);
                    if tgt.exists() {
                        let is_code = txt(src, t) == "include";
                        self.tree.include_refs.push(IncludeRef {
                            file_idx,
                            lit_start: toks[i + 3].start,
                            lit_end: toks[i + 3].end,
                            target_path: fs::canonicalize(&tgt).unwrap_or(tgt.clone()),
                            is_code_include: is_code,
                        });
                        if is_code && skip == 0 && !attrs.cfg_test {
                            let _ = self.scan_file(&tgt, &mstack, false);
                        }
                    }
                }
                i = rp + 1;
                continue;
            }
            if skip > 0 {
                if t.kind == TokKind::Punct(b'{') {
                    skip += 1;
                } else if t.kind == TokKind::Punct(b'}') {
                    skip -= 1;
                }
                i += 1;
                continue;
            }
            if t.kind == TokKind::Punct(b'}') {
                if let Some(Some(_)) = sstack.pop() {
                    mstack.pop();
                }
                reset(&mut attrs, &mut quals, &mut vis_st);
                i += 1;
                continue;
            }
            if t.kind == TokKind::Punct(b';') || t.kind == TokKind::Punct(b'{') {
                if t.kind == TokKind::Punct(b'{') {
                    skip = 1;
                }
                reset(&mut attrs, &mut quals, &mut vis_st);
                i += 1;
                continue;
            }
            if t.kind != TokKind::Ident {
                i += 1;
                continue;
            }
            let kw = txt(src, t);
            if vis_st.is_none() {
                vis_st = Some(t.start);
            }
            match kw {
                "pub" => {
                    i = if toks
                        .get(i + 1)
                        .is_some_and(|x| x.kind == TokKind::Punct(b'('))
                    {
                        find_match(toks, i + 1, b'(', b')') + 1
                    } else {
                        i + 1
                    }
                }
                "const" => {
                    quals[0] = true;
                    i += 1;
                }
                "async" => {
                    quals[1] = true;
                    i += 1;
                }
                "unsafe" => {
                    quals[2] = true;
                    i += 1;
                }
                "extern" => {
                    quals[3] = true;
                    i += 1;
                    if toks.get(i).is_some_and(|x| x.kind == TokKind::Str) {
                        i += 1;
                    }
                    if toks.get(i).is_some_and(|x| x.kind == TokKind::Punct(b'{')) {
                        skip = 1;
                        reset(&mut attrs, &mut quals, &mut vis_st);
                        i += 1;
                    }
                }
                "impl" | "trait" | "struct" | "enum" | "union" | "macro_rules" => {
                    while i < toks.len()
                        && !matches!(toks[i].kind, TokKind::Punct(b'{') | TokKind::Punct(b';'))
                    {
                        i += 1;
                    }
                    if toks.get(i).is_some_and(|x| x.kind == TokKind::Punct(b'{')) {
                        skip = 1;
                    }
                    i += 1;
                    reset(&mut attrs, &mut quals, &mut vis_st);
                }
                "mod" if toks.get(i + 1).is_some_and(|x| x.kind == TokKind::Ident) => {
                    let mname = txt(src, &toks[i + 1]).to_owned();
                    let ins = vis_st.unwrap_or(t.start);
                    let after = i + 2;
                    if toks
                        .get(after)
                        .is_some_and(|x| x.kind == TokKind::Punct(b';'))
                    {
                        let tail = mstack[base_mp.len()..].join("/");
                        let sub_dir = if !is_dir_root {
                            fdir.join(stem).join(&tail)
                        } else {
                            fdir.join(&tail)
                        };
                        let resolved = attrs
                            .path_lit
                            .as_ref()
                            .map(|(_, _, r)| fdir.join(r))
                            .or_else(|| {
                                [
                                    sub_dir.join(format!("{mname}.rs")),
                                    sub_dir.join(&mname).join("mod.rs"),
                                ]
                                .into_iter()
                                .find(|p| p.exists())
                            });
                        if let Some(tgt) = resolved.filter(|p| p.exists()) {
                            let ct = fs::canonicalize(&tgt).unwrap_or(tgt);
                            if self
                                .mod_keys
                                .insert((file_idx, format!("{}:{mname}", mstack.join("::"))))
                            {
                                self.tree.mod_decls.push(ModDecl {
                                    file_idx,
                                    insert_pos: ins,
                                    attr_path_lit: attrs.path_lit.as_ref().map(|x| (x.0, x.1)),
                                    target_path: ct.clone(),
                                    is_cfg_test: attrs.cfg_test,
                                });
                            }
                            if !attrs.cfg_test {
                                let mut sub_mp = mstack.clone();
                                sub_mp.push(mname);
                                let _ = self.scan_file(&ct, &sub_mp, false);
                            }
                        }
                        i = after + 1;
                    } else if toks
                        .get(after)
                        .is_some_and(|x| x.kind == TokKind::Punct(b'{'))
                    {
                        if attrs.cfg_test {
                            skip = 1;
                        } else {
                            mstack.push(mname.clone());
                            sstack.push(Some(mname));
                        }
                        i = after + 1;
                    } else {
                        i = after;
                    }
                    reset(&mut attrs, &mut quals, &mut vis_st);
                }
                "fn" if toks.get(i + 1).is_some_and(|x| x.kind == TokKind::Ident) => {
                    let fname = txt(src, &toks[i + 1]).to_owned();
                    let (mut cur, mut has_gen) = (i + 2, false);
                    if toks
                        .get(cur)
                        .is_some_and(|x| x.kind == TokKind::Punct(b'<'))
                    {
                        has_gen = true;
                        while cur < toks.len() && toks[cur].kind != TokKind::Punct(b'(') {
                            cur += 1;
                        }
                    }
                    if toks
                        .get(cur)
                        .is_some_and(|x| x.kind == TokKind::Punct(b'('))
                    {
                        let rp = find_match(toks, cur, b'(', b')');
                        let (mut k, mut r_st, mut r_ed) = (rp + 1, None, None);
                        if toks.get(k).is_some_and(|x| x.kind == TokKind::Punct(b'-'))
                            && toks
                                .get(k + 1)
                                .is_some_and(|x| x.kind == TokKind::Punct(b'>'))
                        {
                            k += 2;
                            if k < toks.len() {
                                r_st = Some(toks[k].start);
                            }
                        }
                        while k < toks.len()
                            && !matches!(toks[k].kind, TokKind::Punct(b'{') | TokKind::Punct(b';'))
                        {
                            if toks[k].kind == TokKind::Ident && txt(src, &toks[k]) == "where" {
                                has_gen = true;
                                if r_st.is_some() && r_ed.is_none() && k > 0 {
                                    r_ed = Some(toks[k - 1].end);
                                }
                            }
                            k += 1;
                        }
                        if toks.get(k).is_some_and(|x| x.kind == TokKind::Punct(b'{')) {
                            let bend = find_match(toks, k, b'{', b'}');
                            if r_st.is_some() && r_ed.is_none() && k > 0 {
                                r_ed = Some(toks[k - 1].end);
                            }
                            let ret_ty = match (r_st, r_ed) {
                                (Some(s), Some(e)) if s <= e => src[s..e].trim().to_owned(),
                                _ => "()".to_owned(),
                            };
                            if let Some(params) = parse_params(src, toks, cur, rp) {
                                let eligible = !quals.iter().any(|&q| q)
                                    && !has_gen
                                    && !attrs.cfg_test
                                    && !attrs.is_test
                                    && !attrs.no_mangle;
                                let qname = if mstack.is_empty() {
                                    fname.clone()
                                } else {
                                    format!("{}::{fname}", mstack.join("::"))
                                };
                                self.tree.fns.push(DiscoveredFn {
                                    file_idx,
                                    mod_path: mstack.clone(),
                                    fn_name: fname,
                                    qualified_mir_name: qname,
                                    body_start: toks[k].start,
                                    body_end: toks[bend].end,
                                    params,
                                    ret_ty,
                                    eligible,
                                });
                            }
                            i = bend + 1;
                        } else {
                            i = k + 1;
                        }
                    } else {
                        i = cur;
                    }
                    reset(&mut attrs, &mut quals, &mut vis_st);
                }
                _ => i += 1,
            }
        }
    }
}

/// Discovers the entire crate source tree rooted at `root_rs`.
pub fn discover_crate_tree(root_rs: &Path) -> Result<CrateTree, String> {
    let canon_root = fs::canonicalize(root_rs).unwrap_or_else(|_| root_rs.to_path_buf());
    let root_dir = canon_root
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let mut st = DiscoverState {
        tree: CrateTree {
            orig_root_dir: root_dir,
            forbid_unsafe: false,
            files: Vec::new(),
            fns: Vec::new(),
            mod_decls: Vec::new(),
            include_refs: Vec::new(),
        },
        visited: BTreeMap::new(),
        mod_keys: BTreeSet::new(),
    };
    st.scan_file(&canon_root, &[], true)?;
    Ok(st.tree)
}
