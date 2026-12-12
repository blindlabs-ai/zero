//! Token-level recursive crate source scanner for `zero cargo`.

use std::fs;
use std::path::Path;

use super::discover::{DiscoverState, IncludeRef, ModDecl, SourceFileEntry};
use super::lex::{ItemAttrs, Tok, TokKind, find_match, scan_attr, tokenize_rust, txt, unquote_str};

impl DiscoverState {
    pub(super) fn scan_file(
        &mut self,
        orig: &Path,
        mp: &[String],
        is_root: bool,
    ) -> Result<usize, String> {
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
        let line_starts = super::impl_scan::compute_line_starts(src);
        enum ScopeFrame {
            Mod,
            Impl(Option<super::impl_scan::ImplContext>),
        }
        let (mut mstack, mut sstack, mut skip, mut cur_impl) = (
            base_mp.to_vec(),
            Vec::<ScopeFrame>::new(),
            0usize,
            None::<super::impl_scan::ImplContext>,
        );
        let (mut attrs, mut quals, mut vis_st, mut vis_pub, mut i) = (
            ItemAttrs::default(),
            [false; 4],
            None::<usize>,
            [false; 2],
            0usize,
        );
        let reset =
            |a: &mut ItemAttrs, q: &mut [bool; 4], v: &mut Option<usize>, p: &mut [bool; 2]| {
                *a = ItemAttrs::default();
                *q = [false; 4];
                *v = None;
                *p = [false; 2];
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
                match sstack.pop() {
                    Some(ScopeFrame::Mod) => {
                        mstack.pop();
                    }
                    Some(ScopeFrame::Impl(prev)) => {
                        cur_impl = prev;
                    }
                    None => {}
                }
                reset(&mut attrs, &mut quals, &mut vis_st, &mut vis_pub);
                i += 1;
                continue;
            }
            if t.kind == TokKind::Punct(b';') || t.kind == TokKind::Punct(b'{') {
                if t.kind == TokKind::Punct(b'{') {
                    skip = 1;
                }
                reset(&mut attrs, &mut quals, &mut vis_st, &mut vis_pub);
                i += 1;
                continue;
            }
            if t.kind != TokKind::Ident {
                i += 1;
                continue;
            }
            if t.kind == TokKind::Ident
                && toks
                    .get(i + 1)
                    .is_some_and(|x| x.kind == TokKind::Punct(b'!'))
                && let Some(delim) = toks.get(i + 2).and_then(|x| match x.kind {
                    TokKind::Punct(b'(') => Some((b'(', b')')),
                    TokKind::Punct(b'[') => Some((b'[', b']')),
                    TokKind::Punct(b'{') => Some((b'{', b'}')),
                    _ => None,
                })
            {
                i = find_match(toks, i + 2, delim.0, delim.1) + 1;
                reset(&mut attrs, &mut quals, &mut vis_st, &mut vis_pub);
                continue;
            }
            let kw = txt(src, t);
            if vis_st.is_none() {
                vis_st = Some(t.start);
            }
            match kw {
                "pub" => {
                    vis_pub[1] = true;
                    i = if toks
                        .get(i + 1)
                        .is_some_and(|x| x.kind == TokKind::Punct(b'('))
                    {
                        find_match(toks, i + 1, b'(', b')') + 1
                    } else {
                        vis_pub[0] = true;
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
                        reset(&mut attrs, &mut quals, &mut vis_st, &mut vis_pub);
                        i += 1;
                    }
                }
                "impl" => {
                    if !attrs.cfg_test
                        && !quals.iter().any(|&q| q)
                        && cur_impl.is_none()
                        && let Some((hdr, lbrace)) =
                            super::impl_scan::try_parse_impl_block(src, toks, i, &line_starts)
                    {
                        sstack.push(ScopeFrame::Impl(cur_impl.take()));
                        cur_impl = Some(hdr);
                        i = lbrace + 1;
                        reset(&mut attrs, &mut quals, &mut vis_st, &mut vis_pub);
                        continue;
                    }
                    while i < toks.len()
                        && !matches!(toks[i].kind, TokKind::Punct(b'{') | TokKind::Punct(b';'))
                    {
                        i += 1;
                    }
                    if toks.get(i).is_some_and(|x| x.kind == TokKind::Punct(b'{')) {
                        skip = 1;
                    }
                    i += 1;
                    reset(&mut attrs, &mut quals, &mut vis_st, &mut vis_pub);
                }
                "macro_rules" => {
                    if toks
                        .get(i + 1)
                        .is_some_and(|x| x.kind == TokKind::Punct(b'!'))
                        && let Some((o, c)) = toks.get(i + 3).and_then(|x| match x.kind {
                            TokKind::Punct(b'(') => Some((b'(', b')')),
                            TokKind::Punct(b'[') => Some((b'[', b']')),
                            TokKind::Punct(b'{') => Some((b'{', b'}')),
                            _ => None,
                        })
                    {
                        i = find_match(toks, i + 3, o, c) + 1;
                    } else {
                        while i < toks.len()
                            && !matches!(toks[i].kind, TokKind::Punct(b'{') | TokKind::Punct(b';'))
                        {
                            i += 1;
                        }
                        if toks.get(i).is_some_and(|x| x.kind == TokKind::Punct(b'{')) {
                            skip = 1;
                        }
                        i += 1;
                    }
                    reset(&mut attrs, &mut quals, &mut vis_st, &mut vis_pub);
                }
                "trait" | "struct" | "enum" | "union" => {
                    while i < toks.len()
                        && !matches!(toks[i].kind, TokKind::Punct(b'{') | TokKind::Punct(b';'))
                    {
                        i += 1;
                    }
                    if toks.get(i).is_some_and(|x| x.kind == TokKind::Punct(b'{')) {
                        skip = 1;
                    }
                    i += 1;
                    reset(&mut attrs, &mut quals, &mut vis_st, &mut vis_pub);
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
                            sstack.push(ScopeFrame::Mod);
                        }
                        i = after + 1;
                    } else {
                        i = after;
                    }
                    reset(&mut attrs, &mut quals, &mut vis_st, &mut vis_pub);
                }
                "fn" if toks.get(i + 1).is_some_and(|x| x.kind == TokKind::Ident) => {
                    let (next_i, df_opt) = super::impl_scan::parse_fn_item(
                        file_idx,
                        src,
                        toks,
                        i,
                        vis_st.unwrap_or(t.start),
                        &mstack,
                        cur_impl.as_ref(),
                        &attrs,
                        &quals,
                        vis_pub,
                    );
                    if let Some(df) = df_opt {
                        self.tree.fns.push(df);
                    }
                    i = next_i;
                    reset(&mut attrs, &mut quals, &mut vis_st, &mut vis_pub);
                }
                _ => i += 1,
            }
        }
    }
}
