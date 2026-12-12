//! Lexical Rust source tree discovery types and entry point for `zero cargo`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

/// One parameter of a discovered free Rust function.
#[derive(Clone, Debug)]
pub struct DiscoveredParam {
    pub name: String,
    pub ty: String,
    pub mut_kw_span: Option<(usize, usize)>,
}

/// One free function or `impl` method discovered in the crate source tree.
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
    pub is_pub: bool,
    pub has_any_pub: bool,
    pub has_inline_attr: bool,
    pub has_inline_never_attr: bool,
    pub is_extern_abi: bool,
    pub has_no_mangle_or_export: bool,
    pub item_insert_pos: usize,
    pub impl_self_ty: Option<String>,
    pub impl_line_range: Option<(usize, usize)>,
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
    pub type_aliases: super::type_alias::TypeAliasMap,
    pub receivers: super::receiver::ReceiverMap,
    pub multi_receivers: super::struct_receiver::MultiReceiverMap,
}

pub(super) struct DiscoverState {
    pub(super) tree: CrateTree,
    pub(super) visited: BTreeMap<PathBuf, usize>,
    pub(super) mod_keys: BTreeSet<(usize, String)>,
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
            type_aliases: BTreeMap::new(),
            receivers: BTreeMap::new(),
            multi_receivers: BTreeMap::new(),
        },
        visited: BTreeMap::new(),
        mod_keys: BTreeSet::new(),
    };
    st.scan_file(&canon_root, &[], true)?;
    st.tree.type_aliases = super::type_alias::collect_crate_type_aliases(&st.tree);
    st.tree.receivers = super::receiver::collect_crate_receivers(&st.tree, &st.tree.type_aliases);
    st.tree.multi_receivers =
        super::struct_receiver::collect_multi_receivers(&st.tree, &st.tree.type_aliases);
    Ok(st.tree)
}
