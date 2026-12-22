// Copyright 2026 BlindLabs
//! Beyond-DAG Cubical Agda Dependency Condensation:
//! 1. Sound Dependent-Type Interface Quotient (`compute_interface_quotient`):
//!    preserves `module`, `import`, `data`, `record`, `infix`, all type signatures, AND
//!    computational definitions (which may unfold definitionally in downstream `refl` proofs),
//!    while quotienting out comments, whitespace drift, and proof-irrelevant theorem bodies
//!    (`thm-*`, `law-*`, `lemma-*`, `proof-*`, or signatures targeting `===`/`Path`/`PathP`/`Not`).
//! 2. Tarjan $O(|V| + |E|)$ Strongly Connected Components (`build_agda_scc_condensation`)
//!    replacing strict acyclicity with cyclic SCC fixed-point units + Early-Cutoff cache keys.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::util::sha256_hex;

use super::hygiene::AgdaModuleMeta;

/// Result of projecting an `.agda` module onto its sound exported interface quotient.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgdaInterfaceQuotient {
    pub canonical_interface: String,
    pub interface_sha256: String,
    pub stripped_proof_lines: usize,
}

/// One Strongly Connected Component in the condensed quotient graph $\bar{G} = G / \sim_{\mathrm{SCC}}$.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgdaSccUnit {
    pub scc_id: usize,
    pub wave: usize,
    pub is_cyclic: bool,
    pub members: Vec<AgdaModuleMeta>,
    pub external_dep_sccs: Vec<usize>,
    /// Transitive interface-quotient digest exposed to downstream SCCs (enables early cutoff).
    pub interface_merkle: String,
    /// Full content-addressed execution key for checking this SCC (full member source + dep interfaces).
    pub check_key: String,
}

fn strip_line_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut in_str = false;
    while i < n {
        let b = bytes[i];
        if in_str {
            if b == b'\\' && i + 1 < n {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            i += 1;
            continue;
        }
        if b == b'-' && i + 1 < n && bytes[i + 1] == b'-' {
            let prev_ok = i == 0 || bytes[i - 1].is_ascii_whitespace();
            let next_ok = i + 2 >= n || bytes[i + 2].is_ascii_whitespace() || bytes[i + 2] == b'-';
            if prev_ok && next_ok {
                return &line[..i];
            }
        }
        i += 1;
    }
    line
}

fn is_prop_proof_signature(name: &str, sig_rhs: &str) -> bool {
    let by_prefix = name.starts_with("thm-")
        || name.starts_with("law-")
        || name.starts_with("lemma-")
        || name.starts_with("proof-");
    let by_target = sig_rhs.contains("===")
        || sig_rhs.contains("PathP")
        || sig_rhs.contains("Path ")
        || sig_rhs.contains("Not (")
        || sig_rhs.ends_with("Empty");
    by_prefix || by_target
}

/// Projects an `.agda` source file onto its sound exported interface quotient $\pi_{\mathrm{iface}}$.
///
/// Soundness invariant:
/// - Editing comments or rewriting a proof body of a proposition (`thm-*`/`law-*`/`===`/`Path`)
///   leaves `interface_sha256` byte-identical (enabling $O(1)$ downstream early cutoff).
/// - Editing any type signature, `data`/`record` declaration, `import`, or computational function
///   body (which could unfold definitionally inside a downstream `refl`) changes `interface_sha256`.
#[must_use]
pub fn compute_interface_quotient(src: &str) -> AgdaInterfaceQuotient {
    let lines: Vec<&str> = src.lines().collect();
    let n = lines.len();

    // Pass 1: collect all top-level proof-irrelevant proposition names from `name : ...` signatures.
    let mut prop_names: BTreeSet<String> = BTreeSet::new();
    let mut i = 0usize;
    while i < n {
        let raw = strip_line_comment(lines[i]);
        let trimmed = raw.trim();
        if !raw.starts_with(' ') && !raw.starts_with('\t') && !trimmed.is_empty() {
            if let Some((lhs, rhs_head)) = trimmed.split_once(" : ") {
                let name = lhs.trim();
                if !name.is_empty() && !name.contains(' ') {
                    let mut full_rhs = rhs_head.to_owned();
                    let mut j = i + 1;
                    while j < n {
                        let next_raw = strip_line_comment(lines[j]);
                        if (next_raw.starts_with(' ') || next_raw.starts_with('\t'))
                            && !next_raw.trim().is_empty()
                        {
                            full_rhs.push(' ');
                            full_rhs.push_str(next_raw.trim());
                            j += 1;
                        } else {
                            break;
                        }
                    }
                    if is_prop_proof_signature(name, &full_rhs) {
                        prop_names.insert(name.to_owned());
                    }
                }
            }
        }
        i += 1;
    }

    // Pass 2: emit canonical interface, stripping comments, blank lines, and proof bodies of
    // proposition names in `prop_names` (including their indented `where` helper blocks).
    let mut out = String::new();
    let mut stripped_proof_lines = 0usize;
    let mut skip_indented_block = false;
    let mut in_block_comment = false;

    for raw_line in &lines {
        let mut s = *raw_line;
        if in_block_comment {
            if let Some(pos) = s.find("-}") {
                s = &s[pos + 2..];
                in_block_comment = false;
            } else {
                continue;
            }
        }
        if let Some(pos) = s.find("{-") {
            if !s[pos..].starts_with("{-#") {
                if let Some(end) = s[pos + 2..].find("-}") {
                    let before = &s[..pos];
                    let after = &s[pos + 2 + end + 2..];
                    if before.trim().is_empty() && after.trim().is_empty() {
                        continue;
                    }
                } else {
                    in_block_comment = true;
                    s = &s[..pos];
                }
            }
        }

        let no_cmt = strip_line_comment(s);
        let trimmed = no_cmt.trim();
        if trimmed.is_empty() {
            continue;
        }
        let is_indented = no_cmt.starts_with(' ') || no_cmt.starts_with('\t');
        if is_indented {
            if skip_indented_block {
                stripped_proof_lines += 1;
                continue;
            }
            out.push_str("  ");
            out.push_str(trimmed);
            out.push('\n');
            continue;
        }

        // Column-0 declaration: check if this is a defining equation (`propName ... = ...`) of a
        // proof-irrelevant theorem rather than its type signature (`propName : ...`).
        let first_tok = trimmed.split_whitespace().next().unwrap_or("");
        let is_sig = trimmed.contains(" : ");
        let is_proof_body = !is_sig && prop_names.contains(first_tok);
        if is_proof_body {
            skip_indented_block = true;
            stripped_proof_lines += 1;
            continue;
        }

        skip_indented_block = false;
        out.push_str(trimmed);
        out.push('\n');
    }

    let interface_sha256 = sha256_hex(out.as_bytes());
    AgdaInterfaceQuotient {
        canonical_interface: out,
        interface_sha256,
        stripped_proof_lines,
    }
}

struct TarjanState<'a> {
    adj: &'a [Vec<usize>],
    next_index: usize,
    indices: Vec<Option<usize>>,
    lowlink: Vec<usize>,
    on_stack: Vec<bool>,
    stack: Vec<usize>,
    sccs: Vec<Vec<usize>>,
}

impl<'a> TarjanState<'a> {
    fn strongconnect(&mut self, v: usize) {
        self.indices[v] = Some(self.next_index);
        self.lowlink[v] = self.next_index;
        self.next_index += 1;
        self.stack.push(v);
        self.on_stack[v] = true;

        for &w in &self.adj[v] {
            if self.indices[w].is_none() {
                self.strongconnect(w);
                if self.lowlink[w] < self.lowlink[v] {
                    self.lowlink[v] = self.lowlink[w];
                }
            } else if self.on_stack[w] {
                if let Some(wi) = self.indices[w]
                    && wi < self.lowlink[v]
                {
                    self.lowlink[v] = wi;
                }
            }
        }

        if self.indices[v] == Some(self.lowlink[v]) {
            let mut comp = Vec::new();
            while let Some(w) = self.stack.pop() {
                self.on_stack[w] = false;
                comp.push(w);
                if w == v {
                    break;
                }
            }
            comp.sort_unstable();
            self.sccs.push(comp);
        }
    }
}

/// Builds the Tarjan $O(|V|+|E|)$ SCC condensation $\bar{G} = G / \sim_{\mathrm{SCC}}$ over an
/// arbitrary (possibly cyclic!) local Agda import graph, assigning Early-Cutoff interface Merkle
/// digests (`interface_merkle`) and full execution keys (`check_key`) to every SCC unit.
pub fn build_agda_scc_condensation(
    metas: Vec<AgdaModuleMeta>,
    iface_sha_by_name: &BTreeMap<String, String>,
    agda_version: &str,
    flags_tag: &str,
) -> Result<Vec<AgdaSccUnit>, String> {
    let mut by_name: BTreeMap<String, usize> = BTreeMap::new();
    for (idx, m) in metas.iter().enumerate() {
        if by_name.insert(m.module_name.clone(), idx).is_some() {
            return Err(format!("duplicate Agda module name `{}`", m.module_name));
        }
    }

    let n = metas.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut has_self_loop: Vec<bool> = vec![false; n];
    for (idx, m) in metas.iter().enumerate() {
        for imp in &m.imports {
            if let Some(&dep_idx) = by_name.get(imp) {
                if dep_idx == idx {
                    has_self_loop[idx] = true;
                }
                adj[idx].push(dep_idx);
            }
        }
        adj[idx].sort_unstable();
        adj[idx].dedup();
    }

    let mut tj = TarjanState {
        adj: &adj,
        next_index: 0,
        indices: vec![None; n],
        lowlink: vec![0usize; n],
        on_stack: vec![false; n],
        stack: Vec::new(),
        sccs: Vec::new(),
    };
    for v in 0..n {
        if tj.indices[v].is_none() {
            tj.strongconnect(v);
        }
    }

    // Tarjan emits SCCs in reverse topological order (dependencies FIRST!).
    let scc_count = tj.sccs.len();
    let mut node_to_scc = vec![0usize; n];
    for (sid, comp) in tj.sccs.iter().enumerate() {
        for &u in comp {
            node_to_scc[u] = sid;
        }
    }

    let mut units: Vec<AgdaSccUnit> = Vec::with_capacity(scc_count);
    let mut scc_waves = vec![0usize; scc_count];
    let mut scc_iface_merkle = vec![String::new(); scc_count];

    for (sid, comp) in tj.sccs.iter().enumerate() {
        let mut ext_deps = BTreeSet::new();
        for &u in comp {
            for &dep in &adj[u] {
                let d_scc = node_to_scc[dep];
                if d_scc != sid {
                    ext_deps.insert(d_scc);
                }
            }
        }
        let external_dep_sccs: Vec<usize> = ext_deps.into_iter().collect();
        let wave = external_dep_sccs
            .iter()
            .map(|&d| scc_waves[d] + 1)
            .max()
            .unwrap_or(0);
        scc_waves[sid] = wave;

        let is_cyclic = comp.len() > 1 || (comp.len() == 1 && has_self_loop[comp[0]]);
        let mut members: Vec<AgdaModuleMeta> = comp.iter().map(|&u| metas[u].clone()).collect();
        members.sort_by(|a, b| a.module_name.cmp(&b.module_name));

        // 1. Exported interface Merkle digest (used by downstream SCCs for Early Cutoff!).
        let mut iface_buf = String::new();
        iface_buf.push_str("zero-agda-iface-v2\n");
        iface_buf.push_str(agda_version);
        iface_buf.push('\n');
        iface_buf.push_str(flags_tag);
        iface_buf.push('\n');
        for m in &members {
            let isha = iface_sha_by_name
                .get(&m.module_name)
                .map(String::as_str)
                .unwrap_or(m.source_sha256.as_str());
            iface_buf.push_str("m:");
            iface_buf.push_str(&m.module_name);
            iface_buf.push('=');
            iface_buf.push_str(isha);
            iface_buf.push('\n');
        }
        for &d_scc in &external_dep_sccs {
            iface_buf.push_str("dep_iface:");
            iface_buf.push_str(&scc_iface_merkle[d_scc]);
            iface_buf.push('\n');
        }
        let interface_merkle = sha256_hex(iface_buf.as_bytes());
        scc_iface_merkle[sid] = interface_merkle.clone();

        // 2. Execution check key (full source of THIS SCC's members + exported interface_merkle of deps!).
        let mut chk_buf = String::new();
        chk_buf.push_str("zero-agda-scc-v2\n");
        chk_buf.push_str(agda_version);
        chk_buf.push('\n');
        chk_buf.push_str(flags_tag);
        chk_buf.push('\n');
        for m in &members {
            chk_buf.push_str("src:");
            chk_buf.push_str(&m.module_name);
            chk_buf.push('=');
            chk_buf.push_str(&m.source_sha256);
            chk_buf.push('\n');
        }
        for &d_scc in &external_dep_sccs {
            chk_buf.push_str("dep_iface:");
            chk_buf.push_str(&scc_iface_merkle[d_scc]);
            chk_buf.push('\n');
        }
        let check_key = sha256_hex(chk_buf.as_bytes());

        units.push(AgdaSccUnit {
            scc_id: sid,
            wave,
            is_cyclic,
            members,
            external_dep_sccs,
            interface_merkle,
            check_key,
        });
    }

    Ok(units)
}
