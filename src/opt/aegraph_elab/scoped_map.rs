//! Generation-tagged `O(1)` lexical dominance-scoped hash-consing map.
//!
//! Keys are `(ty, op, avail_region)` where `op` carries canonicalized operand
//! IDs and `avail_region` encodes the exact dominance ceiling of the value.

use std::collections::HashMap;

use crate::ir::{ElemTy, Op, RegionId};

/// Dominance-scoped hash-consing key `(ty, op, avail_region)`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ScopedKey {
    pub ty: ElemTy,
    pub op: Op,
    pub avail_region: RegionId,
}

impl ScopedKey {
    /// Constructs a new [`ScopedKey`].
    #[must_use]
    pub const fn new(ty: ElemTy, op: Op, avail_region: RegionId) -> Self {
        Self {
            ty,
            op,
            avail_region,
        }
    }
}

#[derive(Clone, Debug)]
struct ScopedEntry<V> {
    epoch: u32,
    value: V,
}

/// Lexical dominance-scoped map with `O(1)` lookup, insertion, and generation
/// invalidation, plus scoped undo buckets on region entry/exit.
#[derive(Clone, Debug)]
pub struct ScopedMap<V> {
    epoch: u32,
    table: HashMap<ScopedKey, ScopedEntry<V>>,
    scopes: Vec<Vec<(ScopedKey, Option<ScopedEntry<V>>)>>,
}

impl<V: Clone> Default for ScopedMap<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V: Clone> ScopedMap<V> {
    /// Creates a new [`ScopedMap`] with an active root scope (`depth = 0`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            epoch: 1,
            table: HashMap::new(),
            scopes: vec![Vec::new()],
        }
    }

    /// Returns the number of currently open lexical scopes.
    #[must_use]
    pub fn depth(&self) -> usize {
        self.scopes.len()
    }

    /// Pushes a new child dominance scope (`O(1)`).
    pub fn push_scope(&mut self) {
        self.scopes.push(Vec::new());
    }

    /// Pops the innermost dominance scope and restores overwritten outer
    /// entries (`O(|entries_in_scope|)`).
    pub fn pop_scope(&mut self) {
        if self.scopes.len() <= 1 {
            return;
        }
        if let Some(undo) = self.scopes.pop() {
            for (key, prev) in undo.into_iter().rev() {
                match prev {
                    Some(entry) if entry.epoch == self.epoch => {
                        self.table.insert(key, entry);
                    }
                    _ => {
                        self.table.remove(&key);
                    }
                }
            }
        }
    }

    /// Inserts `(key, value)` into the currently active innermost scope.
    pub fn insert(&mut self, key: ScopedKey, value: V) {
        let target = self.scopes.len().saturating_sub(1);
        self.insert_at_depth(target, key, value);
    }

    /// Inserts `(key, value)` at explicit dominance scope depth `scope_depth`,
    /// recording the undo log on that ancestor scope so sibling subtrees at
    /// deeper levels never clobber or leak across unrelated branches.
    pub fn insert_at_depth(&mut self, scope_depth: usize, key: ScopedKey, value: V) {
        let idx = if self.scopes.is_empty() {
            self.scopes.push(Vec::new());
            0
        } else {
            scope_depth.min(self.scopes.len() - 1)
        };
        let prev = self
            .table
            .insert(
                key.clone(),
                ScopedEntry {
                    epoch: self.epoch,
                    value,
                },
            )
            .filter(|e| e.epoch == self.epoch);
        self.scopes[idx].push((key, prev));
    }

    /// Inserts `(key, value)` into `scope_depth` only when `allow_insert` is true,
    /// returning `true` if inserted (pressure-aware demand-pull gate).
    pub fn insert_at_depth_if(
        &mut self,
        scope_depth: usize,
        key: ScopedKey,
        value: V,
        allow_insert: bool,
    ) -> bool {
        if !allow_insert {
            return false;
        }
        self.insert_at_depth(scope_depth, key, value);
        true
    }

    /// Exact `O(1)` lookup by `(ty, op, avail_region)` in the active generation.
    #[must_use]
    pub fn get(&self, key: &ScopedKey) -> Option<&V> {
        let entry = self.table.get(key)?;
        if entry.epoch == self.epoch {
            Some(&entry.value)
        } else {
            None
        }
    }

    /// Looks up `(ty, op, anc)` walking from `start_region` up `parent` to `stop_region`
    /// (inclusive), returning the nearest dominating `(avail_region, value)`.
    #[must_use]
    pub fn get_dominating_until(
        &self,
        ty: ElemTy,
        op: &Op,
        start_region: RegionId,
        stop_region: RegionId,
        parent: &[Option<RegionId>],
    ) -> Option<(RegionId, &V)> {
        let mut cur = Some(start_region);
        let mut steps = 0usize;
        let limit = parent.len();
        while let Some(rid) = cur {
            let key = ScopedKey::new(ty, op.clone(), rid);
            if let Some(val) = self.get(&key) {
                return Some((rid, val));
            }
            if rid == stop_region || rid >= limit || steps > limit {
                break;
            }
            cur = parent[rid];
            steps += 1;
        }
        None
    }

    /// Looks up `(ty, op, anc)` walking from `start_region` up `parent` to the
    /// root region, returning the nearest dominating `(avail_region, value)`.
    #[must_use]
    pub fn get_dominating(
        &self,
        ty: ElemTy,
        op: &Op,
        start_region: RegionId,
        parent: &[Option<RegionId>],
    ) -> Option<(RegionId, &V)> {
        self.get_dominating_until(ty, op, start_region, usize::MAX, parent)
    }

    /// Resets all entries in `O(1)` via generation bump while retaining backing
    /// hash-table capacity.
    pub fn clear(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.table.clear();
            self.epoch = 1;
        }
        self.scopes.clear();
        self.scopes.push(Vec::new());
    }
}
