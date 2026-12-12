//! Live `HostOracle` abstraction and Wasm-R3 shadow-memory Record-Reduce-Replay
//! evaluator support (`lean/ZeroHostEffectSpec.lean` Sections 4 & 6).

/// Live or replayed host environment invoked by `Op::HostEffect`.
pub trait HostOracle {
    /// Executes host capability `op_tag` with concrete `args` against guest byte
    /// buffers `bufs`, returning the scalar `hostRet` value into SSA space.
    fn invoke(&mut self, op_tag: u16, args: &[i64], bufs: &mut [Vec<u8>]) -> i64;
}

/// Backwards-compatible stub oracle returning `0` without mutating buffers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZeroStubOracle;

impl HostOracle for ZeroStubOracle {
    fn invoke(&mut self, _op_tag: u16, _args: &[i64], _bufs: &mut [Vec<u8>]) -> i64 {
        0
    }
}

/// Single minimal byte-level host mutation diff (`bufs[buf_idx][offset] = value`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ShadowMemDiff {
    pub buf_idx: usize,
    pub offset: usize,
    pub value: u8,
}

/// Recorded outcome of one `Op::HostEffect` invocation after shadow-memory reduction.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RecordedHostEffect {
    pub op_tag: u16,
    pub ret_val: i64,
    pub shadow_mem_diffs: Vec<ShadowMemDiff>,
    pub buf_resizes: Vec<(usize, usize)>,
}

/// Wasm-R3 shadow-memory write reducer (`ZeroHostEffectSpec.reduceHostWrites`):
/// suppresses writes whose byte already equals `shadow[buf_idx][offset]`,
/// returning `(kept_diffs, dropped_count)` while advancing `shadow`.
#[must_use]
pub fn reduce_host_writes(
    shadow: &mut [Vec<u8>],
    writes: &[ShadowMemDiff],
) -> (Vec<ShadowMemDiff>, usize) {
    let mut kept = Vec::new();
    let mut dropped = 0usize;
    for &w in writes {
        let Some(buf) = shadow.get_mut(w.buf_idx) else {
            kept.push(w);
            continue;
        };
        if w.offset < buf.len() && buf[w.offset] == w.value {
            dropped += 1;
        } else {
            if w.offset >= buf.len() {
                buf.resize(w.offset + 1, 0);
            }
            buf[w.offset] = w.value;
            kept.push(w);
        }
    }
    (kept, dropped)
}

/// Deterministic standalone replay oracle driven solely by recorded `ret_val`s
/// and reduced shadow-memory diffs (zero live host dependency).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HostEffectReplayTable {
    entries: Vec<RecordedHostEffect>,
    cursor: usize,
    desync_count: usize,
}

impl HostEffectReplayTable {
    /// Constructs a replay table from recorded host-effect entries.
    #[must_use]
    pub fn new(entries: Vec<RecordedHostEffect>) -> Self {
        Self {
            entries,
            cursor: 0,
            desync_count: 0,
        }
    }

    /// Resets the replay cursor and desync counter for a fresh replay pass.
    pub fn reset(&mut self) {
        self.cursor = 0;
        self.desync_count = 0;
    }

    /// Number of recorded host invocations in the table.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the table has no recorded host invocations.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Total reduced byte diffs stored across all entries.
    #[must_use]
    pub fn total_diffs(&self) -> usize {
        self.entries.iter().map(|e| e.shadow_mem_diffs.len()).sum()
    }

    /// Number of unconsumed entries remaining from the current cursor.
    #[must_use]
    pub fn remaining(&self) -> usize {
        self.entries.len().saturating_sub(self.cursor)
    }

    /// Number of tag/cursor/bounds desynchronizations observed during replay.
    #[must_use]
    pub const fn desync_count(&self) -> usize {
        self.desync_count
    }

    /// Read-only slice of recorded entries.
    #[must_use]
    pub fn entries(&self) -> &[RecordedHostEffect] {
        &self.entries
    }

    /// Mutable access to recorded entries (for negative-knockout perturbation).
    pub fn entries_mut(&mut self) -> &mut Vec<RecordedHostEffect> {
        &mut self.entries
    }
}

impl HostOracle for HostEffectReplayTable {
    fn invoke(&mut self, op_tag: u16, _args: &[i64], bufs: &mut [Vec<u8>]) -> i64 {
        let Some(entry) = self.entries.get(self.cursor) else {
            self.desync_count += 1;
            return 0;
        };
        self.cursor += 1;
        if entry.op_tag != op_tag {
            self.desync_count += 1;
            return 0;
        }
        for &(buf_idx, new_len) in &entry.buf_resizes {
            if let Some(buf) = bufs.get_mut(buf_idx) {
                buf.resize(new_len, 0);
            } else {
                self.desync_count += 1;
            }
        }
        for diff in &entry.shadow_mem_diffs {
            if let Some(buf) = bufs.get_mut(diff.buf_idx)
                && diff.offset < buf.len()
            {
                buf[diff.offset] = diff.value;
            } else {
                self.desync_count += 1;
            }
        }
        entry.ret_val
    }
}

/// Wasm-R3 recording wrapper over any live `HostOracle`.
///
/// Tracks shadow memory across guest and host writes, suppressing redundant
/// host bytes that already match pre-call guest/shadow state while recording
/// minimal `ShadowMemDiff`s into a deterministic `HostEffectReplayTable`.
#[derive(Clone, Debug)]
pub struct RecordingOracle<H> {
    inner: H,
    shadow_bufs: Vec<Vec<u8>>,
    recorded: Vec<RecordedHostEffect>,
    redundant_bytes_dropped: usize,
}

impl<H: HostOracle> RecordingOracle<H> {
    /// Wraps live oracle `inner` with an initially empty shadow memory.
    #[must_use]
    pub fn new(inner: H) -> Self {
        Self {
            inner,
            shadow_bufs: Vec::new(),
            recorded: Vec::new(),
            redundant_bytes_dropped: 0,
        }
    }

    /// Shared reference to the wrapped live oracle.
    #[must_use]
    pub const fn inner(&self) -> &H {
        &self.inner
    }

    /// Mutable reference to the wrapped live oracle.
    pub fn inner_mut(&mut self) -> &mut H {
        &mut self.inner
    }

    /// Slice of recorded reduced host-effect invocations.
    #[must_use]
    pub fn recorded(&self) -> &[RecordedHostEffect] {
        &self.recorded
    }

    /// Total number of unchanged/redundant guest bytes omitted from `shadow_mem_diffs`.
    #[must_use]
    pub const fn redundant_bytes_dropped(&self) -> usize {
        self.redundant_bytes_dropped
    }

    /// Consumes the recorder and produces a fresh `HostEffectReplayTable`.
    #[must_use]
    pub fn into_replay_table(self) -> HostEffectReplayTable {
        HostEffectReplayTable::new(self.recorded)
    }

    /// Clones the recorded trace into a fresh `HostEffectReplayTable`.
    #[must_use]
    pub fn to_replay_table(&self) -> HostEffectReplayTable {
        HostEffectReplayTable::new(self.recorded.clone())
    }

    fn sync_shadow_from(&mut self, bufs: &[Vec<u8>]) {
        if self.shadow_bufs.len() != bufs.len() {
            self.shadow_bufs.resize_with(bufs.len(), Vec::new);
        }
        for (dst, src) in self.shadow_bufs.iter_mut().zip(bufs.iter()) {
            dst.clear();
            dst.extend_from_slice(src);
        }
    }
}

impl<H: HostOracle> HostOracle for RecordingOracle<H> {
    fn invoke(&mut self, op_tag: u16, args: &[i64], bufs: &mut [Vec<u8>]) -> i64 {
        self.sync_shadow_from(bufs);
        let ret_val = self.inner.invoke(op_tag, args, bufs);

        let mut diffs = Vec::new();
        let mut resizes = Vec::new();
        for (buf_idx, (old, new)) in self.shadow_bufs.iter().zip(bufs.iter()).enumerate() {
            if new.len() != old.len() {
                resizes.push((buf_idx, new.len()));
            }
            let common = old.len().min(new.len());
            for offset in 0..common {
                if new[offset] != old[offset] {
                    diffs.push(ShadowMemDiff {
                        buf_idx,
                        offset,
                        value: new[offset],
                    });
                } else {
                    self.redundant_bytes_dropped += 1;
                }
            }
            for (offset, &byte) in new.iter().enumerate().skip(common) {
                if byte != 0 {
                    diffs.push(ShadowMemDiff {
                        buf_idx,
                        offset,
                        value: byte,
                    });
                } else {
                    self.redundant_bytes_dropped += 1;
                }
            }
        }
        self.sync_shadow_from(bufs);
        self.recorded.push(RecordedHostEffect {
            op_tag,
            ret_val,
            shadow_mem_diffs: diffs,
            buf_resizes: resizes,
        });
        ret_val
    }
}
