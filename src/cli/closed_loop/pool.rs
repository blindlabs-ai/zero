//! Scoped worker pool with LIFO nested-wave work-stealing and LPT scheduling.

#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

trait PoolWork: Send + Sync {
    fn has_ready(&self) -> bool;
    fn is_done(&self) -> bool;
    fn step(&self, pool: &ScopedPool);
}

struct WorkEntry {
    work: Arc<dyn PoolWork>,
    max_workers: usize,
    closed: AtomicBool,
    active: AtomicUsize,
}

struct PoolInner {
    entries: Vec<Arc<WorkEntry>>,
    shutdown: bool,
}

struct PoolState {
    inner: Mutex<PoolInner>,
    cv: Condvar,
}

/// Shared scoped worker pool (`1` `std::thread::scope` per audit) with LIFO nested-wave
/// work-stealing and zero thread-stack thrash across sequential audit phases.
#[derive(Clone)]
pub(super) struct ScopedPool {
    state: Arc<PoolState>,
}

impl ScopedPool {
    pub(super) fn with<R>(f: impl FnOnce(&ScopedPool) -> R) -> R {
        let pool = ScopedPool {
            state: Arc::new(PoolState {
                inner: Mutex::new(PoolInner {
                    entries: Vec::new(),
                    shutdown: false,
                }),
                cv: Condvar::new(),
            }),
        };
        let workers = std::thread::available_parallelism()
            .map_or(4, usize::from)
            .max(1);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers.saturating_sub(1));
            for _ in 1..workers {
                let p = pool.clone();
                if let Ok(h) = std::thread::Builder::new()
                    .stack_size(16 << 20)
                    .spawn_scoped(scope, move || p.worker_loop())
                {
                    handles.push(h);
                }
            }
            let out = f(&pool);
            pool.shutdown();
            for h in handles {
                let _ = h.join();
            }
            out
        })
    }

    fn notify(&self) {
        let _g = self.state.inner.lock();
        self.state.cv.notify_all();
    }

    fn shutdown(&self) {
        if let Ok(mut g) = self.state.inner.lock() {
            g.shutdown = true;
            self.state.cv.notify_all();
        }
    }

    fn pick_entry(g: &PoolInner, after_parent: Option<&Arc<WorkEntry>>) -> Option<Arc<WorkEntry>> {
        let mut found = None;
        for e in g.entries.iter().rev() {
            if let Some(parent) = after_parent
                && Arc::ptr_eq(e, parent)
            {
                break;
            }
            if !e.closed.load(Ordering::Acquire)
                && e.work.has_ready()
                && e.active.load(Ordering::Relaxed) < e.max_workers
            {
                found = Some(e);
                break;
            }
        }
        let e = found?;
        e.active.fetch_add(1, Ordering::AcqRel);
        Some(Arc::clone(e))
    }

    fn finish_entry(&self, entry: &WorkEntry) {
        if entry.active.fetch_sub(1, Ordering::AcqRel) == 1 && entry.closed.load(Ordering::Acquire)
        {
            self.notify();
        }
    }

    fn worker_loop(&self) {
        loop {
            let picked = {
                let Ok(mut g) = self.state.inner.lock() else {
                    return;
                };
                loop {
                    if let Some(e) = Self::pick_entry(&g, None) {
                        break e;
                    }
                    if g.shutdown {
                        return;
                    }
                    let Ok(ng) = self.state.cv.wait(g) else {
                        return;
                    };
                    g = ng;
                }
            };
            picked.work.step(self);
            self.finish_entry(&picked);
        }
    }

    fn run_entry(&self, work: Arc<dyn PoolWork>, max_workers: usize) {
        let entry = Arc::new(WorkEntry {
            work,
            max_workers: max_workers.max(1),
            closed: AtomicBool::new(false),
            active: AtomicUsize::new(1),
        });
        if let Ok(mut g) = self.state.inner.lock() {
            g.entries.push(Arc::clone(&entry));
            self.state.cv.notify_all();
        }
        entry.work.step(self);
        while !entry.work.is_done() {
            let next = {
                let Ok(mut g) = self.state.inner.lock() else {
                    break;
                };
                loop {
                    if entry.work.is_done() {
                        break None;
                    }
                    if entry.work.has_ready() {
                        break Some(Arc::clone(&entry));
                    }
                    if let Some(other) = Self::pick_entry(&g, Some(&entry)) {
                        break Some(other);
                    }
                    let Ok(ng) = self.state.cv.wait(g) else {
                        break None;
                    };
                    g = ng;
                }
            };
            let Some(other) = next else { break };
            other.work.step(self);
            if !Arc::ptr_eq(&other, &entry) {
                self.finish_entry(&other);
            }
        }
        if let Ok(mut g) = self.state.inner.lock() {
            entry.closed.store(true, Ordering::Release);
            g.entries.retain(|e| !Arc::ptr_eq(e, &entry));
            if entry.active.fetch_sub(1, Ordering::AcqRel) > 1 {
                while entry.active.load(Ordering::Acquire) > 0 {
                    let Ok(ng) = self.state.cv.wait(g) else { break };
                    g = ng;
                }
            }
        }
        while Arc::strong_count(&entry) > 1 {
            std::thread::yield_now();
        }
    }

    pub(super) fn two_stage<B, R, F1, F2>(
        &self,
        s1_len: usize,
        s1_order: Vec<usize>,
        init_s1: F1,
        run_s2: F2,
    ) -> (Vec<Option<Arc<B>>>, Vec<(usize, usize, R)>)
    where
        B: Send + Sync + 'static,
        R: Send + Sync + 'static,
        F1: Fn(usize, usize) -> (B, Vec<(usize, usize)>) + Send + Sync + 'static,
        F2: Fn(usize, usize, &B) -> R + Send + Sync + 'static,
    {
        if s1_order.is_empty() {
            return ((0..s1_len).map(|_| None).collect(), Vec::new());
        }
        struct S1Slot<B> {
            built: OnceLock<Arc<B>>,
            jobs: OnceLock<Vec<usize>>,
            cursor: AtomicUsize,
            done: AtomicBool,
        }
        struct TwoStageWork<B, R, F1, F2> {
            s1_order: Vec<usize>,
            s1_slots: Vec<S1Slot<B>>,
            next_s1: AtomicUsize,
            s1_remaining: AtomicUsize,
            s2_unclaimed: AtomicUsize,
            s2_unfinished: AtomicUsize,
            s2_results: Mutex<Vec<(usize, usize, R)>>,
            init_s1: F1,
            run_s2: F2,
        }
        impl<B, R, F1, F2> PoolWork for TwoStageWork<B, R, F1, F2>
        where
            B: Send + Sync,
            R: Send + Sync,
            F1: Fn(usize, usize) -> (B, Vec<(usize, usize)>) + Send + Sync,
            F2: Fn(usize, usize, &B) -> R + Send + Sync,
        {
            fn has_ready(&self) -> bool {
                self.next_s1.load(Ordering::Relaxed) < self.s1_order.len()
                    || self.s2_unclaimed.load(Ordering::Acquire) > 0
            }
            fn is_done(&self) -> bool {
                self.s1_remaining.load(Ordering::Acquire) == 0
                    && self.s2_unfinished.load(Ordering::Acquire) == 0
            }
            fn step(&self, pool: &ScopedPool) {
                let mut local: Vec<(usize, usize, R)> = Vec::new();
                loop {
                    let pos = self.next_s1.fetch_add(1, Ordering::Relaxed);
                    if pos < self.s1_order.len() {
                        let s1_idx = self.s1_order[pos];
                        let (b, mut jobs) = (self.init_s1)(pos, s1_idx);
                        jobs.sort_unstable_by(|&(wa, ia), &(wb, ib)| {
                            wb.cmp(&wa).then_with(|| ia.cmp(&ib))
                        });
                        let job_ids: Vec<usize> = jobs.into_iter().map(|(_, id)| id).collect();
                        let added = job_ids.len();
                        let slot = &self.s1_slots[s1_idx];
                        let _ = slot.built.set(Arc::new(b));
                        if added == 0 {
                            slot.done.store(true, Ordering::Release);
                        }
                        let _ = slot.jobs.set(job_ids);
                        if added > 0 {
                            self.s2_unfinished.fetch_add(added, Ordering::AcqRel);
                            self.s2_unclaimed.fetch_add(added, Ordering::AcqRel);
                        }
                        let s1_done = self.s1_remaining.fetch_sub(1, Ordering::AcqRel) == 1;
                        let all_done = s1_done && self.s2_unfinished.load(Ordering::Acquire) == 0;
                        if added > 0 || all_done {
                            pool.notify();
                        }
                        continue;
                    }
                    if self.s2_unclaimed.load(Ordering::Acquire) == 0 {
                        break;
                    }
                    let mut picked: Option<(usize, usize, &Arc<B>)> = None;
                    for &s1_idx in &self.s1_order {
                        let slot = &self.s1_slots[s1_idx];
                        if slot.done.load(Ordering::Acquire) {
                            continue;
                        }
                        let Some(jobs) = slot.jobs.get() else {
                            continue;
                        };
                        let j_pos = slot.cursor.fetch_add(1, Ordering::Relaxed);
                        if j_pos < jobs.len() {
                            if j_pos + 1 >= jobs.len() {
                                slot.done.store(true, Ordering::Release);
                            }
                            self.s2_unclaimed.fetch_sub(1, Ordering::AcqRel);
                            if let Some(b) = slot.built.get() {
                                picked = Some((s1_idx, jobs[j_pos], b));
                                break;
                            }
                        } else {
                            slot.done.store(true, Ordering::Release);
                        }
                    }
                    let Some((s1_idx, s2_idx, b)) = picked else {
                        break;
                    };
                    local.push((s1_idx, s2_idx, (self.run_s2)(s1_idx, s2_idx, b)));
                }
                let done_cnt = local.len();
                if done_cnt > 0 {
                    if let Ok(mut out) = self.s2_results.lock() {
                        out.extend(local);
                    }
                    if self.s2_unfinished.fetch_sub(done_cnt, Ordering::AcqRel) == done_cnt
                        && self.s1_remaining.load(Ordering::Acquire) == 0
                    {
                        pool.notify();
                    }
                }
            }
        }
        let n1 = s1_order.len();
        let work = Arc::new(TwoStageWork {
            s1_order,
            s1_slots: (0..s1_len)
                .map(|_| S1Slot {
                    built: OnceLock::new(),
                    jobs: OnceLock::new(),
                    cursor: AtomicUsize::new(0),
                    done: AtomicBool::new(false),
                })
                .collect(),
            next_s1: AtomicUsize::new(0),
            s1_remaining: AtomicUsize::new(n1),
            s2_unclaimed: AtomicUsize::new(0),
            s2_unfinished: AtomicUsize::new(0),
            s2_results: Mutex::new(Vec::new()),
            init_s1,
            run_s2,
        });
        self.run_entry(Arc::clone(&work) as Arc<dyn PoolWork>, usize::MAX);
        let built = work
            .s1_slots
            .iter()
            .map(|s| s.built.get().map(Arc::clone))
            .collect();
        let res = work
            .s2_results
            .lock()
            .map(|mut g| std::mem::take(&mut *g))
            .unwrap_or_default();
        (built, res)
    }

    pub(super) fn parallel_drop<T: Send + Sync + 'static>(&self, mut items: Vec<T>) {
        let len = items.len();
        if len < 4 {
            drop(items);
            return;
        }
        let chunk_sz = (len / 48).max(1);
        let mut chunks: Vec<Mutex<Vec<T>>> = Vec::with_capacity(len.div_ceil(chunk_sz));
        while !items.is_empty() {
            let take_at = items.len().saturating_sub(chunk_sz);
            chunks.push(Mutex::new(items.split_off(take_at)));
        }
        let n_chunks = chunks.len();
        let order: Vec<usize> = (0..n_chunks).collect();
        let _ = self.steal_lpt_capped(n_chunks, order, usize::MAX, move |idx| {
            if let Ok(mut g) = chunks[idx].lock() {
                drop(std::mem::take(&mut *g));
            }
        });
    }

    pub(super) fn steal_lpt_capped<R, F>(
        &self,
        items_len: usize,
        order: Vec<usize>,
        max_workers: usize,
        f: F,
    ) -> Vec<Option<R>>
    where
        R: Send + Sync + 'static,
        F: Fn(usize) -> R + Send + Sync + 'static,
    {
        let n = order.len();
        let mut out: Vec<Option<R>> = (0..items_len).map(|_| None).collect();
        if n == 0 {
            return out;
        }
        if max_workers <= 1 || n < 4 {
            for idx in order {
                out[idx] = Some(f(idx));
            }
            return out;
        }
        struct StealWork<R, F> {
            order: Vec<usize>,
            next: AtomicUsize,
            remaining: AtomicUsize,
            results: Mutex<Vec<(usize, R)>>,
            f: F,
        }
        impl<R, F> PoolWork for StealWork<R, F>
        where
            R: Send + Sync,
            F: Fn(usize) -> R + Send + Sync,
        {
            fn has_ready(&self) -> bool {
                self.next.load(Ordering::Relaxed) < self.order.len()
            }
            fn is_done(&self) -> bool {
                self.remaining.load(Ordering::Acquire) == 0
            }
            fn step(&self, pool: &ScopedPool) {
                let mut local: Vec<(usize, R)> = Vec::new();
                loop {
                    let pos = self.next.fetch_add(1, Ordering::Relaxed);
                    if pos >= self.order.len() {
                        break;
                    }
                    let idx = self.order[pos];
                    local.push((idx, (self.f)(idx)));
                }
                let done_cnt = local.len();
                if done_cnt > 0 {
                    if let Ok(mut res) = self.results.lock() {
                        res.extend(local);
                    }
                    if self.remaining.fetch_sub(done_cnt, Ordering::AcqRel) == done_cnt {
                        pool.notify();
                    }
                }
            }
        }
        let work = Arc::new(StealWork {
            order,
            next: AtomicUsize::new(0),
            remaining: AtomicUsize::new(n),
            results: Mutex::new(Vec::with_capacity(n)),
            f,
        });
        self.run_entry(Arc::clone(&work) as Arc<dyn PoolWork>, max_workers);
        if let Ok(mut w) = work.results.lock() {
            for (idx, val) in std::mem::take(&mut *w) {
                out[idx] = Some(val);
            }
        }
        out
    }
}

pub(super) fn parallel_steal_lpt<'a, T: Sync + 'a, R: Send, F>(
    items: &'a [T],
    order: &[usize],
    f: F,
) -> Vec<Option<R>>
where
    F: Fn(usize, &'a T) -> R + Sync,
{
    let n = order.len();
    let mut out: Vec<Option<R>> = (0..items.len()).map(|_| None).collect();
    if n == 0 || n < 4 {
        for &idx in order {
            out[idx] = Some(f(idx, &items[idx]));
        }
        return out;
    }
    let workers = std::thread::available_parallelism()
        .map_or(4, usize::from)
        .min(n);
    if workers <= 1 {
        for &idx in order {
            out[idx] = Some(f(idx, &items[idx]));
        }
        return out;
    }
    let next = AtomicUsize::new(0);
    let chunks = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            if let Ok(h) = std::thread::Builder::new()
                .stack_size(16 << 20)
                .spawn_scoped(scope, || {
                    let mut local = Vec::new();
                    loop {
                        let pos = next.fetch_add(1, Ordering::Relaxed);
                        if pos >= n {
                            break;
                        }
                        let idx = order[pos];
                        local.push((idx, f(idx, &items[idx])));
                    }
                    local
                })
            {
                handles.push(h);
            }
        }
        handles
            .into_iter()
            .filter_map(|h| h.join().ok())
            .collect::<Vec<_>>()
    });
    for chunk in chunks {
        for (idx, val) in chunk {
            out[idx] = Some(val);
        }
    }
    out
}
