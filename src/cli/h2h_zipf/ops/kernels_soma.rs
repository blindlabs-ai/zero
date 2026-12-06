//! SOMA (`Miosa-osa/SOMA`) systems benchmark kernels, reference implementations,
//! and deterministic SplitMix64 input generators.

#![forbid(unsafe_code)]

/// SOMA Kernel 1: Split-virtqueue available/descriptor index stride + wrapping lookup.
pub const SOMA_VIRTIO_QUEUE_AVAIL_SRC: &str = r#"
/// @domain n: 0..=4096, ring_mask: 0..=255
pub fn soma_virtio_queue_avail(
    avail_ring: &[u16],
    desc_flags: &[u16],
    n: usize,
    avail_idx: u16,
    ring_mask: u16,
) -> u64 {
    let mut acc = 0u64;
    let mut i = 0usize;
    while i < n && i < avail_ring.len() && i < desc_flags.len() {
        let slot = ((avail_idx.wrapping_add(i as u16)) & ring_mask) as usize;
        if slot < avail_ring.len() && slot < desc_flags.len() {
            acc = acc.wrapping_add((avail_ring[slot] ^ desc_flags[slot] ^ (slot as u16)) as u64);
        }
        i += 1usize;
    }
    acc
}
"#;

/// SOMA Kernel 2: 64-bit word CoW dirty-page bitmap popcount scan sweep.
pub const SOMA_COW_DIRTY_BITMAP_SRC: &str = r#"
/// @domain n: 0..=4096
pub fn soma_cow_dirty_bitmap(bitmap: &[u64], n: usize) -> u64 {
    let mut dirty = 0u64;
    let mut i = 0usize;
    while i < n && i < bitmap.len() {
        dirty = dirty.wrapping_add(bitmap[i].count_ones() as u64);
        i += 1usize;
    }
    dirty
}
"#;

/// SOMA Kernel 3: Overflow-safe 4 KiB page alignment + guest memory region sizing (`LOW_RAM_END` hole).
pub const SOMA_MEMORY_LAYOUT_ALIGN_SRC: &str = r#"
/// @domain req_bytes: 0..=1099511627776
pub fn soma_memory_layout_align(req_bytes: &[u64; 8], out_span: &mut [u64; 8]) {
    for k in 0..8usize {
        let aligned = (req_bytes[k] + 4095u64) & (!4095u64);
        let high_hole = if aligned > 0xC000_0000u64 {
            0x4000_0000u64
        } else {
            0u64
        };
        out_span[k] = aligned + high_hole;
    }
}
"#;

/// Reference Rust evaluation of `soma_virtio_queue_avail`.
#[must_use]
pub fn ref_soma_virtio_queue_avail(
    avail_ring: &[u16],
    desc_flags: &[u16],
    n: usize,
    avail_idx: u16,
    ring_mask: u16,
) -> u64 {
    let mut acc = 0u64;
    let lim = n.min(avail_ring.len()).min(desc_flags.len());
    for i in 0..lim {
        let slot = usize::from(avail_idx.wrapping_add(i as u16) & ring_mask);
        if slot < avail_ring.len() && slot < desc_flags.len() {
            let v = avail_ring[slot] ^ desc_flags[slot] ^ (slot as u16);
            acc = acc.wrapping_add(u64::from(v));
        }
    }
    acc
}

/// Reference Rust evaluation of `soma_cow_dirty_bitmap`.
#[must_use]
pub fn ref_soma_cow_dirty_bitmap(bitmap: &[u64], n: usize) -> u64 {
    bitmap
        .iter()
        .take(n)
        .map(|word| u64::from(word.count_ones()))
        .sum()
}

/// Reference Rust evaluation of `soma_memory_layout_align`.
pub fn ref_soma_memory_layout_align(req_bytes: &[u64; 8], out_span: &mut [u64; 8]) {
    for k in 0..8usize {
        let aligned = (req_bytes[k] + 4095u64) & (!4095u64);
        let high_hole = if aligned > 0xC000_0000u64 {
            0x4000_0000u64
        } else {
            0u64
        };
        out_span[k] = aligned + high_hole;
    }
}
