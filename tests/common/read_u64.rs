#![forbid(unsafe_code)]

pub fn read_u64(out: &[u8]) -> u64 {
    assert!(out.len() >= 8, "expected >= 8 bytes, got {}", out.len());
    u64::from_le_bytes(out[..8].try_into().unwrap())
}
