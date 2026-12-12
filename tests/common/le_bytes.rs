#![forbid(unsafe_code)]

pub fn to_le_bytes<T: Copy>(xs: &[T], push: impl Fn(T, &mut Vec<u8>)) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * std::mem::size_of::<T>());
    for &x in xs {
        push(x, &mut out);
    }
    out
}

pub fn u32_bytes(xs: &[u32]) -> Vec<u8> {
    to_le_bytes(xs, |x, o| o.extend_from_slice(&x.to_le_bytes()))
}
