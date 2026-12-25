// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Byte-addressed Metal device memory (`AgxBuffer`), typed sub-word loads/stores
//! (`U8`/`I8`/`U16`/`I16`/`U32`/`F32`), and atomic RMW helpers for `AgxDevice`.

use super::isa::{
    AGX_FMT_F32, AGX_FMT_I8, AGX_FMT_I16, AGX_FMT_U8, AGX_FMT_U16, AGX_FMT_U32, ATOMIC_ADD_F32,
    ATOMIC_ADD_U32, ATOMIC_MAX_U32, ATOMIC_MIN_U32, ATOMIC_SUB_U32, ATOMIC_XCHG_U32,
};

/// Byte-addressed Metal device memory buffer (`MTLResourceStorageModeShared` equivalent).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AgxBuffer {
    pub bytes: Vec<u8>,
}

impl AgxBuffer {
    pub fn zeroed(byte_len: usize) -> Self {
        Self { bytes: vec![0u8; byte_len] }
    }

    pub fn from_u8(slice: &[u8]) -> Self {
        Self { bytes: slice.to_vec() }
    }

    pub fn from_i16(slice: &[i16]) -> Self {
        let mut bytes = Vec::with_capacity(slice.len() * 2);
        for &v in slice {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self { bytes }
    }

    pub fn from_u32(slice: &[u32]) -> Self {
        let mut bytes = Vec::with_capacity(slice.len() * 4);
        for &v in slice {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self { bytes }
    }

    pub fn from_i32(slice: &[i32]) -> Self {
        let mut bytes = Vec::with_capacity(slice.len() * 4);
        for &v in slice {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self { bytes }
    }

    pub fn from_f32(slice: &[f32]) -> Self {
        let mut bytes = Vec::with_capacity(slice.len() * 4);
        for &v in slice {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self { bytes }
    }

    pub fn to_u32_vec(&self) -> Vec<u32> {
        self.bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    pub fn to_i32_vec(&self) -> Vec<i32> {
        self.bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    pub fn to_f32_vec(&self) -> Vec<f32> {
        self.bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }
}

pub fn read_mem_fmt(mem: &[u8], idx: usize, fmt: u8) -> Result<u32, String> {
    match fmt {
        AGX_FMT_U8 => {
            let b = *mem.get(idx).ok_or_else(|| format!("AGX load U8 OOB idx={idx}"))?;
            Ok(u32::from(b))
        }
        AGX_FMT_I8 => {
            let b = *mem.get(idx).ok_or_else(|| format!("AGX load I8 OOB idx={idx}"))?;
            Ok((b as i8 as i32) as u32)
        }
        AGX_FMT_U16 => {
            let off = idx.checked_mul(2).ok_or("U16 offset overflow")?;
            let sl = mem.get(off..off + 2).ok_or_else(|| format!("AGX load U16 OOB idx={idx}"))?;
            Ok(u32::from(u16::from_le_bytes([sl[0], sl[1]])))
        }
        AGX_FMT_I16 => {
            let off = idx.checked_mul(2).ok_or("I16 offset overflow")?;
            let sl = mem.get(off..off + 2).ok_or_else(|| format!("AGX load I16 OOB idx={idx}"))?;
            Ok((i16::from_le_bytes([sl[0], sl[1]]) as i32) as u32)
        }
        AGX_FMT_U32 | AGX_FMT_F32 => {
            let off = idx.checked_mul(4).ok_or("U32 offset overflow")?;
            let sl = mem.get(off..off + 4).ok_or_else(|| format!("AGX load U32 OOB idx={idx}"))?;
            Ok(u32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]))
        }
        other => Err(format!("unsupported AGX load fmt {other}")),
    }
}

pub fn write_mem_fmt(mem: &mut [u8], idx: usize, fmt: u8, val: u32) -> Result<(), String> {
    match fmt {
        AGX_FMT_U8 | AGX_FMT_I8 => {
            let slot = mem.get_mut(idx).ok_or_else(|| format!("AGX store U8 OOB idx={idx}"))?;
            *slot = val as u8;
            Ok(())
        }
        AGX_FMT_U16 | AGX_FMT_I16 => {
            let off = idx.checked_mul(2).ok_or("U16 offset overflow")?;
            let sl = mem.get_mut(off..off + 2).ok_or_else(|| format!("AGX store U16 OOB idx={idx}"))?;
            sl.copy_from_slice(&(val as u16).to_le_bytes());
            Ok(())
        }
        AGX_FMT_U32 | AGX_FMT_F32 => {
            let off = idx.checked_mul(4).ok_or("U32 offset overflow")?;
            let sl = mem.get_mut(off..off + 4).ok_or_else(|| format!("AGX store U32 OOB idx={idx}"))?;
            sl.copy_from_slice(&val.to_le_bytes());
            Ok(())
        }
        other => Err(format!("unsupported AGX store fmt {other}")),
    }
}

pub(crate) fn atomic_rmw_u32(mem: &mut [u8], idx: usize, val: u32, op: u8) -> Result<u32, String> {
    let old = read_mem_fmt(mem, idx, AGX_FMT_U32)?;
    let next = match op {
        ATOMIC_ADD_U32 => old.wrapping_add(val),
        ATOMIC_SUB_U32 => old.wrapping_sub(val),
        ATOMIC_MAX_U32 => old.max(val),
        ATOMIC_MIN_U32 => old.min(val),
        ATOMIC_XCHG_U32 => val,
        ATOMIC_ADD_F32 => (f32::from_bits(old) + f32::from_bits(val)).to_bits(),
        other => return Err(format!("unsupported AGX atomic op {other}")),
    };
    write_mem_fmt(mem, idx, AGX_FMT_U32, next)?;
    Ok(old)
}
