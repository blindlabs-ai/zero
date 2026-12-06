//! Read-only x86-64 machine-byte decoder for `B_inner` inner-loop conditional-branch counting.
//!
//! Decodes true x86-64 instruction boundaries (legacy prefixes, REX, VEX `0xC4`/`0xC5`,
//! EVEX `0x62`, ModR/M, SIB, displacements, and immediates) so payload bytes in
//! `0x70..=0x7F` are never miscounted as conditional jumps.

#![forbid(unsafe_code)]

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BranchKind {
    Cond(isize),
    Uncond(isize),
}

#[derive(Clone, Copy, Debug)]
struct DecodedStep {
    off: usize,
    next: usize,
    branch: Option<BranchKind>,
}

fn read_u8_at(code: &[u8], off: usize) -> Option<u8> {
    code.get(off).copied()
}

fn read_i8_at(code: &[u8], off: usize) -> Option<isize> {
    code.get(off).map(|&b| isize::from(b as i8))
}

fn read_i32_at(code: &[u8], off: usize) -> Option<isize> {
    let s = code.get(off..off + 4)?;
    Some(i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as isize)
}

fn decode_modrm_tail(code: &[u8], pos: usize) -> Option<(u8, usize)> {
    let modrm = read_u8_at(code, pos)?;
    let mut cur = pos + 1;
    let md = (modrm >> 6) & 3;
    let reg = (modrm >> 3) & 7;
    let rm = modrm & 7;
    if md == 3 {
        return Some((reg, cur));
    }
    let mut need_disp32 = md == 2;
    let need_disp8 = md == 1;
    if rm == 4 {
        let sib = read_u8_at(code, cur)?;
        cur += 1;
        if md == 0 && (sib & 7) == 5 {
            need_disp32 = true;
        }
    } else if md == 0 && rm == 5 {
        need_disp32 = true;
    }
    if need_disp32 {
        cur = cur.checked_add(4)?;
    } else if need_disp8 {
        cur = cur.checked_add(1)?;
    }
    if cur > code.len() {
        return None;
    }
    Some((reg, cur))
}

fn is_legacy_prefix(b: u8) -> bool {
    matches!(
        b,
        0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 | 0x66 | 0x67 | 0xF0 | 0xF2 | 0xF3
    )
}

fn vex_has_imm8(map: u8, opc: u8) -> bool {
    map == 3 || matches!(opc, 0x70..=0x73 | 0xC2 | 0xC4..=0xC6)
}

fn decode_one_insn(code: &[u8], off: usize) -> Option<DecodedStep> {
    let mut cur = off;
    let mut has_66 = false;
    while let Some(b) = read_u8_at(code, cur) {
        if !is_legacy_prefix(b) {
            break;
        }
        if b == 0x66 {
            has_66 = true;
        }
        cur += 1;
    }

    let first = read_u8_at(code, cur)?;
    if first == 0x62 {
        let p0 = read_u8_at(code, cur + 1)?;
        let map = p0 & 0x07;
        let opc = read_u8_at(code, cur + 4)?;
        let (_, mut next) = decode_modrm_tail(code, cur + 5)?;
        if vex_has_imm8(map, opc) {
            next = next.checked_add(1)?;
        }
        return (next <= code.len()).then_some(DecodedStep {
            off,
            next,
            branch: None,
        });
    }
    if first == 0xC5 {
        let opc = read_u8_at(code, cur + 2)?;
        if opc == 0x77 {
            return Some(DecodedStep {
                off,
                next: cur + 3,
                branch: None,
            });
        }
        let (_, mut next) = decode_modrm_tail(code, cur + 3)?;
        if vex_has_imm8(1, opc) {
            next = next.checked_add(1)?;
        }
        return (next <= code.len()).then_some(DecodedStep {
            off,
            next,
            branch: None,
        });
    }
    if first == 0xC4 {
        let p1 = read_u8_at(code, cur + 1)?;
        let map = p1 & 0x1F;
        let opc = read_u8_at(code, cur + 3)?;
        if opc == 0x77 {
            return Some(DecodedStep {
                off,
                next: cur + 4,
                branch: None,
            });
        }
        let (_, mut next) = decode_modrm_tail(code, cur + 4)?;
        if vex_has_imm8(map, opc) {
            next = next.checked_add(1)?;
        }
        return (next <= code.len()).then_some(DecodedStep {
            off,
            next,
            branch: None,
        });
    }

    let mut rex_w = false;
    if (0x40..=0x4F).contains(&first) {
        rex_w = (first & 0x08) != 0;
        cur += 1;
    }

    let opc = read_u8_at(code, cur)?;
    cur += 1;
    let imm_word = if has_66 { 2 } else { 4 };

    match opc {
        0x70..=0x7F | 0xE0..=0xE3 => {
            let disp = read_i8_at(code, cur)?;
            let next = cur + 1;
            let target = next as isize + disp;
            Some(DecodedStep {
                off,
                next,
                branch: Some(BranchKind::Cond(target)),
            })
        }
        0xEB => {
            let disp = read_i8_at(code, cur)?;
            let next = cur + 1;
            let target = next as isize + disp;
            Some(DecodedStep {
                off,
                next,
                branch: Some(BranchKind::Uncond(target)),
            })
        }
        0xE9 => {
            let disp = read_i32_at(code, cur)?;
            let next = cur + 4;
            let target = next as isize + disp;
            Some(DecodedStep {
                off,
                next,
                branch: Some(BranchKind::Uncond(target)),
            })
        }
        0xE8 => {
            let next = cur + 4;
            (next <= code.len()).then_some(DecodedStep {
                off,
                next,
                branch: None,
            })
        }
        0x0F => {
            let opc2 = read_u8_at(code, cur)?;
            cur += 1;
            match opc2 {
                0x80..=0x8F => {
                    let disp = read_i32_at(code, cur)?;
                    let next = cur + 4;
                    let target = next as isize + disp;
                    Some(DecodedStep {
                        off,
                        next,
                        branch: Some(BranchKind::Cond(target)),
                    })
                }
                0x05 | 0x07 | 0x0B | 0x31 | 0xA2 | 0xC8..=0xCF => Some(DecodedStep {
                    off,
                    next: cur,
                    branch: None,
                }),
                0x38 => {
                    let _opc3 = read_u8_at(code, cur)?;
                    let (_, next) = decode_modrm_tail(code, cur + 1)?;
                    (next <= code.len()).then_some(DecodedStep {
                        off,
                        next,
                        branch: None,
                    })
                }
                0x3A => {
                    let _opc3 = read_u8_at(code, cur)?;
                    let (_, next) = decode_modrm_tail(code, cur + 1)?;
                    let next = next + 1;
                    (next <= code.len()).then_some(DecodedStep {
                        off,
                        next,
                        branch: None,
                    })
                }
                0xBA => {
                    let (_, next) = decode_modrm_tail(code, cur)?;
                    let next = next + 1;
                    (next <= code.len()).then_some(DecodedStep {
                        off,
                        next,
                        branch: None,
                    })
                }
                _ => {
                    let (_, mut next) = decode_modrm_tail(code, cur)?;
                    if matches!(opc2, 0x70..=0x73 | 0xC2 | 0xC4..=0xC6) {
                        next = next.checked_add(1)?;
                    }
                    (next <= code.len()).then_some(DecodedStep {
                        off,
                        next,
                        branch: None,
                    })
                }
            }
        }
        0x50..=0x5F | 0x90..=0x9F | 0xC3 | 0xCB | 0xC9 | 0xCC | 0xF4 | 0xF5 | 0xF8..=0xFD => {
            Some(DecodedStep {
                off,
                next: cur,
                branch: None,
            })
        }
        0xC2 | 0xCA => {
            let next = cur + 2;
            (next <= code.len()).then_some(DecodedStep {
                off,
                next,
                branch: None,
            })
        }
        0x04
        | 0x0C
        | 0x14
        | 0x1C
        | 0x24
        | 0x2C
        | 0x34
        | 0x3C
        | 0x6A
        | 0xA8
        | 0xB0..=0xB7
        | 0xCD => {
            let next = cur + 1;
            (next <= code.len()).then_some(DecodedStep {
                off,
                next,
                branch: None,
            })
        }
        0x05 | 0x0D | 0x15 | 0x1D | 0x25 | 0x2D | 0x35 | 0x3D | 0x68 | 0xA9 => {
            let next = cur + imm_word;
            (next <= code.len()).then_some(DecodedStep {
                off,
                next,
                branch: None,
            })
        }
        0xB8..=0xBF => {
            let imm_sz = if rex_w { 8 } else { imm_word };
            let next = cur + imm_sz;
            (next <= code.len()).then_some(DecodedStep {
                off,
                next,
                branch: None,
            })
        }
        0x80 | 0x82 | 0x83 | 0xC0 | 0xC1 | 0xC6 | 0x6B => {
            let (_, next) = decode_modrm_tail(code, cur)?;
            let next = next + 1;
            (next <= code.len()).then_some(DecodedStep {
                off,
                next,
                branch: None,
            })
        }
        0x81 | 0xC7 | 0x69 => {
            let (_, next) = decode_modrm_tail(code, cur)?;
            let next = next + imm_word;
            (next <= code.len()).then_some(DecodedStep {
                off,
                next,
                branch: None,
            })
        }
        0xF6 => {
            let (reg, next) = decode_modrm_tail(code, cur)?;
            let next = next + usize::from(reg <= 1);
            (next <= code.len()).then_some(DecodedStep {
                off,
                next,
                branch: None,
            })
        }
        0xF7 => {
            let (reg, next) = decode_modrm_tail(code, cur)?;
            let next = next + if reg <= 1 { imm_word } else { 0 };
            (next <= code.len()).then_some(DecodedStep {
                off,
                next,
                branch: None,
            })
        }
        _ => {
            let (_, next) = decode_modrm_tail(code, cur)?;
            Some(DecodedStep {
                off,
                next,
                branch: None,
            })
        }
    }
}

/// Counts conditional jumps (`0x70..=0x7F` / `0x0F 0x80..=0x8F`) strictly inside
/// innermost backward-branch loop bodies, returning the maximum across all innermost loops.
///
/// Bottom-tested loops (`Cond` back-edge at `back_off`) subtract `0` (the back-edge itself is the
/// loop-exit check). Top-tested loops (`Uncond` back-edge at `back_off`) exclude at most `1`
/// loop-exit `Cond` jumping strictly past `back_off`.
///
/// Decodes true x86-64 instruction boundaries so immediates or displacements containing
/// `0x70..=0x7F` are never misclassified as branches.
#[must_use]
pub fn count_inner_loop_cond_branches(code: &[u8]) -> u32 {
    let mut steps = Vec::new();
    let mut pc = 0usize;
    while pc < code.len() {
        let Some(step) = decode_one_insn(code, pc) else {
            break;
        };
        if step.next <= pc {
            break;
        }
        pc = step.next;
        steps.push(step);
    }

    let mut loops: Vec<(usize, usize, bool)> = Vec::new();
    for s in &steps {
        let Some(bk) = s.branch else {
            continue;
        };
        let (target, is_cond_back) = match bk {
            BranchKind::Cond(t) => (t, true),
            BranchKind::Uncond(t) => (t, false),
        };
        if target < 0 {
            continue;
        }
        let target_u = target as usize;
        if target_u <= s.off {
            loops.push((target_u, s.off, is_cond_back));
        }
    }

    let mut max_cond = 0u32;
    for &(loop_start, back_off, back_is_cond) in &loops {
        let has_nested = loops
            .iter()
            .any(|&(s, e, _)| loop_start <= s && e <= back_off && (s, e) != (loop_start, back_off));
        if has_nested {
            continue;
        }

        let mut total_cond = 0u32;
        let mut excluded_exit = false;
        for s in &steps {
            if s.off < loop_start || s.off >= back_off {
                continue;
            }
            let Some(BranchKind::Cond(target)) = s.branch else {
                continue;
            };
            if !back_is_cond && target > back_off as isize && !excluded_exit {
                excluded_exit = true;
                continue;
            }
            total_cond += 1;
        }
        if total_cond > max_cond {
            max_cond = total_cond;
        }
    }
    max_cond
}

/// Returns `true` iff `code` contains at least one decoded VEX (`0xC4`/`0xC5`) compute
/// instruction (excluding `vzeroupper` opcode `0x77`).
#[must_use]
pub(crate) fn has_vex_compute_insn(code: &[u8]) -> bool {
    let mut pc = 0usize;
    while pc < code.len() {
        let Some(step) = decode_one_insn(code, pc) else {
            break;
        };
        let b0 = code[step.off];
        if b0 == 0xC5 && code.get(step.off + 2).copied() != Some(0x77) {
            return true;
        }
        if b0 == 0xC4 && code.get(step.off + 3).copied() != Some(0x77) {
            return true;
        }
        if step.next <= pc {
            break;
        }
        pc = step.next;
    }
    false
}
