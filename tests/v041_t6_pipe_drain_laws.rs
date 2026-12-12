use std::fs;
use std::time::{Duration, Instant};

use zero::asm::{EM_X86_64, ElfSymbol, elf64_exec_data_vaddr, emit_elf64_executable};
use zero::cli::{run_elf_exec_atomic, run_elf_exec_with_timeout};

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn gen_splitmix_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let word = splitmix64(&mut state).to_le_bytes();
        let take = (len - out.len()).min(8);
        out.extend_from_slice(&word[..take]);
    }
    out
}

fn gen_splitmix_ascii(len: usize, seed: u64) -> Vec<u8> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let w = splitmix64(&mut state);
        for shift in (0..64).step_by(4) {
            if out.len() == len {
                break;
            }
            if out.len() % 64 == 63 {
                out.push(b'\n');
            } else {
                out.push(HEX[((w >> shift) & 0xF) as usize]);
            }
        }
    }
    out
}

fn fnv1a_checksum(bytes: &[u8]) -> u64 {
    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    hash
}

fn patch_rel32(code: &mut [u8], imm_pos: usize, target: usize) {
    let rel = (target as isize) - ((imm_pos + 4) as isize);
    let disp = i32::try_from(rel).expect("rel32 out of range");
    code[imm_pos..imm_pos + 4].copy_from_slice(&disp.to_le_bytes());
}

fn emit_rel32_stub(code: &mut Vec<u8>, opcode: &[u8]) -> usize {
    code.extend_from_slice(opcode);
    let pos = code.len();
    code.extend_from_slice(&0i32.to_le_bytes());
    pos
}

/// Emits x86_64 machine code that interleaves 16 KiB `sys_write` turns between
/// `stderr` (fd 2) and `stdout` (fd 1) until both buffers drain, then either
/// enters an infinite `jmp $` loop (`hang = true`) or calls `sys_exit(exit_code)`.
fn emit_pipe_writer_x86_64(
    data_vaddr: u64,
    out_len: u64,
    err_len: u64,
    exit_code: u32,
    hang: bool,
) -> Vec<u8> {
    let mut c = Vec::with_capacity(256);
    c.extend_from_slice(&[0x49, 0xBC]); // mov r12, out_ptr
    c.extend_from_slice(&data_vaddr.to_le_bytes());
    c.extend_from_slice(&[0x49, 0xBD]); // mov r13, out_rem
    c.extend_from_slice(&out_len.to_le_bytes());
    c.extend_from_slice(&[0x49, 0xBE]); // mov r14, err_ptr
    c.extend_from_slice(&(data_vaddr + out_len).to_le_bytes());
    c.extend_from_slice(&[0x49, 0xBF]); // mov r15, err_rem
    c.extend_from_slice(&err_len.to_le_bytes());
    c.push(0xBB); // mov ebx, 16384
    c.extend_from_slice(&16_384u32.to_le_bytes());

    let loop_top = c.len();
    c.extend_from_slice(&[0x4D, 0x85, 0xED]); // test r13, r13
    let jnz_try_err = emit_rel32_stub(&mut c, &[0x0F, 0x85]);
    c.extend_from_slice(&[0x4D, 0x85, 0xFF]); // test r15, r15
    let jz_done = emit_rel32_stub(&mut c, &[0x0F, 0x84]);

    let try_err = c.len();
    c.extend_from_slice(&[0x4D, 0x85, 0xFF]); // test r15, r15
    let jz_try_out = emit_rel32_stub(&mut c, &[0x0F, 0x84]);
    c.extend_from_slice(&[0x4C, 0x89, 0xFA]); // mov rdx, r15
    c.extend_from_slice(&[0x48, 0x39, 0xDA]); // cmp rdx, rbx
    let jbe_err_ok = emit_rel32_stub(&mut c, &[0x0F, 0x86]);
    c.extend_from_slice(&[0x48, 0x89, 0xDA]); // mov rdx, rbx
    let err_len_ok = c.len();
    c.extend_from_slice(&[0xBF, 0x02, 0x00, 0x00, 0x00]); // mov edi, 2 (stderr)
    c.extend_from_slice(&[0x4C, 0x89, 0xF6]); // mov rsi, r14
    c.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]); // mov eax, 1 (sys_write)
    c.extend_from_slice(&[0x0F, 0x05]); // syscall
    c.extend_from_slice(&[0x48, 0x85, 0xC0]); // test rax, rax
    let jg_err_ok = emit_rel32_stub(&mut c, &[0x0F, 0x8F]);
    c.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFC]); // cmp rax, -4 (EINTR)
    let je_err_retry = emit_rel32_stub(&mut c, &[0x0F, 0x84]);
    c.extend_from_slice(&[0x45, 0x31, 0xFF]); // xor r15d, r15d
    let jmp_try_out = emit_rel32_stub(&mut c, &[0xE9]);
    let err_wrote_ok = c.len();
    c.extend_from_slice(&[0x49, 0x01, 0xC6]); // add r14, rax
    c.extend_from_slice(&[0x49, 0x29, 0xC7]); // sub r15, rax

    let try_out = c.len();
    c.extend_from_slice(&[0x4D, 0x85, 0xED]); // test r13, r13
    let jz_loop_top = emit_rel32_stub(&mut c, &[0x0F, 0x84]);
    c.extend_from_slice(&[0x4C, 0x89, 0xEA]); // mov rdx, r13
    c.extend_from_slice(&[0x48, 0x39, 0xDA]); // cmp rdx, rbx
    let jbe_out_ok = emit_rel32_stub(&mut c, &[0x0F, 0x86]);
    c.extend_from_slice(&[0x48, 0x89, 0xDA]); // mov rdx, rbx
    let out_len_ok = c.len();
    c.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]); // mov edi, 1 (stdout)
    c.extend_from_slice(&[0x4C, 0x89, 0xE6]); // mov rsi, r12
    c.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]); // mov eax, 1 (sys_write)
    c.extend_from_slice(&[0x0F, 0x05]); // syscall
    c.extend_from_slice(&[0x48, 0x85, 0xC0]); // test rax, rax
    let jg_out_ok = emit_rel32_stub(&mut c, &[0x0F, 0x8F]);
    c.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFC]); // cmp rax, -4 (EINTR)
    let je_out_retry = emit_rel32_stub(&mut c, &[0x0F, 0x84]);
    c.extend_from_slice(&[0x45, 0x31, 0xED]); // xor r13d, r13d
    let jmp_loop_fail = emit_rel32_stub(&mut c, &[0xE9]);
    let out_wrote_ok = c.len();
    c.extend_from_slice(&[0x49, 0x01, 0xC4]); // add r12, rax
    c.extend_from_slice(&[0x49, 0x29, 0xC5]); // sub r13, rax
    let jmp_loop_end = emit_rel32_stub(&mut c, &[0xE9]);

    let done = c.len();
    if hang {
        c.extend_from_slice(&[0xEB, 0xFE]); // jmp $
    } else {
        c.push(0xBF); // mov edi, exit_code
        c.extend_from_slice(&exit_code.to_le_bytes());
        c.extend_from_slice(&[0xB8, 0x3C, 0x00, 0x00, 0x00]); // mov eax, 60 (sys_exit)
        c.extend_from_slice(&[0x0F, 0x05]); // syscall
    }

    patch_rel32(&mut c, jnz_try_err, try_err);
    patch_rel32(&mut c, jz_done, done);
    patch_rel32(&mut c, jz_try_out, try_out);
    patch_rel32(&mut c, jbe_err_ok, err_len_ok);
    patch_rel32(&mut c, jg_err_ok, err_wrote_ok);
    patch_rel32(&mut c, je_err_retry, try_out);
    patch_rel32(&mut c, jmp_try_out, try_out);
    patch_rel32(&mut c, jz_loop_top, loop_top);
    patch_rel32(&mut c, jbe_out_ok, out_len_ok);
    patch_rel32(&mut c, jg_out_ok, out_wrote_ok);
    patch_rel32(&mut c, je_out_retry, loop_top);
    patch_rel32(&mut c, jmp_loop_fail, loop_top);
    patch_rel32(&mut c, jmp_loop_end, loop_top);
    c
}

fn build_pipe_test_elf(out_bytes: &[u8], err_bytes: &[u8], exit_code: u32, hang: bool) -> Vec<u8> {
    let probe = emit_pipe_writer_x86_64(
        0,
        out_bytes.len() as u64,
        err_bytes.len() as u64,
        exit_code,
        hang,
    );
    let data_vaddr = elf64_exec_data_vaddr(probe.len());
    let text = emit_pipe_writer_x86_64(
        data_vaddr,
        out_bytes.len() as u64,
        err_bytes.len() as u64,
        exit_code,
        hang,
    );
    assert_eq!(text.len(), probe.len());

    let mut data = Vec::with_capacity(out_bytes.len() + err_bytes.len());
    data.extend_from_slice(out_bytes);
    data.extend_from_slice(err_bytes);

    let sym = ElfSymbol {
        name: "_start".to_owned(),
        offset: 0,
        size: text.len() as u64,
    };
    emit_elf64_executable(EM_X86_64, &text, 0, &data, 0, &[sym]).expect("emit test ET_EXEC")
}

fn count_leaked_tmp_files(tag: &str) -> usize {
    let prefix = format!("zero_cli_{tag}_{}_", std::process::id());
    let Ok(entries) = fs::read_dir(std::env::temp_dir()) else {
        return 0;
    };
    entries
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().starts_with(&prefix))
        .count()
}

fn count_zombie_children_of_self() -> usize {
    let my_ppid = std::process::id().to_string();
    let Ok(entries) = fs::read_dir("/proc") else {
        return 0;
    };
    let mut zombies = 0usize;
    for entry in entries.filter_map(Result::ok) {
        let name = entry.file_name();
        let pid_str = name.to_string_lossy();
        if !pid_str.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(status) = fs::read_to_string(entry.path().join("status")) else {
            continue;
        };
        let mut is_child = false;
        let mut is_zombie = false;
        for line in status.lines() {
            if let Some(val) = line.strip_prefix("PPid:") {
                if val.trim() == my_ppid {
                    is_child = true;
                }
            } else if let Some(val) = line.strip_prefix("State:")
                && val.trim_start().starts_with('Z')
            {
                is_zombie = true;
            }
        }
        if is_child && is_zombie {
            zombies += 1;
        }
    }
    zombies
}

#[test]
fn law_t6_concurrent_large_stdout_stderr_drain_counterfactual() {
    let out_len = 270_336usize; // > 256 KiB (262_144 B)
    let err_len = 147_456usize; // > 128 KiB (131_072 B)
    let out1 = gen_splitmix_bytes(out_len, 0xA11C_E001_55AA_1234);
    let err1 = gen_splitmix_bytes(err_len, 0xB22D_F002_9977_5678);
    let out2 = gen_splitmix_bytes(out_len, 0xC33E_0003_DEAD_BEEF);
    let err2 = gen_splitmix_bytes(err_len, 0xD44F_1004_CAFE_BABE);

    let elf1 = build_pipe_test_elf(&out1, &err1, 0, false);
    let elf2 = build_pipe_test_elf(&out2, &err2, 0, false);

    let tag1 = "t6_law1_s1";
    let tag2 = "t6_law1_s2";

    let t1 = Instant::now();
    let (got1, exec_dur1) = run_elf_exec_atomic(tag1, &elf1).expect("run s1 >256KiB/>128KiB");
    let wall1 = t1.elapsed();

    let t2 = Instant::now();
    let (got2, exec_dur2) = run_elf_exec_atomic(tag2, &elf2).expect("run s2 >256KiB/>128KiB");
    let wall2 = t2.elapsed();

    assert!(
        wall1 < Duration::from_secs(2) && exec_dur1 < Duration::from_secs(2),
        "s1 took too long: wall={wall1:?} exec={exec_dur1:?}"
    );
    assert!(
        wall2 < Duration::from_secs(2) && exec_dur2 < Duration::from_secs(2),
        "s2 took too long: wall={wall2:?} exec={exec_dur2:?}"
    );
    assert_eq!(got1.len(), out_len);
    assert_eq!(got2.len(), out_len);
    assert_eq!(got1, out1, "s1 stdout byte conservation violated");
    assert_eq!(got2, out2, "s2 stdout byte conservation violated");
    assert_eq!(fnv1a_checksum(&got1), fnv1a_checksum(&out1));
    assert_eq!(fnv1a_checksum(&got2), fnv1a_checksum(&out2));
    assert_ne!(
        fnv1a_checksum(&got1),
        fnv1a_checksum(&got2),
        "counterfactual s1 != s2 checksum parity failed"
    );
    assert_eq!(count_leaked_tmp_files(tag1), 0);
    assert_eq!(count_leaked_tmp_files(tag2), 0);
}

#[test]
fn law_t6_timeout_reaps_zombie_and_cleans_atomic_tmp_file() {
    let out1 = gen_splitmix_bytes(70_000, 0x1111_2222_3333_4444);
    let err1 = gen_splitmix_bytes(70_000, 0x5555_6666_7777_8888);
    let out2 = gen_splitmix_bytes(70_000, 0x9999_AAAA_BBBB_CCCC);
    let err2 = gen_splitmix_bytes(70_000, 0xDDDD_EEEE_FFFF_0000);
    assert_ne!(out1, out2);

    let elf_hang1 = build_pipe_test_elf(&out1, &err1, 0, true);
    let elf_hang2 = build_pipe_test_elf(&out2, &err2, 0, true);
    let timeout = Duration::from_millis(120);

    for (tag, elf) in [
        ("t6_law2_hang_s1", &elf_hang1),
        ("t6_law2_hang_s2", &elf_hang2),
    ] {
        let t0 = Instant::now();
        let err = run_elf_exec_with_timeout(tag, elf, timeout)
            .expect_err("infinite loop binary must hit timeout");
        let elapsed = t0.elapsed();
        assert_eq!(err, format!("exec_timeout:{tag}"));
        assert!(
            elapsed >= Duration::from_millis(100) && elapsed < Duration::from_secs(2),
            "timeout window violated for {tag}: {elapsed:?}"
        );
        assert_eq!(
            count_leaked_tmp_files(tag),
            0,
            "leaked /tmp binary for {tag} after timeout"
        );
    }

    assert_eq!(
        count_zombie_children_of_self(),
        0,
        "timeout child must be reaped with zero zombies"
    );
}

#[test]
fn law_t6_nonzero_exit_and_payload_conservation_counterfactual() {
    let out_len = 163_840usize; // > 128 KiB
    let err_len = 131_072usize; // 128 KiB (> 64 KiB)
    let out1 = gen_splitmix_bytes(out_len, 0x2468_1357_9BDF_0246);
    let err1 = gen_splitmix_ascii(err_len, 0x1357_2468_ACE0_1357);
    let out2 = gen_splitmix_bytes(out_len, 0xFDB9_7531_ECA8_6420);
    let err2 = gen_splitmix_ascii(err_len, 0xCAFE_BABE_1234_5678);

    let elf1 = build_pipe_test_elf(&out1, &err1, 17, false);
    let elf2 = build_pipe_test_elf(&out2, &err2, 42, false);

    let tag1 = "t6_law3_exit_s1";
    let tag2 = "t6_law3_exit_s2";

    let msg1 = run_elf_exec_atomic(tag1, &elf1).expect_err("exit 17 must return Err");
    let msg2 = run_elf_exec_atomic(tag2, &elf2).expect_err("exit 42 must return Err");

    let expected_err1 = String::from_utf8(err1.clone()).expect("ascii err1");
    let expected_err2 = String::from_utf8(err2.clone()).expect("ascii err2");

    let (head1, cap1) = msg1.split_once(": ").expect("stderr separator in msg1");
    let (head2, cap2) = msg2.split_once(": ").expect("stderr separator in msg2");
    assert!(
        head1.contains("17") || head1.contains("4352"),
        "missing exit code 17 in status header `{head1}`"
    );
    assert!(
        head2.contains("42") || head2.contains("10752"),
        "missing exit code 42 in status header `{head2}`"
    );
    assert_eq!(cap1.len(), err_len, "s1 stderr truncated on non-zero exit");
    assert_eq!(cap2.len(), err_len, "s2 stderr truncated on non-zero exit");
    assert_eq!(cap1, expected_err1, "s1 stderr payload mismatch");
    assert_eq!(cap2, expected_err2, "s2 stderr payload mismatch");
    assert_ne!(
        fnv1a_checksum(cap1.as_bytes()),
        fnv1a_checksum(cap2.as_bytes()),
        "counterfactual s1 != s2 stderr parity failed"
    );
    assert_eq!(count_leaked_tmp_files(tag1), 0);
    assert_eq!(count_leaked_tmp_files(tag2), 0);
}
