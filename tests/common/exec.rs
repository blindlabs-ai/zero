#![forbid(unsafe_code)]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use zero::asm::{EM_X86_64, verify_elf64_executable};

static BIN_SEQ: AtomicUsize = AtomicUsize::new(0);

pub fn run_live_elf_output(tag: &str, elf_bytes: &[u8]) -> Output {
    let summary = verify_elf64_executable(elf_bytes).expect("verify_elf64_executable");
    assert_eq!(summary.machine, EM_X86_64);
    assert!(summary.has_nonexec_gnu_stack);
    assert!(summary.wx_enforced);

    let id = BIN_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp = std::env::temp_dir().join(format!("zero_test_{tag}_{pid}_{id}.tmp"));
    let path = std::env::temp_dir().join(format!("zero_test_{tag}_{pid}_{id}"));
    fs::write(&tmp, elf_bytes).expect("write ELF binary");
    fs::set_permissions(&tmp, fs::Permissions::from_mode(0o755)).expect("chmod +x");
    fs::rename(&tmp, &path).expect("rename ELF binary");
    let out = loop {
        match Command::new(&path).output() {
            Ok(o) => break o,
            Err(e) if e.kind() == std::io::ErrorKind::ExecutableFileBusy => {
                std::thread::yield_now();
            }
            Err(e) => panic!("execute ELF binary `{tag}`: {e:?}"),
        }
    };
    let _ = fs::remove_file(&path);
    out
}

pub fn run_live_elf_exec(tag: &str, elf_bytes: &[u8]) -> Vec<u8> {
    let out = run_live_elf_output(tag, elf_bytes);
    assert!(
        out.status.success(),
        "live binary `{tag}` exited with {:?}, stderr={}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}
