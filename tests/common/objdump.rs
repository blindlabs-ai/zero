#![forbid(unsafe_code)]

use std::fs;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static OBJ_SEQ: AtomicUsize = AtomicUsize::new(0);

pub fn objdump_elf(tag: &str, elf_bytes: &[u8], intel: bool) -> String {
    let id = OBJ_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("zero_obj_{tag}_{}_{id}.o", std::process::id()));
    fs::write(&path, elf_bytes).expect("write obj");
    let mut cmd = Command::new("objdump");
    cmd.arg("-d");
    if intel {
        cmd.args(["-M", "intel"]);
    }
    let out = cmd.arg(&path).output().expect("objdump");
    let _ = fs::remove_file(&path);
    assert!(out.status.success(), "objdump failed on {tag}");
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(!text.contains("(bad)"), "objdump (bad) on {tag}:\n{text}");
    text
}
