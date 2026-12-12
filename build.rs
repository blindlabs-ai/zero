#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::Path;

fn main() {
    let out_dir = env::var_os("OUT_DIR").expect("OUT_DIR must be set");
    let out_dir = Path::new(&out_dir);
    let specs = [
        ("src/tv/fuzz_rvsdg/gen.rs", "tv_fuzz_gen.rs"),
        ("src/tv/fuzz_rvsdg/runner.rs", "tv_fuzz_runner.rs"),
        ("src/tv/x86_decode/vex.rs", "tv_x86_vex.rs"),
    ];
    for (src_rel, out_name) in specs {
        println!("cargo:rerun-if-changed={src_rel}");
        let raw =
            fs::read_to_string(src_rel).unwrap_or_else(|e| panic!("failed to read {src_rel}: {e}"));
        let rewritten: String = raw
            .split_inclusive('\n')
            .map(|line| {
                if let Some(rest) = line.strip_prefix("//!") {
                    format!("//{rest}")
                } else {
                    line.to_owned()
                }
            })
            .collect();
        fs::write(out_dir.join(out_name), rewritten)
            .unwrap_or_else(|e| panic!("failed to write {out_name}: {e}"));
    }
}
