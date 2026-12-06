#![forbid(unsafe_code)]

use std::path::Path;

pub fn workspace_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}
