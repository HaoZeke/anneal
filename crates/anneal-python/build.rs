//! Links Clang's runtime archive into the extension on macOS x86_64.
//!
//! The rgpot kernels choose their code path with `__builtin_cpu_supports`.
//! Clang turns that into a read of `__cpu_model`, which its archive
//! `libclang_rt.osx.a` defines. rustc links with `-nodefaultlibs`, so the
//! archive has to be named here. `-undefined dynamic_lookup` does not
//! replace it: the read is relative to the instruction pointer and needs
//! the address when the extension is linked.

use std::path::Path;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let target = |key| std::env::var(key).unwrap_or_default();
    if target("CARGO_CFG_TARGET_OS") != "macos" || target("CARGO_CFG_TARGET_ARCH") != "x86_64" {
        return;
    }
    let printed = Command::new("cc")
        .arg("-print-resource-dir")
        .output()
        .expect("cc prints its resource directory");
    let directory = String::from_utf8(printed.stdout).expect("the directory is UTF-8");
    let archive = Path::new(directory.trim()).join("lib/darwin/libclang_rt.osx.a");
    assert!(
        printed.status.success() && archive.is_file(),
        "cc has no runtime archive at {}",
        archive.display()
    );
    println!("cargo:rustc-link-arg-cdylib={}", archive.display());
}
