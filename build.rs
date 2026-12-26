fn main() {
    // The `vesin-nl` feature compiles vesin's own cell-list sources rather
    // than reimplementing them. VESIN_SRC points at a checkout of
    // https://github.com/Luthaf/vesin.
    if std::env::var("CARGO_FEATURE_VESIN_NL").is_ok() {
        let src = std::env::var("VESIN_SRC")
            .expect("feature `vesin-nl` requires VESIN_SRC pointing at a vesin checkout");
        let base = format!("{src}/vesin");
        let mut build = cc::Build::new();
        build
            .cpp(true)
            .std("c++17")
            .include(format!("{base}/include"))
            .include(format!("{base}/src"))
            .define("VESIN_STATIC", None);
        for f in [
            "vesin.cpp",
            "cpu_cell_list.cpp",
            "verlet.cpp",
            "shared_libraries.cpp",
            "threadpool.cpp",
            "vesin_cuda_stub.cpp",
        ] {
            build.file(format!("{base}/src/{f}"));
        }
        build.compile("vesin");
        println!("cargo:rerun-if-env-changed=VESIN_SRC");
    }
    println!("cargo:rerun-if-changed=cbindgen.toml");
    println!("cargo:rerun-if-changed=include/");

    // The `ira` feature links the IRA Fortran library. Its location is a build
    // input rather than a guess: a wrong default here fails at link time with a
    // message about a symbol rather than about a missing library.
    // The `lammps` feature links the LAMMPS C library for in-process MD
    // segments. Same discipline as `ira`: the location is a build input.
    if std::env::var("CARGO_FEATURE_LAMMPS").is_ok() {
        let dir = std::env::var("LAMMPS_LIB_DIR")
            .expect("feature `lammps` requires LAMMPS_LIB_DIR pointing at liblammps");
        println!("cargo:rustc-link-search=native={dir}");
        println!("cargo:rustc-link-lib=dylib=lammps");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
        println!("cargo:rerun-if-env-changed=LAMMPS_LIB_DIR");
    }
    if std::env::var("CARGO_FEATURE_IRA").is_ok() {
        let dir = std::env::var("IRA_LIB_DIR")
            .expect("feature `ira` requires IRA_LIB_DIR pointing at libira");
        println!("cargo:rustc-link-search=native={dir}");
        println!("cargo:rustc-link-lib=dylib=ira");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
        println!("cargo:rerun-if-env-changed=IRA_LIB_DIR");
    }

    // The `gpr` feature links gpr_optim's C API, which carries the
    // gradient-enhanced Gaussian process. Same rule as IRA: the location is a
    // build input, and the rpath is emitted so a linked binary runs without the
    // caller having to set LD_LIBRARY_PATH by hand.
    if std::env::var("CARGO_FEATURE_GPR").is_ok() {
        let dir = std::env::var("GPR_OPTIM_LIB_DIR").unwrap_or_default();
        if dir.is_empty() {
            panic!(
                "feature `gpr` requires GPR_OPTIM_LIB_DIR pointing at the directory that contains libgpr_optim. The variable is unset, so the build stops before the linker is asked for that library."
            );
        }
        let present = std::fs::read_dir(&dir)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .any(|entry| {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                name.starts_with("libgpr_optim") || name.starts_with("gpr_optim")
            });
        if !present {
            panic!(
                "feature `gpr` requires GPR_OPTIM_LIB_DIR={dir} to contain libgpr_optim. That file is not there, so the build stops before the linker is asked for it."
            );
        }
        println!("cargo:rustc-link-search=native={dir}");
        println!("cargo:rustc-link-lib=dylib=gpr_optim");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
        println!("cargo:rerun-if-env-changed=GPR_OPTIM_LIB_DIR");
    }

    // `pyo3` is built with `extension-module` (directly, and again through
    // `eindir-core/py-objective`), so it does not link libpython. A test
    // binary is not loaded by a Python interpreter. On macOS, `-undefined
    // dynamic_lookup` lets that binary link, then dyld fails at process
    // start with `_PyBaseObject_Type` missing in the flat namespace.
    // On Linux, GNU ld will not resolve those symbols through `liblammps`.
    // Link the interpreter that `cargo test` will run against. Maturin sets
    // `PYO3_BUILD_EXTENSION_MODULE` and passes the lookup flag itself; linking
    // libpython there would pin the extension to the build interpreter.
    link_libpython_for_test_binaries();
    // The cdylib asks for the lookup flag on its own.
    link_python_cdylib_lookup();
    link_shipped_nng();
    emit_rust_api_sample();
}

/// Compile the nng sources shipped in this crate.
///
/// `nng` is an optional path dependency.
/// `cargo package` rewrites that path to the registry.
/// The registry nng-sys still asks the linker for nng.
/// Feature unification can switch that crate back to its own objects.
/// The `whole-archive` link pulls this static archive in first.
fn link_shipped_nng() {
    // bank-rpc and history-nng are the features that turn nng on.
    #[cfg(any(feature = "bank-rpc", feature = "history-nng"))]
    {
        link_shipped_nng_sources();
    }
}

#[cfg(any(feature = "bank-rpc", feature = "history-nng"))]
fn link_shipped_nng_sources() {
    let manifest = std::path::PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let src = manifest.join("third_party/nng");
    println!("cargo:rerun-if-changed={}", src.display());
    // The cmake crate selects the target compiler.
    // It passes the target flags through, including a cross compile.
    // The cmake build writes a static archive.
    // rustc asks for a shared nng when build-nng is off.
    // The linker accepts this static archive for that request.
    // That holds on ELF and on ld64.
    // It also holds on MSVC.
    // A shared library would record a build-directory install name.
    // macOS records that name, and Windows records a DLL import.
    println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");
    let mut nng = cmake::Config::new(&src);
    nng.define("BUILD_SHARED_LIBS", "OFF")
        .define("CMAKE_POSITION_INDEPENDENT_CODE", "ON")
        .define("NNG_TESTS", "OFF")
        .define("NNG_TOOLS", "OFF")
        .define("NNG_ENABLE_TLS", "OFF")
        .define("NNG_ENABLE_STATS", "OFF");
    // cmake omits the deployment target on the nng objects.
    // The cache entry matches those objects to the link.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos")
        && let Ok(deploy) = std::env::var("MACOSX_DEPLOYMENT_TARGET")
        && !deploy.is_empty()
    {
        nng.define("CMAKE_OSX_DEPLOYMENT_TARGET", &deploy);
    }
    let dst = nng.pic(true).build();
    let mut found = false;
    for dir in ["lib", "lib64"] {
        let lib = dst.join(dir);
        println!("cargo:rustc-link-search=native={}", lib.display());
        if lib.join("libnng.a").is_file() || lib.join("nng.lib").is_file() {
            found = true;
        }
    }
    if !found {
        panic!(
            "cmake install did not write libnng.a or nng.lib under {}",
            dst.display()
        );
    }
    // nng's CMake links ws2_32, mswsock and advapi32 into its library.
    // The list is third_party/nng/src/platform/windows/CMakeLists.txt.
    // Rust std supplies ws2_32.
    // The IPC listener also imports advapi32.
    // rustc-link-lib is placed before later rlibs.
    // GNU ld reads its inputs from left to right.
    // A library satisfies objects that the linker has already read.
    // The MinGW rustc-link-arg repeat lands after liblmdb_master_sys.
    let target_os = std::env::var("CARGO_CFG_TARGET_OS");
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV");
    if target_os.as_deref() == Ok("windows") {
        for lib in ["ws2_32", "mswsock", "advapi32"] {
            println!("cargo:rustc-link-lib=dylib={lib}");
        }
        if target_env.as_deref() == Ok("gnu") {
            for lib in ["ws2_32", "mswsock", "advapi32"] {
                println!("cargo:rustc-link-arg=-l{lib}");
            }
        }
    }
}

fn link_python_cdylib_lookup() {
    println!("cargo:rerun-if-env-changed=PYO3_BUILD_EXTENSION_MODULE");
    if std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default() != "macos" {
        return;
    }
    if std::env::var("CARGO_FEATURE_PYTHON").is_err() {
        return;
    }
    // Maturin sets this and passes the lookup flag itself.
    if std::env::var_os("PYO3_BUILD_EXTENSION_MODULE").is_some() {
        return;
    }
    // rustc hands each of these to cc as one ld64 argument.
    // The test harness keeps its libpython link.
    println!("cargo:rustc-cdylib-link-arg=-undefined");
    println!("cargo:rustc-cdylib-link-arg=dynamic_lookup");
}

fn link_libpython_for_test_binaries() {
    println!("cargo:rerun-if-env-changed=PYO3_BUILD_EXTENSION_MODULE");
    println!("cargo:rerun-if-env-changed=PYO3_PYTHON");
    // `python3` is taken from PATH when PYO3_PYTHON is unset.
    println!("cargo:rerun-if-env-changed=PATH");
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if os != "macos" && os != "linux" {
        return;
    }
    if std::env::var("CARGO_FEATURE_PYTHON").is_err() {
        return;
    }
    if std::env::var_os("PYO3_BUILD_EXTENSION_MODULE").is_some() {
        return;
    }

    let python = python_interpreter();
    let script = r#"
import sysconfig
libdir = sysconfig.get_config_var("LIBDIR") or ""
libpl = sysconfig.get_config_var("LIBPL") or ""
ldversion = sysconfig.get_config_var("LDVERSION") or ""
instsoname = sysconfig.get_config_var("INSTSONAME") or ""
framework = sysconfig.get_config_var("PYTHONFRAMEWORKPREFIX") or ""
shared = sysconfig.get_config_var("Py_ENABLE_SHARED")
pyframework = sysconfig.get_config_var("PYTHONFRAMEWORK")

def on(value):
    return value not in (None, 0, "0", "")

print(libdir)
print(libpl)
print(ldversion)
print(instsoname)
print(framework)
print("1" if on(shared) or on(pyframework) else "0")
"#;
    let output = std::process::Command::new(&python)
        .arg("-c")
        .arg(script)
        .output()
        .unwrap_or_else(|err| {
            panic!(
                "feature `python` requires `{python}` on PATH so the test binaries can link libpython: {err}"
            )
        });
    if !output.status.success() {
        panic!(
            "feature `python` could not read LIBDIR from `{python}`: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    let text = String::from_utf8(output.stdout).expect("python sysconfig stdout is utf-8");
    let mut lines = text.lines();
    let libdir = lines.next().unwrap_or("");
    let libpl = lines.next().unwrap_or("");
    let ldversion = lines.next().unwrap_or("");
    let instsoname = lines.next().unwrap_or("");
    let framework = lines.next().unwrap_or("");
    let shared = lines.next().unwrap_or("0") == "1";
    if libdir.is_empty() || ldversion.is_empty() {
        panic!("feature `python` needs LIBDIR and LDVERSION from `{python}`");
    }
    // `rustc-link-search` and `rustc-link-lib` apply to the cdylib as well
    // as to tests. Pass `-L` and `-l` only to test, bench, and example
    // binaries. `cargo test` builds examples with `test = true`, and those
    // link this crate without `cfg(test)`.
    let mut flags = Vec::new();
    flags.push(format!("-L{libdir}"));
    // The unversioned shared object can live in LIBPL while LIBDIR has only
    // the versioned soname. Search that directory when it names somewhere else.
    if !libpl.is_empty() && libpl != libdir {
        flags.push(format!("-L{libpl}"));
    }
    let lib_name = format!("python{ldversion}");
    if shared && os == "linux" {
        // GNU ld drops a `-l` that appears before the crates that use it
        // when `--as-needed` is on. Keep this library after those crates.
        // -lname needs libname.so. When that file is absent, name the
        // installed soname instead.
        let unversioned = format!("lib{lib_name}.so");
        let link_arg = if config_dir_has(&unversioned, libdir, libpl) {
            format!("-l{lib_name}")
        } else if config_dir_has(instsoname, libdir, libpl) {
            format!("-l:{instsoname}")
        } else {
            format!("-l{lib_name}")
        };
        flags.push("-Wl,--no-as-needed".to_string());
        flags.push(link_arg);
        flags.push("-Wl,--as-needed".to_string());
    } else if shared {
        flags.push(format!("-l{lib_name}"));
    } else {
        // `-l:libpythonX.Y.a` is rejected by ld64. The archive path that
        // was found is accepted by that linker and by GNU ld.
        let archive = format!("lib{lib_name}.a");
        if let Some(path) = config_dir_file(&archive, libdir, libpl) {
            flags.push(path.display().to_string());
        } else {
            flags.push(format!("-l{lib_name}"));
        }
    }
    // python-build-standalone, which GitHub's setup-python installs, records
    // `@rpath/libpythonX.Y.dylib`. The test binary is not next to that
    // library, so the rpath has to name LIBDIR.
    flags.push(format!("-Wl,-rpath,{libdir}"));
    if !framework.is_empty() {
        flags.push(format!("-Wl,-rpath,{framework}"));
    }
    for flag in &flags {
        println!("cargo:rustc-link-arg-tests={flag}");
        println!("cargo:rustc-link-arg-benches={flag}");
        println!("cargo:rustc-link-arg-examples={flag}");
    }
}

fn config_dir_file(name: &str, libdir: &str, libpl: &str) -> Option<std::path::PathBuf> {
    if name.is_empty() {
        return None;
    }
    for dir in [libdir, libpl] {
        if dir.is_empty() {
            continue;
        }
        let path = std::path::Path::new(dir).join(name);
        if path.is_file() {
            return Some(path);
        }
    }
    None
}

fn config_dir_has(name: &str, libdir: &str, libpl: &str) -> bool {
    config_dir_file(name, libdir, libpl).is_some()
}

fn python_interpreter() -> String {
    if let Ok(python) = std::env::var("PYO3_PYTHON")
        && !python.is_empty()
    {
        return python;
    }
    for candidate in ["python3", "python"] {
        let found = std::process::Command::new(candidate)
            .arg("-c")
            .arg("import sys")
            .output()
            .map(|output| output.status.success())
            .unwrap_or(false);
        if found {
            return candidate.to_string();
        }
    }
    panic!(
        "feature `python` requires PYO3_PYTHON, python3, or python on PATH so the test binaries can link libpython"
    );
}

/// The crate-root sample on the Rust API page is the test body.
///
/// The published crate omits that page. An unpacked crate has
/// `Cargo.toml.orig` and no sample to compile.
fn emit_rust_api_sample() {
    println!("cargo:rerun-if-changed=docs/orgmode/reference/rust-api.org");
    let manifest =
        std::path::PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = std::path::PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let dest = out_dir.join("rust_api_snippet.rs");
    let org = manifest.join("docs/orgmode/reference/rust-api.org");
    let snippet = if org.is_file() {
        let text = std::fs::read_to_string(&org)
            .unwrap_or_else(|err| panic!("failed to read {}: {err}", org.display()));
        let body = rust_api_sample(&text)
            .unwrap_or_else(|err| panic!("docs/orgmode/reference/rust-api.org: {err}"));
        format!("#[test]\nfn rust_api_crate_root_helpers_match_docs() {{\n{body}}}\n")
    } else if manifest.join("Cargo.toml.orig").is_file() {
        "#[test]\nfn rust_api_crate_root_helpers_match_docs() {}\n".to_string()
    } else {
        panic!(
            "missing {} and this checkout is not an unpacked crate",
            org.display()
        );
    };
    std::fs::write(&dest, snippet)
        .unwrap_or_else(|err| panic!("failed to write {}: {err}", dest.display()));
    println!(
        "cargo:rustc-env=ANNEAL_RUST_API_SNIPPET_DIR={}",
        out_dir.display()
    );
}

fn is_rust_src_begin(line: &str) -> bool {
    let lower = line.trim().to_ascii_lowercase();
    let Some(rest) = lower.strip_prefix("#+begin_src") else {
        return false;
    };
    rest.split_whitespace().next() == Some("rust")
}

fn is_src_end(line: &str) -> bool {
    let lower = line.trim().to_ascii_lowercase();
    lower == "#+end_src" || lower.starts_with("#+end_src ")
}

fn rust_api_sample(text: &str) -> Result<String, String> {
    let lines: Vec<&str> = text.lines().collect();
    let mut blocks = Vec::new();
    let mut index = 0;
    while index < lines.len() {
        if is_rust_src_begin(lines[index]) {
            let start = index + 1;
            index += 1;
            while index < lines.len() && !is_src_end(lines[index]) {
                index += 1;
            }
            if index >= lines.len() {
                return Err("unclosed rust source block".to_string());
            }
            let body = lines[start..index].join("\n");
            if body.trim().is_empty() {
                return Err("empty rust source block".to_string());
            }
            blocks.push(body);
        }
        index += 1;
    }
    match blocks.len() {
        1 => Ok(format!("{}\n", blocks.pop().expect("one block"))),
        0 => Err("no rust source block".to_string()),
        count => Err(format!("{count} rust source blocks")),
    }
}
