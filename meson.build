# Meson glue for anneal-core.
#
# This script exists so downstream C/C++ projects can consume the
# cargo-built anneal-core staticlib via `dependency('anneal-core')` or by
# vendoring this repository as a meson subproject. The Rust crate itself
# is built through cargo (not meson's native rust target) so all
# transitive crate dependencies (ndarray, thiserror, dlpk, etc.) resolve
# the same way they do in a plain `cargo build`. cbindgen regenerates
# the public C header from the FFI surface in src/ffi.rs.
project(
    'anneal-core',
    ['rust', 'c'],
    version: '0.17.0',
    meson_version: '>=1.8.0',
    default_options: [
        'buildtype=debugoptimized',
        'warning_level=3',
        'c_std=c99',
        'rust_std=2024',
        'b_ndebug=if-release',
    ],
)

# Sanity checks
cc = meson.get_compiler('c')
rc = meson.get_compiler('rust')
if rc.version().version_compare('< 1.89.0')
    error('anneal-core requires Rust 1.89.0')
endif

cbindgen_prog = find_program('cbindgen', version: '>=0.29.0', required: true)

# Auxiliary variables
_mbproot = meson.project_build_root()
_msproot = meson.project_source_root()

# The installed header and the subproject dependency share one build output.
anneal_header_build = custom_target(
    'anneal-header',
    input: [files('cbindgen.toml'), files('src/ffi.rs')],
    output: ['anneal-core.h'],
    command: [
        cbindgen_prog,
        '-q',
        '--config',
        '@INPUT0@',
        '--crate',
        'anneal',
        '--output',
        '@OUTPUT@',
        '--',
        '@INPUT1@',
    ],
    install: true,
    install_dir: get_option('includedir'),
    build_by_default: true,
)

# anneal-core.h includes dlpack/dlpack.h. Ship that header on the same
# include prefix the generated header uses.
install_headers('include/dlpack/dlpack.h', subdir: 'dlpack')
install_headers('include/anneal-version.h', 'include/anneal-core.hpp')

cargo_prog = find_program('cargo', required: true)
objcopy_prog = find_program('objcopy', 'llvm-objcopy', required: host_machine.system() == 'linux')
nm_prog = find_program('nm', 'llvm-nm', required: host_machine.system() == 'linux')
if host_machine.system() == 'windows'
    _cargo_lib_name = 'anneal_core.lib'
else
    _cargo_lib_name = 'libanneal_core.a'
endif
_py = find_program('python3', 'python')
# The C ABI (the capi feature) is the surface a C or C++ consumer links.
# Default features stay off so the archive omits readcon-core and readcon-db.
# The archive also carries the C symbols of eindir-core, which rgmin's own
# archive exports too; a consumer that links both would see them twice, so
# the build localizes every symbol the header does not declare.
anneal_cargo = custom_target(
    'anneal-cargo',
    input: files(
        'Cargo.toml',
        'Cargo.lock',
        'src/lib.rs',
        'src/ffi.rs',
        'scripts/meson_cargo_build.py',
    ),
    output: _cargo_lib_name,
    command: [
        _py, files('scripts/meson_cargo_build.py'),
        '--cargo', cargo_prog.full_path(),
        '--src-root', _msproot,
        '--target-dir', '@PRIVATE_DIR@' / 'cargo-target',
        '--profile', 'release',
        '--locked', 'always',
        # vendor/ holds path dependencies only. Cargo reads net.offline
        # from its own config and CARGO_NET_OFFLINE from the environment.
        '--offline', 'never',
        '--features', 'capi',
        '--no-default-features',
        '--static-name', _cargo_lib_name,
        '--out-static', '@OUTPUT0@',
        '--reproducible-env', 'ANNEAL_REPRODUCIBLE_ARCHIVE',
        '--localize-prefix', 'anneal_',
        '--objcopy', host_machine.system() == 'linux' ? objcopy_prog.full_path() : '',
        '--nm', host_machine.system() == 'linux' ? nm_prog.full_path() : '',
    ],
    console: true,
    install: true,
    install_dir: get_option('libdir'),
    build_by_default: true,
)
_rust_sys_deps = []
if host_machine.system() == 'linux'
    _rust_sys_deps += [
        dependency('threads'),
        cc.find_library('dl', required: true),
        cc.find_library('m', required: true),
    ]
elif host_machine.system() == 'darwin'
    _rust_sys_deps += [dependency('threads')]
elif host_machine.system() == 'windows'
    _rust_sys_deps += [
        cc.find_library('ws2_32', required: true),
        cc.find_library('userenv', required: true),
        cc.find_library('bcrypt', required: true),
        cc.find_library('ntdll', required: true),
    ]
endif

if get_option('with_tests')
    test('cargo-tests', cargo_prog,
        args: ['test', '--manifest-path', _msproot / 'Cargo.toml'],
        timeout: 300,
    )
endif

# Use link_args rather than link_with so that Meson never attempts to
# promote the link to link_whole for installed static library consumers.
# link_whole does not support custom_targets. Passing the archive path
# via link_args sidesteps this entirely while working for both shared
# and static consumers. The custom_target in sources ensures build
# ordering (cargo runs before any consumer links).
anneal_dep = declare_dependency(
    link_args: [anneal_cargo.full_path()],
    sources: [anneal_cargo, anneal_header_build],
    dependencies: _rust_sys_deps,
    include_directories: include_directories('.', 'include'),
)
meson.override_dependency('anneal-core', anneal_dep)

if get_option('with_examples')
    c_example = executable('anneal-ffi', 'tests/ffi_smoke.c', dependencies: anneal_dep)
    test('anneal-ffi', c_example)
endif
if get_option('with_cpp')
    add_languages('cpp', native: false)
    cpp_example = executable(
        'anneal-box-options',
        'examples/box_options.cpp',
        dependencies: anneal_dep,
        override_options: ['cpp_std=c++17'],
    )
    test('anneal-box-options', cpp_example)
endif

# Carry the native dependencies in Libs because this build installs a
# static library. Both C and C++ clients use the same public headers.
pkg = import('pkgconfig')
pkg.generate(
    name: 'anneal-core',
    filebase: 'anneal-core',
    description: 'Simulated annealing components on the eindir typed primitives',
    version: meson.project_version(),
    libraries: [anneal_cargo] + _rust_sys_deps,
)
