A Meson build with an empty Cargo cache can fetch locked dependencies.
The path dependencies in ``vendor/`` no longer force an offline build.
Cargo still honours ``CARGO_NET_OFFLINE`` and ``net.offline``.
