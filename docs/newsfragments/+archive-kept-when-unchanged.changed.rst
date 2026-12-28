On Linux, the members of ``libanneal_core.a`` from the Meson build have a zero mtime, uid, and gid also without ``ANNEAL_REPRODUCIBLE_ARCHIVE``.
A rebuild that gives the same archive keeps the old file, and a failed one no longer destroys it.
