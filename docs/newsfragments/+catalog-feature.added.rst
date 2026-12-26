Added a ``catalog`` Cargo feature, kept in ``default``, that gates the ``readcon-core`` and ``readcon-db`` dependencies along with ``minima_db``, ``pes_db``, and the corpus and slab examples and tests.
Downstream Rust crates that link another version of ``readcon-db`` can pass ``default-features = false`` to leave out ``readcon-core``, ``readcon-db`` and their unmangled ``rkr_*`` and ``rkrdb_*`` C symbols.
Default consumers keep the same public API.
