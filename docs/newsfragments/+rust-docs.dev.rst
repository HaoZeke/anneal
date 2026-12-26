Documentation builds of ``anneal-core``, the ``anneal`` binary and ``anneal-python`` now deny missing docs, and CI runs ``cargo doc`` with ``RUSTDOCFLAGS=-D warnings``.
Feature-gated intra-doc links no longer break a default documentation build.
