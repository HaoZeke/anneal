Structures are read with ``readcon-core`` 0.27.3 and ``readcon-db`` 0.4.0.
A build from source now needs a C compiler and CMake, because ``readcon-core`` compiles zlib-ng.
Unit names are case sensitive: ``MinimaCorpus::record`` refuses ``Hartree`` and takes ``hartree``.
A frame that ``PesNetworkDatabase`` or ``MinimaCorpus`` writes carries the current patch level of the CON specification, so its content hash, and with it ``PesSnapshotReceipt::frame_hashes``, differs from the one an older version gives the same structure. A minima corpus written by an older version stays readable.
