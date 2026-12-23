Structures are read with ``readcon-core`` 0.26.0 and ``readcon-db`` 0.3.2.
A build from source now needs a C compiler and CMake, because ``readcon-core`` compiles zlib-ng.
Unit names are case sensitive: ``MinimaCorpus::record`` refuses ``Hartree`` and takes ``hartree``.
