**Breaking:** the solver, saddle, descriptor and neighbour-list crates are the current releases:
``rgmin`` 2.1.0, ``rgsaddle`` 3.1.0, ``rgsafemath-core`` 0.11.0,
``rgdesc-core`` 0.4.2 and ``linkcell`` 0.8.8. Types of ``rgmin``, ``rgsaddle``,
``rgdesc-core`` and ``readcon-db`` are part of the interface, so a program that
names them needs these versions. The minimum Rust version stays 1.89. Every
quench still takes its steps from the strong Wolfe search.
