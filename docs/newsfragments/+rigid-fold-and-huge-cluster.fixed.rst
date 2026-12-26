Folding a rigid TIP4P rotation takes one step for any angle, and a rotation that is not finite is left as it was given.
A cycle move leaves coincident molecules alone, and a cluster search refuses a proposal that is not finite before the objective sees it.
``cluster_search`` and the ``Config`` presets refuse a number of points whose state does not fit in a machine word, and raise ``MemoryError`` when the allocator refuses the first-hop working set.
``global_optimize`` clips a finite ``x0`` start onto the box bounds.
