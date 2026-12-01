``PyClusterConfig`` is defined in the private module ``cluster_config``.
``anneal_core::python`` declares that module with ``mod cluster_config``
and the struct stays inside it, so the 0.12.0 path
``anneal_core::python::PyClusterConfig`` is absent.
The pyo3 class name is ``Config``.
``anneal._core`` registers that class, and ``anneal`` imports ``Config``
from ``anneal._core``.
