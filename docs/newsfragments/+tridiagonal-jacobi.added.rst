``spectral::tridiagonal_jacobi_values`` returns the eigenvalues of a
real symmetric tridiagonal matrix, sorted ascending, by Jacobi sweeps.
``spectral::tridiagonal_jacobi`` returns those eigenvalues and the
eigenvectors, one per column.
An empty diagonal returns an empty result.
A subdiagonal shorter than ``n - 1`` panics.
