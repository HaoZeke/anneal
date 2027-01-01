The refinement screen and ``info_rl`` evaluate the certified Student-t
cdf of ``rgsafemath-core``.
Both cdfs are within one unit in the last place.
They keep their results for infinite and NaN arguments and for ``nu`` at
or below 0.
``info_rl::student_t_pdf`` takes its normaliser from the certified
``ln Beta``.
