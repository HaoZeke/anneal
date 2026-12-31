``tempering::inverse_normal_cdf`` evaluates the certified quantile of
``rgsafemath-core`` and is within one unit in the last place.
An argument at or below 0 still gives negative infinity and one at or
above 1 gives positive infinity.
The ladder step from ``beta_step_for_acceptance`` moves by a relative
``1.2e-9`` at most.
