The GFN2 covalent examples report an unconverged SCC cycle as ``RGPOT_SCC_NOT_CONVERGED`` and count every engine failure in ``scc_rejected``.
The handle guard and ``quench_is_sane`` use ``element_call_floor``, so a physical water O-H bond is called and a detached covalent atom is not a recordable minimum.
``scripts/covalent_h2h/gfn2_crest.py`` keeps each run's final geometry under ``finals/`` and rescores it with standalone xtb.
A hit whose standalone SCC does not converge is recorded as a miss.
New rows go to ``rows-v2.csv``.
