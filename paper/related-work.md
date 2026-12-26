# Related-work watch

Checked notes for the JCTC manuscript on one basin-hopping preset for Lennard-Jones clusters. The manuscript replaces arXiv:2302.02811. Keys are in `related-work.bib`. A key appears only when the DOI or arXiv id was read from the publisher or arXiv record.

## 2026-11-11 — GOAT

de Souza, Angewandte Chemie International Edition 64, e202500393 (2025), doi:10.1002/anie.202500393, describes GOAT, a global optimisation algorithm for molecules and atomic clusters that does not run molecular dynamics. The abstract reports organic molecules, water clusters, metal complexes, and metal nanoparticles, and a comparison with CREST. It says GOAT is in general more efficient and accurate than previous algorithms, and that the potential can be chosen freely, including hybrid DFT.

The manuscript reports no CREST hit-rate win. The anneal octamer rows record no target, tolerance, budget, or stop, and the Holm family for CREST is empty. The rows of bench/h2o8-matched, commit 4a5dd65dc791203ac350e2769739ddb2dab6f83a, record 0 of 12 seeds reaching the threshold during the hop phase. All 12 hits come in the charged answer polish, with margins \(1.1\times 10^{-9}\) to \(1.0\times 10^{-7}\) Eh below the threshold. The file bench/octamer-matched/h2o8/REPORT.md at 42e708289a718d3d916b46e5ae43f26cf0a677c1 is a different record: seeds 2008--2011 never started, and the 8 finished seeds sit at one best energy, \(-40.681336013361\) Eh, \(1.000\times 10^{-6}\) Eh below the threshold. The manuscript cites `deSouzaGoat2025`.

Cite `deSouzaGoat2025`. Add a head-to-head on the water hexamer at a shared energy and gradient budget. The abstract gives no hexamer size and no seed count.

## 2026-11-11 — Water hexamer and octamer landscapes

Hernández-Rojas, Calvo, and Wales, Journal of Chemical Physics 164, 064301 (2026), doi:10.1063/5.0317247, survey the hexamer and the octamer by basin hopping and discrete path sampling on MB-pol and on TIP4P/2005. The two potentials give qualitatively similar landscapes. The energetic order of corresponding minima changes, including the global minimum. Hexamer isomerisation paths differ between the models. Paths between low-lying cubic octamers agree, aside from that reordering.

The manuscript uses the 1998 Wales--Hodges minima for TIP4P, prints a Cambridge TIP4P hexamer energy in the Supporting Information. This paper does not contradict that Jorgensen TIP4P energy. It does contradict any reading that treats the TIP4P hexamer, or an archived GFN2-xTB class, as the MB-pol or TIP4P/2005 global minimum.

Cite `hernandezRojasWater2026` beside the water section. Keep the three potentials apart. Do not retarget the CREST table.

## 2026-11-11 — Adaptive parallel basin hopping for Lennard-Jones clusters

Carmona, Rodríguez-Kessler, Salazar-Colores, and Muñoz-Castro, arXiv:2510.25938 (29 October 2025), give a Python basin-hopping code for Lennard-Jones clusters. Every ten steps the step size follows the acceptance rate. Several trials are minimised together and the lowest goes to the Metropolis test. They report near-linear wall-clock speedup for up to eight concurrent minimisations. On LJ38 they recover the truncated octahedron and a C5v icosahedral isomer, and they say both appear within a few hundred iterations. They also say that no public, standardised Python basin-hopping implementation exists.

The sealed LJ38 map has the recommended hop on the fcc minimum and one basin-hopping arm 2.429 above it. A few hundred iterations is not a charged force-call budget, so that sentence does not contradict the map. The claim that no public Python basin-hopping code exists is not right: ASE and pele already ship basin hopping, and the manuscript already names ASE.

Cite `carmonaBasinHopping2025`. A head-to-head on LJ38 needs the same call ceiling. Do not treat their iteration count as a hit rate.

## 2026-11-11 — Deterministic bounds for small Lennard-Jones clusters

Kuznetsov and Sahinidis, Journal of Global Optimization (2025), doi:10.1007/s10898-025-01476-7, tighten distance bounds and prove global optimality for the putative 5-atom and 6-atom Lennard-Jones clusters with a general-purpose solver. They say a proved optimum is still out of reach beyond the smallest sizes. The record has no volume or page numbers yet.

The manuscript scores LJ38, LJ55, LJ75, LJ98, and LJ104 against the published Cambridge energies, within 0.001. This paper does not give a lower energy at those sizes, so it does not contradict the hit targets. It does contradict any wording that calls the 38-, 75-, 98-, or 104-atom structures proved optima. The manuscript calls them the published minima and does not say they are proved.

Cite `kuznetsovLennardJones2025`. Keep the hit rule as agreement with the published energy.

## 2026-11-11 — A necessary condition on published Lennard-Jones lists

Kiessling, Journal of Chemical Physics 159, 014301 (2023), doi:10.1063/5.0158931, states a necessary condition on a list of putative lowest pair energies. On a pooled list from N = 2 to N = 1610, the N = 447 entry fails. Passing the test is not a proof.

The manuscript sizes 38, 55, 75, 98, and 104 are not among the failures he names. This does not contradict the Cambridge energies used as references.

Cite `kiesslingLennardJones2023` if the reference list is extended. No change to the current energies.

## 2026-11-11 — AGOX through v3.11.1

Christiansen, Rønne, and Hammer, Journal of Chemical Physics 157, 054701 (2022), doi:10.1063/5.0094165, is the AGOX paper. The newest repository tag is v3.11.1, committed 4 February 2026. The changelog through 3.11.0 (15 August 2025) adds Ray parallel tempering in 3.8.0 on 26 August 2024, with the older implementation renamed concurrent tempering, then replica-exchange modules and universal-potential models in 3.10.0, then grand-canonical modules in 3.11.0.

The manuscript names the AGOX package once and prints no AGOX count. The ASE GOFEE rows use seeds 2000 through 2005. The AGOX LJ75 rows use seeds 6400 through 6405. These releases do not add an AGOX count. The parallel-tempering module is a cluster-search code beyond the spin-glass papers cited for replica exchange.

Cite `christiansenAgox2022`. Pin a head-to-head to v3.11.1, and say whether the arm is the local surrogate search or the replica-exchange search. The open count is not contradicted.

## 2026-11-11 — ASE 3.29.0

Larsen and co-workers, Journal of Physics: Condensed Matter 29, 273002 (2017), doi:10.1088/1361-648X/aa680e, is the ASE paper. Repository tag 3.29.0 is dated 21 June 2026. The manuscript prints the ASE hit counts, including basin hopping at 1 of 12 on LJ55.

Cite `larsenAse2017` for the code. Name basin hopping as the ASE optimiser, and charge force calls as the hop does. The manuscript prints the ASE hit counts, including basin hopping at 1 of 12 on LJ55. This paper does not report that count.

## 2026-11-11 — pele 0.1.2

pele is a Python energy-landscape code that continues a rewrite of GMIN, OPTIM, and PATHSAMPLE. Tag v0.1.2 is dated 12 October 2026, and v0.1.1 is dated 8 October 2026. The 0.1.2 notes add a combined Python and C++ documentation site. The README lists basin hopping, a Lennard-Jones potential, and an LJ38 global-minimum figure with a disconnectivity graph. It publishes no hit rate.

The external basin-hopping code in the manuscript is GMIN. The Supporting Information records a GMIN arm at 64 of 64 on an earlier LJ98 campaign. pele does not replace that row. It is the Python basin-hopping code to name if a new comparison cannot build the GMIN binary.

No bibliographic entry: this release has no verified DOI or arXiv id. Do not invent one. When the open GMIN head-to-head is run, record whether the arm is GMIN or pele. The 64 of 64 row is not contradicted.

## 2026-11-11 — Active delta-learning

Pitfield, Christiansen, and Hammer, Physical Chemistry Chemical Physics 28, 912--926 (2026), doi:10.1039/d5cp04302f, also arXiv:2507.18485, compare random structure search, basin hopping, GOFEE, and a replica-exchange formulation while a universal potential is corrected by a SOAP Gaussian-process delta model. The systems are silver--sulfur clusters and sulfur reconstructions of Ag(111) and Ag(100). Judged by recovery of global minima, the delta model is robust. Judged by CPU time, replica exchange is the most efficient. The foundation models are CHGNet, MACE-MP0, and MACE-MPA.

This is the current search from the AGOX authors at a DFT target. It does not report LJ38 through LJ104 or the water hexamer, so it does not contradict those counts.

Cite `pitfieldActiveDelta2026`. Do not describe the fixed Lennard-Jones preset as a substitute for that delta-learned search.

## 2026-11-11 — MARS

Suárez-Dou, Gallegos, Brünig, and Tkatchenko, Journal of Chemical Theory and Computation 22, 11125--11141 (2026), doi:10.1021/acs.jctc.6c01588, release MARS for conformer ensembles, infrared spectra, and microsolvation. Sampling combines metadynamics, multitemperature molecular dynamics, and a genetic algorithm on the machine-learned force fields SO3LR and MACE. They say semiempirical quantum chemistry has been the practical state of the art for automated conformer sampling, and that these force fields improve on it for high-level relative energies.

The hexamer comparison is against CREST at GFN2-xTB, which is that semiempirical practice. MARS does not report the hexamer hit rates, so it does not contradict the withdrawn hexamer hit rates.

Cite `suarezDouMars2026` beside CREST. The manuscript does not report a budget-matched hit rate against CREST 3.0.2.

## 2026-11-11 — AIMNet2 molecular clusters

Giri and Anoop, Journal of Computational Chemistry 46, e70287 (2025), doi:10.1002/jcc.70287, search water, ammonia, hydrogen peroxide, methanol, and acetic acid clusters of one to ten molecules. The driver is a tabu interface, PyAR, on the AIMNet2 neural-network potential, used outside the organic molecules it was mostly trained on.

The manuscript's water clusters are TIP4P, with the Wales--Hodges minima as the reference, and the hexamer campaign is GFN2-xTB. AIMNet2 is a third surface.

Cite `giriAimnetClusters2025`. A head-to-head counts only if both sides relax on the same potential. No TIP4P or GFN2 energy is contradicted.

## 2026-11-11 — Complementary energy landscapes

Slavensky, Christiansen, and Hammer, Journal of Chemical Physics 159, 024123 (2023), doi:10.1063/5.0156218, propose candidates by relaxing them on a deliberately incomplete machine-learned landscape, then returning to the true surface. They report a new global minimum of the olivine cluster (Mg2SiO4)4, and a test on reduced rutile SnO2(110).

The manuscript's moves are geometric: a surface penalty and Thompson sampling on quench depth, not a surrogate landscape. This paper does not report a Lennard-Jones or water-hexamer energy, so it does not contradict those claims.

Cite `slavenskyComplementary2023` as the AGOX candidate generator. No change to the preset.

## 2026-11-11 — Universal potentials as Bayesian priors

Lyngby, Larsen, and Jacobsen, Physical Review Materials 8, 123802 (2024), doi:10.1103/PhysRevMaterials.8.123802, also arXiv:2408.15590, take a universal machine-learning potential as the prior of a Gaussian process, so the process learns only the difference from the target surface. They report faster location of the global optimum when that potential behaves well, on bulk crystals, surfaces, and a cluster.

The Lennard-Jones preset uses no prior, and this paper does not re-rank LJ38 through LJ104.

Cite `lyngbyUniversalPrior2024`. No contradiction. The 2026 Digital Discovery paper that uses the name BEACON is a different method.

## 2026-11-11 — Fractional existence

Larsen, Kaappa, Vishart, Bligaard, and Jacobsen, Physical Review B 107, 214101 (2023), doi:10.1103/PhysRevB.107.214101, add atoms of fractional existence so a search can move atoms past barriers. Positions may stay on a lattice while the existence variables move, or both may move. On copper clusters the existence variables speed up the harder sizes.

The hard sizes in the manuscript are Lennard-Jones 38, 75, and 98, not copper. This does not contradict the fixed preset.

Cite `larsenFractional2023`. A head-to-head would need one shared potential.

## 2026-11-11 — Population basin hopping on LJ20, LJ30, and LJ40

Baioletti, Santucci, and Tomassini, Journal of Global Optimization 89, 803--832 (2024), doi:10.1007/s10898-024-01373-5, also arXiv:2403.05877, compare basin hopping and two population variants with differential evolution, particle swarm optimisation, and CMA-ES. On Lennard-Jones and Morse clusters of 20, 30, and 40 atoms, their population basin hopping does well on Lennard-Jones and is slower on Morse. They say basin hopping beats CMA-ES on these cluster problems.

The manuscript's population is a fixed-size resampled set of replicas with a Good--Turing census, not replacement of the worst member. Their sizes stop at 40, so LJ38 is nearby and LJ75, LJ98, and LJ104 are absent. The article prints the LJ38, LJ75, and LJ98 hit counts. This does not replace those counts.

Cite `baiolettiBasinHopping2024` as a population basin-hopping baseline. Do not import the 20, 30, and 40 results into the article.

## 2026-11-11 — Grand-canonical search with an on-the-fly potential

Quinlivan Domínguez, Christiansen, Neyman, Hammer, and Bruix, Journal of Chemical Physics 165, 034115 (2026), doi:10.1063/5.0302876, train a SOAP Gaussian process during a grand-canonical search and rank candidates by an ab initio Gibbs energy. The abstract says the method reproduces selected literature examples across stoichiometries.

AGOX 3.11.0 added grand-canonical modules in the same period. The manuscript's preset is fixed-N Lennard-Jones and fixed-size water. No fixed-N energy is contradicted.

Cite `quinlivanGrandCanonical2026`, so a fixed-N hit is not described as a search over composition.

## 2026-11-11 — CREST 3.0.2 still has no user seed

The newest numbered CREST release is still v3.0.2, published 25 August 2024, the build named in the manuscript. The development line was updated on 16 June 2026. It adds g-xTB refinement, dated July 2025, and input-parser maintenance. The input parser on v3.0.2 and on that later line has no seed keyword. The dynamics initialiser either draws an unseeded generator or, when a same-random flag is set, writes a seed of all ones.

This does not contradict the sentence that CREST 3.0.2 exposes no seed. Keep the hexamer table pinned to 3.0.2. Do not rerun it on the unreleased line unless the question is the g-xTB refiner itself.

The CREST paper is already in `refs.bib` as `prachtCrestProgramExploration2024`. No new entry.

## 2026-11-11 — A different BEACON

Tang, Chakrabarty, and Paulson, Digital Discovery 5, 3116--3127 (2026), doi:10.1039/d6dd00123h, use the name BEACON for a Bayesian novelty search aimed at diverse outcomes rather than one optimum. The abstract is not about atomic clusters, basin hopping, or water.

Do not cite this paper as an atomic-structure code. The structure-search papers from this watch are `lyngbyUniversalPrior2024` and `larsenFractional2023`, and neither uses this title. No anneal claim is contradicted.

## 2026-11-11 — Thomson clusters of thousands of particles

Amore and Wales, arXiv:2610.08122 (6 October 2026), search low-energy minima for thousands of particles on a sphere. Symmetric or known structures seed a run, and a new minimum is reused at neighbouring sizes. On the Thomson problem they improve many earlier solutions, especially at large size. They say the defect patterns may carry over to other spherical packings, from atomistic to mesoscopic scales.

The manuscript keeps one move library at every Lennard-Jones size and does not install a lattice template that already names the minimum. This paper propagates known structures from one size to the next. The potential is the Thomson problem, not Lennard-Jones, so the new energies do not contradict the Cambridge hit targets or the sealed maps.

Cite `amoreThomson2026`. Do not put the Thomson energies in the Lennard-Jones table.

## 2026-11-11 — A GFN2-xTB reference set is not the low-energy set

Vahediahmar, Zweig, Zhang, and Azizi, arXiv:2610.12523 (8 October 2026), ask whether the GEOM-DRUGS reference ensemble is complete on the GFN2-xTB surface used to build it. After screening, 2.3 to 7.0 percent of conformers from five generators remain outside the 0.75 Å reference radius. On 15 percent of molecules, with an interval from 8 to 22 percent, some generator finds an intact structure below the entire released ensemble. A complementary CREST search matches the released minimum for 65 of 69 molecules, and for 11 of those 69 it lies more than 0.5 kcal/mol below the whole released ensemble.

The manuscript does not score the hexamer by an IRA motif match, and it does not compare polished energies with CREST 3.0.2. This preprint does not treat the water hexamer, so it does not contradict the withdrawn hexamer hit rates. The manuscript does not print a table of \(1\times 10^{-7}\) Eh gaps. It does contradict any reading in which a CREST ensemble, or a GFN2-xTB reference set, is the complete low-energy answer.

Cite `vahediahmarGeomDrugs2026` beside the CREST section. The manuscript does not score the hexamer by an IRA motif match.

## 2026-11-11 — Seven atoms are proved, and the diameter bound is tighter

Shen, arXiv:2611.09925 (23 September 2026), reports a proof that the pentagonal bipyramid is the unique global minimiser of the seven-particle Lennard-Jones energy, up to rigid motion and relabelling. The same letter treats the seven-charge Thomson problem.

The manuscript said Kuznetsov and Sahinidis prove optima only for five and six atoms. That "only" does not survive this letter. The proof stops at seven atoms. It gives no energy at 38, 55, 75, 98, or 104, and it does not prove those sizes.

Lecomte, arXiv:2607.09555 (10 July 2026), certifies a one-layer improvement of the Kuznetsov--Sahinidis diameter bound at 92 sizes from 5 to 200 atoms. The note says the improvement resolves no open global-optimisation case. It also says the diameter box is not what limits a solver at six atoms or fewer, and that no solver is run at 38 atoms or larger, the sizes the refinement would affect.

Cite `shenSevenParticle2026` and `lecomteDiameter2026` beside Kuznetsov. Drop "only" from the sentence. Keep the hit targets as the published Cambridge energies.

## 2026-11-11 — Searches that recover the published Lennard-Jones minima

Durand, Journal of Optimization Theory and Applications 210, 53 (2026), doi:10.1007/s10957-026-03085-0, chooses one atom with an interval-arithmetic heuristic and moves it inside a population search. The abstract says the method recovers every best-known energy from 6 to 150 atoms, finds the current best-known energies at 200, 250, and 300 atoms, and finds no new optimum.

The manuscript sizes 38, 75, 98, and 104 all sit inside that 6-to-150 range. This paper does not contradict the Cambridge energies. It says a 2026 search found nothing lower. A head-to-head has to use the same force-call budget. Do not copy those sizes into the hit table.

Chakraborty and Anoop, Journal of Computational Chemistry 47, e70484 (2026), doi:10.1002/jcc.70484, put a PyAR-style tabu initialiser in front of a bonobo optimiser. Without that initialiser the search is unreliable past 13 atoms, and local relaxation with similarity filtering reaches the LJ38 minimum in 6 of 25 runs. With the initialiser, LJ38 is found in all 20 runs. From LJ2 through LJ100 they report 943 successes in 1030 runs, and the failures that remain are LJ75, LJ76, and LJ77.

The article prints the LJ38, LJ75, and LJ98 hit counts. These rates use a different budget, so they are not those counts. They do not report an energy below the Cambridge values. They do ask for a head-to-head on LJ38 and on LJ75 through LJ77, at one relaxation budget, against the lean preset rather than against a template that already names the minimum.

Sozykin and co-workers, arXiv:2601.18592 (26 January 2026), encode a cluster as a tensor train and search Lennard-Jones clusters from 5 to 45 atoms. They single out LJ38 and report success rates of 16 percent and 33 percent, depending on the encoding. They describe the hit as the known LJ38 minimum. The search stops at 45 atoms, so LJ75, LJ98, and LJ104 are absent. A head-to-head on LJ38 has to charge the evaluations the hop charges. Do not read a tensor-train success rate as a force-call hit rate.

Gochitashvili, Meyers, Wang, and Kolmogorov, Physical Chemistry Chemical Physics 27, 25636--25647 (2025), doi:10.1039/d5cp02412a, also arXiv:2507.13791, test hyperspatial relaxation and a TETRIS initialiser on LJ37, LJ38, LJ39, LJ47, and LJ55. They take the Wales--Doye structures as the ground states. An extra dimension raises the chance of hitting those states, and the TETRIS initialiser helps more than the extra dimension once the cost is counted. They report no lower Lennard-Jones energy. LJ75, LJ98, and LJ104 are not in the set. A head-to-head is LJ38 and LJ55.

Schärf and Kühne, Theoretical Chemistry Accounts 145, 70 (2026), doi:10.1007/s00214-026-03321-w, benchmark minima-hopping escape directions on Lennard-Jones clusters of 60 to 74 particles. Softened random directions with L-BFGS remain the lowest-cost baseline. A dense BFGS history can cut repeated local exploration, and one deterministic mode oversamples a funnel. The set stops at 74 particles, so it does not reach LJ75, and the move is a short molecular-dynamics escape, not the preset. No sealed basin-hopping count is contradicted. A comparison, if it is run, is minima hopping on 60 to 74 atoms.

Kiessling and Wales, Molecular Physics 124, e2590148 (2025), doi:10.1080/00268976.2025.2590148, also arXiv:2511.15008, prove that a stationary Lennard-Jones configuration has a nearest-neighbour distance no larger than the dimer equilibrium distance, with equality for a global minimum only at 2, 3, and 4 atoms. They conjecture that every global minimum has a nearest neighbour longer than 1, in units where the dimer distance is the sixth root of two. On the Cambridge list through 150 atoms, and on an extension through 1000, the shortest distance they record is at 923 atoms. The sizes 38, 55, 75, 98, and 104 are not named as failures. This does not replace the Cambridge energies.

Cite `durandLennardJones2026`, `chakrabortyBonobo2026`, `sozykinTensorTrain2026`, `gochitashviliGosh2025`, `schaerfMinimaHopping2026`, and `kiesslingPairDistance2025`. Do not import their rates into the article.

## 2026-11-11 — Basin hopping away from the Lennard-Jones preset

Carmona, Arroyo-Valdez, Muñoz-Castro, and Rodríguez-Kessler, Journal of Nanoparticle Research 28, 197 (2026), doi:10.1007/s11051-026-06714-x, run adaptive basin hopping on ORCA density-functional surfaces, with species exchange and a hierarchical refinement. This is not the Lennard-Jones preprint already cited as `carmonaBasinHopping2025`. It does not report LJ38 through LJ104 or the water hexamer, so it does not contradict those counts, and it does not fill the open ASE, AGOX, and GMIN kit. A head-to-head would be on one shared density-functional surface.

Shukla, ChemRxiv (30 October 2026), doi:10.26434/chemrxiv.15011323/v1, builds Stillinger--Weber silicon clusters by trilateration at a fixed bond length. At an equal number of relaxations that initialiser reaches lower minima than a basin-hopping code with single-atom, collective, and surface moves, at every reported size from 32 to 60 atoms. The manuscript preset is Lennard-Jones and TIP4P, not silicon, so those gaps do not contradict the sealed maps. A head-to-head is the silicon cluster at a shared relaxation budget.

Cite `carmonaAbhDft2026` and `shuklaSilicon2026`.

## 2026-11-11 — GOFEE on LJ55 and LJ75

Slavensky and Hammer, Journal of Chemical Physics 161, 014713 (2024), doi:10.1063/5.0207801, also arXiv:2407.13471, put a spectral-graph and Voronoi classifier in front of the sampling step in GOFEE. The classifier drops structures from basins the search has already exploited. They test it on two-dimensional pyroxene, on olivine (Mg2SiO4)4, on Au12, and on the Lennard-Jones clusters LJ55 and LJ75. The Lennard-Jones targets are the known global minima. On LJ55, with the filter, they say the search finds the minimum almost every time within 2000 single-point evaluations. On LJ75 they turn the surrogate off and relax every candidate in the Lennard-Jones potential, because the surrogate was taking the time. Without the filter they call that modified search really difficult. With the filter the chance of finding the minimum rises. The LJ75 curves count local optimisations, not single-point evaluations.

The article prints the LJ55 and LJ75 hit counts. These curves count local optimisations, so they are not those counts. They give no energy below the Cambridge values. A head-to-head on LJ55 and on LJ75 has to use one relaxation budget. Their single-point count is not the force-call count the hop charges.

Cite `slavenskyClassifier2024`. Keep the GOFEE curves out of the basin-hopping hit table.

## 2026-11-11 — Population annealing on the LJ38 funnels

Kowaguchi and Hukushima, Journal of Chemical Physics 164, 214110 (2026), doi:10.1063/5.0333811, also arXiv:2603.04157, estimate the free energy of LJ38 by population annealing. They treat the global minimum as the face-centred cubic truncated octahedron, in competition with an icosahedral funnel. The low-temperature energy extrapolates to the known minimum, which they write as -173.92. Quenches of configurations drawn below the crossover relax to that truncated octahedron.

The Doye Lennard-Jones table, read on 11 November 2026, still lists -173.928427 for the 38-atom Oh minimum. The manuscript's LJ38 map puts the recommended hop on that same truncated octahedron. This paper does not report a lower potential energy, and it does not report a force-call hit rate. The population is a free-energy sample, not a seed count.

Cite `kowaguchiLj382026`. Leave the sealed LJ38 map as a search record.

## 2026-11-11 — Nested sampling of the 7-atom and 36-atom clusters

Maillard, Finocchi, Godinho, and Trassinelli, Physical Sciences Forum 12, 8 (2025), doi:10.3390/psf2025012008, also arXiv:2501.11370, use nested sampling in nested_fit to estimate the partition function of the 7-atom and 36-atom Lennard-Jones clusters. They recover the known phase transitions. For the 36-atom cluster that includes the low-temperature solid-solid transition, provided the live-point count is high enough. They do not report a new global minimum.

Seven atoms are the pentagonal bipyramid already proved by Shen. The sizes 38, 55, 75, 98, and 104 are absent. This does not contradict that proof or the Cambridge hit targets.

Cite `maillardNested2025`. A nested-sampling likelihood count is not a hop hit rate.

## 2026-11-11 — Extra printed digits through twenty atoms

Willnecker and Moodley, arXiv:2411.18087 (27 November 2024), run an adaptive genetic algorithm on Lennard-Jones clusters from 2 to 20 atoms. The abstract says the energies are more accurate than the literature. The table matches a basin-hopping reference through six decimals. The longer print is the same energies at machine precision. At ten atoms the extra digits sit above the six-decimal reference, so they are not a lower minimum. The search stops at 20 atoms.

This does not contradict the Cambridge energies at 38 atoms and above. It does not call for a head-to-head at the manuscript sizes.

Cite `willneckerGenetic2024`. Read "more accurate" as a longer print of the known energies.

## 2026-11-11 — Journal version of the Thomson search

Amore and Wales, Journal of Chemical Physics 165, 164104 (22 October 2026), doi:10.1063/5.0355867, is the journal version of the preprint already filed as `amoreThomson2026`. The abstract is the same search on the Thomson problem. The Lennard-Jones hit targets are unchanged.

The key `amoreThomson2026` now carries the journal DOI beside the arXiv id.

## 2026-11-11 — Lower energies on two Cambridge tables that are not Lennard-Jones

Olivier, doi:10.5281/zenodo.23775350 (29 October 2026), deposits six clusters and reports energies below the minima listed in the Cambridge Cluster Database for the modified Dzugutov potential at 74, 134, 177, and 186 atoms, and for the Z1 potential at 54 and 68 atoms. The deposit says nothing is claimed about global optimality. The Doye copies of those two tables, read on 11 November 2026, still show the listed energies the deposit quotes. Modified Dzugutov 74 is -180.982763, 134 is -343.386067, 177 is -462.579581, and 186 is -487.786110. Z1 54 is -146.333923 and 68 is -185.275450. Both pages were last modified on 4 March 2025. This note does not recompute his geometries.

The Lennard-Jones table on the same site was last modified the same day. It still lists the published minima the manuscript uses: -173.928427 at 38 atoms, -279.248470 at 55, -397.492331 at 75, -543.665361 at 98, and -582.086642 at 104. Those six deposited energies are modified Dzugutov and Z1 energies. They do not contradict the Lennard-Jones hit targets.

Cite `olivierPairTables2026`. Keep them out of the Lennard-Jones table.

## 2026-11-11 — An AIMNet2 genetic search through ten molecules

Zhang, Cheng, and Zhang, Journal of Computational Chemistry 47, e70389 (2026), doi:10.1002/jcc.70389, release GMMLP. An improved genetic algorithm searches on AIMNet2, trained at ωB97M-D3/def2-TZVPP. The benchmarks are nine molecular clusters with one to ten molecules: formaldehyde, methylamine, methanol, methane, water, sulfuric acid, nitric acid, ammonia, and urea. Across those benchmarks the abstract counts 9869 isomers.

Giri and Anoop already search water clusters of that size on AIMNet2, with a tabu driver rather than this genetic algorithm. The manuscript's water surfaces are TIP4P and GFN2-xTB. GMMLP does not report those energies, so it does not contradict them. The hexamer hit rates are withdrawn. A comparison counts only if both sides relax on the same potential.

Cite `zhangGmmlp2026` beside `giriAimnetClusters2025`.

## 2026-11-11 — One argon atom on the water hexamer isomers

Rock, Clothier, and Tschumper, ACS Physical Chemistry Au 6(6), 1576--1586 (published online 20 October 2026; print 25 November 2026), doi:10.1021/acsphyschemau.6c00129, optimise Ar(H2O)6. The water topologies are prism, cage, two books, bag, glove, ring, and two boats. Geometry and frequencies are MP2, and the relative energies are compared at CCSD(T). At every level they report, one argon atom changes the spacing of those topologies, and the harmonic zero-point correction is nearly the same with and without the argon, so the reordering is electronic.

The manuscript does not print a water-hexamer motif count, and it keeps a separate TIP4P reference. This paper does not report the withdrawn hexamer hit rates. An argon-tagged MP2 order is a different surface from GFN2-xTB.

Cite `rockArgonHexamer2026` beside the water section. The CREST table is the water octamer.

## 2026-11-11 — Hydrophobic guests around six water molecules

Baruah, ACS Omega 11(45), 71532--71546 (published online 5 November 2026; print 17 November 2026), doi:10.1021/acsomega.6c10192, optimises assemblies of six water molecules at ωB97X with the def2-TZV basis, with hydrophobic guests present. The guests stabilise an open book, a closed bag, a prism, and a double envelope. Weak contacts, including C-H···O, O-H···π, and O-H···F-C, move the hydrogen-bond pattern. This is a guest-stabilised density-functional assembly, not a bare-cluster global optimisation.

It does not contradict the withdrawn hexamer hit rates or the Wales-Hodges TIP4P geometries.

Cite `baruahWaterSix2026`. Keep those guest-stabilised geometries apart from the GFN2 motifs.

## 2026-11-11 — A local tightening is not a new basin

Doust Mohammadi, ChemRxiv (26 October 2026), doi:10.26434/chemrxiv.15011046/v1, separates two ways a geometry optimisation can fail. Inside one basin, on the stiff closed-shell cases in the benchmarks he reviews, bond lengths settle to a few tenths of a picometre and the coordinate system mostly changes the cost. A jump into another basin, including a wrong cluster isomer, can move the energy by more than a change of functional or basis. He does not report a water-hexamer hit rate or a Lennard-Jones energy.

The manuscript does not print a water-hexamer motif count. This note does not contradict the withdrawn hexamer hit rates. The manuscript does not print a table of \(1\times 10^{-7}\) Eh gaps. A lower energy in another basin would be another isomer.

Cite `doustMohammadiBasins2026` beside the polish. A tighter threshold inside one basin is not a new motif.

## 2026-11-11 — Surface-supported basin hopping

Zhang, Cheng, Zhang, and Dai, Journal of Chemical Theory and Computation 22, 7436--7455 (2026), doi:10.1021/acs.jctc.6c00328, release SGMSC. A refined basin hop on embedded-atom potentials searches surface-supported clusters: Cu7 on Zr, W, Ti, Ta, Pt, Pd, Pb, Ni, Mo, Mg, Fe, Cu, Co, Au, Al, and Ag, Pt10 on Au(100), and Au20 on Pt(110). On the cases they checked, the embedded-atom minimum stayed the lowest isomer after a density-functional relaxation. The supported Pt10 and Au20 minima differ from the gas-phase structures.

The manuscript preset is a free Lennard-Jones or water cluster. SGMSC does not report those energies, and it does not fill the open ASE, AGOX, and GMIN kit. A head-to-head would be a supported cluster on one shared potential.

Cite `zhangSgmsc2026`. A free-cluster hit is not a supported-cluster hit.

## 2026-11-11 — Minima hopping on top of ASE

Krummenacher, Gubler, Finkler, Huber, Sommer-Jörgensen, and Goedecker, SoftwareX 25, 101632 (2024), doi:10.1016/j.softx.2024.101632, implement minima hopping on the Atomic Simulation Environment, for clusters and for bulk. A corrigendum is SoftwareX 26, 101645 (2024), doi:10.1016/j.softx.2024.101645. The current code deposit is doi:10.5281/zenodo.24035625, published 7 November 2026. The deposit says any ASE calculator can be attached, and that periodic runs can move the cell. It publishes no hit rate.

The manuscript prints basin hopping on tag 3.29.0, including 1 of 12 on LJ55. This package is minima hopping. It does not fill that kit. The manuscript prints the ASE hit counts. This package does not report that count.

Cite `krummenacherMinimaHopping2024` for the paper and `krummenacherAseMh2026` for the November deposit. A comparison that uses this code has to be named as minima hopping, and it has to charge force calls.

## 2026-11-11 — A MACE basin hop on a doped boron cluster

Rodríguez-Kessler, arXiv:2609.31533 (25 September 2026), searches B18Y2 by basin hopping on a pretrained MACE potential and then relaxes the candidate with density-functional theory. He reports a double-ring global minimum, with one yttrium above the boron framework and one below. The note gives no Lennard-Jones energy and no water energy.

This is not the adaptive basin hop on ORCA surfaces already filed as `carmonaAbhDft2026`. It does not contradict the sealed maps, and it does not fill the open kit. A head-to-head would be this boron cluster on one shared potential.

Cite `rodriguezKesslerYttrium2026`.

## 2026-11-11 — Release tags checked again

ASE tag 3.29.0, dated 21 June 2026, is still the newest tag. Master moved on 11 November 2026, with a fix for a fixed cell that has no positional degrees of freedom and a fix for copying atoms.info. Those commits are not a release. AGOX tag v3.11.1, dated 4 February 2026, is still the newest tag. The dev branch moved on 5 May 2026 so the constraint import accepts ASE 3.28, and that commit is not a tag. CREST's newest numbered release is still v3.0.2. The master tip is still the 16 June 2026 CMake fix. pele is still v0.1.2, dated 12 October 2026, and that tag is still the tip. The GMIN page was last modified on 17 March 2022 and still points at the group git image.

Pin the open arms to ASE 3.29.0, AGOX v3.11.1, CREST 3.0.2, and pele 0.1.2. The May AGOX commit and the November ASE commits are not those arms. No bibliographic entry for this check: a tag date is not a DOI.

## 2026-11-11 — Two names that are not the cluster search

Nozari, Abdi, and Szmelter-Jarosz, arXiv:2503.02331 (4 March 2025), name a bio-inspired metaheuristic the Goat Optimization Algorithm. The tests are analytic benchmark functions. It is not de Souza's GOAT, and it does not search a molecule or an atomic cluster.

Lauga, Molinari, and Vaiter, arXiv:2605.18364 (18 May 2026), propose proximal basin hopping. The abstract states a high-probability guarantee for a finite sample of their proximal scheme. The tests they report are synthetic functions and fits of deep-learning scaling laws. The note does not treat a Lennard-Jones cluster. It does not prove a minimum at 38 atoms or beyond, so the sentence that leaves those sizes unproved still stands.

Cite `nozariGoatAlgorithm2025` and `laugaProximal2026` only to keep the names apart. The molecular GOAT citation stays `deSouzaGoat2025`.

## 2026-11-11 — A geometric argument for symmetric Lennard-Jones minima

Schneider, arXiv:2603.00011 (27 January 2026), argues that a landscape invariant under a finite group pushes the global minimum onto a symmetric stratum, because the fully asymmetric part of the real quotient is metrically rare. For LJ13 he reads the Cambridge database as about 78 percent of the documented local minima having a trivial stabiliser, while the global minimum is the regular icosahedron. The figure of about 83 percent of global minima from one to 150 atoms having a non-trivial point group is his citation of Wales and Doye, not a new census of the database.

The manuscript already says a global minimum is often more symmetric than the minima around it. This preprint does not replace the Cambridge energies, and it does not change the symmetrisation preset.

Cite `schneiderSymmetry2026`. No contradiction, and no new head-to-head.

## 2026-11-11 — Known minima through thirteen atoms

Barrón Romero, Pesquisa e Docência em Ciências Exatas e Naturais, pages 32--47 (27 June 2026), doi:10.37572/edart_2706261093, enumerates clusters of 4 to 13 particles on Lennard-Jones and Morse wells. The abstract says a proved optimum is known only for 2, 3, and 4 particles. The same abstract then says a 2022 argument fixes the 13-particle icosahedron, and that the known candidate geometries from 5 to 13 particles are the true global minima of those wells. The chapter points at the Cambridge Cluster Database as the source of those models. The 13-atom Lennard-Jones ranking in the chapter is a count of near-neighbour contacts. It is not an energy from the Cambridge table.

The manuscript cites proofs for five and six atoms, and Shen's proof for seven. The abstract sentence that stops at four particles does not survive those proofs. The enumeration stops at 13 particles. It gives no energy at 38, 55, 75, 98, or 104. The Cambridge hit targets stand, and Lecomte's statement that 38 atoms and larger stay unproved stands.

Cite `barronRomeroLennardJones2026` beside the small-size proofs. Keep the five-, six-, and seven-atom sentences. Leave the chapter's contact sum out of the Lennard-Jones table. No head-to-head at the manuscript sizes.

## 2026-11-11 — A TIP4P generator ranked on another surface

Bhatt, Chacko, Bijewar, and Nagare, arXiv:2411.00754 (1 November 2024), generate water clusters of 1 to 20 molecules with an artificial bee colony on TIP4P, then relax the lowest candidates at HCTH/407 with the 6-311++G(d,p) basis. They compare those geometries with coordinates from the Cambridge Cluster Database. At their density functional they call stacked pentagonal and cage-like structures lower than the stacked cubes in the database for 11 molecules and for 13 through 20 molecules. The hexamer is outside that list. At the same level they say a prism relaxes into a book.

The manuscript's water reference is the 1998 Wales--Hodges TIP4P minima, and the hexamer relaxations are GFN2-xTB. This preprint reports neither a TIP4P energy below those Wales--Hodges minima nor the withdrawn hexamer hit rates. An HCTH book is a third surface.

Cite `bhattWaterClusters2024` beside the water section. Keep TIP4P, GFN2-xTB, and HCTH apart. Leave the CREST table on GFN2-xTB. A comparison with this search counts only if both sides relax at HCTH.

## 2026-11-11 — RPA relaxation reorders the larger water clusters

Tahir, Shang, Li, and Ren, arXiv:2404.10492 (16 April 2024), relax water clusters with random-phase-approximation forces. For the five low-energy isomers of the 25-molecule cluster, the energy order on RPA geometries differs from the order on geometries relaxed by lower-level theories. They say the water hexamer does not show that reordering. The record has no DOI.

The manuscript's hexamer is TIP4P and GFN2-xTB. This preprint leaves those two surfaces alone. The 25-molecule reordering stays out of the hexamer table.

Cite `tahirRpaWater2024`. The hexamer hit rates are withdrawn.

## 2026-11-11 — Lennard-Jones benchmarks that score something else

Yallup and Handley, arXiv:2609.29413 (24 September 2026), benchmark Neural Transport Nested Sampling on Lennard-Jones clusters of 13 and 55 particles. The score is a Wasserstein error against a Markov-chain reference, and a partition function from one run. They recover the known phase structure. They report no new global minimum and no force-call hit rate.

Chatbipho, Yang, Wexler, and Pártay, Journal of Chemical Physics 163, 174701 (3 November 2025), doi:10.1063/5.0283538, also arXiv:2506.01295, run nested sampling of adsorbates on the truncated-octahedral 38-atom Lennard-Jones cluster. The cluster is the substrate. The search is the adsorbed layer. They report no lower cluster energy.

Garg, Deep, and Kulkarni, Engineering Optimization 58, 1000--1031 (21 May 2025), doi:10.1080/0305215x.2025.2496941, put the Lennard-Jones potential problem among the tests of a hybrid metaheuristic. The Crossref record gives the title, the pages, and no energy and no cluster size.

The Cambridge hit targets stand. A Wasserstein error, an adsorption partition function, and a Lennard-Jones test with no named size are outside the hop's hit rate. Open a head-to-head only when a paper names a size and charges force calls.

Cite `yallupNested2026`, `chatbiphoAdsorbate2025`, and `gargLennardJones2025`.

## 2026-11-11 — Further basin-hopping searches of doped boron clusters

Rodríguez-Kessler, arXiv:2601.01261 (3 January 2026), arXiv:2603.02428 (2 March 2026), and arXiv:2604.25908 (28 April 2026), report basin-hopping global minima for B18Ca2, B7Ca2, and B18Ag2. Each minimum is a boron ring or a double ring with the dopant atoms on opposite sides. None of the three reports a Lennard-Jones energy or a water energy.

These are the same kind of search as `rodriguezKesslerYttrium2026`. The sealed maps stand, and the open ASE, AGOX, and GMIN kit stays open. A head-to-head would be one of these clusters on one shared potential. The Lennard-Jones and water counts do not require it.

Cite `rodriguezKesslerB18ca2026`, `rodriguezKesslerB7ca2026`, and `rodriguezKesslerB18ag2026`.

## 2026-11-11 — xtb 6.8.0 moves GFN2 total energies

The grimme-lab xtb release v6.8.0 is dated 5 November 2026. The release page says absolute total energies can differ from earlier releases by as much as a millihartree, especially for large systems, and that relative energies usually move very little. Against xtb 6.7.1, the GMTKN55 WTMAD2 for GFN0-xTB through GFN2-xTB changes by less than 0.0002 kcal/mol. The same note gives a 1988-atom nylon complex whose GFN2-xTB total energy changes by about 0.0013 hartree and whose binding energy changes by 0.041 kcal/mol. The notes also mention constraint-algorithm work that includes minimum hopping. They publish no cluster hit rate.

The hexamer single-point logs print xtb 6.7.1, commit edcfbbe, and those single points reproduce the polished energies. The article said the polish was xtb at GFN2 and did not name the release. It now names 6.7.1. CREST's newest numbered release is still v3.0.2, so that build does not absorb 6.8.0. ASE tag 3.29.0, AGOX tag v3.11.1, pele v0.1.2, and the GMIN page of 17 March 2022 are unchanged.

0.0002 kcal/mol is about \(3\times 10^{-7}\) Eh, and 0.041 kcal/mol is about \(6.5\times 10^{-5}\) Eh. The manuscript does not print a table of \(1\times 10^{-7}\) Eh gaps. The release does not recompute those energies, so it does not contradict the withdrawn hexamer hit rates. It does contradict any reading in which such gaps are properties of GFN2 with no release attached. A later check can re-polish the same finals on 6.8.0. Do not start a new CREST search for this release.

No bibliographic entry: the release has no DOI.

## 2026-11-11 — g-xTB is a different tight-binding method

Froitzheim, Müller, Hansen, and Grimme, ChemRxiv (23 June 2025), doi:10.26434/chemrxiv-2025-bjxvt, present g-xTB. The abstract says it aims at the ωB97M-V functional with a large basis, keeps tight-binding speed, and is parameterized through the actinides. The record has no journal volume.

The CREST development line already noted here adds a g-xTB refiner. This preprint is that method. It is not GFN2-xTB, and it does not report the hexamer hit rates, so it does not contradict the withdrawn hexamer hit rates or the 6.7.1 gaps. Cite `froitzheimGxtb2025` beside the CREST section. Leave the hexamer table on GFN2-xTB with xtb 6.7.1.

## 2026-11-11 — COMPLAX keeps a rigid solute

Lauria and Maranzana, Journal of Chemical Information and Modeling 66, 13050--13055 (2026), doi:10.1021/acs.jcim.6c02105, release COMPLAX for targeted microsolvation. The abstract says it is unlike an unconstrained global optimiser: a rigid core holds the solute, and a Fibonacci lattice places the solvent. The comparison is CREST, the ORCA Solvator, OGOLEM, and ABCluster, followed by a density-functional relaxation at ωB97X-D3/def2-SVP. Relative to the COMPLAX minimum, CREST lies 4.6 kcal/mol higher for an organolithium in tetrahydrofuran and matches it for pyridine with two waters. ABCluster lies 4.7 kcal/mol lower for acetate in water. They say CREST put that water on the pyridine π system rather than the nitrogen lone pair. The same section names GOAT and QCG among unconstrained searches.

The manuscript does not print a water-hexamer motif count. COMPLAX does not report the withdrawn hexamer hit rates. The manuscript does not print a table of \(1\times 10^{-7}\) Eh gaps. A head-to-head would be one of their microsolvated solutes, and they say the score is fidelity to the input solute. Do not retarget the hexamer table. The GOAT comparison already asked for stays the bare hexamer at one energy and gradient budget.

Cite `lauriaComplax2026`.

## 2026-11-11 — A symmetry bias in the local optimisation of LJ38 and LJ75

Tao, Shao, and Zhu, arXiv:2401.13953 (25 January 2024), add a fingerprint energy so a local optimisation prefers high-symmetry structures. They test silicon, silicon carbide, and Lennard-Jones clusters. For LJ38 and LJ75 they name the double funnels. Two hundred random starts come from CALYPSO. Energies and forces use the ASE calculator, and the trajectories use FIRE. The fingerprint search shifts the density of local minima toward lower energy. The note gives no Cambridge energy and no force-call hit rate.

The manuscript prints basin hopping on tag 3.29.0, including 1 of 12 on LJ55. This preprint is a biased local relaxation, and it does not run that comparison. It does not report that count, and it gives no energy below the Cambridge values. A comparison, if it is run, is LJ38 and LJ75 at one relaxation budget, and it has to be named as this fingerprint relaxation.

Cite `taoFingerprint2024`. Keep it out of the basin-hopping hit table.

## 2026-11-11 — A firefly search that reports a gain on basin hopping

Lee, Stampfl, and Soon, AI Agent 2, no. 1 (31 March 2026), doi:10.20517/aiagent.2025.13, release NARA. A firefly search keeps several structures and trains on the fly. For the "8" surface oxide on Cu(111) they say it is more efficient than basin hopping. For gold clusters one run recovers planar and non-planar structures. The record has no page numbers. They do not report LJ38 through LJ104 or the water hexamer.

This does not contradict those counts, and it does not fill the open ASE, AGOX, and GMIN kit. A head-to-head would be the surface oxide, or the gold cluster, on one shared potential.

Cite `leeNara2026`.

## 2026-11-11 — Minima hopping on ionized gold

Safa, Rahmatizad Khajehpasha, and Goedecker, arXiv:2602.15646 (17 February 2026), search gold clusters of 22 to 100 atoms. Neutral clusters in the upper part of that range prefer compact structures. They say a large enough positive charge makes planar structures the ground states, and that finite temperature stabilizes the planar forms further. The search is minima hopping on a machine-learned potential, with a charge correction because the potential was not trained on ions.

The note gives no Lennard-Jones energy and no water energy. It does not contradict the sealed maps. A head-to-head would be one of these ions on the same potential. The Lennard-Jones and water counts do not require it.

Cite `safaGoldIons2026`.

## 2026-11-11 — Journal version of the tensor-train search

Sozykin and co-workers, Physical Review B 113, 224111 (22 June 2026), doi:10.1103/sv5r-mryz, is the journal version of the preprint already filed as `sozykinTensorTrain2026`. The arXiv record still has no journal-ref line. The DOI, the volume, and the article number were read from the Crossref record, and that record names the same eight authors. The Lennard-Jones success rates in the earlier note are unchanged.

The key `sozykinTensorTrain2026` now carries the journal DOI beside the arXiv id.

## 2026-11-12 — Two packages for giant cluster global minima

Cheng, Dai, Zhang, and Zhang, Journal of Molecular Modeling 32, 414 (13 October 2026), doi:10.1007/s00894-026-07000-2, release GMUPC for fullerene-like uranyl peroxide clusters from U20 to U10260. The workflow builds symmetric structures from Wyckoff positions, perturbs isomers, drops duplicates, and searches with particle swarm optimisation, a genetic algorithm, standard basin hopping, and an improved basin hop. The generator prefers high-symmetry cages. A machine-learning potential carries the broad search.

The same authors, Structural Chemistry (23 October 2026), doi:10.1007/s11224-026-02938-8, release GMSGC for fullerene-like gadolinium--oxygen clusters from 50 to 25650 gadolinium atoms. The record has no volume or pages yet. The package again combines symmetric generation, a random perturbation, duplicate removal, standard and improved basin hopping, a genetic algorithm, and particle swarm optimisation. Relativistic density-functional calculations follow. They say the giant icosahedral shells they report obey the isolated-pentagon rule.

Zhang, Cheng, and Zhang already search molecular clusters through ten molecules on AIMNet2, filed as `zhangGmmlp2026`. GMUPC and GMSGC are later packages, on uranyl peroxide and on gadolinium oxide. Neither reports a Lennard-Jones energy or a water energy, so neither contradicts the Cambridge hit targets or the withdrawn hexamer hit rates. A head-to-head would be one of their clusters, on the potential that package uses. The symmetry-seeded cage is not the manuscript's move library.

Cite `chengGmupc2026` and `chengGmscg2026`.

## 2026-11-12 — A reinforcement-learning search against the Birmingham genetic algorithm

Mubeen, Farooq, and Chen, AIP Advances 16, 095003 (1 September 2026), doi:10.1063/5.0344056, search transition-metal nanoclusters with proximal policy optimisation on an embedded-atom potential. The clusters are Ag1Ni12, Ag6Ni7, Ag7Ni6, Ag12Ni1, and Pt6Co7. The abstract says the search finds lower-energy minima than a Birmingham cluster genetic algorithm, and that the changes are largest for Ag6Ni7 and for Pt6Co7. A later atomic-cluster-expansion relaxation is used to compare those embedded-atom minima with effective-medium ones. The abstract gives no Lennard-Jones energy.

The manuscript names cut-and-splice as the move in the Birmingham pool methods. It prints no genetic-algorithm hit rate. These bimetallic energies do not contradict the Cambridge Lennard-Jones targets or the withdrawn hexamer hit rates. A head-to-head would be one of these clusters on the embedded-atom surface.

Cite `mubeenDrLClusters2026`.

## 2026-11-12 — Basin hopping away from the Lennard-Jones sizes

Park, Pillai, Pracht, and Wales, Journal of Chemical Physics 165, 054310 (6 August 2026), doi:10.1063/5.0343219, map n-alkanes from n-C14H30 to n-C20H42 with the Cambridge energy-landscape software. Basin hopping finds the low minima, and discrete path sampling connects the families. On their many-body surface the lowest family changes with chain length: all-trans at 14 carbons, a hairpin from 15 to 17, and a compact fold from 18. DLPNO-CCSD(T1)-F12 calculations put the hairpin lower again for the longer chains. The compact folds remain relevant. The chains are not Lennard-Jones clusters, and the note gives no water energy.

Du, Kim, and Warren, arXiv:2608.27680 (27 August 2026), test four nonlocal perturbations, each followed by a local relaxation, as basin-hopping moves on amorphous alumina. Moving one oxygen so that two aluminium coordination numbers change reaches low-energy configurations in fewer trials than a conventional Monte Carlo trajectory. The moves are not the manuscript's six geometric moves. The note gives no Lennard-Jones energy.

Xu and co-workers, arXiv:2608.17149 (17 August 2026), globally optimise supported Zn3 clusters on Cu(111) with a machine-learning potential. Compact triangles are favoured among the zero-temperature minima. Free-energy calculations shift the weight toward extended linear forms as the temperature rises, and the shift is mostly entropic. The cluster is supported zinc, not Lennard-Jones or water. A zero-temperature hit is not that finite-temperature ensemble.

None of the three contradicts the Cambridge hit targets or the withdrawn hexamer hit rates. The GMIN rows stay the LJ98 and LJ104 comparison. Cite `parkAlkaneLandscape2026`, `duBasinHopping2026`, and `xuZincClusters2026`.

## 2026-11-12 — CREST, a GOAT geometry search, and a Bayesian conformer search

Moshchenkov, Ryzhako, Rozov, Otlyotov, and Minenkov, Journal of Computational Chemistry 47, e70520 (14 October 2026), doi:10.1002/jcc.70520, compare an exhaustive conformer search with CREST metadynamics for 13 gas-phase forms of clinical drugs. GFN1-xTB and GFN2-xTB complement each other on which conformer is the lowest. The GFN force field does worse, because its surface and the density-functional surface differ. Conformational entropies from the systematic search, and from the standard CREST entropy mode with the single-point Hessian off, agree reasonably with a molecular-dynamics estimate. Turning the single-point Hessian on, after a density-functional refinement, makes the CREST entropy too large for some species. The set is not the water hexamer, so the note does not contradict the withdrawn hexamer hit rates. The manuscript does not print a table of \(1\times 10^{-7}\) Eh gaps.

Masys, Jonauskas, and Rinkevičius, Lithuanian Journal of Physics 66, no. 3 (11 September 2026), doi:10.3952/physics.2026.66.3.3, apply an algorithm they call GOAT to dangling bonds on hydroxylated and aminated nanodiamonds. The abstract reports more than five million geometry optimisations. The landing page does not name ORCA and does not name de Souza. The search is a geometry optimisation of a nanodiamond, so it is not the analytic Goat Optimization Algorithm already filed as `nozariGoatAlgorithm2025`. It does not report a water cluster. The missing hexamer comparison with de Souza's GOAT stays open.

Lewis-Atwell, Farrar, and Grayson, Chem Catalysis, 101905 (November 2026), doi:10.1016/j.checat.2026.101905, use Bayesian optimisation to locate the minimum-energy conformer. The record has no volume. The abstract says the method needs fewer high-level geometry optimisations than a screen based on a force field, on GFN2-xTB, or on single-point energies, and that a few tens of high-level optimisations are typical. Transition states are treated in the same way. The abstract does not report the water hexamer, so it does not contradict the withdrawn hexamer hit rates. A GFN2-xTB screen is not that high-level minimum. A comparison with this search is one of their catalytic transition states.

Cite `moshchenkovCrestEntropy2026`, `masysGoatNanodiamond2026`, and `lewisAtwellConformers2026`.

## 2026-11-12 — Structure searches that are not the cluster preset

Song, Shi, She, Sun, Cao, and Xuan, Crystal Growth and Design 26(22), 9234--9244 (published online 5 November 2026; print 18 November 2026), doi:10.1021/acs.cgd.6c00574, also arXiv:2604.08972, release selective random structure search. Symmetry-constrained random crystals are filtered for diversity and relaxed with universal machine-learning potentials. The tests are SiC, BaPtAs, layered NbSe2, and GaN nanotubes. They recover known ground states and report further polymorphs. The search is a crystal, not a Lennard-Jones cluster and not a water cluster.

Agada, Wang, and Biswas, arXiv:2609.20592 (17 September 2026), use the name CrystalMO-TuRBO for multi-objective trust-region Bayesian optimisation of a joint X-ray and neutron crystal refinement. The test is single-crystal Ho2Ti2O7. The objective is a diffraction residual. The manuscript's trust-region arm is the local Bayesian optimiser measured on the hop and not kept. This preprint does not run that arm, and it does not report a Lennard-Jones hit rate.

Cite `songSelectiveSearch2026` and `agadaCrystalTurbo2026`. Keep CrystalMO-TuRBO apart from the hop's trust-region arm.

## 2026-11-12 — Cross-field optimisers checked against the printed arms

Nedanovski, Nenov, and Pilev, arXiv:2606.15830 (14 June 2026), seed CMA-ES restarts from a nearest-better clustering of a Sobol sample. On the composition functions of the CEC suites they report, the fixed-budget target coverage is higher than BIPOP-CMA-ES. The tests are analytic benchmark functions. They do not run LJ98. Do not replace the Hansen citation with this restart.

Wolfson, arXiv:2606.26164 (24 June 2026), and Swarm and Evolutionary Computation 110, 102574 (November 2026), doi:10.1016/j.swevo.2026.102574, release ChiSao, a GPU-resident multimodal optimiser. The preprint names basin hopping among sequential baselines and reports a wall-clock speedup against it on analytic functions where the methods it compares all succeed. The suite is analytic. It is not a Lennard-Jones force-call hit rate, and it does not contradict a printed basin-hopping count.

Miyata, Arai, and Takabe, Physical Review E (6 November 2026), doi:10.1103/664f-wjpj, also arXiv:2601.13542, choose replica-exchange temperatures by a gradient step on the variance of the acceptance rates. The record has no volume or pages yet. The tests are the Ising model, the XY model, and the Edwards--Anderson model. The manuscript says parallel tempering exchanges states on a temperature ladder. This paper does not report a cluster hit rate, so that sentence stands.

Cite `nedanovskiCmaEs2026`, `wolfsonChisao2026`, and `miyataReplicaExchange2026`.

## 2026-11-12 — A planar bound, and two Cambridge tables that are not Lennard-Jones

Colbrook, doi:10.5281/zenodo.23835694 (31 October 2026), proves a lower bound on the classical planar Lennard-Jones energy. For every finite set of distinct points in the plane, the energy is at least the particle count times the energy per particle of the optimally scaled triangular lattice, and finite triangular patches meet that bound in the thermodynamic limit. The potential is two-dimensional. The note gives no energy at 38, 55, 75, 98, or 104 atoms in three dimensions. Lecomte's statement that every case of 38 atoms and larger stays unproved is a statement about those three-dimensional clusters. This deposit does not change it.

A deposit under the name mizopl, doi:10.5281/zenodo.23466237 (19 October 2026), claims eight putative global minima for 55-atom copper--silver Gupta nanoalloys below entries in the Cambridge Cluster Database. The largest gap it names is Cu39Ag16, with a difference of -1.18984440 eV. This note does not recompute the geometries. The potential is the Gupta potential, not Lennard-Jones. The Cambridge Lennard-Jones energies used as hit targets are a different table.

Meadows, doi:10.5281/zenodo.24111878 (10 November 2026), deposits candidate improvements to packing and energy tables. One file is a Thomson configuration at 436 particles. The deposit says it lies 0.0348 below the minimum over the live tables it compares, including the Cambridge Cluster Database and Wayne Deeter's table. This note does not recompute that configuration. The potential is the Thomson problem. Amore and Wales search that problem at large size. Their citation is not a claim that the Cambridge Thomson table is frozen, and this deposit is not a Lennard-Jones energy.

Cite `colbrookPlanarLennardJones2026`, `mizoplGuptaRecords2026`, and `meadowsThomson2026`. Keep all three out of the Lennard-Jones hit table.

## 2026-11-12 — What a layer relaxation can certify

Lecomte, arXiv:2607.12134 (13 July 2026), asks what a Kuznetsov--Sahinidis layer relaxation can certify. Above a singleton-layer cost of \(-1/2\), and for the geometric Lennard-Jones system down through that endpoint, the certified deficit is at most of order \(\sqrt{N}\). Farther below the threshold a valid relaxation of the Lennard-Jones system has a linear deficit. Once the singleton cost passes the stability constant, the relaxation certifies nothing. The six-atom minimiser enters only as a lower bound on that constant. The letter does not name 38, 55, 75, 98, or 104 atoms, and it proves no minimum at those sizes.

The same author, doi:10.5281/zenodo.21280557 (9 July 2026), shows that a one-dimensional layer bound with a summable kernel cannot certify a diameter of order \(N^{1/3}\). Inside that class the best correction is of order \(\sqrt{N}\). The 13 July letter cites this deposit beside the diameter-bound preprint already filed as `lecomteDiameter2026`.

The manuscript says that diameter preprint leaves every case of 38 atoms and larger unproved. These two notes do not prove those cases, so that sentence stands. They give no energy below the Cambridge values. They do not warrant a head-to-head.

Cite `lecomteCertification2026` and `lecomteScalingCeiling2026` beside Kuznetsov. Keep the hit targets as the Cambridge energies.

The Wales copy of the table from 3 to 150 atoms, read on 12 November 2026, was last modified on 22 February 2026. It still lists \(-173.928427\) at 38 atoms, \(-279.248470\) at 55, \(-397.492331\) at 75, \(-543.665361\) at 98, and \(-582.086642\) at 104. The Doye copy of that table is still last modified on 4 March 2025. The February timestamp is not a new minimum.

## 2026-11-12 — Lennard-Jones coordinates through sixteen atoms, in several dimensions

Varas, Acevedo, Carrasco, Rogan, and Valdivia, doi:10.5281/zenodo.19826810 (27 April 2026), deposit minimum-energy coordinates for the Lennard-Jones potential in more than one dimension. The directories run from 9 to 16 atoms. The files are labelled by dimension, and the highest label in the archive is dimension 15, on the 16-atom set. This note does not recompute the energies.

The sizes 38, 55, 75, 98, and 104 are absent. The deposit does not contradict the Cambridge hit targets, and it does not warrant a head-to-head at those sizes.

Cite `varasLennardJones2026`. Keep the coordinates out of the Lennard-Jones table.

## 2026-11-12 — Fullerene, platinum, and alloy searches

Chen, Liang, Chen, and Wang, Journal of Chemical Theory and Computation 22, 6218--6226 (2026), doi:10.1021/acs.jctc.6c00329, search \(({\rm C}_{60})_N\) with a fuzzy global optimisation that keeps three-body terms. On the PPR surface they extend the search from 105 to 320 molecules. Against the literature from 11 to 105 molecules they report 14 new lower energies on the pair potential and 3 on the potential that includes three-body terms. With the three-body terms, the structures at 85, 87, 94, 98, 100, 153, 224, 231, 253, 269, and 285 molecules change from decahedral to close-packed.

The 98 in that list counts \({\rm C}_{60}\) molecules. It is not the 98-atom Lennard-Jones cluster. The paper gives no Cambridge energy. It does not contradict the hit targets, and it does not warrant a head-to-head on LJ38 through LJ104. A comparison, if it is run, is \(({\rm C}_{60})_N\) on the PPR potential.

Li, Yang, and Guo, Physical Chemistry Chemical Physics 28, 16106--16120 (2026), doi:10.1039/d6cp00865h, search platinum clusters from 6 to 50 atoms with a deep potential and a hybrid differential-evolution algorithm. The abstract says the structures are more stable than structures taken from the S-C empirical potential, and it names magic sizes 10, 17, 30, 36, 42, and 43. The potential is platinum. No sealed Lennard-Jones count is contradicted. A head-to-head would be one of these platinum clusters on their deep potential, not LJ38 through LJ104.

Wu, Tang, He, Shi, and Lin, Physica Scripta 101, 345911 (2026), doi:10.1088/1402-4896/ae980f, optimise PtCo clusters at 13 and 38 atoms. The 13-atom clusters stay icosahedral. The 38-atom clusters change motif with composition. That 38-atom cluster is PtCo, not the Lennard-Jones truncated octahedron. The abstract gives no Cambridge energy. It does not contradict the LJ38 map, and it does not warrant a head-to-head on LJ38.

Tang, Zhang, Shi, Chen, and Wu, Journal of Nanoparticle Research 28, 188 (2026), doi:10.1007/s11051-026-06711-0, optimise Au--Cu clusters on the Gupta potential at 13, 19, 23, and 38 atoms. The landing page says the search reaches the 38-atom global minimum in 70 percent of runs, and that twenty runs at 55 atoms have a best-energy standard deviation of 0.002 eV. It says the search outperforms basin hopping, a genetic algorithm, and plain differential evolution. It also says the structures are a consistency check: a copper core, a gold surface, and the truncated octahedron at 38 atoms. Those sizes are Au--Cu on the Gupta potential. They do not contradict the Cambridge Lennard-Jones energies or a printed Lennard-Jones hit count. They do warrant a head-to-head on that Gupta surface, against the basin-hopping baseline the paper names, and not on LJ38 or LJ55.

Cite `chenFullerene2026`, `liPlatinum2026`, `wuPtco2026`, and `tangAucur2026`.

## 2026-11-12 — Glycine, a zeolite basin hop, and a CHGNet correction

Roth First, Anabi, Licht, Major, and Toker, Journal of Chemical Physics 165, 174314 (4 November 2026), doi:10.1063/5.0350852, search protonated glycine clusters through seven molecules. The mass spectrum has magic numbers at three and at six. The hexamer is the first size at which a fully zwitterionic structure is preferred. The trimer's abundance is kinetic. This hexamer is glycine. The note gives no GFN2-xTB energy and no TIP4P energy. It does not contradict the withdrawn hexamer hit rates, and it does not warrant a head-to-head on the CREST table.

Bengtsson, Hewitt, Saha, Sarwar, Collis, Erlebach, Grajciar, and Heard, Digital Discovery (2026), doi:10.1039/d6dd00356g, also ChemRxiv (5 February 2026), doi:10.26434/chemrxiv.10001878/v2, place aluminium in chabazite, mordenite, and zeolite RHO by basin hopping on a neural-network potential. The journal record has no volume or pages yet. Low-energy aluminium arrangements are a few percent of the structures they count. Random placements sit high relative to the basin-hopping minima. The search is a zeolite framework. It does not fill the open ASE, AGOX, and GMIN kit, and it does not contradict the sealed maps. A head-to-head would be one of these zeolites on their potential. It does not warrant a head-to-head on the Lennard-Jones preset.

Christiansen and Hammer, Journal of Chemical Physics 162, 184701 (8 May 2025), doi:10.1063/5.0268264, correct a universal potential by a Gaussian process on the potential's own embedding. In a global structure optimisation, CHGNet describes the "8" surface oxide on Cu(111) and prefers a structure the abstract calls more favorable than one in the density-functional literature. Sulfur adlayers on Cu(111), Ag(111), and Au(111) need the correction. MACE-MP0, SevenNet-0, and ORB-v2-only-MPtrj show the same kind of error. This precedes the silver--sulfur delta search filed as `pitfieldActiveDelta2026`, and the oxide is the system in `leeNara2026`. The note gives no Lennard-Jones energy and no water energy. It does not fill the open kit, and it does not warrant a head-to-head on LJ38 through LJ104 or on the hexamer.

Cite `rothGlycine2026`, `bengtssonZeolite2026`, `bengtssonZeoliteChemrxiv2026`, and `christiansenDelta2025`. The ChemRxiv key is the 5 February 2026 preprint of the Digital Discovery record.

## 2026-11-12 — BHSMS

Zhang, Cheng, Zhang, and Dai, Physical Chemistry Chemical Physics 28, 26341--26362 (4 November 2026), doi:10.1039/d6cp00638h, release BHSMS. The abstract says the package searches the global minimum of atomic and molecular clusters. The pieces it names are an improved basin hop, a structure relaxation, a similarity filter, a planarity check, and a constraint on molecular rotation. The interfaces it names include xTB, ORCA, and VASP. The tests it names are Au6, Au20, B8, B40, C20, C60, Be2O2, Si2O2, (CO2)3, (CO2)6, (NH3)4, (NH3)5, (H2O)5, (H2O)8, (HNO3)3(NH3)3, and (HNO3)3(NH3)3(H2O)2. The abstract gives no energy and no hit rate.

These authors already have the surface-supported package filed as `zhangSgmsc2026`, the AIMNet2 genetic search filed as `zhangGmmlp2026`, and the giant-cluster packages filed as `chengGmupc2026` and `chengGmscg2026`. BHSMS is the free-cluster basin hop. It does not name LJ38 through LJ104, and it does not name the water hexamer, so it does not contradict the Cambridge hit targets or the withdrawn hexamer hit rates. It does not fill the open ASE, AGOX, and GMIN kit. A comparison on (H2O)5, (H2O)8, or Au20 would need one shared potential, and the abstract does not name that potential. It does not warrant a head-to-head on the sealed Lennard-Jones maps or on the CREST hexamer table.

Cite `zhangBhsms2026`.

## 2026-11-12 — Release tags checked on 12 November

ASE tag 3.29.0, dated 21 June 2026, is still the newest tag. The master tip is still the 11 November 2026 merge. AGOX tag v3.11.1, dated 4 February 2026, is still the newest tag. The dev tip is still the 5 May 2026 ASE 3.28 import fix. The GOFEE page on the documentation site is titled as AGOX 3.11.2. The changelog on dev has an unreleased note and no 3.11.2 section, and the tag list has no 3.11.2. That banner is not a release. CREST's newest numbered release is still v3.0.2, and the master tip is still the 16 June 2026 CMake fix. pele is still v0.1.2, and that tag is still the tip, dated 12 October 2026. xtb v6.8.0, dated 5 November 2026, is still the newest release.

Pin the open arms to ASE 3.29.0, AGOX v3.11.1, CREST 3.0.2, and pele 0.1.2. Do not move the AGOX arm to 3.11.2. No bibliographic entry for this check: a tag date is not a DOI.

## 2026-11-12 — A reinforcement-learning search of Pd6Mo7

Ahmad, Bin Qamar, Farooq, and Chen, Next Materials 13, 103127 (October 2026), doi:10.1016/j.nxmate.2026.103127, search Pd6Mo7 with proximal policy optimisation on an embedded-atom potential. The abstract says no earlier global-optimisation study had resolved that cluster. Candidates are re-ranked with a MACE potential and with density-functional calculations. Those calculations find the sixth-ranked embedded-atom configuration to be the lowest structure. A molecular-dynamics run at 500 K keeps that structure compact for 200 ps.

Farooq and Chen are also authors of the embedded-atom search already filed as `mubeenDrLClusters2026`. That paper is Ag--Ni and Pt--Co. This one is Pd6Mo7. It gives no Lennard-Jones energy and no water energy, so it does not contradict the Cambridge hit targets or the withdrawn hexamer hit rates. The embedded-atom order is not the density-functional order. A head-to-head would be this cluster on one shared potential. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

Cite `ahmadPdmo2026`.

## 2026-11-12 — An agent-rewritten local optimiser in ASE

Woo, arXiv:2611.13143 (9 November 2026), runs an agent loop on algorithms in the Atomic Simulation Environment. One target rewrites an implementation so that it runs faster and returns the same results. The other redesigns the method so that a relaxation uses fewer force evaluations. On problems held out from the agent, the note says the best optimisers need 3.1 to 3.4 times fewer force evaluations than L-BFGS for a structure relaxation, and 4.6 to 17 times fewer than a standard climbing-image nudged elastic band. The record has no DOI.

The manuscript prints basin hopping on tag 3.29.0, including 1 of 12 on LJ55. This preprint is a local relaxation and a band calculation. It does not run that comparison, and it publishes no basin-hopping hit rate. ASE tag 3.29.0, checked again on 12 November 2026, is still the newest tag, and the master tip is still the 11 November 2026 merge. AGOX is still v3.11.1, CREST is still v3.0.2 with the 16 June 2026 master tip, pele is still v0.1.2, and xtb is still v6.8.0. This preprint does not report that count. A comparison that uses these optimisers has to be named as this local relaxation. Its force-call ratio is not the hop's hit rate.

Cite `wooAseOptimizers2026`. Keep the open arm on stock basin hopping in ASE 3.29.0.

## 2026-11-12 — GrowPAL

López-Castro, Ortiz-Chi, and Merino, Journal of Chemical Theory and Computation 20, 4939--4948 (2024), doi:10.1021/acs.jctc.4c00365, introduce GrowPAL. An interstitial addition builds a seed of \(n+1\) atoms from a cluster of \(n\) atoms. The abstract says the Lennard-Jones tests run through 80 atoms, and that the search finds the LJ38 minimum and the partially icosahedral LJ69 minimum with fewer local optimisations than the methods they compare. A deconstruction of the growth path names the forebear of a minimum. On Sutton-Chen clusters from 5 to 80 atoms the abstract reports three new lowest-energy forms. On boron clusters from 8 to 15 atoms it reports the known minima.

The manuscript sizes 38 and 55 sit inside that range, and so does 75. The abstract does not name LJ75, LJ98, or LJ104, and it gives no energy below the Cambridge values. A count of local optimisations is not the force-call hit rate. The three new forms are Sutton-Chen energies. They do not contradict the Cambridge Lennard-Jones targets or the withdrawn hexamer hit rates.

The repository that continues the search says the 2024 tests showed the growth strategy through 74 atoms, and that a later diversity-preserving selection recovers the reported Lennard-Jones minima through 130 atoms, including LJ75 through LJ78, LJ98, and LJ102 through LJ104. That statement is the repository, not the 2024 abstract. It names the reported minima, so it does not contradict the hit targets. A head-to-head is LJ38, LJ75, LJ98, and LJ104, at one relaxation budget, against this growth search. The growth step is not the manuscript's move library. No bibliographic entry for the repository: it has no verified DOI or arXiv id.

Cite `lopezCastroGrowpal2024`. Keep the Sutton-Chen forms out of the Lennard-Jones table. The open arms stay on ASE 3.29.0, AGOX v3.11.1, CREST 3.0.2, and pele 0.1.2. Those tags were unchanged on this check.

## 2026-11-12 — Carbon dioxide clusters, platinum--nickel, and a silver--copper chart

Ramteke and Jose, Journal of Chemical Information and Modeling 66, 2597--2609 (24 February 2026), doi:10.1021/acs.jcim.5c02782, build molecular clusters with a method they call LOGOS. A network proposes a binding site on a parent, and the daughter is relaxed in a molecular-electrostatic-potential feature space. The benchmark is carbon dioxide, with fewer than 30 molecules. The abstract says the structures match minimum-energy structures already reported.

The manuscript's molecular cluster is the water hexamer, on TIP4P and on GFN2-xTB. LOGOS does not report those energies, and it does not name LJ38 through LJ104, so it does not contradict the Cambridge hit targets or the withdrawn hexamer hit rates. GrowPAL already grows a cluster by adding atoms. LOGOS grows a molecular cluster by adding a molecule, on carbon dioxide. A comparison counts only if both sides relax on that carbon-dioxide surface. It does not warrant a head-to-head on the sealed maps or on the CREST table.

Usman and Chen, Journal of Nanoparticle Research 28, 182 (27 June 2026), doi:10.1007/s11051-026-06698-8, search platinum--nickel nanoclusters with proximal policy optimisation on an embedded-atom potential. MACE reoptimises the candidates. Density-functional energies are used to judge the global minimum. A molecular-dynamics run at 500 K follows. Chen is an author of `mubeenDrLClusters2026` and of `ahmadPdmo2026`. Those searches are silver--nickel, platinum--cobalt, and Pd6Mo7. This one is platinum--nickel. The abstract says a classical structure search converges slowly. It gives no basin-hopping hit rate and no Lennard-Jones energy. It does not contradict the Cambridge hit targets or the withdrawn hexamer hit rates. A head-to-head would be one of these platinum--nickel clusters on the embedded-atom surface. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

Settem, Telari, Tinti, Ferrando, and Giacomello, Nanoscale 18, 19082--19093 (2026), doi:10.1039/d6nr01194b, also arXiv:2603.23442 (24 March 2026), map 38-atom silver--copper nanoalloys. Parallel tempering molecular dynamics samples the equilibrium distribution, and a machine-learning map sorts the configurations. The chart is a finite-temperature survey across composition. The abstract gives no zero-temperature energy. The arXiv record has no DOI line and no journal-ref line. The DOI, the volume, and the pages were read from the Crossref record, and that record names the same five authors. The 38 in that chart counts silver and copper atoms. It is not the Lennard-Jones truncated octahedron. The mizopl deposit already on file claims lower Gupta energies at 55 atoms. This paper does not replace that note, and it does not contradict the Cambridge Lennard-Jones energies. A finite-temperature silver--copper chart is not the sealed LJ38 map.

Cite `ramtekeLogos2026`, `usmanPtni2026`, and `settemAgcu2026`.

## 2026-11-12 — Basin hopping on packings, and shells on a narrow well

Kravatskiy, Khrulkov, and Oseledets, arXiv:2602.10233 (10 February 2026), evolve an initialiser, a local improvement, and a perturbation, and iterate those operators as basin hopping. The tests are hexagon packing, an autocorrelation inequality, and spherical codes. On spherical codes the abstract says the program lowers the best-known maximum cosine for the majority of 90 codes, with a relative improvement up to 2.4 percent. The potential is not Lennard-Jones. A spherical code is not the Thomson problem filed as `amoreThomson2026`. The note does not prove a minimum at 38 atoms or beyond, so the sentence that leaves those sizes unproved still stands.

Barrón Romero, Pesquisa e Docência em Ciências Exatas e Naturais, pages 48--65 (27 June 2026), doi:10.37572/edart_2706261094, is the next chapter after `barronRomeroLennardJones2026`. The landing page calls the structures nano vehicles: shells of particles around a small core, on wells whose valley is narrower than a Lennard-Jones 12-6 well. The page says the shells remain minima when that well is varied. It gives no Cambridge energy. The sizes 38, 55, 75, 98, and 104 are not named. The Cambridge hit targets stand.

Cite `kravatskiyImprovEvolve2026` and `barronRomeroShells2026`. No head-to-head at the manuscript sizes. ASE tag 3.29.0, AGOX tag v3.11.1, CREST v3.0.2, pele v0.1.2, xtb v6.8.0, and the GMIN page of 17 March 2022 were unchanged on this check.

## 2026-11-13 — Quantum annealing on LJ13, LJ20, LJ25, and LJ38

Fiorentino and Marzari, arXiv:2606.03405 (2 June 2026), anneal a path-integral molecular-dynamics trajectory. On Lennard-Jones clusters the reference energies are the Cambridge Cluster Database, and the note says a lower structure could still be found. The scored sizes are 13, 20, and 25 atoms, and the 38-atom cluster. Unpinned simulated annealing and unpinned quantum annealing leave LJ38 unsolved in runs out to \(10^{6}\) steps. A replica-pinned variant reaches the reference minimum. They compare that variant with Wales and Doye: about 80 percent success on LJ38 in about 5000 local minimisations, against a comparable success with 32 replicas and 40 local optimisation rounds, one round every \(10^{4}\) steps. They call the comparison qualitative, because one side is Monte Carlo and the other is molecular dynamics. They also call the icosahedral 55-atom cluster easy. They do not name LJ75, LJ98, or LJ104, and they give no energy below the Cambridge values.

The manuscript's LJ38 map puts the recommended hop on the published truncated octahedron. This preprint does not report a lower potential energy, so it does not contradict the Cambridge hit targets. The 80 percent figure is their citation of Wales and Doye, not a printed anneal count. The article prints the LJ38 hit count. A head-to-head on LJ38 has to charge the force calls the hop charges. Their count of local optimisation rounds is not that budget. Do not import the probabilities into the hit table.

Cite `fiorentinoQuantumAnnealing2026`.

## 2026-11-13 — Minima hopping on magic-size gold

Rahmatizad Khajehpasha, Safa, Eyvazi, Krummenacher, and Goedecker, arXiv:2601.10434 (15 January 2026), search paths among cuboctahedra, Ino's decahedra, and icosahedra for Au55, Au147, Au309, and Au561 on a machine-learned potential. Minima hopping finds low-symmetry minima. The abstract says some of the new global minima for Au309 and Au561 lie up to 2.8 eV below global minima reported earlier. The same note says an icosahedron is the ground state of a magic-size Lennard-Jones cluster and is not the ground state of these gold clusters.

Safa, Rahmatizad Khajehpasha, and Goedecker already search ionized gold from 22 to 100 atoms, filed as `safaGoldIons2026`. This preprint is the neutral magic sizes, and 309 and 561 sit outside that range. The 2.8 eV gaps are gold energies on their potential. They are not Cambridge Lennard-Jones energies, so they do not contradict the hit targets or the withdrawn hexamer hit rates. A head-to-head would be Au309 or Au561 on that potential. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

Cite `rahmatizadGold2026`.

## 2026-11-13 — A charge-state search of NaPb12

Guevara-Vela, Rodríguez-Kessler, Muñoz-Castro, and Rocha-Rinza, The Journal of Physical Chemistry A 130(46), 9294--9303 (published online 8 November 2026; print 19 November 2026), doi:10.1021/acs.jpca.6c05536, search NaPb12. The abstract says a global structure search, followed by a density-functional refinement, puts a crown on the neutral cluster, an endohedral sodium on the monoanion, and an exohedral sodium on the dianion.

Rodríguez-Kessler and Muñoz-Castro are authors of the adaptive basin hop filed as `carmonaAbhDft2026` and of the boron-cluster preprints. This paper does not name that hop, and it does not name LJ38 through LJ104 or the water hexamer. It does not contradict those counts. A head-to-head would be NaPb12 on one shared surface. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST table.

Cite `guevaraVelaNapb2026`.

## 2026-11-13 — A refit of GFN2-xTB for liquid water

Nikolaeva, Kulik, and Stein, ChemRxiv (21 October 2026), doi:10.26434/chemrxiv.15010774/v1, reparameterize GFN2-xTB for aqueous electrolytes. The abstract says the default parameters overestimate the density of liquid water and of aqueous sodium chloride, and underestimate the sodium--water distance. They fit a reduced parameter set to cluster and periodic revPBE0-D3 data, first for hydrogen and oxygen, then for sodium. The abstract says the new parameters improve those densities and move the hydration distance into the experimental range. The fit is not a search for the hexamer, and the abstract gives no hexamer energy.

The hexamer table is unmodified GFN2-xTB in xtb 6.7.1. This preprint is a different parameter set, aimed at liquid densities. It does not recompute the withdrawn hexamer hit rates. The manuscript does not print a table of \(1\times 10^{-7}\) Eh gaps, so it does not contradict those numbers. It does contradict any reading in which a refit of GFN2 for liquid water is the surface in that table. Keep the table on 6.7.1. Do not start a new CREST search on the refit.

Cite `nikolaevaGfn2Water2026`.

## 2026-11-13 — Journal version of the TIP4P water-cluster search

Bhatt, Chacko, Bijewar, and Nagare, The European Physical Journal B 98, 31 (2025), doi:10.1140/epjb/s10051-025-00881-x, is the journal version of the preprint already filed as `bhattWaterClusters2024`. The arXiv record still has no journal-ref line. The DOI, the volume, and the article number were read from the Crossref record, and that record names the same four authors. The landing page says the search is an artificial bee colony, optimised first with TIP4P, then at least ten of the lowest structures relaxed with density functional theory. It says they found new lowest-energy structures for every size from 2 to 20 molecules, against structures reported earlier.

The earlier note said the hexamer is outside the list of sizes where stacked pentagonal and cage-like structures lie below the stacked cubes. That list was the stacked-cube comparison. The journal sentence covers every size from 2 to 20, including the hexamer. It still does not quote a TIP4P energy below the Wales--Hodges minima, and it does not report the withdrawn hexamer hit rates. The new structures are the density-functional relaxations. Keep TIP4P, GFN2-xTB, and that density functional apart. Leave the CREST table on GFN2-xTB.

The key `bhattWaterClusters2024` now carries the journal DOI beside the arXiv id.

## 2026-11-13 — Coupled-cluster energies of small water clusters

Petty, Fowler, Ryu, Glick, Rock, Wang, Tschumper, and Shields, The Journal of Physical Chemistry A 129, 9291--9302 (2025), doi:10.1021/acs.jpca.5c04923, benchmark relative energies of water clusters from the trimer through the heptamer. The geometries are a CCSD(T):MP2 many-body optimisation. The reference single points are CCSD(T)-F12b. Those structures then test DLPNO-CCSD(T). Rock and Tschumper are authors of the argon-tagged hexamer already filed as `rockArgonHexamer2026`.

The abstract does not report the withdrawn hexamer hit rates, and it does not quote a TIP4P energy or a GFN2-xTB energy. A CCSD(T)-F12 ranking is another surface. Cite `pettyWaterClusters2025` beside the water section. Leave the CREST table on GFN2-xTB with xtb 6.7.1. A comparison counts only if both sides use these coupled-cluster geometries.

## 2026-11-13 — Quantum heat capacity on MB-pol

Hernández-Rojas, Calvo, and Wales, The Journal of Physical Chemistry Letters 17, 9231--9236 (2026), doi:10.1021/acs.jpclett.6c02032, study melting of water clusters on MB-pol. The abstract says the databases hold more than 800000 local minima for the 20-molecule cluster. Quantum effects change the main canonical melting features only weakly, and they suppress premelting. The octamer develops a convex intruder on the quantum microcanonical caloric curve that is absent classically.

These authors already surveyed the hexamer and the octamer on MB-pol and on TIP4P/2005, filed as `hernandezRojasWater2026`. This paper is the heat capacity. It does not report a new global minimum, a TIP4P energy, or the withdrawn hexamer hit rates. Cite `hernandezRojasMelting2026` beside that landscape paper. An MB-pol caloric curve is not a water-hexamer motif count. The manuscript does not print one.

## 2026-11-13 — Gupta searches at 38, 55, and 98 atoms

Wu, Lin, He, Chen, and Shi, Nanoscale 18, 14001--14012 (2026), doi:10.1039/d6nr01123c, compare the Gupta, Sutton-Chen, and Finnis-Sinclair potentials for Pt--Cu clusters at 13, 23, and 38 atoms. The abstract calls the search CDE. At 13 atoms the three potentials meet on one icosahedron. In their density-functional comparison the Gupta and Sutton-Chen candidates are nearly degenerate, and the Finnis-Sinclair candidate lies 0.665 eV higher. At 38 atoms a Sutton-Chen Pt19Cu19 structure is the lowest of the single points they report, and Finnis-Sinclair reaches a different compact basin. They say the empirical ranking and the density-functional ranking do not collapse into one order.

The 38 in that comparison counts platinum and copper atoms. It is not the Lennard-Jones truncated octahedron. The 0.665 eV gap is a Pt--Cu density-functional difference. It does not contradict the Cambridge LJ38 energy. A head-to-head would be Pt--Cu at one of these sizes, on one of the three potentials, and not on LJ38.

Wu and Zhang, Journal of Nanoparticle Research 27, 205 (2025), doi:10.1007/s11051-025-06399-8, compare two Gupta parameter sets for Co--Pt. The landing page says the optimisations cover 38-atom clusters, 98-atom clusters, and part of the 147-atom series, with an adaptive immune optimisation algorithm. At 98 atoms one parameter set favours truncated octahedra and Leary tetrahedra. The other favours Leary tetrahedra and icosahedra. Those sizes are Co--Pt on the Gupta potential. They do not contradict the Cambridge Lennard-Jones energies. A head-to-head would be Co--Pt on one Gupta parameter set, against that immune optimisation, and not on LJ38 or LJ98.

Tsasse, Keyampi, Nana, and Zekeng, SPIN 15, 2550014 (2025), doi:10.1142/s2010324725500146, minimise molybdenum clusters on the Gupta potential and on the Sutton-Chen potential by quenching molecular dynamics. The abstract says most structures agree in point group, and that the dimer matches experiment. It gives no Lennard-Jones energy and no water energy. A head-to-head would be a molybdenum cluster on one of those potentials. It does not warrant a head-to-head on the Lennard-Jones preset.

Yusuf, Duan, Chen, Ouyang, and Wang, Physical Chemistry Chemical Physics (2026), doi:10.1039/d6cp02742c, run molecular dynamics of 55-atom pure and bimetallic copper, silver, and gold clusters on the Gupta potential. The abstract is a melting study. The record has no volume or pages yet. The 55-atom cluster is a noble-metal cluster, not the Lennard-Jones icosahedron. The abstract does not report a new global-minimum energy. It does not contradict the Cambridge energy at 55 atoms, and it does not warrant a head-to-head on the hop.

Cite `wuPtcu2026`, `wuCopt2026`, `tsasseMolybdenum2025`, and `yusufGuptaMelting2026`.

## 2026-11-13 — Ordering and gold searches away from the preset

Neumann, Margraf, Telari, Reuter, and Bruix, The Journal of Chemical Physics 164, 074104 (2026), doi:10.1063/5.0304275, add an optimal-exchange step to a global optimisation of PtAu nanoparticles. The abstract says the lowest chemical ordering changes the preferred shape, from high symmetry in the pure particles to distorted shapes at intermediate composition. The energy is an empirical surrogate. Telari is an author of the silver--copper chart filed as `settemAgcu2026`. This paper is platinum--gold. It gives no Lennard-Jones energy. A head-to-head would be a PtAu particle on that surrogate. It does not warrant a head-to-head on LJ38.

Elsborg, Hovmand, and Bhowmik, ACS Materials Au 6, 696--704 (2026), doi:10.1021/acsmaterialsau.5c00224, train a reinforcement-learning agent to swap atoms on a fixed icosahedron. The abstract says the agent recovers a previously established Ag--Au ground state, and that the same policy can be tried at an unseen size. The shape is held fixed. This is not the manuscript's geometric move library. It does not contradict the Cambridge hit targets, and it does not warrant a head-to-head on the Lennard-Jones preset.

Rodríguez-Kessler, Rodríguez-Domínguez, and Muñoz-Castro, Journal of Nanoparticle Research 28, 59 (2026), doi:10.1007/s11051-026-06580-7, search Pt\(_n\)V\(^-\) by basin hopping, for \(n\) from 1 to 13, and relax the candidates with density functional theory. The landing page names a \(C_{3v}\) pyramid as the global minimum of Pt\(_{10}\)V\(^-\). These authors already have the doped-cluster searches on file. This one is platinum--vanadium. It gives no Lennard-Jones energy and no water energy. A head-to-head would be this anion on one shared surface. It does not warrant a head-to-head on the sealed maps.

Aguado, Álvarez-Zapatero, Kostko, and von Issendorff, Nature Communications 17, 5099 (2026), doi:10.1038/s41467-026-71649-9, assign structures of gold cluster anions from 17 to 69 atoms. The abstract says extensive structural searches, then a comparison of measured and simulated photoelectron spectra. Many of the structures are highly symmetric. The searches are gold anions. They do not contradict the Cambridge hit targets or the withdrawn hexamer hit rates. A head-to-head would be one of these anions. The minima-hopping gold papers already on file use other sizes and another potential.

Li, Wang, Tian, Yang, Lei, Xu, Xu, and Gu, RSC Advances 16, 17470--17479 (2026), doi:10.1039/d5ra09961g, report an octahedral Au32 cage beside the icosahedral Au32 fullerene. The abstract says the cage can hold up to four extra gold atoms, and that a scan over the elements finds 30 stable hollow cages of that symmetry, including gold, silver, copper, boron, and silicon. It does not describe a basin hop, and it gives no Cambridge energy. Keep the cage out of the Lennard-Jones table. No head-to-head at the manuscript sizes.

Cite `neumannPtAu2026`, `elsborgOrdering2026`, `rodriguezKesslerPtv2026`, `aguadoGoldAnions2026`, and `liAu32Cage2026`.

## 2026-11-13 — A survey, iridium clusters, and sulfur-dioxide water

Sanchez Alvarez and Calaminici, Journal of Computational Chemistry 46, e70243 (2025), doi:10.1002/jcc.70243, review global optimisation of molecular structures. The abstract covers conformations, crystal polymorphs, reaction pathways, and cluster structure prediction, and it separates stochastic methods from deterministic ones. It gives no Lennard-Jones hit rate and no water-hexamer count. Cite `sanchezAlvarezReview2025` as the survey. It does not contradict the withdrawn hexamer hit rates or the Cambridge energies, and it does not warrant a new head-to-head.

Gong, Liu, Shen, Dong, Liu, Yuan, and Lu, Crystals 16, 243 (2026), doi:10.3390/cryst16040243, search iridium clusters from 9 to 30 atoms with CALYPSO. The abstract says the Lennard-Jones potential is then used to compute the binding energy. Those energies belong to the iridium clusters. They are not the Cambridge Lennard-Jones minima. The search stops at 30 atoms, so 38, 55, 75, 98, and 104 are absent. Cite `gongIridium2026`. Keep the binding energies out of the Lennard-Jones table. No head-to-head at the manuscript sizes.

Modak and Chaudhury, Journal of the Indian Chemical Society 103, 102611 (2026), doi:10.1016/j.jics.2026.102611, title a gradient-directed parallel tempering strategy for global optimisation, applied to sulfur dioxide water clusters. The Crossref record gives the title, the volume, the issue, and the page, and no energy. The clusters contain sulfur dioxide. They are not the bare hexamer. The title does not contradict the withdrawn hexamer hit rates. A comparison, if it is run, is one of their sulfur dioxide water clusters. Do not retarget the CREST table.

Cite `modakSulfurDioxide2026`.

## 2026-11-13 — A diffusion search on a supported platinum cluster

Rønne, Vegge, and Bhowmik, arXiv:2510.13448 (15 October 2025), introduce GO-Diff. A diffusion model is trained from scratch on the energy function, with no prior structures and no relaxation inside the generator. The tests use MACE-MP0. One task places a platinum addatom on a stepped platinum surface. The other searches for a platinum heptamer on Pt(111). They compare that search with random structure search. GO-Diff finds the heptamer within 2560 energy evaluations. A model transferred from the addatom task finds it in 7 of 8 runs, at about 600 evaluations on average. The note cites basin hopping and does not run it. The record has no DOI.

The heptamer is a supported platinum cluster on MACE-MP0. It is not LJ38 through LJ104, and it is not the water hexamer, so the note does not contradict the Cambridge hit targets or the withdrawn hexamer hit rates. An energy evaluation on MACE-MP0 is not the force-call count the hop charges. A comparison, if it is run, is the supported heptamer against random structure search. It does not warrant a head-to-head on the sealed Lennard-Jones maps or on the CREST table.

Cite `ronneGoDiff2025`.

## 2026-11-13 — RPA+rSE geometries leave the hexamer spacing almost unchanged

Tahir, Shang, and Ren, arXiv:2505.07357 (12 May 2025), give analytical gradients for the renormalized single-excitation correction on top of the random-phase approximation. On water hexamers the energy difference between the low-energy isomers is almost unchanged when the geometries change from RPA to RPA+rSE. On the WATER27 set the mean absolute error of RPA+rSE falls from 0.91 kcal/mol on RPA geometries to 0.70 kcal/mol on RPA+rSE geometries. The record has no DOI.

These authors already relaxed water clusters with RPA forces, filed as `tahirRpaWater2024`. That preprint said the hexamer does not show the reordering they report for the 25-molecule cluster. This letter is the gradient of the correction, and the hexamer spacing stays almost the same. It does not report the withdrawn hexamer hit rates, and it does not quote a TIP4P energy or a GFN2-xTB energy. Cite `tahirRpaRse2025` beside that preprint. Leave the CREST table on GFN2-xTB with xtb 6.7.1.

## 2026-11-13 — Confined Lennard-Jones melting at 55 and 147 atoms

Rocha, Dias, and Costa, Physical Review E 112, 014112 (2025), doi:10.1103/n6vd-ttx4, also arXiv:2502.00999, use parametric curves of the microcanonical entropy to classify phase transitions. One example is a Lennard-Jones cluster confined to a sphere. The sizes in that example are 55 and 147 particles. The quantities they report are a transition temperature and a latent heat. The low-temperature solid they describe is the Mackay icosahedron. The paper does not quote a Cambridge potential energy.

The 55-atom cluster is confined. It is not the free LJ55 minimum used as a hit target. The 147-atom cluster is outside the manuscript sizes. This does not contradict the Cambridge energies, and a melting temperature is not a hop hit rate. No head-to-head at the manuscript sizes.

Cite `rochaInflection2025`.

## 2026-11-13 — Girifalco fullerenes, an interface hop, and a crystal-search platform

Ren, Liang, Chen, and Wang, The Journal of Physical Chemistry Letters 16, 5855--5861 (2025), doi:10.1021/acs.jpclett.5c01355, search fullerene clusters with unbiased fuzzy global optimisation on the Girifalco potential. The cluster size runs from 11 to 400 molecules, and the fullerene size runs through C28, C36, C40, C60, C76, C84, and C96. Against the literature for (C60)N with N at most 150, they report new structures of lower energy at 129, 138, and 145 molecules.

Chen, Liang, Chen, and Wang already search (C60)N on the PPR surface, filed as `chenFullerene2026`. This letter is the Girifalco potential. The 129, 138, and 145 count fullerene molecules. They are not Lennard-Jones atoms, so the new energies do not contradict the Cambridge hit targets or the withdrawn hexamer hit rates. Keep them out of the Lennard-Jones table. A comparison, if it is run, is (C60)N on the Girifalco potential.

Chou, Patel, Amsler, and Wolverton, Physical Review Materials 9, 113801 (2025), doi:10.1103/zg25-qf5p, adapt minima hopping to tilt grain boundaries in SrTiO3. An empirical search proposes candidates, and density-functional calculations refine the lower ones. The abstract says the search finds more stable interfacial structures than earlier genetic-algorithm studies of several of those boundaries. The limitation they name is a Buckingham potential. The system is an oxide interface. It does not report a Lennard-Jones energy or a water energy. A head-to-head would be one of those grain boundaries. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST table.

Song, She, Song, Shi, Xuan, and Cao, Computational Materials Science 275, 115049 (2026), doi:10.1016/j.commatsci.2026.115049, also arXiv:2604.21401, release GEWUM. The platform runs selective random structure search with universal machine-learning potentials. The case studies are Al--Sc--N, a P-62c phase of U3Si5, and ThH10 at 150 GPa. The selective-search paper is already filed as `songSelectiveSearch2026`. GEWUM is the workflow. The tests are crystals. They do not contradict the Cambridge hit targets or the withdrawn hexamer hit rates.

Cite `renGirifalco2025`, `chouInterface2025`, and `songGewum2026`.

## 2026-11-13 — The ASE tip moved, and the release tags did not

ASE tag 3.29.0, dated 21 June 2026, is still the newest tag. The master tip moved on 13 November 2026 to a merge of a GUI performance branch. That commit does not change basin hopping, and it is not a release. AGOX tag v3.11.1, dated 4 February 2026, is still the newest tag. The dev tip is still the 5 May 2026 import fix for ASE 3.28. CREST's newest numbered release is still v3.0.2, and the master tip is still the 16 June 2026 CMake fix. pele is still v0.1.2, dated 12 October 2026. xtb v6.8.0, dated 5 November 2026, is still the newest release.

Pin the open arms to ASE 3.29.0, AGOX v3.11.1, CREST 3.0.2, and pele 0.1.2. No bibliographic entry for this check: a tag date is not a DOI.

## 2026-11-13 — New lowest-energy silicon clusters at four sizes

Salazar-Barrientos, McCabe, Cummings, Rocha-Rinza, and Guevara-Vela, Theoretical Chemistry Accounts 145, 76 (17 August 2026), doi:10.1007/s00214-026-03329-2, search medium silicon clusters with a genetic algorithm on machine-learned potentials, then reoptimise candidates at PBE0/def2-TZVP and score them with DLPNO-CCSD(T). The potentials were trained on TPSSh/def2-TZVP and on r2SCAN-D3/def2-TZVP. The abstract says the workflow finds new lowest-energy structures for Si18, Si20, Si30, and Si32. The gap from the previously reported minimum shifts by 0.1 to 5.4 kcal/mol between cc-pVDZ and cc-pVTZ, and the Si20 gaps are 14.7 and 11.5 kcal/mol. That shift does not change the order. Density-functional candidates for Si17, Si22, Si23, and Si29 sit up to 20 kcal/mol above the literature minima once the correlated energies are used. The search files are doi:10.5281/zenodo.19494378.

Shukla already builds Stillinger--Weber silicon from 32 to 60 atoms, filed as `shuklaSilicon2026`. These four new structures are not Stillinger--Weber energies, and they are not Cambridge Lennard-Jones energies. They do not contradict the hit targets or the withdrawn hexamer hit rates. A head-to-head is Si18, Si20, Si30, and Si32 on the DLPNO-CCSD(T) ranking. The Stillinger--Weber comparison stays the one already asked for. Keep the silicon energies out of the Lennard-Jones table.

Cite `salazarSilicon2026` and `guevaraVelaSiliconData2026`.

## 2026-11-13 — Doped silicon isomers

Liu, Yang, Hao, Yang, and Wu, International Journal of Quantum Chemistry 126, e70193 (17 April 2026), doi:10.1002/qua.70193, search AgSi\(_n^-\) for \(n\) from 3 to 20 with a global search at mPW2PLYP. Through ten silicon atoms the silver sits on the surface of the pure silicon cluster. From eleven silicon atoms the silver replaces one silicon atom in the pure Si\(_{n+1}\) structure. The abstract compares the simulated photoelectron spectra with experiment. It gives no Lennard-Jones energy and no water energy.

Borshch, Condensed Matter and Interphases 28, 376--387 (22 September 2026), doi:10.17308/kcmf.2026.28/13966, proposes a modification of the Wade--Mingos rule for silicon clusters that enclose a fourth-period metal. The demonstration is MeSi\(_{15}^-\) with Me = Sc or V, at four density functionals, compared with an experimental photoelectron spectrum. The abstract does not name basin hopping. It gives no Lennard-Jones energy.

Neither paper contradicts the Cambridge hit targets or the withdrawn hexamer hit rates. A head-to-head would be AgSi\(_n^-\) on mPW2PLYP, or MeSi\(_{15}^-\) on one of the four functionals. Neither warrants a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

Cite `liuSilverSilicon2026` and `borshchSiliconMetal2026`.

## 2026-11-13 — Nickel clusters by basin hopping, and two small clusters by active learning

Saha, University of Illinois Chicago (15 July 2026), doi:10.25417/uic.32991926, searches nickel clusters from 2 to 150 atoms by basin hopping on a Gaussian approximation potential. The abstract says the search returns low-energy candidates at 149 sizes and compares them with structures reported earlier. It does not say those candidates lie below the earlier reports, and it gives no Lennard-Jones energy.

Wen, Jiang, Li, Zhang, and Wang, The Journal of Chemical Physics 165, 094301 (1 September 2026), doi:10.1063/5.0349333, test three uncertainty estimates for a graph network, then use Monte Carlo dropout to drive active learning. The cluster tests are Ta\(_2\)N\(_3^-\) and LaSi\(_{24}\). The abstract reports an error on the potential, not a new global-minimum energy.

Neither contradicts the Cambridge hit targets or the withdrawn hexamer hit rates. A head-to-head would be one nickel size on that Gaussian approximation potential, or Ta\(_2\)N\(_3^-\) or LaSi\(_{24}\) on the surface they train. Neither fills the open ASE, AGOX, and GMIN kit, and neither warrants a head-to-head on the Lennard-Jones preset or on the CREST table.

Cite `sahaNickel2026` and `wenClusterUncertainty2026`.

## 2026-11-13 — Allegro on the same grain boundaries, and Ag--Pd with Ag--Cu

Chou, Wang, Yang, van Aken, Perry, Kozinsky, and Wolverton, npj Computational Materials 12, 374 (15 July 2026), doi:10.1038/s41524-026-02214-7, run minima hopping with the Allegro potential on SrTiO\(_3\) tilt grain boundaries. Chou and Wolverton already search those boundaries with a Buckingham potential, filed as `chouInterface2025`. This paper names the \(\Sigma 3(112)[110]\) boundary and checks the \(\Sigma 5(310)[001]\) boundary against experiment. The potential is Allegro. It does not report a Lennard-Jones energy or a water energy. It does not fill the open ASE basin-hopping arm. A head-to-head would be one of those grain boundaries on Allegro. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST table.

Mubeen and Chen, Surfaces and Interfaces 98, 110424 (October 2026), doi:10.1016/j.surfin.2026.110424, title a dual proximal-policy search, on empirical potentials, for the global minimum of Ag--Pd and Ag--Cu nanoalloys. The Crossref record gives the title, the volume, and the page, and no energy. Mubeen and Chen already search Ag--Ni and Pt--Co, filed as `mubeenDrLClusters2026`. Settem and co-workers already map 38-atom Ag--Cu at finite temperature, filed as `settemAgcu2026`. This record is Ag--Pd and Ag--Cu, and it does not quote a Cambridge Lennard-Jones energy, so it does not contradict the hit targets or the withdrawn hexamer hit rates. A head-to-head would be Ag--Pd or Ag--Cu on the empirical potential the title names. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

Cite `chouAllegro2026` and `mubeenAgpd2026`.

## 2026-11-13 — Two differential-evolution toolkits for metal clusters

Wu, He, and Lin, Journal of Chemical Information and Modeling 66, 1950--1954 (4 February 2026), doi:10.1021/acs.jcim.5c02790, release a C++ toolkit for collaborative differential evolution. Three subpopulations split exploration, exploitation, and balance. The case studies are Pt--Pd, Cu--Au, and monometallic platinum. The abstract says the search converges 50 to 100 percent faster than the conventional methods in that comparison, and that the runs are more stable.

The same three authors, Nanoscale 17, 26892--26906 (2025), doi:10.1039/d5nr03763h, describe adaptive multi-strategy differential evolution. Three populations again share exploration, exploitation, and diversity. The abstract says the search is faster and more stable than the traditional algorithms they compare, and that it reaches a lower energy on those tests. The clusters they then analyse are Pt--Ni, from 3 to 12 atoms and at the magic sizes 13, 19, and 23.

Wu, Lin, and He are also authors of the Pt--Cu potential comparison already filed as `wuPtcu2026`, whose abstract calls that search CDE. This note is the toolkit paper under the same name. It does not replace that ranking of Gupta, Sutton-Chen, and Finnis-Sinclair. The adaptive paper is a second algorithm, on Pt--Ni. Usman and Chen already search platinum--nickel with a policy gradient, filed as `usmanPtni2026`. Tang and co-workers already say another search beats plain differential evolution on Au--Cu, filed as `tangAucur2026`. Neither new abstract names LJ38 through LJ104 or the water hexamer, and neither quotes a Cambridge energy, so neither contradicts the hit targets or the withdrawn hexamer hit rates. A convergence speed is not the force-call hit rate. A comparison would be Pt--Pd, Cu--Au, platinum, or Pt--Ni on the potential that code uses. Neither warrants a head-to-head on the Lennard-Jones preset or on the CREST hexamer table, and neither fills the open ASE, AGOX, and GMIN kit.

Cite `wuCde2026` and `wuAmsde2025`.

## 2026-11-13 — Global minima of platinum-doped and ruthenium-doped silicon

Guevara-Vela, Rodríguez-Kessler, Muñoz-Castro, and Rocha-Rinza, Physical Chemistry Chemical Physics 28, 11107--11116 (2026), doi:10.1039/d6cp00681g, search neutral and anionic PtSi\(_n\) for \(n\) from 2 to 11. A genetic algorithm proposes the candidates, and PBE0/def2-TZVP refines them. The abstract reports the lowest structure at each size and the platinum coordination.

Lu, The Journal of Physical Chemistry A 130, 670--681 (8 January 2026), doi:10.1021/acs.jpca.5c08131, assigns RuSi\(_n\) for \(n\) from 13 to 17. Anion photoelectron spectra at 266 nm give vertical detachment energies from 2.87 to 3.28 eV, and the calculated values differ from experiment by less than 0.11 eV. The global minima come from CALYPSO and ABCluster, refined at B3LYP/def2-TZVPD, with DLPNO-CCSD(T) single points. The abstract names anionic RuSi\(_{17}^-\) and neutral RuSi\(_{14}\) as the compact magic sizes. The motif is a ruthenium atom inside a distorted bicapped pentagonal prism.

Guevara-Vela and Rocha-Rinza are authors of the pure-silicon search already filed as `salazarSilicon2026`, which reports new minima at Si18, Si20, Si30, and Si32. Shukla already builds Stillinger--Weber silicon from 32 to 60 atoms, filed as `shuklaSilicon2026`. Liu and co-workers already search AgSi\(_n^-\), filed as `liuSilverSilicon2026`. These two papers are platinum-doped and ruthenium-doped, and both stop at or below 17 silicon atoms. They give no Lennard-Jones energy and no Stillinger--Weber energy. The 0.11 eV figure is a detachment-energy residual, not a Cambridge gap. They do not contradict the Cambridge hit targets, the Salazar gaps, or the withdrawn hexamer hit rates. A head-to-head would be PtSi\(_n\) on PBE0, or RuSi\(_n\) on the B3LYP ranking with the coupled-cluster single points. ABCluster is the microsolvation code already named beside CREST in `lauriaComplax2026`. This use is ruthenium-doped silicon. Neither paper warrants a head-to-head on the Lennard-Jones preset, on the Stillinger--Weber comparison, or on the CREST hexamer table.

Cite `guevaraVelaPtsi2026` and `luRutheniumSilicon2026`.

## 2026-11-13 — A modified basin hop on Y@Cu15

Rodríguez-Kessler and Muñoz-Castro, Physical Chemistry Chemical Physics 28, 13118--13124 (2026), doi:10.1039/d6cp00667a, search Y@Cu\(_{15}\) with a modified basin hop. The abstract reports a yttrium atom inside a \(C_{2v}\) cage of fifteen copper atoms. The interaction energy of that encapsulation is \(-220.4\) kcal/mol.

These authors already have the doped-cluster basin hops on file, including Pt\(_n\)V\(^-\) as `rodriguezKesslerPtv2026`. This cluster is yttrium in copper. The interaction energy is not a Cambridge Lennard-Jones energy, and the note gives no water energy, so it does not contradict the hit targets or the withdrawn hexamer hit rates. It does not fill the open ASE, AGOX, and GMIN kit. A head-to-head would be Y@Cu\(_{15}\) on the surface used for that hop. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

Cite `rodriguezKesslerYcu2026`.

## 2026-11-13 — CREST on a cut-out binding pocket

Fellinger, Sappl, Szabadi, Merget, Schleifer, and Langer, Journal of Chemical Information and Modeling 66, 3432--3436 (23 March 2026), doi:10.1021/acs.jcim.6c00569, release AutoPocket2CREST. The workflow finds the ligand in a protein complex, cuts a pocket around it, can freeze the backbone, and hands that pocket to CREST. The abstract says the sampling is semiempirical and is aimed at the bound ligand.

The hexamer comparison is a bare cluster at GFN2-xTB in xtb 6.7.1, against CREST 3.0.2. This workflow does not report the withdrawn hexamer hit rates. The manuscript does not print a table of \(1\times 10^{-7}\) Eh gaps. It does not mention a user seed, so the sentence that CREST 3.0.2 exposes no seed still stands. A pocket around a bound ligand is not the bare hexamer. Leave the CREST table on 3.0.2. It does not warrant a head-to-head on that table.

Cite `fellingerAutopocket2026`.

## 2026-11-14 — Gupta ordering of a 55-atom icosahedron, and copper--palladium at 19 atoms

Eryürek and Garip, Physica Scripta 100, 035406 (12 February 2025), doi:10.1088/1402-4896/adb10e, search the chemical ordering of 55-atom Au\(_N\)Al\(_{(N-42)}\)Ni\(_{13}\) nanoalloys. The geometry is a Mackay icosahedron. Monte Carlo basin hopping on the Gupta potential relaxes the ordering. In the lowest structures the nickel atoms occupy the icosahedral core, and gold and aluminium stay on the surface. The abstract identifies Au\(_{17}\)Al\(_{25}\)Ni\(_{13}\) as the lowest mixing energy at the Gupta level. The nickel core is under compression.

The 55 in that search counts gold, aluminium, and nickel. It is not the Lennard-Jones icosahedron. The mixing energy is a Gupta energy, so it does not contradict the Cambridge energy at 55 atoms, or the withdrawn hexamer hit rates. The shape is held fixed, so the search is the ordering. It does not fill the open ASE, AGOX, and GMIN kit. A head-to-head would be this composition on the Gupta potential. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

Yıldırım, Afyon Kocatepe University Journal of Sciences and Engineering 25, 1053--1061 (18 September 2025), doi:10.35414/akufemubid.1643569, treats every composition of the 19-atom Cu\(_n\)Pd\(_{19-n}\) series. The abstract combines the Gupta potential with density-functional calculations. It says the site preference, core or surface, follows the atomic radius, and that the excess energy at both levels favours mixing. The number of copper--palladium bonds is tied to that excess energy. The abstract does not name basin hopping, and it gives no Lennard-Jones energy.

Nineteen atoms sits outside 38, 55, 75, 98, and 104. This series does not contradict the Cambridge hit targets or the withdrawn hexamer hit rates. A head-to-head would be one of these 19-atom clusters on the Gupta potential. It does not warrant a head-to-head on the Lennard-Jones preset.

Cite `eryurekAuAlNi2025` and `yildirimCupd2025`.

## 2026-11-14 — Gupta basin hopping inside a palladium-covered truncated octahedron

Göcen, Nanomaterials 15, 1895 (17 December 2025), doi:10.3390/nano15241895, studies Pd\(_{60}\)Ir\(_n\)Rh\(_{19-n}\) clusters held in a truncated octahedron. Basin hopping on the Gupta potential searches the global optimisation of that family, and density-functional calculations check the configurations. The surface is only palladium and is held fixed. Iridium and rhodium occupy the 19-atom core. The abstract says Pd\(_{60}\)Ir\(_{6}\)Rh\(_{13}\) has the lowest mixing energy. The melting temperature is not monotonic in the iridium count, and the iridium-rich clusters are the most resistant to melting.

The formula fixes the size at 79 atoms. That is not LJ75 or LJ98. The mixing energies are Gupta energies, so they do not contradict the Cambridge hit targets or the withdrawn hexamer hit rates. The outer shape and the palladium surface are held fixed, so the search is the core ordering. It does not fill the open ASE, AGOX, and GMIN kit. A head-to-head would be this composition on the Gupta potential. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

Cite `gocenPdirrh2025`.

## 2026-11-14 — Identity, existence, and extra coordinates in one search

Larsen, Kaappa, Vishart, Bligaard, and Jacobsen, npj Computational Materials 11, 222 (10 July 2025), doi:10.1038/s41524-025-01656-9, add three kinds of coordinates to a global optimisation: the chemical identity of an atom, its degree of existence, and its position in four to six dimensions. A machine-learning model with a vectorial fingerprint is trained on density-functional energies and forces. The abstract says the extra coordinates let the search pass barriers on the ordinary landscape. The tests include clusters and periodic cells, with the cell vectors free, and a closing example of an iron--cobalt pair in nitrogen-doped graphene.

These authors already describe fractional existence on copper clusters, filed as `larsenFractional2023`. This paper adds the chemical identity and the higher-dimensional coordinates. The abstract does not name LJ38 through LJ104 or the water hexamer, so it does not contradict the Cambridge hit targets or the withdrawn hexamer hit rates. The iron--cobalt pair is not the sealed map. A comparison that uses this search has to name the extra coordinates and the learned surface. It does not warrant a new head-to-head on the Lennard-Jones preset. The shared-potential comparison already asked for the 2023 paper stays that comparison.

Cite `larsenExtraDimensions2025`.

## 2026-11-14 — Shell rules for multi-component icosahedra, and a 2869-atom ordering

Canestrari, Nelli, and Ferrando, Nature Communications 16, 1655 (15 February 2025), doi:10.1038/s41467-025-56952-1, give a construction for multi-component icosahedra. Concentric shells of different chiral and achiral types, built from particles of different sizes, are assembled into one aggregate. Shell sequences become paths on the hexagonal lattice, and the rules name magic icosahedra and the size mismatch between shells. The abstract says molecular dynamics and density-functional calculations confirm the rules for several multi-component atomic clusters and nanoparticles.

The manuscript clusters are one component. The abstract does not quote a Cambridge Lennard-Jones energy, so it does not contradict the hit targets or the withdrawn hexamer hit rates. The construction installs a shell sequence. That is not the manuscript's move library. It does not warrant a head-to-head on the unary preset or on the CREST hexamer table.

Alkhatib, Salem, Hesselink, and Mpourmpakis, ACS Omega 10, 30996--31008 (14 July 2025), doi:10.1021/acsomega.5c04082, order the atoms of multimetallic nanoparticles with a bond-centric model and a genetic algorithm. Weighting factors turn a monometallic bond strength into a bimetallic one. The abstract reports the ordering of 2869-atom cuboctahedra across 15 bimetallic combinations, compared with experiment and with other calculations.

The size 2869 is outside 38, 55, 75, 98, and 104. The shape is held as a cuboctahedron, and the energy is the bond-centric cohesive energy. The abstract gives no Cambridge Lennard-Jones energy and no water energy, so it does not contradict the hit targets or the withdrawn hexamer hit rates. It does not fill the open ASE, AGOX, and GMIN kit. It does not warrant a head-to-head on the Lennard-Jones preset.

Cite `canestrariIcosahedra2025` and `alkhatibOrdering2025`.

## 2026-11-14 — A reinforcement-learning search of Ag15

Mubeen, Chen, and Ur Rehman, Journal of Chemistry and Environment, pages 1--17 (11 January 2025), doi:10.56946/jce.v4i1.589, search Ag\(_{15}\) with deep reinforcement learning. The record has no volume. The abstract says genetic algorithms and basin hopping usually perform poorly on complex surfaces, and that the reinforcement-learning search finds stable configurations more efficiently.

Mubeen and Chen already search Ag--Ni, Pt--Co, Ag--Pd, and Ag--Cu, filed as `mubeenDrLClusters2026` and `mubeenAgpd2026`. This cluster is fifteen silver atoms. The abstract gives no Lennard-Jones energy and no water energy, so it does not contradict the Cambridge hit targets or the withdrawn hexamer hit rates. It does not fill the open ASE, AGOX, and GMIN kit. A head-to-head would be Ag\(_{15}\) on the surface used for that search. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

Cite `mubeenAg152025`.

## 2026-11-14 — RAFFLE searches interfaces, and the named release tags did not move

Taylor, Pitfield, Davies, and Hepplestone, npj Computational Materials 11, 258 (8 August 2025), doi:10.1038/s41524-025-01749-5, release RAFFLE. The package searches low-energy interfaces between a pair of crystals. A genetic algorithm places atoms with two-body, three-body, and four-body distributions, and active learning updates those distributions. The abstract says the search recovers the known bulk phases of aluminium and of MoS\(_2\), and that it treats intercalation compounds, grain boundaries, and the silicon--germanium interface.

Pitfield is an author of the active delta-learning search already filed as `pitfieldActiveDelta2026`. RAFFLE is not AGOX and not GOFEE. On 14 November 2026 the release tags were unchanged: ASE 3.29.0 on the GitLab tag list and on PyPI, AGOX v3.11.1 on the GitLab tag list and on PyPI, CREST v3.0.2 on the GitHub release list, pele v0.1.2 on the GitHub release list and on PyPI, and xtb v6.8.0 on the GitHub release list. The interface search gives no Lennard-Jones energy and no hexamer count, so it does not contradict the Cambridge hit targets or the withdrawn hexamer hit rates. It does not fill the open ASE, AGOX, and GMIN kit. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

Cite `taylorRaffle2025`.

## 2026-11-14 — OCCat searches global minima of cluster catalysts

Wang, Xu, and Cheng, Journal of Computational Chemistry 47, e70583 (13 November 2026), doi:10.1002/jcc.70583, release OCCat. The record gives issue 30 and no page numbers. The abstract says the package searches the global minimum of nanoalloy and oxide clusters and then scores catalytic properties in the same workflow. The search is a revised particle swarm optimisation with a centered binary adjustment that keeps interatomic distances inside a constraint. The potentials it names are Lennard-Jones, Gupta, VASP density-functional calculations, and a LASP neural-network potential. The abstract says the benchmarks are Lennard-Jones clusters, transition-metal systems at the Gupta and density-functional levels, and oxidized silver at the neural-network potential, and that those benchmarks support the structures and the efficiency. It gives no size, no energy, and no hit rate. A later analyzer scores adsorption from a generalized coordination number and a turnover frequency from a microkinetic model. That score is not a basin-hopping hit rate. The demonstrations it names are CO oxidation, hydrogen evolution, and oxygen reduction on sub-nanometer clusters.

The manuscript sizes 38, 55, 75, 98, and 104 are not named. The release repository ships a Lennard-Jones example directory named LJ21. That name is not a reported hit rate, and 21 atoms is outside those sizes. The abstract does not quote a Cambridge energy, so it does not contradict the hit targets or the withdrawn hexamer hit rates. OCCat is not ASE, AGOX, or GMIN, so it does not fill that open kit. It is a cluster global-optimisation code whose abstract already benchmarks Lennard-Jones clusters and Gupta metal clusters. The manuscript has no OCCat arm. A head-to-head is those benchmarks, at one shared potential and one relaxation budget. Because the abstract does not name the sealed sizes, that comparison is not yet the sealed maps, and it is not the CREST hexamer table. No bibliographic entry for the repository: it has no verified DOI or arXiv id.

Cite `wangOccat2026`.

## 2026-11-14 — Journal versions of the two gold minima-hopping searches

Safa, Rahmatizad Khajehpasha, Finkler, and Goedecker, Nanoscale Advances 8, 3605--3612 (2026), doi:10.1039/d6na00102e, is the journal version of the preprint already filed as `safaGoldIons2026`. The arXiv record still has no journal-ref line. The DOI, the volume, and the pages were read from the Crossref record. That record adds Jonas A. Finkler to the three authors on the arXiv record, and the title is the same. The search is still minima hopping on gold clusters from 22 to 100 atoms, and a large enough positive charge still makes planar structures the ground states. Those energies are gold energies. They do not contradict the Cambridge hit targets or the withdrawn hexamer hit rates.

Rahmatizad Khajehpasha, Safa, Eyvazi, Krummenacher, and Goedecker, Nanoscale Advances 8, 5146--5157 (2026), doi:10.1039/d6na00012f, is the journal version of the preprint already filed as `rahmatizadGold2026`. The arXiv record still has no journal-ref line. The DOI, the volume, and the pages were read from the Crossref record, and that record names the same five authors. The new global minima for Au309 and Au561 still lie up to 2.8 eV below global minima reported earlier. Those gaps are gold energies on their potential. They do not contradict the Cambridge hit targets.

The keys `safaGoldIons2026` and `rahmatizadGold2026` now carry the journal DOI beside the arXiv id. Neither journal version warrants a new head-to-head. The comparisons already named stay Au ions from 22 to 100 atoms, and Au309 or Au561, each on the potential used in that search.

## 2026-11-14 — Adaptive diffusion on Lennard-Jones clusters through forty atoms

Adel, Szmitek, Hartl, Wanzenböck, and Madsen, Journal of Chemical Information and Modeling 66, 7414--7425 (25 June 2026), doi:10.1021/acs.jcim.6c00843, put a diffusion model inside an evolutionary search and relax the samples. The Lennard-Jones benchmark runs from 5 to 40 atoms, against CMA-ES. They say CMA-ES finds the global minimum only up to about 17 atoms, depending on the seed, and that one diffusion evolution finds the global minimum at every size they tried, with an energy difference below \(10^{-6}\) eV. Clusters smaller than 25 atoms are found in fewer than 10 generations. Larger clusters are found in fewer than 150 generations, except LJ34 and LJ38. They single out LJ31 and LJ38. For LJ38 they name the face-centred cubic truncated octahedron as the global minimum and an incomplete Mackay icosahedron as the second minimum. The same paper treats neutral gold clusters Au13, Au31, and Au38.

The manuscript's LJ38 map puts the recommended hop on that truncated octahedron. This paper does not report a lower potential energy, so it does not contradict the Cambridge energy at 38 atoms. The search stops at 40 atoms and does not run LJ98, so LJ55, LJ75, LJ98, and LJ104 are absent. A generation count is not the force-call budget the hop charges. The article prints the LJ38 hit count. These runs are not that count. The gold clusters are not the Lennard-Jones map. It does warrant a head-to-head on LJ38, at one force-call budget, against this diffusion search. Do not import the generation counts into the hit table.

Cite `adelGuidedDiffusion2026`.

## 2026-11-14 — CREST on vitamins, and GOAT with one explicit water

Moshchenkov, Ryzhako, Rozov, Otlyotov, and Minenkov, Physical Chemistry Chemical Physics 28, 19708--19720 (2026), doi:10.1039/d6cp02127a, compare a systematic Uniconf search with CREST metadynamics on vitamins A, B1, B2, B3, B5, B6, B7, B9, and C. The semiempirical methods are GFN1-xTB, GFN2-xTB, and QM3. At the tightest settings both searches find the lowest conformer on a given semiempirical surface. When one semiempirical method misses the density-functional order, another can match it. Some CREST entropies are atypically large, and the abstract says every entropy they compute is an estimate.

These authors already compare CREST with a systematic search on clinical drugs, filed as `moshchenkovCrestEntropy2026`. This paper is the vitamins. It does not report the withdrawn hexamer hit rates. The manuscript does not print a table of \(1\times 10^{-7}\) Eh gaps. A CREST entropy on a vitamin is not a water-hexamer motif count. The manuscript does not print one. Leave the CREST table on 3.0.2 and on GFN2-xTB with xtb 6.7.1. It does not warrant a head-to-head on that table.

Dooley and Vyas, Physical Chemistry Chemical Physics 28, 25271--25283 (2026), doi:10.1039/d6cp01697a, sample conformers with GOAT and with CENSO, with one explicit water. The abstract says that water breaks an intramolecular hydrogen bond and improves an openCOSMO-RS solvation energy. On hydrogen-bond donors in the SM8 set the root-mean-square error falls by 7.3 to 13.0 percent, depending on the workflow. The abstract calls GOAT the global optimisation algorithm and names it beside CENSO. That is the molecular GOAT, not the analytic Goat Optimization Algorithm already filed as `nozariGoatAlgorithm2025`.

The missing hexamer comparison with de Souza's GOAT stays open. This paper does not report a water-cluster hit rate, so it does not contradict the withdrawn hexamer hit rates. One explicit water on a solute is not the bare hexamer. It does not warrant a head-to-head on the CREST table.

Cite `moshchenkovVitamers2026` and `dooleyGoatMicrosolvation2026`.

## 2026-11-14 — The ASE master tip moved to an MPI hook

The release tags recorded earlier on 14 November 2026 are unchanged. ASE 3.29.0, dated 21 June 2026, is still the newest tag on the GitLab tag list and on PyPI. AGOX v3.11.1, dated 4 February 2026, is still the newest tag on the GitLab tag list and on PyPI, and the dev tip is still the 5 May 2026 import fix. CREST v3.0.2, published 25 August 2024, is still the newest numbered release on the crest-lab GitHub release list, and the master tip is still the 16 June 2026 CMake fix. pele v0.1.2, dated 12 October 2026, is still the newest release on the GitHub release list and on PyPI. xtb v6.8.0, dated 5 November 2026, is still the newest release on the GitHub release list. The GMIN directory page is still last modified on 17 March 2022.

The ASE master tip is not that tag. It moved on 14 November 2026 to a merge of an MPI mechanism branch. The files are the parallel hook, the command-line entry, and the parallel documentation. That commit does not change basin hopping, and it is not a release. Pin the open arms to ASE 3.29.0, AGOX v3.11.1, CREST 3.0.2, and pele 0.1.2. No bibliographic entry for this check: a tag date is not a DOI.

## 2026-11-14 — Multi-cage water clusters, and pentagonal ice bilayers

Kirov, The Journal of Chemical Physics 164, 184110 (12 May 2026), doi:10.1063/5.0324777, identifies polyhedral and multi-cage water clusters from the structural graph. The abstract gives explicit formulas for the n-membered cycles and a generalization of the Euler formula for adjacent polyhedra. The dataset is the Database of Water Cluster Minima. The abstract does not report a new global-minimum energy.

The manuscript's water clusters are the 1998 Wales--Hodges TIP4P minima and the GFN2-xTB hexamer. This paper does not quote a TIP4P energy or a GFN2 energy, so it does not contradict those references, or the withdrawn hexamer hit rates. A topological label is not a hop hit. It does not warrant a head-to-head on the sealed maps or on the CREST table.

Gudkovskikh and Kirov, Acta Crystallographica Section A 82, 454--463 (6 October 2026), doi:10.1107/s2053273326009629, compare two-layer ices whose layers are mostly pentagons. The potential is AMOEBA. The abstract says the spread in stabilization energy from proton disorder, per water molecule, is comparable with the heat of fusion of ice, and it discusses which self-assembly routes give the most stable bilayers. The supporting coordinates are AMOEBA cells of those bilayers. The bilayers are not the gas-phase hexamer. They do not contradict the withdrawn hexamer hit rates or the Cambridge energies. An AMOEBA bilayer is not the TIP4P table and not the CREST table.

Cite `kirovMulticage2026` and `gudkovskikhBilayer2026`.

## 2026-11-14 — CREST samples a side chain apart from the core

Rindt and Pracht, Journal of Chemical Theory and Computation 22(22), 12324--12338 (published online 2 November 2026; print 24 November 2026), doi:10.1021/acs.jctc.6c01611, detach flexible side chains from the molecular core, sample the pieces, and rebuild an approximate ensemble. A limiting variant leaves the side chains in extended reference conformations. The abstract says folded alkyl chains become competitive only past well-defined lengths, and that the method is implemented within CREST.

The hexamer comparison is a bare cluster at GFN2-xTB in xtb 6.7.1, against CREST 3.0.2. A water hexamer has no alkyl substituent, so this sampler does not run on that table. The abstract does not report the withdrawn hexamer hit rates or a user seed. The sentence that CREST 3.0.2 exposes no seed still stands. Leave the CREST table on 3.0.2. It does not warrant a head-to-head on that table.

Cite `rindtCrestSubstructure2026`.

## 2026-11-14 — Finite-temperature ensembles of phosphine gold clusters

McCandler, Sanwal, and Rogal, arXiv:2608.19404 (19 August 2026), build Markov state models from molecular dynamics on a machine-learned potential for phosphine-stabilized gold nanoclusters. The abstract says crystal structures from single-crystal diffraction are often minor metastable states or transient configurations, rather than the dominant finite-temperature structures. Increasing the ligand coverage drives the structures from planar toward three-dimensional. The record has no DOI.

Those populations are ligand-protected gold at finite temperature. They are not Lennard-Jones energies and not the water hexamer, so they do not contradict the Cambridge hit targets or the withdrawn hexamer hit rates. A Markov state model is not the basin-hopping preset. It does not fill the open ASE, AGOX, and GMIN kit. It does not warrant a head-to-head on the sealed maps or on the CREST table.

Cite `mccandlerGold2026`.

## 2026-11-14 — EquiformerV2 on Mo2C nanoclusters

Helmendach, Bitter, and Li, Advanced Theory and Simulations 9, e70473 (2026), doi:10.1002/adts.70473, couple a genetic algorithm to a retrained EquiformerV2 potential and search Mo\(_2\)C nanoclusters in the gas phase and on graphene. The record has no page numbers. The abstract says the fine-tuned potential accelerates that search when the model is judged by energetic order, Kendall's \(\tau\), against density-functional data for those clusters.

The manuscript sizes are Lennard-Jones. The abstract gives no Cambridge energy and no water energy, so it does not contradict the hit targets or the withdrawn hexamer hit rates. It does not fill the open ASE, AGOX, and GMIN kit. A head-to-head would be Mo\(_2\)C in the gas phase or on graphene, on the density-functional ordering they use. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

Cite `helmendachMo2c2026`.

## 2026-11-14 — Anionic gold through twenty atoms

An, Du, and Cao, Frontiers in Physics 14, 2012169 (10 November 2026), doi:10.3389/fphy.2026.2012169, benchmark functionals and basis sets for Au\(_n^-\) with \(n\) from 1 to 20 against photoelectron spectra. The abstract says revTPSS/SDD and revTPSS/LANL2DZ recover the literature ground states of Au\(_5^-\), Au\(_{10}^-\), and Au\(_{12}^-\), and that the same revTPSS scheme then assigns the ground state at each size through 20. The simulated spectra follow the experimental size trend.

Aguado and co-workers already report motifs for gold cluster anions from 17 to 69 atoms, filed as `aguadoGoldAnions2026`. This paper stops at 20 and ranks isomers by a density-functional vertical detachment energy. It gives no Cambridge Lennard-Jones energy and no hexamer count, so it does not contradict the hit targets or the withdrawn hexamer hit rates. It does not fill the open ASE, AGOX, and GMIN kit. A head-to-head would be Au\(_n^-\) on revTPSS against that photoelectron assignment. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

Cite `anGoldAnions2026`.

## 2026-11-14 — Fan-shaped minima of CBe4S3

Zhang, Cheng, Orozco-Ic, and Guo, Chemistry 8, 113 (20 August 2026), doi:10.3390/chemistry8080113, report fan-shaped global minima for CBe\(_4\)S\(_3^{2-}\) and CBe\(_4\)S\(_3^-\), each with a planar tetracoordinate carbon. The abstract says an extensive search and high-level calculations place both structures at the global minimum, and that Born--Oppenheimer molecular dynamics finds them dynamically stable.

Eight atoms sits outside 38, 55, 75, 98, and 104. The energy is not a Lennard-Jones energy, so it does not contradict the Cambridge hit targets or the withdrawn hexamer hit rates. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

Cite `zhangCbe4s2026`.

## 2026-11-14 — Lower Thomson minima on a disk

Lavrov and Nikonov, arXiv:2609.20777 (17 September 2026), report energies below the previous records for the Thomson problem on a disk, at 60, 61, 92, and 99 charges. The search is quenched molecular dynamics with the fixed-border construction of Amore and Zarate. The energies they give are 2159.3584240930, 2237.19264190, 5358.35353314, and 6254.83029083. At 60 charges the Voronoi diagram differs from the earlier record. At 92 charges they report axial symmetry of the defects.

Amore and Wales already search the Thomson problem on a sphere, filed as `amoreThomson2026`. A disk with a fixed border is not that sphere, and these four sizes are not the manuscript's Lennard-Jones sizes. The energies are Coulomb energies on a disk. They do not contradict the Cambridge hit targets or the withdrawn hexamer hit rates, and they do not replace the sphere energies. It does not warrant a head-to-head on the Lennard-Jones preset or on that sphere.

Cite `lavrovThomsonDisk2026`.

## 2026-11-14 — Torsionator, and torsional bin strings

Brosio, Triveri, Vidossich, Decherchi, and De Vivo, Journal of Chemical Theory and Computation 22, 10419--10427 (9 September 2026), doi:10.1021/acs.jctc.6c01006, release Torsionator. It minimizes small molecules with the MACE, OBIWAN, and UMA neural-network potentials and fits dihedral parameters from a selected conformer set. The benchmark is MACE on TorsionNet500, 500 molecules with quantum-mechanical torsional profiles. The abstract describes dihedral parameterization of conformers that are already chosen. It does not report a water-hexamer hit rate.

Braun, Ruijsenaars, Schiebroek, Lamei, Katzberger, Landrum, and Riniker, ChemRxiv (12 October 2026), doi:10.26434/chemrxiv.15010276/v1, extend torsion angular bin strings so the bins follow the torsional distribution of a given ensemble rather than crystal-structure preferences. The abstract says the string counts distinct conformational states and groups conformers without a distance cutoff. It discretizes an ensemble that already exists. It is not a generator.

Neither paper reports the withdrawn hexamer hit rates or a user seed. Leave the CREST table on 3.0.2. Neither warrants a head-to-head on that table or on the Lennard-Jones maps.

Cite `brosioTorsionator2026` and `braunCustomTabs2026`.

## 2026-11-14 — OpenConf 0.0.19

OpenConf generates conformers of drug-like molecules. The v0.0.19 README says the moves are torsional Monte Carlo and the relaxation is RDKit with MMFF94s. Release v0.0.19 is dated 10 October 2026, and the notes for that tag are stereochemistry fixes. The citation block in that tag is a software entry with a GitHub URL and no DOI or arXiv id.

No bibliographic entry: this release has no verified DOI or arXiv id. The hexamer comparison is GFN2-xTB against CREST 3.0.2. OpenConf does not report the withdrawn hexamer hit rates, and it does not run on that surface. It does not contradict those counts. A comparison that uses this generator has to name MMFF94s and tag v0.0.19. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

## 2026-11-14 — SO3LR Tauri, and a GFN1 refit for ionic liquids

Kabylda, Brünig, Gallegos, Frank, Moerman, Unke, Chmiela, Müller, and Tkatchenko, arXiv:2611.06237 (4 November 2026), release SO3LR Tauri. Brünig, Gallegos, and Tkatchenko are authors of MARS, already filed as `suarezDouMars2026`, which samples on SO3LR. Tauri couples an SO3krates network to pair repulsion, dispersion, and electrostatics, and is trained on 148 million structures spanning 85 elements. Against coupled-cluster references the abstract says the models reproduce nucleobase-pair and charged protein-ligand interactions, carbohydrate conformer ordering, and molecular dipoles. Molecular dynamics recovers experimental densities of water and of organic solvents, without a system-specific fit. The models come in three sizes. The abstract names four items still to be done: predictive accuracy for static and dynamic liquid properties, reaction barriers, coverage of chemical and conformational space, and the sampling speed biomolecular processes need.

The hexamer comparison is GFN2-xTB, not SO3LR. Carbohydrate conformer ordering is not the withdrawn hexamer hit rates. A bulk water density is not the TIP4P hexamer. Tauri does not contradict those counts. It does not warrant a head-to-head on the CREST hexamer table. The MARS comparison stays the one already named.

Stavarache, Calero, and Vicent-Luna, arXiv:2610.15190 (10 October 2026), reparameterize GFN1-xTB for ionic liquids. The database has more than 14,000 conformations. They report two fits, CXMIM-xTB for imidazolium liquids and IL-xTB across cation and anion families, and say both reduce the systematic errors of the original GFN1-xTB on that set. CXMIM-xTB is then used for electrochemical windows.

This is not the GFN2 refit already filed as `nikolaevaGfn2Water2026`. xtb v6.8.0, dated 5 November 2026, is still the newest release on the GitHub release list, and these two fits are not that release. The hexamer single points stay on xtb 6.7.1 at GFN2. The sentence that CREST 3.0.2 exposes no seed is unchanged. It does not warrant a head-to-head on the CREST hexamer table.

Cite `kabyldaSo3lrTauri2026` and `stavaracheGfn1Ionic2026`.

## 2026-11-14 — Amorphous Au55 and Au147 at density-functional theory

Zhang, Robinson, and Fichthorn, The Journal of Chemical Physics 163, 094501 (3 September 2025), doi:10.1063/5.0285359, compare three embedded-atom force fields for Au55 and Au147 by parallel tempering. The abstract says those fields disagree on the temperature-dependent shapes and on the melting temperatures. The lowest candidates from those fields, from an artificial neural network, from a Gaussian-process force field, from density-functional tight binding, from the Gupta potential, and from density-functional theory are then reoptimised with density-functional theory. At that level the lowest structures of both sizes are amorphous, and the abstract says those structures were predicted by the neural network and by density-functional theory. Most of the 30 lowest structures at each size are hollow or disordered, and not icosahedral.

Rahmatizad Khajehpasha and co-workers already search Au55 and Au147 by minima hopping on a machine-learned potential, filed as `rahmatizadGold2026`. That note says an icosahedron is not the ground state of these gold clusters. This paper agrees for the density-functional ranking. It does not recompute the 2.8 eV gaps at Au309 and Au561. The amorphous energies are gold energies. They do not contradict the Cambridge hit targets or the withdrawn hexamer hit rates. The embedded-atom shape distributions are not the density-functional minimum. A head-to-head is Au55 or Au147 on one shared surface. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

Cite `zhangAuShapes2025`.

## 2026-11-14 — A genetic algorithm checked on known Lennard-Jones minima

Junior, Lourenço, and Galvão, Journal of Molecular Modeling 31, 244 (13 August 2025), doi:10.1007/s00894-025-06457-x, add a gradient step inside each local optimisation of a genetic algorithm. The abstract says the test is how efficiently the search finds the global minima of Lennard-Jones clusters, whose solutions are well known, against a random search and a standard genetic algorithm. The same algorithm then predicts sodium nanoclusters through 100 atoms with a density-functional tight-binding model tuned for sodium.

The abstract does not name LJ38, LJ75, LJ98, or LJ104, and it does not report an energy below the known Lennard-Jones solutions, so it does not contradict the Cambridge hit targets. An efficiency comparison is not the force-call hit rate. The sodium structures are tight-binding energies. They do not contradict the withdrawn hexamer hit rates. Because the abstract does not name the manuscript sizes, it does not yet warrant a head-to-head on the sealed maps. A comparison that uses this search has to name the Lennard-Jones sizes it actually ran.

Cite `juniorGenetic2025`.

## 2026-11-14 — Machine-learned searches away from the preset

Shi, Ren, and Gao, The Journal of Physical Chemistry A 129, 2190--2199 (25 February 2025), doi:10.1021/acs.jpca.4c07840, train a high-dimensional neural network during an active-learning global optimisation of cerium oxide clusters, Ce\(_n\)O\(_{2n+x}\), for \(n\) from 2 to 18. The abstract says the lowest structures change with size, from compact, to multilayer, to pyramidal, and that the pyramid is the core once \(n\) is larger than 14.

Wang, Lv, and Wu, Chemical Science 16, 7320--7328 (2025), doi:10.1039/d4sc08616c, run an exhaustive global structure search on a neural-network potential for borophene on Ag(100). The abstract says the search captures large mixed phases. The record has no day. The system is a supported sheet, not a free cluster.

Sankaranarayanan, Banik, Aggarwal, Manna, and Dutta, Research Square (18 August 2025), doi:10.21203/rs.3.rs-7106351/v1, fit Gaussian approximation potentials for nanoclusters of 54 elements. The abstract says the training set has more than 170000 density-functional configurations, and that the potentials match those energies and forces. It does not report a new global-minimum energy.

None of the three quotes a Cambridge Lennard-Jones energy or a hexamer hit rate, so none contradicts the hit targets or the withdrawn hexamer hit rates. None fills the open ASE, AGOX, and GMIN kit. A head-to-head would be one cerium oxide size on the neural-network potential, or borophene on Ag(100). The Gaussian approximation potentials are not that search. None warrants a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

Cite `shiCeria2025`, `wangBorophene2025`, and `sankaranarayananNanoclusters2025`.

## 2026-11-14 — Gold--copper at thirteen atoms, and strained nickel--platinum

Pal and Priyakumar, Chemistry--An Asian Journal 20, e01926 (16 June 2025), doi:10.1002/asia.202401926, dope a 13-atom gold cluster with copper, one composition at a time. A genetic algorithm based on the artificial bee colony proposes the isomers, and PBE ranks them. The abstract says each composition has a minimum-energy isomer, and that copper raises both the stability and the reactivity. Thirteen atoms sits outside 38, 55, 75, 98, and 104.

Tang and co-workers already search Au--Cu on the Gupta potential at 13, 19, 23, and 38 atoms, filed as `tangAucur2026`. This paper is a density-functional ranking at 13 atoms. It does not replace that Gupta comparison, and it does not quote a Cambridge energy.

Wang, Chen, Toulkeridou, Kioseoglou, and Grammatikopoulos, Nano Letters 26, 15022--15029 (11 September 2026), doi:10.1021/acs.nanolett.6c03772, strain NiPt nanoparticles through an anchored interface. The abstract says the chemical order of the truncated octahedra stays in place under large strain, while the icosahedra move nickel to the surface under tension. Those particles are NiPt. They are not the Lennard-Jones truncated octahedron.

Neither contradicts the Cambridge hit targets or the withdrawn hexamer hit rates. A head-to-head would be Au\(_m\)Cu\(_n\) at 13 atoms on PBE, or NiPt on the potential used for the strain. Neither warrants a head-to-head on the Lennard-Jones preset or on the CREST table.

Cite `palGoldCopper2025` and `wangNiptStrain2026`.

## 2026-11-14 — racerTS against CREST and GOAT on transition states

Schmid, Seng, Kläy, and Jorner, Journal of Chemical Information and Modeling 66, 2777--2790 (12 February 2026), doi:10.1021/acs.jcim.5c02794, release racerTS. Constrained distance geometry builds a transition-state conformer ensemble. The abstract says CREST and GOAT are the established generators for that ensemble. On 20 reactions, racerTS covers the space similarly to CREST and slightly less completely than GOAT. After a density-functional optimisation of selected conformers, the abstract gives a median error of 0.17 kcal/mol in the low-energy region. The GOAT in that comparison is the molecular global optimiser, not the analytic Goat Optimization Algorithm already filed as `nozariGoatAlgorithm2025`.

The missing hexamer comparison with de Souza's GOAT stays open. This paper does not report the withdrawn hexamer hit rates. The manuscript does not print a table of \(1\times 10^{-7}\) Eh gaps. A transition-state ensemble is not the bare hexamer. Leave the CREST table on 3.0.2. It does not warrant a head-to-head on that table.

Cite `schmidRacer2026`.

## 2026-11-14 — A hexamer pathway, prism tunneling, and the undecamer

Li, Kong, Wang, Lan, Su, and Zhao, The Journal of Physical Chemistry Letters 16, 3004--3011 (17 March 2025), doi:10.1021/acs.jpclett.5c00336, run quantum simulations of neutral water clusters from the dimer through the decamer on a many-body potential. The abstract says nuclear quantum effects push the finite-temperature pentamer from planar structures toward three-dimensional ones. For the hexamer it reports a lower-energy path from a prism to a book through a cage-like intermediate, and says that path is absent from the classical simulations. The path is a rearrangement. It is not a new static global minimum.

Tokić and Cvitaš, The Journal of Physical Chemistry A 129, 11834--11847 (11 December 2025), doi:10.1021/acs.jpca.5c06786, compute tunneling splittings in two prism hexamers built from stacked trimers. The abstract calls the clockwise--counterclockwise stacking the more stable of the two. The rearrangements are flips, bifurcations, and monomer rotations among symmetry copies of the same prism. They are not a ranking of prism, cage, book, and chair.

Wang and co-workers, Nature Communications 16, 11517 (13 December 2025), doi:10.1038/s41467-025-66717-5, assign interference-free (H\(_2\)O)\(_{11}\). The abstract names three low-energy families, 515, 43\('\)4, and 55\('\)1, and says 515 dominates. The size is eleven molecules. The hexamer is outside that assignment.

None of the three quotes a TIP4P energy, a GFN2-xTB energy, or the withdrawn hexamer hit rates. A many-body path, a tunneling pattern inside one prism, and an undecamer motif are not the CREST table. Keep TIP4P, GFN2-xTB, and these surfaces apart.

Cite `liWaterQuantum2025`, `tokicPrism2025`, and `wangUndecamer2025`.

## 2026-11-14 — A local certificate for a Lennard-Jones crystal, and a surrogate through seven atoms

Ayala, Choksi, and Wirth, Multiscale Modeling and Simulation 24, 1399--1425 (10 September 2026), doi:10.1137/25m1772824, prove that a numerical approximation sits near a true critical point. One case is a finite Lennard-Jones crystal on a face-centred cubic lattice. The abstract proves a local minimiser of the perfect crystal, a local minimiser with one vacancy, and a saddle between two vacancy configurations. It does not prove a global minimum of a free cluster.

The manuscript says Lecomte leaves every case of 38 atoms and larger unproved. These certificates are local, and they are a crystal, so that sentence stands. They give no energy below the Cambridge values.

Wasnik, SSRN (2026), doi:10.2139/ssrn.6502101, fits a neural surrogate to Lennard-Jones clusters. The record has no month or pages. The abstract reports a four-atom landscape and a seven-atom trajectory, and says the surrogate reproduces the known basins. It gives no energy at 38, 55, 75, 98, or 104.

Seven atoms are the pentagonal bipyramid already proved by Shen. This preprint does not replace that proof or the Cambridge hit targets. No head-to-head at the manuscript sizes.

Cite `ayalaLennardJones2026` and `wasnikSurrogate2026`.

## 2026-11-14 — A genetic algorithm inside ASE for crystals

Semeniuk and Feia, Ukrainian Journal of Physics 71, 554 (22 May 2026), doi:10.15407/ujpe71.6.554, put a genetic algorithm in the Atomic Simulation Environment and recover global and local minima of silica polymorphs. The abstract also names MACE and AIMNet2 as neural-network relaxers. The search is a crystal, not basin hopping.

The manuscript prints basin hopping on tag 3.29.0, including 1 of 12 on LJ55. This paper does not run that comparison, and it publishes no basin-hopping hit rate. It does not report that count. A comparison that uses this code has to be named as a crystal genetic algorithm.

Cite `semeniukAseGenetic2026`.

## 2026-11-15 — EZGA recovers the targeted Lennard-Jones basins

Lombardi, Riccius, Pare, Heenen, Reuter, and Scheurer, Computer Physics Communications 328, 110354 (November 2026), doi:10.1016/j.cpc.2026.110354, release EZGA. The record has no day. A multi-stage genetic algorithm explores molecules and crystals. The program summary says the benchmarks are peptide conformations, Lennard-Jones nanoclusters, a binary-oxide convex hull, and the surface phase diagrams of CuO and Cu\(_2\)O, and that those benchmarks recover the targeted low-energy basins. It lists ASE among the optional libraries, and it says an energy evaluator may be an ASE calculator.

The abstract does not name LJ38, LJ55, LJ75, LJ98, or LJ104, and it does not report an energy below the Cambridge values, so it does not contradict the hit targets or the withdrawn hexamer hit rates. It gives no force-call hit rate. The manuscript prints basin hopping on tag 3.29.0, including 1 of 12 on LJ55. EZGA does not run that comparison, and it publishes no basin-hopping hit rate. Because the abstract does not name the manuscript sizes, it does not yet warrant a head-to-head on the sealed maps. A comparison that uses this search has to name the Lennard-Jones sizes it actually ran.

Lombardi, Ducci, Panosetti, and co-workers, ChemRxiv (31 August 2026), doi:10.26434/chemrxiv.15008068/v1, add a transition-kernel layer to the same engine. The abstract says the layer turns the population search into fifteen statistical methods, from equilibrium sampling through free-energy calculations, and that each method is checked on a non-interacting gas or an interacting lattice gas. The abstract gives no Lennard-Jones energy and no water energy, so it does not contradict the sealed maps. It does not warrant a head-to-head on those maps or on the CREST table.

Cite `lombardiEzga2026` and `lombardiEzgaKernels2026`.

## 2026-11-15 — Basin hopping on iron oxide nanoparticles

Slama, Issa, and Ben El Hadj Rhouma, Physica Scripta 101, 415401 (12 October 2026), doi:10.1088/1402-4896/aea9d8, optimise Fe\(_n\)O\(_m\) nanoparticles by Monte Carlo and basin hopping on a model potential. The abstract treats Fe\(_n\)O\(_m\) with \(n\) up to 100, stoichiometric (FeO)\(_n\) through 16 molecules, and (Fe\(_2\)O\(_3\))\(_n\) through 100 formula units. It says the (FeO)\(_n\) structures are three-dimensional, that from 12 molecules the iron atoms sit on pentagonal and square rings, and that the structures agree with the literature the authors could reach.

The potential is their model potential. The abstract gives no Cambridge energy and no hexamer count, so it does not contradict the hit targets or the withdrawn hexamer hit rates. It does not fill the open ASE, AGOX, and GMIN kit. A head-to-head would be (FeO)\(_n\) or (Fe\(_2\)O\(_3\))\(_n\) on that model potential. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

Cite `slamaIronOxide2026`.

## 2026-11-15 — Platinum--gold clusters through twenty-four atoms

Chepkasov and co-workers, Small, e75835 (24 September 2026), doi:10.1002/smll.75835, search Pt--Au nanoclusters with the USPEX evolutionary algorithm. The record has no volume. The abstract says the search runs through 24 atoms, then screens oxygen and CO adsorption with a MACE model. It says the adsorption energy follows the local composition of the site, and that a set of low-energy isomers carries the same adsorption information as the most stable cluster. A graphene sheet with one carbon vacancy anchors the cluster.

Twenty-four atoms sits outside 38, 55, 75, 98, and 104. The abstract gives no Cambridge energy and no water energy, so it does not contradict the hit targets or the withdrawn hexamer hit rates. It does not fill the open ASE, AGOX, and GMIN kit. A head-to-head would be a Pt--Au cluster on the density-functional surface they use. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

Cite `chepkasovPtau2026`.

## 2026-11-15 — A surface search with a free cell and a free composition

Kuroda and Otani, Science and Technology of Advanced Materials 27, 2688059 (16 July 2026), doi:10.1080/14686996.2026.2688059, search surfaces with an evolutionary algorithm and Bayesian optimisation on atomic cluster expansion descriptors. The abstract says the in-plane cell and the stoichiometry both vary. The cases are oxygen on Pt(111) and on Ge(100), and tin alloyed into Au(111). The structures they report agree with the experimental surface motifs they cite.

The search is a surface. It gives no Lennard-Jones energy and no hexamer count, so it does not contradict the hit targets or the withdrawn hexamer hit rates. It does not fill the open ASE, AGOX, and GMIN kit. A head-to-head would be one of those surfaces on the first-principles ordering they use. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

Cite `kurodaSurface2026`.

## 2026-11-15 — A quantile gap on random Lennard-Jones minima

Wu, Chen, and Molodtsova, doi:10.5281/zenodo.18731033 (22 February 2026), compare a low empirical energy quantile with the reference minimum of a Lennard-Jones cluster. The public description says each of four sizes is 20,000 local minimisations from blind starts, and that the quantile gap grows approximately linearly with the particle count. It calls the note descriptive. It does not state an asymptotic law, and it does not offer a proof for the large-system limit. The public description does not name the four sizes. The reference list on the deposit includes Wales and Doye on basin hopping, and Doye, Miller, and Wales on the double funnel of the 38-atom cluster.

The manuscript scores 38, 55, 75, 98, and 104 atoms against the published Cambridge energies. This deposit measures a quantile of random local minima against a reference minimum. It does not report an energy below that reference, so it does not contradict the Cambridge hit targets or the withdrawn hexamer hit rates. A count of blind local minimisations is not the force-call hit rate. Because the public description does not name the manuscript sizes, it does not warrant a head-to-head on the sealed maps or on the CREST hexamer table.

Cite `wuQuantileGap2026`.

## 2026-11-15 — Explicit water around small acceptors, and a basin hop for drug carriers

Romero-Montalvo, Salazar-Barrientos, Guevara-Vela, García-García, Francisco, Rocha-Rinza, and Pendás, Molecules 31, 3583 (9 October 2026), doi:10.3390/molecules31203583, search clusters of two to twelve water molecules around five small polar hydrogen-bond acceptors. The abstract names conformational searches, electronic-structure calculations, and an Interacting Quantum Atoms decomposition. Binding and water-deformation energies converge at about ten water molecules. Solute--water contacts sit in the first shell, within about 3.5 Å of the heteroatom. Except for trimethylamine, the strongest solute--water contact is weaker than the average hydrogen bond among the water molecules. Multiacceptor sites form a water network around one acceptor.

Guevara-Vela, Salazar-Barrientos, and Rocha-Rinza are authors of the silicon and NaPb12 searches already filed as `salazarSilicon2026` and `guevaraVelaNapb2026`. This paper is explicit water around an organic acceptor. It gives no TIP4P energy and no GFN2-xTB hexamer count, so it does not contradict the Wales--Hodges references, or the withdrawn hexamer hit rates. Ten water molecules around a solute is not the bare hexamer. It does not warrant a head-to-head on the Lennard-Jones maps or on the CREST table.

Soliman, International Journal of Molecular Sciences 27, 9832 (2 November 2026), doi:10.3390/ijms27219832, releases a module of Drug Design Studio for drug--nanocarrier and drug--drug complexes. From a SMILES string the module builds conformers and runs a geometry-aware global search. The abstract names that search as regime-adaptive random restart and basin-hopping Monte Carlo minimisation. The energy is a molecular-mechanics interaction, in the gas phase or in implicit water, split into van der Waals, electrostatic, and non-polar terms. On twenty-nine complexes across four association regimes the search recovers the experimental association geometry. The regimes named are cyclodextrin inclusion, dendrimer-surface complexation, carbon-nanomaterial adsorption, and carrier-free cocrystals.

The manuscript's basin hop is a free Lennard-Jones or water cluster, and the hexamer comparison is GFN2-xTB against CREST 3.0.2. This module does not report those energies, or the withdrawn hexamer hit rates. A molecular-mechanics carrier complex is not the bare hexamer and not a Cambridge cluster. It does not fill the open ASE, AGOX, and GMIN kit. It does not warrant a head-to-head on the sealed maps or on the CREST table.

Cite `romeroHydration2026` and `solimanDds2026`.

## 2026-11-15 — A Gaussian approximation potential for magnesium clusters through 100 atoms

Steshin, Panteleev, Petukhov, and Ignatov, Physical Chemistry Chemical Physics 27, 18960--18977 (2025), doi:10.1039/d5cp02189h, fit a Gaussian approximation potential for magnesium clusters. A two-stage grid search with active learning sets the model parameters. The abstract says that fit supports structural predictions for Mg\(_n\) with \(n\) above 50. Global optimisation on the potential finds favourable structures at 51, 52, and 53 atoms, with a pyramidal core that earlier reports had placed only from 54 atoms. The same search names new global-minimum candidates at 59, 69, 74, and 99 atoms. It says hcp-like motifs do not change the stability ranking below 100 atoms. The record has no day.

The manuscript sizes are Lennard-Jones. The abstract gives no Cambridge energy and no water energy, so it does not contradict the hit targets or the withdrawn hexamer hit rates. It does not fill the open ASE, AGOX, and GMIN kit. A head-to-head would be one of those magnesium sizes on this potential. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

Ignatov, Panteleev, and Masunov, The Journal of Physical Chemistry A 130, 2287--2309 (9 March 2026), doi:10.1021/acs.jpca.5c07492, are three of the same authors. The abstract says an earlier global density-functional optimisation, refined at MP2/cc-pVQZ and at CCSD(T)/cc-pVQZ, had already produced the isomer set. This paper searches transition states on the density-functional surface and runs atom-centered density-matrix propagation for up to 50 ps, from 300 to 700 K. It names the 9-atom and 10-atom clusters as the most kinetically stable. It does not report a new global-minimum energy. Those lifetimes do not replace the Gaussian-approximation candidates, and they do not contradict the Cambridge hit targets.

Cite `steshinMagnesium2025` and `ignatovMagnesium2026`.

## 2026-11-15 — CREST and ABCluster on mixed-acid clusters, and ABCluster on iron--boron

Hasan, Knattrup, Wu, and Elm, Aerosol Research 4, 501--515 (22 October 2026), doi:10.5194/ar-4-501-2026, sample sulfuric acid, methanesulfonic acid, and the bases ammonia, methylamine, and dimethylamine, up to 10 acid--base pairs. The abstract says the structures come from ABCluster and from metadynamics in CREST, followed by a B97-3c optimisation, with a PaiNN model used to speed the calculation. Sulfuric acid dominates the smallest clusters. Methanesulfonic acid can change the stability at larger sizes when the base is ammonia or methylamine. The abstract gives no GFN2-xTB energy and no Lennard-Jones energy.

The hexamer comparison is a bare cluster at GFN2-xTB in xtb 6.7.1, against CREST 3.0.2. This CREST sampling is an atmospheric cluster, scored at B97-3c. It does not report the withdrawn hexamer hit rates. The manuscript does not print a table of \(1\times 10^{-7}\) Eh gaps. It does not mention a user seed, so the sentence that CREST 3.0.2 exposes no seed still stands. Leave the CREST table on 3.0.2. A comparison, if it is run, is one of these acid--base clusters. It does not warrant a head-to-head on that table.

Ren, Li, Zhang, Chen, and Wang, ACS Omega 11, 48642--48651 (6 August 2026), doi:10.1021/acsomega.6c06161, search FeC\(_x\)B\(_{(8-x)}^-\) for \(x\) from 1 to 4. The abstract says the global minima come from ABCluster, refined at M06-2X/def2-TZVP. Carbon shrinks the ligand ring, and FeC\(_4\)B\(_4^-\) is a \(C_{4v}\) bowl. Eight atoms sits outside 38, 55, 75, 98, and 104. ABCluster is the code already named beside CREST in `lauriaComplax2026` and beside CALYPSO in `luRutheniumSilicon2026`. This use is an iron--boron anion. It gives no Cambridge energy and no hexamer count, so it does not contradict the hit targets or the withdrawn hexamer hit rates. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

Cite `hasanAcidClusters2026` and `renIronBoron2026`.

## 2026-11-15 — Particle swarm against a Python basin hop on a harmonic well

Núñez and co-workers, Inorganics 13, 293 (31 August 2025), doi:10.3390/inorganics13090293, search carbon clusters of 3 to 5 atoms and tungsten--oxygen clusters WO\(_n^{m-}\) with \(n\) from 4 to 6 and \(m\) of 2, 4, or 6. A particle-swarm code in Fortran minimises a harmonic potential. The abstract compares those structures with a basin-hopping code written in Python 3.10 and with density-functional calculations in Gaussian 09, and with crystal structures. It says the swarm approximates the basin-hopping and density-functional geometries at lower cost, as a start for an ab initio calculation.

That basin hop is their Python code on a harmonic well. It is not the ASE 3.29.0 arm, AGOX v3.11.1, GMIN, or pele 0.1.2. The sizes stop at 6 atoms. The abstract gives no Cambridge energy and no hit rate, so it does not contradict the hit targets or the withdrawn hexamer hit rates. It does not fill the open kit. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

Cite `nunezHarmonic2025`.

## 2026-11-15 — Journal fit of the multidimensional Lennard-Jones count

Varas, Acevedo, Carrasco, Rogan, and Valdivia, SciPost Physics Core 9, 036 (17 June 2026), doi:10.21468/scipostphyscore.9.2.036, fit the number of local minima and the energy of the global minimum for the Lennard-Jones potential. The data are the range already filed as the coordinate deposit `varasLennardJones2026`: 9 to 16 atoms, and dimension from 1 up to one less than the atom count. The abstract says the number of stable structures is largest in three dimensions, and that a second expression estimates global-minimum energies in dimensions above three. Both expressions are fits to that range. They do not report a computed energy at 38, 55, 75, 98, or 104 atoms, so they do not contradict the Cambridge hit targets. The sentence that those sizes are absent from the deposit stands.

Cite `varasMinimaCount2026` beside the deposit. No head-to-head at the manuscript sizes.

## 2026-11-15 — Lennard-Jones shells on a sphere

Golushko, Konevtsova, Roshal, and Rochal, The Journal of Physical Chemistry B 130, 3305--3313 (16 March 2026), doi:10.1021/acs.jpcb.5c08354, grow spherical shells of at most 72 particles. Each particle has its own curvature and interacts by the Lennard-Jones potential. A new particle attaches at the lowest-energy site and the shell relaxes. The abstract compares those shells with the structures from an equilibrium assembly, which it calls the global energy minima, and it also runs a temperature-dependent stochastic assembly on a double-minimum Lennard-Jones--Gauss potential.

The particles sit on a shell. They are not the free clusters in the Cambridge Lennard-Jones table. Rocha, Dias, and Costa already treat a Lennard-Jones cluster confined to a sphere at 55 and 147 atoms, filed as `rochaInflection2025`. This paper is the growth of the shell. The abstract gives no Cambridge energy, so it does not contradict the hit targets or the withdrawn hexamer hit rates. A head-to-head would be one of these shells on the potential they use. It does not warrant a head-to-head on the free-cluster maps or on the CREST hexamer table.

Cite `golushkoShell2026`.

## 2026-11-15 — Basin hopping on a knotted ring of Lennard-Jones particles

Hao, Ge, Miller, Francesco, and Wales, Journal of Chemical Theory and Computation 21, 8168--8181 (14 August 2025), doi:10.1021/acs.jctc.5c01005, map the landscape of a ring of 100 Lennard-Jones particles tied by harmonic springs, for three knot topologies. The abstract says basin hopping with unrestricted moves locates the global minimum of the topologically unconstrained landscape, and that a radial potential both assigns the knot and proposes topology-preserving moves. All three topologies are multifunnel. The unknotted ring has low-energy minima that act as kinetic traps.

One hundred particles with springs is not a free Lennard-Jones cluster. The abstract gives no Cambridge energy and no hexamer count, so it does not contradict the hit targets or the withdrawn hexamer hit rates. The moves that preserve a knot are not the preset. It does not fill the open ASE, AGOX, and GMIN kit. It does not warrant a head-to-head on the sealed maps or on the CREST table.

Cite `haoKnotted2025`.

## 2026-11-15 — A sampler diagnostic on the real LJ38 potential

Gangadharaiah, ChemRxiv (12 November 2026), doi:10.26434/chemrxiv.15011779/v3, shows that a self-normalized effective sample size stays high when a generative sampler misses a basin. The abstract includes the real LJ38 potential among model landscapes of up to 414 dimensions, and a Langevin sweep of LJ38 as the single-trajectory analogue: an unbiased run reports nothing about basins it has not reached. The only free-energy shift the abstract quotes is for Trp-cage, 0.417 kcal/mol from omitting the native basin. That shift is not a Lennard-Jones energy.

The sealed LJ38 map records a potential-energy search for the truncated octahedron. This preprint does not report a potential energy, so it does not contradict the Cambridge value or that map. A Langevin sweep and a generative-sampler coverage are not the force-call hit rate. It does not warrant a head-to-head on the sealed map or on the CREST table.

Cite `gangadharaiahSampler2026`.

## 2026-11-16 — Tunneling in the prism, the cage, and the book

Tokić, Eraković, and Cvitaš, Physical Chemistry Chemical Physics 27, 6938--6957 (2025), doi:10.1039/d5cp00155b, compute tunneling splittings of the low-lying water hexamer isomers. The record has no day. The abstract determines those splittings in vibrationally excited states of the prism and in the ground state of the cage and the book, with modified WKB in full dimensionality. Tokić and Cvitaš already have the prism-only calculation filed as `tokicPrism2025`. This paper adds Eraković and treats the cage and the book. The chair is absent.

The manuscript does not print a water-hexamer motif count, and it keeps a separate TIP4P reference. This paper does not report a TIP4P energy, a GFN2-xTB energy, or the withdrawn hexamer hit rates. A tunneling splitting is not a withdrawn hexamer hit rate. It does not warrant a head-to-head on the sealed maps or on the CREST table.

Cite `tokicHexamerIsomers2025` beside `tokicPrism2025`.

## 2026-11-16 — Global minima of hyperchlorinated gold clusters

Chen, Xu, Wang, Li, Veljković, Veličković, and Kong, Frontiers in Chemistry 14, 1986508 (1 October 2026), doi:10.3389/fchem.2026.1986508, report Au\(_n\)Cl\(_{n+5}^-\) for \(n\) from 2 to 7. The structures are scored at TPSSh/aug-cc-pVTZ/ECP60MDF, beside laser desorption/ionization mass spectra. The abstract says that, except for Au\(_2\)Cl\(_7^-\), the global minima are nearly planar zigzags. Terminal gold is in a tetracoordinate Au(III) state and internal gold is in an Au(I) state. It says aurophilicity emerges at Au\(_4\)Cl\(_9^-\).

Seven gold atoms sits outside 38, 55, 75, 98, and 104. The abstract gives no Cambridge energy and no water energy, so it does not contradict the hit targets or the withdrawn hexamer hit rates. It does not fill the open ASE, AGOX, and GMIN kit. A head-to-head would be one of these chloride clusters on TPSSh. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

Cite `chenGoldChloride2026`.

## 2026-11-16 — Lower Thomson energies at three Cambridge sizes

Shao, Wang, Liu, and Peng, arXiv:2611.17776 (13 November 2026), report configurations of the Thomson problem at 912, 1382, and 2502 charges. The energies they give lie 0.0036186, 0.0109730, and 0.0614033 below the Cambridge Cluster Database values, and they say exact integer arithmetic certifies the gaps. The abstract says the largest-\(N\) entries in that database were set in October 2026. The search is unconstrained replica-exchange basin hopping, started from the database configurations, with a shared pool of minima, recombination after a geometric relabelling, and gradient-only polishing. Replica-exchange basin hopping alone found the 912-charge and 1382-charge configurations, the former in one of five runs. They say polishing alone lowered two database entries by more than the threshold at which their pipeline reports a candidate, and that those two records were spurious until the candidates were compared with the polished database energies.

Amore and Wales already search this problem on a sphere, filed as `amoreThomson2026`. Meadows already deposits a 436-charge candidate, filed as `meadowsThomson2026`. Lavrov and Nikonov search the disk, filed as `lavrovThomsonDisk2026`. The sizes 912, 1382, and 2502 are not those records. This note does not recompute the configurations. The energies are Coulomb energies on a sphere. They do not contradict the Cambridge Lennard-Jones energies, or the withdrawn hexamer hit rates. The comparison they describe is a polished baseline on the Thomson table. It is not the force-call hit rate. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

Cite `shaoThomson2026`. Keep the three gaps out of the Lennard-Jones table.

## 2026-11-16 — Global minima across transition-metal compositions

Li, Wang, Li, Shi, Liu, and He, Nature Communications 17, 10065 (22 August 2026), doi:10.1038/s41467-026-77099-7, map the thermodynamics of transition-metal clusters. The abstract says automated first-principles calculations produced about 93,000 global-minimum structures, and that a cluster-transformer-encoder network then predicts atomization energies, to about 40 meV per atom, for 9.13 million compositions. The set covers 30 d-block metals and the ligand elements carbon, nitrogen, oxygen, and sulfur. The abstract says the cluster atomization energies correlate with bulk cohesive energies, and that the map picks out heteronuclear stabilization and the stability of noble-metal-doped oxide clusters.

The manuscript sizes are Lennard-Jones. The abstract gives no Cambridge energy and no water energy, so it does not contradict the hit targets or the withdrawn hexamer hit rates. It does not fill the open ASE, AGOX, and GMIN kit. A head-to-head would be one of these metal clusters on the first-principles surface they use. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

Cite `liClusterThermodynamics2026`.

## 2026-11-16 — Alloy and boron structure searches

Vaneeva, Mikhailova, Lepeshkin, Maltsev, and Oganov, Journal of Cluster Science 37, 140 (27 August 2026), doi:10.1007/s10876-026-03099-8, predict structures of Al\(_n\)B\(_m\) clusters with \(n\) and \(m\) from 0 to 16. The abstract says the low-energy motifs follow the boron subnetwork, from isolated boron atoms in an aluminium framework to dense boron networks. It names Al\(_{13}\) and Al\(_{12}\)B as the enhanced-stability sizes, consistent with the mass spectra they cite. Sixteen atoms of each element sits outside 38, 55, 75, 98, and 104. The abstract gives no Cambridge energy.

Zhu, Deng, Bao, and Liu, ACS Omega 11, 54077--54087 (29 August 2026), doi:10.1021/acsomega.6c04564, search SnAu\(_n\) for \(n\) from 2 to 20. The abstract says the lowest-energy structures come from CALYPSO, refined at B3PW91/LANL2DZ. Through eight gold atoms the tin stays on a peripheral site, in geometries that are planar or three-dimensional. From nine gold atoms the tin is progressively enclosed, and from fifteen gold atoms it sits in a high-coordination cage. The abstract names SnAu\(_4\), SnAu\(_8\), and SnAu\(_{16}\) as the magic sizes. Twenty gold atoms sits outside the manuscript sizes.

Nie, Lu, Guo, Shen, Cui, Tian, Shao, Zhang, and Li, International Journal of Quantum Chemistry 126, e70302 (20 October 2026), doi:10.1002/qua.70302, search lithium-doped B\(_8^-\) with CALYPSO. The abstract says lithium reconstructs the planar boron framework into a three-dimensional structure, with the lithium at the edge of the boron ring, and that the umbrella-shaped \(C_{7v}\) cluster is the stable form they report. Eight boron atoms sits outside the manuscript sizes. Gong and co-workers already use CALYPSO on iridium, filed as `gongIridium2026`. Lu and co-workers already use CALYPSO on ruthenium-doped silicon, filed as `luRutheniumSilicon2026`. Those searches are iridium and ruthenium--silicon. These two are tin-doped gold and lithium-doped boron.

Sireci, Hoffman, Sharapa, Gambu, van Steen, and Studt, ACS Catalysis 16, 19336--19351 (14 September 2026), doi:10.1021/acscatal.6c04886, place manganese on cobalt nanoparticles with a genetic algorithm driven by a machine-learning potential. The particles are 6 to 8 nm, in face-centred cubic and hexagonal close-packed cobalt. The abstract says the manganese is hydroxylated under Fischer--Tropsch conditions, and that after activation the stoichiometry runs from MnO to MnO\(_{1.5}\). A particle of that diameter is not LJ38 through LJ104.

None of the four quotes a Cambridge Lennard-Jones energy or a hexamer hit rate, so none contradicts the hit targets or the withdrawn hexamer hit rates. None fills the open ASE, AGOX, and GMIN kit. A head-to-head would be Al\(_n\)B\(_m\) on the surface used for that prediction, SnAu\(_n\) at B3PW91, LiB\(_8^-\) on the density functional they use, or manganese on one of the cobalt particles. None warrants a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

Cite `vaneevaAlb2026`, `zhuSnau2026`, `nieLithiumBoron2026`, and `sireciManganese2026`.

## 2026-11-16 — A Lennard-Jones dividing surface, and conformer searches away from the hexamer

Ketter and Madsen, Journal of Chemical Theory and Computation 22, 5797--5806 (1 June 2026), doi:10.1021/acs.jctc.6c00679, resample Langevin dynamics so the trajectory stays on configurations with a chosen number of negative Hessian eigenvalues. The abstract says the tests are a two-dimensional model, the isomerization of a Lennard-Jones cluster, the decomposition of isopropyl alcohol, and CO dissociation on Co(001) with and without explicit water. Madsen is an author of the diffusion search already filed as `adelGuidedDiffusion2026`, which names LJ38. This abstract does not name 38, 55, 75, 98, or 104, and it does not report a new global-minimum energy. A dividing surface is not the hop's hit rate.

Qin, Shi, Tan, Liu, Zhang, and Lu, arXiv:2604.27636 (30 April 2026), couple a diffusion model to physical forces and call the method generative structure search. The abstract says the same process limits to diffusion on one side and to random structure search on the other. On molecular and crystalline tests it says the search recovers diverse metastable structures at more than tenfold lower sampling cost than random structure search, and that it still works for compositions outside the training set. The molecular code deposit, for aspirin conformers, is doi:10.5281/zenodo.23633742 (25 October 2026). The hexamer comparison is GFN2-xTB against CREST 3.0.2. This preprint does not report the withdrawn hexamer hit rates. A sampling cost against random structure search is not the force-call hit rate.

van de Ven, Cuppen, and Galimberti, Journal of Chemical Theory and Computation 22, 11471--11483 (23 October 2026), doi:10.1021/acs.jctc.6c01326, release SPICES. A history-dependent bias follows a spectrum rather than the energy. The abstract says the method finds the diphenylalanine conformer that matches the spectrum, among 400 stable conformations, in a median of 22 spectral calculations, and that the search does not depend on how far that conformer sits above the global minimum. A spectral assignment is not a water-hexamer motif count. The manuscript does not print one.

Cañete-Arché, McGinley, Castro-Latorre, Watson, and García-Melchor, Research Square (7 October 2026), doi:10.21203/rs.3.rs-11013614/v1, release TASTET. The abstract says the package selects structures by geometry before an electronic-structure calculation. Selecting 3 percent of a 949-member rhodium-complex conformer ensemble recovered the principal energetic regions. Selecting 0.3 percent of 10,000 oxide-supported metal nanocluster structures recovered the dominant structure--energy relationships. The selection is not a generator.

None of the four reports the withdrawn hexamer hit rates or an energy below the Cambridge hit targets. Leave the CREST table on 3.0.2. None warrants a head-to-head on that table or on the sealed Lennard-Jones maps. The open comparison with de Souza's GOAT stays the bare hexamer.

Cite `ketterSaddle2026`, `qinGenerative2026`, `vandevenSpices2026`, and `caneteTastet2026`.

## 2026-11-16 — Minima hopping on oxide vacancies, and a carbon landscape through ASE

Liu, Zhang, Woodley, Goedecker, Catlow, Sokol, and co-workers, Journal of the American Chemical Society 148, 44973--44983 (7 October 2026), doi:10.1021/jacs.6c15378, search cation vacancies in metal oxides. Minima hopping on machine-learned potentials proposes the configurations. Hybrid quantum-mechanics/molecular-mechanics embedded clusters and periodic density-functional calculations follow. The abstract says a relaxation that starts from the lattice vacancy can miss a reconstruction. For charge-neutral vacancies in oxides whose cations have formal oxidation state +4 or higher, the preferred defects contain O--O bonds or O--O--O chains, with bond lengths of about 1.4 angstroms, and the formation energy can drop by up to several electronvolts. At lower oxidation states the conventional vacancy remains preferred at charge neutrality, and a positive charge can reverse that preference. The abstract says these defects need a global structure search.

The embedded cluster is a quantum-mechanics region inside an oxide. It is a bulk vacancy, not a free Lennard-Jones cluster and not the water hexamer. The abstract gives no Cambridge energy, so it does not contradict the hit targets or the withdrawn hexamer hit rates. Goedecker is an author of the minima-hopping code already filed as `krummenacherMinimaHopping2024`. This paper runs that search on vacancies. The manuscript prints basin hopping on tag 3.29.0, including 1 of 12 on LJ55. This paper does not run that comparison, and it publishes no basin-hopping hit rate. A head-to-head would be one of these vacancies on the potential they use. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

Neuman, Park, Wilson, and Wales, The Journal of Physical Chemistry Letters 17, 11747--11753 (21 August 2026), doi:10.1021/acs.jpclett.6c02357, map an 8-atom periodic cell of carbon by discrete path sampling. MACE-MATPES-r2SCAN-0 supplies the energy, the forces, and the stress through an Atomic Simulation Environment interface. The abstract compares the enthalpy landscape with the experimental phase diagram and adds a dispersion correction on selected crystals. Eight periodic atoms are not LJ38. The manuscript prints basin hopping on tag 3.29.0, including 1 of 12 on LJ55. This paper uses ASE as the calculator interface for discrete path sampling. It publishes no basin-hopping hit rate and no Cambridge energy, so it does not contradict the hit targets or the withdrawn hexamer hit rates. A head-to-head would be that carbon cell on MACE. It does not warrant a head-to-head on the sealed maps or on the CREST table.

Cite `liuOxideVacancy2026` and `neumanCarbonLandscape2026`.

## 2026-11-16 — Thomson configurations imaged in helium droplets

Pohl, Mayerhofer, Liu, Mizouri, Sha, Mahmoodi Darian, Zappa, Ellis, Wales, Yang, and Scheier, Physical Review Letters 137, 183001 (26 October 2026), doi:10.1103/qby4-bm6q, image like charges on the surface of superfluid helium nanodroplets. Singly charged gold nanoparticles tag the charges, and transmission electron microscopy records the imprints. The abstract says the images run from finite-\(N\) Thomson minima to curvature-frustrated Coulomb crystals. The DOI, the volume, and the article number were read from the Physical Review Letters landing page.

Amore and Wales already search this problem computationally, filed as `amoreThomson2026`. Shao already reports three Cambridge Coulomb energies below the database, filed as `shaoThomson2026`. This letter is an experiment. The abstract quotes no new Coulomb energy, so it does not replace those records or the Cambridge Lennard-Jones energies. The gold nanoparticles tag surface charges. They are not a search for the global minimum of a bare gold cluster, and they do not continue the minima-hopping gold searches already on file. The abstract gives no hexamer count, so it does not contradict the withdrawn hexamer hit rates. An electron-microscopy imprint is not the force-call hit rate. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

Cite `pohlThomsonImaging2026`. Keep the images out of the Lennard-Jones table and out of the gold-cluster comparisons.

## 2026-11-16 — A two-valley trap with a Lennard-Jones interaction

Daskin, doi:10.5281/zenodo.23281107 (12 October 2026), prices a real-time quantum simulation of tunneling for small clusters of light atoms. The model is \(N\) distinguishable particles in a two-valley trap with a Lennard-Jones interaction. The deposit says the note is not submitted to a journal. It also says an analysis of the prepared state does not support reading the resource bounds as a window between a tensor-network wall and a quantum computer. For five particles or fewer, the start state lies on essentially two eigenstates. The DOI was read from the Zenodo record.

Fiorentino and Marzari already score the Cambridge clusters, including LJ38, filed as `fiorentinoQuantumAnnealing2026`. This deposit does not use those minima. It gives no energy at 38, 55, 75, 98, or 104, so it does not contradict the hit targets or the withdrawn hexamer hit rates. A resource bound on a two-valley trap is not the force-call hit rate. It does not warrant a head-to-head on the sealed maps or on the CREST table.

Cite `daskinLjTunneling2026`. Keep the two-valley model out of the Lennard-Jones table.

## 2026-11-16 — Analytic xTB Hessians, and divide-and-conquer g-xTB

Pracht and Rindt, ChemRxiv (3 September 2026), doi:10.26434/chemrxiv.15008278/v1, give analytic nuclear Hessians, dipole derivatives, and polarizability derivatives for GFN0-xTB, GFN1-xTB, and GFN2-xTB, on the public interfaces of tblite. The abstract says the response properties match finite-difference references at the noise floor. The preprint does not search a conformer ensemble.

Pracht, Dittmer, Müller, and Rindt, ChemRxiv (7 August 2026), doi:10.26434/chemrxiv.15007156/v1, present DC-g-xTB, a divide-and-conquer form of g-xTB. On a 1500-atom water cluster the abstract says the default partition reproduces the full g-xTB energy to 2.5 microhartree per atom, with the buffer radius as the convergence parameter. Smooth partition weights, the abstract says, still leave the forces non-conservative, so they do not by themselves supply a surface for molecular dynamics.

Froitzheim, Müller, Hansen, and Grimme already introduce g-xTB, filed as `froitzheimGxtb2025`. These two preprints add GFN response properties and a reduced-scaling g-xTB. The 2.5 microhartree per atom is a partition error against full g-xTB on that 1500-atom cluster. It is not a hexamer gap on GFN2-xTB, and it is not the withdrawn hexamer hit rates. Neither preprint mentions a user seed. CREST's newest numbered release, checked again on 16 November 2026, is still v3.0.2, and the master tip is still the 16 June 2026 CMake fix, so the sentence that CREST 3.0.2 exposes no seed still stands. Leave the CREST table on 3.0.2 and on GFN2-xTB. Neither preprint warrants a head-to-head on that table or on the sealed Lennard-Jones maps.

On the same check, ASE 3.29.0 is still the newest tag on the GitLab tag list and on PyPI, and the master tip is still the 14 November 2026 merge of the MPI hook. AGOX v3.11.1 is still the newest tag, and the dev tip is still the 5 May 2026 import fix. pele v0.1.2 and xtb v6.8.0 are still the newest releases. No bibliographic entry for the tag check: a tag date is not a DOI.

Cite `prachtXtbHessian2026` and `prachtDcGxtb2026`. Keep the 2.5 microhartree per atom out of the hexamer table.

## 2026-11-16 — Small alloy clusters, carbon dioxide on gold, and a nanoparticle search

Antal and Höltzl, ACS Omega (13 November 2026), doi:10.1021/acsomega.6c05381, report geometries and carbon-dioxide paths for small gallium--nickel clusters. The abstract names Ni\(_4\), Ga\(_2\)Ni\(_3\), and Ga\(_4\)Ni\(_2\), and it says Ga\(_2\)Ni\(_3\) lets products leave more readily. The record has no volume or pages yet. Four, five, and six metal atoms all sit outside 38, 55, 75, 98, and 104.

Nguyen and co-workers, ACS Omega 11(46), 73141--73155 (published online 12 November 2026; print 24 November 2026), doi:10.1021/acsomega.6c11744, compute hydrogen dissociation on anionic aluminium--scandium clusters of 13 atoms. The abstract names Al\(_9\)Sc\(_4^-\) as the case with a submerged barrier. Thirteen atoms sits outside the manuscript sizes.

Haakansson, Rubli, Vesty, Lushchikova, Bakker, and Mackenzie, ChemPhysChem 27, e70623 (10 November 2026), doi:10.1002/cphc.70623, assign carbon dioxide bound to Au\(_n^+\) for \(n\) from 4 to 11. Infrared spectra from a free-electron laser are matched to quantum-chemical structures. The record gives issue 21. The abstract says the carbon dioxide stays linear, binds through one oxygen to one gold atom, and that further carbon dioxide molecules bind in the same way. Eleven gold atoms sits outside the manuscript sizes. Bare gold anions are already filed as `aguadoGoldAnions2026` and `anGoldAnions2026`. This paper is a carbon-dioxide complex of a cation.

Wu, Jia, and co-workers, ACS Catalysis 16(22), 22888--22902 (published online 29 October 2026; print 20 November 2026), doi:10.1021/acscatal.6c06280, release ARCADE. The abstract says an iterative search builds irregular multielement nanoparticles in place of a full enumeration, then scores sites for carbon-dioxide reduction. The particles are catalyst models.

None of the four quotes a Cambridge Lennard-Jones energy or a hexamer hit rate, so none contradicts the hit targets or the withdrawn hexamer hit rates. None fills the open ASE, AGOX, and GMIN kit. A head-to-head would be Ga\(_2\)Ni\(_3\), Al\(_9\)Sc\(_4^-\), Au\(_n^+\) with carbon dioxide, or one ARCADE nanoparticle, each on the surface used in that paper. None warrants a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

Cite `antalGalliumNickel2026`, `nguyenAluminiumScandium2026`, `haakanssonGoldDioxide2026`, and `wuArcade2026`.

## 2026-11-16 — A planar four-point minimum, and a crystal-structure survey

Luo, arXiv:2611.16990 (12 November 2026), classifies the minimizers of four points in the plane under a general Lennard-Jones potential \(V(r)=r^{-p}-br^{-q}\). For \(b\le 0\) the abstract says no minimizer exists. For \(b>0\) the minimizer is unique up to rotation and translation: a square when a stated threshold in the exponents is at least one, and otherwise a rhombus whose angle lies between \(\pi/3\) and \(\pi/2\).

The three-dimensional results already on file stop at small sizes. Shen settles the pentagonal bipyramid at seven atoms. Kuznetsov and Sahinidis settle five and six. This letter is four points in the plane. It gives no energy at 38, 55, 75, 98, or 104, so it does not contradict the Cambridge hit targets or the withdrawn hexamer hit rates. It does not extend those three-dimensional results, and the sentence that they stop at seven atoms still stands. It does not warrant a head-to-head at the manuscript sizes.

Hu and Feng, arXiv:2611.17670 (13 November 2026), survey crystal structure prediction from 1996 through October 2026. The abstract says benchmarks reveal no universally dominant approach. The text describes basin hopping as a perturbation followed by relaxation, with acceptance on the relaxed energies, and minima hopping as a short molecular-dynamics escape followed by relaxation. It names GOFEE and AGOX as atomistic frameworks whose original demonstrations focused largely on clusters and surfaces, and it names AGOX again as a package that can hold several algorithms. A software directory in the companion repository is a snapshot of 17 October 2026.

The survey does not mention Lennard-Jones clusters, the water hexamer, CREST, or GOAT. It reports no Cambridge energy and no hit rate, so it does not contradict the hit targets or the withdrawn hexamer hit rates. It does not fill the open ASE, AGOX, and GMIN kit. The GOFEE and AGOX cluster demonstrations it points to are the searches already on file. Checked again on 16 November 2026, ASE 3.29.0, AGOX v3.11.1, CREST 3.0.2, and pele 0.1.2 are still the pins already recorded, and the survey's October snapshot does not move them. It does not warrant a new head-to-head.

Cite `luoFourPoints2026` and `huCrystalSurvey2026`.

## 2026-11-16 — A quantum decomposition of the hexamer cage, and GFN1 fragmentation

Patra, Ghosh, Patkhedkar, and Maitra, arXiv:2610.32968 (23 October 2026), decompose electronic-structure problems for sample-based quantum diagonalization. The abstract says the water hexamer cage, a 120-qubit problem, is split into six 20-qubit monomers and stitched under a dimeric approximation, and that the result agrees with the reference classical methods. The cage is the target of that decomposition. The abstract does not search for it.

The manuscript names archived GFN2-xTB classes in a caption and does not print a water-hexamer motif count. It keeps a separate TIP4P reference. This preprint does not report a GFN2-xTB energy, a TIP4P energy, or the withdrawn hexamer hit rates. A qubit decomposition of one cage geometry is not a withdrawn hexamer hit rate. It does not warrant a head-to-head on the sealed maps or on the CREST table.

Einsele and Mitrić, Journal of Chemical Theory and Computation (13 November 2026), doi:10.1021/acs.jctc.6c01291, release FMO-xTB. The record has no volume or pages yet. The abstract combines the fragment molecular orbital method with GFN1-xTB, for two-body and three-body expansions, with analytic gradients. Water clusters are one of the benchmarks against nonfragmented xTB, beside anthracene aggregates and pentacene supercells. The deviation it quotes, on the order of \(10^{-4}\) hartree, is for those organic semiconductor systems.

The hexamer comparison is a bare cluster at GFN2-xTB in xtb 6.7.1, against CREST 3.0.2. FMO-xTB measures a GFN1 fragmentation error against full GFN1-xTB. It does not report the withdrawn hexamer hit rates. The manuscript does not print a table of \(1\times 10^{-7}\) Eh gaps. It does not mention a user seed. Leave the CREST table on 3.0.2 and on GFN2-xTB. It does not warrant a head-to-head on that table.

Cite `patraHexamerQuantum2026` and `einseleFmoXtb2026`.

## 2026-11-16 — A copper borozene minimum, and an energy-only path search

Xu, Jiang, Liu, Dou, Yin, and Cui, Journal of Chemical Physics 165, 174309 (3 November 2026), doi:10.1063/5.0347651, report Cu\(_4\)B\(_8\). The abstract says the global minima are two-layered clusters, with a tetrahedral Cu\(_4\) unit on a B\(_8\) wheel. Born--Oppenheimer dynamics give a Cu\(_4\) rotation barrier of about 0.01 kcal/mol. Twelve atoms sits outside 38, 55, 75, 98, and 104.

Chang, arXiv:2611.03699 (29 October 2026), releases tReax_expedition, an energy-only search for reaction paths. The abstract says that on GFN2-xTB, eight of nine gas-phase reactions have sampled chain maxima within 0.76 kJ/mol of independently refined saddle energies, and that alanine dipeptide instead shows incomplete conformational relaxation. A saddle difference on a gas-phase reaction is not a hexamer gap.

Neither quotes a Cambridge Lennard-Jones energy or a hexamer hit rate, so neither contradicts the hit targets or the withdrawn hexamer hit rates. Neither fills the open ASE, AGOX, and GMIN kit. A head-to-head would be Cu\(_4\)B\(_8\) on the surface used in that paper, or one of those gas-phase reactions on GFN2-xTB. Neither warrants a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

Cite `xuCopperBorozene2026` and `changPathway2026`.

## 2026-11-16 — The manuscript cites GOAT, and the printed gap is at sixteen waters

The 11 November note said the manuscript does not cite de Souza. The manuscript cites `deSouzaGoat2025` and says the paper compares GOAT with CREST. It prints no water-cluster energy from that paper.

The Wiley record of the same article, doi:10.1002/anie.202500393, read on 16 November 2026, is not limited to the abstract. On GFN2-xTB in the gas phase, the text says CREST and GOAT give the same results up to the octamer and then differ. For (H2O)16, GOAT finds an ice-derived structure with an ordered hydrogen-bond network, and CREST stops at a disordered configuration 1.45 kcal/mol above it. For (H2O)32, GOAT does not find that crystalline structure with the defaults, and it still finds lower minima. The figure caption says each algorithm was run three times, and the differences from the global minima are given in kcal/mol.

The hexamer hit rates are withdrawn. The hexamer sits inside the range the paper calls the same. The paper gives no seed count and no motif hit rate. The 1.45 kcal/mol gap is sixteen molecules. A head-to-head that uses this comparison is (H2O)16 at GFN2-xTB, with the three-run protocol the figure names. Keep 1.45 kcal/mol out of a hexamer table.

No new key. `deSouzaGoat2025` already carries that DOI.

## 2026-11-17 — An effective-atom genetic search, and hydroxide--water minima

Tahmassebpur, Lee, Méndez, Karapetyan, Shi, Muller, and Arias, arXiv:2610.28996 (20 October 2026), introduce hereditary effective-atom theory. A genetic algorithm relaxes positions, species, and population together. The crossover puts two parents on the same site and relaxes the combined structure. The abstract says the search beats conventional genetic-algorithm baselines on a missing 240-atom hydrogen sublattice, a 364-atom edge-dislocation core, and a 1150-atom interior of twisted-bilayer WSe\(_2\) taken from ptychographic constraints.

Larsen and co-workers already relax fractional existence on copper clusters, filed as `larsenFractional2023`. This preprint is a genetic algorithm on a sublattice, a dislocation, and a bilayer. It gives no Cambridge energy and no water energy, so it does not contradict the hit targets or the withdrawn hexamer hit rates. It does not fill the open ASE, AGOX, and GMIN kit. A head-to-head would be one of those three structures on the surface they use. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST hexamer table. The crystal-structure directory already filed as `huCrystalSurvey2026` is a snapshot of 17 October 2026. This preprint is dated 20 October.

Shao, Jacobson, and McCoy, The Journal of Physical Chemistry A 130, 8850--8857 (27 October 2026), doi:10.1021/acs.jpca.6c05833, rank hydroxide complexes with two to five water molecules at DLPNO-CCSD(T)(-F12). With four water molecules the abstract says the structure that binds three waters to the hydroxide lies roughly 10 cm\(^{-1}\) below the structure that binds four, in line with the photoelectron and infrared spectra. With five waters, four waters in the first shell are lowest, and a structure with three waters on the hydroxide and two in the second shell resembles low-energy isomers of (H\(_2\)O)\(_6\). Harmonic zero-point energy moves those gaps. DLPNO-CCSD(T)/aug-cc-pVTZ reproduces the complete-basis relative energies of these isomers.

The manuscript keeps neutral TIP4P clusters and does not print a water-hexamer motif count. Five waters around a hydroxide ion is not the neutral hexamer. The abstract gives no TIP4P energy, no GFN2-xTB energy, and no Cambridge energy, so it does not contradict the hit targets or the withdrawn hexamer hit rates. The resemblance to (H\(_2\)O)\(_6\) is a shape comparison. It is not a withdrawn hexamer hit rate. Keep the 10 cm\(^{-1}\) gap out of the hexamer table. It does not warrant a head-to-head on the sealed maps or on the CREST table.

On 17 November 2026 the release tags were unchanged. ASE 3.29.0 is still the newest tag on the GitLab tag list and on PyPI, and the master tip is still the 14 November 2026 merge of the MPI hook. AGOX v3.11.1 is still the newest tag, and the dev tip is still the 5 May 2026 import fix. CREST v3.0.2 is still the newest numbered release, and the master tip is still the 16 June 2026 CMake fix. pele v0.1.2 and xtb v6.8.0 are still the newest releases. The GMIN and OPTIM directory pages are still last modified on 17 March 2022.

Cite `tahmassebpurHeat2026` and `shaoHydroxideWater2026`.

## 2026-11-17 — GMIN/OPTIM socket bridge to ASE, and uMLIP topology hallucinations

Park, Pracht, Kavanagh, and Wales, arXiv:2611.19365 (14 November 2026), introduce a persistent socket interface connecting GMIN, OPTIM, and PATHSAMPLE to calculators available through the Atomic Simulation Environment (ASE). Keeping both the calculator and the socket connection active avoids repeated initialisation across landscape searches. They apply the bridge to gallium vacancies in \(\beta\)-Ga\(_2\)O\(_3\) using two NequIP potentials, building kinetic transition networks, disconnectivity visualisations, mean first-passage times, and heat capacities.

The manuscript scores GMIN on native Lennard-Jones 98 and 104, and prints the ASE hit counts, including basin hopping at 1 of 12 on LJ55. This persistent socket interface does not run that comparison, and it reports no Lennard-Jones or water-hexamer hit rate, so it does not contradict those printed counts. A head-to-head using this bridge would share one ASE calculator (such as those NequIP vacancy networks) rather than the native Lennard-Jones preset. The GMIN and OPTIM directory pages remain unchanged since 17 March 2022, while this preprint documents the new ASE coupling.

Liu, Wang, and Shen, arXiv:2611.21489 (16 November 2026), identify local topology hallucinations across MACE-MP-0a, CHGNet, and M3GNet (with SevenNet-Omni tested in a supplementary comparison) against fixed-cell PBE calculations on periodic \(s\)- and \(p\)-block structures. Two-against-one model consensus matched PBE on 55 of 57 positive-curvature directions but on only 5 of 56 negative-curvature directions; even unanimous negative predictions matched PBE in only 5 of 14 cases. In LiGe\(_2\)S, two MACE minima connected by a verified saddle relaxed into one PBE basin, and PBE relaxation returned nine of ten selected model minima to their reference basins. They pair a two-point directional curvature reference test with endpoint relaxation.

The manuscript searches directly on the Lennard-Jones, TIP4P, and GFN2-xTB surfaces without a machine-learned surrogate, so this finding contradicts no printed count. It reinforces the rule that structure-search candidates proposed on universal potentials must be re-evaluated on the target surface.

Cite `parkSocketInterface2026` and `liuTopologyHallucinations2026`.

## 2026-11-17 — Continuous MCTS on Au35, GMSAC, DRL review, and ML-steered generative searches

Banik, Loeffler, Chan, Manna, Yildiz, Peterka, and Sankaranarayanan, arXiv:2601.06444 (10 January 2026), present a continuous Monte Carlo tree search (`c-MCTS`) combining population-level decision trees, directional logistic surrogate sampling, and local LAMMPS relaxations. On the 35-atom Sutton--Chen gold cluster (`Au35`), `c-MCTS` locates the known global minimum in under 12,000 evaluations, compared with the 25,000 local minimisations reported by Doye and Wales for basin hopping, and the same framework is applied to silicene polymorphs, bulk Stillinger--Weber silicon, and Tersoff parameter fitting for Al nanoclusters (5--55 atoms).

This preprint reports no Lennard-Jones 38--104 hit rate and no water-hexamer energy, so it contradicts no Cambridge target or sealed map. It warrants a head-to-head on Sutton--Chen `Au35` at a shared evaluation and relaxation budget if metal-cluster benchmarks are added, while remaining outside the free Lennard-Jones and GFN2-xTB comparisons.

Zhang, Journal of Computational Chemistry 47, e70315 (13 January 2026), doi:10.1002/jcc.70315, releases GMSAC, pairing an improved genetic algorithm (symmetry-aware duplicate removal, adaptive operator probabilities, fitness maximisation) with EAM potentials for bulk alloys (`Al--Ag`, `Al--Cu`, `Au--Cu`, `Au--Pd`, `Pd--Al`, `Pd--Cu`, `Pt--Cu`, `Pt--Pd`). This sits in the same software family as `zhangGmmlp2026`, `zhangSgmsc2026`, and `zhangBhsms2026`, aimed at periodic solids rather than free clusters, and reports no Lennard-Jones or water-hexamer count.

Bin Qamar, Ahmad, Usman, Ahmad, Farooq, and Chen, Computational Materials Today 9, 100048 (March 2026), doi:10.1016/j.commt.2026.100048, review deep reinforcement learning for nanocluster global minimum search (`Deepcluster agent`, TRPO--ACSFs--EMT) against genetic algorithms and basin hopping. This is the survey behind `mubeenDrLClusters2026`, `ahmadPdmo2026`, `usmanPtni2026`, `mubeenAgpd2026`, and `mubeenAg152025`, and it gives no Lennard-Jones or water-hexamer counts.

Agarwal, Wang, Ryczko, and Singh, arXiv:2610.14999 (10 October 2026), release `DiffGA`, steering a frozen diffusion model (`MatterGen`) by evolving partially denoised intermediate states under an on-the-fly Gaussian process surrogate built on `MatterSim` graph embeddings with a prospective rank-correlation gate. Levy, Jain, Akhound-Sadegh, Kaba, and Ravanbakhsh, arXiv:2611.17462 (12 November 2026), introduce `Diffusion Tree Sampling` (`DTS`) with importance-corrected conditional proposals and multi-objective Pareto sampling for crystal generative models. Lo and co-workers, arXiv:2606.03199 (v2, 7 November 2026), release `Clari`, a unit-cell flow matching model for organic crystal structure prediction ranked by `UMA`, noting applicability to molecular crystals containing metal complexes and atom clusters. All three target periodic crystal structures rather than free Lennard-Jones or water clusters and contradict no manuscript number.

Cite `banikMcts2026`, `zhangGmsac2026`, `binQamarDeepcluster2026`, `agarwalDiffga2026`, `levyDiffusionTree2026`, and `loClari2026`.

## 2026-11-17 — Metal nanoclusters, LJ13 entropy, and LJ64 MLIP benchmarks

Tarrat and Loffreda, Small 22, e75018 (12 August 2026), doi:10.1002/smll.75018, survey 500 silver nanoparticles from 18 to 1654 atoms at the ab initio level, showing narrow competition between defective truncated octahedra and Marks decahedra and supporting kinetic trapping as the source of coexisting motifs. Alotaibi, Alruwaythi, and Abdulhussein, Nanoscale Advances 8, 3425--3440 (2026), doi:10.1039/d5na01067e, locate `Cu55` and `Cu13@Ni42` nanocluster structures using `ABCluster` and DFT for CO\(_2\) hydrogenation. Neither gives a Cambridge Lennard-Jones energy or a water-hexamer count.

Rauscher, arXiv:2609.18093 (17 September 2026), estimates Gibbs--Shannon entropy differences via stochastic interpolants without divergence evaluations, using the 13-atom Lennard-Jones cluster (`LJ13`) as a benchmark. Sandberg, Dusson, and Lam, arXiv:2610.14239 (9 October 2026), benchmark linear ACE, Behler--Parrinello HDNNP, and MACE against classical Lennard-Jones, EAM, and Stillinger--Weber potentials, including 64-atom cluster datasets. Neither performs global minimum search at LJ38--104, and neither contradicts the Cambridge hit targets.

Checked on 17 November 2026: ABCluster's newest release is v3.4 (7 January 2026, `isomer` \(I/I_h\) fix); ASE 3.29.0, AGOX v3.11.1, CREST v3.0.2 (master tip 16 June 2026), pele v0.1.2, and xtb v6.8.0 are unchanged, and the Cambridge Cluster Database Lennard-Jones table (`tables.150.html`) retains the same published minima at LJ38, LJ55, LJ75, LJ98, and LJ104.

Cite `tarratSilver2026`, `alotaibiCopperNickel2026`, `rauscherEntropy2026`, and `sandbergMlips2026`.

## 2026-11-17 — Hybrid GA+SSW, Gen-SSW, and Hiccup global PES searches

Liu, Liu, and Shang, Journal of Chemical Theory and Computation 22, 9847--9856 (7 September 2026), doi:10.1021/acs.jctc.6c01078, combine a genetic algorithm with stochastic surface walking (`GA+SSW`) for global potential-energy-surface discovery and automated long-range pathway mapping across superbasins. The tests include atomic clusters, ligand-protected clusters, molecular clusters, surface-supported clusters, atomic crystals, and molecular crystals, and the abstract reports significant exploration gains over standalone genetic-algorithm and stochastic-surface-walking baselines.

Liang, Guo, Tang, Guan, Tong, Li, and Liu, Journal of Chemical Theory and Computation 22, 11705--11718 (30 October 2026), doi:10.1021/acs.jctc.6c01420, pair an `SE(3)`-equivariant diffusion generator (`LASP-Gen`) with parallel short stochastic-surface-walking trajectories (`Gen-SSW`), finding low-energy polymorphs across `TiO2`, `LiFePO4`, `Ge2Sb2Te5`, boron allotropes, and phenol crystal. Chen, Chen, and Wang, Journal of Chemical Information and Modeling 66, 13284--13293 (13 October 2026), doi:10.1021/acs.jcim.6c02301, release `Hiccup`, combining universal neural-network-potential priors with hierarchical GA--MD sampling for global potential training on `Cu--Y--O`.

None of the three reports a Lennard-Jones 38--104 hit rate or a water-hexamer count, so none contradicts the Cambridge targets, the withdrawn hexamer counts. Hybrid `GA+SSW` is a competing cluster global-optimisation method outside the ASE, AGOX, and GMIN kit; any head-to-head against it requires a shared cluster potential and evaluation budget.

Cite `liuHybridGaSsw2026`, `liangGenSsw2026`, and `chenHiccup2026`.

## 2026-11-17 — Generative nested sampling on Lennard-Jones, 3D lattice minima, and water cooperativity

Coretti, Unglert, Falkner, Madsen, and Dellago, arXiv:2609.03193 (2 September 2026), introduce `NS-Flows`, replacing Markov-chain decorrelation inside nested sampling with a conditional normalizing flow trained on a sliding window of live sets. They diagnose permutation-induced multimodality on an 8-particle 2D Lennard-Jones system and benchmark periodic Lennard-Jones disks, cutting energy evaluations by two orders of magnitude and wall-clock time by roughly 30 percent. This extends the nested-sampling Lennard-Jones baselines (`maillardNested2025`, `yallupNested2026`) without reporting 3D `LJ38`--`LJ104` global minima or force-call hit rates.

Luo and Wei, arXiv:2611.19696 (15 November 2026), classify exact minimizers of the 3D Lennard-Jones lattice energy across covolume via Epstein zeta functions, proving the phase sequence from face-centered cubic to body-centered tetragonal to simple hexagonal. That proof concerns infinite lattices, leaving the 3D finite-cluster optimality proofs stopped at 7 atoms (`shenSevenParticle2026`) and 38 atoms and larger unproved (`lecomteDiameter2026`).

Zhang, The Journal of Chemical Physics 165, 094305 (1 September 2026), doi:10.1063/5.0345834, decomposes 1,169 `(H2O)4-23` cluster geometries at `B3LYP-D3(BJ)/def2-TZVP` into two-body and three-body terms and fits finite-size scaling models of hydrogen-bond cooperativity. Because it analyzes fixed DFT isomer sets rather than searching TIP4P or GFN2-xTB landscapes, it reports no TIP4P energy, the withdrawn hexamer counts and contradicts no manuscript claim.

Cite `corettiNsFlows2026`, `luoThreeDimLjLattice2026`, and `zhangWaterCooperativity2026`.

## 2026-11-17 — Conformer filtering, generative steering, and release check

Hübler, ChemRxiv (21 September 2026), doi:10.26434/chemrxiv.15009180/v1, implements a three-phase permutation-invariant conformer filter in `curcuma` using energy windows, rotational constants, and Vietoris--Rips persistence barcodes before `curcuma` or `molalign` permutations. Across 395 conformers, the preprint notes that semiempirical rankings can diverge from higher-level quantum-chemical orderings and that sequential RMSD pruning depends on comparison order, supporting our practice of reporting GFN2-xTB hexamer counts explicitly pinned to `xtb` 6.7.1 and 6.8.0.

Darouich, Geisler, Toney, Bien, Kästner, Kulik, and Niepert, arXiv:2609.34592 (28 September 2026), introduce `CurvFM` with frozen ML Hessian curvature supervision for conformer and transition-state generation on GEOM-QM9, while Cai, Jäger, Utkarsh, Segal, Deng, Subramanian, and Gomez-Bombarelli, arXiv:2610.38517 (28 October 2026), present `AtomSteer` for test-time constraint projection across crystal and conformer generators (`FlowMM`, `ET-Flow`, `Boltz-2`). Hryc, ChemRxiv (v2, 27 October 2026), doi:10.26434/chemrxiv.15001445/v2, proposes the 256-bit `CSH` conformer hash; Cinaroglu, ChemRxiv (29 September 2026), doi:10.26434/chemrxiv.15009672/v1, combines `ACOR` ant-colony docking with ring-conformer ensembles in AutoDock Vina; and Damjanovic and Ochoa, RSC Medicinal Chemistry (8 October 2026), doi:10.1039/d6md00676k, benchmark cyclic-peptide conformer predictors against physics-based simulations. None reports a water-hexamer motif rate or GFN2-xTB energy, and none contradicts the withdrawn hexamer hit rates. The manuscript does not print a table of \(1\times 10^{-7}\) Eh gaps.

Checked via HTTP on 17 November 2026: `crest-lab/crest` newest numbered release remains `v3.0.2` (25 August 2024; master tip 16 June 2026, `cfdc301f`); `grimme-lab/xtb` remains `v6.8.0` (5 November 2026); ORCA's newest numbered release on FACCTs remains `ORCA 6.1.1` (9 December 2025; no new GOAT release); `agox/agox` on GitLab and PyPI remains `v3.11.1` (4 February 2026; `dev` tip `22d94a6f`, 5 May 2026; GOFEE remains integrated in `agox.algorithms.gofee` and the 3.11.2 docs banner is untagged); `ase/ase` on GitLab and PyPI remains `3.29.0` (21 June 2026; `master` tip `c879478d`, 14 November 2026); `pele-python/pele` on GitHub and PyPI remains `v0.1.2` (12 October 2026); and the Cambridge GMIN landing page still has `Last-Modified` 17 March 2022 (`software.html` 13 September 2026, daily `svn.tar.bz2` archive 17 November 2026, no new versioned release).

Cite `hueblerCurcumaFilter2026`, `darouichCurvFm2026`, `caiAtomSteer2026`, `hrycCsh2026`, `cinarogluRingConformer2026`, and `damjanovicCyclicPeptide2026`.

## 2026-11-18 — Particle-swarm search of carbon clusters through C20

Kuchmina, Tsang, Wei, Lorenz, Santana-Bonilla, and de Tomas, ChemRxiv (17 November 2026), doi:10.26434/chemrxiv.15012403/v1, map carbon clusters from C3 through C20 with particle swarm optimisation coupled to semiempirical methods. They compare the structures and energies with density-functional theory and GAP-20, test initialisation and sampling choices, and add a self-consistent-field restart for failed electronic calculations. The abstract says the unbiased search follows the change from chains through rings and polycyclic structures to the canonical C20 cage.

These are carbon clusters on semiempirical, density-functional, and GAP-20 surfaces. The abstract gives no Cambridge Lennard-Jones energy and no water-hexamer count, so it does not contradict the hit targets or the withdrawn hexamer hit rates. It does not fill the open ASE, AGOX, and GMIN kit. A head-to-head would be one of C3--C20 on a shared Hamiltonian and search budget. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST table.

On 18 November 2026 the release APIs and tag lists were unchanged: CREST v3.0.2, AGOX v3.11.1, ASE 3.29.0, GOFEE v0.1.0, and pele v0.1.2 remain the newest numbered tags. The GitHub and GitLab repository searches found no official release repository for de Souza's GOAT or for GMIN.

Cite `kuchminaCarbon2026`.

## 2026-11-19 — Batched GFN-xTB and two conformer generators

Lu, Xu, Zhu, Gu, and Zeng, arXiv:2611.24807 (18 November 2026), release xTBloom, a GPU batching library for repeated GFN-xTB energy and force evaluations. It groups work by atomic-orbital count, keeps independent self-consistent-charge and failure states, and uses a ragged layout rather than padding every system to one size. The tests cover GFN2-xTB on QM9 and OMol25, finite-difference forces, controlled failures, and a LAMMPS interface for batching across sampling windows. This is an evaluation backend for conformational and free-energy sampling, not a new conformer-search algorithm.

Cheng and co-workers, arXiv:2611.19072 (14 November 2026), introduce Nahual, a decoder-only autoregressive diffusion model over mixed text and three-dimensional molecular sequences. Its twelve training tasks include microsolvation, molecular conformer search, and adsorption on metal surfaces. The abstract reports one set of weights across all tasks, but it does not report a water-hexamer motif hit rate or a Lennard-Jones minimum.

Lema-Saavedra and Fernandez-Ramos, arXiv:2611.10564 (7 November 2026), derive symmetry equivalences in Cremer--Pople phases before Cartesian reconstruction and geometry optimisation. Their reduced phase domains remove symmetry-equivalent ring-puckering samples, including extensions for one heteroatom and for two identical heteroatoms. The cyclohexadecane example is a ring-conformer enumeration, not a free-cluster global optimisation.

None of these papers reports a TIP4P or GFN2-xTB water-hexamer energy or a Cambridge Lennard-Jones energy. The manuscript does not print a water-hexamer motif count or a table of \(1\times 10^{-7}\) Eh gaps. xTBloom does not recompute the withdrawn hexamer hit rates, so the archived relaxations remain pinned to xtb 6.7.1. Nahual and the ring-puckering construction do not fill the ASE, AGOX, and GMIN comparison kit. They do not contradict a manuscript number and do not require a new head-to-head on the current benchmarks.

Cite `luXtbloom2026`, `chengNahual2026`, and `lemaSaavedraRingPuckering2026`.

Robles-Navarro, Cooper, Travesset, and Schwerdtfeger, arXiv:2611.07197 (4 November 2026), analyze periodic Barlow stackings interacting via generalized \((n,m)\)-Lennard-Jones potentials and show near-linear variation of cohesive energy and vibrational entropy with fcc stacking fraction between hcp and fcc.
Because this treats infinite periodic packings, it leaves the 3D finite-cluster optimality proofs stopped at 7 atoms (`shenSevenParticle2026`) and 38 atoms and larger unproved (`lecomteDiameter2026`).

Cite `roblesNavarroBarlow2026`.

## 2026-11-20 — Minima hopping and machine-learned crystal structure prediction

Seifert, Marques, and Botti, arXiv:2609.31277 (25 September 2026), run high-throughput minima hopping combined with density-functional theory across CuI-based ternary \(X\text{--Cu--I}\) compounds, identifying 58 candidate \(p\)-type transparent conductors, 49 previously unreported. Patel, Patel, and Jha, arXiv:2611.22332 (17 November 2026), combine a crystal structure search with PBEsol density-functional calculations on GaAs up to 80 GPa and 1000 K.

Wakai, Seko, and Tanaka, The Journal of Chemical Physics 165, 144104 (9 October 2026), doi:10.1063/5.0343808, also arXiv:2503.22596, enumerate crystal phases of elemental silicon up to 100 GPa and 1000 K by global structure prediction and self-consistent phonon calculations on polynomial machine-learning potentials. Lim, Hwang, and Han, arXiv:2611.23760 (18 November 2026), release `XCAPE`, an evolutionary crystal structure prediction framework constrained by powder X-ray diffraction data and accelerated with a universal machine-learning interatomic potential, recovering 71 of 77 simulated and 12 of 12 experimental reference structures plus 10 DFT-confirmed candidates within 10 meV/atom of the convex hull. Xiaobo and Lai, arXiv:2611.22050 (17 November 2026), release `DSADiff`, a diffusion model for crystal structure prediction conditioned on complexity and composition-imbalance metrics.

All five target periodic bulk crystals rather than free Lennard-Jones, Morse, Gupta, or water clusters. None reports a Cambridge Lennard-Jones hit rate, a TIP4P count, or a GFN2-xTB hexamer count, and none contradicts any claim or number in the manuscript or adds a missing cluster head-to-head.

Cite `seifertCuiMinima2026`, `patelGaas2026`, `wakaiPolynomialMlp2026`, `limXcape2026`, and `xiaoboDsadiff2026`.

## 2026-11-20 — Water clusters, sparse MLIP Hessians, generative sampling, and release check

Jin, Zhang, Yang, Li, Wang, and Gao, arXiv:2611.24188 (18 November 2026), study concerted proton transfer in a water hexamer confined between two graphene sheets using coupled-cluster and density-functional calculations, finding that orbital stabilization of the transition state by the graphene walls lowers the barrier. Nguyen and Xantheas, Journal of Chemical Theory and Computation 22, 9888--9900 (22 September 2026), doi:10.1021/acs.jctc.6c01287, decompose the MP2 correlation contribution to water-cluster binding energies via localized excitations, showing convergence at the two-body level. Neither is a global cluster search on TIP4P or GFN2-xTB, and neither contradicts the withdrawn hexamer hit rates. The manuscript does not print a table of \(1\times 10^{-7}\) Eh gaps.

Thiede, Burger, and Aspuru-Guzik, arXiv:2609.24720 (21 September 2026, revised 4 November 2026), compute exact molecular Hessians of local machine-learning interatomic potentials in \(O(N)\) time by sparse automatic differentiation, benchmarking alkane chains, water clusters, and \(A\beta40\) conformers. B E and Mondal, Journal of Chemical Theory and Computation 22, 9343--9359 (7 September 2026), doi:10.1021/acs.jctc.6c01009, compare denoising diffusion and rectified-flow generative samplers across a multimodal two-dimensional potential, Trp-cage, and an intrinsically disordered protein. Neither performs cluster global optimisation or reports a hexamer motif hit rate, and neither contradicts any claim in the manuscript.

Release checks on 20 November 2026 found no new numbered releases: `pele-python/pele` remains `v0.1.2` (12 October 2026), `crest-lab/crest` remains `v3.0.2` (25 August 2024; master tip `cfdc301f`, `Fix CMake finder (#487)`, 16 June 2026), `grimme-lab/xtb` remains `v6.8.0` (5 November 2026), `agox/agox` remains `v3.11.1` (4 February 2026; `dev` tip `22d94a6f`, 5 May 2026; GOFEE remains integrated in AGOX), `ase/ase` remains tagged at `3.29.0` (21 June 2026; `master` tip updated 18 November 2026 to `3ee253f9`), FACCTs still lists `ORCA 6.1.1` as the newest public ORCA release (`docs/orca/6.2/manual/` returns the FACCTs login gate), and the Cambridge `GMIN` landing page remains dated 17 March 2022 (`software.html` 13 September 2026).

Cite `jinGrapheneHexamer2026`, `nguyenWaterMbe2026`, `thiedeSparseHessian2026`, and `beConvergence2026`.

## 2026-11-20 — Environment-aware conformers, planar boron search, and GPU water-cluster forces

Yan, Sriram, Ulissi, Cho, Chen, and Miller, arXiv:2610.36280 (26 October 2026), introduce `EVA-Flow`, a flow-matching conformer generator pretrained on `GEOM-QM9`, `GEOM-DRUGS`, `SPICE`, `CREST`-relaxed `SPICE`, and `OE62`, and fine-tuned and evaluated across vacuum (`GEOM-DRUGS`), protein-ligand docking (`PDBBind`), implicit-water solvation (`Aquamarine`), and crystal packing (`COD`). Their dataset pipeline relaxes `SPICE` conformations with `CREST v3.0.2`, and under a four-sample evaluation budget `EVA-Flow` is compared against `RDKit ETKDG+MMFF` in all four environments and against `GFN2-xTB` with `ALPB-water` implicit solvation on `Aquamarine` (where both physical references score `R-COV 0.006` against `0.949` for `EVA-Flow`). Because the benchmarks test organic conformer generation in vacuum, implicit solvent, and condensed environments rather than bare gas-phase water clusters or Lennard-Jones clusters, `EVA-Flow` reports no Cambridge Lennard-Jones energy. The manuscript does not print a water-hexamer motif count or a table of \(1\times 10^{-7}\) Eh gaps, and its use of `CREST v3.0.2` aligns with the manuscript's release pin.

Xu, Shen, Zhai, Zhu, and Zeng, arXiv:2611.24744 (18 November 2026), release `GenerativeQC`, an open-source GPU-accelerated quantum chemistry program computing energies and analytic nuclear forces from Hartree--Fock and density-functional theory through closed-shell density-fitted `CCSD(T)` and an MP2-assisted `CCSD(T)/CBS` composite. Across eight HF and DFT methods on nested neutral water clusters of 3, 12, 48, and 96 atoms (`1`, `4`, `16`, and `32` molecules formed from a `2 x 2` array of the `S4` water octamer in `WATER27`), it outperforms `GPU4PySCF 1.9.0` in all 128 comparisons on an RTX 5090 and all but two on an H100; for correlated wave functions, it completes a `CCSD(T)/CBS` energy-and-force calculation for 23-atom heptane in 4.5 minutes on a single H100 GPU and 17 minutes on an RTX 5090. Like `luXtbloom2026`, `GenerativeQC` is an electronic-structure evaluation backend rather than a global-optimisation or conformer-search algorithm, and its synthetic water-cluster series tests force-evaluation throughput rather than landscape minima.

Qiu, Qian, Mu, Liu, Zhang, Kim, and Ding, Physical Review B 114, 254105 (5 November 2026), doi:10.1103/x3bz-g9zz, introduce a four-rule bonding model and three stability criteria for triangular-lattice planar boron clusters, predicting B\(_{49}\), B\(_{70}\), and B\(_{84}\) as stable planar clusters beyond B\(_{36}\) and validating them with a machine-learning-force-field-accelerated global structure search across planar and three-dimensional manifolds (bibliographic record verified on Crossref, where no abstract is deposited; abstract read from the APS-indexed OpenAlex record, which reports no search counts or benchmark energies). These are boron clusters rather than free Lennard-Jones clusters or the water hexamer.

None of the three papers reports a TIP4P or GFN2-xTB water-hexamer energy, the withdrawn hexamer hit rates or a Cambridge Lennard-Jones energy. The manuscript does not print a table of \(1\times 10^{-7}\) Eh gaps, and none fills the open ASE, AGOX, and GMIN comparison kit. They contradict no manuscript claim and require no new head-to-head on the current benchmarks.

Cite `yanEvaFlow2026`, `xuGenerativeQc2026`, and `qiuPlanarBoron2026`.

## 2026-11-20: Universal potentials, Thomson and Tammes, and two-dimensional binary Lennard-Jones

Marcial, Chaudhary, Gorbunova, and Kolmogorov, Machine Learning: Science and Technology 7, 050501 (9 September 2026), doi:10.1088/2632-2153/ae94e1, benchmark twelve pretrained universal machine-learning potentials (`M3GNet`, `MACE-MATPES`, `MACE-mh-1`, `SevenNet`, `EquiformerV2`, `EquiformerV3`, `MatterSim`, `GRACE`, `eSEN`, `Orb-v3`, `PET-MAD`, and `PET-OAM`) inside unconstrained evolutionary global optimization of nonmagnetic inorganic crystals, including tests on `hcp-Zn`, `MB4`, and `LiBy`. Predictive reliability across low-energy basins ranges from near ab initio to essentially non-predictive. The RANGE-TS note and the CuI minima-hopping screen are already filed as `zhangRangeTs2026` and `seifertCuiMinima2026`.

Kuznetsov and Sahinidis, Discrete Applied Mathematics 391, 464-478 (October 2026), doi:10.1016/j.dam.2026.05.015, publish a deterministic global optimization algorithm for the Thomson and Tammes problems. The Crossref record carries bibliographic metadata and no abstract. Kuznetsov and Sahinidis already give 5- and 6-atom Lennard-Jones results (`kuznetsovLennardJones2025`). Finite Lennard-Jones clusters at 38 atoms and larger remain open (`lecomteDiameter2026`). Thomson sphere packings stay outside the manuscript's free-cluster comparison.

Patel, Tartero, and Krauth, arXiv:2610.39793 (29 October 2026), benchmark non-reversible event-chain Monte Carlo (`ECMC`) against the factorized Metropolis filter on long-range two-dimensional binary Lennard-Jones mixtures up to the depletion limit. Kajouri, Agrawal, Stärk, Schlaich, and Holm, arXiv:2610.16599 (12 October 2026; v2, 23 October 2026), use grand-canonical Wang-Landau sampling on a binary Lennard-Jones mixture in bulk and slit nanopores. The abstract says the grand-potential minimum differs from the ensemble-averaged solute loading in small pores, and that reading the loading from the grand-potential minimum underestimates it.

Relevance: None of these papers reports a three-dimensional `LJ38`-`LJ104`, Morse, or `TIP4P` global-minimum hit rate. None reports the withdrawn hexamer hit rates. The manuscript does not print a water-hexamer motif count. None requires a head-to-head on the current benchmarks.

Cite `marcialUmlps2026`, `kuznetsovThomsonTammes2026`, `patelBljEcmc2026`, and `kajouriWangLandauBlj2026`.

## 2026-11-20: Periodic GFN2-xTB, optical rotation, and conformer samplers

Jorgensen compressibilities, the graphene-confined hexamer, Camarillo `TIP4P/Ice` nucleation, Kirov's surface-structure note, and Xu `GenerativeQC` forces are already filed as `jorgensenCompressibility2026`, `jinGrapheneHexamer2026`, `camarilloTip4pIce2026`, `kirovSurfaceWater2026`, and `xuGenerativeQc2026`.

Alizadeh, Pototschnig, Seidler, Ehlert, and Kühne, Journal of Chemical Theory and Computation 22, 9688-9699 (8 September 2026), doi:10.1021/acs.jctc.6c01034, implement periodic `GFN2-xTB` with multipolar Ewald electrostatics in `CP2K`. On the `DMC-ICE13` ice polymorph ranking, periodic `GFN2-xTB` reduces the mean absolute error from 8.01 to 3.46 kJ/mol relative to `GFN1-xTB`. The abstract says the two models differ in several coupled terms, so the comparison does not isolate the multipolar electrostatics. The ranking is of ice polymorphs. It reports no Cambridge Lennard-Jones energy and no gas-phase Wales-Hodges `TIP4P` cluster energy, and it does not contradict the withdrawn hexamer hit rates. The manuscript does not print a water-hexamer motif count. The ranking warrants no new head-to-head on the current benchmarks.

`QVib`, the odorant ensemble (ChemRxiv v3), spectral conformer distinguishability, `EVA-Flow`, and the QUBO ligand selection are already filed as `suarezDouQvib2026`, `shangFodorant2026`, `simonsSpectralConformer2026`, `yanEvaFlow2026`, and `leeQuboConformer2026`. Muñoz, Chirality 38, e70156 (October 2026), doi:10.1002/chir.70156, benchmarks three-dimensional convolutional optical-rotation models. The three descriptors on a common grid are an `HF/STO-3G` electron density, a `B3LYP/cc-pVDZ` electron density, and `GFN2-xTB` charge fields, each combined with atom-type channels. The reference set has 82,790 conformer-level records, and an independently generated `CREST`/`GFN2-xTB` ensemble covers 65 compounds (705 conformers).

Cheng and co-workers, arXiv:2611.00875 (31 October 2026), build `HamFormer`, an `SE(3)` transformer whose Lie-Trotter splitting of a Hamiltonian flow supplies the conformation-optimization step. Hanna, Cremer, Erarslan, and Medrano Sandonas, arXiv:2609.16527 (15 September 2026), couple an `E(3)`-equivariant property-guided diffusion model with active learning and `EquiDTB` tight-binding evaluations. The dataset `alloQM`, introduced in that work, has 6,253 conformers. Omidi, He, Gsponer, and Syed, arXiv:2609.17823 (15 September 2026), formulate `METALICA` to run metadynamics with replica exchange on a pretrained diffusion sampler.

Relevance: None of these samplers scores a free water hexamer, `CREST 3.0.2` on that hexamer, or `LJ38`-`LJ104`. None reports the withdrawn hexamer hit rates. The manuscript does not print a water-hexamer motif count.

The query strings for this 20 November pass are appended in `paper/related-work-watch-queries-2026-11-20.txt`.

Cite `alizadehPeriodicGfn22026`, `munozOpticalRotation2026`, `chengHamformer2026`, `hannaQalpa2026`, and `omidiMetalica2026`.

## 2026-11-21 — Post-generation conformer selection

Vahediahmar, Zweig, Zhang, and Azizi, bioRxiv (20 November 2026), doi:10.64898/2026.11.19.767840, select compact conformer ensembles from candidate pools produced by frozen pretrained generators. CovSelect greedily maximises coverage of distinct reference states, while RefSelect trades some coverage for precision using the same learned reference-likelihood classifier. On GEOM-DRUGS, the abstract reports 91.33 percent mean recall and 98.36 percent median recall for CovSelect, with gains over the raw generators also reported on QMugs, pepconf, and Platinum.

The same authors already show that the released GEOM-DRUGS reference ensemble is incomplete on GFN2-xTB, filed as `vahediahmarGeomDrugs2026`. This new method selects from a pool that already exists; it does not generate a missing basin or establish that the reference states are complete. It reports no Lennard-Jones energy, TIP4P energy, or GFN2-xTB water-hexamer energy, so it does not contradict the Cambridge targets or the withdrawn hexamer hit rates. The manuscript does not print a water-hexamer motif count. It does not fill the ASE, AGOX, and GMIN comparison kit and does not require a new head-to-head on the current benchmarks.

The release APIs were also unchanged on 21 November 2026: CREST remains `v3.0.2`, AGOX remains tagged at `v3.11.1`, ASE remains tagged at `3.29.0`, and pele remains `v0.1.2`. The former `ksags/GOFEE` release and tag endpoints returned 404, and current GitHub and GitLab repository searches found no official standalone GOFEE release repository; GOFEE remains available through AGOX. The searches again found no official GitHub or GitLab release repository for de Souza's GOAT or for GMIN.

Cite `vahediahmarConformerSelection2026` beside `vahediahmarGeomDrugs2026`.

## 2026-11-22 — AlphaFold-guided protein conformational ensembles

Ren, Liu, Yan, Tang, Li, and Wang, Journal of Chemical Theory and Computation (21 November 2026), doi:10.1021/acs.jctc.6c01861, introduce EnsemblePAE, which turns AlphaFold predicted-aligned-error values into heterogeneous native interactions for coarse-grained simulations. The abstract reports alternative-conformation benchmarks on allosteric proteins and 106 proteins from DynDom, performance comparable to BioEmu, and metastable folding intermediates missed by the conventional structure-based models they compare.

This is protein conformational-ensemble sampling from an AlphaFold structure, not small-molecule conformer global optimisation. It reports no Lennard-Jones energy, TIP4P energy, GFN2-xTB water-hexamer energy, so it does not contradict the Cambridge targets or the withdrawn hexamer hit rates. The manuscript does not print a water-hexamer motif count or a table of \(1\times 10^{-7}\) Eh gaps. It does not fill the ASE, AGOX, and GMIN comparison kit. A head-to-head would be on one of the protein conformational-transition benchmarks against BioEmu or the conventional structure-based models, not on the current cluster or CREST benchmarks; no new head-to-head is needed for the manuscript.

Cite `renEnsemblePae2026` only if the conformer discussion is broadened to protein ensembles.

## 2026-11-22 — GFN2-xTB odorant conformer ensembles

Shang, ChemRxiv (20 November 2026; v3, 24 November 2026), doi:10.26434/chemrxiv.15012459/v3, builds room-temperature GFN2-xTB conformer ensembles for flexible odorants and tests whether odor breadth tracks accessible three-dimensional shape. For 1,821 flexible molecules the workflow keeps a 200-conformer ceiling; the abstract says conformational entropy saturates by 28 conformers and that three-dimensional neural representations do not beat capacity-matched two-dimensional graphs once chain topology is controlled.

The work is small-molecule ensemble generation and odor-psychophysics benchmarking, not atomic-cluster global optimisation. It reports no Lennard-Jones energy, TIP4P energy, or Cambridge cluster minimum, so it does not contradict the sealed maps or the withdrawn hexamer hit rates. The manuscript does not print a water-hexamer motif count or a table of \(1\times 10^{-7}\) Eh gaps. It situates GFN2-xTB conformer pools beside the manifold conformer discussion without filling the ASE, AGOX, and GMIN kit.

Cite `shangFodorant2026` beside `moshchenkovCrestEntropy2026` and `vahediahmarGeomDrugs2026`.

## 2026-11-22 — RANGE-TS on supported Pt4 clusters, periodic CSP, and GPRidge

Zhang, Rousseau, and Glezakou, Research Square (15 October 2026), doi:10.21203/rs.3.rs-11175345/v1, present `RANGE-TS`, coupling their `RANGE` global-optimization package (`doi:10.1063/5.0288910`, October 2025, combining artificial bee colony and genetic-algorithm search) to `MACE` (`mh-1_omat_pbe`) via the ASE calculator interface, followed by `CP2K` density-functional refinement and a compact invariant graph neural network for transition-state prediction. On `Pt4` supported on `g-C3N4`, `RANGE` searches 1,000 candidate geometries and locates the near-planar `Pt4` global minimum and metastable isomers including the tetrahedral `Pt4` structure `0.99 eV` (`95 kJ/mol`) higher in energy, before searching 4,000 configurations per propane-dehydrogenation state (`R`, `I1`, `I2`, `P`). `ASE` serves here as the calculator interface to `MACE` rather than via `ASE`'s built-in `BasinHopping` or `MinimaHopping` arms. The preprint reports no Lennard-Jones 38--150, Morse, Gupta `Au55`, TIP4P, or GFN2-xTB hexamer energies or hit rates, so it contradicts none of the Cambridge targets or the withdrawn hexamer hit rates. The manuscript does not print a table of \(1\times 10^{-7}\) Eh gaps. `RANGE` is a competing cluster global-optimization code outside the ASE, AGOX, and GMIN kit; any head-to-head against it requires a shared cluster potential and evaluation budget.

Martin, Poncelet, Briggs, Abate, and Schaefer, ChemRxiv (28 October 2026), doi:10.26434/chemrxiv.15011222/v1, characterize the neutral and anionic potential energy surfaces of four-atom `Si2H2` via focal-point `CCSD(T)` through `CCSDT(Q)`, locating the vinylidene-like `Si2H2-` global minimum `12.2 kcal/mol` below the monobridged isomer. Seven works target periodic crystal structure or elemental-ordering prediction rather than free clusters: Poletaev and Oganov, npj Computational Materials (9 October 2026), doi:10.1038/s41524-026-02333-1, couple evolutionary CSP with `SSCHA` and `MLIP`s (`AL-MLIP`, `MatterSim-5M`, `TDEP`) on `LaH10`; Wang and co-workers, Physical Review B 114, 194102 (6 October 2026), doi:10.1103/3qjr-mgv7, train a deep free-energy neural potential on `SCHA` centroid free-energy surfaces for `La-Sc-H` CSP; Cao, Ou, and Wang, Physical Review B (17 November 2026), doi:10.1103/fnym-1ypn, publish `CrystalFormer-CSP` (arXiv:2512.18251), uniting space-group transformer generation, universal MLFF minimization, and reinforcement fine-tuning; Petersen, Ren, and Hippalgaonkar, arXiv:2610.41327 (30 October 2026), benchmark surrogate-guided search with `TensorNet-MATPES-PBE-v2` (via `MatCalc` and `ASE`) across 14 site-disordered crystalline ordering cases (`94.3%` global-minimum recovery vs `55.2%` for RW, MCMC, and `ASE-GA`), and separately apply Bayesian ridge search with a charge-state-aware `MACE` model to coupled Na/vacancy and Fe\(^{2+}\)/Fe\(^{3+}\) disorder in `Na2/3FePO4`; Ichikawa and co-workers, EPJ Quantum Technology (20 November 2026), doi:10.1140/epjqt/s40507-026-00602-y, test `QAOA` on a DFT cluster-expansion Ising Hamiltonian for `Au--Cu` crystals up to 32 atoms; Sparrow, Mayo, and Johnson, Crystal Growth & Design (18 November 2026), doi:10.1021/acs.cgd.6c01435, constrain molecular CSP structure generation to unit-cell dimensions indexed from experimental PXRD data prior to DFT reranking; and Wood and co-workers, Journal of the American Chemical Society (18 November 2026), doi:10.1021/jacs.6c14137, cluster thermally equivalent `CSP_0` lattice-energy candidates for sulfadiazine and sulfamerazine via ambient-condition `OPLS-AA` MD and well-tempered metadynamics (reducing distinct structures by roughly 60%) before refining the competitive structures with periodic `DFT+D` and harmonic phonon free-energy calculations.

Goswami, Masterov, Kamath, Peña-Torres, Vishart, Bligaard, and Jónsson, arXiv:2611.20591 (16 November 2026), release `GPRidge`, a Gaussian-process library accelerating minimum-energy-path and first-order saddle-point calculations, benchmarked on molecular reactions (`UMA-S-1.1`) and 72 Morse `Pt(111)` heptamer and island rearrangements from `OptBench` (`30` and `23` median evaluations vs `778` and `443` for `CI-NEB`). It targets saddle-point and path optimization rather than cluster global-minimum search. None of these nine papers (`martinSi2h22026` through `goswamiGpridge2026`) reports a Cambridge Lennard-Jones hit rate, a Morse or Gupta `Au55` global-minimum count, a TIP4P energy, so none contradicts the Cambridge targets or the withdrawn hexamer hit rates. The manuscript does not print a water-hexamer motif count or a table of \(1\times 10^{-7}\) Eh gaps.

The 2026-10-01 through 2026-11-22 arXiv and Crossref queries recorded in `paper/related-work-watch-queries-2026-11-22.txt` (OpenAlex was used only for per-DOI abstract lookups, not a date-bounded search) returned no additional 3D Lennard-Jones finite-cluster global-minimum benchmark or hit rate at `LJ38`--`LJ150` beyond the entries already filed above.

Cite `zhangRangeTs2026`, `martinSi2h22026`, `poletaevSschaCsp2026`, `wangDeepFreeEnergyCsp2026`, `caoCrystalFormerCsp2026`, `petersenAgentic2026`, `ichikawaQaoaAlloy2026`, `sparrowConstrainedCsp2026`, `woodOverpredictionCsp2026`, and `goswamiGpridge2026`.

## 2026-11-22 — Water clusters, TIP4P force-field benchmarks, and endohedral (H2O)17

Yan and co-workers, Journal of the American Chemical Society 148(43), 47320--47325 (published online 24 October 2026; print 4 November 2026), doi:10.1021/jacs.6c16309, use infrared spectroscopy coupled to vacuum-ultraviolet threshold photoionization to observe that `(H2O)17` forms the smallest endohedral water cage, whose oxygen framework forms a nonclassic polyhedron with four tetragonal, four pentagonal, and two hexagonal faces. The article cites Wales and Hodges (1998), Kazachenko and Thakkar (2009), and `TGMin` for neutral water-cluster minima. Size 17 lies between the manuscript's `(H2O)15` and `(H2O)20` TIP4P benchmarks; this spectroscopic and DFT study reports no TIP4P cluster energy and does not contradict the withdrawn hexamer hit rates. The manuscript does not print a table of \(1\times 10^{-7}\) Eh gaps, so it contradicts none of the manuscript's printed numbers on those named TIP4P benchmarks.

Liu and co-workers, The Journal of Physical Chemistry Letters 17(44), 12504--12512 (published online 23 October 2026; print 5 November 2026), doi:10.1021/acs.jpclett.6c02457, map water dimer and trimer potential-energy surfaces and identify five candidate roaming-like broken-symmetry transition pathways for hydrogen-bond network rearrangement. Jiang, Wang, Barca, and Ho, ChemRxiv (5 October 2026), doi:10.26434/chemrxiv.15009940/v1, run direct canonical HF and RI-MP2 supersystem benchmarks up to `(H2O)64` and `(H2O)128` (`aug-cc-pVQZ`), confirming `EE-MBE(3)` per-water errors remain within `0.09 kcal/mol`. Wen and co-workers, Journal of Chemical Theory and Computation 22(21), 11519--11529 (published online 29 October 2026; print 10 November 2026), doi:10.1021/acs.jctc.6c01692, introduce a paired-isotopologue (`HH`, `DH`, `DD`) Hessian benchmark across nine MLIPs on MD-sampled water-cluster geometries, showing that force, Hessian, and vibrational rankings differ.

Three water-model studies examine bulk liquids rather than finite-cluster global minima: Wu, Cieplak, Duan, and Luo, Journal of Chemical Theory and Computation 22(19), 10295--10308 (1 October 2026), doi:10.1021/acs.jctc.6c01267, compare the polarizable `pGM5P-26` model's temperature-dependent density anomaly against `TIP4P/2005`; Huang, Duan, Wu, and Luo, Journal of Chemical Theory and Computation (4 November 2026), doi:10.1021/acs.jctc.6c01678, parameterize `DEGAUSS-3p` with Gaussian-smeared electrostatics and double-exponential repulsion; and Jorgensen, DeFeo, and Tirado-Rives, The Journal of Physical Chemistry B 130(46), 12506--12513 (published online 4 November 2026; print 19 November 2026), doi:10.1021/acs.jpcb.6c05733, compute Monte Carlo isothermal compressibilities of `TIP3P`, `TIP4P`, and `TIP5P` water supporting the Lennard-Jones 12--6 form. The dates are the `published-online` and `published-print` fields of the ACS-deposited Crossref record, https://api.crossref.org/works/10.1021/acs.jpcb.6c05733, retrieved 22 November 2026; the ACS article page returned HTTP 403 and was not read. The group's publication list, https://jorgensenresearch.com/publications, retrieved the same day, gives "published online November 5, 2026"; the Crossref record was created at 01:01 UTC on 5 November 2026. None of these reports a finite TIP4P cluster energy or contradicts the withdrawn hexamer hit rates. The manuscript does not print a table of \(1\times 10^{-7}\) Eh gaps.

Cite `yanEndohedralWater172026`, `liuWaterRoaming2026`, `jiangMassiveWaterMbe2026`, `wenWaterHessian2026`, `wuPgm5p262026`, `huangDegauss3p2026`, and `jorgensenCompressibility2026`.

## 2026-11-22 — Conformer generation, GFN2-xTB ensembles, QVib, and release verification

Mato, Santos-Martins, Llanos, Hall, and Forli, ChemRxiv (v2, 20 November 2026; v1, 19 August 2026), doi:10.26434/chemrxiv.15007659/v2, introduce `MolScrub`, a Python ligand-preparation tool (`0.3`--`0.5 s` per molecule per CPU core) that enumerates six-membered ring conformations toward low-energy 3D geometries alongside protonation and tautomer states for docking.

Cuadrado-Benavent, Nogueira, and Ferro-Costas, The Journal of Physical Chemistry A 130(43), 8557--8569 (published online 14 October 2026; print 29 October 2026), doi:10.1021/acs.jpca.6c04688, combine automated conformational search (`TorsiFlex`) with multistructural thermodynamics (`MSTor`) for geraniol, nerol, and linalool (119, 88, and 83 conformers), finding vibrational entropy shifts 310 K Gibbs free-energy minima away from electronic potential-energy minima. Müller, arXiv:2610.28850 (20 October 2026; v2, 13 November 2026), introduces `CRAFT-$\varepsilon$`, embedding up to 100 conformers per molecule via RDKit `ETKDGv3` with polar-hydrogen torsion variants and evaluating conformer free energies, dipoles, and polarizabilities in `GFN2-xTB/ALPB` across 1,393 pure organic liquids. Lee, Kim, Lee, and Huh, arXiv:2610.29058 (21 October 2026), reformulate multiconformer ligand selection as a QUBO problem solved by a quantum-classical hybrid optimizer against MIQP `qFit-ligand` across 83 X-ray ligand entries.

Suárez-Dou and co-workers, Nature Communications 17(1), 11800 (18 November 2026), doi:10.1038/s41467-026-79241-x, release `QVib` (293 molecules, 1,366 conformers) to evaluate MLFF vibrational spectra and conformational energetics (`SO3LR` achieving the best accuracy--cost balance among tested long-range electrostatic models). Four related conformational analyses cover spectral, topological, distance-geometry, and fingerprint tasks without cluster global optimization: Simons and Washburn, AIP Advances 16(11), 115006 (1 November 2026), doi:10.1063/5.0354679, formalize finite-resolution vibrational conformer distinguishability; Hernández and co-workers, Molecules 31(22), 4048 (10 November 2026), doi:10.3390/molecules31224048, apply sublevel-set persistent homology to the gas-phase glycine dipeptide conformational surface; Secchin and co-workers, Journal of Global Optimization (20 October 2026), doi:10.1007/s10898-026-01645-2, propose a hybrid combinatorial-continuous method for interval molecular distance geometry (`iDMDGP`); and Muskal and McGregor, Research Square (19 November 2026), doi:10.21203/rs.3.rs-11662052/v1, train `PharmCast` to predict 10,549 3D pharmacophore ensemble fingerprint bits from SMILES without conformer generation. None of these nine conformer and landscape studies (`matoMolscrub2026` through `muskalPharmcast2026`) tests the bare gas-phase water hexamer, reports a Cambridge Lennard-Jones energy, a TIP4P cluster energy, or a `GFN2-xTB` hexamer hit rate, so none alters the withdrawn hexamer hit rates. The manuscript does not print a table of \(1\times 10^{-7}\) Eh gaps, and none alters the manuscript's printed numbers on those named benchmarks or calls for a new head-to-head on them.

Checked via HTTP on 22 November 2026: `crest-lab/crest` newest numbered release remains `v3.0.2` (25 August 2024; `master` tip `cfdc301f`, 16 June 2026); `grimme-lab/xtb` remains `v6.8.0` (5 November 2026); FACCTs still lists `ORCA 6.1.1` (9 December 2025) as the newest public ORCA release (`docs/orca/6.2/manual/` returns the FACCTs login gate), and GitHub/GitLab searches find no official `GOAT` release repository; `agox/agox` on GitLab and PyPI remains `v3.11.1` (4 February 2026; `dev` tip `22d94a6f`, 5 May 2026); `ksags/GOFEE` release and tag endpoints return HTTP 404 and repository searches find no standalone `GOFEE` release repository (GOFEE remains integrated inside `AGOX`); `ase/ase` on GitLab and PyPI remains `3.29.0` (21 June 2026; `master` tip `3ee253f9`, 18 November 2026); `pele-python/pele` on GitHub and PyPI remains `v0.1.2` (12 October 2026); and the Cambridge `GMIN` landing page remains `Last-Modified` 17 March 2022 (`software.html` 13 September 2026, `CCD.html` 14 August 2026, `tables.150.html` 22 February 2026, `TIP4P-water.html` 17 April 2020, daily `svn.tar.bz2` archive 22 November 2026, no new numbered release).

Cite `matoMolscrub2026`, `cuadradoBenaventOdorants2026`, `muellerCraftEps2026`, `leeQuboConformer2026`, `suarezDouQvib2026`, `simonsSpectralConformer2026`, `hernandezGlycineSsph2026`, `secchinIdmdgp2026`, and `muskalPharmcast2026`.

## 2026-11-22 — USPEX 26.5, dynamic clusters, and GPU nested sampling

The USPEX release notes record `USPEX 26.5` on 17 November 2026, following `USPEX 26.0` on 23 June 2026. The release adds structure prediction of molecules and nanoclusters with fixed or variable composition, including new variation operators, parallel random symmetric structure generation, and identification of magic compositions by second energy differences. It also adds built-in `DPA4` force fields (`OMat24` and `OMol25` across five model variants), per-stage ASE relaxation controls, and interfaces to `FHI-aims`, `MOPAC`, `Quantum ESPRESSO`, `ABINIT`, `CP2K`, and `DFTB+`. No bibliographic entry is added for the release because the release note supplies no DOI or arXiv identifier.

Chen, Zhao, Wang, Jiang, Liu, and Li, Accounts of Materials Research (21 November 2026), doi:10.1021/accountsmr.6c00279, review dynamic cluster catalysis. They describe shallow metal-cluster energy landscapes on which geometry, composition, coverage, and charge vary under working conditions, so configurational sampling and ensemble populations are needed to identify active centers and their collective function.

Unglert, Serafini, Carrete, and Madsen, arXiv:2611.24088 (18 November 2026), introduce `JAXRENS`, a GPU-native, vectorized nested-sampling framework in JAX for machine-learned interatomic potentials. Their application uses `MACE` to map the finite-temperature `ZnS` phase diagram, continuing the nested-sampling line beside `corettiNsFlows2026`.

The same 22 November 2026 verification pass confirmed the QVib article already filed as `suarezDouQvib2026` and the finite-temperature crystal-structure-prediction article already filed as `poletaevSschaCsp2026`; neither record is duplicated here. The primary-record URLs, author lists, titles, dates, and retrieval date are recorded in `paper/related-work-watch-queries-2026-11-22b.txt`.

Cite `chenDynamicCluster2026` and `unglertJaxrens2026` with the dynamic-cluster and nested-sampling discussions, respectively.

## 2026-11-23 — Crystal structure prediction and release check

The 23 November pass also found `MolScrub` and the `GFN2-xTB` odorant ensembles, which are already filed above as `matoMolscrub2026` and `shangFodorant2026`; neither record is duplicated here.

Qiao, Xie, Fan, Cun, Ling, She, Fu, Chen, Yuan, Jiang, Zhao, and Chen, ChemRxiv (16 November 2026), doi:10.26434/chemrxiv.15012291/v1, guide sequential organic crystal structure prediction (`CSP`) with experimental powder X-ray diffraction (`PXRD`) and predicted space-group probabilities, matching experimental crystal packings in 9 of 11 molecular-crystal cases while reducing median cost by 97.9 percent relative to exhaustive search over the 22 most common space groups. Rincón, González, Andrade, Velásquez, Ojeda, Puentes, Aparicio, Cárdenas, and Arbeláez, arXiv:2611.10380 (7 November 2026, revised 10 November 2026), introduce `OPAL-Bench` for polymorph-aware evaluation of seven `CSP` and two symmetry-informed `CSP` methods across four datasets alongside `OPAL-CSP`, an `SE(3)`-equivariant flow-matching baseline reaching a 55.5 percent match rate on `MP-20` at the standard tolerances (`s_tol` 0.5, `theta_tol` 10 degrees, `l_tol` 0.3) with one prediction per composition (arXiv v2, Table 4). Both concern periodic crystal structure prediction rather than free atomic or water clusters, contradict no manuscript claim, and require no new head-to-head.

Release-API checks on 23 November 2026 found no new numbered releases: `crest-lab/crest` remains `v3.0.2` (master tip `cfdc301f`, 16 June 2026), `grimme-lab/xtb` remains `v6.8.0`, `agox/agox` remains tagged at `v3.11.1` on GitLab and PyPI (`dev` tip `22d94a6f`, 5 May 2026; `ksags/GOFEE` release and tag endpoints return 404 and GOFEE remains integrated in AGOX), `ase/ase` remains tagged at `3.29.0` on GitLab and PyPI (`master` tip `3ee253f9`, 18 November 2026), `pele-python/pele` remains `v0.1.2` on GitHub and PyPI (12 October 2026), FACCTs lists `ORCA 6.1.1` (`docs/orca/6.2/manual/` remains behind the FACCTs login gate), the Cambridge `GMIN/` page stays `Last-Modified` 17 March 2022 (`software.html` 13 September 2026, `CCD.html` 14 August 2026, daily `svn.tar.bz2` archive 22 November 2026), and GitHub/GitLab searches again found no official standalone release repository for de Souza's `GOAT` or for `GMIN`.

Cite `qiaoPxrdCsp2026` and `rinconOpalBench2026` only if periodic crystal-structure benchmarks are discussed; neither alters the Lennard-Jones or water-hexamer sections.

## 2026-11-23 — SrTiO3 grain-boundary GCMC

He, Masuda, Schankler, Zhou, and Rappe, arXiv:2611.24097 (18 November 2026), explore \(\Sigma 5(310)[001]\), \(\Sigma 5(210)[001]\), and \(\Sigma 17(410)[001]\) `SrTiO3` grain boundaries using grand canonical Monte Carlo with a universal machine-learning interatomic potential and density-functional refinement. This complements the `SrTiO3` grain-boundary minima-hopping studies already filed as `chouInterface2025` and `chouAllegro2026`, and does not report free-cluster or water-hexamer searches.

Cite `heSrtio3Gcmc2026`.

## 2026-11-23 — Python local-optima networks

Fornagiel, Achtelik, Ochoa, Guzowski, Smołka, and Mańdziuk, SoftwareX 36, 103209 (published online 16 November 2026), doi:10.1016/j.softx.2026.103209, release `lonkit` (`v0.9.0` on GitHub), a Python package for constructing, analysing, and visualising local optima networks (`LONs`) and compressed monotonic `LONs` (`CMLONs`) on top of `igraph`. Its `BasinHoppingSampler` runs independent chains using uniform coordinate perturbations, step-size calibration against a target escape rate, local minimization through `scipy.optimize.minimize` (default `L-BFGS-B`), non-worsening acceptance (`new_f <= current_f`), and `nfev` accounting. The examples evaluate analytic continuous functions (Sphere, Rastrigin, Ackley, Ackley 4, Griewank, Schwefel 2.26, and clustering benchmarks) and discrete number partitioning rather than free Lennard-Jones or water clusters.

The paper reports no Lennard-Jones 38--150 hit rate, TIP4P energy, the withdrawn hexamer counts, and does not replace the open `ASE 3.29.0` or `pele v0.1.2` basin-hopping arms on atomic clusters. No manuscript number is contradicted, and no new head-to-head is required on the current cluster tables.

Cite `fornagielLonkit2026`.

## 2026-11-23 — Torsional conformer and energy-landscape methods

Lazzari, Crisci, and Barone, Physical Chemistry Chemical Physics 28, 28080--28090 (published online 4 November 2026; indexed 18 November 2026), doi:10.1039/d6cp03129c, introduce `SEEKER`, an exploration-first intramolecular conformational search rotating declared acyclic torsions via unit quaternions while keeping fixed ring families and retaining candidate diversity through separate energy and interaction objectives before post-search reduction. They evaluate coverage across amino acids, D-glucose, erythrulose, fructose, and thiopronine, including four-seed runs and fixed-budget seed-sensitivity audits on glycine and thiopronine.

Five further conformer, tight-binding, and energy-landscape papers appear in the same window. Zheng and Heid, RSC Advances 16, 68614--68620 (3 November 2026; PMC13730536), doi:10.1039/d6ra08700k, release `PEACE`, combining tautomer enumeration, conformer generation, `g-xTB`, and `GFN2-xTB` solvation calculations while noting `CREST`'s exhaustive protonation/GFN2-xTB ranking as the existing open-source route. Gautam, Chan, and Ramabhadran, The Journal of Physical Chemistry A (18 November 2026), doi:10.1021/acs.jpca.6c05320, benchmark `GFN2-xTB` on complete tautomer ensembles of the five canonical nucleobases (37, 12, 85, 13, and 13 structures) against \(\omega\)B97X-3c, revDSD-PBEP86-D3BJ, and `W1X-2`, showing GFN2-xTB recovers the global minima and extreme energy ordering within chemical accuracy. Tsvetaev and Jacob, Physical Chemistry Chemical Physics (16 November 2026), doi:10.1039/d6cp02481e, introduce Monte Carlo sampling of conformer ensembles constrained by electronic excitation spectra (complementing `vandevenSpices2026`); Hessmann and co-workers, Machine Learning: Science and Technology (16 November 2026), doi:10.1088/2632-2153/aec2a2, propose generative pseudo-force fields (`GPFF`) for QM9 molecular generation; and Clauss, Husbands, Özsan, Abbehausen, and Frei, ChemRxiv (v2, 17 November 2026), doi:10.26434/chemrxiv.15011867/v2, release `MeCoBi` for 3D mononuclear metal-complex structures evaluated with `GFN2-xTB` single points.

None of these papers tests bare water hexamers or Lennard-Jones clusters, and none contradicts the withdrawn hexamer hit rates or the `CREST 3.0.2` seed-exposure statement. The manuscript does not print a table of \(1\times 10^{-7}\) Eh gaps, and none warrants a new head-to-head on the current benchmarks.

Cite `lazzariSeeker2026`, `zhengPeace2026`, `gautamNucleobases2026`, `tsvetaevSpectralMc2026`, `hessmannGpff2026`, and `claussMecobi2026`.

## 2026-11-23 — Lean-verified Thomson minimizers

Kryvonos, Liehr, and Taylor, arXiv:2609.22077 (18 September 2026), prove in Lean that the square antiprism is the unique global minimizer for eight points on the unit sphere under logarithmic and Coulomb (`Thomson`) energies and for Riesz \(s\)-energy when \(s\) is sufficiently large. In separate work, Xie, Research Square (19 November 2026), doi:10.21203/rs.3.rs-11723965/v1, introduces residual-tracked rounding of three-point sum-of-squares certificates to obtain computer-assisted Lean 4 proofs that the tricapped trigonal prism (\(N = 9\)) and capped square antiprism (\(N = 10\)) are the unique Thomson minimizers up to congruence and relabeling. Separately, `alejandrozarco`, Zenodo (v2.8, 19 November 2026), doi:10.5281/zenodo.24355941 (concept doi:10.5281/zenodo.24355940), deposits bulk certificates and Lean 4 kernel exports for seven-point Riesz \(s\)-energy (\(1/3 \le s \le 7/4\)), explicitly marked as an AI-produced warrant with no human review as of 19 November 2026.

All three works prove or formalize optimality on the unit sphere (Thomson and Riesz \(s\)-energies) rather than unconstrained three-dimensional Lennard-Jones clusters. Finite 3D Lennard-Jones global-optimality proofs still stop at seven atoms (`shenSevenParticle2026`), leaving \(N \ge 38\) unproved (`lecomteDiameter2026`), and no Cambridge Lennard-Jones target is changed.

Cite `kryvonosEightPoints2026`, `xieThomson2026`, and `zarcoRiesz2026` beside `shenSevenParticle2026` and `shaoThomson2026`.

## 2026-11-23 — Mixed hydrogen-bonded and water clusters

Collignon and co-workers, The Journal of Chemical Physics 165, 194302 (16 November 2026), doi:10.1063/5.0350987, combine infrared/microwave spectroscopy and calculations on (CO)\(_2\)--water trimers, identifying a symmetric global minimum ("Isomer 1") alongside a nearly isoenergetic cyclic isomer. Patkar, ChemRxiv (17 November 2026), doi:10.26434/chemrxiv.15012364/v1, decomposes MP2/aug-cc-pVTZ energies across 20 (NH\(_3\))\(_m\)(H\(_2\)S)\(_n\) (\(m + n = 3\text{--}7\)) clusters, finding that donor/acceptor branching suppresses hydrogen-bond cooperativity. Ramos and Champagne, The Journal of Physical Chemistry A (11 November 2026), doi:10.1021/acs.jpca.6c05875, evaluate how electrostatic and polarizable solvent embeddings affect ML prediction of polarizability and hyperpolarizability tensors on embedded water clusters. Also noted for completeness: Kirov, Chemical Physics 610, 113289, doi:10.1016/j.chemphys.2026.113289, carries a November 2026 cover issue date on the surface structure of water clusters, although the Crossref record was created online on 25 May 2026 and no abstract is exposed on Crossref, OpenAlex, EuropePMC, or Semantic Scholar.

None of these papers conducts a global search on TIP4P water clusters or GFN2-xTB water hexamers, and none contradicts the TIP4P Wales--Hodges targets, the withdrawn hexamer counts. The manuscript does not print a table of \(1\times 10^{-7}\) Eh gaps.

Cite `collignonCoWater2026`, `patkarMixedClusters2026`, `ramosEmbeddedWater2026`, and `kirovSurfaceWater2026`.

## 2026-11-23 — CSP and MLIP ordering limits

Qiao and co-workers, ChemRxiv (16 November 2026), doi:10.26434/chemrxiv.15012291/v1, automate sequential PXRD-guided molecular crystal structure prediction across ranked space groups. In MLIP reliability checks extending `liuTopologyHallucinations2026`, Tang and co-workers, Chemistry of Materials (17 November 2026), doi:10.1021/acs.chemmater.6c01853, show that PBE-trained MLIPs including `NequIP-OAM-L` and `MatterSim-v1-5M` wrongly favor \(I4_1/amd\) over experimental \(P2_1/c\) HfO\(_2\) due to PBE's bias toward low-density sixfold phases; and Ellis and co-workers, ChemRxiv (22 November 2026), doi:10.26434/chemrxiv.15012574/v1, benchmark 15--17 pretrained MLIPs against DFT on 9,017 fixed `GFN2-xTB` reaction pathways (`DORTS-9K`), finding `UMA-M OMol` best overall while non-`AIMNet2` models underestimate barriers on the worst CHNO outliers. None reports a cluster global-optimisation hit rate or contradicts any manuscript number.

Cite `qiaoPxrdCsp2026`, `tangWrongGroundState2026`, and `ellisDorts9k2026`.

## 2026-11-24 — FastCREST

Dey, Kariyawasam, and Chowdhury, arXiv:2611.28599 (21 November 2026), introduce `FastCREST`, a hardware-accelerated execution of the CREST 3.0.2 conformer-search algorithm. The code moves the self-consistent-charge eigenproblem and three-body dispersion of the metadynamics and molecular-dynamics trajectories to a GPU. Batches of geometry optimisations run as Slurm arrays on CPU nodes. The abstract reports that energies agree with CREST 3.0.2 within \(1.01\times10^{-10}\) Eh and gradients within \(8.2\times10^{-11}\) Eh/bohr; controlled molecular-dynamics trajectories pass a prespecified equivalence test. The complete example also lifts the 200-cycle optimisation cap of CREST 3, so that run changes a default stopping condition as well as the hardware.

This does not contradict the manuscript's CREST 3.0.2 energy-and-gradient counters or the statement that CREST 3.0.2 exposes no seed. It does not contradict the withdrawn hexamer hit rates. The manuscript does not print a water-hexamer motif count or a table of \(1\times 10^{-7}\) Eh gaps. It does contradict any blanket reading that those CREST wall times describe the cost of the algorithm independently of hardware and execution strategy; the manuscript already pins its wall times to one processor and one thread. No new water-hexamer head-to-head is needed for the current evaluation-budget comparison. A future FastCREST comparison must keep the same GFN2-xTB surface and energy-and-gradient budget, state whether the 200-cycle cap is lifted, and distinguish throughput from search quality.

The 24 November release-API check found no new numbered release: CREST remains `v3.0.2`, AGOX remains tagged at `v3.11.1`, ASE remains tagged at `3.29.0`, and pele remains `v0.1.2`. The former `ksags/GOFEE` release and tag endpoints still return 404; repository searches found no official standalone release repository for GOFEE, de Souza's GOAT, or GMIN.

Cite `deyFastcrest2026` beside the CREST implementation discussion.

## 2026-11-24 — Uniconf against CREST and benchmarks of the GFN methods

Ryzhako, Rozov, Moshchenkov, Otlyotov, and Minenkov compare two conformer searches on the 1-octene intermediates of Grubbs metathesis (Organometallics, published online 24 November 2026, doi:10.1021/acs.organomet.6c00369). One is a systematic search with Uniconf (Minenkov, Chemical Physics Letters 860, 141813, 2025, doi:10.1016/j.cplett.2024.141813). The other is CREST metadynamics from the same starting structures. The Uniconf ensembles are refined with DFT/B97-3c and with GFNn-xTB or GFN-FF. In every case the systematic search with DFT refinement finds the lower Gibbs-energy conformer. By contrast, no single GFN method reliably picks the lowest DFT conformer. Conformational entropies calibrated against Uniconf/DFT give the smallest error, an RMSE of 2.5 cal mol\(^{-1}\) K\(^{-1}\), for Uniconf ensembles refined with GFN-FF.

Gokcan and Isayev train AIMNet2-CPCM on B97-3c energies in a CPCM continuum (Journal of Chemical Information and Modeling 66, 14012--14024, 21 October 2026, doi:10.1021/acs.jcim.6c02468). Batched GPU inference lets them run a solvated global-minimum search over about 8,000 PDB ligands. In vacuo, charged ligands collapse into compact minima, and that inflates the apparent strain. Tikhonov and co-workers align two molecular structures without sampling every atom permutation (ChemRxiv, 12 October 2026, doi:10.26434/chemrxiv.15010303/v1).

Two November 2026 papers benchmark the GFN family behind CREST. Andersson and co-workers find that GFN2-xTB and G-xTB reproduce most conformations well and fail for puckered, strained conformations, measured against \(\omega\)B97M-V, B3LYP-D3, and PBE-D3 (Journal of Chemical Theory and Computation 22, 12223--12238, 6 November 2026, doi:10.1021/acs.jctc.6c01354). Teguia Kouam and co-workers compare GFN geometries with BP86/def2-SVP (International Journal of Quantum Chemistry 126, e70342, 16 November 2026, doi:10.1002/qua.70342). On their QM9 subset, the molecular graph changes for 16.1% of GFN-FF geometries and 26.8% of GFN0-xTB geometries. GFN1-xTB and GFN2-xTB keep the graph far more often.

Four earlier conformer and software papers were missed in prior passes. ConfRank ranks GFN-FF conformer ensembles after training on conformer pairs from GEOM (Hölzer, Oerder, Grimme, and Hamaekers, Journal of Chemical Information and Modeling 64, 8909--8925, 2024, doi:10.1021/acs.jcim.4c01524). It finds up to 81% of the lowest conformers, against 47% for GFN2-xTB and 10% for GFN-FF. Elmanova and Presselt test iterative OpenBabel searches with clustering and DFT refinement (Journal of Chemical Information and Modeling 66, 5919--5939, 30 April 2026, doi:10.1021/acs.jcim.6c00490). Gomes, Granjo, and Costa assess four conformer-generation workflows for COSMO-RS solubility, ranging from simple RDKit-based approaches to more elaborate semiempirical and density functional theory (DFT) pipelines. The abstract says the curated data set comprises 926 experimental solubility values and 405 free energies of solvation. The full text names CREST and GOAT as semiempirical tight-binding examples and says that GOAT is a refined version inspired by CREST but without requiring metadynamics. The four workflows are RDKit-Direct, RDKit-DFT, GOAT, and openCOSMO-RS_c_p (Journal of Chemical Information and Modeling 66, 10004--10018, 14 May 2026, doi:10.1021/acs.jcim.6c00606). Neese describes the ORCA 6.0 release (WIREs Computational Molecular Science 15, e70019, 2025, doi:10.1002/wcms.70019).

None of these papers tests the bare gas-phase water hexamer or reports a TIP4P or Cambridge Lennard-Jones energy. None changes the withdrawn hexamer hit rates. The manuscript does not print a table of \(1\times 10^{-7}\) Eh gaps.

Cite `ryzhakoMetathesis2026`, `minenkovUniconf2025`, `gokcanAimnet2Cpcm2026`, `tikhonovPermInv2026`, `anderssonCellobiose2026`, `teguiaKouamGfn2026`, `holzerConfrank2024`, `elmanovaOpenbabel2026`, `gomesCosmoConformers2026`, and `neeseOrca62025`.

## 2026-11-24 — EuclidLib and basin-hopping baselines on LJ and Au55

Kuznetsov and Sahinidis survey nonconvex problems built on the Euclidean norm and introduce the `EuclidLib` benchmark collection (SIAM Review 68, 697--748, published online 12 November 2026, doi:10.1137/24m1665027). They cite `wales1997` and `kuznetsovLennardJones2025`. They state that solving even small instances to global optimality remains beyond current global optimization methods.

Three earlier cluster searches were absent from prior watches, and Crossref confirms each record. Smith and Garden split the energy surface of multifunnel nanoparticles into regions with a Gaussian mixture model and search each region separately (Journal of Chemical Information and Modeling 64, 8743--8755, 15 November 2024, doi:10.1021/acs.jcim.4c01516). The abstract reports faster discovery of the global minimum for `LJ75`, `LJ104`, `Au55`, and `Pd88`, and difficulties on `LJ98`. Smith, Jowett, Yu, Pahl, and Garden add two taboo modes to basin hopping (Journal of Chemical Information and Modeling 63, 5784--5793, 4 September 2023, doi:10.1021/acs.jcim.3c00526). One mode resets to random coordinates and the other rejects moves into the taboo region. Rejection does better on `LJ38` and tight-binding `Au55`. Neither mode helps when the landscape has more than two funnels. Lai, Hao, Guo, Wen, and Fu combine monotonic basin hopping, a surface perturbation, and dynamic lattice search (`shaoChengCai2004`) (Computer Physics Communications 314, 109655, 2025, doi:10.1016/j.cpc.2025.109655). On 300 silver clusters they improve 47 best-known structures.

The PubMed abstracts of `smithDivideConquer2024` and `smithTaboo2023` report time or efficiency to reach known global minima. They give no energy below the Cambridge targets and no hit rate at a fixed force-call budget. Both full texts are closed access and were not read, so it is unknown whether they print per-run energy-and-gradient counts. No printed manuscript number is contradicted. Until the full texts are read, these papers stay candidates for a head-to-head on `LJ38`, `LJ75`, `LJ98`, or `LJ104`, which needs those counts on the same potential.

The Cambridge targets come from the Wales group, and Wales is an author of three more papers on Crossref. One of them reviews the Lennard-Jones potential. Schwerdtfeger and Wales mark its first 100 years (Journal of Chemical Theory and Computation 20, 3379--3405, 26 April 2024, doi:10.1021/acs.jctc.4c00135). Cărare, Thiemann, Morrow, Wales, Pyzer-Knapp, and Dicks release `Landscape17`, a set of kinetic transition networks (npj Computational Materials 12, 9, 4 December 2025, doi:10.1038/s41524-025-01878-x). Every MLIP they test misses over half of the DFT transition-state paths and produces stable unphysical structures, in line with `liuTopologyHallucinations2026`. Shi, Wales, Michaelides, and Myung give `CCSD(T)` benchmarks for `Au20/MgO` (Journal of Chemical Theory and Computation 20, 5306--5316, 10 June 2024, doi:10.1021/acs.jctc.4c00379).

Cite `kuznetsovEuclidLib2026`, `smithDivideConquer2024`, `smithTaboo2023`, `laiIdls2025`, `schwerdtfegerLennardJones2024`, `carareLandscape172025`, and `shiNanoclusterCcsd2024`.

## 2026-11-24 — GOCIA, AGOX and GOFEE extensions, rigid ABCluster, and release checks

Tan, Morikawa, and Hamada search structures of one platinum atom on graphene flake edges across hydrogen chemical potentials (Journal of the Physical Society of Japan 95, 125002, 2026, Crossref record created 19 November 2026, doi:10.7566/jpsj.95.125002). The abstract names only a global optimization algorithm. Their reference list includes the GOFEE paper (`bisboEfficientGlobalStructure2020`).

Three structure-search papers from 2025 were missing from prior watches. Christiansen and Hammer extend fractional atomic existence (`larsenFractional2023`) to gradient-based grand-canonical optimization with graph neural networks, shown on a `Cu(110)` surface oxide (Machine Learning: Science and Technology 6, 045049, 18 November 2025, doi:10.1088/2632-2153/ae1bf6). Pitfield, Brix, Tang, Slavensky, Rønne, Christiansen, and Hammer fine-tune universal potentials or add a \(\Delta\)-learning term for cluster and surface ground states (Physical Review Letters 134, 056201, 4 February 2025, doi:10.1103/physrevlett.134.056201). That work precedes `pitfieldActiveDelta2026`. Zhang, Gee, Lavroff, and Alexandrova release `GOCIA`, a grand-canonical genetic algorithm for clusters, interfaces, and adsorbates (Physical Chemistry Chemical Physics 27, 696--706, 2025, doi:10.1039/d4cp03801k).

Zhang and Dolg give the rigid-molecule form of ABCluster for molecular and water clusters (Physical Chemistry Chemical Physics 18, 3003--3010, 2016, doi:10.1039/c5cp06313b). The atomic ABCluster paper is already cited in `si.tex` as `zhang2015`. None of these papers reports Lennard-Jones counts from 38 to 150 atoms or bare `GFN2-xTB` water-hexamer counts.

A second check on 24 November covered the codes and pages behind the Lennard-Jones and GFN2-xTB water-hexamer comparisons. `tblite/tblite` released `v0.8.0` on 29 October 2026; it is the library behind the `CREST 3.0.2` energy and gradient counters. `grimme-lab/xtb` remains at `v6.8.0` (5 November 2026). `crest-lab/crest` remains at numbered release `v3.0.2` (25 August 2024), with `master` at `cfdc301f` (16 June 2026), so no CREST release yet uses `tblite v0.8.0` or `xtb v6.8.0`. On `ase/ase` the newest release is still `3.29.0` (21 June 2026). Its `ase/optimize/basin.py` and `ase/optimize/minimahopping.py` have not changed since September 2026. Commit `4974ca5a` on `master` (27 October 2026) removed the last `ase.ga` files; its subject reads `remove remainders of ase.ga which was made a deprecated external dependency in 3.27.0`. The `master` tip is `a9733297` (23 November 2026). `agox/agox` remains at `v3.11.1`, with `dev` at `22d94a6f` (5 May 2026), and `ksags/GOFEE` still returns 404. `pele-python/pele` remains at `v0.1.2` (12 October 2026). The FACCTs site still lists `ORCA 6.1.1` as the newest public release. `USPEX` remains at `26.5` (17 November 2026). The Cambridge `GMIN` page and the Cluster Database tables (`tables.150.html`, `TIP4P-water.html`) are unchanged.

Cite `tanPtGraphene2026`, `christiansenGradientGc2025`, `pitfieldAugmentation2025`, `zhangGocia2025`, and `zhangAbclusterRigid2016`.

## 2026-11-24 — Journal versions of five preprints already on file

Journal records now exist for five arXiv preprints on file in `paper/related-work.bib`. Four of them are also in `paper/jctc/refs.bib`.
- `tahirRpaWater2024` (`arXiv:2404.10492`) is Tahir, Shang, Li, and Ren, The Journal of Physical Chemistry A 128(37), 7939--7949 (2024), doi:10.1021/acs.jpca.4c02411. The 11 November note said the record has no DOI. The arXiv v1 abstract says the water hexamer does not show the reordering seen at 25 molecules. The journal abstract drops that sentence and reports that the ordering depends on the basis set. The manuscript sentence that cites this record still says `"the same preprint"`, and that wording is left for author review.
- `tahirRpaRse2025` (`arXiv:2505.07357`) is Tahir, Shang, and Ren, Journal of Chemical Theory and Computation 21(21), 10822--10841 (2025), doi:10.1021/acs.jctc.5c01053. The 13 November note said the record has no DOI.
- `taoFingerprint2024` (`arXiv:2401.13953`) is Tao, Shao, and Zhu, The Journal of Physical Chemistry Letters 15(11), 3185--3190 (2024), doi:10.1021/acs.jpclett.4c00275.
- `nozariGoatAlgorithm2025` (`arXiv:2503.02331`) is Nozari, Abdi, and Szmelter-Jarosz, Applied Innovations in Industrial Management 5(1), 70--80 (2025), doi:10.63630/aiim.51.70.
- `rodriguezKesslerB7ca2026` (`arXiv:2603.02428`) is Al-Yassiri, Muñoz-Castro, and Rodríguez-Kessler, Computational and Theoretical Chemistry 1266, 116025 (2026), doi:10.1016/j.comptc.2026.116025.

In `paper/jctc/refs.bib`, `bhattWaterClusters2024` (`10.1140/epjb/s10051-025-00881-x`) and `safaGoldIons2026` (`10.1039/d6na00102e`) now match `paper/related-work.bib`. OpenAlex lists `yanEvaFlow2026` (`arXiv:2610.36280`) in Transactions on Machine Learning Research (`openreview.net/pdf?id=pD4Smou3Xp`). `changPathway2026` (`arXiv:2611.03699`) has a Research Square preprint DOI (`10.21203/rs.3.rs-11557561/v1`). The queries for this second 24 November pass are in `paper/related-work-watch-queries-2026-11-24b.txt`.

## 2026-11-24 — Hybrid particle filtering on Lennard-Jones 38--104 and missed Lennard-Jones sampling

Akoa, Research Square (24 November 2026), doi:10.21203/rs.3.rs-11833624/v1, introduces a hybrid particle filtering framework (`HPF`, source at `github.com/francoisakoa/hpfo`) combining box-uniform populations (\(P_0 = 3N + 56\)), linear invertible particle flow, diversity-weighted effective-sample-size resampling, adaptive annealing, island migration, stagnation kicks, contracting spherical bounds (\(R_0 = 5\) down to \(3\)), and exact-Hessian IPOPT/MUMPS local minimization on every active particle. Runs evaluate a squared-distance regularized Lennard-Jones potential \(q_{ij} = (\|r_i - r_j\|_2^2 + \tau)^{-1}\) with \(\tau = 10^{-8}\) across eight worker processes and ten OpenMP threads up to 1,000 outer iterations or 36,000 s without an evaluation cap. The preprint notes that counting energy calls alone does not account for the factorizations and linear solves that the local minimization performs. Across 30 populations per size against Cambridge targets (\(|E_\tau - E_{\mathrm{ref}}| \le 10^{-4}\)), HPF hits 30 of 30 on LJ38 (mean 178,925 evaluations, 16.2 s), 29 of 30 on LJ75 (6,115,607 mean success evaluations, 2,583.4 s), 26 of 30 on LJ76 (7,478,919 evaluations), 17 of 30 on LJ77 (9,873,759 evaluations), 6 of 30 on LJ98 (10,078,857 mean success evaluations, 25,716,020 all-run mean, max 40,292,501, 16,424.5 s; 13 of 30 in a separate fixed-population test, with misses clustering near \(+0.0224\) above the tetrahedral target), and 30 of 30 on LJ102, LJ103, and LJ104 (means 1,143,638, 1,232,786, and 4,108,697 evaluations; maxima 4,542,882, 6,016,238, and 9,331,737 evaluations; mean walls 447.5 s, 503.2 s, and 2,358.0 s). SciPy basin-hopping (`BH-OJ`) reaches 3 of 30 on LJ38 and 0 of 30 on LJ75--104, while GA, PSO, CLPSO, and SMC reach 0 of 30 everywhere. The preprint explicitly notes that its \(-1.67\times 10^{-7}\) to \(-2.60\times 10^{-6}\) offsets below Cambridge targets stem from the \(\tau = 10^{-8}\) smoothing rather than lower physical minima.

Relevance: Directly targets six of the eight Lennard-Jones sizes in Table~\ref{tab:gmin} (`LJ38`, `LJ75`, `LJ98`, `LJ102`, `LJ103`, `LJ104`), contradicts no Cambridge minimum or single-core hit rate (`anneal` hits `12/12` LJ38, `5/12` LJ75, `7/12` LJ98 inside \(4\times 10^5\) / \(4\times 10^6\) force calls), leaves the exclusion in Section~\ref{sec:gmin} accurate (different regularized potential, energy-call counts that do not account for factorizations and linear solves, multi-worker runs, max evaluations above \(4\times 10^6\)), and flags a new head-to-head comparison on `LJ38`, `LJ75`, `LJ98`, and `LJ102`--`LJ104` on the unregularized potential, one core, and matched total computational budget.

Two missed 2025 Boltzmann and thermodynamic Lennard-Jones papers extend the thermodynamic-sampling line without minimum-search hit rates: Dern, Redl, Pfister, Kollovieh, Lüdke, and Günnemann, arXiv:2509.03726 (3 September 2025; v2, 21 April 2026), introduce Energy-Weighted Flow Matching (`iEWFM` and `aEWFM`) for Boltzmann sampling from energy evaluations alone, including `LJ55`; and Maillard, Depondt, Finocchi, Huppert, Plé, Salomon, and Trassinelli, The Journal of Chemical Physics 163, 184109 (13 November 2025), doi:10.1063/5.0293473, also arXiv:2509.02361, extend nested sampling to temperature-dependent effective and path-integral quantum partition functions on Lennard-Jones clusters.

Relevance: Neither `dernEwfm2025` nor `maillardPartition2025` performs global-minimum search under a force-call budget or contradicts any Cambridge target or hit count.

Cite `akoaHpfLennardJones2026`, `dernEwfm2025`, and `maillardPartition2025`.

## 2026-11-24 — Missed Wales-group and AGOX/Hammer-group studies

Two further studies were missed in earlier passes. Neuman, Wesołowski, Bojarski, Dewan, Schäffler, Smardz, and Wales, The Journal of Chemical Physics 164, 044112 (23 January 2026), doi:10.1063/5.0310206, convert molecular-dynamics trajectories into disconnectivity graphs using Savitzky--Golay-smoothed extrema as stationary-point proxies without geometry optimization; the study builds on the `GMIN` / `OPTIM` toolchain and reports no Lennard-Jones, Morse, Gupta, or water-cluster global-minimum hit rates. Rønne and Hammer, arXiv:2507.18314 (24 July 2025; PyPI package `AGeDi 1.4.0`, 12 August 2026), introduce Atomistic Generative Diffusion (`AGeDi`) for metallic clusters (`QCD`) and 2D materials.

Three 2025 papers from the same two groups are already filed in `paper/related-work.bib` and are not repeated here: `carareLandscape172025` (Landscape17 kinetic transition networks), `christiansenGradientGc2025` (gradient-based grand canonical optimization with graph neural networks), and `pitfieldAugmentation2025` (CHGNet augmentation).

Relevance: `AGeDi` is a generative diffusion sampler outside `Table~\ref{tab:gofee}`, and neither paper changes the stock `AGOX GOFEE` comparison or reports Lennard-Jones `38`--`150` force-call hit rates.

Cite `neumanMdDisconnectivity2026` and `ronneAgedi2025`.

## 2026-11-24 — Conformer search, iRMSD, and GFN2-xTB ensembles

Two missed conformer-search methods from the CREST/Pracht line and one missed AIMNet2 diffusion study complement the manuscript discussion of conformer search: Pracht, Journal of Chemical Information and Modeling 65, 4501--4511 (30 April 2025), doi:10.1021/acs.jcim.4c02143, introduces `iRMSD`, a divide-and-conquer permutation-invariant RMSD pruning algorithm for symmetric molecules and rotamers (followed by `irmsd` `v0.2.0` by Pracht, Kaczun, Teeuwen, and Rindt on 19 November 2026, PyPI `irmsd 0.2.0`, Zenodo `doi:10.5281/zenodo.24374115`, concept `doi:10.5281/zenodo.24374114`, and `github.com/pprcht/irmsd`; an earlier note wrote `ppracht` and reported HTTP 404 before both Zenodo DOIs resolved); Zurek, Mallaev, Paul, van Staalduinen, Pracht, Ellerbrock, and Bannwarth, Journal of Chemical Theory and Computation 21, 1459--1475 (22 January 2025), doi:10.1021/acs.jctc.4c01275, formulate torsion-grid conformer search as tensor-train global energy minimization (`TTConf`) benchmarked directly against `CREST` metadynamics; and Nikitin, Anstine, Zubatyuk, Paliwal, and Isayev, ChemRxiv (v3, 12 July 2026; v1, 20 August 2025), doi:10.26434/chemrxiv-2025-k4h7v/v3, release `ChEMBL3D` (280 million AIMNet2-optimized geometries across 1.8 million compounds) and the stereochemistry-aware diffusion generator `LoQI`.

Relevance: `prachtIrmsd2025` underpins conformer deduplication (beside `hueblerCurcumaFilter2026`), `zurekTtconf2025` is a torsion-space conformer optimizer compared against CREST (distinct from `sozykinTensorTrain2026` on LJ5--45), and `nikitinChembl3d2026` targets drug-like conformer diffusion; none alters the withdrawn hexamer hit rates. The manuscript does not print a table of \(1\times 10^{-7}\) Eh gaps.

Recent November 2026 conformer studies cover ensemble sizing, stereochemical invariants, clustering protocols, screening alignment, and co-folding ensembles: Grenda, Geitner, and Kuhn, Journal of Chemical Information and Modeling (24 November 2026), doi:10.1021/acs.jcim.6c02739, show that ML \(^{31}\)P NMR chemical-shift improvements on `Ilm-NMR-P31` saturate at five conformers per molecule, hold on unrefined `GFN2-xTB` geometries, and match Boltzmann-weighted ensembles under equal random averaging; Shang, ChemRxiv (v3, 24 November 2026), updates the already-filed `shangFodorant2026` record (`10.26434/chemrxiv.15012459/v3`) with revised title while keeping the same 1,821-molecule `GFN2-xTB` ensemble statistics; Tursunbadalov, ChemRxiv (24 November 2026), doi:10.26434/chemrxiv.15012672/v1, proves chirality and bonded-geometry reachability invariants distinguishing torsion/rigid-body from Cartesian conformer parameterizations and introduces `PoseMend` (showing post-hoc force-field relaxation reintroduces stereochemical errors); Barrett and co-workers, ChemRxiv (17 November 2026), doi:10.26434/chemrxiv.15012392/v1, codify validation and null-model guidelines for unsupervised clustering of MD trajectories and conformer ensembles; Somers, Abeywardane, Coley, and Elkin, arXiv:2611.25076 (18 November 2026; v2, 20 November 2026), release `ShEPhERD-score` for GPU-accelerated 3D molecular feature alignment up to 1.03 million conformer alignments/s; and Hasyim, arXiv:2611.30062 (23 November 2026), applies enhanced transition-path MCMC sampling over `Boltz-2` denoising trajectories to recover biomolecular conformational ensembles.

Relevance: Situate `GFN2-xTB` ensemble sizing (`grendaP31Nmr2026`, `shangFodorant2026`) and conformer-analysis methodology without testing gas-phase water hexamers or contradicting any manuscript count.

Cite `prachtIrmsd2025`, `zurekTtconf2025`, `nikitinChembl3d2026`, `grendaP31Nmr2026`, `tursunbadalovPosemend2026`, `barrettUnsupervised2026`, `somersShepherdScore2026`, and `hasyimCofoldingTps2026`.

## 2026-11-24 — Water clusters, TIP4P/Ice nucleation, metal clusters, and periodic CSP

Three water-cluster and `TIP4P/Ice` works cover ML optical tensors, heterogeneous nucleation, and geometric descriptors: Ramos and co-workers, Journal of Chemical Theory and Computation (24 November 2026), doi:10.1021/acs.jctc.6c01942, benchmark `EM-CNN`, `HotPP`/`EquiNNx`, and `SA-GPR` on 150,000 embedded liquid-water \(\beta\) tensors; Camarillo, Oller-Iscar, Conde, Ramírez, Blazquez, and Sanz, Physical Review E 114, 045418 (29 October 2026), doi:10.1103/s5l1-b3jm, also arXiv:2611.15806 (11 November 2026), simulate heterogeneous ice nucleation from subcritical ice-like clusters under `TIP4P/Ice`; and Ignatov, Marinov, Gluhchev, and Vassileva, Water 18(16), 1992 (14 August 2026), doi:10.3390/w18161992, compare the geometric index \(S_n = d/l\) against MP2/NMR trends across `(H2O)2-6` motifs.

Relevance: None performs free-cluster `TIP4P` or `GFN2-xTB` global minimum search, so `TIP4P` energies (`(H2O)8`, `(H2O)10`, `(H2O)15`, `(H2O)20`) and the withdrawn hexamer hit rates stand uncontradicted. The manuscript does not print a table of \(1\times 10^{-7}\) Eh gaps.

Two nanocluster catalysis studies examine fluxional DFT landscapes: Roldao, Freitas Feitosa, Moraes, and Da Silva, The Journal of Physical Chemistry C 130(44), 15205--15220 (22 October 2026; print 5 November 2026), doi:10.1021/acs.jpcc.6c04448, sample metastable `Ni13`, `Pd13`, and `Pt13` cluster ensembles with `H*` adsorption (`Pt13` restructuring strongly under adsorbate binding); and Santos, Roldao, Moraes, de Vargas, and Da Silva, ACS Omega 11(45), 70587--70600 (31 October 2026; print 17 November 2026), doi:10.1021/acsomega.6c08283, screen `3d`, `4d`, and `5d` `TM13` nanocluster HER energetics. Two periodic materials and MLIP papers lie outside free-cluster optimization: Zhang and co-workers, arXiv:2611.18303 (13 November 2026), introduce `CGTransformer` (`63.24%` MP-20 match rate); and Nguyen and Kim, arXiv:2611.29187 (22 November 2026), release `CLFF` for concurrent-learning MLIP generation and PES scans.

Relevance: None reports Lennard-Jones, Morse, Gupta `Au55`, `TIP4P`, or `GFN2-xTB` hexamer global-minimum counts or alters the open ASE/AGOX/GMIN kit.

Pass-2 release check on 24 November 2026: `crest-lab/crest` remains `v3.0.2` (master tip `cfdc301f`, 16 June 2026); `grimme-lab/xtb` remains `v6.8.0` (5 November 2026); `agox/agox` on GitLab and PyPI remains `v3.11.1` (4 February 2026; `ksags/GOFEE` returns HTTP 404); `ase/ase` remains tagged at `3.29.0` on GitLab and PyPI (`master` advanced on 24 November 2026 to `6dc39d20`, documentation conversion merge only); `pele-python/pele` on GitHub and PyPI remains `v0.1.2` (12 October 2026); FACCTs still lists `ORCA 6.1.1` as newest public release (no new `GOAT` release); Cambridge `GMIN/` stays `Last-Modified` 17 March 2022 (`software.html` 13 September 2026, daily `svn.tar.bz2` archive 24 November 2026); and PyPI lists `irmsd 0.2.0` (19 November 2026) and `AGeDi 1.4.0` (12 August 2026).

Cite `ramosLiquidWaterHyperpol2026`, `camarilloTip4pIce2026`, `ignatovWaterDescriptors2026`, `roldaoFluxional2026`, `santosTm13Her2026`, `zhangCgtransformer2026`, and `nguyenClff2026`.

## 2026-11-24: CALYPSO sodium phases and platinum turnover

Wang, Zhang, Wang, Niu, Lv, and Wang, arXiv:2611.29889 (23 November 2026), pair `CALYPSO` crystal structure prediction with concurrently learned Deep Potential models over more than \(1.6\times 10^{6}\) configurations near sodium's melting-curve minimum, recovering `tI50` (`I4/m`) and proposing candidate crystal phases (`oC120`, `aP90`, `tI52`, `oP72`, `oP92`).

Marino, Han, Samira, Berry, Gordon, Alexandrova, and Christopher, Journal of the American Chemical Society (23 November 2026), doi:10.1021/jacs.6c18784, combine in situ IR spectroscopy with grand-canonical sampling to show that CO-covered supported platinum nanoparticles undergo kinetic trapping into flat, nonequilibrium metastable free-energy regions when CO turnover is faster than metal rearrangement (extending the experimental-catalysis context beside `chenDynamicCluster2026`).

Relevance: Neither gives a Cambridge Lennard-Jones energy, a Morse energy, or an `Au55` global-minimum hit count. Neither reports the withdrawn hexamer hit rates. The manuscript does not print a water-hexamer motif count. Neither fills the ASE, AGOX, and GMIN comparison kit, and neither calls for a new head-to-head on the current benchmarks.

Cite `wangSodiumCsp2026` and `marinoTurnoverPt2026`.

## 2026-11-24: Naphthalene-water clusters and nickel water adsorption

Foitzik and co-workers study mixed naphthalene-water clusters `[(Np)m(H2O)n]+/0/-` from helium-nanodroplet and supersonic-expansion sources (The Journal of Physical Chemistry A 130(45), 9127-9138, published online 2 November 2026, print 12 November 2026, doi:10.1021/acs.jpca.6c05674). They find that \(n=4\) is magic in all spectra, and that \(n=4\) and \(n=8\) are both magic in the negative-ion spectra from helium nanodroplets and from coexpansion. Monti, Noppe, Lugier, Brands, and Ensing, arXiv:2611.20706 (16 November 2026; v2, 22 November 2026), screen dissociative water (`OH* + H*`) adsorption sites on bare `MACE`-relaxed nickel nanoparticles (`Ni55`, `Ni91`, `Ni130`, up to ~3,000 atoms) using adsorbate-free graph neural networks.

Relevance: Neither performs a global-minimum search on bare TIP4P or GFN2-xTB water clusters. Neither reports the withdrawn hexamer hit rates or a Cambridge TIP4P or Lennard-Jones energy. The manuscript does not print a water-hexamer motif count. Neither calls for a new head-to-head on the current benchmarks.

The query strings for this 24 November pass are appended in `paper/related-work-watch-queries-2026-11-24.txt`.

Cite `foitzikNaphthaleneWater2026` and `montiNiWater2026`.

## 2026-11-25 — EnFlow v3, ABCluster 3.4 check, sulfa-drug CSP check, and `tahirRpaWater2024` wording fix

Xu, Yi, Meng, Zhao, and Bian, `arXiv:2512.22597` (`v1`, 27 December 2025; `v3`, 24 November 2026; Research Square mirror `doi:10.21203/rs.3.rs-9939967/v1`, 1 July 2026, `In Review`), introduce `EnFlow`, an energy-guided flow-matching model for joint molecular conformer generation and ground-state identification on `GEOM-QM9` and `GEOM-Drugs` in 1--2 ODE sampling steps, checking learned energy rankings against single-point and relaxed `GFN2-xTB` (`xTB 6.5.0`) energies (`CREST` is cited only for generating the GEOM reference ensembles).

Relevance: Like `yanEvaFlow2026` and `nikitinChembl3d2026`, `EnFlow` targets single-molecule drug-like conformer benchmarks rather than gas-phase water clusters or Lennard-Jones, Morse, Gupta, and `TIP4P` cluster global optimization, so it does not contradict the withdrawn hexamer counts. The manuscript does not print a table of \(1\times 10^{-7}\) Eh gaps and warrants no head-to-head.

A direct Crossref check on 25 November 2026 of `doi:10.1021/jacs.6c14137` (Wood, Bu\v{c}ar, Guo, Salvalaglio, and Price, *Journal of the American Chemical Society*, published online 18 November 2026, already filed as `woodOverpredictionCsp2026`) confirms the record remains an ASAP article with no volume, issue, or page numbers assigned. It treats periodic organic crystal polymorph prediction for sulfadiazine and sulfamerazine and bears on no claim in `paper/jctc/manuscript.tex`.

Release check on 25 November 2026: the canonical `ABCluster` page (`https://www.zhjun-sci.com/abcluster/`) reports `ABCluster 3.4` (released 7 January 2026, fixing an isomer bug for \(I\) and \(I_h\) symmetry cluster generation), whereas the `.html` path checked earlier returned 404. All other monitored tools remain unchanged since the 24 November pass-2 check: `crest-lab/crest` (`v3.0.2`, master `cfdc301f`, `gpu-master` `17a3cf9e`), `grimme-lab/xtb` (`v6.8.0`), `tblite/tblite` (`v0.8.0`), `agox/agox` (`v3.11.1`, `ksags/GOFEE` 404), `ase/ase` (`3.29.0`, master `6dc39d20`), `pele-python/pele` (`v0.1.2`), `ORCA` (`6.1.1`; the `6.2` manual URL returns a login page), `USPEX` (`26.5`), `CALYPSO` release notes (login-gated), and the Cambridge `GMIN/` (`17 March 2022`), `CCD` (`14 August 2026`), `tables.150.html` (`22 February 2026`), and `TIP4P-water.html` (`17 April 2020`) pages (`svn.tar.bz2` daily archive `24 November 2026 03:01 UTC`).

In `paper/jctc/manuscript.tex`, the sentence citing `tahirRpaWater2024` (`10.1021/acs.jpca.4c02411`, JPCA 2024, upgraded in `paper/jctc/refs.bib` on 24 November) still called the source `"the same preprint"`. Updated that sentence (wording only, no number changes) so it separates the published journal abstract's basis-set sensitivity finding from the earlier `arXiv:2404.10492v1` preprint abstract's statement on the water hexamer.

The queries run on 25 November 2026 are recorded in `paper/related-work-watch-queries-2026-11-25.txt`.

Cite `xuEnflow2025`.

## 2026-11-25 (pass 2) — Symmetry-reduced Morse saddle dynamics, L-BFGS vs steepest-descent basins, and full two-month sweep (`2026-09-25` to `2026-11-25`)

Lin, Yin, and Zhang, `arXiv:2611.31930` (`v1`, 24 November 2026, `math.NA`), *"Symmetry-reduced High-index Saddle Dynamics for Saddle Point Search under Continuous Symmetries"*, formulate `SR-HiSD` on the `SE(d)` quotient manifold by projecting out rigid-body translational and rotational zero-eigenvalue modes at every step. On 2D Morse clusters (`N = 5` to `10`, range parameter `\rho_0 = 6`) from 3,000 randomly perturbed initial configurations, `SR-HiSD` converges to index-1 saddles with `100.0%` success across all sizes versus `0.0--2.4%` for unprojected `1-HiSD` and `82.4--99.8%` for nullspace-preserving saddle search (`NPSS`), and constructs a 3D Morse (`N = 8`, `\rho_0 = 6`, starting minimum `E \approx -18.32`) solution landscape up to index-3 saddles (noting that the same `SE(d)` invariance appears in Lennard-Jones clusters).

Relevance: `SR-HiSD` targets prescribed-index transition-state and solution-landscape enumeration rather than global-minimum discovery (`M_38`, `M_55`, `M_80`), so it contradicts no claim or number in `paper/jctc/manuscript.tex` and warrants no head-to-head; its continuous `SE(3)` nullspace projection is mathematically adjacent to `anneal`'s rigid-motion projection (`src/curvature.rs`, `project_rigid_with`).

Suryadevara, Casiulis, and Martiniani, *Proc. Natl. Acad. Sci. U.S.A.* **123**(42), `e2604040123` (`doi:10.1073/pnas.2604040123`, online 16 October 2026, issue 20 October 2026; `arXiv:2409.12113`, `PMID 42886690`), *"The basins of attraction of soft-sphere packings are not fractal"*, test 2D Hertzian soft-sphere packings across `N = 8` to `4096`. Here `N = 16` is only the Fig. 1 landscape-slice example (and Fig. 4 line-intersect case). They also test 3D monodisperse Lennard-Jones spheres (Fig. 3, including `N = 128` sweeps and slices). Discrete-step optimizers `FIRE` and `L-BFGS` (including both `pele` and `GMIN`'s Fortran `MYLBFGS`) lose basin-mapping accuracy rapidly with `N` and induce apparent fractality. On `N = 128` 2D slices, `FIRE` and `L-BFGS` give average box-counting dimension `d_B \approx 1.3`, whereas `CVODE` and gradient descent (`GD`) give `d_B \approx 1.1`. In Table 1 (`\phi = 0.9` and `0.86`), `L-BFGS` gives `1.34 \pm 0.05` and `1.40 \pm 0.09`, while `FIRE` gives `1.24 \pm 0.09` and `1.33 \pm 0.09`. By contrast, `CVODE` gives `1.17 \pm 0.05` and `1.10 \pm 0.08`, and `GD` gives `1.16 \pm 0.06` at `\phi = 0.9`. Fixed-parameter `GD` still loses mapping accuracy at large `N`, while `CVODE` achieves the best time-for-error trade-off and recovers smooth, non-fractal basins. In the same soft-sphere packing line, Hagh, Liu, and Nagel, *Physical Review Research* (`doi:10.1103/g4y8-5t23`, published online 19 November 2026; `arXiv:2607.08094`), *"Basin-volume distributions in monodisperse particle packings and their role in memory formation"*, measure power-law catchment basin-volume distributions (`P_N(n) \approx A_N n^{-\alpha}`, `\alpha \approx 1` over seven decades) in `d = 2, 3` monodisperse packings.

Relevance: Suryadevara et al. bears directly on `anneal`'s `WarmLbfgs` local quencher (from the `pele`/Martiniani lineage, with 3D Lennard-Jones and `GMIN` `MYLBFGS` checks), whereas Hagh et al. treats bulk periodic soft-sphere memory. Neither contradicts any claim or printed number in `paper/jctc/manuscript.tex`, and neither warrants a head-to-head. `anneal` uses `L-BFGS` to reach minima under fixed force-call budgets without claiming exact steepest-descent basin partitions (`Section~\ref{sec:accept}` and `Appendix~\ref{sec:definitions}` define basins as regions of descriptor space), though Suryadevara et al. sharpens that caveat.

Cheng, Dai, Zhang, and Zhang, *Structural Chemistry* (`doi:10.1007/s11224-026-02905-3`, online 25 September 2026; subscription-paywalled, landing page and abstract only), introduce *"GMSFR: a new package for searching the global-minimum structure of free radicals based on an improved genetic algorithm"*. The authors belong to the same group as `zhangGmmlp2026`, `zhangGmsac2026`, `zhangSgmsc2026`, `chengGmupc2026`, `chengGmscg2026`, and `zhangBhsms2026`. The abstract describes a genetic-algorithm package combining multi-type mutations (translation, rotation, scaling), adaptive crossover strategies, and elitism selection. The abstract reports validation on 26 benchmark free-radical systems (naming Florbetapir, Artemisinin, and FDG as examples), without naming the other 23 systems or reporting numerical energies or hit rates.

Relevance: On the abstract alone (full text is paywalled), `GMSFR` addresses free-radical benchmarks rather than gas-phase water clusters or atomic `LJ`, Morse, and Gupta benchmarks. The abstract reports no energy or hit-rate comparison against those targets, so it contradicts no claim in `paper/jctc/manuscript.tex` and warrants no head-to-head.

Three Zenodo deposits by Mladenovski (`Paper 1`: `doi:10.5281/zenodo.24149914`, `v0.1.2` preprint, concept `10.5281/zenodo.24149913`, 12 November 2026; `Paper 2`: `doi:10.5281/zenodo.24187155`, `v1.0.0`, concept `10.5281/zenodo.24187154`, 13 November 2026) and Mladenovski and Mladenski (`Paper 3`: `doi:10.5281/zenodo.24298041`, `v1.0.0`, concept `10.5281/zenodo.24298040`, 17 November 2026) study generalized inverse-power and `(12,6)` Lennard-Jones-type equilibria with distinct scopes. `Paper 1` (*"Geometry-Dependent Equilibria in Generalized Lennard-Jones-Type Power-Law Systems"*) is a general-`N` study of constrained radial equilibria for `F(r) = A r^{-n} - B r^{-m}` (reference `n = 13, m = 7`). It scans regular polygons `N = 3..1000` and finds a scan-qualified minimum at `N = 4`, claiming no global theorem for all `N \ge 3`. It also derives the analytic large-`N` zeta limit `R_\infty = [2\zeta(12)/\zeta(6)]^{1/6}` (scoped to `n > m > 2`). It gives a co-spherical geometry bound under nearest-neighbor normalization, compares five Platonic solids, and runs full-vector residual and normalization-rescaling checks for deformed cuboids. `Paper 1`'s Zenodo summary calls `v0.1.2` a "review-corrected" "publication candidate" without detailing the reviews, while its release notes document two independent AI reviews: `RELEASE_NOTES_V0.1.1.md` (`https://github.com/eit-orbitos/EIT-LJ-Geometry/blob/v0.1.2/RELEASE_NOTES_V0.1.1.md`) documents nine mandatory corrections from an independent Tasklet AI review of `v0.1.0` (verdict `PASS WITH CORRECTIONS`, with an author-supplied summary in `review/TASKLET_REVIEW_SUMMARY_V0.1.md`), and `RELEASE_NOTES_V0.1.2.md` (`https://github.com/eit-orbitos/EIT-LJ-Geometry/blob/v0.1.2/RELEASE_NOTES_V0.1.2.md`) documents five required corrections from the independent Kimi AI review of `v0.1.1` (verdict `PASS WITH CORRECTIONS / READY WITH MINOR EDITS`, archived in `review/KIMI_INDEPENDENT_REVIEW_V0.1.1.md`). Both `RELEASE_NOTES_V0.1.2.md` and `review/TASKLET_REVIEW_SUMMARY_V0.1.md` state that AI reviews are not scientific peer review. `Paper 2` (*"EIT-LJ Full-Vector Equilibria and Stability (Paper 2)"*, for *"Full-vector equilibria of eight-particle two-term power-law clusters: uniqueness among cuboids and the Morse index of the cube"*) treats `N = 8` particles under `V(r) = A r^{-p} - B r^{-q}` (`p > q > 0`, including `(12,6)` LJ). Analytically, the cube is the only full-vector equilibrium among cuboids. The cubic equilibrium is a saddle with Morse index in `\{2, 3, 6\}`, analytic except for the `T_{2g}` transition certified with `Arb` ball arithmetic. `Paper 2`'s Zenodo record describes "three independent blind audits, carried out by a separate AI system (Kimi, Moonshot AI) and not a journal peer review" (all three passed without corrections). Its `docs/AI_USE_LOG.md` (`https://github.com/eit-orbitos/EIT_LJ_FULL_VECTOR_STABILITY/blob/v1.0.0/docs/AI_USE_LOG.md`) attributes those three audits (`audits/theorem3_v0.1/`, `audits/theorem4prime_v0.1/`, and `audits/manuscript_vs_dev10_v0.1/`) to Kimi (`K3.1 Pro High`, Moonshot AI) and notes that earlier development review comments in `docs/RESEARCH_LOG.md` do not name the reviewing system. `Paper 3` (*"EIT-LJ Cube Bifurcations (Paper 3)"*, for *"Symmetry-Breaking Bifurcations from the Cubic Equilibrium in Two-Term Inverse-Power Clusters"*) studies local symmetry-breaking bifurcations from the `N = 8` cubic equilibrium. Its principal results cover the local `A_{2u}/T_d` pitchfork, `T_{2g}/D_{3d}` transcritical, and `T_{2g}/D_{2h}` pitchfork branches (including the local Morse index for the `D_{2h}` branches), disclaiming global continuation or global stability. `Paper 3`'s Zenodo summary lists "archived independent computational audit reports" and states that release `V1.0.0` passed "both the final blind release audit and the independent RC2→V1.0.0 delta/preservation audit" without naming the auditing system there. Its `v1.0.0` GitHub release notes (`https://github.com/eit-orbitos/EIT_LJ_CUBE_BIFURCATIONS/releases/tag/v1.0.0`) state that "The audits are computational verifications by AI systems, archived verbatim; they are not journal peer review." Its `docs/AI_USE_LOG.md` (`https://github.com/eit-orbitos/EIT_LJ_CUBE_BIFURCATIONS/blob/v1.0.0/docs/AI_USE_LOG.md`) and `audits/README.md` (`https://github.com/eit-orbitos/EIT_LJ_CUBE_BIFURCATIONS/blob/v1.0.0/audits/README.md`) attribute the independent blind audits of Track A, Phase B1, erratum E-B1, B2.4, and B2.5 to Kimi (`Kimi Agent`, Moonshot AI), record that the `V1.0.0-rc2` final blind release audit was supplied by the author as the Kimi audit (though the report text does not name the auditing system), and note that the `B2.3 / Lemma Q` report does not name its auditing system. The standalone `V1.0.0_INDEPENDENT_DELTA_AUDIT.md` release asset likewise states that it is an independent computational release/preservation audit (not journal peer review) without naming the auditing AI system.

Relevance: `Paper 1` studies constrained radial equilibria of fixed symmetric geometries rather than unconstrained global-minimum search. The `N = 8` full-vector saddle and local-bifurcation certificates in `Papers 2` and `3` sit well below `N \ge 38` global-minimum certification. They leave `shenSevenParticle2026` (`N = 7`), `lecomteDiameter2026` (`N \ge 38` unproved), and all `paper/jctc/manuscript.tex` targets unaffected, requiring no head-to-head.

Two domain-specific cluster and nanoparticle studies published inside the two-month window (`2026-09-25` to `2026-11-25`) were also verified. Li, Vasilyev, Li, and Wang, *Journal of Physics: Materials* **9**(4), `045009` (`doi:10.1088/2515-7639/aeb0cf`, online 16 October 2026), present `UniGrow` (Uniform Successive Growth Algorithm), a successive-growth DFT screening workflow (not basin-hopping) for `[\mathrm{Fe(OH)}_3]_n` (`n = 1`--`8`) early iron-corrosion precursors. Although the abstract refers to global minimum structures, Section 2.1 explicitly hedges the results as the lowest-energy configurations located within `UniGrow`'s successive-addition sampling, not demonstrated global minima. Çallıoğlu and Arya, ChemRxiv (`doi:10.26434/chemrxiv.15010498/v1`, 15 October 2026), extend their earlier binary interfacial nanoparticle basin-hopping Monte Carlo approach to let unlike-particle interactions vary independently of like-particle interactions. They map 2D interfacial superlattices, periodic approximants, and 8- and 12-fold quasicrystals.

Relevance: Neither inorganic DFT successive-growth screening nor 2D colloidal interfacial assembly overlaps `anneal`'s benchmark set or contradicts any manuscript claim, and neither warrants a head-to-head.

Re-checking upstream software releases on 25 November 2026 confirms no newer tags or releases than already documented (`crest-lab/crest` `v3.0.2`, `grimme-lab/xtb` `v6.8.0`, `tblite/tblite` `v0.8.0`, `pele-python/pele` `v0.1.2`, `agox/agox` `v3.11.1`, `ase/ase` `3.29.0`, `ORCA` `6.1.1`, `ABCluster` `3.4`, `USPEX` `26.5`, and Cambridge `GMIN/`/`CCD`; `ksags/GOFEE` remains 404). The full two-month (`from-pub-date:2026-09-25`) arXiv, Crossref, OpenAlex, DataCite, and software-release queries run in this pass are logged in `paper/related-work-watch-queries-2026-11-25b.txt`.

Cite `linSrhisd2026`, `chengGmsfr2026`, `suryadevaraBasins2026`, `haghBasinVolumes2026`, `mladenovskiEitLjGeom2026`, `mladenovskiEitLjCube2026`, `mladenovskiEitLjBifurcations2026`, `liUniGrow2026`, `calliogluSuperlatticeBh2026`.

## 2026-11-25 (pass 3) — Water-cluster three-body potentials, NEO-sDFT water benchmarks, dual-quaternion similarity, and ORCA 7 notice

Jing, Ishaque, Simkó, Bačić, Felker, Garberoglio, and Szalewicz, *Journal of Chemical Theory and Computation* (published online 13 November 2026), `doi:10.1021/acs.jctc.6c01071`, extend automated first-principles flexible-monomer force-field construction from two-body to three-body (`3B`) nonadditive potential-energy surfaces and combine them with one-body and polarization contributions. They construct `3B` surfaces for `(H2O)3`, `(HF)3`, and `HF--(H2O)2`, reporting `3B` fit errors generally smaller than those of the published analytic expansion fits and on par with the best neural-network model for the water trimer, alongside higher-accuracy single-point ab initio benchmarks for small clusters.

Artiukhin, *Journal of Chemical Theory and Computation* (published online 23 November 2026), `doi:10.1021/acs.jctc.6c01732`, also `arXiv:2608.19834` (`v1`, 20 August 2026; `v2`, 12 November 2026), introduces nuclear-electronic orbital subsystem density-functional theory (`NEO-sDFT`), enabling quantum-mechanical treatment of selected protons in large molecular assemblies. Single-point accuracy is benchmarked against `NEO-DFT` on water clusters `(H2O)_M` (`M = 2, 3, 4, 5, 6, 10`), and computational scaling is demonstrated up to `(H2O)_303` (`909` atoms, `303` quantum protons) on existing water-cluster geometries. The displaced dimer structures come from Eitelhuber and Artiukhin, *Journal of Chemical Physics* **162**, 054117 (2025), `doi:10.1063/5.0241361`; the `M = 3, 4, 5, 6, 10, 12, 15, 30` clusters from Bandow and Hartke, *Journal of Physical Chemistry A* **110**, 5809 (2006); and the `M = 70`, `145`, `237`, and `303` models from Spångberg's water-cluster geometries on `ergoscf.org`, distributed with the `Ergo` code.

Vázquez-Hernández and Ireta, *Journal of Chemical Theory and Computation* **22**(22), 12212--12222 (published online 6 November 2026; issue 24 November 2026), `doi:10.1021/acs.jctc.6c01293`, define a rigid-molecule / fixed-conformer configurational similarity index (`Drt`) built from dual quaternions to capture relative positions and orientations simultaneously. They validate the pairwise metric on water dimer configurations and contrast molecular cluster packing motifs before using `Drt` to screen random crystal-structure pools for oxalic acid, maleic hydrazide, and formamide prior to geometry optimization.

Relevance: None of the three studies conducts global-minimum search on `TIP4P` water clusters (`(H2O)_8`--`(H2O)_{25}`), `GFN2-xTB` water hexamers, or atomic Lennard-Jones, Morse, and Gupta clusters. They contradict no Cambridge energy or Wales--Hodges `TIP4P` energy, or the withdrawn hexamer hit rates. The manuscript does not print a table of \(1\times 10^{-7}\) Eh gaps, and none calls for a new head-to-head comparison. `vazquezHernandezDualQuaternions2026` sits beside rigid-body and conformer deduplication metrics (`prachtIrmsd2025`, `tikhonovPermInv2026`, `somersShepherdScore2026`).

Release-API and upstream checks on 25 November 2026 confirm no newer numbered release across monitored codes since pass 2: `crest-lab/crest` stays `v3.0.2` (`master` tip `cfdc301f`, 16 June 2026; `gpu-master` `17a3cf9e`, 24 November 2025), `grimme-lab/xtb` stays `v6.8.0` (continuous `bleed` tag rebuilt 25 November 2026 at `09:09 UTC`), `tblite/tblite` stays `v0.8.0`, `pele-python/pele` stays `v0.1.2` (commit `b7081b93`, 12 October 2026), `agox/agox` stays tagged at `v3.11.1` on GitLab and PyPI (`dev` tip `22d94a6f`, 5 May 2026; `ksags/GOFEE` returns HTTP 404), `ase/ase` stays `3.29.0` on GitLab and PyPI (`master` moved 25 November 2026 to `252b9e12`, merging `moviebar-loose-ends`, with zero November 2026 commits in `ase/optimize` or `ase/ga`), `goedeckergroup/ase_mh` stays `1.1.3` (`10.5281/zenodo.24035625`), `openbabel/openbabel` (`CONFAB`) stays `openbabel-3-2-1`, `rdkit/rdkit` stays `Release_2026_09_2`, `ABCluster` stays `3.4`, `USPEX` stays `26.5`, and Cambridge `GMIN/` (`17 March 2022`), `software.html` (`13 September 2026`), `CCD.html` (`14 August 2026`), `tables.150.html` (`22 February 2026`), and `TIP4P-water.html` (`17 April 2020`) remain unchanged (automated `svn.tar.bz2` archive updated 25 November 2026 at `03:01 UTC`, `122,769,189` bytes). On FACCTs, `ORCA 6.1.1` remains the latest public release (leaving `GOAT` pinned to `ORCA 6.1.1`), while a 16 November 2026 news announcement (`https://www.faccts.de/2268-2/`) previews GPU-accelerated Hartree--Fock and hybrid DFT (`cuEST`) and the `SURFF` universal force field for an `ORCA 7` release event scheduled for 8 December 2026.

Cite `jingThreeBodyWater2026`, `artiukhinNeoSdft2026`, and `vazquezHernandezDualQuaternions2026`.

## 2026-11-25 (pass 4) — Conformer diversity, missing TIP4P/LJ/GMIN-like baselines, and release checks

Joos, Müller, De Clercq, Smirnova, Sabbe, and Lauwaert, Industrial \& Engineering Chemistry Research 65(19), 10205--10213 (9 May 2026), `doi:10.1021/acs.iecr.5c04139`, also `arXiv:2611.03679` (21 October 2026), study `COSMO-RS` liquid--liquid equilibria for tetrahydrofurfuryl alcohol--methyl isobutyl ketone--water and find that conformer diversity in $\sigma$-profiles matters more than total conformer count. It does not test gas-phase water clusters or atomic clusters and contradicts no manuscript count.

A fresh Crossref check on 25 November 2026 confirms `doi:10.1021/jacs.6c14137` (`woodOverpredictionCsp2026`, periodic molecular crystal structure prediction of sulfadiazine and sulfamerazine) remains an ASAP article with no volume, issue, or page numbers and remains marginal to `paper/jctc/manuscript.tex`.

### Missing TIP4P water-cluster global-minimum references (`n <= 55`)

Three peer-reviewed TIP4P cluster studies missing from `paper/related-work.md` (all three are already cited in `src/methods/gmin_hop.rs`; `scripts/tip4p_rates/enter_bench.sh` cites only the two Kazachenko and Thakkar papers, not Takeuchi) establish putative global minima for TIP4P water clusters well past the Cambridge Cluster Database cutoff of $n \le 21$: Takeuchi, Journal of Chemical Information and Modeling 48(11), 2226--2233 (2008), `doi:10.1021/ci800238w` (`TIP3P` $n \le 25$ and `TIP4P` $n \le 30$); Kazachenko and Thakkar, Chemical Physics Letters 476(1--3), 120--124 (2009), `doi:10.1016/j.cplett.2009.06.026` (improved minima-hopping on `TIP4P` through $n \le 37$); and Kazachenko and Thakkar, Journal of Chemical Physics 138(19), 194302 (2013), `doi:10.1063/1.4804399` (`TIP4P`, `TIP4P-Ew`, `TIP4P/2005`, `TTM2.1-F`, and `AMOEBA` through $n \le 55$). Herman and Xantheas, Physical Chemistry Chemical Physics 25(10), 7120--7143 (2023), `doi:10.1039/d2cp03241d`, further assess pairwise and many-body potentials against ab initio binding energies for $n = 2\text{--}25$.

Relevance and claim check: `paper/jctc/manuscript.tex` (Section~\ref{sec:transfer} and Table~\ref{tab:tip4p-gmin} caption) previously stated that `(H2O)25` `"has no independent reference and is not scored"`. The manuscript says `(H2O)25` is outside the Wales and Hodges TIP4P set used as the reference, which stops at $n \le 21$, and is not scored, and it cites `takeuchiWaterClusters2008` for new TIP4P global minima at $n = 25$, 28, 29, and 30. `paper/jctc/scripts/knockout_tables.py` computes hit statistics only for $n = 8$, $15$, $20$, and $21$; the $n = 25$ row prints only the lowest and median energies, and all 24 source rows at that size have `hit=0`. The pooled-reference rule in `scripts/tip4p_h2h/run_h2h.py` belongs to a separate summary and is not used by the paper table. No printed energy changes.

Table I of the published article by Kazachenko and Thakkar, Journal of Chemical Physics 138, 194302 (2013), `doi:10.1063/1.4804399`, gives interaction energies in kcal/mol. Its TIP4P columns list both the previous and this-work `(H2O)25` putative global-minimum energy as `-266.02 kcal/mol`. The manuscript's `-1113.035 kJ/mol` value is `-266.02 kcal/mol` at the displayed precision, so it is equal to that published value.

### Missing Lennard-Jones discovery, optimality, and basin-hopping benchmarks

Several key Lennard-Jones and `GMIN` landscape papers were absent from earlier watches:
- Leary and Doye, Physical Review E 60(6), R6320--R6322 (1999), `doi:10.1103/physreve.60.r6320`, discovered the tetrahedral global minimum of `LJ98` (`-543.665361`, `0.022404` below the `-543.642957` icosahedral minimum attributed to Deaven, Tit, Morris, and Ho, Chemical Physics Letters 256(1--2), 195--200 (1996), `doi:10.1016/0009-2614(96)00406-x`). `learyTetrahedral1999` and `deavenLennardJones1996` are filed in `paper/related-work.bib` and flagged for `paper/jctc/refs.bib` and `paper/jctc/manuscript.tex` Section~\ref{sec:intro} alongside `wales1997`, `marksSurfaceStructureEnergetics1984`, and `walesCambridgeClusterDatabase` (`paper/jctc/refs.bib` is currently blob-pinned in `scripts/paper_audit.py`).
- Locatelli and Schoen, Computational Optimization and Applications 26(2), 173--190 (2003), `doi:10.1023/a:1025798414605` (large-scale Lennard-Jones optimization); Xiang, Jiang, Cai, and Shao, Journal of Physical Chemistry A 108(16), 3586--3592 (2004), `doi:10.1021/jp037780t` (lattice-construction GA on `LJ13`--`LJ309`); Zhan, Piwowar, Liu, Hsu, Lai, and Chen, Journal of Chemical Physics 120(12), 5536--5542 (2004), `doi:10.1063/1.1649728` (multicanonical basin hopping on `LJ150`--`LJ185`); Takeuchi, Journal of Chemical Information and Modeling 46(5), 2066--2070 (2006), `doi:10.1021/ci600206k` (unbiased two-operator search for LJ clusters); Heiles and Johnston, International Journal of Quantum Chemistry 113(18), 2091--2109 (2013), `doi:10.1002/qua.24462` (cluster global-optimization review including Birmingham GA and basin hopping); Shang and Wales, Journal of Chemical Physics 141(7), 071101 (2014), `doi:10.1063/1.4893344` (Tsallis-statistics basin-hopping acceptance); Paleico and Behler, Journal of Chemical Physics 152(9), 094109 (2020), `doi:10.1063/1.5142363` (flexible adaptive grid basin-hopping benchmarked on Lennard-Jones clusters up to 100 atoms); Huang, Bi, Li, and Wen, Journal of Chemical Information and Modeling 60(4), 2219--2228 (2020), `doi:10.1021/acs.jcim.0c00130` (`BHGA` on 13-, 38-, and 55-atom `PtCo` clusters); Goodridge, Moriarty, Vogrinc, and Zocca, Journal of Global Optimization 84(2), 465--489 (2022), `doi:10.1007/s10898-022-01153-z`, `arXiv:2108.05229` (Basin Hopping with Skipping `BH-S`, tested on multimodal analytic landscapes rather than Lennard-Jones); Ono, Physical Review B 105(13), 134104 (2022), `doi:10.1103/physrevb.105.134104`, `arXiv:2111.13390` (vibrational metastability of Lennard-Jones clusters through $N=1610$, identifying non-icosahedral cores for $N \le 150$); Kiessling and Wales, Journal of Statistical Physics 191(1), 8 (2024), `doi:10.1007/s10955-023-03215-2`, `arXiv:2312.00988` (extends `kiesslingLennardJones2023`'s necessary optimality conditions to $K$-body potentials including Lennard-Jones plus Axilrod--Teller); Cañizo and Ramos-Lora, Modeling and Simulation in Science, Engineering and Technology, 55--78 (2024), `doi:10.1007/978-3-031-73423-6_2`, `arXiv:2403.00594` (review of discrete interaction minimizers using `GMIN`); and Skipper, Moore, and Royall, Journal of Chemical Physics 161(14), 144308 (2024), `doi:10.1063/5.0225759`, `arXiv:2406.16076` (dipolar colloid clusters via `GMIN`).

None of these introduces a lower energy than the Cambridge Lennard-Jones targets or contradicts any printed `anneal` hit count. `paleicoFlexibleGrid2020` benchmarks basin hopping on Lennard-Jones clusters through 100 atoms and warrants a matched force-call comparison if adaptive-grid moves are evaluated against the template-free preset.

### Missing structure-search software baselines (`BEACON`, `GOFEE`, `AGOX`, `ASE-GA`, `TGMin`, `CALYPSO`, `NWPEsSe`, `KLMC`, `FLAME`, `CREST 2020`)

Twelve foundational software and surrogate-search papers were missing from `paper/related-work.md`: Kaappa, del Río, and Jacobsen, Physical Review B 103(17), 174114 (2021), `doi:10.1103/physrevb.103.174114` (`BEACON`, gradient-enhanced GPR global optimization; this is a reference the earlier `"A different BEACON"` note left out, because that note covered only structure-search papers from its own watch, and `src/soap_gp.rs` references `BEACON` directly); Kaappa, Larsen, and Jacobsen, Physical Review Letters 127(16), 166001 (2021), `doi:10.1103/physrevlett.127.166001` (`ICE-BEACON`); Bisbo and Hammer, Physical Review B 105(24), 245404 (2022), `doi:10.1103/physrevb.105.245404`, `arXiv:2012.15222` (extended `GOFEE` with clustered populations and final DFT relaxation); Rønne, Christiansen, Slavensky, Tang, Brix, Pedersen, Bisbo, and Hammer, Journal of Chemical Physics 157(17), 174115 (2022), `doi:10.1063/5.0121748`, `arXiv:2208.09273` (`AGOX` local SOAP-GAP surrogate); Vilhelmsen and Hammer, Journal of Chemical Physics 141(4), 044711 (2014), `doi:10.1063/1.4886337` (the `ase.ga` genetic algorithm, whose deprecated remainders `ase/ase` removed in commit `4974ca5a` on 27 October 2026); Zhao, Chen, and Li, Nano Research 10(10), 3407--3420 (2017), `doi:10.1007/s12274-017-1553-z` (`TGMin`), and Chen, Zhao, Zhang, and Li, Journal of Computational Chemistry 40(10), 1105--1112 (2019), `doi:10.1002/jcc.25649` (`TGMin-2` constrained basin hopping); Lv, Wang, Zhu, and Ma, Journal of Chemical Physics 137(8), 084104 (2012), `doi:10.1063/1.4746757` (`CALYPSO` particle-swarm structure prediction for clusters); Zhang, Glezakou, Rousseau, and Nguyen, Journal of Chemical Theory and Computation 16(6), 3947--3958 (2020), `doi:10.1021/acs.jctc.9b01107` (`NWPEsSe`, predecessor to `RANGE` / `zhangRangeTs2026`); Woodley, Journal of Physical Chemistry C 117(45), 24003--24014 (2013), `doi:10.1021/jp406854j` (`KLMC`, Knowledge Led Master Code); Amsler, Rostami, Tahmasbi, Khajehpasha, Faraji, Rasoulkhani, and Ghasemi, Computer Physics Communications 256, 107415 (2020), `doi:10.1016/j.cpc.2020.107415`, `arXiv:1912.04055` (`FLAME`); and Pracht, Bohle, and Grimme, Physical Chemistry Chemical Physics 22(14), 7169--7192 (2020), `doi:10.1039/c9cp06869d` (the 2020 `CREST` `iMTD-GC` paper preceding `prachtCrestProgramExploration2024`). None alters the `ASE 3.29.0`, `AGOX v3.11.1`, `GMIN`, or `CREST 3.0.2` pins or contradicts any printed count.

### Release checks on 25 November 2026 (pass 4)

All numbered releases remain unchanged: `crest-lab/crest` `v3.0.2` (master `cfdc301f`, 16 June 2026), `grimme-lab/xtb` `v6.8.0` (5 November 2026; master tip advanced on 25 November 2026 at 09:09 UTC to `de1e3af6`, internal coordinate refactor only, not a release), `tblite/tblite` `v0.8.0` (29 October 2026), `agox/agox` `v3.11.1` on GitLab and PyPI (4 February 2026; `au-agox/agox` releases/tags 404; `ksags/GOFEE` 404), `ase/ase` `3.29.0` on GitLab and PyPI (21 June 2026; master `6dc39d20`, 24 November 2026, the tip when this pass was recorded at 11:54 UTC on 25 November 2026, before master moved to `252b9e12` at 13:17 UTC, as pass 3 records; `ase/optimize/basin.py` and `minimahopping.py` unchanged since September 2026), `pele-python/pele` `v0.1.2` on GitHub and PyPI (12 October 2026), `ORCA 6.1.1` (`docs/orca/6.2/manual/` login-gated), `ABCluster 3.4` (`zhjun-sci.com/abcluster/`, Last-Modified 24 August 2026), `USPEX 26.5` (17 November 2026), and Cambridge `GMIN/` (`Last-Modified` 17 March 2022; `svn.tar.bz2` daily cron snapshot updated `25 Nov 2026 03:01:20 GMT`; `tables.150.html` 22 February 2026; `TIP4P-water.html` 17 April 2020).

The pass-4 queries run on 25 November 2026 are recorded in `paper/related-work-watch-queries-2026-11-25c.txt`.

Cite `joosConformerDiversity2026`, `takeuchiWaterClusters2008`, `kazachenkoWaterClusters2009`, `kazachenkoWaterNanodroplets2013`, `hermanWaterAssessment2023`, `learyTetrahedral1999`, `deavenLennardJones1996`, `locatelliLargeScaleLj2003`, `xiangLatticeGa2004`, `zhanMulticanonical2004`, `takeuchiCleverLj2006`, `heilesGlobalOptReview2013`, `shangTsallisBh2014`, `paleicoFlexibleGrid2020`, `huangBhgaPtco2020`, `goodridgeBhs2022`, `onoLjMetastability2022`, `kiesslingManyBody2024`, `canizoDiscreteMinimizers2024`, `skipperDipolarGmin2024`, `kaappaBeacon2021`, `kaappaIceBeacon2021`, `bisboGofee2022`, `ronneLocalSurrogate2022`, `vilhelmsenAseGa2014`, `zhaoTgmin2017`, `chenTgmin22019`, `lvCalypsoClusters2012`, `zhangNwpesse2020`, `woodleyKlmc2013`, `amslerFlame2020`, and `prachtCrest2020`.

## 2026-11-25 (pass 5) — Print pages for seven records

Crossref works records read on 25 November 2026 assign volume, issue, and pages to seven notes that still said those fields were absent. The sentences above, and the matching entries in `related-work.bib`, now carry those fields. `refs.bib` is updated for `rockArgonHexamer2026` and `baruahWaterSix2026`, the two of the seven that the Supporting Information cites. The online and print dates are the `published-online` and `published-print` fields.

- Rock, Clothier, and Tschumper, ACS Physical Chemistry Au 6(6), 1576--1586 (online 20 October 2026; print 25 November 2026), doi:10.1021/acsphyschemau.6c00129.
- Baruah, ACS Omega 11(45), 71532--71546 (online 5 November 2026; print 17 November 2026), doi:10.1021/acsomega.6c10192.
- Song, Shi, She, Sun, Cao, and Xuan, Crystal Growth and Design 26(22), 9234--9244 (online 5 November 2026; print 18 November 2026), doi:10.1021/acs.cgd.6c00574.
- Guevara-Vela, Rodríguez-Kessler, Muñoz-Castro, and Rocha-Rinza, The Journal of Physical Chemistry A 130(46), 9294--9303 (online 8 November 2026; print 19 November 2026), doi:10.1021/acs.jpca.6c05536.
- Rindt and Pracht, Journal of Chemical Theory and Computation 22(22), 12324--12338 (online 2 November 2026; print 24 November 2026), doi:10.1021/acs.jctc.6c01611. The earlier note dated the online record 3 November; the Crossref `published-online` field is 2 November.
- Nguyen and co-workers, ACS Omega 11(46), 73141--73155 (online 12 November 2026; print 24 November 2026), doi:10.1021/acsomega.6c11744.
- Wu, Jia, and co-workers, ACS Catalysis 16(22), 22888--22902 (online 29 October 2026; print 20 November 2026), doi:10.1021/acscatal.6c06280.

None of these page assignments changes a Cambridge energy, a Wales--Hodges TIP4P energy, or the withdrawn hexamer hit rates. The manuscript does not print a table of \(1\times 10^{-7}\) Eh gaps, and none calls for a new head-to-head. The same pass found no arXiv or Crossref record, from 18 November 2026 through 25 November 2026, on cluster global optimisation, basin hopping, Lennard-Jones cluster benchmarks, TIP4P water clusters, or conformer search that is not already filed. Numbered releases are unchanged: CREST `v3.0.2` (master `cfdc301f`), AGOX `v3.11.1`, ASE `3.29.0` (no commits since 18 November 2026 in `ase/optimize/basin.py` or `ase/optimize/minimahopping.py`), pele `v0.1.2`, and `ksags/GOFEE` still returns HTTP 404. Cambridge `GMIN/` and `OPTIM/` stay `Last-Modified` 17 March 2022. GitHub repository search found no GOAT release repository. The FACCTs news list still leads with the 16 November 2026 GPU item already filed, and it shows no newer numbered ORCA release.

## 2026-11-25 (pass 6) — Rigid-fragment microsolvation (`SEEKER`), hydrated peptide water nanoclusters, `PRISMol`, and `iRMSD v0.2.0` resolution

Lazzari and Barone, *Journal of Computational Chemistry* **47**(31), `e70581` (published online 24 November 2026; Crossref record created 25 November 2026; `PMID 43079788`), `doi:10.1002/jcc.70581`, *"Multi-Objective Sampling of Gas-Phase Microsolvation Landscapes"*, extend `SEEKER` (`lazzariSeeker2026`, intramolecular torsional space) to multi-objective evolutionary search of rigid-fragment pose space for gas-phase microsolvation. Pareto selection combines exploration energy and hydrogen-bond descriptors to retain diverse candidates before optimization. They apply the workflow to formic acid, imidazole hydrates, and uracil (reproducing experimental rotational constants of uracil monohydrate to within a few tenths of a percent), run matched-seed ablations showing that both the full objective set and energy-only searches retain exclusive low-energy optimized groups, and compare against established tools (its reference list cites `wales1997`, minima hopping, `CREST`, `QCG`, `ORCA 6.1.1 SOLVATOR`, `OGOLEM`, atomic and rigid `ABCluster`, `Pool-BCGA`, `GFN2-xTB`, and `GFN-FF`).

Livoni, Glick, and Shields, *The Journal of Physical Chemistry A* (published online 25 November 2026; Crossref record created 25 November 2026 at `16:01 UTC`), `doi:10.1021/acs.jpca.6c06593`, *"Gas-Phase Prebiotic Peptide Elongation in Water Nanoclusters: From Diglycine to Tetraglycine"*, investigate gas-phase tetraglycine formation under sequential hydration by up to six water molecules. Transition-state structures are sampled with `GFN2-xTB` (citing `CREST`, `10.1039/C9CP06869D`, and `GFN-xTB`), optimized at \(\omega\)B97X-D/6-31++G(d,p), and refined with `DLPNO-CCSD(T)/CBS`, finding that six waters give the largest barrier reduction (`9.5 kcal mol^{-1}`) at `216.65 K` while three waters are most effective at higher temperatures.

Teeuwen, Zenodo (`v1.0`, published 25 November 2026), `doi:10.5281/zenodo.23516276` (concept `doi:10.5281/zenodo.23516275`; archive files currently restricted pending method publication), releases `PRISMol` (*"PRISMol: Permutation-driven, Rotor-corrected Idealised Symmetry of Molecules"*). It reports four symmetry levels (pure topology, realized topology, rotor-corrected geometry, and pure geometry), reads `ASE`-supported formats, analyzes trajectories and conformer ensembles (explicitly including a `CREST` conformer search), symmetrizes geometries, and requires `iRMSD` `v0.2.0` (`doi:10.5281/zenodo.24374115`, concept `doi:10.5281/zenodo.24374114`, 19 November 2026; Pracht, Kaczun, Teeuwen, and Rindt, `github.com/pprcht/irmsd`, adding bond-preserving atom matching and parallel conformer-ensemble sorting and pruning). The 24 November `iRMSD` parenthetical above is corrected accordingly, fixing the `ppracht` owner typo and stale 404 note now that both Zenodo DOIs and `github.com/pprcht/irmsd` resolve.

Relevance: None of these entries performs global-minimum search on bare `TIP4P` water clusters (`(H2O)_8`--`(H2O)_{25}`), bare `GFN2-xTB` water hexamers, or atomic Lennard-Jones, Morse, and Gupta clusters. None contradicts any Cambridge energy, Wales--Hodges `TIP4P` energy, or the withdrawn hexamer hit rates. The manuscript does not print a table of \(1\times 10^{-7}\) Eh gaps in `paper/jctc/manuscript.tex` or `paper/jctc/si.tex`, and none calls for a new head-to-head on the current benchmarks (`lazzariSeekerMicrosolvation2026` sits beside `lauriaComplax2026` and `zhangAbclusterRigid2016` on rigid-fragment microsolvation; `teeuwenPrismol2026` and `prachtIrmsdSoftware2026` sit beside conformer deduplication and symmetry analysis).

Release-API check on 25 November 2026 (`18:20 UTC`): no newer numbered release across `crest-lab/crest` (`v3.0.2`), `grimme-lab/xtb` (`v6.8.0`), `tblite/tblite` (`v0.8.0`), `pele-python/pele` (`v0.1.2`), `agox/agox` (`v3.11.1`; `ksags/GOFEE` HTTP 404), `ase/ase` (`3.29.0`; `master` `252b9e12`, zero November commits in `ase/optimize` or `ase/ga`), `goedeckergroup/ase_mh` (`1.1.3`), `ORCA` (`6.1.1`; `ORCA 7` previewed for 8 December 2026), `ABCluster` (`3.4`), `USPEX` (`26.5`), or Cambridge `GMIN/`/`OPTIM/`/`CCD` pages since pass 4.

Cite `lazzariSeekerMicrosolvation2026`, `livoniWaterNanoclusters2026`, `teeuwenPrismol2026`, and `prachtIrmsdSoftware2026`.

## 2026-11-26 — GPU precision ladder for the GFN2-xTB eigensolver

Han and Lin, ChemRxiv (26 November 2026), doi:10.26434/chemrxiv.15012813/v1, patch the GPU eigensolver of xtb with an adaptive FP32/FP64 ladder. Each self-consistent-charge iteration starts in FP32 and switches to FP64 once the largest change on the Hamiltonian diagonal falls below a threshold. A converged density is accepted only from an FP64 solve. The CPU path stays bit-identical. On 32 systems with up to 19,200 basis functions, the 29 systems that finish on the GPU agree with the CPU to within \(2.4\times 10^{-7}\) Eh, below the SCC threshold.

Relevance: This is an evaluation path for GFN2-xTB, beside `luXtbloom2026` and the xtb 6.8.0 energy shift. It does not rerun the water hexamer or the Lennard-Jones maps. The abstract says the CPU path stays bit-identical and does not name the xtb release that was patched. The manuscript still names xtb 6.7.1 for the archived hexamer relaxations. The 11 November note says the manuscript does not print a table of \(1\times 10^{-7}\) Eh gaps. The GPU agreement window is wider than that scale, and this preprint does not recompute the archived relaxations, so it does not contradict the 6.7.1 record or the withdrawn hexamer hit rates. No search head-to-head. Keep the hexamer table on xtb 6.7.1. A later check can re-polish the same finals on this GPU ladder. Do not start a new CREST search for it.

Release check on 26 November 2026: no numbered release is newer than the 25 November pass. `crest-lab/crest` remains `v3.0.2` (25 August 2024). `grimme-lab/xtb` remains `v6.8.0` (5 November 2026); the rolling `bleed` release still points at `de1e3af6`. `pele-python/pele` remains `v0.1.2` (12 October 2026). The `ase/ase` GitLab releases list is empty and the newest tag is still `3.29.0` (21 June 2026). `agox/agox` remains tagged at `v3.11.1` (4 February 2026). `ksags/GOFEE` returns HTTP 404. A GitHub search for a Wales-group GMIN repository returned no hits, and a GitLab name search for GMIN returned unrelated projects.

Cite `hanGpuXtb2026`.

## 2026-11-26 (pass 2) — ABCluster hydrates of iodine oxides

Engsvang, Hasan, and Elm, ChemRxiv (26 November 2026), doi:10.26434/chemrxiv.15012805/v1, sample hydrate configurations of iodine oxyacid and iodine oxide clusters with ABCluster and CREST. The hydrolysis kinetics of selected small oxide hydrates are calculated at \(\omega\)B97X-D4/def2-TZVP with a DLPNO-CCSD(T)/aug-cc-pVTZ-PP correction. Final structures and frequencies are at \(\omega\)B97X-D3BJ/aug-cc-pVTZ-PP. Single-point corrections are at ZORA-DLPNO-CCSD(T0)/TZVPP, with ma-ZORA-def2-TZVPP on non-iodine atoms and SARC-ZORA-TZVPP on iodine. Iodine oxyacid clusters generally exhibit limited hydration. Iodine oxide-containing clusters exhibit a substantially higher degree of hydration than the oxyacid clusters and often populate higher hydrates. The abstract says that hydration slightly suppresses oxyacid nucleation and enhances oxide nucleation, with a maximum enhancement around 20--40% relative humidity. Section 3.4 reports that the cluster formation potential changes by less than an order of magnitude from 0 to 100% relative humidity, and that the change is negligible for every condition studied.

Relevance: This preprint is on the same watch as `hasanAcidClusters2026`. Hasan and Elm are authors of that paper, which already samples atmospheric acid--base clusters with ABCluster and CREST. This preprint is iodine oxides and oxyacids. It gives no Cambridge energy and no hexamer count. It does not contradict the withdrawn hexamer hit rates. The manuscript does not print a table of \(1\times 10^{-7}\) Eh gaps. It does not warrant a head-to-head on the Lennard-Jones preset or on the CREST hexamer table.

Cite `engsvangIodineHydrates2026`.

## 2026-11-28 — A Thole-Type Drude Water Model for Molecular Hyperpolarizabilities

Wang, Zhang, Li, Chen, Yu, and Yan, Journal of Chemical Theory and Computation (published online 28 November 2026), doi:10.1021/acs.jctc.6c01886, *"A Thole-Type Drude Water Model for Molecular Hyperpolarizabilities"*, propose a flexible polarizable Thole-type Drude water model with mutual intramolecular electrostatics among the atomic sites and the Drude particles. The parameters are fitted to high-level ab initio data on monomers, dimers, and clusters. The abstract says the model captures the main features of the multipoles and hyperpolarizabilities of the water monomer, the configurations and binding energies of water clusters, and the structure of bulk water, and that the self-diffusion coefficient and the static dielectric constant come out too high. The Crossref record has no volume, issue, or pages.

Relevance: The surface is this Drude model, not TIP4P and not GFN2-xTB. The abstract names no Wales--Hodges energy, no Cambridge energy, and no hexamer hit rate. It does not contradict those energies or the withdrawn hexamer hit rates. It does not warrant a head-to-head on the TIP4P preset or on the CREST hexamer table.

Cite `wangTtdWater2026`.

## 2026-11-28 — ASE 3.30.0

GitLab tag `3.30.0` on `ase/ase` is dated 27 November 2026, commit `473e5140`. PyPI `ase` is `3.30.0`. It is the first numbered tag after `3.29.0` (21 June 2026). The GitLab releases list is still empty. Between the two tags, `ase/optimize/basin.py` changes in `ed51ab1f` (1 September 2026), a ruff pass, and in `1d62d99c` (8 September 2026), a docstring example. The ruff pass rewrites `1.e32` as `1.0e32` and `-1.` as `-1.0`. The hop is still a uniform draw on the cube, scaled by `dr`, then the same local-optimiser call. `ase/optimize/minimahopping.py` changes only in `5309ef14` (1 September 2026), the same ruff pass. The defaults in that diff stay `T0` = 1000 K, `Ediff0` = 0.5 eV, and `fmax` = 0.05 eV/Å. The directory `ase/ga` is present at tag `3.29.0` and absent at tag `3.30.0`. That is the 27 October 2026 removal already noted on master, commit `4974ca5a`. Master moved on 28 November 2026 to `d5bcde87`, a changelog-category merge, after the tag. Later the same day master moved to `01ea99f1`, keyword-only optimizer arguments, after that merge. That commit is not in the 3.30.0 tag. No bibliographic entry: the tag has no DOI.

Relevance: The open ASE arm is basin hopping on tag 3.29.0. Tag 3.30.0 leaves that algorithm and those constructor defaults in place, so it does not contradict the printed ASE hit counts. Keep the open arm on 3.29.0. No new head-to-head.

Release check on 28 November 2026: `crest-lab/crest` remains `v3.0.2` (25 August 2024; master `cfdc301f`, 16 June 2026). `agox/agox` remains tagged at `v3.11.1` (4 February 2026; dev tip `22d94a6f`, 5 May 2026). `ksags/GOFEE` returns HTTP 404, and a GitHub name search for GOFEE returned feed parsers rather than a structure-search repository. GitHub repository search for `GOAT ORCA global optimization`, for `GMIN Wales basin`, and for `GOPT global optimization cluster` returned no hits. GitLab name search for GMIN, GOPT, and GOAT returned unrelated projects. `pele-python/pele` remains `v0.1.2` (commit `b7081b93`, 12 October 2026). `grimme-lab/xtb` remains `v6.8.0` (5 November 2026); the rolling `bleed` release still points at `de1e3af6`. `tblite/tblite` remains `v0.8.0` (29 October 2026). Cambridge `GMIN/` and `OPTIM/` stay Last-Modified 17 March 2022 (`software.html` 13 September 2026). The FACCTs news list still leads with the 16 November 2026 GPU item, which names ORCA 7 as the GPU target, and the newest release heading is still ORCA 6.1.1 (9 December 2025).

## 2026-11-28 (pass 2) — ASE 3.30.0 release notes and calls

ASE tag `3.30.0` is dated 27 November 2026, commit `473e514041`, message `ASE version 3.30.0`. PyPI lists the same version, uploaded the same day. On that tag, `doc/releasenotes.rst` says the release notes are still to be written.

`ase/optimize/basin.py` differs from tag `3.29.0` by the ruff pass `ed51ab1f` and the docstring example in `1d62d99c`. `ase/optimize/minimahopping.py` changes only by the ruff pass `5309ef14`. Its syntax tree matches `3.29.0` with the docstrings left in. With the basin docstring removed, that syntax tree matches too, and the default arguments of both files match. `BasinHopping` still defaults to `FIRE`. `MinimaHopping` still defaults to `QuasiNewton`, which the package sets to `BFGSLineSearch`. `ase/optimize/optimize.py` differs by formatting and docstring examples. With those docstrings removed, the syntax tree matches `3.29.0`. `FIRE`, `BFGS`, `LBFGS`, `BFGSLineSearch`, and `GoodOldQuasiNewton` each gained `@deprecate_positionals(2)`, new in 3.30.0. The wrapper counts `self`, so two explicit positional arguments already warn. It then calls the same function with the same arguments. The printed arms pass the atoms object as the only positional argument, and the local step passes its logfile as a keyword, so those calls do not warn and do not change the step.

The manuscript prints those arms as ASE 3.29.0 at constructor defaults. The hit counts stand. This tag does not contradict them. The hop is the same program, so this release does not call for a new head-to-head.

ArXiv and Crossref queries covering 21--28 November 2026 added no cluster global-optimisation, Lennard-Jones cluster, water-cluster, or conformer-search record beyond the notes already on file. The other numbered releases are unchanged on 28 November 2026. `crest-lab/crest` remains `v3.0.2` (25 August 2024). `grimme-lab/xtb` remains `v6.8.0` (5 November 2026); `main`, which the `bleed` release targets, is still `de1e3af6` (25 November 2026). `pele-python/pele` remains `v0.1.2` (12 October 2026). `agox/agox` remains tagged at `v3.11.1` (4 February 2026). The Cambridge `GMIN/` page is still last modified on 17 March 2022. The daily `svn.tar.bz2` archive header is 28 November 2026, 122834536 bytes. That header is the daily cron snapshot. The FACCTs news list still leads with the 16 November 2026 item on GPU-accelerated ORCA 7. There is no newer numbered ORCA release and no GOAT release.

No bibliographic entry: a tag date is not a DOI.

## 2026-11-29 — klasp, CHAVIS, and the CRAFT-ε journal record

Spackman and Brookes, ChemRxiv (posted 26 November 2026), doi:10.26434/chemrxiv.15012881/v1, release klasp, a crystal-structure prediction program. Trial molecular crystals are minimised as rigid bodies with distributed multipoles and an empirical repulsion--dispersion potential, then deduplicated and refined with a machine-learned interatomic potential. One source runs on CPUs and on GPUs. With the same energy model as existing implementations, the abstract says klasp reproduces their lattice energies to within a few hundredths of a kJ mol$^{-1}$. On 13 targets from the CCDC blind tests, the force field finds the experimental structure for 10 of the 12 targets with a $Z' = 1$ reference, and refinement finds 11, seven of them at rank 1.

Relevance: klasp searches periodic molecular crystals. It does not search atomic Lennard-Jones clusters or TIP4P or GFN2-xTB water clusters. It reports no Cambridge energy and no hexamer hit rate, so it does not contradict those energies or the withdrawn hexamer hit rates. The molecules stay rigid during the lattice search, so the search is not the CREST conformer sampling in the manuscript. No head-to-head on the template-free preset.

Yoo, Kim, Kim, and Yoon, ChemRxiv (posted 26 November 2026), doi:10.26434/chemrxiv.15012866/v1, release CHAVIS for saddle points of surface dissociations. Products are built from chemical rules rather than enumerated. Given SMILES strings, a reaction equation, a slab, and the UMA potential, CHAVIS scans the breaking bond and validates each transition state by its mode and by its connection to the reactant and the product. On methane dry reforming on Ni(111) the abstract says it validates all 15 dissociation reactions in each of three runs. An enumeration workflow started from the same reactants misses two of those reactions. DFT single points at the CHAVIS geometries reproduce reported PBE barriers with a mean absolute deviation of 0.05 eV.

Relevance: CHAVIS searches surface transition states, not cluster global minima. It reports no Lennard-Jones energy, no Wales--Hodges TIP4P energy, and no hexamer hit rate. It does not contradict those claims and does not warrant a head-to-head on the basin-hopping preset.

The Crossref record doi:10.1016/j.fluid.2026.114929, created 26 November 2026, is Simon Müller, Fluid Phase Equilibria 615, 114929. The words match the CRAFT-$\varepsilon$ preprint already filed as `muellerCraftEps2026`. Crossref stores the mark as a Latin small letter open e and sentence-cases the subtitle. The published date field is April 2027, and there is no published-online field. doi.org redirects to the Elsevier linkinghub page for PII S0378381226002700, which points at the ScienceDirect article with that PII. The arXiv abs page for 2610.28850, read the same day, carries the preprint title and the same author and no journal reference. The Crossref record has no abstract, so the preprint counts in the 22 November note stay as written. The bib entry now carries this DOI, and its year is 2027.

Release check on 29 November 2026: `crest-lab/crest` remains `v3.0.2` (master `cfdc301f`, 16 June 2026). The `grimme-lab/crest` fork has no 3.0 tag, and its latest-release endpoint returns HTTP 404. Its only entry on the GitHub releases list is the moving prerelease `latest`. Its default branch is the same `cfdc301f` commit, whose build files still say 3.0.2. `grimme-lab/xtb` remains `v6.8.0`; `main`, which the `bleed` release targets, is still `de1e3af6` (25 November 2026). `tblite/tblite` remains `v0.8.0`. `pele-python/pele` remains `v0.1.2` (commit `b7081b93`, 12 October 2026). `agox/agox` remains tagged at `v3.11.1` (4 February 2026; dev tip `22d94a6f`, 5 May 2026). `ksags/GOFEE` returns HTTP 404. ASE tag `3.30.0` is unchanged (27 November 2026, commit `473e5140`). Master is `01ea99f1` (28 November 2026), past the `d5bcde87` tip recorded with that tag. `ase/optimize/basin.py` and `ase/optimize/minimahopping.py` match the tag byte for byte. In `ase/optimize/optimize.py` the `Optimizer` default logfile changes from `None` to `'-'`. `FIRE` and the other local optimisers take their subclass arguments as keywords and pass the atoms object through. The hop files do not change. The manuscript prints the ASE arms as 3.29.0 at constructor defaults. The hit counts stand. This tip does not call for a new head-to-head. Cambridge `GMIN/` is still Last-Modified 17 March 2022. The `svn.tar.bz2` archive is a daily cron snapshot, so its header date and size change each day and say nothing about GMIN development. The FACCTs news headings still begin with "ORCA goes GPU", and the numbered release heading in that list is still ORCA 6.1.1.

Cite `spackmanKlasp2026` and `yooChavis2026`.

## 2026-11-29: carbon monoxide on ten-atom platinum and platinum-germanium minima

Ugartemendia, Camara, Bergua, Jimenez-Izal, and Mercero compute CO binding on Pt\(_{10}\), Pt\(_{6}\)Ge\(_{4}\), Pt\(_{5}\)Ge\(_{5}\), and Pt\(_{4}\)Ge\(_{6}\) (ChemRxiv, doi:10.26434/chemrxiv.15012330/v2). They posted it on 23 November 2026, and Crossref created the version-2 record on 24 November 2026. They build the mixed geometries by substituting Ge for Pt in previously reported global-minimum structures. They compare the two pure platinum isomers at the same spin multiplicity. Their bonding analysis moves from predominantly delocalized multicenter bonding in pure Pt to more localized covalent bonding in PtGe. Their energy decomposition ties adsorption strength to a composition- and site-dependent balance between the frozen-fragment cluster-CO interaction and metal-cluster reorganization. Reorganization can reverse the binding-energy trend that the interaction energy alone predicts. The abstract adds that the CO binding energy depends on the adsorbed complex and on the bare-cluster reference, so it need not track the intrinsic Pt-CO interaction. Crossref created the version-1 record, doi:10.26434/chemrxiv.15012330/v1, on 17 November 2026, with the same abstract. We cite the version-2 title.

Relevance: these density-functional calculations start from published ten-atom platinum and platinum-germanium minima. The record gives no Cambridge Lennard-Jones energy, no Wales and Hodges TIP4P energy, and no hexamer hit rate. Those energies and the withdrawn hexamer hit rates stand. The manuscript prints no table of \(1\times 10^{-7}\) Eh gaps. No head-to-head on the template-free preset.

Release check on this pass, 29 November 2026: the numbered tags match the klasp note above. `crest-lab/crest` remains `v3.0.2`, master `cfdc301f` (16 June 2026). `grimme-lab/xtb` remains `v6.8.0`, and `main` is still `de1e3af6` (25 November 2026). `tblite/tblite` remains `v0.8.0`. `pele-python/pele` remains `v0.1.2`, tip `b7081b93`. `agox/agox` remains `v3.11.1`, dev tip `22d94a6f`. `ksags/GOFEE` returns HTTP 404. ASE tag `3.30.0` has not moved, and master is still `01ea99f1` (28 November 2026). Cambridge `GMIN/` still shows Last-Modified 17 March 2022. The FAccTs GmbH news page still opens with "`ORCA` goes GPU". Its numbered release heading is still `ORCA 6.1.1`.

Cite `ugartemendiaPtgeCo2026`.

## 2026-11-29 (pass 2): Molcomp, and exact certificates for six- and seven-atom Lennard-Jones clusters

Genaev, Moshchenkov, Ryzhako, Otlyotov, and Minenkov, Advanced Theory and Simulations 9(12), e70604 (online 25 November 2026; print December 2026), doi:10.1002/adts.70604, describe Molcomp, which decides whether two conformers are the same structure. A modified Hungarian matching penalises atoms that a breadth-first search on the covalent-radius graph marks as topologically inequivalent, and the Kabsch algorithm then superimposes the pair. Trained on CD25, the duplicate rule is that the root-mean-square deviation (RMSD), the maximum mapped distance, and the maximum dihedral deviation stay within \(0.5\,\mathrm{\AA}\), \(1.5\,\mathrm{\AA}\), and \(30^\circ\). The abstract reports that this rule marks 6.3 percent of the 969 conformers in TMCONF40 (40 organometallic species) as duplicates, and 14.1 percent of the 130828 conformers in `BCL::Conf` (2859 organic and organoelement species).

Relevance: Molcomp is a conformer-deduplication metric, beside `prachtIrmsd2025` and `teeuwenPrismol2026`. It generates no `CREST` ensemble and it searches no Lennard-Jones or TIP4P cluster. It reports no Cambridge energy and no hexamer hit rate. The manuscript does not score the hexamer by an RMSD cutoff. No head-to-head on the basin-hopping preset.

Li, Zenodo (deposited 26 November 2026), doi:10.5281/zenodo.24560370 (concept doi:10.5281/zenodo.24560369), archives the branch-and-bound trees for a certificate titled Exact Global Optimality and Uniqueness of Six- and Seven-Particle Lennard-Jones Clusters via Spectral Gram Relaxations. The companion repository github.com/RoamingHo/7LJ at commit `04ed3bfd2b` (26 November 2026) states the pair potential \(r^{-12} - 2r^{-6}\). Its six-atom global certificate is the exact energy \(-3267/257\), with octahedral uniqueness, and its seven-atom certificate is the \(D_{5\mathrm{h}}\) pentagonal bipyramid. An arXiv title query and a Crossref bibliographic query returned no manuscript record for that title. The same repository propagates subcluster lower bounds and strict diameter upper bounds from 8 to 150 atoms in `results/lj_bounds_8_150_v3.json` (143 rows). That file's summary improves the combined energy lower bound for sizes 8 through 37 only. At 38, 55, 75, 98, and 104 the stored feasible energies agree with the Cambridge references printed in the manuscript, at those six decimals, and the stored lower bounds lie far below those references. The rows leave the optimality of those published minima open, and they leave the hit targets unchanged. The eight-atom section records local certificates. The deposit is a certificate archive, so it calls for no search head-to-head.

ArXiv queries with `submittedDate` from 15 November 2026 through 30 November 2026, on cluster global optimisation, Lennard-Jones clusters, TIP4P and water clusters, conformer search, and the named codes, returned no further preprint absent from this file.

Release check later on 29 November 2026: the morning note's pins are unchanged. `crest-lab/crest` remains `v3.0.2` (master `cfdc301f`). `grimme-lab/xtb` remains `v6.8.0` (`main` `de1e3af6`). `tblite/tblite` remains `v0.8.0`. `pele-python/pele` remains `v0.1.2`. `agox/agox` remains `v3.11.1`. `ksags/GOFEE` returns HTTP 404. ASE tag `3.30.0` is unchanged, and no commits have touched `ase/optimize/basin.py` or `ase/optimize/minimahopping.py` since 27 November 2026. Cambridge `GMIN/` is still Last-Modified 17 March 2022. ABCluster remains 3.4. Headings on the FAccTs GmbH news page still begin with `"ORCA goes GPU"`. The numbered release heading is still `ORCA 6.1.1`.

Cite `genaevMolcomp2026` and `liLjSixSeven2026`.

## 2026-11-29 (pass 3): two annealing and water preprints

Navarro and Emmerich, arXiv:2611.30657 (submitted 23 November 2026), study simulated annealing for ground states of trapped-ion Coulomb crystals and of charges on a sphere, the Thomson problem. The arXiv abs page places the preprint in cs.CG, with cs.CC, math-ph, and physics.atom-ph. The digital object identifier (DOI) `10.48550/arXiv.2611.30657` resolves on doi.org to that abs page. The abstract says that, for identical ions in a fixed trap, a decision version with a unary ion count and a binary energy threshold lies in P/poly, and that the same membership applies on the unit sphere. In simulations of up to 100 ions, the number of distinct minima and the time to reach the best-known minimum both grow approximately exponentially. When the ions are pinned to prescribed sites, choosing which sites to occupy is NP-hard in two and three dimensions. The constructed landscapes have large barriers between nearly degenerate minima. Barrier trees resolve that structure, and simulated annealing becomes trapped above the ground state in the cube example.

Relevance: This is a complexity and landscape note on the Thomson problem and on trapped-ion crystals, beside `amoreThomson2026`, `shaoThomson2026`, `meadowsThomson2026`, and `lavrovThomsonDisk2026`. The timed runs are scored against the best-known minimum. The abstract gives no Coulomb energy below a Cambridge entry, so the gaps at 912, 1382, and 2502 charges stay as filed. The interaction is bare Coulomb repulsion. It leaves the Cambridge Lennard-Jones energies and the withdrawn hexamer hit rates unchanged. The manuscript states no simulated-annealing hit rate on this landscape. No head-to-head on the Lennard-Jones preset or on the conformer-search hexamer table. No change to `paper/jctc/manuscript.tex`.

Wu, ChemRxiv (27 November 2026), doi:10.26434/chemrxiv.15012906/v1, trains a one-bead many-body model by differentiable coarse-graining on mapped ice Ih and liquid TIP4P/Ice. doi.org resolves that DOI to the ChemRxiv landing page. The Crossref abstract says a model trained on structure and pressure reproduces the densities and radial distribution functions of both phases and predicts a melting temperature \(62.5\,\mathrm{K}\) below the reference. A further objective matches the ice and liquid chemical-potential difference at the reference melting temperature. The abstract names no cluster, no Wales and Hodges energy, and no hexamer hit rate.

Relevance: The reference surface is bulk TIP4P/Ice. The melting-point offset is a bulk coexistence error. It leaves the Cambridge Lennard-Jones energies, the Wales and Hodges TIP4P energies, and the withdrawn hexamer hit rates unchanged. No head-to-head on the TIP4P preset or on the conformer-search hexamer table.

The ArXiv queries were sorted by submission date. The Crossref queries used `from-pub-date:2026-11-01`. The topics were basin hopping, Lennard-Jones clusters, TIP4P and water clusters, conformer search, minima hopping, and machine-learned structure search. The queries added no further record on those topics beyond the two preprints above and the notes already on file.

This pass's release check is dated 29 November 2026. The numbered tags match the pass-2 note. `crest-lab/crest` remains `v3.0.2` (master `cfdc301f`, 16 June 2026). Still, `grimme-lab/crest` has no numbered 3.0 release. `grimme-lab/xtb` remains `v6.8.0` (`main` `de1e3af6`, 25 November 2026). `tblite/tblite` remains `v0.8.0`. `pele-python/pele` remains `v0.1.2` (tip `b7081b93`). `agox/agox` remains `v3.11.1` (dev tip `22d94a6f`). `ksags/GOFEE` returns HTTP 404. ASE tag `3.30.0` is still commit `473e5140` (27 November 2026). Master is still `01ea99f1` (28 November 2026). The last commits touching `ase/optimize/basin.py` and `ase/optimize/minimahopping.py` are `1d62d99c` (8 September 2026) and `5309ef14` (1 September 2026). Cambridge `GMIN/` is still Last-Modified 17 March 2022. The `svn.tar.bz2` header is the daily cron snapshot of 29 November 2026. ABCluster remains 3.4 (7 January 2026).

Cite `navarroCoulomb2026` and `wuDiffcgWater2026`.

## 2026-11-30: manuscript for the six- and seven-atom certificates

Li, arXiv:2611.37098 (submitted 27 November 2026; math.OC, with math-ph and physics.chem-ph), *"Exact Global Optimality and Uniqueness of Six- and Seven-Particle Lennard-Jones Clusters via Spectral Gram Relaxations"*. The abs page lists the author as Xinze Li. It prints the DataCite string `10.48550/arXiv.2611.37098`. A request to doi.org for that string returns a not-found page. The arXiv identifier resolves at `https://arxiv.org/abs/2611.37098`, and the title and author on that page match the record. The comment on the abs page points to `github.com/RoamingHo/7LJ` and to the branch-tree archive `doi:10.5281/zenodo.24560370`.

The abstract states two exact global-optimality theorems for the Lennard-Jones potential in three dimensions, building on the certified five-particle bound \(L_5 = -71123847/7812500\). For six particles, \(E_6^{\min} = -3267/257 > -129/10\), attained uniquely by the regular octahedron with squared edge length \((257/264)^{1/3}\), together with an enclosure of the competing \(C_{2v}\) local minimum. For seven particles, using that six-particle bound, \(E_7^{\min} \approx -16.5053841680122156\) is attained uniquely by the regular pentagonal bipyramid, with an explicit degree-10 minimal polynomial over the rationals. Propagating these constants tightens energy bounds for \(8 \le N \le 37\) and diameter bounds across 92 sizes in \(8 \le N \le 150\), with local certificates and graph reductions at eight atoms. The abstract says general-purpose spatial branch-and-bound solvers remain limited to \(N \le 6\) at floating-point tolerances.

This is the manuscript for the certificate archive filed on 29 November as `liLjSixSeven2026`. That note recorded an arXiv title query with no manuscript. The six-particle fraction \(-3267/257\) and the seven-particle pentagonal bipyramid match the repository statements already filed. The tightened energy bounds in the abstract run through 37 atoms. The Cambridge energies at 38, 55, 75, 98, and 104 remain the hit targets. The result is a certificate and calls for no search head-to-head. No change to `paper/jctc/manuscript.tex`.

Release check on 30 November 2026. `crest-lab/crest` remains `v3.0.2` (master `cfdc301f`, 16 June 2026). The `grimme-lab/crest` releases list still contains only the prerelease `latest`. `grimme-lab/xtb` remains `v6.8.0` (`main` `de1e3af6`, 25 November 2026). `tblite/tblite` remains `v0.8.0`. `pele-python/pele` remains `v0.1.2`, with no commits since 15 November 2026. GitLab `agox/agox` remains tagged at `v3.11.1` (dev tip `22d94a6f`, 5 May 2026). The GitHub path `agox/agox` returns HTTP 404, and `ksags/GOFEE` returns HTTP 404. ASE tag `3.30.0` is unchanged. PyPI `ase` is `3.30.0`, uploaded 27 November 2026. Master is `01ea99f1` (28 November 2026). `ase/optimize/basin.py` and `ase/optimize/minimahopping.py` have no commits since 15 November 2026. Cambridge `GMIN/` is still Last-Modified 17 March 2022. The daily `svn.tar.bz2` header is 30 November 2026, 122830876 bytes. ABCluster remains 3.4.

Cite `liLjSixSeven2026`.

## 2026-11-30 (pass 2): on-the-fly potentials for proton-disordered ice VII

Ku, Mo, Jadaun, Huang, and Ungur, ChemRxiv (30 November 2026), doi:10.26434/chemrxiv.15012988/v1, *"Toward crystal structure prediction with on-the-fly machine-learned potentials: proton-disordered ice VII at 30 GPa"*. The doi.org handle API resolves that DOI to `https://chemrxiv.org/doi/full/10.26434/chemrxiv.15012988/v1`. The Crossref work record, read the same day, carries the same title, the same five authors, and the date 30 November 2026.

The abstract says five potentials are trained on the fly from randomly oriented water molecules on a fixed oxygen lattice. Geometry optimisation at 30 GPa is checked with structural metrics, including the Bernal-Fowler ice rules, against MACE-MP-0b2 and TIP4P/2005f. A refit of each run's data at regularisation \(10^{-3}\) stops the low-density cell collapse seen at the default strength. On one 3072-atom cell, every potential lies 0.3 to 1.1 percent below the DFT density after 15 ps of NPT dynamics at 30 GPa. The abstract reports that the potentials stay stable across those random initialisations when the validation stays near this use.

Relevance: The oxygen lattice is held fixed and the sampled degrees of freedom are the proton orientations. The reference surfaces are MACE-MP-0b2 and TIP4P/2005f. This leaves the Cambridge Lennard-Jones energies, the Wales and Hodges TIP4P energies, and the withdrawn hexamer hit rates unchanged. The manuscript states no ice VII density. There is no head-to-head on the template-free preset or on the conformer-search hexamer table. No change to `paper/jctc/manuscript.tex`.

Release check later on 30 November 2026. The numbered tags match the morning note. `crest-lab/crest` remains `v3.0.2` (master `cfdc301f`, 16 June 2026). `grimme-lab/crest` still has no numbered 3.0 release. `grimme-lab/xtb` remains `v6.8.0`, and the bleed feed is still the 25 November 2026 update. `tblite/tblite` remains `v0.8.0`. `pele-python/pele` remains `v0.1.2`. GitLab `agox/agox` remains tagged at `v3.11.1`. `ksags/GOFEE` returns HTTP 404. ASE tag `3.30.0` is unchanged. Master moved on 30 November 2026 to `8308b408`, removing the `NeighborList` methods `nneighbors` and `npbcneighbors` from `ase/neighborlist.py`. `ase/optimize/basin.py` and `ase/optimize/minimahopping.py` have no commits since 16 November 2026. PyPI `ase` remains `3.30.0`. Cambridge `GMIN/` is still Last-Modified 17 March 2022. ABCluster remains 3.4. The FAccTs news headings still begin with "ORCA goes GPU" (16 November 2026). The numbered release heading is still ORCA 6.1.1.

Cite `kuIceVii2026`.

## 2026-12-01: minima hopping on catalytic interfaces, and a conformer-free force field

Lu, Xiong, Li, Pan, Yao, and Wang, npj Computational Materials (1 December 2026), doi:10.1038/s41524-026-02393-3, *"Coupled minima hopping and Monte Carlo active learning for catalytic potential energy surfaces"*. A request to doi.org redirects to `https://www.nature.com/articles/s41524-026-02393-3`. The Crossref record, read the same day, has the same title, the same six authors, and the date 1 December 2026. It has no volume, issue, or pages. The landing page marks the article as an accelerated article preview, and its abstract matches the text below.

The abstract says coverage-dependent adsorbate interactions make rugged landscapes that hinder machine-learning potentials for catalytic interfaces. The method couples minima hopping with basin-confined Monte Carlo sampling through bidirectional state feedback. A geometry-aware dual-channel sampler starts the workflow without manual adsorbate placement. Minima hopping explores between basins. Local stochastic walks enrich configurations inside a basin and supply displaced seeds and adaptive temperatures for later escapes. On the Fe-N-H interface the coupled scheme finds more basins, covers a broader descriptor space, and improves out-of-distribution generalization of the training data. The final potential reproduces DFT energies and forces and captures coverage-dependent adsorption trends and representative reaction-path energetics. The same workflow and sampling parameters, after system-specific retraining, give comparable accuracy for Pd-based hydrogen peroxide synthesis and for acetylene semi-hydrogenation.

Relevance: The search generates training data for catalytic interfaces. It gives no Cambridge Lennard-Jones energy, no Wales and Hodges TIP4P energy, and no hexamer hit rate. Those energies and the withdrawn hexamer hit rates are unchanged. The manuscript prints ASE minima hopping on the Lennard-Jones sizes. This paper does not report that count. It calls for no head-to-head on the Lennard-Jones preset or on the CREST hexamer table. A comparison, if one is run, is the Fe-N-H interface on the surface they train. No change to `paper/jctc/manuscript.tex`.

Godin, ChemRxiv (30 November 2026), doi:10.26434/chemrxiv.15012993/v1, *"A Machine-Learned Force Field Without a Conformer: Distilling MACE-OFF Features into a 2D Graph Network for Energetic Materials"*. A request to doi.org redirects to `https://chemrxiv.org/doi/full/10.26434/chemrxiv.15012993/v1`. The Crossref record, read the same day, carries the same title, the author Guillaume Godin, the date 30 November 2026, and an abstract. The abstract says the per-atom features of MACE-OFF need a 3D conformer. On impact sensitivity, changing only the RDKit version that builds that conformer moves the downstream error by as much as the gap between the distilled student and the teacher. The force field that refines the conformer has no parameters for hypervalent sulfur or iodine. The student model reads only the molecular graph.

Relevance: This preprint drops the 3D conformer from an energetic-materials property model. It searches no Lennard-Jones cluster and no water cluster, and it runs no CREST ensemble. It gives no Cambridge energy and no hexamer hit rate. The RDKit-version sentence is about impact-sensitivity error, not about the GFN2-xTB hexamer. No head-to-head on the basin-hopping preset or on the CREST hexamer table. No change to `paper/jctc/manuscript.tex`.

Release check on 1 December 2026. The numbered tags of the named codes match the 30 November note. `crest-lab/crest` remains `v3.0.2` (master `cfdc301f`, 16 June 2026). `grimme-lab/crest` has no numbered 3.0 release. `grimme-lab/xtb` remains `v6.8.0`, and `main` is still `de1e3af6` (25 November 2026). `tblite/tblite` remains `v0.8.0`. `pele-python/pele` remains `v0.1.2` (tip `b7081b93`). GitLab `agox/agox` remains tagged at `v3.11.1` (dev tip `22d94a6f`, 5 May 2026). The GitHub paths `agox/agox`, `au-agox/agox`, and `ksags/GOFEE` return HTTP 404. ASE tag `3.30.0` is still commit `473e5140` (27 November 2026). Master is still `8308b408` (30 November 2026). The last commit on `ase/optimize/basin.py` is `1d62d99c` (8 September 2026), and the last commit on `ase/optimize/minimahopping.py` is `5309ef14` (1 September 2026). PyPI `ase` is `3.30.0`, `agox` is `3.11.1`, and `pele` is `0.1.2`. Cambridge `GMIN/` is still Last-Modified 17 March 2022. The `svn.tar.bz2` header is the daily snapshot of 30 November 2026. ABCluster remains 3.4. The FAccTs news headings begin with "ORCA goes GPU" (16 November 2026). The numbered release heading is still ORCA 6.1.1. GitHub repository search for `GOFEE global optimization`, for `GMIN basin hopping Wales`, and for `GOAT ORCA global optimization` returned no hits. A search for `GMIN OPTIM PATHSAMPLE` returned `nicy-nicy/peptide-energy-landscape-exploration`, a peptide tutorial that calls GMIN, OPTIM, and PATHSAMPLE, last updated 17 September 2026. It is not a GMIN source release.

`rdkit/rdkit` numbered release `Release_2026_09_3` was published 26 November 2026. The 25 November note names `Release_2026_09_2`. Relative to that tag, the 2026.09.3 notes allow chiral volume constraints in the conformer generator, speed up distance geometry embedding, and fix conformer generation at highly strained chiral centers. `EnumerateStereoisomers` with `tryEmbedding` set uses distance geometry. Embedding defaults are resolved before the conformer workers start. The notes also fix thread safety of the embedding random number generator and of conformer tracking. The pure Python stereoisomer enumerator is deprecated. The C++ replacement uses a different random seed and a different default maximum isomer count. The default-branch tip on 30 November 2026, `b7bd112c`, is a neighbor-aware 2D atom ordering and is not a further numbered release. Zenodo archives the tag as `10.5281/zenodo.24569577`. The manuscript names no RDKit version, so the note adds no bibliographic entry. This release leaves the CREST 3.0.2 hexamer table unchanged and calls for no new head-to-head.

Cite `luMinimaHopping2026` and `godinNoConformer2026`.

## 2026-12-01 (pass 2): post-valence CCSD(T) on water hexamer and icosamer isomers

Shepelenko, Santra, Semidalas, and Martin, arXiv:2611.41037 (submitted 30 November 2026; physics.chem-ph), *"Water clusters beyond valence CCSD(T): Isomers of (H2O)6 and (H2O)20 with special reference to BSSE"*. The arXiv abs page at `https://arxiv.org/abs/2611.41037` carries that title and those four authors. Crossref returns HTTP 404 for `10.48550/arXiv.2611.41037`, and the doi.org handle API returns HTTP 404 for the same string.

The abstract evaluates contributions past valence CCSD(T) for eight isomers of (H2O)6 and four Wales-Hodges isomers of (H2O)20. Basis set superposition error is treated by the Valiron-Mayer approach. Higher-order connected triples, T3 minus (T), lower the icosamer dissociation energies by about 0.4 kcal/mol, and connected quadruples raise them by about 0.8 kcal/mol. Quadruples favor compact isomers. The higher-order triples stay nearly constant across isomers. Scalar relativity lowers (H2O)20 binding by about 0.4 kcal/mol. The diagonal Born-Oppenheimer correction raises it by about 0.6 kcal/mol. Core-valence correlation is the largest term, 1.3 to 1.4 kcal/mol, and it favors more open structures. (Q) scales with the hydrogen-bond count and favors compact structures. With the basis-set superposition error removed, two-body terms supply more than 95 percent of the shift past valence CCSD(T).

The article states that connected quadruples keep the ordering of the four (H2O)20 isomers. On (H2O)6 the same term favors the prism over the chair. The eight (H2O)6 isomers and the lowest (H2O)8 isomer come from BEGDB and are used as is. The four (H2O)20 isomers are the published WATER27 structures, taken unaltered. The cubic (H2O)8 conformer is an added check that the post-CCSD(T) trends seen for the hexamer prism hold at a larger size.

Relevance: These are single-point corrections on published isomer sets. The manuscript scores TIP4P runs against the Wales-Hodges energies and scores the hexamer on GFN2-xTB. The Cambridge Lennard-Jones energies, the Wales-Hodges TIP4P energies, and the withdrawn hexamer hit rates stay as printed. The TIP4P geometries remain the TIP4P minima. The coupled-cluster surface is a separate surface from those two. This preprint calls for no head-to-head on the basin-hopping preset or on the CREST hexamer table. The manuscript text stays as written.

Cite `shepelenkoWaterClusters2026`.
