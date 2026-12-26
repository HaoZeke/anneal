# Landscape embeddings for minima books

This note surveys methods that place the minima of a global-optimization run on a plane. It picks one for `anneal landfold` and records why. The benchmark numbers at the end come from the airspeed velocity (asv) suite of the anneal_repro workflow.

## The object to map

A minima book is the list of distinct local minima that a search found. Each entry has an energy and 3N coordinates. anneal reads `.min` dumps, one minimum per line, and multi-frame `.xyz` files.

Each minimum becomes one row of a packing-identity descriptor. The descriptor comes from the Descriptor Embedding and Clustering for Atomistic-environment Framework (DECAF). A row gives the fraction of the atoms of a minimum in each packing class of one shared codebook. The codebook is built from anneal's own smooth overlap of atomic positions (SOAP) power spectrum. The rows are histograms over its classes. Two minima are compared by the L1 distance of their rows. That distance is not Euclidean, and many minima share a row exactly.

The map has to do three things for a figure of an energy landscape.

1.  Keep funnels and structural families apart. The 38-atom Lennard-Jones (LJ38) cluster has a face-centred cubic (fcc) funnel and an icosahedral funnel [doye1999b](#doye1999b). LJ75 and LJ98 have decahedral and tetrahedral global minima far from the icosahedral bulk [doye1999a](#doye1999a) [leary1999](#leary1999).
2.  Keep near neighbours together inside a funnel, so that color by energy shows a gradient and not noise.
3.  Accept minima found later without moving the old ones. A book grows as the search runs, and a figure series should not reshuffle.

This use sets three practical requirements. The method must work from a distance alone, with no Euclidean frame. A seed must fix the map bit for bit, at any thread count. A book of ten thousand minima must fold in seconds, so the cost has to grow like n m for m landmarks, not like n squared.

The method behind the maps in the previous paper figures was scikit-learn metric multidimensional scaling (MDS). It ran on a switched L1 matrix, 1 - 1/(1 + (d/sigma)^2) with sigma the median distance. This note calls that the Ceriotti kernel pipeline, after the sigmoid of sketch-map. It is dense in n and has no out-of-sample step.

## Methods

The sections below cover one family of methods each, from classical MDS to disconnectivity graphs.

### Classical and metric MDS

Classical MDS double-centres the squared distances and keeps the top two eigenvectors [torgerson1952](#torgerson1952). It is deterministic up to sign and costs one dense eigensolve. Metric and non-metric MDS minimise a stress instead [kruskal1964](#kruskal1964). The usual solver for that stress is scaling by majorizing a complicated function (SMACOF) [borg2005](#borg2005).

All three weight every pair alike. Distances between funnels are large and uninformative beyond "far", yet they dominate the stress. The map then spends its area on the gaps and crushes each funnel. Classical MDS is still the best start for any later optimization, as it is unique and cheap on a few hundred landmarks.

### Landmark MDS and Nystrom extensions

Landmark MDS embeds m landmarks by classical MDS and places every other point by a linear triangulation from its landmark distances [desilva2003](#desilva2003). Platt showed that it is a Nystrom method [platt2005](#platt2005). Bengio and co-workers gave the matching out-of-sample formula for the spectral family [bengio2004](#bengio2004). Its cost is O(n m). It weights every pair the same, as classical MDS does.

### Isomap, kernel principal component analysis and Laplacian eigenmaps

Isomap runs classical MDS on graph geodesics over a k-nearest-neighbour graph [tenenbaum2000](#tenenbaum2000). Kernel principal component analysis diagonalises a kernel matrix [scholkopf1998](#scholkopf1998). Laplacian eigenmaps use the graph Laplacian [belkin2003](#belkin2003).

A minima book is not a sampled manifold. It is a set of clusters, often disconnected at small k. Isomap then fails on disconnected graphs or joins funnels through one short edge. Duplicate DECAF rows make the neighbour graph degenerate.

### t-SNE

t-distributed stochastic neighbour embedding (t-SNE) matches neighbour probabilities with a heavy-tailed kernel on the plane [vandermaaten2008](#vandermaaten2008). Barnes-Hut [vandermaaten2014](#vandermaaten2014) and fast Fourier transform (FFT) interpolation [linderman2019](#linderman2019) bring its cost near O(n log n). openTSNE implements both and can add points to a fixed map [policar2024](#policar2024).

t-SNE keeps the neighbour structure best: it has the highest T on every book in the benchmark below. It does not keep the distance between clusters, so the gap between two funnels on the plot means nothing. Its results depend on initialisation and perplexity [kobak2019](#kobak2019).

### UMAP

Uniform manifold approximation and projection (UMAP) builds a fuzzy neighbour graph and lays it out with attraction and repulsion [mcinnes2018a](#mcinnes2018a) [mcinnes2018b](#mcinnes2018b). It is fast and keeps more of the global layout than t-SNE. Its layout step is stochastic, and a seed fixes it only in single-threaded mode. As with t-SNE, its between-cluster distances carry little meaning.

### PHATE

Potential of heat-diffusion for affinity-based trajectory embedding (PHATE) diffuses on a neighbour graph and embeds potential distances by MDS [moon2019](#moon2019). It is built for continuous trajectories, such as cells along a lineage. On a book of separate funnels its diffusion has little to follow. With a precomputed distance, as here, its cost is dense.

### Sketch-map

Sketch-map passes both the high-dimensional distance D and the map distance d through sigmoids, s_D and s_d, and minimises the weighted squared difference [ceriotti2011](#ceriotti2011). Pairs much closer than sigma all read as zero, and pairs much farther apart all read as one. Only the middle range shapes the map.

For an energy landscape this is the right bias. Small differences between near-identical minima fall below sigma and are ignored. The gap between funnels saturates, so funnels separate without consuming the plot. The original method uses farthest-point landmarks, iterative metric MDS as a start, a global grid search per point, and a per-point fit for out-of-sample placement [ceriotti2013](#ceriotti2013). Tribello and co-workers later used it to bias simulations in sketch-map coordinates [tribello2012](#tribello2012).

Sketch-map and its variants are the common choice for structure maps in materials chemistry [de2016](#de2016) [cheng2020](#cheng2020). The usual descriptor for these maps is SOAP [bartok2013](#bartok2013), and DECAF rows are built on SOAP too. The reference sketch-map code [sketchmapcode](#sketchmapcode) is serial C++ and uses conjugate gradients.

### Embeddings built for structure search

Stochastic hyperspace embedding and projection (SHEAP) embeds the results of ab initio random structure searching (AIRSS) with a t-SNE or UMAP cost and hard-sphere repulsion between points [shires2021](#shires2021). It shares the problems of those costs for funnel distances. EncoderMap trains an autoencoder with a sketch-map loss [lemke2019](#lemke2019). Its network adds training cost and run-to-run variance for no gain on books of this size.

### Disconnectivity graphs and metric layouts

Disconnectivity graphs plot minima by energy and join them where the lowest connecting saddle allows [becker1997](#becker1997) [wales1998](#wales1998) [wales2003](#wales2003). Free energy disconnectivity graphs extend them [krivov2002](#krivov2002). Metric disconnectivity graphs place each minimum horizontally by an order parameter [smeeton2014](#smeeton2014).

All of these need the saddle network. A minima book from basin hopping [wales1997](#wales1997) has no saddles. A layout that uses saddles is the right next step once anneal records them. Such a layout cannot be built from a book alone.

## Comparison

The table below sums up the methods above.

| Method | funnels apart | local order | out-of-sample | deterministic | cost |
|----|----|----|----|----|----|
| classical MDS | crushed | weak | Nystrom | yes | n^2 |
| landmark MDS | crushed | weak | yes | yes | n m |
| Isomap | graph cuts | good | Nystrom | yes | n^2 |
| t-SNE, openTSNE | gaps arbitrary | best | openTSNE only | seeded | n log n |
| UMAP | gaps arbitrary | good | approximate | single thread | n log n |
| PHATE | weak | fair | limited | seeded | n^2 |
| sketch-map | yes | good | per-point fit | yes | n m |
| disconnectivity graph | yes | none | needs saddles | yes | needs saddles |

## Choice

Landmark sketch-map is the best fit for minima books. The sigmoid gives the two scales a landscape figure needs. Landmarks bring the cost to O(n m). The per-point fit places new minima without moving the old ones. Every step can run deterministically in parallel.

`anneal landfold` implements it as follows.

1.  Farthest-point landmarks [gonzalez1985](#gonzalez1985) from a seeded first index. Each landmark is weighted by its Voronoi population to the power 0.5.
2.  Classical MDS on the landmark distances. A block subspace iteration with Rayleigh-Ritz gives lambda1 and lambda2 of the double-centred Gram matrix.
3.  The mixed stress of the reference code over landmark pairs. Stages step the weight of the raw distance term from 1 to 0. Each stage with a sigmoid term sweeps every landmark over a 21 by 21 grid. The limited-memory Broyden-Fletcher-Goldfarb-Shanno (L-BFGS) method then relaxes all of them.
4.  Each other minimum is placed by L-BFGS on its own stress against the fixed landmarks. It starts from the best of its nearest landmarks and their weighted centroid.

Defaults are 400 landmarks, sigma half the median landmark distance, and switch exponents (2, 4) on both sides. These defaults were chosen on the LJ books below, so they may favor those books. Parallel loops write disjoint slots and reduce in index order. A seed therefore fixes the map at any thread count.

For a map of collective variables in a Euclidean frame, anneal already had `methods::sketchmap::SketchMap2d`. `landfold` is the book pipeline: L1 on DECAF rows, the mixed stress, the grid and the weights. It also has a stable command-line interface (CLI) and Python application programming interface (API).

## Benchmark

The paper data was not reachable, so the books do not come from it. Instead, the anneal example `landfold_lj_book` wrote LJ38, LJ75 and LJ98 books of 2000 distinct minima each. Every method maps the same set of DECAF rows with the L1 distance.

Trustworthiness T and continuity C are those of Venna and Kaski at ten neighbours [venna2001](#venna2001) [venna2006](#venna2006). The Kruskal column is stress-1 on the raw distances. The sketch-map column is the mean squared switch residual over all pairs, with the landfold switch. Both are taken at the best map scale. Runtimes are the median wall time of three runs. Each timing starts from the descriptor rows and includes any distance matrix the method needs.

Settings and the run are `scripts/landfold_survey.py`, with seed 0 throughout. The versions measured here are scikit-learn 1.9.1, openTSNE 1.0.4, umap-learn 0.6.0 and PHATE 2.0.0. MDS starts from a random layout with one initialisation, Isomap uses ten neighbours, and t-SNE uses perplexity 30.

The methods also differ in thread use. landfold, openTSNE and PHATE are given all eight cores. UMAP runs on one thread, because a fixed seed forces it. The scikit-learn methods keep their default threading. They thread only inside Basic Linear Algebra Subprograms (BLAS) and OpenMP kernels. anneal_landfold_serial is the same fold on one thread. Its runtime is measured separately. The map columns on that row are the eight-thread map. anneal_landfold_book times the whole path from the book file: reading, DECAF rows and the fold.

The reference row is lab-cosmo/sketchmap at c2871db187f4a60377e7727af781da6c6c3426cb. It uses the landfold landmarks, sigma and switch exponents 2, 4. Landmark weights are Euclidean Voronoi populations to power 1, normalized, as `dimlandmark -w` writes them. The fit follows the stages in `utils/sketch-map.sh`, and other points are placed with `dimproj`. `scripts/landfold_survey.py` writes `data/landfold_survey.csv` and can rewrite the table on this page. The numbers are not copied here. The `umap_learn` column is the umap-learn version of the run.

## References

- <span id="ceriotti2011"></span>M. Ceriotti, G. A. Tribello, M. Parrinello. Simplifying the representation of complex free-energy landscapes using sketch-map. Proc. Natl. Acad. Sci. U.S.A. 108, 13023 (2011). <doi:10.1073/pnas.1108486108>
- <span id="ceriotti2013"></span>M. Ceriotti, G. A. Tribello, M. Parrinello. Demonstrating the transferability and the descriptive power of sketch-map. J. Chem. Theory Comput. 9, 1521 (2013). <doi:10.1021/ct3010563>
- <span id="tribello2012"></span>G. A. Tribello, M. Ceriotti, M. Parrinello. Using sketch-map coordinates to analyze and bias molecular dynamics simulations. Proc. Natl. Acad. Sci. U.S.A. 109, 5196 (2012). <doi:10.1073/pnas.1201152109>
- <span id="sketchmapcode"></span>lab-cosmo/sketchmap, reference implementation, <https://github.com/lab-cosmo/sketchmap>, commit c2871db.
- <span id="torgerson1952"></span>W. S. Torgerson. Multidimensional scaling: I. Theory and method. Psychometrika 17, 401 (1952). <doi:10.1007/BF02288916>
- <span id="kruskal1964"></span>J. B. Kruskal. Multidimensional scaling by optimizing goodness of fit to a nonmetric hypothesis. Psychometrika 29, 1 (1964). <doi:10.1007/BF02289565>
- <span id="borg2005"></span>I. Borg, P. J. F. Groenen. Modern Multidimensional Scaling, 2nd ed. Springer (2005). <doi:10.1007/0-387-28981-X>
- <span id="desilva2003"></span>V. de Silva, J. B. Tenenbaum. Global versus local methods in nonlinear dimensionality reduction. Advances in Neural Information Processing Systems 15 (2003). No digital object identifier (DOI).
- <span id="platt2005"></span>J. C. Platt. FastMap, MetricMap, and Landmark MDS are all Nystrom algorithms. Proceedings of the Tenth International Workshop on Artificial Intelligence and Statistics (AISTATS 2005), Proceedings of Machine Learning Research R5. No DOI.
- <span id="bengio2004"></span>Y. Bengio, J.-F. Paiement, P. Vincent, O. Delalleau, N. Le Roux, M. Ouimet. Out-of-sample extensions for LLE \[locally linear embedding\], Isomap, MDS, Eigenmaps, and spectral clustering. Advances in Neural Information Processing Systems 16 (2004). No DOI.
- <span id="tenenbaum2000"></span>J. B. Tenenbaum, V. de Silva, J. C. Langford. A global geometric framework for nonlinear dimensionality reduction. Science 290, 2319 (2000). <doi:10.1126/science.290.5500.2319>
- <span id="scholkopf1998"></span>B. Scholkopf, A. Smola, K.-R. Muller. Nonlinear component analysis as a kernel eigenvalue problem. Neural Comput. 10, 1299 (1998). <doi:10.1162/089976698300017467>
- <span id="belkin2003"></span>M. Belkin, P. Niyogi. Laplacian eigenmaps for dimensionality reduction and data representation. Neural Comput. 15, 1373 (2003). <doi:10.1162/089976603321780317>
- <span id="vandermaaten2008"></span>L. van der Maaten, G. Hinton. Visualizing data using t-SNE. J. Mach. Learn. Res. 9, 2579 (2008). No DOI.
- <span id="vandermaaten2014"></span>L. van der Maaten. Accelerating t-SNE using tree-based algorithms. J. Mach. Learn. Res. 15, 3221 (2014). No DOI.
- <span id="linderman2019"></span>G. C. Linderman, M. Rachh, J. G. Hoskins, S. Steinerberger, Y. Kluger. Fast interpolation-based t-SNE for improved visualization of single-cell RNA-seq data. Nat. Methods 16, 243 (2019). <doi:10.1038/s41592-018-0308-4>
- <span id="policar2024"></span>P. G. Policar, M. Strazar, B. Zupan. openTSNE: a modular Python library for t-SNE dimensionality reduction and embedding. J. Stat. Softw. 109(3) (2024). <doi:10.18637/jss.v109.i03>
- <span id="kobak2019"></span>D. Kobak, P. Berens. The art of using t-SNE for single-cell transcriptomics. Nat. Commun. 10, 5416 (2019). <doi:10.1038/s41467-019-13056-x>
- <span id="mcinnes2018a"></span>L. McInnes, J. Healy, J. Melville. UMAP: uniform manifold approximation and projection for dimension reduction. arXiv:1802.03426 (2018). <doi:10.48550/arXiv.1802.03426>
- <span id="mcinnes2018b"></span>L. McInnes, J. Healy, N. Saul, L. Grossberger. UMAP: uniform manifold approximation and projection. J. Open Source Softw. 3, 861 (2018). <doi:10.21105/joss.00861>
- <span id="moon2019"></span>K. R. Moon et al. Visualizing structure and transitions in high-dimensional biological data. Nat. Biotechnol. 37, 1482 (2019). <doi:10.1038/s41587-019-0336-3>
- <span id="de2016"></span>S. De, A. P. Bartok, G. Csanyi, M. Ceriotti. Comparing molecules and solids across structural and alchemical space. Phys. Chem. Chem. Phys. 18, 13754 (2016). <doi:10.1039/C6CP00415F>
- <span id="cheng2020"></span>B. Cheng et al. Mapping materials and molecules. Acc. Chem. Res. 53, 1981 (2020). <doi:10.1021/acs.accounts.0c00403>
- <span id="bartok2013"></span>A. P. Bartok, R. Kondor, G. Csanyi. On representing chemical environments. Phys. Rev. B 87, 184115 (2013). <doi:10.1103/PhysRevB.87.184115>
- <span id="shires2021"></span>B. W. B. Shires, C. J. Pickard. Visualizing energy landscapes through manifold learning. Phys. Rev. X 11, 041026 (2021). <doi:10.1103/PhysRevX.11.041026>
- <span id="lemke2019"></span>T. Lemke, C. Peter. EncoderMap: dimensionality reduction and generation of molecule conformations. J. Chem. Theory Comput. 15, 1209 (2019). <doi:10.1021/acs.jctc.8b00975>
- <span id="becker1997"></span>O. M. Becker, M. Karplus. The topology of multidimensional potential energy surfaces: theory and application to peptide structure and kinetics. J. Chem. Phys. 106, 1495 (1997). <doi:10.1063/1.473299>
- <span id="wales1998"></span>D. J. Wales, M. A. Miller, T. R. Walsh. Archetypal energy landscapes. Nature 394, 758 (1998). <doi:10.1038/29487>
- <span id="wales2003"></span>D. J. Wales. Energy Landscapes. Cambridge University Press (2003). <doi:10.1017/CBO9780511721724>
- <span id="krivov2002"></span>S. V. Krivov, M. Karplus. Free energy disconnectivity graphs: application to peptide models. J. Chem. Phys. 117, 10894 (2002). <doi:10.1063/1.1517606>
- <span id="smeeton2014"></span>L. C. Smeeton, M. T. Oakley, R. L. Johnston. Visualizing energy landscapes with metric disconnectivity graphs. J. Comput. Chem. 35, 1481 (2014). <doi:10.1002/jcc.23643>
- <span id="wales1997"></span>D. J. Wales, J. P. K. Doye. Global optimization by basin-hopping and the lowest energy structures of Lennard-Jones clusters containing up to 110 atoms. J. Phys. Chem. A 101, 5111 (1997). <doi:10.1021/jp970984n>
- <span id="doye1999a"></span>J. P. K. Doye, M. A. Miller, D. J. Wales. Evolution of the potential energy surface with size for Lennard-Jones clusters. J. Chem. Phys. 111, 8417 (1999). <doi:10.1063/1.480217>
- <span id="doye1999b"></span>J. P. K. Doye, M. A. Miller, D. J. Wales. The double-funnel energy landscape of the 38-atom Lennard-Jones cluster. J. Chem. Phys. 110, 6896 (1999). <doi:10.1063/1.478595>
- <span id="leary1999"></span>R. H. Leary, J. P. K. Doye. Tetrahedral global minimum for the 98-atom Lennard-Jones cluster. Phys. Rev. E 60, R6320 (1999). <doi:10.1103/PhysRevE.60.R6320>
- <span id="gonzalez1985"></span>T. F. Gonzalez. Clustering to minimize the maximum intercluster distance. Theor. Comput. Sci. 38, 293 (1985). <doi:10.1016/0304-3975(85)90224-5>
- <span id="venna2001"></span>J. Venna, S. Kaski. Neighborhood preservation in nonlinear projection methods: an experimental study. International Conference on Artificial Neural Networks (ICANN 2001), Lecture Notes in Computer Science 2130, 485 (2001). <doi:10.1007/3-540-44668-0_68>
- <span id="venna2006"></span>J. Venna, S. Kaski. Local multidimensional scaling. Neural Netw. 19, 889 (2006). <doi:10.1016/j.neunet.2006.05.014>
