# Clustering in zero-temperature Glauber dynamics on the square lattice

Peiwei Wu and Qian Peng

December 28, 2026 · Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Expanded manuscript](main.tex) · [First-release PDF](main.pdf) · [Finite checks](verify.py) · [Citation](CITATION.cff)

## Versions

The [first release](https://doi.org/10.5281/zenodo.25704274), v1.0.0 of December 28, 2026, proves qualitative clustering for all Bernoulli densities with fair ties. The version and date fields in the citation and repository metadata identify that release. The [concept DOI](https://doi.org/10.5281/zenodo.25704273) groups releases.

**The included PDF is the first release.** The expanded source of December 30, 2026 adds quantitative estimates, dependent initial laws, a wider range of tie rules and examples with arbitrarily slow convergence. The new results and the updated finite checks are in the source files. The manuscript retains its first-release date.

## Result

Start the nearest-neighbour process on $\mathbb Z^2$ from independent spins of plus density $p$. At each rate-one ring the spin takes the majority of its four neighbours, with a fresh fair sign in a tie. Write $e_p(t)$ for the expected number of cuts from the origin in the two positive coordinate directions. The expanded Theorem 1 gives constants $C,\kappa>0$ such that

$$
\sup_{0\le p\le1} e_p(t)\le C(\log t)^{-\kappa}\qquad(t\ge2).
$$

Every fixed finite window is monochromatic with probability tending to one, without time averaging. This proves the conjecture in [Camia, De Santis and Newman, Remark 5.1, equations (25)–(26)](https://arxiv.org/pdf/math/0103050#page=12) for the symmetric start and extends it to every product density.

At $p=1/2$ the spin law converges weakly to the equal mixture of the two constant configurations. Corollary 2 also recovers the [Nanda–Newman–Stein theorem](https://doi.org/10.1090/trans2/198/13) that almost surely every site flips infinitely often. For general biased input the theorem leaves the limiting mixture weight and [strict-majority fixation](https://doi.org/10.1007/s00440-009-0259-x) undecided.

More generally, clustering holds for translation-invariant, translation-ergodic, quarter-turn invariant, positively associated initial laws independent of the dynamics. A tie may flip either current sign with the same fixed probability $\gamma\in(0,1]$. Polynomial decay of the spatially averaged initial covariance gives a logarithmic rate, in particular for finite-range dependence and for a quench from the critical zero-field Ising law on the square lattice. Without a quantitative hypothesis, a single law of any prescribed nontrivial density can have arbitrarily slow decay simultaneously for all these tie rules.

## Guide to the proof

- Sections 2–3 choose a deterministic time at which a weighted cut density concentrates in a growing box and the imbalance across tie moves is small relative to the density.
- Sections 4–6 count possible gaps opened at four-way junctions, compare rooted paths under adjacent exchanges and use two positions at a time to control deviations from a chord.
- Section 7 combines positive association, quarter-turn symmetry and planar intersection to force a relative drop in the cut density. Iteration yields the rate.
- Section 8 treats limiting laws, individual trajectories and examples. Section 9 gives consequences for labelled cuts and the median process. Section 10 explains the checks and a family showing the order of the exchange bound.

## Reproduction

Check the distributed files before rebuilding. Run the verifier with assertions enabled.

~~~sh
shasum -a 256 -c SHA256SUMS.txt
OMP_NUM_THREADS=1 python3 -B verify.py
~~~

The manifest covers both manuscript files, the verifier, this README, the citation file and the Zenodo metadata. The verifier uses Python 3.8 or later and only the standard library. It generates the data internally. The optional flag `--verbose` prints auxiliary tables.

| Side | Path cutoff | Spin states | Retained roots | Reversible turns | Strict turns | New junctions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 5 | 512 | 3,312 | 2,304 | 5,040 | 576 |
| 4 | 6 | 65,536 | 438,272 | 303,616 | 829,440 | 216,064 |

The last three columns count positions on retained paths. The small tori include winding loops. Further checks cover gap recovery on large tori, stripe weights, all 21,840 direction words of lengths two through seven, entropy and drift inequalities, update rules, association and threshold couplings. The mathematical proof is analytic and independent of these tests. Only the critical Ising example uses the [critical magnetization estimate](https://arxiv.org/pdf/1202.2838v3#page=6) of Chelkak, Hongler and Izyurov.

To typeset the expanded manuscript in a separate directory, copy `main.tex` there and run pdfLaTeX twice. The source includes both figures and the bibliography. It uses the AMS packages, Latin Modern, microtype, geometry, booktabs, TikZ and hyperref.
