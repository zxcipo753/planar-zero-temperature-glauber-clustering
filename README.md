# Clustering in zero-temperature Glauber dynamics on the square lattice

[Peiwei Wu](https://orcid.org/0009-0008-3096-1669) and [Qian Peng](https://orcid.org/0009-0009-2486-2485)  
December 28, 2026 · Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Read the preprint](main.pdf) · [LaTeX source](main.tex) · [Finite checks](verify.py) · [Citation](CITATION.cff)

## Result

Start the nearest-neighbour process on $\mathbb Z^2$ from independent spins of plus density $p$. Each rate-one update takes the majority of the four neighbours and uses a fresh fair sign in a tie. For every $p\in[0,1]$, Theorem 1 proves the ordinary limit

$$
e(t)=\sum_{i=1}^{2}\mathbb P_p\bigl(\sigma_t(0)\ne \sigma_t(e_i)\bigr)\longrightarrow 0
\qquad (t\to\infty).
$$

Every fixed finite window is therefore monochromatic with probability tending to one, without time averaging. This proves the conjecture in [Camia, De Santis and Newman, Remark 5.1, equations (25)–(26)](https://arxiv.org/pdf/math/0103050#page=12) for the symmetric start and extends it to every product density.

At $p=1/2$ the spin law converges weakly to the equal mixture of the two constant configurations. Corollary 2 also recovers the [Nanda–Newman–Stein theorem](https://doi.org/10.1090/trans2/198/13) that almost surely every site flips infinitely often. The probability of a flip at the origin in any fixed-length interval starting at time $t$ nevertheless tends to zero.

For general biased input, uniqueness of the limiting mixture weight remains open. It is equivalent to convergence of the one-site plus probability. [Morris's strict-majority fixation conjecture](https://doi.org/10.1007/s00440-009-0259-x) and clustering at all densities in dimensions $d\ge3$ also remain open.

## Guide to the proof

- Sections 2–3 select deterministic times at which the cut density in a growing box concentrates around its mean and the mass imbalance across tie moves is small.
- Sections 4–6 bound the density of four-way junctions and compare rooted paths under adjacent exchanges. Proposition 8 counts the exceptional moves. Comparing two positions at a time yields long, nearly straight paths.
- Section 7 uses paths of both signs along a central interface, positive association and a quarter-turn to contradict positive limiting cut density.
- Sections 8–9 give the limiting laws, the trajectory argument and consequences for labelled cuts and the median process. Section 10 explains the finite checks.

## Reproduction

From the directory containing this README, run the following commands. The figures and bibliography are included in the LaTeX source. A TeX Live installation with the AMS packages, Latin Modern, microtype, geometry, booktabs, TikZ and hyperref suffices.

~~~sh
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
python3 verify.py
~~~

The verifier uses Python 3.8 or later and only the standard library. It generates all test data internally, uses no random sampling and requires enabled assertions. The optional `--verbose` flag prints the auxiliary numerical tables. A successful run exits with status zero and ends with the following line.

~~~text
PASS. All finite checks completed. The limiting arguments are analytic.
~~~

The exhaustive torus counts distinguish directed roots from adjacent positions on those roots.

| Side | Path cutoff | Spin states | Retained roots | Reversible turns | Strict turns | New junctions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 5 | 512 | 3,312 | 2,304 | 5,040 | 576 |
| 4 | 6 | 65,536 | 438,272 | 303,616 | 829,440 | 216,064 |

The small tori include winding loops. The verifier separately checks three configurations of side 120 with cutoff 10, a weighted stripe law of side 900, all 21,840 direction words of lengths two through seven, cap recovery, entropy and drift inequalities, and finite association examples. It also runs auxiliary tests of energy transport, update histories and threshold couplings. These computations check finite identities and examples. The general bounds, choice of times, growing-box concentration, planar intersection and limiting arguments are proved analytically.

## Integrity

To check the distributed copies before rebuilding the PDF, run the following command from this directory.

~~~sh
shasum -a 256 -c SHA256SUMS.txt
~~~

The manifest contains the SHA-256 digests of the manuscript, its source, the verifier, this README and the citation file. It identifies itself in a comment and excludes the separate Zenodo metadata file.
