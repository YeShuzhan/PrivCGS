# DER calibration and legal reconstruction

The pure mode implements a research interpretation of [Chen et al.](https://doi.org/10.1007/s00778-013-0344-8). The input is a simple undirected graph with a fixed public vertex domain. Labeling, counting, partitioning and reconstruction each receive one quarter of the budget.

## Mirrored entries

Adding one undirected edge changes both off-diagonal cells. Even when two rectangles are disjoint, a single edge can affect both. For level budget $b$, adding Laplace noise with scale $2/b$ bounds the likelihood ratio for one cell by $\exp(b/2)$. Multiplying the two affected factors gives at most $\exp(b)$. Conditioning on the same preceding transcript fixes the label order and the splits on each path. The budgets along a path compose across levels. The exponential mechanisms use bounds that account for both entries as well. The Gaussian adapter instead uses its own stage ledger and conservative sensitivity bounds.

## Integer counts

A rectangle with $L$ cells and $d$ diagonal cells admits at most $N=L-d$ ones. A noisy count is rounded and clipped to $[0,N]$. For a target count $k$ and a true count $c$, the number of possible reconstructions with overlap $j$ is

$$
\binom{c}{j}\binom{N-c}{k-j},
\qquad \max(0,k+c-N)\le j\le\min(c,k).
$$

Choose the overlap with its multiplicity and exponential weight, then sample uniformly inside that class. Each individual legal reconstruction consequently has probability proportional to its exponential weight. The final step mirrors the upper triangle and undoes the labeling. Internal diagnostics may depend on the input. The adapter retains the graph and its public accounting fields separately.
