# Sources and implementation notes

[The method map](../configs/implementations.json) selects one adapter per method. [The protocol](../configs/protocol.json) lists supported budgets, seeds and GPU datasets. The [paper table](../README.md#1-introduction) gives the original publications. Run `python run.py sources --method PrivCGS --verify` to check the bundled implementation against [the source manifest](../SOURCE_SHA256.json).

## PrivCGS

The [main implementation](../methods/privcgs/privcgs.py) releases noisy measurements and reconstructs a simple graph by post-processing. It uses mean-constrained degree recovery, integer block projection and closure-guided refinement, with a [normalized additive fallback](../methods/privcgs/additive.py) when an informative closure interval has a zero lower endpoint. [Havel–Hakimi recovery](../methods/privcgs/hh_fallback.py) supplies a deterministic realization when projection or a construction probe fails. The [native kernel](../methods/privcgs/hh_native.cpp) breaks ties by working vertex ID. Refinement checks the degree sequence at each transition. A recovered graph can satisfy the degree sequence without matching every preferred block quota.

## Benchmarks

Use `--mode benchmark` for the common target. The five [classical adapters](../methods/classical) also accept `--mode pure` with delta zero. A fixed vertex domain and single undirected edge additions or removals define adjacency. Benchmark seeds control reproducible choices such as post-processing. New privacy draws can yield different graphs on successive runs.

| Method | Implementation and provenance |
| --- | --- |
| [LDPGen](../methods/classical/ldpgen.py) | Centralized signed group totals, corrected group mapping, sparse reconstruction and mass repair. |
| [TmF](../methods/classical/tmf.py) | Sparse upper-triangle simulation with a separate noisy edge count. The default count fraction is `min(0.1, 0.5 * epsilon) / epsilon`. |
| [DER](../methods/classical/der.py) | Quadtree partitioning, [legal rectangles and grouped sampling](../methods/classical/SPEC_AND_PROOF.md). The dense prefix matrix requires quadratic memory. Check available RAM before attempting large graphs. |
| [PrivGraph](../methods/classical/privgraph.py) | Groups of 20, one community adjustment pass and sparse reconstruction. See the [upstream repository](https://github.com/Privacy-Graph/PrivGraph). |
| [PrivHRG](../methods/classical/privhrg.py) | Typed lowest common ancestors and fixed public chain length. See [PrivHRG](https://github.com/kaseyxiao/privHRG) and the [license](../methods/classical/COPYING). |
| [TriCycLe-GL](../methods/tricycle-gaussian-ladder) | Gaussian Ladder triangle target, compact Chung–Lu sampling and FIFO repair. |
| [DPGVAE and DPGGAN](../methods/dpg-cuda) | The upstream neural architecture with a CUDA adapter, full-query clipping, Gaussian perturbation and 100 steps. |
| [PrivDPR](../methods/privdpr-cuda/privdpr_zcdp.py) | PyTorch CUDA implementation using five epochs. |

PrivHRG requires `--allow-conditional-privhrg` because its accounting assumes an exact stationary tree draw. The finite MCMC implementation does not establish that assumption. Treat these results as conditional research comparisons. None of the benchmark runners provides a production privacy certification.

## DPG model files

DPGVAE and DPGGAN load the same [author checkout](https://github.com/haonan3/Secure-Network-Release-with-Link-Privacy). Keep the checkout outside this repository. From the project root, extract the pinned revision into the ignored external directory and verify the [required files](../configs/dpg_external.json). The launcher checks every required SHA-256 before importing the model.

```bash
git clone https://github.com/haonan3/Secure-Network-Release-with-Link-Privacy ../dpg-upstream
mkdir -p external/dpg-cuda/vendor/dpg_author
git -C ../dpg-upstream archive cbc28d38346921bf06147ed7a63494132f3c207d src \
  | tar -x -C external/dpg-cuda/vendor/dpg_author
python run.py sources --method DPGVAE --source-root external --verify
```

Use `--source-root` to change the parent of `dpg-cuda` for both the sources command and the run command. PrivDPR does not need this checkout.
