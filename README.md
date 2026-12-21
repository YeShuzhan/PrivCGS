# PrivCGS

[Introduction](#1-introduction) · [Requirements](#2-requirements) · [Datasets](#3-datasets) · [Usage](#4-usage) · [Verification](#5-verification) · [License](#6-license)

## 1 Introduction

This repository provides the official implementation of **PrivCGS** (*PrivCGS for Coherent Edge-Differentially Private Graph Synthesis*) together with the benchmark harnesses and adapters for nine representative baselines evaluated across 11 real-world networks. The full technical report with complete proofs and extended experiments is available in [report.pdf](report.pdf).

Under centralized $(\varepsilon, \delta)$-edge differential privacy, PrivCGS couples multiscale structural properties in three stages.

1. **Private measurements** release noisy vertex degrees and edge count, discover communities via core–shell decomposition (annealed Gibbs bisection on a dense core with noise-aware split validation and sequential peripheral attachment sharing the community budget at a common Rényi order $\alpha^\star$), and adaptively select a degree cap to jointly measure projected wedges and closed wedges.
2. **Degree recovery and integer block projection** fuse three edge-count estimates, recover a graphical degree sequence via mean-constrained EM, debias community block counts, and project them onto degree-consistent integer block quotas via an $L_1$ linear program with half-integral cycle rounding (with a Havel–Hakimi completeness fallback).
3. **Closure-guided synthesis and refinement** derive simultaneous confidence intervals for original triangles and global clustering, calibrate a near-optimal joint minimax risk band fixed by the recovered wedge count (with a zero-lower-bound normalized additive fallback when relative risk is undefined), construct candidate simple graphs guided by community quotas and closure preferences, and refine closure via degree-preserving 2-switches.

The benchmark targets $(\varepsilon, \delta)$-edge differential privacy with $\delta = 10^{-5}$. PrivCGS uses its analytical single Rényi order $\alpha^\star$. The Gaussian baselines use $\rho$-zCDP calibration, which bounds Rényi divergence at that order by $\alpha^\star\rho$. Five classical baselines also expose their native pure $\varepsilon$-DP calibration. PrivHRG's finite Markov chain has **no established end-to-end privacy guarantee** in either calibration. See the [source notes](docs/sources.md) before enabling it.

**Table 1. Baseline papers**

| Method | Paper | Venue | Year |
| --- | --- | --- | :-: |
| LDPGen | [Generating Synthetic Decentralized Social Graphs with Local Differential Privacy](https://doi.org/10.1145/3133956.3134086) | CCS | 2017 |
| TmF | [Differentially Private Publication of Social Graphs at Linear Cost](https://doi.org/10.1145/2808797.2809385) | ASONAM | 2015 |
| DER | [Correlated Network Data Publication via Differential Privacy](https://doi.org/10.1007/s00778-013-0344-8) | The VLDB Journal | 2014 |
| PrivHRG | [Differentially Private Network Data Release via Structural Inference](https://doi.org/10.1145/2623330.2623642) | KDD | 2014 |
| PrivGraph | [PrivGraph: Differentially Private Graph Data Publication by Exploiting Community Information](https://www.usenix.org/conference/usenixsecurity23/presentation/yuan-quan) | USENIX Security | 2023 |
| TriCycLe-GL | [Publishing Attributed Social Graphs with Formal Privacy Guarantees](https://doi.org/10.1145/2882903.2915215) & [Private Release of Graph Statistics Using Ladder Functions](https://doi.org/10.1145/2723372.2737785) | SIGMOD | 2016 / 2015 |
| DPGVAE | [Secure Deep Graph Generation with Link Differential Privacy](https://doi.org/10.24963/ijcai.2021/450) | IJCAI | 2021 |
| DPGGAN | [Secure Deep Graph Generation with Link Differential Privacy](https://doi.org/10.24963/ijcai.2021/450) | IJCAI | 2021 |
| PrivDPR | [PrivDPR: Synthetic Graph Publishing with Deep PageRank under Differential Privacy](https://doi.org/10.1145/3690624.3709334) | KDD | 2025 |

Please cite the PrivCGS paper and the relevant baseline papers when using this repository.

### Bundled source code

- [PrivCGS](methods/privcgs)
- [LDPGen, TmF, DER, PrivGraph, and PrivHRG](methods/classical)
- [TriCycLe-GL (Gaussian Ladder)](methods/tricycle-gaussian-ladder)
- [DPGVAE and DPGGAN (CUDA adapters)](methods/dpg-cuda)
- [PrivDPR (CUDA)](methods/privdpr-cuda)

See [docs/sources.md](docs/sources.md) for upstream baseline repositories, adaptation notes, and verification instructions for external files.

## 2 Requirements

Use Linux, Python 3.9 or 3.10, and a C++17 compiler with OpenMP support (such as `g++`).

```bash
git clone https://github.com/YeShuzhan/PrivCGS.git
cd PrivCGS
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the commands below from the repository root. The neural baselines (`DPGVAE`, `DPGGAN`, and `PrivDPR`) use the [PyTorch 2.8.0 CUDA 12.6 build](https://pytorch.org/get-started/previous-versions/#v280), which requires Linux x86-64 (glibc 2.28+) and a compatible NVIDIA GPU and driver.

```bash
python -m pip install -r requirements-neural.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 3 Datasets

The benchmark spans 11 public undirected real-world networks ranging from `ia-dnc-corecipient` (906 vertices) to `hollywood-2009` (56.38M edges) and `wiki-topcats` (1.79M vertices). Download an input graph from [the dataset manifest](configs/datasets.json) and prepare its simple undirected edge list. The following commands prepare `Facebook`.

```bash
mkdir -p data/raw
curl -fL https://snap.stanford.edu/data/facebook_combined.txt.gz -o data/raw/facebook_combined.txt.gz
python run.py prepare --dataset Facebook --raw data/raw/facebook_combined.txt.gz \
  --format crlf --output data/Facebook
```

Pass the prepared `data/Facebook/graph.txt` to `--graph`. Additional raw input formats are documented in [docs/data.md](docs/data.md).

## 4 Usage

### Run PrivCGS in benchmark mode

```bash
python run.py run --method PrivCGS --dataset Facebook --epsilon 1 --delta 1e-5 --seed 42 \
  --graph data/Facebook/graph.txt --output runs/facebook-privcgs-e1-s42
```

The generated edge list is written to `runs/facebook-privcgs-e1-s42/generation/edges.edgelist`.

### Run PrivCGS in private mode

Create `public-nodes.txt` and `private-edges.txt` as described in [the input contract](docs/data.md). Supply a fixed public vertex list (one integer ID per line, including isolated vertices) chosen independently of the private edge list and held identical across neighboring graphs.

```bash
python run.py run --method PrivCGS --dataset Facebook --epsilon 1 --delta 1e-5 --mode private \
  --nodes public-nodes.txt --public-seed 13 --synthesis-seed 42 \
  --graph private-edges.txt --output runs/private-privcgs
```

Private mode separates two seeds from private randomness.

- `--public-seed` fixes the uniform working vertex permutation and public edge ordering used by degree-bounded projection (mapped back to the supplied public row order before export).
- `--synthesis-seed` controls post-processing (target recovery, construction, and degree-preserving refinement).
- Every release initializes independent private random streams from fresh operating-system entropy. The public seeds cannot reproduce the private noise.
- Export only the final synthetic edge list and interpret its zero-based vertex IDs in the supplied public order.

### Run a baseline (e.g., PrivDPR on GPU)

```bash
python run.py run --method PrivDPR --dataset Facebook \
  --epsilon 1 --delta 1e-5 --seed 42 --graph data/Facebook/graph.txt \
  --output runs/facebook-privdpr-cuda-e1-s42
```

The generated edge list is `runs/facebook-privdpr-cuda-e1-s42/synthetic.edgelist`. Change `--method` and `--output` to run other baselines (`PrivGraph`, `LDPGen`, `TmF`, `DER`, `PrivHRG`, `TriCycLe-GL`, `DPGVAE`, `DPGGAN`). DPGVAE and DPGGAN additionally require the [pinned upstream model files](docs/sources.md#dpg-model-files). All CUDA adapters support ia-dnc-corecipient, Polblogs, Facebook, and HepTh.

### Native pure privacy calibration

Use `--mode pure` for LDPGen, TmF, DER, PrivGraph, or PrivHRG. Both PrivHRG modes require explicit acknowledgement with `--allow-conditional-privhrg`. For example, run TmF on the same public graph.

```bash
python run.py run --method TmF --dataset Facebook --mode pure --epsilon 1 --delta 0 --seed 42 \
  --graph data/Facebook/graph.txt --output runs/facebook-tmf-pure
```

### CPU resources and exporting the synthetic graph

Host-side runners use a single logical CPU by default. Use `--cpu` with one ID or a comma-separated list of IDs for PrivCGS. Neural baselines use the first visible GPU (`CUDA_VISIBLE_DEVICES` selects a GPU).

Treat the run directory as internal workspace output containing intermediate diagnostics and provenance. The following command copies only the standalone synthetic edge list.

```bash
python run.py export-graph --method PrivCGS --run-dir runs/facebook-privcgs-e1-s42 \
  --output facebook-privcgs.edgelist
```

Use benchmark mode only on public benchmark graphs for comparisons. Use private mode for sensitive inputs and keep intermediate run directories internal.

## 5 Verification

```bash
python scripts/verify_package.py
python scripts/smoke_full.py
python run.py --dry-run
```

- `verify_package.py` checks repository integrity, manifests, and launch plans.
- `smoke_full.py` compiles the native C++17 core, runs an end-to-end PrivCGS synthesis on a small public graph, and checks degree-sequence invariance and standalone edge-list export.
- `python run.py --dry-run` previews the Facebook example. Append `--dry-run` to a `python run.py run` command to inspect its plan without reading the graph or running synthesis.

## 6 License

Project-owned code listed in [LICENSE](LICENSE) is released under the MIT + NO CLAUDE License (MITNC-1.0, `LicenseRef-MITNC-1.0`). Third-party baseline code and dependencies remain under their respective licenses. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
