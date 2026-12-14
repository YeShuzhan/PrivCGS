"""Run the two phases in one isolated worker. Only the last graph is exported."""
import argparse
import os
from pathlib import Path
import sys
from types import SimpleNamespace

SOURCE = Path(__file__).resolve().parents[1] / "methods" / "privcgs"
sys.path.insert(0, str(SOURCE))


def execute(args, native_dir):
    import numpy as np
    from closure_base import original_wedge_interval
    from native import Native
    import projection
    import privcgs

    os.environ["PRIVCGS_NATIVE"] = str(native_dir)
    native = Native(native_dir)
    if args.nodes:
        ids = np.loadtxt(args.nodes, dtype=np.int64, ndmin=1)
    else:
        ids = np.arange(args.n, dtype=np.int64)
    domain = args.output / "domain.npy"
    np.save(domain, ids, allow_pickle=False)
    release = args.output / "release"
    generation = args.output / "generation"
    measure = SimpleNamespace(edges=args.graph, public_ids=domain, output=release,
                              coordinates="public-id" if args.nodes else "row-index",
                              dataset=args.dataset, public_seed=args.public_seed,
                              epsilon=args.epsilon, delta=args.delta, alpha=.05,
                              min_split_size=16, rounds=5, gamma=1.)
    privcgs.create_release(measure, projection, original_wedge_interval, native)
    post = SimpleNamespace(release=release, output=generation, seed=args.seed,
                           max_small_component=16, zeta=.05)
    privcgs.synthesize(post, projection, original_wedge_interval, native)
    final = np.load(generation / "G_edges.npy", allow_pickle=False)
    np.savetxt(generation / "edges.edgelist", final, fmt="%d")


def main():
    import build_native
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--epsilon", type=float, required=True)
    parser.add_argument("--delta", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--public-seed", type=int)
    parser.add_argument("--compiler", default="g++")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--n", type=int)
    group.add_argument("--nodes", type=Path)
    args = parser.parse_args()
    args.output.mkdir(mode=0o700)
    native_dir = args.output / "native"
    build_native.build(native_dir, args.compiler)
    execute(args, native_dir)


if __name__ == "__main__":
    main()
