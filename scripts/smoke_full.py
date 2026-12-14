"""Exercise the real compiler, private CLI, native fallback and graph export."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "methods" / "privcgs"))
from hh_fallback import HHRecovery
from native import Native


def run(*args):
    subprocess.run([sys.executable, str(ROOT / "run.py"), *map(str, args)], check=True)


def check(graph, target):
    assert graph.ndim == 2 and graph.shape[1] == 2
    assert np.all((graph >= 0) & (graph < len(target)))
    assert np.all(graph[:, 0] < graph[:, 1])
    assert len(np.unique(graph, axis=0)) == len(graph)
    assert np.array_equal(np.bincount(graph.ravel(), minlength=len(target)), target)


def test_fallback(native):
    # Force the same numerical failure branch used by the block projection.
    def fail(*args):
        raise ArithmeticError("injected projection failure")
    target = np.array([3, 2, 2, 1, 1, 1], dtype=np.int64)
    labels = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    recovery = HHRecovery(target, native)
    counts, info = recovery.projection(labels, 2, np.zeros(3), fail)
    assert info["fallback_hh_projection"] and counts.sum() == target.sum() // 2
    first = recovery.graph()
    check(np.sort(first, axis=1), target)
    assert np.array_equal(first, HHRecovery(target, native).graph())
    print("PASS forced Havel-Hakimi fallback, deterministic degrees and block volume")


def main():
    if not __debug__:
        raise RuntimeError("Checks require assertions enabled")
    with TemporaryDirectory(prefix="privcgs-smoke-") as tmp:
        root = Path(tmp)
        n = 120
        vertices = 10000 + np.arange(n)[::-1] * 7
        nodes, raw = root / "nodes.txt", root / "input.txt"
        np.savetxt(nodes, vertices, fmt="%d")
        pairs = [(vertices[i], vertices[(i+j) % (n-1)]) for i in range(n-1) for j in range(1, 7)]
        np.savetxt(raw, pairs, fmt="%d")
        out = root / "case"
        run("run", "--method", "PrivCGS", "--dataset", "Facebook", "--mode", "private",
            "--epsilon", 5, "--delta", "1e-5", "--public-seed", 13, "--synthesis-seed", 42,
            "--nodes", nodes, "--graph", raw, "--output", out)
        gen = out / "generation"
        report = json.loads((gen / "generation_report.json").read_text(encoding="utf-8"))
        assert report["private_queries_added"] == 0
        target = np.load(gen / "target_degree.npy", allow_pickle=False)
        assert np.array_equal(vertices, np.load(gen / "public_node_ids.npy", allow_pickle=False))
        for name in ("G0", "H", "G"):
            path = gen / (name + "_edges.npy")
            assert report["output_stage_sha256"][name] == hashlib.sha256(path.read_bytes()).hexdigest()
            graph = np.load(path, allow_pickle=False)
            check(graph, target)
        print(f"PASS native synthesis, G0/H/G degree invariance, {n} nodes, {len(graph)} edges")
        export = root / "graph.edgelist"
        run("export-graph", "--method", "PrivCGS", "--run-dir", out, "--output", export)
        assert export.read_bytes() == (gen / "edges.edgelist").read_bytes()
        assert np.array_equal(np.loadtxt(export, dtype=np.int64, ndmin=2).reshape(-1, 2), graph)
        print("PASS standalone export and public vertex order")
        # Release the native library handle before cleaning up the workspace.
        subprocess.run([sys.executable, __file__, "--fallback", str(out / "native")], check=True)
    print("PASS smoke_full")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--fallback":
        test_fallback(Native(Path(sys.argv[2])))
    else:
        main()
