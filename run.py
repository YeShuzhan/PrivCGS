"""PrivCGS command-line interface."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def prepare(args, ds):
    # Canonicalize before checking the undirected graph size.
    import numpy as np
    opener = __import__("gzip").open if args.raw.suffix == ".gz" else open
    with opener(args.raw, "rt", encoding="utf-8") as stream:
        edges = np.loadtxt(stream, dtype=np.int64, ndmin=2, usecols=(0, 1),
                           delimiter=args.delimiter, comments=("#", "%"))
    vertices = np.unique(edges) if args.nodes is None else np.loadtxt(
        args.nodes, dtype=np.int64, ndmin=1)
    if vertices.ndim != 1 or len(vertices) != len(np.unique(vertices)):
        raise ValueError("The public vertex list contains duplicates")
    # Respect an explicit public node order.
    order = np.argsort(vertices)
    indices = np.searchsorted(vertices[order], edges)
    if np.any(indices >= len(vertices)) or not np.array_equal(vertices[order][indices], edges):
        raise ValueError("Edge endpoint lies outside the public vertex domain")
    canonical = np.sort(order[indices], axis=1)
    canonical = np.unique(canonical[canonical[:, 0] != canonical[:, 1]], axis=0)
    if (len(vertices), len(canonical)) != (ds["n_nodes"], ds["n_edges"]):
        raise ValueError(f"Graph size differs from the manifest: {len(vertices)} vertices, {len(canonical)} edges")
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "graph.txt").open("w", encoding="ascii", newline="") as stream:
        np.savetxt(stream, canonical, fmt="%d", delimiter="\t" if args.format == "tsv" else " ",
                   newline="\r\n" if args.format == "crlf" else "\n")
    np.savetxt(args.output / "nodes.txt", vertices, fmt="%d", newline="\n")
    digest = sha(args.output / "graph.txt")
    save(args.output / "manifest.json", {"dataset": args.dataset, "sha256": digest,
         "known_frozen_bytes": digest in ds["input_sha256"], "n_nodes": len(vertices),
         "n_edges": len(canonical), "raw_sha256": sha(args.raw)})
    print("Canonical graph SHA-256:", digest)


def export_graph(args):
    run_dir = args.run_dir.resolve(strict=True)
    relative = "generation/edges.edgelist" if args.method == "PrivCGS" else "synthetic.edgelist"
    source = run_dir / relative
    output = args.output.resolve()
    if source.resolve() != source or not source.is_file():
        raise ValueError(f"Missing generated edge list {relative} in the run directory.")
    if output.is_relative_to(run_dir):
        raise ValueError("Choose an export path outside the internal run directory.")
    with source.open("rb") as original, output.open("xb") as published:
        shutil.copyfileobj(original, published)
    print(output)


def sources(profile, external, check):
    if profile != "dpg-cuda":
        return {}
    hashes = read(ROOT / "configs/dpg_external.json")
    if check:
        for name, digest in hashes.items():
            path = external / profile / name
            if not path.is_file() or sha(path) != digest:
                raise ValueError(f"Missing or different {path}. See docs/sources.md")
    return hashes


def route(a, datasets, methods, protocol):
    import psutil
    profile = methods[a.method]
    classic = profile == "classical"
    if a.method == "PrivHRG" and not a.allow_conditional_privhrg:
        raise ValueError("Finite-chain PrivHRG requires --allow-conditional-privhrg. See docs/sources.md")
    if a.allow_conditional_privhrg and a.method != "PrivHRG":
        raise ValueError("Conditional mode applies only to PrivHRG")
    if profile.endswith("-cuda") and a.dataset not in protocol["neural_datasets"]:
        raise ValueError("CUDA benchmarks are restricted to the four neural datasets")
    if a.mode == "pure" and not classic:
        raise ValueError("Only the five classical baselines have a native pure mode")
    delta = 0. if a.mode == "pure" else float(protocol["delta"])
    if a.delta is not None and a.delta != delta:
        raise ValueError(f"This mode requires delta={delta:g}")
    private = a.mode == "private"
    if private:
        if profile != "privcgs" or a.nodes is None or a.seed is not None or a.allow_unverified_input:
            raise ValueError("Private mode requires PrivCGS, --nodes and separate public and synthesis seeds")
        if any(x is None or not 0 <= x < 2**32 for x in (a.public_seed, a.synthesis_seed)):
            raise ValueError("Provide unsigned 32-bit --public-seed and --synthesis-seed")
        seed = a.synthesis_seed
    else:
        if any(x is not None for x in (a.nodes, a.public_seed, a.synthesis_seed)):
            raise ValueError("Separate seeds and --nodes require private mode")
        seed = a.seed if a.seed is not None else 42
    available = sorted(psutil.Process().cpu_affinity())
    cpus = [int(i) for i in a.cpu.split(",")] if a.cpu else available[:1]
    if not set(cpus) <= set(available) or len(set(cpus)) != len(cpus) or (profile != "privcgs" and len(cpus) != 1):
        raise ValueError("Choose available CPU IDs. Only PrivCGS supports multiple CPUs")
    ds = datasets[a.dataset]
    graph, out = a.graph.resolve(), a.output.resolve()
    script = "run_privcgs.py" if profile == "privcgs" else "run_baseline.py"
    cmd = [sys.executable, str(ROOT / "scripts" / script), "--graph", str(graph),
           "--output", str(out), "--epsilon", str(a.epsilon), "--seed", str(seed),
           "--compiler", a.compiler]
    if private:
        cmd += ["--nodes", str(a.nodes.resolve()), "--public-seed", str(a.public_seed)]
    else:
        cmd += ["--n", str(ds["n_nodes"])]
    if profile == "privcgs":
        cmd += ["--dataset", a.dataset, "--delta", str(delta)]
    else:
        cmd += ["--method", a.method, "--profile", profile, "--source", "<temporary-source>",
                "--mode", "pure" if a.mode == "pure" else "zcdp"]
        if a.allow_conditional_privhrg:
            cmd += ["--allow-conditional-privhrg"]
    if a.dry_run:
        print(json.dumps(dict(method=a.method, dataset=a.dataset, mode=a.mode, epsilon=a.epsilon,
                              delta=delta, cpus=cpus, command=cmd), indent=2))
        return
    if out.exists():
        raise ValueError(f"Output already exists: {out}")
    if not private and not a.allow_unverified_input and sha(graph) not in ds["input_sha256"]:
        raise ValueError("Unrecognized input SHA-256. See docs/data.md before using --allow-unverified-input")
    if not graph.is_file():
        raise FileNotFoundError(graph)
    external = sources(profile, a.source_root, True)
    os.umask(0o077)
    out.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONHASHSEED=str(seed), PYTHONDONTWRITEBYTECODE="1",
               PRIVCGS_THREADS=str(len(cpus)), OMP_NUM_THREADS=str(len(cpus)),
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    psutil.Process().cpu_affinity(cpus)
    if profile == "privcgs":
        subprocess.run(cmd, env=env, check=True)
        return
    with TemporaryDirectory(prefix="adapter-", dir=out.parent) as tmp:
        for path in (ROOT / "methods" / profile).iterdir():
            if path.suffix in {".cpp", ".py"}:
                shutil.copyfile(path, Path(tmp) / path.name)
        for name, digest in external.items():
            dest = Path(tmp) / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(a.source_root / profile / name, dest)
            if sha(dest) != digest:
                raise ValueError(f"External source changed: {name}")
        cmd[cmd.index("<temporary-source>")] = tmp
        subprocess.run(cmd, env=env, check=True)


def main(argv=None):
    datasets = read(ROOT / "configs/datasets.json")
    methods = read(ROOT / "configs/implementations.json")
    protocol = read(ROOT / "configs/protocol.json")
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv == ["--dry-run"]:
        argv = "run --method PrivCGS --dataset Facebook --epsilon 1 --seed 42 --graph data/Facebook/graph.txt --output runs/facebook-privcgs-e1-s42 --dry-run".split()
    parser = argparse.ArgumentParser(description=__doc__, epilog="Use --dry-run alone for the Facebook example plan.")
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--dataset", required=True, choices=datasets)
    prep.add_argument("--raw", type=Path, required=True)
    prep.add_argument("--nodes", type=Path)
    prep.add_argument("--delimiter")
    prep.add_argument("--format", choices=("lf", "crlf", "tsv"), default="lf")
    prep.add_argument("--output", type=Path, required=True)
    run = commands.add_parser("run")
    run.add_argument("--dataset", choices=datasets, required=True)
    run.add_argument("--method", choices=methods, required=True)
    run.add_argument("--epsilon", type=float, choices=protocol["epsilon"], required=True)
    run.add_argument("--delta", type=float, help="Defaults to 0 in pure mode and 1e-5 otherwise")
    run.add_argument("--seed", type=int, choices=protocol["seeds"])
    run.add_argument("--mode", choices=["benchmark", "private", "pure"], default="benchmark")
    run.add_argument("--nodes", type=Path)
    run.add_argument("--public-seed", type=int)
    run.add_argument("--synthesis-seed", type=int)
    run.add_argument("--graph", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--cpu", help="CPU ID or comma-separated IDs for PrivCGS")
    run.add_argument("--compiler", default="g++")
    run.add_argument("--source-root", type=Path, default=Path("external"))
    run.add_argument("--allow-conditional-privhrg", action="store_true")
    run.add_argument("--allow-unverified-input", action="store_true")
    run.add_argument("--dry-run", action="store_true")
    src = commands.add_parser("sources")
    src.add_argument("--method", required=True, choices=methods)
    src.add_argument("--source-root", type=Path, default=Path("external"))
    src.add_argument("--verify", action="store_true")
    export = commands.add_parser("export-graph")
    export.add_argument("--method", required=True, choices=methods)
    export.add_argument("--run-dir", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    a = parser.parse_args(argv)
    try:
        if a.command == "prepare":
            prepare(a, datasets[a.dataset])
        elif a.command == "export-graph":
            export_graph(a)
        elif a.command == "sources":
            profile = methods[a.method]
            files = sources(profile, a.source_root, a.verify)
            if a.verify:
                hashes = read(ROOT / "SOURCE_SHA256.json")
                selected = {k: v for k, v in hashes.items() if k.startswith(f"methods/{profile}/")}
                if not selected or any(sha(ROOT / k) != v for k, v in selected.items()):
                    raise ValueError("Bundled source verification failed")
            print(json.dumps({"bundled": "methods/" + profile, "external": files}, indent=2))
        else:
            route(a, datasets, methods, protocol)
    except (ValueError, OSError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
