"""Check source bytes, local documentation links and every supported launch plan."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import re
import shlex
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run


def plan(args):
    stream = StringIO()
    with redirect_stdout(stream):
        run.main([*args, "--dry-run"])
    result = json.loads(stream.getvalue())
    assert Path(result["command"][1]).is_file()
    return result


def check_docs():
    links = 0
    for doc in [ROOT / "README.md", *(ROOT / "docs").glob("*.md"), ROOT / "THIRD_PARTY_NOTICES.md"]:
        for href in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
            if href.startswith("https://"):
                continue
            path, _, anchor = href.partition("#")
            target = doc.parent / path if path else doc
            assert target.exists() and target.resolve().is_relative_to(ROOT), href
            if anchor:
                headings = re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.M)
                assert anchor in [re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings], href
            links += 1
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    count = 0
    for block in re.findall(r"\x60{3}bash\n(.*?)\x60{3}", readme, re.S):
        for line in block.replace("\\\n", " ").splitlines():
            if not line.startswith("python "):
                continue
            words = shlex.split(line)
            if words[1] in ("-m", "-c"):
                if "-r" in words:
                    assert (ROOT / words[words.index("-r")+1]).is_file()
                continue
            assert (ROOT / words[1]).is_file(), words
            if words[1] == "run.py":
                args = words[2:]
                if args[0] == "run":
                    result = plan(args)
                    assert result["method"] == args[args.index("--method")+1]
                elif args == ["--dry-run"]:
                    assert plan([])["dataset"] == "Facebook"
                else:
                    handler = {"prepare": "prepare", "export-graph": "export_graph"}[args[0]]
                    with patch.object(run, handler) as fn:
                        run.main(args)
                        fn.assert_called_once()
            count += 1
    assert count >= 9
    print(f"PASS documentation, {links} local links and {count} command examples")


def main():
    if not __debug__:
        raise RuntimeError("Checks require assertions enabled")
    manifest = run.read(ROOT / "SOURCE_SHA256.json")
    for name, digest in manifest.items():
        path = ROOT / name
        assert path.resolve().is_relative_to(ROOT) and path.is_file() and not path.is_symlink(), name
        assert run.sha(path) == digest, name
        if path.suffix == ".py":
            compile(path.read_bytes(), name, "exec")
    for folder in ("methods", "configs", "scripts", "docs"):
        for path in (ROOT / folder).rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                assert path.relative_to(ROOT).as_posix() in manifest, path
    print(f"PASS SHA-256, {len(manifest)} source files")
    datasets = run.read(ROOT / "configs/datasets.json")
    methods = run.read(ROOT / "configs/implementations.json")
    protocol = run.read(ROOT / "configs/protocol.json")
    assert set(datasets) == {"ia-dnc-corecipient", "Polblogs", "Facebook", "HepTh", "HepPh",
                             "ego-Twitter", "ego-Gplus", "actor-collaboration", "Flickr-G",
                             "hollywood-2009", "wiki-topcats"}
    assert set(methods) == {"PrivCGS", "LDPGen", "TmF", "PrivGraph", "PrivHRG", "DER",
                            "TriCycLe-GL", "DPGVAE", "DPGGAN", "PrivDPR"}
    assert {m for m, p in methods.items() if p == "classical"} == {
        "TmF", "PrivGraph", "PrivHRG", "LDPGen", "DER"}
    for ds in datasets.values():
        assert 0 < ds["n_edges"] <= ds["n_nodes"] * (ds["n_nodes"]-1) // 2
        assert ds["input_sha256"] and all(re.fullmatch("[a-f0-9]{64}", v) for v in ds["input_sha256"])
    external = run.read(ROOT / "configs/dpg_external.json")
    assert len(external) == 40
    for name, digest in external.items():
        assert name.startswith("vendor/dpg_author/src/") and ".." not in Path(name).parts
        assert re.fullmatch("[a-f0-9]{64}", digest)
    total = 0
    for method, profile in methods.items():
        assert (ROOT / "methods" / profile).is_dir()
        for ds in protocol["neural_datasets"] if profile.endswith("-cuda") else datasets:
            options = ["run", "--method", method, "--dataset", ds, "--graph", "example.txt",
                       "--output", "example-run", "--epsilon", "1"]
            if method == "PrivHRG":
                options += ["--allow-conditional-privhrg"]
            assert plan(options)["delta"] == 1e-5
            total += 1
            if profile == "classical":
                assert plan(options + ["--mode", "pure"])["delta"] == 0
                total += 1
            elif method == "PrivCGS":
                private = ["--mode", "private", "--nodes", "nodes.txt", "--public-seed", "13",
                           "--synthesis-seed", "42"]
                assert "--nodes" in plan(options + private)["command"]
                total += 1
    assert total == 155
    print(f"PASS 11 datasets, 9 baselines, 5 native pure modes, {total} launch plans")
    check_docs()
    print("PASS verify_package")


if __name__ == "__main__":
    main()
