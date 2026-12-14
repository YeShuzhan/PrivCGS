"""Build all four native libraries inside the run workspace."""
import json
import os
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent


def build(output, compiler="g++"):
    cxx = shutil.which(compiler)
    if not cxx:
        raise FileNotFoundError(compiler)
    output.mkdir(parents=True, exist_ok=False)
    windows = os.name == "nt"
    ext = ".dll" if windows else ".so"
    flags = ["-O3", "-std=c++17", "-shared"]
    flags += ["-Wl,--export-all-symbols"] if windows else ["-fPIC"]
    for name, inputs, options in (
        ("ohb_core", ["ohb_native.cpp", "cctf_closure_native_v1.cpp"], ["-fopenmp"]),
        ("ohb_repair", ["repair_guided.cpp"], ["-fopenmp"]),
        ("ohb_hh", ["hh_native.cpp"], []),
        ("spectrum", ["gfl_mpe_rkss1_pprs1_v1.cpp"], ["-DNDEBUG", "-pthread"]),
    ):
        subprocess.run([cxx, *flags, *options, *(str(HERE / f) for f in inputs),
                        "-o", str(output / (name + ext))], check=True)
    info = {"compiler": cxx, "windows_dll_directory": str(Path(cxx).resolve().parent) if windows else None}
    (output / "BUILD_INFO.json").write_text(json.dumps(info), encoding="utf-8")
