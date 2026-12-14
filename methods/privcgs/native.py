"""Typed interfaces to graph construction and closure refinement kernels."""

import ctypes as ct
import json
import os
from pathlib import Path
import sys

import numpy as np


EXT = ".dll" if sys.platform == "win32" else ".so"
I64 = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
I8 = np.ctypeslib.ndpointer(dtype=np.int8, flags="C_CONTIGUOUS")
F64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")


def integer(value):
    return np.ascontiguousarray(value, dtype=np.int64)


def real(value):
    return np.ascontiguousarray(value, dtype=np.float64)


class Native:
    def __init__(self, library_dir):
        self.dir = Path(library_dir).resolve()
        self._dll_search = None
        build_info = self.dir / "BUILD_INFO.json"
        if sys.platform == "win32" and build_info.is_file():
            directory = json.loads(build_info.read_text(encoding="utf-8"))["windows_dll_directory"]
            self._dll_search = os.add_dll_directory(directory)
        self.lib = lib = ct.CDLL(str(self.dir / ("ohb_core" + EXT)))
        lib.ohb_gibbs_sweep.argtypes = [ct.c_int, I64, I64, F64, I8, I64, F64,
                                        ct.c_double, ct.c_double, ct.c_int]
        lib.ohb_sequential_attach.argtypes = [ct.c_int, ct.c_int64, ct.c_int, ct.c_int, I64, I64,
                                              F64, ct.c_double, I64, ct.c_double, F64]
        lib.ohb_sequential_attach.restype = ct.c_int
        lib.ohb_direct_g0.argtypes = [ct.c_int, ct.c_int, ct.c_int64, ct.c_uint64, ct.c_double, ct.c_double,
                                     ct.c_double, ct.c_double, I64, I64, I64, F64, I64, I64]
        lib.ohb_direct_triangles.argtypes = [ct.c_int, ct.c_int64, I64, I64, ct.c_int, I64]
        lib.ohb_align_blocks.argtypes = [ct.c_int, ct.c_int, ct.c_int64, ct.c_int, ct.c_uint64, I64, I64, F64, I64, I64]
        lib.ohb_merge_components.argtypes = [ct.c_int, ct.c_int, ct.c_int64, ct.c_int, I64, F64, I64, I64]
        lib.cctf_closure_counts_v1.argtypes = [ct.c_int, ct.c_int64, I64, I64, ct.c_int, ct.c_uint64, I64]
        for fn in (lib.ohb_gibbs_sweep, lib.ohb_direct_g0,
                   lib.ohb_direct_triangles, lib.ohb_align_blocks, lib.ohb_merge_components,
                   lib.cctf_closure_counts_v1):
            fn.restype = ct.c_int

    @staticmethod
    def call(fn, *args):
        status = fn(*args)
        if status:
            raise RuntimeError(f"{fn.__name__} exited with status {status}")

    def sequential_attach(self, edges, order, nc, degree, mass, labels, k, eta, draws):
        assert labels.dtype == np.int64 and labels.flags.c_contiguous
        self.call(self.lib.ohb_sequential_attach,len(degree),len(edges),nc,k,integer(edges),
                  integer(order),real(degree),mass,labels,eta,real(draws))

    def gibbs(self, offsets, indices, degree, spins, order, draws, eta, null_scale, block_size):
        self.call(self.lib.ohb_gibbs_sweep, len(spins), offsets, indices,
                  degree, spins, integer(order), real(draws), eta, null_scale, block_size)

    def projected_counts(self, graph, cap, seed):
        out = np.zeros(5, dtype=np.int64)
        self.call(self.lib.cctf_closure_counts_v1, graph.shape[0], graph.nnz, integer(graph.indptr),
                  integer(graph.indices), cap, seed, out)
        if out[3] > cap or 3 * int(out[1]) > int(out[2]):
            raise ArithmeticError("mutual-top-D counts failed their certificate")
        return int(out[2]), 3 * int(out[1])

    def merge(self, edges, labels, k, q, max_size):
        if not max_size:
            return edges.copy(), dict(enabled=False)
        output, counts = edges.copy(), np.zeros(4, dtype=np.int64)
        self.call(self.lib.ohb_merge_components, len(labels), k, len(edges), max_size,
                  labels, q, output, counts)
        return output, dict(zip(("largest_before", "largest_after", "eligible_nonisolated", "merged"),
                                map(int, counts)))

    def direct_g0(self, target, labels, k, projected, q, seed, strength=0., alpha=0.,
                  p_intra=0., p_global=0.):
        m = int(target.sum()) // 2
        output, counts = np.empty((m,2), dtype=np.int64), np.zeros(7, dtype=np.int64)
        self.call(self.lib.ohb_direct_g0, len(target), k, m, seed, strength, alpha, p_intra, p_global,
                  labels, integer(target),
                  integer(projected), q, output, counts)
        first, residual, augment, fallback, intra, glob, projected_l1 = map(int,counts)
        return output, dict(pass1_edges=first, pass1_fraction=first/m if m else 1.,
                            residual_direct_edges=residual, aug_count=augment,
                            fallback_hh=bool(fallback), packed_intra_edges=intra, packed_global_edges=glob,
                            projected_count_l1=projected_l1, packing_block_volume_verified=True)

    def align_blocks(self, edges, target, labels, k, q, seed, max_rounds=16):
        output, counts = edges.copy(), np.zeros(3,dtype=np.int64)
        self.call(self.lib.ohb_align_blocks, len(target), k, len(edges), max_rounds, seed,
                  labels, integer(target), q, output, counts)
        neutral, beneficial, rounds = map(int,counts)
        return output, dict(neutral_hub_merges=neutral, align_swaps=beneficial, rounds=rounds)

    def count_triangles(self, edges, target):
        output = np.zeros(1, dtype=np.int64)
        threads = int(os.environ.get("OMP_NUM_THREADS","1"))
        self.call(self.lib.ohb_direct_triangles, len(target), len(edges), integer(edges),
                  integer(target), threads, output)
        return int(output[0])

    def bind_repair(self, repair_fast, repair):
        library = self.dir / ("ohb_repair" + EXT)
        if repair_fast._LIB is not None:
            raise RuntimeError("start OHB closure calibration in a fresh process")
        repair_fast.native_path = lambda: library
        lib = repair_fast.library()
        lib.eq_ohb_set.argtypes = [ct.c_void_p, I64, ct.c_int, F64]
        lib.eq_ohb_set.restype = ct.c_int
        lib.eq_ohb_passes.argtypes = [ct.c_void_p, ct.POINTER(ct.c_longlong)]
        lib.eq_ohb_passes.restype = None
        repair_fast.install()

        def audited(fn):
            def sweep(dataset, edges, adjacency, *args, **kwargs):
                total, report = fn(dataset, edges, adjacency, *args, **kwargs)
                counts = (ct.c_longlong * 4)()
                lib.eq_ohb_passes(adjacency.handle, counts)
                p1, p2, p1_started, p2_started = map(int, counts)
                if p1 + p2 != report["accepted"]:
                    raise ArithmeticError("W4 pass counts disagree with total accepted swaps")
                report.update(protected_accepted=p1, fallback_accepted=p2,
                              protected_started=bool(p1_started), fallback_started=bool(p2_started))
                return total, report
            return sweep

        repair.increase_sweep = audited(repair.increase_sweep)
        repair.decrease_sweep = audited(repair.decrease_sweep)

        def assign_blocks(adjacency, labels, k, q):
            repair_fast.checked(lib.eq_ohb_set(adjacency.handle, labels, k, q))

        return assign_blocks
