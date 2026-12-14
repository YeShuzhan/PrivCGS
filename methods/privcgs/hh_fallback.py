"""Deterministic Havel–Hakimi and verification in working coordinates."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

from block_projection_fast import block_system, check_counts, ProjectionError
from ohb_release import count_blocks


@lru_cache(maxsize=None)
def _realizer(directory):
    directory = Path(directory)
    ext = ".dll" if sys.platform == "win32" else ".so"
    library = ct.CDLL(str(directory / ("ohb_hh" + ext)))
    function = library.ohb_hh_realize
    vector = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
    function.argtypes = [ct.c_int64, ct.c_int64, vector, vector]
    function.restype = ct.c_int
    return function


def check_hh_edges(edges, target):
    n = len(target)
    m = int(target.sum()) // 2
    if edges.shape != (m, 2) or edges.dtype.kind not in "iu":
        raise ArithmeticError("Havel–Hakimi edge dimensions failed")
    a, b = edges.T
    if (np.any(a < 0) or np.any(b >= n) or np.any(a >= b) or
            np.any((a[:-1] > a[1:]) | ((a[:-1] == a[1:]) & (b[:-1] >= b[1:])))):
        raise ArithmeticError("Havel–Hakimi canonical simplicity failed")
    if not np.array_equal(np.bincount(edges.ravel(), minlength=n), target):
        raise ArithmeticError("Havel–Hakimi target degrees failed")
    return edges


def hh_realize(target, *, native_dir=None):
    """Realize integer graphical degrees, breaking every tie by working vertex ID."""
    target = np.asarray(target)
    if target.ndim != 1:
        raise ValueError("target degrees must be one-dimensional")
    n = len(target)
    if (target.dtype.kind not in "iu" or n > 2**31 - 1 or
            np.any((target < 0) | (target >= n))):
        raise ValueError("invalid target degree array")
    target = np.ascontiguousarray(target, dtype=np.int64)
    mass = int(target.sum())
    if mass % 2:
        raise ValueError("target degrees have odd mass")
    edges = np.empty((mass // 2, 2), dtype=np.int64)
    if mass:
        directory = Path(native_dir or Path(__file__).with_name("native")).resolve()
        status = _realizer(directory)(n, mass // 2, target, edges)
        if status:
            raise ArithmeticError(f"Havel–Hakimi native realization returned {status}")
    return check_hh_edges(edges, target)


def reason(error, stage):
    return dict(stage=stage, code=getattr(error, "code", type(error).__name__),
                message=str(error))


class HHRecovery:
    """Cache at most one exact realization, created only on a failed branch."""
    def __init__(self, degrees, native):
        self.degrees = degrees
        self.native = native
        self.edges = None

    def graph(self):
        if self.edges is None:
            self.edges = hh_realize(self.degrees, native_dir=self.native.dir)
        return self.edges.copy()

    def projection(self, labels, k, observed, project):
        try:
            block, report = project(self.degrees, labels, k, observed)
            if report["status"] != "EXACT_INTEGER_CAPACITY_AND_VOLUME":
                raise ProjectionError("INTEGER_VERIFICATION", "unrecognized projection status")
            return block, report
        except (ArithmeticError, AssertionError, RuntimeError, ValueError) as error:
            original = reason(error, "projection")
        size, volume, upper, incidence, *_ = block_system(self.degrees, labels, k)
        block = count_blocks(self.graph(), labels, k)
        check_counts(block, upper, incidence, volume)
        center = np.clip(np.rint(observed), 0, upper).astype(np.int64)
        return block, dict(status="HH_FEASIBLE_FALLBACK", projection_status="HH_FEASIBLE_FALLBACK",
            fallback_hh_projection=True, fallback_reason=original,
            block_counts=block.tolist(), capacities=upper.tolist(), volumes=volume.tolist(),
            community_sizes=size.tolist(), q0=center.tolist(),
            objective="L1 to clipped rounded q0",
            projected_l1=float(np.abs(block-center).sum()), observed_l1=float(np.abs(block-observed).sum()),
            projected_l2=float(np.linalg.norm(block-observed)), lp_l1_lower=None, lp_l1_gap=None,
            lp_l1_relative_gap=None, gap_under_point_zero_five_percent=None,
            parity_integer_lower=None, parity_certified_optimal=None,
            exact_integrality_capacity_and_volume=True)



# These exceptions describe invalid numerical or structural outputs. Resource
# exhaustion and interrupts remain explicit execution failures.
RECOVERABLE = (ArithmeticError, AssertionError, RuntimeError, ValueError)


def exact_triangles(native, edges, target):
    if not len(edges) or not np.any(target > 1):
        return 0
    try:
        return native.count_triangles(edges, target)
    except RECOVERABLE:
        # Exact degree-oriented count for a valid simple graph if the native
        # triangle counter is unavailable after an earlier recovery.
        onward = [set() for _ in target]
        for a, b in edges:
            u, v = int(a), int(b)
            if (target[u], u) > (target[v], v):
                u, v = v, u
            onward[u].add(v)
        return sum(len(neighbors.intersection(onward[v]))
                   for neighbors in onward for v in neighbors)


def verify_transition(before, after, target, labels, k, observed, sigma, profile, *, align=False):
    """Keep the completed stage only if the frozen structural checks pass."""
    a = profile(before, target, labels, k, observed, sigma)
    b = profile(after, target, labels, k, observed, sigma)
    if b["size2_components"] > a["size2_components"]:
        raise ArithmeticError("refinement increased isolated two-vertex components")
    if b["block_l2"] > a["block_l2"] + 1e-9:
        raise ArithmeticError("refinement increased the block L2 loss")
    if align and b["block_loss"] > a["block_loss"] + 1e-8:
        raise ArithmeticError("alignment increased the block loss")
