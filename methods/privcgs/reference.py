"""Mean-constrained continuous spectrum before integerization."""
import os
from types import SimpleNamespace
import spectrum_solver as solver
import gfl_mpe_rkss1_pprs1_v1 as native


def original_spectrum(checkpoint, *, endpoint_mass):
    native.THREAD_COUNT = int(os.environ.get("PRIVCGS_THREADS", "1"))
    native.reset_plan()
    p, lp, diagnostics = solver.continuous(checkpoint, endpoint_mass)
    return SimpleNamespace(probability=p, diagnostics=diagnostics), lp
