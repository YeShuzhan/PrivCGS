import numpy as np


def project_degree(degrees, mass):
    limit = len(degrees) - 1
    if mass in (0, len(degrees) * limit):
        return np.full(len(degrees), limit if mass else 0, dtype=np.float64)
    lo, hi = float(degrees.min()) - limit, float(degrees.max())
    for _ in range(75):
        midpoint = (lo + hi) / 2
        if np.clip(degrees - midpoint, 0, limit).sum() > mass:
            lo = midpoint
        else:
            hi = midpoint
    output = np.clip(degrees - (lo + hi) / 2, 0, limit)
    assert abs(float(output.sum()) - mass) <= 1e-9 * max(1, mass)
    return np.ascontiguousarray(output)
