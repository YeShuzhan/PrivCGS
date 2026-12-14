"""Released-only projection selection and simultaneous closure intervals."""

from fractions import Fraction
import math

import numpy as np
from scipy.stats import norm


def alpha_parts(alpha):
    return dict(degree_norm=alpha / 3, degree_upper=alpha / 5, edge_upper=alpha / 15,
                projected_W=alpha / 5, projected_J=alpha / 5)


def safe_sum(values):
    if not values.size:
        return 0
    if int(values.max()) * int(values.size) > np.iinfo(np.int64).max:
        return sum(map(int, values))
    return int(values.sum(dtype=np.int64))


class ProjectionLoss:
    def __init__(self, y, degree_sigma, noisy_m, edge_sigma, alpha):
        self.n = len(y)
        levels = alpha_parts(alpha)
        z_u = norm.isf(levels["degree_upper"] / self.n)
        z_m = norm.isf(levels["edge_upper"])
        upper = np.clip(np.floor(y + degree_sigma * z_u), 0, self.n - 1).astype(np.int64)
        self.ascending = np.sort(upper)
        self.upper = self.ascending[::-1]
        self.m_upper = min(self.n * (self.n - 1) // 2,
                           max(0, math.floor(noisy_m + edge_sigma * z_m)))
        self.prefix = np.r_[0, np.cumsum(np.maximum(self.upper - 1, 0), dtype=np.int64)]

    def bounds(self, cap):
        count = self.n - int(np.searchsorted(self.ascending, cap, side="right"))
        u = self.upper[:count]
        j = np.arange(count, dtype=np.int64)
        r = u - cap
        # If v is among the r largest entries, take one more and exclude v.
        exclude = j < r
        opposite = self.prefix[r + exclude] - np.where(exclude, u - 1, 0)
        capped = np.where(r <= j, r * (u - 1),
                          j * (u - 1) + self.prefix[r + 1] - self.prefix[j + 1])
        own = (u * (u - 1) - cap * (cap - 1)) // 2
        triangle = np.minimum(np.minimum(own, capped), max(0, self.m_upper - cap - 1))
        legacy = safe_sum(own)
        return dict(maximum_degree_upper=int(self.upper[0]), edge_count_upper=self.m_upper,
                    nodes_with_upper_degree_above_cap=count, removed_edges_upper=safe_sum(r),
                    destroyed_triangles_upper=safe_sum(triangle),
                    destroyed_wedges_upper=legacy + safe_sum(opposite),
                    legacy_triangles_upper_same_cap=legacy)


def closure_sigma(n, cap, rho):
    sensitivity = math.sqrt(13 if cap == n - 1 else 40) * (cap - 1)
    return sensitivity, sensitivity / math.sqrt(2 * rho)


def select_projection(y, degree_sigma, noisy_m, edge_sigma, rho, alpha, wedge_interval):
    loss = ProjectionLoss(y, degree_sigma, noisy_m, edge_sigma, alpha)
    n = len(y)
    levels = alpha_parts(alpha)
    z_h = float(norm.isf(levels["projected_W"] / 2))
    z_j = float(norm.isf(levels["projected_J"] / 2))
    upper_w = wedge_interval[1]
    hub_ranks = (1, 2, 3, 5, 10, 20, 50, 100, 500)
    candidates = {n - 1, int(loss.upper[0])}
    candidates.update(1 << power for power in range(3, (n - 1).bit_length()))
    anchors = [int(loss.upper[p - 1]) for p in hub_ranks if p <= n]
    candidates.update(anchors)
    candidates.update(math.isqrt(a*b) for a,b in zip(anchors,anchors[1:]) if b >= 2)
    ordered = np.sort(y)
    w_unbiased = .5 * float(np.sum(y*(y-1)-degree_sigma**2, dtype=np.float64))
    quadratic = ordered*(ordered-1)
    reversed_tail = np.r_[0.,np.cumsum(quadratic[::-1],dtype=np.float64)]
    records = []
    for cap in sorted(d for d in candidates if 2 <= d < n):
        sensitivity, sigma = closure_sigma(n, cap, rho)
        evidence = loss.bounds(cap)
        tail_count = n - int(np.searchsorted(ordered, cap, side="right"))
        tail_loss = .5 * float(reversed_tail[tail_count]-tail_count*cap*(cap-1))
        wedge_proxy = max(0., w_unbiased-tail_loss)
        width = 2 * z_j * sigma / 3 + min(
            evidence["destroyed_triangles_upper"], evidence["destroyed_wedges_upper"] / 2,
            (max(0., upper_w - wedge_proxy) + z_h * sigma) / 2)
        records.append(dict(cap=cap, sensitivity=sensitivity, sigma=sigma, width=float(width),
                            wedge_proxy=wedge_proxy, full_unbiased_wedge_proxy=w_unbiased,
                            upper_tail_proxy_loss=tail_loss, loss=evidence))
    selected = min(records, key=lambda row: (row["width"], row["cap"]))
    return selected, records


def infer_closure(release, wedges, wedge_interval, physical_c_bounds):
    """Use the realized Gaussian confidence box, plus simultaneous U and M bounds."""
    alpha, cap = release["alpha"], release["projection_cap"]
    allocation = alpha_parts(alpha)
    low_w, high_w, inversion = wedge_interval
    observed = release["closure_measurements"]
    sigma = observed["closure_count_noise_std"]
    h, j = (observed[k] for k in ("noisy_projected_wedge_count",
                                  "noisy_projected_triangle_incidence"))
    h_margin = sigma * norm.isf(allocation["projected_W"] / 2)
    j_margin = sigma * norm.isf(allocation["projected_J"] / 2)
    loss = release["projection_loss_bounds"]
    contract = dict(alpha_per_cell=alpha, alpha_allocation=allocation, projection_cap=cap,
                    degree_norm_inversion=inversion, projection_loss_bounds=loss,
                    original_wedge_interval=[low_w, high_w], synthetic_wedges=wedges)
    try:
        low, high, details = physical_c_bounds(
            low_w, high_w, h - h_margin, h + h_margin, j - j_margin, j + j_margin,
            loss["destroyed_triangles_upper"], loss["destroyed_wedges_upper"])
        contract.update(details, status="identified_interval")
    except ArithmeticError as exc:
        low, high = 0., 1.
        contract.update(status="uninformative_interval", reason=str(exc))
    lo = max(0, math.ceil(Fraction.from_float(float(low)) * wedges / 3))
    hi = math.floor(Fraction.from_float(float(high)) * wedges / 3)
    if lo > hi:
        low, high, lo, hi = 0., 1., 0, wedges // 3
        contract.update(status="uninformative_interval", reason="empty integer closure interval")
    contract.update(original_C_interval=[float(low), float(high)],
                    synthetic_triangle_interval=[lo, hi])
    return lo, hi, contract
