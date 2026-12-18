"""Normalized additive minimax on a released, identified closure box."""
from fractions import Fraction as F
from math import ceil, floor, lcm


def policy_for(closure, zeta):
    W, lo, hi, box = closure
    if box["status"] != "identified_interval" or W <= 0 or lo > hi:
        return None
    from v6_joint_risk import triangle_interval
    A, B, _ = triangle_interval(box)
    L, U = box["original_C_interval"]
    if A is None or B is None or B <= 0 or U <= 0 or (A != 0 and L != 0):
        return None
    return Additive(A, B, L, U, W, lo, hi, zeta)


class Additive:
    """Exact integer scores. Native slopes and offsets use the same denominator."""
    def __init__(self, A, B, L, U, W, lo, hi, zeta):
        self.lo, self.hi = int(lo), int(hi)
        if zeta < 0 or lo > hi:
            raise ValueError("invalid tolerance or empty feasible set")
        L, U = F(float(L)), F(float(U))
        # max_i (s_i*k - d_i, 1 - s_i*k)
        s, u = F(1, int(B)), F(3, int(W)) / U
        d, e = F(int(A), int(B)), L / U
        self.scale = lcm(*(v.denominator for v in (s, u, d, e)))
        self.a, self.b, self.d, self.e = (int(v*self.scale) for v in (s, u, d, e))
        self.den = f"{self.scale},{self.d},{self.e}"
        candidates = {self.lo, self.hi}
        for slope, intercept in ((s, d), (u, e)):
            for falling in (s, u):
                root = (1 + intercept) / (slope + falling)
                for k in (floor(root), floor(root)+1):
                    candidates.add(max(self.lo, min(self.hi, k)))
        self.target = min(candidates, key=lambda k: (self.num(k), k))
        self.optimum = F(self.num(self.target), self.scale)
        self.bound = (1 + F(str(zeta))) * self.optimum
        limit = self.bound * self.scale
        self.band_lo = max(self.lo, ceil((self.scale-limit)/min(self.a, self.b)))
        self.band_hi = min(self.hi, floor((limit+self.d)/self.a), floor((limit+self.e)/self.b))
        assert self.hit(self.target)
        self.audit_callback = self.last_triangle = None
        self.candidate_scans = self.valid_candidates = self.accepted_moves = 0
        self.rejected_hard_interval = self.rejected_risk = self.cross_center_moves = 0

    def num(self, k):
        k = int(k)
        return max(self.a*k-self.d, self.b*k-self.e, self.scale-min(self.a,self.b)*k)

    def hit(self, k):
        return self.band_lo <= k <= self.band_hi

    def refine(self, dataset, edges, adjacency, target, current, repair, certificate):
        start, scans = int(current), []
        # The feasibility pass owns entry into K_C.
        while self.lo <= current <= self.hi and not self.hit(current):
            sweep = repair.increase_sweep if current < self.band_lo else repair.decrease_sweep
            previous = current
            current, log = sweep(dataset, edges, adjacency, target, current,
                                 self.lo, self.hi, len(scans), risk_policy=self)
            scans.append(log)
            if not log["accepted"]:
                break
            if not self.lo <= current <= self.hi or self.num(current) >= self.num(previous):
                raise ArithmeticError("invalid additive descent")
        status = ("JR_CLOSURE_DOMAIN_FAILURE" if not self.lo <= current <= self.hi
                  else "JR_ADDITIVE_BAND_HIT" if self.hit(current) else "JR_ADDITIVE_LOCAL_STALL")
        return current, dict(status=status, joint_risk_status=status,
            defined_risk_bound=False, cstar_risk_band_hit=False,
            local_stall=status=="JR_ADDITIVE_LOCAL_STALL", triangle_certificate=certificate,
            k_add_star=self.target, R_add_star=float(self.optimum),
            additive_band=[self.band_lo, self.band_hi], additive_risk_bound=float(self.bound),
            additive_band_hit=self.hit(current), additive_risk_start=self.num(start)/self.scale,
            additive_risk_final=self.num(current)/self.scale, T_start=start, T_final=int(current),
            accepted_moves=self.accepted_moves, candidate_scans=self.candidate_scans), scans
