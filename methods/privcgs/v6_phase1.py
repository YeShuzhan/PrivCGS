"""Continuous core, sequential attachment, and single-order bounded-range calibration."""
from functools import lru_cache
import math
import time

import numpy as np


def log_expm1(x):
    return x + math.log(-math.expm1(-x)) if x else -math.inf


def br_divergence(alpha, eta, grid=False):
    if eta == 0:
        return (0., 0.) if grid else 0.
    log_ratio = log_expm1(alpha * eta) - log_expm1(eta)
    # Analytic maximizer of log(1+C*(exp(t)-1))-alpha*t.
    t = min(eta, max(0., math.log1p(1/(alpha-1)) + math.log1p(-math.exp(-log_ratio))))
    value = (np.logaddexp(0., log_ratio + log_expm1(t)) - alpha*t) / (alpha-1)
    if not grid:
        return float(value)
    samples = np.linspace(0., eta, 20001)
    with np.errstate(divide="ignore"):
        log_terms = np.log(np.expm1(samples))
    audit = (np.logaddexp(0., log_ratio+log_terms)-alpha*samples)/(alpha-1)
    return float(value), float(audit.max())


@lru_cache(maxsize=32)
def calibrate(rho, delta, comm):
    alpha = 1 + math.sqrt(-math.log(delta)/rho)
    cap = alpha*comm - 1e-11
    if cap <= 0:
        raise ValueError("attachment budget is below the required numerical margin")
    lo, hi = 0., 1.
    while br_divergence(alpha, hi) <= cap:
        hi *= 2
    for _ in range(80):
        mid = (lo+hi)/2
        if br_divergence(alpha, mid) <= cap:
            lo = mid
        else:
            hi = mid
    eta = lo
    exact, grid = br_divergence(alpha, eta, grid=True)
    assert grid <= exact+1e-13 and exact <= cap
    return dict(alpha_star=alpha, eta_star=eta, rdp=exact, grid_rdp=grid, rdp_cap=cap,
                grid_points=20001, rho_total=rho, rho_comm=comm,
                epsilon_bound=(alpha*(rho-comm)+max(alpha*comm, exact)
                               + (-math.log(delta))/(alpha-1)))


def choose_core(y, degree, mass, settings, rng):
    order = np.lexsort((rng.permutation(len(y)), -y))
    maximum = max(1, round(.35 * len(y)))
    minimum = min(maximum, max(64, 32 * settings.min_split_size))
    prefix = np.cumsum(degree[order[:maximum]], dtype=np.float64)
    total = 2. * mass
    size = maximum
    if total and prefix[-1] >= .70 * total:
        start = max(minimum-1, int(np.searchsorted(prefix, .70 * total)))
        candidates = np.arange(start+1, maximum+1)
        size = int(candidates[np.argmax(prefix[start:]**2/(total*candidates))])
    return order, size


def layer_weights(depth):
    weights = .75**np.arange(depth, dtype=np.float64)
    return weights/weights.sum()


def depth_limits(core, degree, mass, rho_part, rho_block, eta, settings):
    total=2.*mass
    volume=float(degree[core].sum())
    share=float(np.clip(volume/total,0.,1.)) if total else 0.
    effective=(volume/len(core))*share
    n_outer=len(degree)-len(core)
    avail=(max(0.,total-volume)/max(1,n_outer))*(.5+.5*share)
    lsize=max(1,math.floor(math.log2(max(2.,len(core)/(2*settings.min_split_size)))))
    m_core=mass*share*share
    m_out=mass-m_core
    sigma=1/math.sqrt(2*rho_block)
    outer_exp=math.exp(min(40.,eta*avail))
    candidates=[]
    for depth in range(1,lsize+1):
        k=1<<depth
        eta_i=np.sqrt(4*rho_part*layer_weights(depth)/float(settings.rounds))
        # Compute 1-product of the per-layer retention factors without
        # cancellation when the core signal is very dense.
        p_core=float(-np.expm1(-np.logaddexp(0.,-np.minimum(40.,eta_i*effective)).sum()))
        p_out=(k-1)/(outer_exp+k-1)
        terms=(mass/k,sigma*math.sqrt(.5*k*(k+1)),m_out*p_out,m_core*p_core)
        candidates.append(dict(depth=depth,K=k,score=sum(terms),bias=terms[0],block_noise=terms[1],
                               outer_error=terms[2],core_error=terms[3],p_core=p_core,p_out=p_out,
                               ising_strength=float(eta_i[-1]*effective)))
    l_bv=min(candidates,key=lambda row:(row["score"],row["depth"]))["depth"]
    # One layer is the minimum legal depth, including when the guard finds no match.
    l_core=max((row["depth"] for row in candidates if row["ising_strength"]>=3.5),default=1)
    l_star=min(l_core,l_bv,lsize)
    return dict(L_size=lsize,L_core=l_core,L_bv=l_bv,L_star=l_star,
                effective_degree=effective,d_avail_est=avail,core_volume_fraction=share,
                p_core=candidates[l_star-1]["p_core"],depth_criterion="ising_guarded_bias_variance",
                depth_candidates=candidates)


def partition(edges, graph, y, degree, mass, rho, settings, public_rng, partition_rng,
              gate_rng, attach_rng, native, split_core, *, return_is_core=False):
    started = time.monotonic()
    budget = calibrate(sum(rho.values()), settings.delta, rho["partition"]+rho["gate"])
    order,size = choose_core(y,degree,mass,settings,public_rng)
    core = order[:size]
    limit = depth_limits(core,degree,mass,rho["partition"],rho["block"],budget["eta_star"],settings)
    labels,k,report = split_core(graph, core, degree, mass, rho["partition"], rho["gate"],
                                 settings, public_rng, partition_rng, gate_rng, native, limit)
    core_seconds = time.monotonic()-started
    started = time.monotonic()
    native.sequential_attach(edges, order, size, degree, mass, labels, k,
                             budget["eta_star"], attach_rng.random(len(y)-size))
    attach_seconds = time.monotonic()-started
    info=dict(report, **limit, core_fraction=size/len(y), core_size=size,
                         attach_eta=budget["eta_star"], attachment_rdp=budget,
                         split_gate="dual_global_first_two_then_local_12pct",
                         attachment="sequential_descending_noisy_degree",
                         # Wall times are operational pilot metadata, not release statistics.
                         pilot_timing=dict(partition_core_seconds=core_seconds,
                                           sequential_attachment_seconds=attach_seconds))
    if return_is_core:
        is_core=np.zeros(len(y),dtype=np.bool_)
        is_core[core]=True
        return labels,k,info,is_core
    return labels,k,info
