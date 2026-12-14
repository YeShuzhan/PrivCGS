"""Onion-shell bounded-range partition and Gaussian block/closure observations."""

from dataclasses import dataclass
import math
import time

from v6_phase1 import layer_weights, partition as v6_partition

import numpy as np

from closure_bounds import alpha_parts, select_projection


@dataclass(frozen=True)
class Settings:
    epsilon: float
    delta: float = 1e-5
    alpha: float = .05
    rounds: int = 5
    min_split_size: int = 16
    gamma: float = 1.
    update_block: int = 256

    def validate(self):
        if not math.isfinite(self.epsilon) or self.epsilon <= 0 or not 0 < self.delta < 1:
            raise ValueError("epsilon must be positive and delta must lie in (0,1)")
        if not 0 < self.alpha < 1 or self.rounds < 1:
            raise ValueError("invalid coverage or number of Gibbs rounds")
        if not all(math.isfinite(x) and x >= 0 for x in (self.gamma,)):
            raise ValueError("gamma must be finite and nonnegative")
        if min(self.min_split_size, self.update_block) < 1:
            raise ValueError("invalid split size or block size")


def rho_allocation(settings):
    ell = -math.log(settings.delta)
    rho = (settings.epsilon / (math.sqrt(ell + settings.epsilon) + math.sqrt(ell)))**2
    return {name: fraction * rho for name, fraction in
            zip(("degree", "edge", "partition", "gate", "block", "closure"),
                (.25, .02, .48, .02, .03, .20))}


def fuse_mass(n, values, variances):
    weights = 1 / np.asarray(variances, dtype=np.float64)
    estimate = float(np.dot(weights / weights.sum(), values))
    return max(0, min(n * (n - 1) // 2, round(estimate)))


def index_block(u, v, k):
    a, b = np.minimum(u, v), np.maximum(u, v)
    return a * k - a * (a + 1) // 2 + b


def count_blocks(edges, labels, k):
    width = k * (k + 1) // 2
    result = np.zeros(width, dtype=np.int64)
    for pos in range(0, len(edges), 1 << 20):
        u, v = edges[pos:pos + (1 << 20)].T
        result += np.bincount(index_block(labels[u], labels[v], k), minlength=width)
    return result


def as_csr(edges, n):
    from scipy.sparse import csr_matrix

    u, v = edges.T
    upper = csr_matrix((np.ones(len(edges), dtype=np.int8), (u, v)), shape=(n, n))
    graph = upper + upper.T
    graph.sort_indices()
    return graph


def local_gate_std(share, gamma, sigma):
    p, q = share, 1. - share
    return sigma * math.hypot(2. * gamma * q * q, 2. * gamma * p * p,
                              gamma * (1. - 2. * p * q) - 1.)


def accept_dual_split(local, left, right, degree, global_mass, gamma, sigma, rng, layer=0):
    crossing = local[left][:, right].nnz
    row_degrees = np.diff(local.indptr)
    # Each edge contributes to one of the three disjoint bins for this split.
    within_left = (int(row_degrees[left].sum()) - crossing) // 2
    within_right = (int(row_degrees[right].sum()) - crossing) // 2
    e_ll, e_rr, e_lr = (np.asarray([within_left, within_right, crossing], dtype=np.float64)
                        + rng.normal(0., sigma, size=3))
    local_mass = e_ll + e_rr + e_lr
    if local_mass <= 0 or global_mass <= 0:
        return False, float(e_ll), float(e_rr)
    share = float(np.clip((2 * e_ll + e_lr) / (2 * local_mass), 0., 1.))
    local_null = gamma * 2 * share * (1. - share) * local_mass
    global_null = gamma * float(degree[left].sum()) * float(degree[right].sum()) / (2. * global_mass)
    gain = local_null - e_lr
    pass_local = gain > 3. * local_gate_std(share, gamma, sigma)
    pass_other = global_null - e_lr > 3. * sigma if layer < 2 else gain > .12 * local_mass
    return bool(pass_local and pass_other), float(e_ll), float(e_rr)


def gibbs_null_scale(layer, gamma, mass, released_internal_edges, volume):
    global_scale = 1. / (2. * mass)
    if layer == 0:
        return gamma * global_scale
    return gamma * max(global_scale, 2. * max(1., released_internal_edges) / max(volume**2, 1.))


def split_core(graph, core, d0, mass, rho_part, rho_gate, settings,
               order_rng, partition_rng, gate_rng, native, limits):
    depth = limits['L_star']
    weights = layer_weights(depth)
    anneal = np.linspace(.8, 1.2, settings.rounds) if settings.rounds > 1 else np.ones(1)
    eta = np.sqrt(4 * rho_part * weights / float(anneal @ anneal))[:, None] * anneal
    sigma_gate = math.sqrt(depth / (2 * rho_gate))
    leaves, opened = [], [(np.sort(core), None)]
    splits_by_layer = []
    gate_seconds = 0.
    for layer in range(depth):
        following = []
        for nodes, parent_edges_dp in opened:
            if len(nodes) < 2 * settings.min_split_size or not mass:
                leaves.append(nodes)
                continue
            local = graph[nodes][:, nodes].tocsr()
            degree = np.ascontiguousarray(d0[nodes])
            offsets = np.ascontiguousarray(local.indptr, dtype=np.int64)
            indices = np.ascontiguousarray(local.indices, dtype=np.int64)
            spins = partition_rng.integers(0, 2, size=len(nodes), dtype=np.int8) * 2 - 1
            block_size = min(settings.update_block, max(1, len(nodes) // 32))
            null_scale = gibbs_null_scale(layer, settings.gamma, mass, parent_edges_dp, float(degree.sum()))
            for cycle, temperature in enumerate(eta[layer], start=1):
                priority = order_rng.permutation(len(nodes))
                order = np.lexsort((priority, -degree)) if cycle % 2 else priority
                native.gibbs(offsets, indices, degree, spins, order, partition_rng.random(len(nodes)),
                             temperature, null_scale, block_size)
            left, right = spins < 0, spins > 0
            if min(np.count_nonzero(left), np.count_nonzero(right)) < settings.min_split_size:
                leaves.append(nodes)
                continue
            gate_tick=time.monotonic()
            accepted, left_dp, right_dp = accept_dual_split(
                local, left, right, degree, mass, settings.gamma, sigma_gate, gate_rng, layer)
            gate_seconds += time.monotonic()-gate_tick
            if accepted:
                following.extend(((nodes[left],left_dp), (nodes[right],right_dp)))
            else:
                leaves.append(nodes)
        splits_by_layer.append(len(following) // 2)
        opened = following
        if not opened:
            break
    leaves.extend(nodes for nodes, _ in opened)
    leaves.sort(key=lambda group: int(group[0]))
    labels = np.full(graph.shape[0], -1, dtype=np.int64)
    for label, group in enumerate(leaves):
        labels[group] = label
    return labels, len(leaves), dict(depth=depth, max_communities=2**depth,
                                     accepted_splits_by_layer=splits_by_layer,
                                     layer_budget_weights=weights.tolist(),
                                     eta_by_layer=eta.tolist(), gate_sigma=sigma_gate, gate_seconds=gate_seconds)


def make_observations(edges, n, settings, public_rng, private_rngs, project_degree,
                      original_wedge_interval, native):
    """Input edges use an independent working order. Return DP fields only."""
    started = time.monotonic()
    settings.validate()
    degree_rng, edge_rng, partition_rng, gate_rng, attach_rng, block_rng, closure_rng = private_rngs
    rho = rho_allocation(settings)
    if min(rho.values()) <= 0:
        raise ValueError("the numerical privacy allocation underflowed")
    degree_started=time.monotonic()
    y = np.bincount(edges.ravel(), minlength=n).astype(np.float64)
    sd, sm, sb = (1 / math.sqrt(rho["degree"]), 1 / math.sqrt(2 * rho["edge"]),
                  1 / math.sqrt(2 * rho["block"]))
    y += degree_rng.normal(0., sd, size=n)
    noisy_m = float(len(edges) + edge_rng.normal(0., sm))
    v_y = n * sd**2 / 4
    m_y = float(y.sum() / 2)
    m_first = fuse_mass(n, (m_y, noisy_m), (v_y, sm**2))
    d0 = project_degree(y, 2 * m_first)
    degree_seconds=time.monotonic()-degree_started
    graph = as_csr(edges, n)
    setup_seconds = time.monotonic()-started
    labels, k, partition, is_core = v6_partition(edges,graph,y,d0,m_first,rho,settings,public_rng,
                                        partition_rng,gate_rng,attach_rng,native,split_core,return_is_core=True)
    timing = partition.pop("pilot_timing")
    timing["degree_and_csr_seconds"] = setup_seconds
    timing["degree_release_seconds"] = degree_seconds
    timing["gate_seconds"] = partition.pop("gate_seconds")
    started = time.monotonic()
    q = count_blocks(edges, labels, k).astype(float)
    q += block_rng.normal(0., sb, len(q))
    m_final = fuse_mass(n, (m_y, noisy_m, float(q.sum())), (v_y, sm**2, len(q) * sb**2))
    timing['block_release_seconds'] = time.monotonic()-started
    started = time.monotonic()
    wedge_state = original_wedge_interval(y, sd, alpha_parts(settings.alpha)["degree_norm"])
    choice, candidates = select_projection(y, sd, noisy_m, sm, rho["closure"], settings.alpha, wedge_state)
    sigma, cap = choice["sigma"], choice["cap"]
    seed = int(public_rng.integers(0, np.iinfo(np.uint64).max, dtype=np.uint64))
    w, j = native.projected_counts(graph, cap, seed)
    h_tilde, j_tilde = np.asarray([w, j], dtype=float) + closure_rng.normal(0., sigma, size=2)
    fields = dict(n=n, K=k, alpha=settings.alpha, degree_sigma=sd, edge_sigma=sm, block_sigma=sb,
                  noisy_edge_count=noisy_m, rho=rho, initial_fused_edges=m_first,
                  fused_edge_count=m_final, partition=partition, projection_seed=seed,
                  projection_cap=cap, projection_loss_bounds=choice["loss"], cap_candidates=candidates,
                  closure_measurements=dict(noisy_projected_wedge_count=float(h_tilde),
                                           noisy_projected_triangle_incidence=float(j_tilde),
                                           closure_count_noise_std=sigma))
    timing['closure_release_seconds'] = time.monotonic()-started
    fields['pilot_timing'] = timing
    return y, labels, q, fields, is_core


def fuse_community_degree(y, labels, q, k, sd, sb, mass, project_degree):
    sizes = np.bincount(labels, minlength=k)
    s_y = np.bincount(labels, weights=y, minlength=k)
    rows, cols = np.triu_indices(k)
    s_q = np.bincount(rows, weights=q, minlength=k) + np.bincount(cols, weights=q, minlength=k)
    vd, vb = sizes * sd**2, sb**2
    diag_inv = 1. / (vd + (k + 2) * vb)
    rhs = s_q - s_y
    solution = diag_inv * (rhs - vb * (diag_inv @ rhs) / (1 + vb * diag_inv.sum()))
    return project_degree(y + sd**2 * solution[labels], 2 * mass)
