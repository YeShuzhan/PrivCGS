"""Fixed public vertex domain, independent research randomness, sparse sampling."""
import math
from dataclasses import dataclass

import numpy as np

DELTA = 1e-5


@dataclass(frozen=True)
class Budget:
    epsilon: float
    mode: str

    def __post_init__(self):
        if not math.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("epsilon must be positive and finite")
        if self.mode not in ("zcdp", "pure"):
            raise ValueError("mode must be zcdp or pure")

    @property
    def limit(self):
        if self.mode == "pure":
            return self.epsilon
        log_delta = -math.log(DELTA)
        return (self.epsilon / (math.sqrt(log_delta + self.epsilon) + math.sqrt(log_delta)))**2

    def noise(self, rng, cost, l1, l2, size=None):
        if self.mode == "pure":
            return rng.laplace(0., l1/cost, size)
        return rng.normal(0., l2/math.sqrt(2*cost), size)

    def ledger(self, stages, accounting_scope="ideal_secret_rng_graph_only"):
        cost = math.fsum(row["cost"] for row in stages)
        if not math.isclose(cost, self.limit, rel_tol=1e-12, abs_tol=0.):
            raise ValueError("ledger does not reconcile")
        return dict(epsilon=self.epsilon, delta=DELTA if self.mode=="zcdp" else 0.,
                    mode=self.mode, limit=self.limit, spent=cost, stages=stages,
                    adjacency="add/remove one undirected edge on the fixed public node domain",
                    accounting_scope=accounting_scope, private_rng_seed_exported=False,
                    ideal_arithmetic_required=True)


def private_rng():
    """NumPy seeds the private stream with fresh OS entropy, independent of public seed."""
    return np.random.default_rng()


def edges_checked(n, edges):
    if n < 2 or n > 2**31-1:
        raise ValueError("fixed public n outside supported domain")
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in "ui":
        raise ValueError("expected integer (m,2) edges")
    u, v = edges.T
    if (u >= v).any() or (u < 0).any() or (v >= n).any():
        raise ValueError("expected canonical edges 0 <= u < v < n")
    packed = u.astype(np.int64)*n+v
    if len(packed)>1 and np.any(np.diff(np.sort(packed))==0):
        raise ValueError("duplicate edge")
    return edges.astype(np.int32, copy=False)


def capacity(n):
    return n*(n-1)//2


def prefixes(n):
    u = np.arange(n, dtype=np.int64)
    return u*(2*n-u-1)//2


def ranks(n, edges):
    u, v = edges.T.astype(np.int64, copy=False)
    return u*(2*n-u-1)//2 + v-u-1


def unrank(n, packed):
    packed = np.asarray(packed, dtype=np.int64)
    off = prefixes(n)
    u = np.searchsorted(off, packed, side="right")-1
    v = packed-off[u]+u+1
    return np.column_stack((u,v)).astype(np.int32)


def draw_without_replacement(rng, size, count):
    """Uniform subset of an integer interval in O(count) working space."""
    if not 0<=count<=size:
        raise ValueError("invalid subset size")
    if not count:
        return np.empty(0,dtype=np.int64)
    if count==size:
        return np.arange(size,dtype=np.int64)
    return rng.choice(size,count,replace=False,shuffle=False).astype(np.int64,copy=False)


def sample_complement(rng, size, excluded, count):
    excluded = np.asarray(excluded, dtype=np.int64)
    compressed = draw_without_replacement(rng, size-len(excluded), count)
    if not count or not len(excluded):
        return compressed
    offsets = excluded-np.arange(len(excluded),dtype=np.int64)
    return compressed+np.searchsorted(offsets,compressed,side="right")


def reconcile(n, selected, target, rng):
    selected = np.unique(selected)
    if len(selected)>target:
        draw = draw_without_replacement(rng,len(selected),target)
        return np.sort(selected[draw])
    missing = sample_complement(rng,capacity(n),selected,target-len(selected))
    return np.sort(np.concatenate((selected,missing)))


def report_graph(n, pairs):
    if not pairs:
        return np.empty((0,2), np.int32)
    edges = np.concatenate(pairs)
    a,b = np.minimum(edges[:,0],edges[:,1]),np.maximum(edges[:,0],edges[:,1])
    codes = np.unique(a.astype(np.int64)*n+b)
    edges = np.column_stack((codes//n,codes%n)).astype(np.int32)
    return edges[edges[:,0]<edges[:,1]]


def normalized_subtraction(values):
    """Closest integer subtraction to the signed noisy sum, using monotonicity."""
    values=np.trunc(values).astype(np.int64)
    if not len(values) or values.min()>=0:
        return values
    target=int(values.sum())
    low, high = 0, int(-values.min())-1
    def residual(subtract):
        return int(np.maximum(values-subtract,0).sum())-target
    while low<high:
        mid=(low+high)//2
        if residual(mid)>0:
            low=mid+1
        else:
            high=mid
    best=min((max(0,low-1),low),key=lambda x:(abs(residual(x)),x))
    return np.maximum(values-best,0)


def group_labels(labels):
    """Lists per group without repeatedly scanning every vertex."""
    ordered=np.argsort(labels,kind="stable")
    sizes=np.bincount(labels)
    return np.split(ordered,np.cumsum(sizes)[:-1])


def chung_lu(vertices, degree, rng):
    """Independent Chung–Lu edges, using geometric skipping with decreasing bounds."""
    vertices=np.asarray(vertices,dtype=np.int32)
    degree=np.asarray(degree,dtype=np.int64)
    total=int(degree.sum())
    if total<=0:
        return np.empty((0,2),dtype=np.int32)
    order=np.argsort(-degree,kind="stable")
    d=degree[order]
    nodes=vertices[order]
    u_parts=[]
    v_parts=[]
    for i in range(len(d)-1):
        if not d[i]:
            break
        j=i+1
        chosen=[]
        while j<len(d) and d[j]:
            cap=min(1.,int(d[i])*int(d[j])/total)
            if cap<1.:
                j += int(rng.geometric(cap))-1
            if j>=len(d):
                break
            p=min(1.,int(d[i])*int(d[j])/total)
            if p>=cap or rng.random()*cap<p:
                chosen.append(j)
            j+=1
        if chosen:
            u_parts.append(np.full(len(chosen),nodes[i],dtype=np.int32))
            v_parts.append(nodes[chosen])
    if not u_parts:
        return np.empty((0,2),dtype=np.int32)
    return np.column_stack((np.concatenate(u_parts),np.concatenate(v_parts)))
