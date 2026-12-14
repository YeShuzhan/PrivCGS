"""Signed-total LDPGen with corrected group mapping and sparse reconstruction."""
import math
import warnings

import numpy as np
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning

from common import (Budget, capacity, chung_lu, draw_without_replacement,
                    edges_checked, group_labels, private_rng, ranks, reconcile,
                    report_graph, unrank)


def reports(n, edges, labels, k):
    u,v=edges.T
    flat_u=u.astype(np.int64)*k+labels[v]
    flat_v=v.astype(np.int64)*k+labels[u]
    return (np.bincount(flat_u,minlength=n*k)+np.bincount(flat_v,minlength=n*k)).reshape(n,k)


def mapping(clipped, old, new, k):
    counts=np.bincount(old*k+new,minlength=k*k).reshape(k,k)
    totals=counts.sum(axis=1,keepdims=True)
    w=np.divide(counts,totals,out=np.zeros_like(counts,dtype=float),where=totals!=0)
    return (clipped @ w).astype(np.int64)


def cluster(noisy,k,seed):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",category=ConvergenceWarning)
        return KMeans(n_clusters=k,max_iter=100000,n_init=10,random_state=seed).fit_predict(noisy)


def reconstruct(n,d,labels,k,rng):
    groups=group_labels(labels)
    pairs=[]
    for i, source in enumerate(groups):
        pairs.append(chung_lu(source,d[source,i],rng))
        for j, dest in enumerate(groups):
            if i==j or not len(dest):
                continue
            probability=np.minimum(1.,d[source,j]/len(dest))
            counts=rng.binomial(len(dest),probability)
            active=np.flatnonzero(counts)
            if not len(active):
                continue
            offsets=np.cumsum(counts[active])
            end=np.empty(offsets[-1],dtype=np.int32)
            start=0
            for row, stop in zip(active,offsets):
                end[start:stop]=dest[draw_without_replacement(rng,len(dest),int(stop-start))]
                start=stop
            pairs.append(np.column_stack((np.repeat(source[active],counts[active]),end)).astype(np.int32))
    return report_graph(n,pairs)


def generate(n,edges,epsilon,mode,seed=42,*,k=10):
    edges=edges_checked(n,edges)
    if not 2<=k<=n:
        raise ValueError("expected public 2<=k<=n")
    budget=Budget(epsilon,mode)
    half=budget.limit*.5
    noise=private_rng()
    post=np.random.default_rng(seed)
    public_groups=np.empty(n,dtype=np.int64)
    public_groups[post.permutation(n)]=np.arange(n)>=n//2
    first=reports(n,edges,public_groups,2)
    first_noisy=np.trunc(first+budget.noise(noise,half,2.,math.sqrt(2),first.shape))
    initial=cluster(first_noisy,k,seed)
    second=reports(n,edges,initial,k)
    signed=second+budget.noise(noise,half,2.,math.sqrt(2),second.shape)
    target=int(np.clip(np.rint(signed.sum()/2),0,capacity(n)))
    clipped=np.maximum(np.trunc(signed),0)
    final=cluster(clipped,k,seed)
    mapped=mapping(clipped,initial,final,k)
    initial_edges=reconstruct(n,mapped,final,k,post)
    result=unrank(n,reconcile(n,ranks(n,initial_edges),target,post))
    ledger=budget.ledger([dict(stage=f"node_to_group_count_round_{i}",cost=half,l1=2,l2=math.sqrt(2))
                          for i in (1,2)])
    return result,dict(ledger=ledger,dp_mass=target,public_k=k,weight_orientation="old_to_new")
