"""PrivGraph N20, one public-order exponential-mechanism adjustment sweep."""
import math

from community import community_louvain
import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix

from common import (Budget, chung_lu, edges_checked, group_labels,
                    normalized_subtraction, private_rng, report_graph)


def coefficient(mode,cost):
    # One endpoint has score oscillation 1. Two affected endpoints.
    # The native author pure-DP code retains c1=epsilon_stage/4.
    return math.sqrt(4*cost) if mode=="zcdp" else cost/4


def community_init(n,edges,budget,cost,noise,public):
    # Dense SUPERGRAPH is intrinsic to the author mechanism. Neither raw nor
    # synthetic vertex adjacency is stored in an n-by-n array.
    group=np.empty(n,dtype=np.int32)
    group[public.permutation(n)]=np.arange(n)//20
    g=(n+19)//20
    u,v=group[edges].T
    a,b=np.minimum(u,v),np.maximum(u,v)
    diagonal=np.bincount(a[a==b],minlength=g)
    codes=np.sort(a[a<b].astype(np.int64)*g+b[a<b])
    found,counts=np.unique(codes,return_counts=True)
    offsets=np.searchsorted(found,np.arange(g+1,dtype=np.int64)*g)
    weights=budget.noise(noise,cost,1.,1.,g*(g-1)//2)
    pos=0
    for i in range(g-1):
        positive=found[offsets[i]:offsets[i+1]]%g
        weights[pos+positive-i-1]+=counts[offsets[i]:offsets[i+1]]
        pos+=g-i-1
    weights=normalized_subtraction(weights)
    loops=normalized_subtraction(diagonal+budget.noise(noise,cost,1.,1.,g))
    loop_idx=np.flatnonzero(loops)
    graph=nx.Graph()
    graph.add_nodes_from(range(g))
    pos=0
    for i in range(g-1):
        row=weights[pos:pos+g-i-1]
        graph.add_weighted_edges_from((i,i+1+int(j),int(row[j])) for j in np.flatnonzero(row))
        pos+=len(row)
    graph.add_weighted_edges_from((int(i),int(i),2*int(loops[i])) for i in loop_idx)
    # The weighted Louvain input is DP. Graph with zero weight retains public singletons.
    labels=community_louvain.best_partition(graph,random_state=int(public.integers(2**31)))
    return np.asarray([labels[i] for i in range(g)],dtype=np.int32)[group]


def community_adjust(n,edges,labels,scale,noise,public):
    labels=labels.copy()
    k=int(labels.max())+1
    sizes=np.bincount(labels,minlength=k)
    u,v=edges.T
    adjacent=csr_matrix((np.ones(2*len(edges),dtype=np.int8),(np.r_[u,v],np.r_[v,u])),shape=(n,n))
    # The candidate set is all currently occupied released cluster IDs, including zero score.
    # The order and domain do not depend on the raw edges.
    for row in public.permutation(n):
        neigh=adjacent.indices[adjacent.indptr[row]:adjacent.indptr[row+1]]
        score=np.bincount(labels[neigh],minlength=k)
        logits=scale*score+noise.gumbel(size=k)
        logits[sizes==0]=-np.inf
        new=int(np.argmax(logits))
        sizes[labels[row]]-=1
        labels[row]=new
        sizes[new]+=1
    return np.unique(labels,return_inverse=True)[1]


def cross_pairs(dd_ind,pj,number,rng):
    first=rng.choice(dd_ind,number)
    second=rng.choice(pj,number)
    return np.column_stack((first,second)).astype(np.int32)


def extract_and_reconstruct(n,edges,labels,budget,cost,noise,post):
    k=int(labels.max())+1
    groups=group_labels(labels)
    u,v=edges.T
    a,b=labels[u],labels[v]
    same=a==b
    degree=np.bincount(edges[same].ravel(),minlength=n)
    pairs=[]
    for vertices in groups:
        d=normalized_subtraction(degree[vertices]+budget.noise(noise,cost,2.,math.sqrt(2),len(vertices)))
        d=np.minimum(d,len(vertices)-1)
        pairs.append(chung_lu(vertices,d,post))
    lower,upper=np.triu_indices(k,1)
    counts=np.bincount(np.minimum(a[~same],b[~same])*k+np.maximum(a[~same],b[~same]),minlength=k*k)
    noisy=normalized_subtraction(counts[lower*k+upper]+budget.noise(noise,cost,1.,1.,len(lower)))
    for i,j,m in zip(lower,upper,noisy):
        if m:
            dd_ind,pj=groups[i],groups[j]
            pairs.append(cross_pairs(dd_ind,pj,int(m),post))
    return report_graph(n,pairs)


def generate(n,edges,epsilon,mode,seed=42):
    edges=edges_checked(n,edges)
    budget=Budget(epsilon,mode)
    stage=budget.limit/3
    noise,post=private_rng(),np.random.default_rng(seed)
    init=community_init(n,edges,budget,stage,noise,post)
    c1=coefficient(mode,stage)
    labels=community_adjust(n,edges,init,c1,noise,post)
    out=extract_and_reconstruct(n,edges,labels,budget,stage,noise,post)
    ledger=budget.ledger([
        dict(stage="N20_superedge_histogram",cost=stage,l1=1,l2=1),
        dict(stage="adjustment_two_endpoints",cost=stage,c1=c1,
             realized_bound=2*c1*c1/8 if mode=="zcdp" else 2*c1,endpoint_oscillation=1),
        dict(stage="information_extraction_disjoint_regions",cost=stage,
             intra_degree_l1=2,intra_degree_l2=math.sqrt(2),inter_count_l1=1,inter_count_l2=1)])
    return out,dict(ledger=ledger,public_initial_block_size=20)
