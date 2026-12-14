"""DER v2 geometry and reconstruction under pure and zCDP accounting."""
from collections import deque
import math

import numpy as np

import der_v2_reference as v2
from common import Budget, edges_checked, private_rng


def label_vertices(n,edges,cost,rng):
    degrees=np.bincount(edges.ravel(),minlength=n)
    order=rng.permutation(n)
    distances=np.abs(np.arange(1,n+1)-math.ceil(n/2))
    for _ in range(5):
        a,b=rng.permutation(n)[:2*(n//2)].reshape(-1,2).T
        gains=2*(degrees[order[a]]-degrees[order[b]])*(distances[a]-distances[b])/(n-2)
        # The two endpoint shifts have joint L1 <= 2 even for small even n.
        # Use that same conservative upper bound on L2.
        yes=gains+rng.normal(0.,2/math.sqrt(2*(cost/5)),len(gains))>=0
        a,b=a[yes],b[yes]
        order[a],order[b]=order[b],order[a].copy()
    return order


def zcdp(n,edges,budget,rng):
    quarters={key:budget.limit*value for key,value in v2.FRACTIONS.items()}
    # The v2 height formula takes a Laplace budget. Match the standard
    # deviation of the Gaussian exploration query at this public cost proxy.
    height=v2.maximum_height(n,math.sqrt(4*quarters["count"]*.5))
    if height<1:
        raise ValueError("DER public geometry requires at least one quadtree level")
    levels=v2.count_level_budgets(height,quarters["count"]*.5)
    second=quarters["count"]*.5
    assert math.isclose(sum(levels)+second,quarters["count"])
    order=label_vertices(n,edges,quarters["label"],rng)
    inverse=np.empty(n,dtype=np.int64)
    inverse[order]=np.arange(n)
    coordinates=inverse[edges]
    original=np.zeros((n,n),dtype=np.uint8)
    original[coordinates[:,0],coordinates[:,1]]=1
    original[coordinates[:,1],coordinates[:,0]]=1
    prefix=np.zeros((n+1,n+1),dtype=np.int64)
    prefix[1:,1:]=np.cumsum(np.cumsum(original,axis=0,dtype=np.int64),axis=1,dtype=np.int64)
    queue=deque([((0,n,0,n),0,None)])
    leaves=[]
    def query(bounds,cost):
        return v2.rectangle_count(prefix,bounds)+budget.noise(rng,cost,2.,2.)
    def leave(bounds,level,first):
        if level<height:
            first=(levels[level]*first+second*query(bounds,second))/(levels[level]+second)
        x,y,a,b=bounds
        leaves.append((bounds,min((y-x)*(b-a),max(0.,first))))
    sparse=.8*n*n/4**height
    while queue:
        bounds,level,first=queue.popleft()
        point,_,_,_=v2.select_split(prefix,bounds,level+1,height,n,
                                     math.sqrt(8*quarters["partition"]/height),rng)
        if point is None:
            if first is None:
                raise ValueError("DER public geometry has no root split")
            leave(bounds,level,first)
            continue
        a,b,x,y=bounds
        r,c=point
        for child in ((a,r,x,c),(a,r,c,y),(r,b,x,c),(r,b,c,y)):
            lo,hi,start,stop=child
            area=(hi-lo)*(stop-start)
            count=query(child,levels[level+1])
            clipped=min(area,max(0.,count))
            if level+1==height or clipped/area>=.8 or clipped<sparse:
                leave(child,level+1,count)
            else:
                queue.append((child,level+1,count))
    del prefix
    synthetic=np.zeros_like(original)
    for bounds,count in leaves:
        a,b,x,y=bounds
        restored,_=v2.reconstruct_region(original,bounds,count,math.sqrt(8*quarters["arrangement"]),rng)
        synthetic[a:b,x:y]=restored
    upper=np.column_stack(np.nonzero(np.triu(synthetic,1)))
    result=np.sort(order[upper],axis=1)
    result=result[np.lexsort((result[:,1],result[:,0]))].astype(np.int32)
    stages=[
        dict(stage="labels_five_gaussian_rounds",cost=quarters["label"],l2=2),
        dict(stage="mirrored_gaussian_counts",cost=quarters["count"],l2=2,
             exploration_levels=levels,terminal_requery=second),
        dict(stage="split_EM",cost=quarters["partition"],br_width_per_level=math.sqrt(8*quarters["partition"]/height)),
        dict(stage="arrangement_EM",cost=quarters["arrangement"],br_width=math.sqrt(8*quarters["arrangement"]))]
    return result,dict(ledger=budget.ledger(stages),public_height=height)


def generate(n,edges,epsilon,mode,seed=42):
    edges=edges_checked(n,edges)
    budget=Budget(epsilon,mode)
    rng=private_rng()
    if mode=="zcdp":
        return zcdp(n,edges,budget,rng)
    # V2 uses np.random.default_rng(seed). Passing our private generator
    # preserves V2's draw order without a public or separately stored seed.
    # Detailed v2 diagnostics include true overlaps and never cross this API.
    result,_,internal=v2.generate(n,edges,epsilon=epsilon,seed=rng)
    ledger=budget.ledger([dict(stage=name,cost=cost) for name,cost in v2.stage_budgets(epsilon).items()])
    return result.astype(np.int32),dict(ledger=ledger,public_height=int(internal["height"]))
