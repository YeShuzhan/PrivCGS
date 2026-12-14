"""Sparse LP block projection with exact degree-volume rounding."""
import time
from collections import deque
import math

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csr_matrix, hstack


def block_system(target, labels, k):
    n=len(target)
    assert target.shape==labels.shape==(n,) and 1<=k<=n
    assert n>0 and np.all((0<=labels)&(labels<k))
    size=np.bincount(labels,minlength=k)
    # Graph degrees and their accumulated volumes are below 2**53 here.
    assert np.all(target>=0) and int(target.sum())<2**53
    volume=np.bincount(labels,weights=target,minlength=k).astype(np.int64)
    a,b=np.triu_indices(k)
    caps=np.empty((k,k),dtype=np.int64)
    for j in range(k):
        limits=np.maximum(size[j]-(labels==j),0)
        caps[:,j]=np.bincount(labels,weights=np.minimum(target,limits),minlength=k).astype(np.int64)
    upper=np.minimum(np.minimum(caps[a,b],caps[b,a]),size[a]*size[b])
    same=a==b
    upper[same]//=2
    ids=np.arange(len(a))
    incidence=csr_matrix((np.ones(2*len(a)),(np.r_[a,b],np.r_[ids,ids])),shape=(k,len(a)))
    lookup=np.zeros((k,k),dtype=np.intp)
    lookup[a,b]=lookup[b,a]=ids
    return size,volume,upper,incidence,lookup,a,b


class ProjectionError(ArithmeticError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def check_counts(block, upper, incidence, volume):
    if (block.shape != upper.shape or block.dtype.kind not in "iu" or
            not np.all((0 <= block) & (block <= upper)) or
            not np.array_equal(incidence @ block, volume) or
            2 * int(block.sum()) != int(volume.sum())):
        raise ProjectionError("INTEGER_VERIFICATION",
                              "integer block capacities, total mass or exact degree volumes failed")


def round_half_integral(fractional, center, observed, upper, incidence, volume, lookup, a,b):
    k=len(volume)
    x2=np.rint(fractional*2).astype(np.int64)
    assert np.max(np.abs(fractional*2-x2),initial=0)<1e-6
    assert np.array_equal(incidence@x2,2*volume)
    assert np.all((x2>=0)&(x2<=2*upper))
    diagonal=lookup[np.arange(k),np.arange(k)]
    neighbors=[set() for _ in range(k)]
    for i,j in zip(a[(x2%2==1)&(a!=b)], b[(x2%2==1)&(a!=b)]):
        neighbors[i].add(int(j))
        neighbors[j].add(int(i))
    if any(len(row)%2 for row in neighbors):
        # Exact doubled integer volumes imply even degree in the fractional
        # off-diagonal support. A fractional forest cannot survive this check.
        raise ProjectionError("HALF_INTEGRAL_ROUNDING", "fractional support has a leaf under integer degree volumes")
    cycle_sums=dict(even_cycles=0,odd_cycles=0,virtual_diagonals=0,direct_parity_pairs=0,
                    two_hop_parity_pairs=0,longer_parity_pairs=0)
    def cost(ids, steps):
        end=(x2[ids]+steps)/2
        old=x2[ids]/2
        return (float((abs(end-center[ids])-abs(old-center[ids])).sum()),
                float((abs(end-observed[ids])-abs(old-observed[ids])).sum()))
    for start in range(k):
        while neighbors[start]:
            path=[start]
            pos={start:0}
            while True:
                u=path[-1]
                choices=neighbors[u]-({path[-2]} if len(path)>1 else set())
                v=min(choices)
                if v in pos:
                    cycle=np.array(path[pos[v]:],dtype=np.intp)
                    break
                pos[v]=len(path)
                path.append(v)
            edges=lookup[cycle,np.roll(cycle,-1)]
            for i,j in zip(cycle,np.roll(cycle,-1)):
                neighbors[i].remove(j)
                neighbors[j].remove(i)
            signs=np.where(np.arange(len(cycle))%2,-1,1)
            if len(cycle)%2==0:
                step=min((signs,-signs),key=lambda step:cost(edges,step))
                x2[edges]+=step
                cycle_sums["even_cycles"]+=1
                continue
            choices=[]
            for j,u in enumerate(cycle):
                ring=np.r_[edges[j:],edges[:j]]
                diag=diagonal[u]
                ids=np.r_[ring,diag]
                for sign in (1,-1):
                    step=np.r_[signs*sign,-sign]
                    next_diag=x2[diag]-sign
                    violation=int(next_diag<0 or next_diag>2*upper[diag])
                    choices.append((violation,cost(ids,step),int(u),sign,ids,step))
            invalid,_,_,_,ids,step=min(choices,key=lambda t:t[:4])
            x2[ids]+=step
            cycle_sums["odd_cycles"]+=1
            cycle_sums["virtual_diagonals"]+=invalid
    assert not np.any((x2%2==1)&(a!=b))
    pending=set(np.where(x2[diagonal]%2==1)[0].tolist())
    assert len(pending)%2==0
    cycle_sums["initial_half_diagonals"]=len(pending)

    def changes(source, sink, path, sign):
        ids=np.r_[diagonal[source],lookup[path[:-1],path[1:]],diagonal[sink]]
        step=np.r_[-sign,2*sign*np.where(np.arange(len(path)-1)%2,-1,1),
                   -sign*(-1)**(len(path)-2)]
        if np.all((x2[ids]+step>=0)&(x2[ids]+step<=2*upper[ids])):
            return ids,step
        return None

    def offer(best,u,v,path,sign):
        option=changes(u,v,path,sign)
        if option is None:
            return best
        ids,step=option
        value=(cost(ids,step),len(path),u,v,tuple(path),sign)
        return (value,ids,step) if best is None or value<best[0] else best

    while pending:
        best=None
        nodes=sorted(pending)
        # Try direct off-diagonal moves first, minimizing incremental L1 cost.
        for i,u in enumerate(nodes):
            for v in nodes[i+1:]:
                for sign in (1,-1):
                    best=offer(best,u,v,np.array([u,v]),sign)
        if best is None or best[0][0][0] > 0:
            for i,u in enumerate(nodes):
                for v in nodes[i+1:]:
                    for sign in (1,-1):
                        for middle in range(k):
                            if middle not in (u,v):
                                best=offer(best,u,v,np.array([u,middle,v]),sign)
        if best is None:
            # Rare capacity obstruction. Search a longer simple alternating
            # residual path with the same balanced interior and endpoint rule.
            for i,u in enumerate(nodes):
                for sign0 in (1,-1):
                    if not 0<=x2[diagonal[u]]-sign0<=2*upper[diagonal[u]]:
                        continue
                    queue=deque([((u,),sign0)])
                    seen={(u,sign0)}
                    while queue:
                        path,sign=queue.popleft()
                        here=path[-1]
                        for v in range(k):
                            if v in path or not 0<=x2[lookup[here,v]]+2*sign<=2*upper[lookup[here,v]]:
                                continue
                            trial=path+(v,)
                            if v in pending and v!=u:
                                best=offer(best,u,v,np.array(trial),sign0)
                            state=(v,-sign)
                            if state not in seen:
                                seen.add(state)
                                queue.append((trial,-sign))
        if best is None:
            raise ProjectionError("PARITY_PATH_SEARCH", "no capacity-feasible alternating parity repair")
        key,ids,step=best
        _,length,u,v,_,_=key
        x2[ids]+=step
        pending.remove(u)
        pending.remove(v)
        cycle_sums["direct_parity_pairs" if length==2 else
                   "two_hop_parity_pairs" if length==3 else "longer_parity_pairs"]+=1
    assert not np.any(x2%2)
    block=x2//2
    check_counts(block,upper,incidence,volume)
    return block,cycle_sums


def project_blocks_fast(target, labels, k, observed):
    tick=time.monotonic()
    size,volume,upper,incidence,lookup,a,b=block_system(target,labels,k)
    prep=time.monotonic()-tick
    assert observed.shape==upper.shape and np.isfinite(observed).all()
    p=len(upper)
    center=np.clip(np.rint(observed),0,upper).astype(np.int64)
    model=hstack((incidence,-incidence),format="csc")
    rhs=volume-incidence@center
    limit=np.r_[upper-center,center]
    objective=np.ones(2*p)
    tick=time.monotonic()
    try:
        result=linprog(objective,A_eq=model,b_eq=rhs,bounds=np.c_[np.zeros(2*p),limit],
                       method="highs-ds")
    except Exception as error:
        raise ProjectionError("LP_EXCEPTION", f"{type(error).__name__}: {error}") from error
    lp_sec=time.monotonic()-tick
    if not result.success:
        raise ProjectionError("LP_SOLVER_FAILURE", f"block relaxation failed: {result.message}")
    if (result.x is None or np.shape(result.x)!=(2*p,) or
            not np.isfinite(result.x).all() or result.fun is None or not np.isfinite(result.fun)):
        raise ProjectionError("LP_NONFINITE", "missing or non-finite block LP solution")
    rounded_base=center+result.x[:p]-result.x[p:]
    tick=time.monotonic()
    try:
        block,rounds=round_half_integral(rounded_base,center,observed,upper,incidence,volume,lookup,a,b)
    except ProjectionError:
        raise
    except (AssertionError, ArithmeticError, ValueError, RuntimeError) as error:
        raise ProjectionError("HALF_INTEGRAL_ROUNDING", str(error) or type(error).__name__) from error
    check_counts(block,upper,incidence,volume)
    rounding_sec=time.monotonic()-tick
    l1=float(np.abs(block-center).sum())
    lower=float(result.fun)
    gap=max(0.,l1-lower)
    denominator=max(1.,lower)
    # Integer L1 has fixed parity because every feasible block sum is m.
    parity=int(target.sum()//2-center.sum())%2
    certified=int(math.ceil(lower-1e-7))
    certified+=(parity-certified)%2
    if l1 < certified:
        raise ProjectionError("INTEGER_VERIFICATION", "projected cost violates the validated integer lower bound")
    report=dict(status="EXACT_INTEGER_CAPACITY_AND_VOLUME",objective="L1 to clipped rounded q0",
                block_counts=block.tolist(),capacities=upper.tolist(),community_sizes=size.tolist(),
                volumes=volume.tolist(),q0=center.tolist(),projected_l1=l1,
                observed_l1=float(np.abs(block-observed).sum()),
                projected_l2=float(np.linalg.norm(block-observed)),lp_l1_lower=lower,
                lp_l1_gap=gap,lp_l1_relative_gap=gap/denominator,
                gap_under_point_zero_five_percent=gap/denominator<.0005,
                parity_integer_lower=certified, parity_certified_optimal=l1==certified,
                matrix_seconds=prep,lp_seconds=lp_sec,rounding_seconds=rounding_sec,
                lp_iterations=int(result.nit),parity=rounds)
    return block,report


def exact_center_milp(target,labels,k,observed):
    _,volume,upper,incidence,_,_,_=block_system(target,labels,k)
    center=np.clip(np.rint(observed),0,upper).astype(np.int64)
    p=len(upper)
    model=hstack((incidence,-incidence),format="csc")
    result=milp(np.ones(2*p),integrality=np.ones(2*p),bounds=Bounds(np.zeros(2*p),np.r_[upper-center,center]),
                constraints=LinearConstraint(model,volume-incidence@center,volume-incidence@center),
                options={"mip_rel_gap":0.})
    if not result.success:
        raise ArithmeticError(result.message)
    x=np.rint(result.x).astype(np.int64)
    block=center+x[:p]-x[p:]
    check_counts(block,upper,incidence,volume)
    return float(np.abs(block-center).sum())
