from __future__ import annotations
from dataclasses import replace
from decimal import Decimal, localcontext, ROUND_FLOOR
from fractions import Fraction
from math import gcd, isfinite
from pathlib import Path
import hashlib, heapq, itertools, json, random, time
import numpy as np


def integerize_two_moments(p,logp,n,M,seed,output,progress):
    """Same free-basis design with only N and M; no wedge constraint/objective."""
    import tmmr
    started=time.perf_counter();K=len(p);allowed=np.isfinite(logp)
    pairs=[a for a in range(K-1) if all(allowed[a:a+2])]
    with localcontext() as context:
        context.prec=100
        x=[Decimal.from_float(float(v))*n for v in p];x0=x.copy()
        moment=lambda j:sum((v*(1 if j==0 else k) for k,v in enumerate(x)),Decimal(0))
        initial=[moment(0),moment(1)]
        fractional={k for k,v in enumerate(x) if v!=v.to_integral_value(rounding=ROUND_FLOOR)}
        initial_count=len(fractional)
        rng=random.Random(int.from_bytes(hashlib.sha256(('TMMR-freebasis-v2:'+str(seed)).encode()).digest(),'big'))
        order=sorted(fractional)
        previous={k:(order[i-1] if i else None) for i,k in enumerate(order)}
        following={k:(order[i+1] if i+1<len(order) else None) for i,k in enumerate(order)}
        heap=[];steps=0;roundoff=Decimal(0)
        def triple(k):
            ids=[]
            for _ in range(3):
                if k is None or k not in fractional:return None
                ids.append(k);k=following[k]
            return tuple(ids)
        def push(k):
            ids=triple(k)
            if ids:heapq.heappush(heap,(ids[-1]-ids[0],ids))
        for k in order:push(k)
        with (Path(output)/'TMMR_flight.jsonl').open('x') as log:
            while len(fractional)>2:
                while heap:
                    _,ids=heapq.heappop(heap)
                    if triple(ids[0])==ids:break
                else:raise ArithmeticError('two-moment active-triple heap empty')
                a,b,c=ids;direction=[b-c,c-a,a-b]
                divisor=gcd(*direction);direction=[v//divisor for v in direction]
                assert sum(direction)==sum(k*v for k,v in zip(ids,direction))==0
                plus=[];minus=[]
                for k,v in zip(ids,direction):
                    low=x[k].to_integral_value(rounding=ROUND_FLOOR);high=low+1
                    plus.append(((high-x[k])/v if v>0 else (x[k]-low)/(-v),k,high if v>0 else low))
                    minus.append(((x[k]-low)/v if v>0 else (high-x[k])/(-v),k,low if v>0 else high))
                tp,kp,bp=min(plus);tm,km,bm=min(minus);assert tp>0 and tm>0
                positive=Decimal(rng.getrandbits(256))/Decimal(1<<256)<tm/(tp+tm)
                step=tp if positive else -tm;chosen=kp if positive else km;desired=bp if positive else bm
                for k,v in zip(ids,direction):x[k]+=step*v
                roundoff=max(roundoff,abs(x[chosen]-desired));x[chosen]=desired;old_count=len(fractional)
                for k in ids:
                    if k in fractional and x[k]==x[k].to_integral_value(rounding=ROUND_FLOOR):
                        before,after=previous[k],following[k];fractional.remove(k)
                        if before is not None:following[before]=after
                        if after is not None:previous[after]=before
                        walk=before
                        for _ in range(2):
                            if walk is None:break
                            push(walk);walk=previous[walk]
                steps+=1;assert len(fractional)<old_count and steps<=max(0,initial_count-2)
                log.write(json.dumps(dict(step=steps,ids=ids,direction=direction,remaining_fractional=len(fractional),positive=positive))+'\n')
                if steps%128==0:
                    log.flush();progress(dict(stage='TWO_MOMENT_FLIGHT',steps=steps,remaining_fractional=len(fractional)))
        drift=[moment(j)-initial[j] for j in range(2)]
        assert all(abs(v)<=Decimal('1e-65')*(1+abs(initial[j])) for j,v in enumerate(drift))
        floor_hist=[int(v.to_integral_value(rounding=ROUND_FLOOR)) for v in x]
        N0=sum(floor_hist);M0=sum(k*v for k,v in enumerate(floor_hist))
        loss0=sum((Decimal(v)-x0[k])**2 for k,v in enumerate(floor_hist))
        best=None;candidate_count=0;feasible=0
        if not fractional and N0==n and M0==M:
            best=((loss0,-1,()),None,[],(),(),None)
        for a in pairs:
            ids=(a,a+1);outside=sorted(fractional-set(ids))
            for bits in itertools.product((0,1),repeat=len(outside)):
                candidate_count+=1
                N=n-N0+sum(floor_hist[k] for k in ids)-sum(bits)
                mass=M-M0+sum(k*floor_hist[k] for k in ids)-sum(k*b for k,b in zip(outside,bits))
                q=mass-a*N
                if N<0 or not 0<=q<=N:continue
                counts=(N-q,q);feasible+=1
                loss=loss0+sum((Decimal(c)-x0[k])**2-(Decimal(floor_hist[k])-x0[k])**2 for k,c in zip(ids,counts))+sum((Decimal(floor_hist[k]+b)-x0[k])**2-(Decimal(floor_hist[k])-x0[k])**2 for k,b in zip(outside,bits))
                key=(loss,a,bits)
                if best is None or key<best[0]:best=(key,a,outside,bits,counts,None)
        if best is None:
            raise tmmr.MethodBoundary(dict(status='TWO_MOMENT_LANDING_BOUNDARY',reason='No nonnegative adjacent-pair landing in the finite class',global_infeasibility_claim=False,steps=steps,seconds=time.perf_counter()-started))
        key,a,outside,bits,counts,_=best;histogram=np.asarray(floor_hist,dtype=np.int64)
        for k,b in zip(outside,bits):histogram[k]+=b
        if a is not None:histogram[a:a+2]=counts
        assert np.all(histogram>=0) and not np.any(histogram[~allowed])
        assert sum(map(int,histogram))==n and sum(k*int(v) for k,v in enumerate(histogram))==M
        # W is computed only after the landing decision, for diagnostics.
        W=sum(k*(k-1)//2*int(v) for k,v in enumerate(histogram))
        Wp=sum(Decimal(k*(k-1)//2)*v for k,v in enumerate(x0))
        certificate=dict(status='LANDED',N=n,M=M,W_p=float(Wp),W_p_decimal=str(Wp),W_landing=W,W_error=float(Decimal(W)-Wp),
            constrained_moments=['node_count','total_degree'],wedge_constraint=False,wedge_objective=False,
            basis=a,basis_counts=list(counts),residual_bins=outside,residual_ceil_bits=list(bits),steps=steps,initial_fractional=initial_count,
            remaining_fractional=len(fractional),pivots=0,landing_candidates=candidate_count,feasible_landing_candidates=feasible,
            squared_histogram_distortion=str(key[0]),flight_moment_drift=list(map(str,drift)),max_decimal_boundary_roundoff=str(roundoff),
            finite_log_underflow_bins=int(np.sum(allowed&(p==0))),seconds=time.perf_counter()-started,
            optimality_scope='Adjacent-pair and residual floor-ceil class; histogram loss only',
            unbiasedness='Ideal flight only; deterministic landing and unchanged graphical repair are not unbiased')
        return histogram,certificate
