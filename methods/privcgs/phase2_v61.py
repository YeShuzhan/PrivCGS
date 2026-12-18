"""V6.3.3 post-processing with a four-segment G0 homotopy."""
import time

import numpy as np


def target_q(q, y, degree, labels, core_size, k, eta, p_core, m_fused, *, is_core=None):
    if int(degree.sum()) != 2*m_fused:
        raise ArithmeticError("fused mass does not match the target degrees")
    if k<=1 or not m_fused:
        return q.copy(),dict(enabled=True,alpha_bar=1.,mu_hat=None,p_core=p_core,
                             target_core_volume_fraction=None)
    if is_core is None:
        # Older Releases only saved the core size. Retain their stable reconstruction.
        is_core=np.zeros(len(y),dtype=np.bool_)
        is_core[np.argsort(-y,kind="stable")[:core_size]]=True
    elif is_core.dtype!=np.bool_ or is_core.shape!=y.shape or np.count_nonzero(is_core)!=core_size:
        raise ValueError("invalid released core mask")
    volume_total=2.*m_fused
    vcore=int(degree[is_core].sum())
    share=vcore/volume_total
    d=degree[~is_core]
    a,b=np.triu_indices(k)
    diagonal=a==b
    mu=float(np.clip(q[diagonal].sum()/max(m_fused,1.),.5,1.))
    eligible=d>=1
    d=d[eligible]
    strength=np.exp(np.minimum(30.,eta*mu*d*(.5+.5*share)))
    retained=float(((1.-p_core)*vcore+np.dot(d,strength/(strength+k-1)))/volume_total)
    alpha=float(np.clip(retained,.65,1.))
    volume=np.bincount(labels,weights=degree,minlength=k)
    neutral=volume[a]*volume[b]/volume_total
    neutral[diagonal]/=2
    corrected=np.ascontiguousarray(neutral+(q-neutral)/(alpha*alpha),dtype=np.float64)
    return corrected,dict(enabled=True,alpha_bar=alpha,mu_hat=mu,p_core=p_core,
                          unclipped_alpha_bar=retained,target_core_volume_fraction=share,
                          qhat_negative_entries=int((corrected<0).sum()),
                          qhat_l2_change=float(np.linalg.norm(corrected-q)))


def calibrate_graph(target,labels,k,projected,q,seed,lo,hi,interval_status,native,check_degree,*,recovery=None,additive=None):
    midpoint=round((lo+hi)/2)
    goal=additive.target if additive is not None else min(midpoint,lo+.25*(hi-lo))
    trials=[]
    best=None
    output=None

    def ranking(row):
        t=row["triangles"]
        if additive is not None:
            return (not additive.hit(t), abs(t-goal), row["tau"])
        return (not lo<=t<=hi,t<lo,abs(t-goal),row["tau"])

    def evaluate(tau):
        nonlocal best,output
        beta=.95*min(tau,1.)
        alpha=.85*min(max(tau-1.,0.),1.)
        p_intra=min(max(tau-2.,0.),1.)
        p_global=max(tau-3.,0.)
        started=time.monotonic()
        if recovery is None:
            edges,stats=native.direct_g0(target,labels,k,projected,q,seed,beta,alpha,p_intra,p_global)
            edges=check_degree(edges,target)
            count=native.count_triangles(edges,target)
        else:
            from hh_fallback import RECOVERABLE, reason, exact_triangles
            from ohb_release import count_blocks

            failed_at = "DIRECT_NATIVE_FAILURE"
            try:
                edges,stats=native.direct_g0(target,labels,k,projected,q,seed,beta,alpha,p_intra,p_global)
                if stats.get("fallback_hh"):
                    failed_at = "DIRECT_NATIVE_FALLBACK_STATUS"
                    raise RuntimeError("direct G0 returned fallback_hh=True")
                failed_at = "DIRECT_GRAPH_VERIFICATION"
                edges=check_degree(edges,target)
            except RECOVERABLE as error:
                if failed_at == "DIRECT_GRAPH_VERIFICATION":
                    failed_at = "DIRECT_SIMPLICITY" if isinstance(error, ValueError) else "DIRECT_TARGET_DEGREE"
                edges = recovery.graph()
                stats = dict(fallback_hh=True, fallback_reason=reason(error, failed_at),
                             projected_count_l1=int(np.abs(count_blocks(edges, labels, k)-projected).sum()),
                             pass1_edges=None, pass1_fraction=None, residual_direct_edges=None,
                             aug_count=None, packed_intra_edges=None, packed_global_edges=None,
                             packing_block_volume_verified=None)
            count = exact_triangles(native, edges, target)
        row=dict(tau=tau,beta=beta,assort_alpha=alpha,p_intra=p_intra,p_global=p_global,
                 triangles=count,relative_error=abs(count-goal)/max(1,goal),
                 wall_seconds=time.monotonic()-started,realization=stats)
        trials.append(row)
        if best is None or ranking(row)<ranking(best):
            best,output=row,edges
        print(f"G0 tau={tau:.3f} beta={beta:.3f} alpha={alpha:.3f} "
              f"p_intra={p_intra:.3f} p_global={p_global:.3f} T={count} "
              f"target={goal} wall={row['wall_seconds']:.2f}s",flush=True)
        return count

    zero=evaluate(0.)
    reason=None
    if interval_status=="uninformative_interval":
        reason="uninformative_interval"
    elif additive is not None and additive.hit(zero):
        reason="inside_additive_band"
    elif additive is None and lo<=zero<=hi:
        reason="inside_closure_interval"
    elif additive is None and zero>=midpoint:
        reason="at_or_above_midpoint"
    else:
        for segment in range(1,5):
            low,high=float(segment-1),float(segment)
            if evaluate(high)<(goal if additive is not None else lo):
                continue
            for _ in range(3):
                if best["triangles"]==goal:
                    break
                middle=(low+high)/2
                if evaluate(middle)<goal:
                    low=middle
                else:
                    high=middle
            break

    endpoints=[row["triangles"] for row in trials if row["tau"].is_integer()]
    return output,best["realization"],dict(tau_star=best["tau"],beta_star=best["beta"],s_star=best["beta"],
        assort_alpha_star=best["assort_alpha"],p_intra_star=best["p_intra"],p_global_star=best["p_global"],
        raw_triangles=best["triangles"],triangle_goal=goal,
        midpoint_triangle_target=midpoint,closure_interval_status=interval_status,
        early_stop_reason=reason,interval=[lo,hi],relative_error=best["relative_error"],
        endpoint_triangles_nondecreasing=all(a<=b for a,b in zip(endpoints,endpoints[1:])),
        trials=trials)
