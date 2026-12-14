"""Exact sparse joint simulation of independent thresholding and noisy mass."""
import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr
from scipy.stats import laplace

from common import Budget, capacity, edges_checked, private_rng, ranks, reconcile, sample_complement, unrank


def tail(mode, theta, scale, value):
    x=(theta-value)/scale
    return float(ndtr(-x) if mode=="zcdp" else laplace.sf(x))


def threshold(mode, total, target, scale):
    if target==0:
        return math.inf
    if target==total:
        return -math.inf
    if mode=="pure":
        # Zero and one entries have the same left or right exponential tail
        # outside [0,1]. Evaluate the middle quadratic in the log domain.
        a,b=float(total-target),float(target)
        if a>=b*math.exp(-1/scale):
            at_zero=.5*(a-b*math.exp(-1/scale))
        else:
            at_zero=-.5*(b*math.exp(-1/scale)-a)
        at_one=.5*(a*math.exp(-1/scale)-b)
        if at_zero<0:
            return scale*(math.log(2*a)-np.logaddexp(math.log(a),math.log(b)-1/scale))
        if at_one>0:
            return scale*(np.logaddexp(math.log(a),math.log(b)+1/scale)-math.log(2*b))
        return .5*(1+scale*(math.log(a)-math.log(b)))
    def equation(theta):
        return (total-target)*tail(mode,theta,scale,0)-target*tail(mode,-theta,scale,-1)
    radius=max(1.,scale)
    while equation(-radius)<0 or equation(1+radius)>0:
        radius*=2
    return brentq(equation,-radius,1+radius)


def generate(n, edges, epsilon, mode, seed=42, *, mass_fraction=None):
    edges=edges_checked(n,edges)
    budget=Budget(epsilon,mode)
    if mass_fraction is None:
        mass_fraction=min(.1,.5*epsilon)/epsilon
    if not 0.<mass_fraction<1.:
        raise ValueError("mass_fraction must be in (0,1)")
    mass=budget.limit*mass_fraction
    filt=budget.limit-mass
    noise=private_rng()
    post=np.random.default_rng(seed)
    total=capacity(n)
    target=int(np.clip(np.rint(len(edges)+budget.noise(noise,mass,1.,1.)),0,total))
    scale=1/math.sqrt(2*filt) if mode=="zcdp" else 1/filt
    theta=threshold(mode,total,target,scale)
    # Every original one contributes exactly one independent threshold bit.
    # Symmetry of zero entries gives Binomial + a uniform complement subset.
    raw=np.sort(ranks(n,edges))
    observed=raw[noise.random(len(raw))<tail(mode,theta,scale,1)]
    zeros=noise.binomial(total-len(raw),tail(mode,theta,scale,0))
    unobserved=sample_complement(noise,total,raw,int(zeros))
    selected=np.concatenate((observed,unobserved))
    # Reconciliation gets only thresholded synthetic support.
    out=unrank(n,reconcile(n,selected,target,post))
    ledger=budget.ledger([dict(stage="mass",cost=mass,l1=1,l2=1),
                          dict(stage="entrywise_threshold",cost=filt,l1=1,l2=1)])
    return out,dict(ledger=ledger,dp_mass=target)
