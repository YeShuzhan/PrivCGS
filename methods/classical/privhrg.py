"""Fixed-domain, typed-LCA PrivHRG with conditional finite-chain profiles."""
import math

import numpy as np

from common import Budget, edges_checked, private_rng
from privhrg_reference import Dendrogram, InternalEdges, Node


class RandomStream:
    def __init__(self,rng):
        self.rng=rng

    def uniform(self):
        return self.rng.random()


class FixedDendrogram(Dendrogram):
    def __init__(self,n,edges,rng):
        self.rng=RandomStream(rng)
        self.n=n
        self.labels=np.arange(n)
        self.adj=[set() for _ in range(n)]
        for u,v in edges:
            self.adj[u].add(v)
            self.adj[v].add(u)
        self.leaf=[Node(i,1,n=1,label=i,leaves={i}) for i in range(n)]
        self.internal=[Node(i) for i in range(n-1)]
        self.root=self.internal[0]
        # Public-domain random initial tree, independent of the edges.
        keys=rng.random(n-1)
        for node,key in zip(self.internal,keys):
            node.p=key
            if node is self.root:
                continue
            parent=self.root
            while True:
                side="L" if key<parent.p else "R"
                child=getattr(parent,side)
                if child is None:
                    setattr(parent,side,node)
                    node.M=parent
                    break
                parent=child
        pending=iter(rng.permutation(n))
        for node in self.internal:
            for side in ("L","R"):
                if getattr(node,side) is None:
                    child=self.leaf[next(pending)]
                    setattr(node,side,child)
                    child.M=node
        self._initialize(self.root)
        self.interns=InternalEdges(self.internal,self.rng)
        self.refresh()

    def common_ancestor(self,i,j):
        if i==j:
            raise ValueError("LCA is defined for distinct sampled endpoints")
        ancestors=set()
        node=self.leaf[i].M
        while node is not None:
            ancestors.add(node)
            node=node.M
        node=self.leaf[j].M
        while node not in ancestors:
            node=node.M
        return node

    def release_probabilities(self,budget,cost,rng):
        public_control=budget.epsilon/2
        layers=[self.root]
        while layers:
            node=layers.pop()
            if node.type==1:
                continue
            pairs=node.L.n*node.R.n
            volume=node.n*(node.n-1)//2
            if 1/(pairs*public_control)>=.05 and 1/(volume*public_control)>=.01:
                noisy=self.count_below(node)+budget.noise(rng,cost,1.,1.)
                self.set_below(node,float(np.clip(noisy/volume,0.,1.)))
            else:
                noisy=node.e+budget.noise(rng,cost,1.,1.)
                node.noisy_p=float(np.clip(noisy/pairs,0.,1.))
                layers.extend((node.L,node.R))

    def sample(self,rng):
        # Each possible pair belongs to exactly one LCA region. Draw the
        # identical Bernoulli model per region without scanning all pairs.
        from common import draw_without_replacement, report_graph
        pairs=[]
        for node in self.internal:
            left,right=np.asarray(sorted(node.L.leaves)),np.asarray(sorted(node.R.leaves))
            capacity=len(left)*len(right)
            count=rng.binomial(capacity,node.noisy_p)
            if count:
                slots=draw_without_replacement(rng,capacity,count)
                pairs.append(np.column_stack((left[slots//len(right)],right[slots%len(right)])))
        return report_graph(self.n,pairs)


def likelihood_sensitivity(n):
    largest=(n//2)*(n-n//2)
    return math.log(largest)-(largest-1)*math.log1p(-1/largest)


def generate(n,edges,epsilon,mode,seed=42,*,allow_conditional_chain=False,steps_per_node=3000):
    edges=edges_checked(n,edges)
    if n<3 or steps_per_node<1:
        raise ValueError("expected n>=3 and positive public chain length")
    if not allow_conditional_chain:
        raise ValueError("explicit opt-in required for the finite chain with conditional accounting")
    budget=Budget(epsilon,mode)
    half=budget.limit/2
    sensitivity=likelihood_sensitivity(n)
    # Worst-case likelihood change ranges from -Delta to +Delta across
    # possible trees. These bounds calibrate the ideal stationary law.
    em_scale=(math.sqrt(8*half) if mode=="zcdp" else half)/(2*sensitivity)
    rng=private_rng()
    tree=FixedDendrogram(n,edges,rng)
    for _ in range(steps_per_node*n):
        tree.move(em_scale)
    tree.release_probabilities(budget,half,rng)
    edges=tree.sample(np.random.default_rng(seed))
    ledger=budget.ledger([dict(stage="ideal_stationary_tree_EM",cost=half,
                              log_likelihood_sensitivity=sensitivity,logit_scale=em_scale),
                          dict(stage="disjoint_regions_count_release",cost=half,l1=1,l2=1)],
                         "conditional_on_exact_EM_tree_finite_author_chain_uncertified")
    return edges,dict(ledger=ledger,public_steps=steps_per_node*n,
                      end_to_end_privacy_established=False)
