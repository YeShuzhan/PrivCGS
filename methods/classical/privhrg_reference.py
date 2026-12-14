"""Python translation of Xiao/Clauset PrivHRG, GPL-2.0-or-later.

Derived from kaseyxiao/privHRG commit 74e0a7b0666a6ca7851d4eef2ef6fa4b1d3a7ccf,
Copyright Aaron Clauset 2005-2009; modifications Xiao Qian 2014.
Independent zCDP-calibrated Gaussian research variant of frozen Python V3.
Not end-to-end certified: finite MCMC, private node mapping and arithmetic remain unresolved.
V2 preserves the author's untyped leaf/internal ancestor-index behavior.
The separately frozen V1 had used the mathematical LCA instead.
Deterministic stream injection is a TEST convention, not original OS seeding.
"""
from dataclasses import dataclass
import math
import time
import numpy as np


class StreamFactory:
    def __init__(self, seed=42):
        self.next_seed = int(seed)
        self.streams = []

    def new(self):
        stream = MT(self.next_seed)
        self.next_seed += 1
        self.streams.append(stream)
        return stream


class MT:
    """Author randExc: a SINGLE uint32 / 2**32, not numpy random_sample."""
    def __init__(self, seed):
        self.seed = int(seed)
        self.rng = np.random.RandomState(seed)
        self.draws = 0

    def uniform(self):
        self.draws += 1
        return int(self.rng.randint(0, 2**32, dtype=np.uint32)) / 4294967296.0


@dataclass(eq=False)
class Node:
    index: int
    type: int = 0
    n: int = 0
    e: int = 0
    p: float = 0.
    logL: float = 0.
    noisy_p: float = 0.
    label: int = -1
    L: object = None
    R: object = None
    M: object = None
    leaves: object = None


class InternalEdges:
    def __init__(self, nodes, stream):
        self.rng = stream
        self.edges = []
        self.lookup = {}
        for x in nodes:
            for side in ('L', 'R'):
                y = getattr(x, side)
                if y.type == 0:
                    self.lookup[x.index, side] = len(self.edges)
                    self.edges.append([x.index, y.index, side])

    def random_edge(self):
        return tuple(self.edges[int(len(self.edges)*self.rng.uniform())])

    def swap(self, x, sx, y, sy):
        a = self.lookup.get((x,sx))
        b = self.lookup.get((y,sy))
        if a is not None and b is not None:
            self.edges[a][1], self.edges[b][1] = self.edges[b][1], self.edges[a][1]
        elif a is not None:
            del self.lookup[x,sx]
            self.lookup[y,sy] = a
            self.edges[a][0], self.edges[a][2] = y, sy
        elif b is not None:
            del self.lookup[y,sy]
            self.lookup[x,sx] = b
            self.edges[b][0], self.edges[b][2] = x, sx


def quicksort(array, left, right):
    # Author partition order retained including equal 32-bit random keys.
    if right <= left:
        return
    pivot = array[left]
    array[left], array[right] = array[right], array[left]
    stored = left
    for i in range(left, right):
        if array[i][0] <= pivot[0]:
            array[stored], array[i] = array[i], array[stored]
            stored += 1
    array[stored], array[right] = array[right], array[stored]
    quicksort(array,left,stored-1)
    quicksort(array,stored+1,right)


def probability_likelihood(e, total):
    p = e / total
    return p, 0. if e == 0 or e == total else e*math.log(p)+(total-e)*math.log(1.-p)


class Dendrogram:
    def __init__(self, rows, streams, rho_edge):
        if not math.isfinite(rho_edge) or rho_edge<=0:
            raise ValueError('positive finite conditional rho_edge required')
        self.gaussian_sigma=1./math.sqrt(2*rho_edge)
        self.gaussian_query_count=0
        self.streams = streams
        self.rng = streams.new()  # C++ dendro member constructed before readPairsFile.
        self.labels = []
        mapping = {}
        for a,b in rows:
            if a == b:
                continue
            for v in (a,b):
                if v not in mapping:
                    mapping[v] = len(self.labels)
                    self.labels.append(v)
        self.n = len(self.labels)
        if self.n < 3:
            raise ValueError('author MCMC requires at least 3 incident vertices')
        self.adj = [set() for _ in range(self.n)]
        for a,b in rows:
            if a != b:
                a,b = mapping[a],mapping[b]
                self.adj[a].add(b)
                self.adj[b].add(a)
        self.leaf = [Node(i,1,n=1,label=i,leaves={i}) for i in range(self.n)]
        self.internal = [Node(i) for i in range(self.n-1)]
        self.root = self.internal[0]
        self.edge_rng = streams.new()  # C++ interns construction inside buildDendrogram.
        for node in self.internal:
            node.p = self.rng.uniform()
            if node is self.root:
                continue
            parent = self.root
            while True:
                side = 'L' if node.p < parent.p else 'R'
                child = getattr(parent,side)
                if child is None:
                    setattr(parent,side,node)
                    node.M=parent
                    break
                parent=child
        perm=[(self.rng.uniform(),i) for i in range(self.n)]
        quicksort(perm,0,len(perm)-1)
        k=0
        for node in self.internal:
            for side in ('L','R'):
                if getattr(node,side) is None:
                    child=self.leaf[perm[k][1]]
                    setattr(node,side,child)
                    child.M=node
                    child.p=node.p + (-1e-13 if side=='L' else 1e-13)
                    k+=1
        # Same exact integer counts as author root-path allocation, different storage.
        self._initialize(self.root)
        self.interns = InternalEdges(self.internal,self.edge_rng)
        self.refresh()

    def _initialize(self,node):
        if node.type==1:
            return
        self._initialize(node.L)
        self._initialize(node.R)
        node.leaves=node.L.leaves | node.R.leaves
        node.n=len(node.leaves)
        node.label=min(node.leaves)
        node.e=self.edge_count(node.L,node.R)
        if node.L.label>node.label:
            node.L,node.R=node.R,node.L

    def edge_count(self,a,b):
        left,right=a.leaves,b.leaves
        if len(left)>len(right):
            left,right=right,left
        return sum(len(self.adj[v] & right) for v in left)

    def refresh(self):
        self.L=0.
        for node in self.internal:
            node.p,node.logL=probability_likelihood(node.e,node.L.n*node.R.n)
            self.L+=node.logL

    def swap(self,x,sx,y,sy):
        self.interns.swap(x.index,sx,y.index,sy)
        a,b=getattr(x,sx),getattr(y,sy)
        setattr(x,sx,b)
        setattr(y,sy,a)
        b.M=x
        a.M=y

    def move(self,T):
        xi,yi,side=self.interns.random_edge()
        x,y=self.internal[xi],self.internal[yi]
        alpha=self.rng.uniform()<.5
        if side=='L':
            i,j,k=y.L,y.R,x.R
            a,b=(i,k) if alpha else (j,k)
            other=j if alpha else i
        else:
            i,j,k=x.L,y.L,y.R
            a,b=(i,k) if alpha else (i,j)
            other=j if alpha else k
        ny=a.n+b.n
        ey=self.edge_count(a,b)
        py,ly=probability_likelihood(ey,a.n*b.n)
        ex=x.e+y.e-ey
        px,lx=probability_likelihood(ex,ny*other.n)
        delta=(lx-x.logL)+(ly-y.logL)
        if not (delta>0. or self.rng.uniform()<math.exp(T*delta)):
            return 0.,False
        if side=='L' and alpha:
            self.swap(x,'R',y,'R')
        elif side=='L':
            self.swap(y,'L',y,'R')
            self.swap(x,'R',y,'R')
            self.swap(x,'L',x,'R')
            if y.R.label<y.L.label:
                self.swap(y,'L',y,'R')
            y.label=y.L.label
        elif alpha:
            self.swap(x,'L',x,'R')
            self.swap(y,'L',x,'R')
            y.label=x.label
        else:
            self.swap(x,'L',x,'R')
            self.swap(x,'R',y,'R')
            self.swap(y,'L',y,'R')
            y.label=x.label
        y.n=ny
        y.leaves=y.L.leaves|y.R.leaves
        x.e,y.e=ex,ey
        x.p,y.p=px,py
        x.logL,y.logL=lx,ly
        self.L+=delta
        assert x.label<=x.L.label and y.label<=y.L.label
        return delta,True

    def count_below(self,node):
        if node.type==1:
            return 0
        return node.e+self.count_below(node.L)+self.count_below(node.R)

    def set_below(self,node,p):
        if node.type==0:
            node.noisy_p=p
            self.set_below(node.L,p)
            self.set_below(node.R,p)

    def noisy_probabilities(self,epsilon,control=True):
        rng=self.streams.new()  # Retain the author's probability-noise stream slot.
        def noise():
            self.gaussian_query_count+=1
            return self.gaussian_sigma*standard_normal(rng)
        def visit(node):
            if node.type==1:
                return
            pairs=node.L.n*node.R.n
            total=node.n*(node.n-1)//2
            if control and 1./(pairs*epsilon)>=.05 and 1./(epsilon*total)>=.01:
                self.set_below(node,(self.count_below(node)+noise())/total)
            else:
                node.noisy_p=(node.e+noise())/pairs
                visit(node.L)
                visit(node.R)
        visit(self.root)

    def common_ancestor(self,i,j):
        # Fidelity to author's findCommonAncestor/reversePathToRoot:
        # paths INCLUDE the leaf, and equality compares untyped integer indices.
        # A leaf/internal index collision may return a non-LCA internal node.
        # Preserve that observed author behavior; do not silently correct it.
        paths=[]
        for leaf_index in (i,j):
            path=[]
            node=self.leaf[leaf_index]
            while node is not None:
                path.append(node.index)
                node=node.M
            paths.append(path[::-1])
        last=None
        for a,b in zip(*paths):
            if a!=b:
                break
            last=self.internal[a]
        return last

    def generate(self,epsilon,control=True):
        phase_start=time.perf_counter()
        if epsilon:
            self.noisy_probabilities(epsilon,control)
        probability_seconds=time.perf_counter()-phase_start
        phase_start=time.perf_counter()
        edges=[]
        for i in range(self.n):
            for j in range(i+1,self.n):
                node=self.common_ancestor(i,j)
                probability=node.noisy_p if epsilon else node.p
                if self.rng.uniform()<probability:
                    edges.append(tuple(sorted((self.labels[i],self.labels[j]))))
        result=sorted(edges)
        self.last_generation_timings=dict(probability_release_seconds=probability_seconds,
            edge_sampling_seconds=time.perf_counter()-phase_start)
        return result

    def snapshot(self):
        return [dict(index=x.index,left=[x.L.index,x.L.type],right=[x.R.index,x.R.type],e=x.e,n=x.n,p=x.p)
                for x in self.internal]


def temperature(n,epsilon_hrg):
    if not epsilon_hrg:
        return 1.
    pairs=math.ceil(n/2.)*math.floor(n/2.)
    p=1./pairs
    delta=abs(math.log(p)+(pairs-1)*math.log(1-p))
    return epsilon_hrg/(2*delta)


def convergence(check,n):
    if len(check)<5:
        return False
    last=check[-5:]
    return sum(v>.05*n for v in last)==0 and sum(v<.02*n for v in last)>=4


def _author_chain_single(rows,epsilon_hrg,epsilon_edge,seed,rho_edge):
    """Author default stopping, returning only the first graph; clocks exclude files.

    Deterministic per-object seed injection is a declared audit convention.
    Public seeds are NOT suitable for a privacy-protected production release.
    """
    start=time.perf_counter()
    streams=StreamFactory(seed)
    tree=Dendrogram(rows,streams,rho_edge)
    build_seconds=time.perf_counter()-start
    setup_start=time.perf_counter()
    T=temperature(tree.n,epsilon_hrg)
    t=1
    new_mean=-1e49
    check=[]
    setup_seconds=time.perf_counter()-setup_start
    t0=time.perf_counter()
    while True:
        old_mean=new_mean
        new_mean=0.
        for _ in range(65536):
            tree.move(T)
            new_mean+=tree.L
            t+=1
        tree.refresh()
        check.append(abs(new_mean-old_mean)/65536)
        if (convergence(check,tree.n) and t>1000*tree.n) or t>3000*tree.n or t>=max(100000000,1000*tree.n):
            break
    fitting_seconds=time.perf_counter()-t0
    t0=time.perf_counter()
    sample_rng=streams.new()
    t=1
    output=[]
    while len(output)<1:
        for _ in range(65536):
            tree.move(T)
            if t>100*tree.n and sample_rng.uniform()<4./tree.n:
                before=time.perf_counter()
                graph=tree.generate(epsilon_edge)
                output.append(dict(edges=graph,log_likelihood=tree.L,sampling_step=t,
                    probability_and_graph_seconds=time.perf_counter()-before))
                if len(output)>=1:
                    break
            t+=1
        tree.refresh()
    sampling_seconds=time.perf_counter()-t0
    phases=tree.last_generation_timings
    stable=convergence(check,tree.n) and len(check)*65536+1>1000*tree.n
    return output,dict(build_seconds=build_seconds,setup_seconds=setup_seconds,
        fitting_seconds=fitting_seconds,sampling_seconds=sampling_seconds,
        probability_release_seconds=phases['probability_release_seconds'],
        edge_sampling_seconds=phases['edge_sampling_seconds'],
        sampling_chain_seconds=sampling_seconds-sum(phases.values()),
        algorithm_internal_seconds=build_seconds+setup_seconds+fitting_seconds+sampling_seconds,
        n_nodes=tree.n,n_edges=sum(map(len,tree.adj))//2,
        fitting_steps=65536*len(check),maximum_steps_n=3000,
        stopping_reason='heuristic_met' if stable else 'maximum_steps_not_stability',
        output_count=1,epsilon_hrg=epsilon_hrg,epsilon_edge_control=epsilon_edge,
        gaussian_query_count=tree.gaussian_query_count,gaussian_count_sigma=tree.gaussian_sigma,
        convergence_window_differences=check,streams=[dict(seed=s.seed,draws=s.draws) for s in streams.streams],
        seed=seed,privacy_certified=False,python_port_validation='see separate oracle validation; not inferred from execution')


def standard_normal(stream):
    """Research-only finite-precision Box-Muller, no truncation or clipping."""
    midpoint=.5/4294967296.
    u1=stream.uniform()+midpoint
    u2=stream.uniform()+midpoint
    return math.sqrt(-2*math.log(u1))*math.cos(2*math.pi*u2)


def budget_plan(epsilon, delta=1e-5):
    """Conditional calibration, NOT a certificate for the finite author chain."""
    if isinstance(epsilon,bool) or not math.isfinite(epsilon) or epsilon<=0:
        raise ValueError('epsilon must be finite and positive')
    if isinstance(delta,bool) or not math.isfinite(delta) or not 0<delta<1:
        raise ValueError('delta must lie strictly between zero and one')
    log_delta=-math.log(delta)
    rho=(epsilon/(math.sqrt(log_delta+epsilon)+math.sqrt(log_delta)))**2
    if not math.isfinite(rho) or rho<=0:
        raise ValueError('rho not representable as a positive finite float')
    rho_h=rho*.5
    rho_e=rho*.5
    sigma=1./math.sqrt(2*rho_e)
    if not math.isfinite(sigma) or epsilon/2==0 or not math.isfinite(1./(epsilon/2)):
        raise ValueError('budget too small for finite noise/control parameters')
    return dict(epsilon_target=epsilon,delta=delta,rho_total=rho,
        rho_hrg=rho_h,rho_edge=rho_e,rho_hrg_fraction=.5,rho_edge_fraction=.5,
        epsilon_hrg_assuming_exact_EM=math.sqrt(2*rho_h),
        edge_count_L2_sensitivity=1.,gaussian_count_sigma=sigma,
        epsilon_edge_control=epsilon/2,
        er_control_policy='unchanged author tests using public epsilon_target/2; this is not a separate privacy allocation',
        epsilon_from_rho=rho+2*math.sqrt(rho*log_delta),
        releases=1,end_to_end_zcdp_certified=False,
        conditional_statement='fixed public vertex mapping; exactly private tree; disjoint count regions; ideal Gaussian; only graph released',
        unresolved=['finite MCMC exact-EM sampling not certified',
                    'input-derived node universe and first-seen label mapping not public by construction',
                    'finite-precision Gaussian and public deterministic seed are research-only',
                    'audit logs/timings/true likelihood/counts are not privacy-protected outputs'])


def require_end_to_end_certificate():
    raise RuntimeError('End-to-end zCDP is NOT certified. Preserved finite author MCMC and input-derived node mapping need a separate authorized solution.')


def generate_one(rows, epsilon, seed=42, delta=1e-5):
    """One research graph; fixed rho 50/50, Gaussian counts, original author chain."""
    begin=time.perf_counter()
    plan=budget_plan(epsilon,delta)
    if isinstance(seed,bool) or not isinstance(seed,(int,np.integer)) or not 0<=seed<=2**32-4:
        raise ValueError('seed and three successor MT stream seeds must fit uint32')
    budget_seconds=time.perf_counter()-begin
    graphs,report=_author_chain_single(rows,plan['epsilon_hrg_assuming_exact_EM'],
        plan['epsilon_edge_control'],int(seed),plan['rho_edge'])
    sample=graphs[0]
    report.update(total_epsilon_target=epsilon,delta=delta,budget=plan,
        budget_calibration_seconds=budget_seconds,
        sampling_step=sample['sampling_step'],log_likelihood=sample['log_likelihood'],
        probability_and_graph_seconds=sample['probability_and_graph_seconds'],
        implementation='privhrg_python_zcdp_calibrated_v1',
        author_ancestor_index_behavior_preserved=True,
        cap_checked_at_65536_move_window_boundaries=True,
        evaluator_not_included=True,public_seed_research_only=True,
        end_to_end_zcdp_certified=False,
        probability_noise='Gaussian, conditional L2 sensitivity1; finite precision research sampler',
        original_laplace_output_identity_expected=False)
    report['algorithm_internal_seconds']+=budget_seconds
    return sample['edges'],report

