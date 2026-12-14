"""DER paper-aligned implementation with explicit mathematical corrections.

See SPEC_AND_PROOF.md. Preserves labeling -> noisy quadtree -> grouped EM ->
upper-triangle mirror. Uses public fixed vertices and undirected edge adjacency.
This numerical, public-seed research implementation is NOT a production DP API.
"""
from collections import deque
import math
import operator
import time
import numpy as np
from scipy.special import gammaln

FRACTIONS = dict(label=.25, count=.25, partition=.25, arrangement=.25)
POLICY_ID = 'der_paper_corrected_v2_all_split_area_equal25'


def stage_budgets(epsilon, correlation=1):
    correlation = operator.index(correlation)
    if not math.isfinite(epsilon) or epsilon <= 0 or correlation < 1:
        raise ValueError('positive finite epsilon and positive integer k required')
    return {name: epsilon / correlation * fraction for name, fraction in FRACTIONS.items()}


def maximum_height(n, count_budget, mu=5.):
    rhs = (2**(1/3)-1)*n*n*count_budget/(mu*math.sqrt(2)*2)
    h = 0
    while 2**(1/3)*2**(2*(h+1))-2**(5*(h+1)/3) <= rhs:
        h += 1
    return h


def count_level_budgets(height, epsilon):
    if height < 1:
        raise ValueError('positive height required')
    a = (2**(1/3)-1)*epsilon/(2**((height+1)/3)-1)
    values = [0.] + [2**(i/3)*a for i in range(1, height+1)]
    values[-1] += a
    return values


def count_fusion(first, second, epsilon1, epsilon2):
    # Theorem 8 weights retained. Only its false simplified gamma equality is
    # corrected to the actual ratio including the root-to-leaf transfer.
    gamma = epsilon2 / epsilon1
    a, b = epsilon1**2, (gamma*epsilon2)**2
    return (a*first+b*second)/(a+b)


def label_vertices(n, edges, epsilon, rng):
    degrees = np.bincount(edges.ravel(), minlength=n)
    order = rng.permutation(n)
    distances = np.abs(np.arange(1, n+1)-math.ceil(n/2))
    accepted = []
    for _ in range(5):
        pairs = rng.permutation(n)[:2*(n//2)].reshape(-1, 2)
        a, b = pairs[:, 0], pairs[:, 1]
        gain = 2*(degrees[order[a]]-degrees[order[b]])*(distances[a]-distances[b])/(n-2)
        yes = gain+rng.laplace(0, 2/(epsilon/5), len(gain)) >= 0
        a, b = a[yes], b[yes]
        saved = order[a].copy()
        order[a] = order[b]
        order[b] = saved
        accepted.append(int(yes.sum()))
    return order, accepted


def rectangle_count(prefix, bounds):
    r0, r1, c0, c1 = bounds
    return int(prefix[r1,c1]-prefix[r0,c1]-prefix[r1,c0]+prefix[r0,c0])


def split_domain_minimum(n, child_depth, height):
    # Page 664's operational candidate-domain sentence applies the area bound
    # to every considered split. Retain it at terminal depth as well. This is
    # an explicit resolution of its conflict with the preceding leaf exemption,
    # not a claim that the paper unambiguously specifies this boundary case.
    if not 1 <= child_depth <= height:
        raise ValueError('child depth outside quadtree')
    return max(1., n*n/4**(child_depth+1))


def split_block(prefix, bounds, child_depth, height, n, row_start, row_stop):
    r0, r1, c0, c1 = bounds
    rows = np.arange(row_start, row_stop, dtype=np.int64)[:, None]
    cols = np.arange(c0+1, c1, dtype=np.int64)[None, :]
    top, bottom, left, right = rows-r0, r1-rows, cols-c0, c1-cols
    areas = (top*left, top*right, bottom*left, bottom*right)
    minimum = split_domain_minimum(n, child_depth, height)
    allowed = np.logical_and.reduce([a >= minimum for a in areas])
    a = prefix[rows,cols]-prefix[r0,cols]-prefix[rows,c0]+prefix[r0,c0]
    b = prefix[rows,c1]-prefix[r0,c1]-prefix[rows,cols]+prefix[r0,cols]
    c = prefix[r1,cols]-prefix[rows,cols]-prefix[r1,c0]+prefix[rows,c0]
    d = prefix[r1,c1]-prefix[rows,c1]-prefix[r1,cols]+prefix[rows,cols]
    densities = [x/y for x,y in zip((a,b,c,d),areas)]
    return np.maximum.reduce(densities)-np.minimum.reduce(densities), allowed


def select_split(prefix, bounds, child_depth, height, n, epsilon, rng):
    r0, r1, c0, c1 = bounds
    minimum = split_domain_minimum(n, child_depth, height)
    # There are TWO matrix entries per undirected edge, even after they split
    # into distinct rectangles. Uniform 2/a gives <=epsilon/2 per matrix cell.
    sensitivity_bound = 2/minimum
    if r1-r0 < 2 or c1-c0 < 2:
        return None, 0, minimum, sensitivity_bound
    best, point, candidates = -math.inf, None, 0
    for start in range(r0+1, r1, 64):
        stop = min(start+64, r1)
        score, allowed = split_block(prefix,bounds,child_depth,height,n,start,stop)
        candidates += int(allowed.sum())
        if not allowed.any():
            continue
        values = score*(epsilon/(2*sensitivity_bound))+rng.gumbel(size=score.shape)
        values[~allowed] = -np.inf
        index = int(np.argmax(values))
        value = float(values.ravel()[index])
        if value > best:
            best = value
            row, col = np.unravel_index(index,values.shape)
            point = (start+int(row), c0+1+int(col))
    return point, candidates, minimum, sensitivity_bound


def overlap_distribution(capacity, true_count, count, epsilon):
    if not (0 <= true_count <= capacity and 0 <= count <= capacity):
        raise ValueError('counts outside legal fixed zero-diagonal domain')
    w = np.arange(max(0,true_count+count-capacity), min(true_count,count)+1, dtype=np.int64)
    z = count-w
    # Score=area-c-count+2*w; global matrix-cell sensitivity is 1 and we
    # charge epsilon/2 per cell (equivalent to GS=2 for each region).
    logs = (gammaln(true_count+1)-gammaln(w+1)-gammaln(true_count-w+1)
            +gammaln(capacity-true_count+1)-gammaln(z+1)-gammaln(capacity-true_count-z+1)
            +epsilon*w/2)
    probabilities = np.exp(logs-float(logs.max()))
    probabilities /= probabilities.sum()
    return w, probabilities


def reconstruct_region(original, bounds, noisy_count, epsilon, rng):
    r0,r1,c0,c1 = bounds
    values = np.ascontiguousarray(original[r0:r1,c0:c1]).ravel()
    eligible = np.ones(values.size, dtype=bool)
    shared = np.arange(max(r0,c0), min(r1,c1))
    diagonal = (shared-r0)*(c1-c0)+(shared-c0)
    eligible[diagonal] = False
    assert not values[diagonal].any()
    capacity = int(eligible.sum())
    # Public feasible-domain projection and specified integer convention.
    count = min(capacity,max(0,math.floor(float(noisy_count)+.5)))
    ones = np.flatnonzero(values)
    zeros = np.flatnonzero(eligible & (values == 0))
    overlaps, probability = overlap_distribution(capacity,len(ones),count,epsilon)
    retained = int(rng.choice(overlaps,p=probability))
    selected_one = rng.choice(ones,size=retained,replace=False)
    selected_zero = rng.choice(zeros,size=count-retained,replace=False)
    out = np.zeros(values.size,dtype=np.uint8)
    out[selected_one] = 1
    out[selected_zero] = 1
    assert out.sum() == count and not out[diagonal].any()
    return out.reshape(r1-r0,c1-c0), dict(full_rectangle_area=values.size,
        legal_capacity=capacity,rounded_count=count,true_count=len(ones),overlap=retained,
        score=int(np.count_nonzero(values==out)),sensitivity_bound=2.,
        possible_group_count=len(overlaps),diagonal_rejections=0,legal_domain_projection=True)


def generate(n, edges, epsilon=1., correlation=1, seed=42, announce=None):
    n = operator.index(n)
    if n <= 2:
        raise ValueError('paper centrality normalization requires public n>2')
    edges = np.asarray(edges,dtype=np.int64).reshape(-1,2)
    if edges.size and (edges.min()<0 or edges.max()>=n or np.any(edges[:,0]>=edges[:,1])):
        raise ValueError('canonical nonloop edges in fixed public vertex domain required')
    if len(np.unique(edges,axis=0)) != len(edges):
        raise ValueError('duplicate edges')
    budget = stage_budgets(epsilon,correlation)
    height = maximum_height(n,budget['count'])
    if height < 1:
        raise ValueError('paper quadtree requires h>=1; public input/epsilon outside supported domain')
    rng = np.random.default_rng(seed)
    timings = {}
    def notify(stage,**kw):
        if announce:
            announce(stage,**kw)
    notify('LABEL')
    started = time.perf_counter()
    order,accepted = label_vertices(n,edges,budget['label'],rng)
    timings['label_seconds'] = time.perf_counter()-started
    notify('MATRIX_PREFIX_AND_HEIGHT')
    started = time.perf_counter()
    inverse = np.empty(n,dtype=np.int64)
    inverse[order] = np.arange(n)
    coordinates = inverse[edges]
    original = np.zeros((n,n),dtype=np.uint8)
    original[coordinates[:,0],coordinates[:,1]] = 1
    original[coordinates[:,1],coordinates[:,0]] = 1
    prefix = np.zeros((n+1,n+1),dtype=np.int64)
    prefix[1:,1:] = np.cumsum(np.cumsum(original,axis=0,dtype=np.int64),axis=1,dtype=np.int64)
    levels = count_level_budgets(height,budget['count'])
    threshold = .8*n*n/4**height
    timings['matrix_prefix_height_seconds'] = time.perf_counter()-started
    notify('EXPLORE',height=height)
    started = time.perf_counter()
    queue = deque([((0,n,0,n),0,None)])
    leaves,splits,events = [],[],[]
    def make_leaf(bounds,depth,event,reason):
        first = event['first_noisy_count']
        second_epsilon = 0.
        value = first
        if depth < height:
            second_epsilon = levels[-1]
            second = rectangle_count(prefix,bounds)+float(rng.laplace(0,2/second_epsilon))
            value = count_fusion(first,second,levels[depth],second_epsilon)
            event.update(second_noisy_count=second,second_epsilon=second_epsilon,
                gamma_used=second_epsilon/levels[depth],gamma_used_is_actual_budget_ratio=True)
        leftover = math.fsum(levels[depth+1:height])
        arrangement_epsilon = budget['arrangement']+leftover
        nominal = math.fsum(levels[1:depth+1])+second_epsilon+depth*budget['partition']/height+arrangement_epsilon
        assert nominal <= epsilon/correlation-budget['label']+1e-12
        area = (bounds[1]-bounds[0])*(bounds[3]-bounds[2])
        event['stop'] = reason
        leaves.append(dict(bounds=bounds,depth=depth,stop=reason,noisy_count=min(area,max(0.,value)),
            epsilon_arrangement=arrangement_epsilon,leftover_count_to_arrangement=leftover,
            nominal_path_budget=nominal+budget['label'],matrix_cell_path_epsilon_bound=nominal/2))
    while queue:
        bounds,depth,parent_event = queue.popleft()
        child_depth = depth+1
        point,candidates,minimum,sensitivity = select_split(prefix,bounds,child_depth,height,n,budget['partition']/height,rng)
        if point is None:
            if parent_event is None:
                raise ValueError('no public root split in supported domain')
            make_leaf(bounds,depth,parent_event,'public_geometry_terminal')
            continue
        r0,r1,c0,c1 = bounds
        r,c = point
        splits.append(dict(bounds=bounds,depth=depth,point=point,candidates=candidates,
            child_minimum_area=minimum,sensitivity_bound=sensitivity,epsilon=budget['partition']/height))
        regions = ((r0,r,c0,c),(r0,r,c,c1),(r,r1,c0,c),(r,r1,c,c1))
        for region in regions:
            a,b,x,y = region
            area = (b-a)*(y-x)
            first = rectangle_count(prefix,region)+float(rng.laplace(0,2/levels[child_depth]))
            clipped = min(area,max(0.,first))
            reason = ('height' if child_depth==height else 'dense' if clipped/area>=.8
                      else 'sparse' if clipped<threshold else None)
            event = dict(bounds=region,depth=child_depth,epsilon=levels[child_depth],
                sensitivity_bound=2.,first_noisy_count=first,stop=reason)
            events.append(event)
            if reason is None:
                queue.append((region,child_depth,event))
            else:
                make_leaf(region,child_depth,event,reason)
    timings['exploration_seconds'] = time.perf_counter()-started
    notify('ARRANGE',leaves=len(leaves),split_nodes=len(splits))
    started = time.perf_counter()
    del prefix
    synthetic = np.zeros_like(original)
    for leaf in leaves:
        a,b,x,y = leaf['bounds']
        restored,detail = reconstruct_region(original,leaf['bounds'],leaf['noisy_count'],leaf['epsilon_arrangement'],rng)
        synthetic[a:b,x:y] = restored
        leaf.update(detail)
    assert not np.diag(synthetic).any()
    timings['arrangement_seconds'] = time.perf_counter()-started
    notify('MIRROR_AND_RESTORE_LABELS')
    started = time.perf_counter()
    raw = np.column_stack(np.nonzero(np.triu(synthetic,1)))
    result = np.sort(order[raw],axis=1)
    result = result[np.lexsort((result[:,1],result[:,0]))]
    timings['mirror_restore_seconds'] = time.perf_counter()-started
    timings['algorithm_internal_seconds'] = math.fsum(timings.values())
    max_cell = max(v['matrix_cell_path_epsilon_bound'] for v in leaves)
    edge_bound = budget['label']+2*max_cell
    assert edge_bound <= epsilon/correlation+1e-12
    info = dict(budget=dict(policy_id=POLICY_ID,epsilon=epsilon,correlation=correlation,
        effective_epsilon=epsilon/correlation,fractions=dict(FRACTIONS),budgets=budget,
        split_domain_policy='area bound at every child depth, including terminal leaves',
        gamma='actual epsilon2/epsilon1 including root transfer',
        reconstruction='exact grouped EM on public feasible zero-diagonal domain'),
        height=height,count_levels=levels,sparse_threshold=threshold,label_accepted_per_iteration=accepted,
        splits=splits,leaves=leaves,count_events=events,seed=seed,generated_edges=len(result),
        diagonal_rejections=0,author_source_oracle=False,
        privacy=dict(adjacency='one undirected edge, fixed public vertex set',
            ideal_real_arithmetic_secret_randomness_graph_only_bound=edge_bound,
            group_k_bound=correlation*edge_bound,proof='SPEC_AND_PROOF.md',
            public_seed_benchmark_is_not_a_private_release=True,
            raw_debug_and_evaluation_artifacts_are_not_private_releases=True,
            floating_point_sampler_not_certified=True,end_to_end_production_certified=False))
    return result,timings,info
