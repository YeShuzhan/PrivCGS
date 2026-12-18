"""Private measurement, graphical recovery and closure refinement."""
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import sys
import time

import numpy as np

from block_projection_fast import project_blocks_fast
from phase2_v61 import target_q, calibrate_graph
from hh_fallback import HHRecovery, RECOVERABLE, exact_triangles, reason, verify_transition
from closure_bounds import alpha_parts, infer_closure, safe_sum
from native import Native, integer, real
from ohb_release import Settings, as_csr, count_blocks, fuse_community_degree, make_observations


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(clean(value), stream, indent=2, allow_nan=False)
        stream.write("\n")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1 << 20), b""):
            digest.update(data)
    return digest.hexdigest()


def canonical(edges, n):
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in "iu":
        raise ValueError("edge table must be an integer array with shape (m, 2)")
    if len(edges) == 0:
        return np.empty((0, 2), dtype=np.int64)
    if edges.min() < 0 or edges.max() >= n:
        raise ValueError("edge endpoint outside the fixed node domain")
    edges = np.sort(integer(edges), axis=1)
    key = np.sort(edges[:, 0] * n + edges[:, 1])
    if np.any(key[1:] == key[:-1]) or np.any(edges[:, 0] == edges[:, 1]):
        raise ValueError("graph must be simple and undirected")
    return np.column_stack((key // n, key % n))


def read_array(path):
    return np.load(path, allow_pickle=False)


def read_edges(path):
    if path.suffix.lower() == ".npy":
        return read_array(path)
    with path.open(encoding="utf-8") as stream:
        rows = (line.split("%", 1)[0] for line in stream if not line.lstrip().startswith("%"))
        edges = np.loadtxt(rows, dtype=np.int64, comments="#", ndmin=2)
    return edges if edges.size else np.empty((0, 2), dtype=np.int64)


def read_graph(path, public, coordinate):
    measured = read_edges(path)
    if coordinate == "public-id" and len(measured):
        if measured.ndim != 2 or measured.shape[1] != 2 or measured.dtype.kind not in "iu":
            raise ValueError("public-ID edge table must have two integer columns")
        order = np.argsort(public)
        sorted_ids = public[order]
        index = np.searchsorted(sorted_ids, measured)
        if np.any(index >= len(public)) or np.any(sorted_ids[index] != measured):
            raise ValueError("an endpoint is missing from the supplied public node list")
        measured = order[index]
    return canonical(measured, len(public))


def wedge_interval(y, sd, alpha, invert):
    try:
        return invert(y, sd, alpha)
    except (ArithmeticError, FloatingPointError) as exc:
        n = len(y)
        return 0., float(n * (n - 1) * (n - 2) // 2), dict(
            status="physical_fallback", reason=str(exc))


def create_release(args, degree_projection, invert, native):
    started=time.monotonic()
    raw_ids = read_array(args.public_ids)
    if raw_ids.ndim != 1 or raw_ids.dtype.kind not in "iu":
        raise ValueError("provide the fixed one-dimensional integer public node array")
    n = len(raw_ids)
    if not 3 <= n < 2**31 or len(np.unique(raw_ids)) != n:
        raise ValueError("a unique fixed public domain with 3 to 2^31-1 nodes is required")
    public = raw_ids
    settings = Settings(epsilon=args.epsilon, delta=args.delta, alpha=args.alpha,
                        min_split_size=args.min_split_size, rounds=args.rounds, gamma=args.gamma)
    settings.validate()
    # The published working order is independent of the edges. The seven private streams
    # for DP draws use fresh entropy and never derive from the synthesis seed or order.
    order_rng = np.random.default_rng(args.public_seed)
    placement = integer(order_rng.permutation(n))
    inverse = np.empty(n, dtype=np.int64)
    inverse[placement] = np.arange(n, dtype=np.int64)
    edges = canonical(inverse[read_graph(args.edges, public, args.coordinates)], n)
    entropy = np.random.SeedSequence(int.from_bytes(secrets.token_bytes(32), "little"))
    rngs = [np.random.default_rng(child) for child in entropy.spawn(7)]
    mapping_seconds=time.monotonic()-started
    y, labels, q, fields, is_core = make_observations(
        edges, n, settings, order_rng, rngs, degree_projection.project_degree,
        lambda y, sd, alpha: wedge_interval(y, sd, alpha, invert), native)
    args.output.mkdir(mode=0o700)
    measure_path = args.output / "MEASUREMENTS.npz"
    with measure_path.open("xb") as stream:
        np.savez(stream, y=y, labels=labels.astype(np.int32), q=q,
                 internal_to_public_row=placement, public_ids=public, is_core=is_core)
    timing = fields.pop("pilot_timing")
    write(args.output / "PILOT_TIMINGS.json", dict(timing, input_mapping_seconds=mapping_seconds))
    write(args.output / "RELEASE.json",
          dict(method="PrivCGS", algorithm_version="1",
               settings=asdict(settings), dataset=args.dataset,
               sha256=sha(measure_path), **fields))


def check_degree(edges, target):
    clean_edges = canonical(edges, len(target))
    if len(clean_edges) * 2 != int(target.sum()) or np.any(
            np.bincount(clean_edges.ravel(), minlength=len(target)) != target):
        raise ArithmeticError("target degrees and edges do not match")
    return clean_edges


def stage_profile(edges, target, labels, k, q, sigma):
    residual = q - count_blocks(edges, labels, k)
    size2 = sum(int(np.count_nonzero((target[a] == 1) & (target[b] == 1)))
                for a,b in (edges[i:i+(1<<20)].T for i in range(0,len(edges),1<<20)))
    return dict(block_loss=float(np.dot(residual,residual)/(2*sigma**2)),
                block_l2=float(np.linalg.norm(residual)), size2_components=size2)


def closure_target(target, meta, y, invert):
    from closure_interval import physical_C_bounds

    wedges = safe_sum(target * (target - 1) // 2)
    state = wedge_interval(y, meta["degree_sigma"], alpha_parts(meta["alpha"])["degree_norm"], invert)
    lo, hi, contract = infer_closure(meta, wedges, state, physical_C_bounds)
    return wedges, lo, hi, contract


def close_graph(g0, target, meta, labels, q, args, native, closure, initial_stages,
                raw_triangles):
    from hh_fallback import RECOVERABLE, reason, verify_transition

    wedges, lo, hi, contract = closure
    initial_triangles = {}
    previous_name, previous = None, None
    for name, graph in initial_stages.items():
        if name == "G0_raw":
            initial_triangles[name] = raw_triangles
        elif previous is not None and np.array_equal(graph, previous):
            initial_triangles[name] = initial_triangles[previous_name]
        else:
            initial_triangles[name] = exact_triangles(native, graph, target)
        previous_name, previous = name, graph

    initial = current = None
    edges = g0.copy()
    h = g = g0
    from_h = None
    feasible_sweeps, joint_sweeps, retained = [], [], []
    risk = None
    mega_cap = 2 if len(target) >= 1_000_000 else None
    feasibility_seconds = joint_seconds = 0.
    attach_labels = None
    if not wedges or contract.get("inference_retained"):
        initial = from_h = current = exact_triangles(native, g0, target)
        retained.append(dict(stage="closure", code="NO_WEDGES" if not wedges else "INTERVAL_UNAVAILABLE",
                             message="No closure updates are needed or certified on this input"))
    else:
        began = time.monotonic()
        try:
            import repair_fast
            import w4_repair as repair

            attach_labels = native.bind_repair(repair_fast, repair)
            repair.OUT = args.output
            adjacency = repair.adjacency_from_edges(edges, len(target))
            attach_labels(adjacency, labels, meta["K"], q)
            initial = current = repair.count_triangles(edges, adjacency)
            while not lo <= current <= hi and (mega_cap is None or len(feasible_sweeps)<mega_cap):
                tick=time.monotonic()
                previous = current
                current, log = repair.degree_only_sweep(meta["dataset"], edges, adjacency, target, current,
                                                        lo, hi, len(feasible_sweeps))
                log["wall_seconds"]=time.monotonic()-tick
                feasible_sweeps.append(log)
                print("W4 feasibility",len(feasible_sweeps),current,log["wall_seconds"],flush=True)
                if repair.count_triangles(edges, adjacency) != current:
                    raise ArithmeticError("triangle delta differs from the complete count")
                if not log["accepted"]:
                    break
                distance = lambda t: max(lo - t, 0, t - hi)
                if distance(current) >= distance(previous):
                    raise ArithmeticError("the feasibility sweep did not improve")
            candidate = check_degree(edges, target)
            verify_transition(g0, candidate, target, labels, meta["K"], q, meta["block_sigma"], stage_profile)
            h, from_h = candidate, current
        except RECOVERABLE as error:
            retained.append(reason(error, "W4") | {"retained_graph": "G0"})
            if initial is None:
                initial = exact_triangles(native, g0, target)
            h, from_h = g0, initial
        feasibility_seconds=time.monotonic()-began
        began=time.monotonic()
        g, current = h, from_h
        try:
            import repair_fast
            import w4_repair as repair
            import v6_joint_risk as joint_risk

            if attach_labels is None:
                attach_labels = native.bind_repair(repair_fast, repair)
            repair.OUT = args.output
            edges = h.copy()
            adjacency = repair.adjacency_from_edges(edges, len(target))
            attach_labels(adjacency, labels, meta["K"], q)
            optimization = dict(contract, alpha_per_cell=args.zeta)
            final, candidate_risk, joint_sweeps = joint_risk.refine(
                meta["dataset"], edges, adjacency, target, current, wedges, lo, hi,
                optimization, repair, max_sweeps=mega_cap)
            if repair.count_triangles(edges, adjacency) != final:
                raise ArithmeticError("joint risk refinement failed the full triangle check")
            candidate = check_degree(edges, target)
            verify_transition(h, candidate, target, labels, meta["K"], q, meta["block_sigma"], stage_profile)
            g, current, risk = candidate, final, candidate_risk
            contract["JR_triangle_certificate"] = optimization.get("JR_triangle_certificate")
        except RECOVERABLE as error:
            retained.append(reason(error, "JR-RB2") | {"retained_graph": "H"})
        joint_seconds=time.monotonic()-began
    if risk is None:
        contract["JR_triangle_certificate"] = None
        risk = dict(status="REFINEMENT_NOT_CERTIFIED", local_stall=None)
    diagnostics = dict(original_interval=contract, W_g=wedges, triangles_g0=initial,
                       initial_stage_triangles=initial_triangles,
                       triangles_h=from_h, triangles_g=current, feasibility_sweeps=feasible_sweeps,
                       joint_risk=risk, joint_sweeps=joint_sweeps,
                       zeta=args.zeta, G0_H_G_same_degree_sequence=True,
                       feasibility_wall_seconds=feasibility_seconds,
                       joint_wall_seconds=joint_seconds, mega_sweep_cap=mega_cap,
                       feasibility_cap_hit=mega_cap is not None and len(feasible_sweeps)==mega_cap
                                           and not lo<=from_h<=hi,
                       retained_refinement_stages=retained)
    return h, g, diagnostics


def synthesize(args, degree_projection, invert, native):
    meta = json.loads((args.release / "RELEASE.json").read_text(encoding="utf-8"))
    path = args.release / "MEASUREMENTS.npz"
    if (meta["method"] != "PrivCGS" or meta.get("algorithm_version") != "1"
            or meta["sha256"] != sha(path)):
        raise ValueError("the measurement archive failed its SHA-256 check")
    with np.load(path, allow_pickle=False) as data:
        y, labels, q = real(data["y"]), integer(data["labels"]), real(data["q"])
        mapper, public = integer(data["internal_to_public_row"]), data["public_ids"]
        is_core = data["is_core"] if "is_core" in data else None
    if is_core is None:
        raise ValueError("Release omitted its required public core mask")
    n, k, mass = map(int, (meta["n"], meta["K"], meta["fused_edge_count"]))
    sd, sb = float(meta["degree_sigma"]), float(meta["block_sigma"])
    if (y.shape != (n,) or labels.shape != (n,) or q.shape != (k * (k + 1) // 2,)
            or public.shape != (n,) or mapper.shape != (n,) or not 1 <= k <= n
            or not np.array_equal(np.unique(labels), np.arange(k))
            or not np.array_equal(np.sort(mapper), np.arange(n))
            or not np.isfinite(y).all() or not np.isfinite(q).all()
            or not 0 <= mass <= n * (n - 1) // 2 or not 0 < sd < math.inf or not 0 < sb < math.inf):
        raise ValueError("invalid release domains or noise scale")
    args.output.mkdir(mode=0o700)
    timings={}
    started=time.monotonic()
    print("Degree recovery and integer block projection", flush=True)
    dhat = fuse_community_degree(y, labels, q, k, sd, sb, mass, degree_projection.project_degree)
    from phase2_graphical_spectrum import graphical_spectrum
    target_values, histogram = graphical_spectrum(y, sd, mass, args.seed, args.output)
    target = np.empty(n, dtype=np.int64)
    target[np.lexsort((np.arange(n), dhat))] = target_values
    debias_started=time.monotonic()
    q, debias = target_q(q,y,target,labels,meta["partition"]["core_size"],k,
                         meta["partition"]["attach_eta"],meta["partition"]["p_core"],mass,is_core=is_core)
    timings["block_debias_seconds"]=time.monotonic()-debias_started
    projection_started=time.monotonic()
    recovery = HHRecovery(target, native)
    projected, projection_report = recovery.projection(labels, k, q, project_blocks_fast)
    projection_seconds=time.monotonic()-projection_started
    print("Block projection",projection_seconds,projection_report["lp_l1_relative_gap"],flush=True)
    np.save(args.output/"effective_q.npy",q,allow_pickle=False)
    try:
        closure = closure_target(target, meta, y, invert)
    except RECOVERABLE as error:
        wedges = safe_sum(target * (target - 1) // 2)
        closure = (wedges, 0, wedges // 3, dict(
            status="uninformative_interval",
            original_C_interval=[0., 1.], original_wedge_interval=[None, None],
            synthetic_triangle_interval=[0, wedges // 3],
            degree_norm_inversion={"status": "unavailable"},
            inference_retained=reason(error, "closure_interval")))
    timings["degree_projection_and_target_seconds"]=time.monotonic()-started
    started=time.monotonic()
    print("Direct G0 realization", flush=True)
    from additive import policy_for
    additive = policy_for(closure, args.zeta)
    raw, realization, selection = calibrate_graph(target,labels,k,projected,q,args.seed,
                                                  closure[1],closure[2],closure[3]["status"],native,check_degree,
                                                  recovery=recovery, additive=additive)
    timings["beta_selection_seconds"]=time.monotonic()-started
    started=time.monotonic()
    print("Block alignment",flush=True)
    try:
        candidate, alignment = native.align_blocks(raw, target, labels, k, q, args.seed)
        candidate = check_degree(candidate, target)
        verify_transition(raw, candidate, target, labels, k, q, sb, stage_profile, align=True)
        aligned = candidate
    except RECOVERABLE as error:
        aligned, alignment = raw, dict(status="RETAINED_VERIFIED_INPUT", fallback_reason=reason(error, "align_blocks"))
    timings["block_alignment_seconds"]=time.monotonic()-started
    started=time.monotonic()
    print("Small component merge",flush=True)
    try:
        candidate, merge_report = native.merge(aligned, labels, k, q, args.max_small_component)
        candidate = check_degree(candidate, target)
        verify_transition(aligned, candidate, target, labels, k, q, sb, stage_profile)
        g0 = candidate
    except RECOVERABLE as error:
        g0, merge_report = aligned, dict(status="RETAINED_VERIFIED_INPUT", fallback_reason=reason(error, "merge"))
    timings['component_merge_seconds']=time.monotonic()-started
    started=time.monotonic()
    initial = dict(G0_raw=raw, G0_aligned=aligned)
    print("Bidirectional W4 closure", flush=True)
    h, g, diagnostics = close_graph(g0,target,meta,labels,q,args,native,closure,initial,
                                    selection["raw_triangles"])
    timings["w4_jrrb2_seconds"]=time.monotonic()-started
    started=time.monotonic()
    stages = dict(G0=g0, H=h, G=g)
    profiles = {name: stage_profile(graph,target,labels,k,q,sb) for name,graph in {**initial,**stages}.items()}
    for name,graph in {**initial,**stages}.items():
        delta=count_blocks(graph,labels,k)-projected
        profiles[name]["projected_count_l1"]=int(np.abs(delta).sum())
        profiles[name]["exact_projected_block_counts"]=bool(not np.any(delta))
    realized_l1 = profiles["G0_raw"]["projected_count_l1"]
    if realization.get("projected_count_l1") != realized_l1:
        realization["reported_projected_count_l1"] = realization.get("projected_count_l1")
        realization["projected_count_l1"] = realized_l1
    fallback_probes = [dict(tau=trial["tau"], reason=trial["realization"]["fallback_reason"])
                       for trial in selection["trials"] if trial["realization"].get("fallback_hh")]
    fallbacks = dict(projection=bool(projection_report.get("fallback_hh_projection")),
                     probes=fallback_probes, selected_probe=bool(realization.get("fallback_hh")),
                     size2_components_are_feasible=True)
    for name,ntri in {**diagnostics["initial_stage_triangles"],"G0":diagnostics["triangles_g0"],
                      "H":diagnostics["triangles_h"],"G":diagnostics["triangles_g"]}.items():
        profiles[name]["triangles"] = ntri
    out_sha = {}
    for name, stage in stages.items():
        dest = args.output / f"{name}_edges.npy"
        np.save(dest, canonical(mapper[stage], n), allow_pickle=False)
        out_sha[name] = sha(dest)
    target_public = np.empty_like(target)
    target_public[mapper] = target
    np.save(args.output / "target_degree.npy", target_public, allow_pickle=False)
    np.save(args.output / "public_node_ids.npy", public, allow_pickle=False)
    write(args.output / "generation_report.json",
          dict(method=meta["method"], algorithm_version="1+HH",
               release_algorithm_version=meta.get("algorithm_version", "v1"),
               n=n, m=mass, K=k, dataset=meta["dataset"],
               release_sha256=meta["sha256"], output_stage_sha256=out_sha,
               coordinates="row index in public_node_ids.npy",
               private_queries_added=0, projection=projection_report, direct_realization=realization,
               hh_fallback=fallbacks,
               q_debias=debias, effective_q_sha256=sha(args.output/"effective_q.npy"),
               block_projection_seconds=projection_seconds, clustered_g0=selection, stage_wall_seconds=dict(timings, validation_and_archive_seconds=time.monotonic()-started),
               block_alignment=alignment, component_merge=merge_report, stage_profiles=profiles,
               block_losses={name: profiles[name]["block_loss"] for name in stages},
               degree_recovery=histogram, closure=diagnostics))
