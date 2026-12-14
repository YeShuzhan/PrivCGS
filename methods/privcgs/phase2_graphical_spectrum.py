from types import SimpleNamespace
import numpy as np


def graphical_spectrum(y, sd, m, seed, out):
    import spectrum_log_bracket
    import spectrum_solver
    from reference import original_spectrum
    from study_hooks import integerize_two_moments
    from spectrum_model import _largest_remainder_counts
    from target_histogram import _adjacent_mass_correction, _graphicalize_by_balancing
    from tmmr import MethodBoundary

    n, mass = len(y), 2 * m
    if mass in (0, n * (n - 1)):
        value = n - 1 if mass else 0
        w = n * value * (value - 1) // 2
        return np.full(n, value, dtype=np.int64), {"status": "trivial", "Wp": w, "WL": w}
    spectrum_log_bracket.install(SimpleNamespace(GFL=SimpleNamespace(V41=spectrum_solver)),
                                 out / "spectrum_numerical_audit.json")
    checkpoint = SimpleNamespace(n_nodes=n, continuous_noisy_degree=y, degree_sigma=sd,
                                 continuous_noisy_edge_mass=float(m))
    spectrum, logp = original_spectrum(checkpoint, endpoint_mass=mass)
    try:
        hist, integerization = integerize_two_moments(spectrum.probability, logp, n, mass, seed,
                                                     out, lambda _: None)
    except MethodBoundary as error:
        if error.report["status"] != "TWO_MOMENT_LANDING_BOUNDARY":
            raise
        expected = n * spectrum.probability
        support = np.arange(len(expected), dtype=np.int64)
        rounded = _largest_remainder_counts(expected)
        hist, correction = _adjacent_mass_correction(rounded, expected, mass)
        wedges = support * (support - 1) // 2
        integerization = {
            "status": "ONE_MOMENT_GRAPHICAL_FALLBACK",
            "integerization_fallback": "one_moment_graphical",
            "original_landing_status": error.report["status"],
            "constrained_moments": ["node_count", "total_degree"],
            "wedge_constraint": False,
            "W_p": float(np.dot(wedges, expected)),
            "mass_correction": correction,
        }
    repaired, proof = _graphicalize_by_balancing(hist)
    if integerization.get("integerization_fallback") == "one_moment_graphical":
        if np.any(repaired < 0) or np.any(np.flatnonzero(repaired) >= n) or not proof["final_graphicality"]["graphical"]:
            raise ValueError("one-moment fallback violated degree support or graphicality")
        integerization["W_landing"] = int(np.dot(wedges, repaired))
    values = np.repeat(np.arange(len(repaired), dtype=np.int64), repaired)
    assert len(values) == n and int(values.sum()) == mass
    return values, {"spectrum": spectrum.diagnostics, "integerization": integerization,
                    "graphicality": proof, "Wp": integerization["W_p"],
                    "WL": integerization["W_landing"]}
