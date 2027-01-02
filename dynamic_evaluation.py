from collections.abc import Mapping
from numbers import Real

import numpy as np
import pandas as pd

from bayesian_rapm import _design_weights, train_weighted_bayesian_rapm
from dynamic_model import _state_date, score_batch, tune_dynamic_model
from matrix_builder import build_design_matrix, build_sample_weights, build_target_vector, create_player_index
from rapm import _check_index, _positive_number, _vector, train_rapm


PARAMETERS = (
    "offensive_process_variance", "defensive_process_variance", "noise_variance",
    "aging_strength", "inactivity_strength",
)
VARIANTS = {
    "dynamic": (False, False), "aging": (True, False),
    "inactivity": (False, True), "full": (True, True),
}


def _validated_grid(grid):
    if not isinstance(grid, Mapping) or set(grid) != set(PARAMETERS):
        raise ValueError(f"Expected exactly these grid axes: {PARAMETERS}")
    result = {}
    for name in PARAMETERS:
        values = grid[name]
        if not isinstance(values, (list, tuple, np.ndarray)) or np.ndim(values) != 1 or not len(values):
            raise ValueError(f"Expected a nonempty list of values for {name}.")
        if any(not isinstance(v, Real) or isinstance(v, bool) or not np.isfinite(v) or v < 0 for v in values):
            raise ValueError(f"Invalid grid value for {name}.")
        axis = list(dict.fromkeys(map(float, values)))
        if name == "noise_variance" and 0 in axis:
            raise ValueError("Observation noise variance must be positive.")
        if name.endswith("_strength") and (0 not in axis or max(axis) == 0):
            raise ValueError(f"Include zero and positive settings for {name}.")
        result[name] = axis
    return result


def select_models(initial_state, development, validation, grid, *, birth_dates, entrant_variance):
    grid = _validated_grid(grid)
    development = list(development)
    if not development:
        raise ValueError("The comparison requires a development period before validation.")
    _, scores = tune_dynamic_model(
        initial_state, validation, param_grid=grid, development_batches=development,
        birth_dates=birth_dates, entrant_variance=entrant_variance,
    )
    selected = {}
    for name, (aging, inactivity) in VARIANTS.items():
        candidates = scores.loc[
            (scores["aging_strength"].gt(0) == aging)
            & (scores["inactivity_strength"].gt(0) == inactivity)
        ]
        best = candidates.loc[candidates["rmse"].idxmin()]
        selected[name] = {key: float(best[key]) for key in PARAMETERS}
    return selected, scores.to_dict("records")


def _frozen_coefficients(evidence, initial_state, arrays, meta, entrant_variance):
    index = create_player_index(evidence)
    ids = arrays["player_ids"]
    original = initial_state["player_index"]
    if (len(ids) != len(original) or any(original.get(pid) != i for i, pid in enumerate(ids))
            or not original.keys() <= index.keys()):
        raise ValueError("Phase 4 prior IDs disagree with the initial state or evidence.")
    n, m = len(ids), len(index)
    positions = np.array([index[pid] for pid in ids])
    positions = np.r_[positions, positions + m]
    # The static models refit from scratch. Reusing posterior means here would count Phase 4 twice.
    prior = np.zeros(2 * m)
    multiplier = _positive_number(meta["prior_variance_multiplier"], "prior variance multiplier")
    relative = _positive_number(entrant_variance, "entrant variance") / multiplier
    variance = np.full(2 * m, relative)
    prior[positions] = _vector(arrays["prior"], 2 * n, "Phase 4 prior")
    variance[positions] = _vector(arrays["prior_variance"], 2 * n, "Phase 4 scales")
    X = build_design_matrix(evidence, index)
    y, weights = build_target_vector(evidence), build_sample_weights(evidence)
    searches = meta["searches"]
    traditional = train_rapm(X, y, weights, searches["traditional"]["alpha"])
    bayesian = train_weighted_bayesian_rapm(X, y, prior, variance, weights, searches["varying"]["alpha"])
    return index, {"traditional": (traditional.raw_coef_, traditional.raw_intercept_), "bayesian": bayesian}


def static_scores(evidence, initial_state, phase4_arrays, phase4_meta, test_batches, *, entrant_variance):
    dates = pd.to_datetime(evidence["game_date"], errors="coerce")
    batches = list(test_batches)
    if (not batches or evidence.empty or dates.isna().any() or dates.dt.tz is not None
            or not dates.eq(dates.dt.normalize()).all() or dates.max() < initial_state["date"]):
        raise ValueError("Expected dated Phase 4 and development evidence and later test batches.")
    cutoff = dates.max()
    for batch in batches:
        day = _state_date(batch["date"])
        if day <= cutoff:
            raise ValueError("Test dates must increase strictly after the static evidence cutoff.")
        cutoff = day
        if "is_synthetic" in initial_state and batch.get("is_synthetic") is not initial_state["is_synthetic"]:
            raise ValueError("Test provenance conflicts with the static comparison.")
    if "is_synthetic" in evidence and not evidence["is_synthetic"].eq(
        initial_state["is_synthetic"]
    ).fillna(False).all():
        raise ValueError("Evidence provenance conflicts with the static comparison.")
    index, models = _frozen_coefficients(
        evidence, initial_state, phase4_arrays, phase4_meta, entrant_variance,
    )
    records = {name: [] for name in models}
    for batch in batches:
        H, weights = _design_weights(batch["H"], batch.get("weights"))
        y = _vector(batch["y"], H.shape[0], "test outcomes")
        current = batch["player_index"]
        _check_index(current, H.shape[1])
        if not index.keys() <= current.keys():
            raise ValueError("Test batches must preserve every earlier player.")
        slots = np.array([current[pid] for pid in index])
        # Reorder both roles and leave test-only debuts at zero raw effect.
        design = H[:, np.r_[slots, slots + len(current)]]
        for name, (mean, intercept) in models.items():
            frozen = {"date": _state_date(batch["date"]), "mean": mean, "intercept": intercept}
            records[name].append(score_batch(frozen, design, y, weights, None, intervals=False))
    return records
