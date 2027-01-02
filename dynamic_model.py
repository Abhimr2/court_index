from collections.abc import Mapping
from datetime import date as calendar_date
from numbers import Integral
from itertools import product

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import cholesky, solve

from bayesian_rapm import Z_95, _design_weights
from dynamic_adjustments import (
    build_aging_vector, build_inactivity_vector, get_aging_rates, get_inactivity_multiplier,
    transition_adjustments,
)
from rapm import _check_index, _positive_number, _vector


PROCESS_GRID = {
    "offensive_process_variance": [
        0.0, 0.01, 0.02, 0.05
    ],

    "defensive_process_variance": [
        0.0, 0.005, 0.01, 0.025
    ],

    "noise_variance": [
        0.5, 1.0, 2.0, 5.0
    ]
}


def _state_date(value):
    if not isinstance(value, (str, calendar_date, np.datetime64)):
        raise ValueError("Expected a calendar date.")
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is not None or stamp != stamp.normalize():
        raise ValueError("Use timezone-free calendar dates at midnight.")
    return stamp


def _finite_intercept(value):
    number = np.asarray(value)
    if number.ndim or number.dtype.kind not in "iuf" or not np.isfinite(number):
        raise ValueError("Expected a finite scoring intercept.")
    return float(number)


def _state_arrays(player_index, posterior, covariance):
    if not isinstance(player_index, Mapping):
        raise ValueError("Expected a player ID to position mapping.")
    size = 2 * len(player_index)
    _check_index(player_index, size)
    mean = _vector(posterior, size, "posterior")
    covariance = np.asarray(covariance)
    if (covariance.shape != (size, size) or covariance.dtype.kind not in "iuf"
            or not np.isfinite(covariance).all() or (np.diag(covariance) < 0).any()
            or not np.allclose(covariance, covariance.T, rtol=1e-10, atol=1e-12)):
        raise ValueError("Expected a finite symmetric 2N × 2N covariance with nonnegative variances.")
    return mean, covariance.astype(float, copy=False)


def initialize_state(player_index, posterior, covariance, date, *, intercept=0.0):
    mean, covariance = _state_arrays(player_index, posterior, covariance)
    covariance = (covariance + covariance.T) / 2
    # Centered Phase 4 covariances have null directions. Perturb the check only.
    check = covariance.copy()
    check[np.diag_indices(len(mean))] += 1e-12 * max(1., np.max(np.diag(covariance)))
    try:
        cholesky(check, overwrite_a=True)
    except np.linalg.LinAlgError as error:
        raise ValueError("Covariance must be positive semidefinite.") from error
    return {
        "mean": mean.copy(),
        "covariance": covariance,
        "player_index": dict(player_index),
        "date": _state_date(date),
        "intercept": _finite_intercept(intercept),
        "exposure": np.zeros_like(mean),
        "last_played_dates": {},
        "processed_ids": frozenset(),
    }


def _copy_state(state, mean, covariance, date, intercept):
    if not np.isfinite(mean).all() or not np.isfinite(covariance).all() or (np.diag(covariance) < 0).any():
        raise ValueError("Kalman step produced invalid moments. Check the noise scales and weights.")
    return {
        **state, "mean": mean, "covariance": covariance, "date": date, "intercept": intercept,
        "player_index": dict(state["player_index"]),
        "exposure": state["exposure"].copy(),
        "last_played_dates": state["last_played_dates"].copy(),
    }


def kalman_predict(
    state, new_date, offensive_process_variance=0.02, defensive_process_variance=0.01,
    player_ages=None, last_played_dates=None, *, birth_dates=None, aging_strength=1.,
    inactivity_strength=1.,
):
    current, new_date = _state_date(state["date"]), _state_date(new_date)
    if new_date < current:
        raise ValueError("Cannot predict backward in time.")
    index = state["player_index"]
    mean, covariance = _state_arrays(index, state["mean"], state["covariance"])
    rates = _vector([offensive_process_variance, defensive_process_variance], 2, "process variances")
    if np.any(rates < 0) or any(isinstance(x, (bool, np.bool_)) for x in (
        offensive_process_variance, defensive_process_variance
    )):
        raise ValueError("Process variances must be nonnegative numbers.")
    drift, variance_days = transition_adjustments(
        index, current, new_date, player_ages=player_ages, birth_dates=birth_dates,
        last_played_dates=state["last_played_dates"] if last_played_dates is None else last_played_dates,
        aging_strength=aging_strength, inactivity_strength=inactivity_strength,
    )
    predicted_covariance = covariance.copy()
    predicted_covariance[np.diag_indices(len(mean))] += np.repeat(rates, len(index)) * variance_days
    predicted = _copy_state(state, mean + drift, predicted_covariance, new_date, _finite_intercept(state["intercept"]))
    if new_date > current:
        predicted.setdefault("observed_through", current)
    return predicted


def kalman_update(state, H, y, noise_variance, intercept=None, weights=None, *, block_size=64):
    mean, covariance = _state_arrays(state["player_index"], state["mean"], state["covariance"])
    date = _state_date(state["date"])
    intercept = _finite_intercept(state["intercept"] if intercept is None else intercept)
    noise_variance = _positive_number(noise_variance, "noise variance")
    if isinstance(block_size, bool) or not isinstance(block_size, Integral) or block_size < 1:
        raise ValueError("Block size must be a positive integer.")
    H, weights = _design_weights(H, weights)
    if H.shape[1] != len(mean):
        raise ValueError("Observation columns must match the dynamic state.")
    y = _vector(y, H.shape[0], "y")

    # Independent weighted errors allow exact successive conditioning at one timestamp.
    for start in range(0, len(y), block_size):
        rows = slice(start, start + block_size)
        design = H[rows]
        noise = noise_variance / weights[rows]
        if not np.isfinite(noise).all() or np.any(noise <= 0):
            raise ValueError("Weighted observation variance must be positive and finite.")
        innovation = y[rows] - (design @ mean + intercept)
        projected = design @ covariance
        S = design @ projected.T
        S[np.diag_indices(len(noise))] += noise
        K = solve(S, projected, assume_a="pos").T
        mean = mean + K @ innovation

        # Joseph form with L = (I - KH)P. Apply L(I - KH)' + KRK' using thin products.
        left = covariance - K @ projected
        covariance = left + (K * noise - (design @ left.T).T) @ K.T
        covariance = (covariance + covariance.T) / 2

    updated = _copy_state(state, mean, covariance, date, intercept)
    updated.pop("observed_through", None)
    return updated


def state_to_dataframe(state):
    n = len(state["player_index"])
    mean, covariance = _state_arrays(state["player_index"], state["mean"], state["covariance"])

    results = []

    for player_id, index in state["player_index"].items():

        offensive_rapm = mean[index]
        defensive_rapm = mean[n + index]

        total_rapm = offensive_rapm + defensive_rapm

        total_variance = (
            covariance[index, index]
            + covariance[n + index, n + index]
            + 2 * covariance[index, n + index]
        )

        total_std = np.sqrt(max(total_variance, 0.0))

        results.append({
            "date": state["date"],
            "player_id": player_id,
            "offensive_rapm": offensive_rapm,
            "defensive_rapm": defensive_rapm,
            "total_rapm": total_rapm,
            "offensive_std": np.sqrt(covariance[index, index]),
            "defensive_std": np.sqrt(covariance[n + index, n + index]),
            "total_std": total_std,
            "lower_bound": total_rapm - Z_95 * total_std,
            "upper_bound": total_rapm + Z_95 * total_std
        })

    return pd.DataFrame(results)


def expand_state(state, player_index, entrant_variance=16.0):
    old = state["player_index"]
    _check_index(player_index, 2 * len(player_index))
    if any(player_index.get(pid) != i for pid, i in old.items()):
        raise ValueError("New players must append to the existing index.")
    variance = _positive_number(entrant_variance, "entrant variance")
    n, m = len(old), len(player_index)
    if n == m:
        return state
    # Expanding the offense block shifts every defensive coordinate, on both axes.
    positions = np.r_[0:n, m:m + n]
    covariance = np.eye(2 * m) * variance
    covariance[np.ix_(positions, positions)] = state["covariance"]
    mean, exposure = np.zeros((2, 2 * m))
    mean[positions] = state["mean"]
    exposure[positions] = state["exposure"]
    return {**state, "player_index": dict(player_index), "mean": mean, "exposure": exposure,
            "covariance": covariance, "last_played_dates": state["last_played_dates"].copy()}


def _snapshot(state):
    if "phase4_cutoff" in state:
        from dynamic_artifacts import report_state
        return report_state(state, state_to_dataframe)
    return state_to_dataframe(state)


def score_batch(state, H, y, weights, noise_variance, *, intervals=True):
    predictions = H @ state["mean"] + state["intercept"]
    errors = y - predictions
    record = {
        "date": state["date"].date().isoformat(), "rows": len(y), "weight": float(weights.sum()),
        "absolute_error": float(weights @ np.abs(errors)), "squared_error": float(weights @ (errors ** 2)),
    }
    if intervals:
        variance = noise_variance / weights
        for first in range(0, len(y), 256):
            rows = slice(first, first + 256)
            block = H[rows]
            projected = block @ state["covariance"]
            if sparse.issparse(block):
                variance[rows] += np.asarray(block.multiply(projected).sum(axis=1)).ravel()
            else:
                variance[rows] += np.einsum("ij,ij->i", block, projected)
        if np.any(variance <= 0) or not np.isfinite(variance).all():
            raise ValueError("Invalid predictive variance.")
        radius = Z_95 * np.sqrt(variance)
        record.update(covered=float(weights @ (np.abs(errors) <= radius)),
                      width=float(2 * (weights @ radius)))
    return record


def summarize_scores(records):
    if not records:
        raise ValueError("At least one scored observation date is required.")
    total = sum(r["weight"] for r in records)
    metrics = {
        "mae": sum(r["absolute_error"] for r in records) / total,
        "rmse": float(np.sqrt(sum(r["squared_error"] for r in records) / total)),
    }
    if "covered" in records[0]:
        metrics["coverage_95"] = sum(r["covered"] for r in records) / total
        metrics["mean_width_95"] = sum(r["width"] for r in records) / total
    if not np.isfinite(list(metrics.values())).all():
        raise ValueError("Nonfinite evaluation metrics.")
    return metrics


def walk_forward(
    initial_state, batches, noise_variance, intercept=None,
    offensive_process_variance=0.02, defensive_process_variance=0.01, *,
    birth_dates=None, player_ages=None, aging_strength=1., inactivity_strength=1.,
    entrant_variance=16., history=False, intervals=True, score_from=None,
):
    noise = _positive_number(noise_variance, "noise variance")
    state = _copy_state(initial_state, initial_state["mean"].copy(), initial_state["covariance"].copy(),
                        initial_state["date"], initial_state["intercept"])
    if score_from is not None:
        score_from = _state_date(score_from)
    if intercept is not None:
        state["intercept"] = _finite_intercept(intercept)
    records = []
    snapshots = [_snapshot(state)] if history else []
    seen = set(state["processed_ids"])
    for batch in sorted(batches, key=lambda b: _state_date(b["date"])):
        day = _state_date(batch["date"])
        if day <= state["date"]:
            raise ValueError("Use one complete batch per day strictly after the current cutoff.")
        if "is_synthetic" in state and batch.get("is_synthetic") is not state["is_synthetic"]:
            raise ValueError("Batch provenance disagrees with the dynamic state.")
        H, weights = _design_weights(batch["H"], batch.get("weights"))
        y = _vector(batch["y"], H.shape[0], "y")
        ids = batch.get("observation_ids")
        if ids is None and "phase4_cutoff" in state:
            raise ValueError("Phase 5 batches require observation IDs.")
        if ids is not None:
            if (isinstance(ids, str) or len(ids) != len(y)
                    or any(not isinstance(key, str) or not key.strip() for key in ids)
                    or len(set(ids)) != len(ids) or not seen.isdisjoint(ids)):
                raise ValueError("Missing or duplicate observation ID.")
            seen.update(ids)
        ages = player_ages
        if ages is not None:
            elapsed = (state["date"] - initial_state["date"]).days / 365.25
            ages = {pid: age + elapsed for pid, age in ages.items() if pd.notna(age)}
        state = kalman_predict(
            state, day, offensive_process_variance, defensive_process_variance,
            player_ages=ages, birth_dates=birth_dates, aging_strength=aging_strength,
            inactivity_strength=inactivity_strength,
        )
        state = expand_state(state, batch.get("player_index", state["player_index"]), entrant_variance)
        if H.shape[1] != len(state["mean"]):
            raise ValueError("Batch columns disagree with the player index.")
        if score_from is None or day >= score_from:
            records.append(score_batch(state, H, y, weights, noise, intervals=intervals))
        state = kalman_update(state, H, y, noise, weights=weights)
        exposure = np.asarray(abs(H).T @ weights).ravel()
        state["exposure"] += exposure
        appeared = exposure.reshape(2, -1).sum(axis=0) > 0
        state["last_played_dates"].update({
            pid: day for pid, i in state["player_index"].items() if appeared[i]
        })
        if history:
            snapshots.append(_snapshot(state))
    state["processed_ids"] = frozenset(seen)
    return state, pd.concat(snapshots, ignore_index=True) if history else None, records


def run_dynamic_model(
    initial_state, batches, noise_variance, intercept=None,
    offensive_process_variance=0.02, defensive_process_variance=0.01, **options,
):
    state, history, _ = walk_forward(
        initial_state, batches, noise_variance, intercept, offensive_process_variance,
        defensive_process_variance, history=True, intervals=False, **options,
    )
    return state, history


def evaluate_dynamic_model(
    initial_state, batches, noise_variance, intercept=None,
    offensive_process_variance=0.02, defensive_process_variance=0.01, **options,
):
    _, _, records = walk_forward(
        initial_state, batches, noise_variance, intercept, offensive_process_variance,
        defensive_process_variance, **options,
    )
    return summarize_scores(records)


def tune_dynamic_model(
    initial_state, validation_batches, intercept=None, param_grid=PROCESS_GRID, *,
    development_batches=(), birth_dates=None, entrant_variance=16., player_ages=None,
):
    validation = list(validation_batches)
    development = list(development_batches)
    if not validation:
        raise ValueError("Validation requires observations.")
    first = min(_state_date(b["date"]) for b in validation)
    if any(_state_date(b["date"]) >= first for b in development):
        raise ValueError("Development dates must strictly precede validation.")
    allowed = {*PROCESS_GRID, "aging_strength", "inactivity_strength"}
    if not set(PROCESS_GRID) <= param_grid.keys() <= allowed:
        raise ValueError("Invalid dynamic search grid keys.")
    results = []
    for values in product(*param_grid.values()):
        params = dict(zip(param_grid, values, strict=True))
        metrics = evaluate_dynamic_model(
            initial_state, development + validation, intercept=intercept, **params,
            birth_dates=birth_dates, player_ages=player_ages, entrant_variance=entrant_variance,
            score_from=first, intervals=False,
        )
        results.append({**params, **metrics})
    if not results:
        raise ValueError("Each grid axis requires at least one value.")
    results_df = pd.DataFrame(results).sort_values("rmse", kind="stable").reset_index(drop=True)
    best_params = results_df.iloc[0][list(param_grid)].to_dict()
    return best_params, results_df


if __name__ == "__main__":

    initial_state = initialize_state(
        player_index={101: 0},
        posterior=np.array([4.0, 2.0]),
        covariance=np.eye(2),
        date="2024-11-01"
    )

    batches = [
        {
            "date": "2024-11-02",
            "H": np.array([[1.0, 0.0]]),
            "y": np.array([6.0])
        },
        {
            "date": "2024-11-03",
            "H": np.array([[1.0, 0.0]]),
            "y": np.array([7.0])
        },
        {
            "date": "2024-11-04",
            "H": np.array([[1.0, 0.0]]),
            "y": np.array([8.0])
        }
    ]

    best_params, results = tune_dynamic_model(
        initial_state,
        batches
    )

    print("Best parameters:", best_params)

    print("\nTop 5 configurations:")
    print(results.head().to_string(index=False))

    print("\nTotal configurations:", len(results))

    print("\nBest validation MAE:", results.iloc[0]["mae"])
    print("Best validation RMSE:", results.iloc[0]["rmse"])
