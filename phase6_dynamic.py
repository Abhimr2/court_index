from itertools import product

import numpy as np
import pandas as pd

from dynamic_artifacts import _context, report_state
from dynamic_inputs import build_batches
from dynamic_model import (
    expand_state, initialize_state, kalman_predict, kalman_update, state_to_dataframe,
)
from rapm import _positive_number
from uncertainty_calibration import calculate_predictive_variance


def _batches(initial, frame):
    scope = _context(initial)
    dates = pd.to_datetime(frame["game_date"], errors="coerce")
    if (dates.dt.tz is not None or not dates.eq(dates.dt.normalize()).all()
            or not dates.is_monotonic_increasing):
        raise ValueError("Require chronological, timezone-free calendar dates.")
    if (not pd.api.types.is_bool_dtype(frame["is_synthetic"])
            or ("dataset_provenance" in frame and not
                frame["dataset_provenance"].eq(scope["dataset_provenance"]).fillna(False).all())
            or ("valid" in frame and not frame["valid"].eq(True).fillna(False).all())
            or ("observation_type" in frame and not
                frame["observation_type"].eq("possession").fillna(False).all())):
        raise ValueError("Invalid observation or provenance.")
    batches = build_batches(frame.assign(game_date=dates), initial)
    for batch in batches:
        # Each CSR row has five positive offense columns and five negative defense columns.
        # Sorted indices are therefore sufficient to identify identical design rows.
        H = batch["H"]
        H.sort_indices()
        _, first, inverse = np.unique(
            H.indices.reshape(-1, 10), axis=0, return_index=True, return_inverse=True,
        )
        inverse = inverse.ravel()
        weights = batch["weights"]
        total = np.bincount(inverse, weights)
        batch.update(
            H=H[first], inverse=inverse, total=total,
            rate=np.bincount(inverse, weights * batch["y"]) / total,
        )
    return batches


def _filter(initial, batches, ages, parameters, *, history=False, intervals=True, assimilate=True):
    transition = parameters.copy()
    noise = _positive_number(transition.pop("noise_variance"), "noise variance")
    entrant = _positive_number(transition.pop("entrant_variance", 16.), "entrant variance")
    expected = {"offensive_process_variance", "defensive_process_variance",
                "aging_strength", "inactivity_strength"}
    if set(transition) != expected:
        raise ValueError(f"Expected dynamic parameters {sorted(expected)} and noise_variance.")
    state = initial
    snapshots = [report_state(state, state_to_dataframe)] if history else []
    predictions, variances = [], []
    for i, batch in enumerate(batches):
        day, H, inverse = batch["date"], batch["H"], batch["inverse"]
        elapsed = (state["date"] - initial["date"]).days / 365.25
        current = {pid: age + elapsed for pid, age in ages.items() if pd.notna(age)}
        state = kalman_predict(state, day, player_ages=current, **transition)
        state = expand_state(state, batch["player_index"], entrant)

        # Freeze all forecasts for a day before observing any of its outcomes.
        predictions.append((H @ state["mean"] + state["intercept"])[inverse])
        if intervals:
            latent = calculate_predictive_variance(H, state["covariance"], 0.)
            variances.append(latent[inverse] + noise / batch["weights"])

        # Conditional Gaussian updates depend only on weight sums and weighted means.
        if assimilate:
            state = kalman_update(state, H, batch["rate"], noise, weights=batch["total"], block_size=256)
        exposure = np.abs(H.T @ batch["total"])
        state["exposure"] += exposure
        active = exposure.reshape(2, -1).sum(axis=0) > 0
        state["last_played_dates"].update(
            {pid: day for pid, slot in state["player_index"].items() if active[slot]}
        )
        if history and (i == len(batches) - 1 or
                        day.to_period("M") != batches[i + 1]["date"].to_period("M")):
            snapshots.append(report_state(state, state_to_dataframe))

    # One final full Cholesky check per run, including validation candidates.
    initialize_state(state["player_index"], state["mean"], state["covariance"], state["date"],
                     intercept=state["intercept"])
    state["processed_ids"] = initial["processed_ids"].union(
        key for batch in batches for key in batch["observation_ids"]
    )
    return (np.concatenate(predictions), np.concatenate(variances) if intervals else None,
            state, pd.concat(snapshots, ignore_index=True) if history else None)


def run_dynamic(initial, frame, ages, parameters, *, history=False):
    return _filter(initial, _batches(initial, frame), ages, parameters, history=history)


def forecast_without_updates(initial, frame, ages, parameters):
    # Keep the same daily drift, availability and entrant policy. Ignore every scoring innovation.
    return _filter(initial, _batches(initial, frame), ages, parameters,
                   intervals=False, assimilate=False)[0]


def _candidates(noise_variance):
    # Eight balanced runs. Main effects are confounded with some interactions.
    for a, b, c in product((0, 1), repeat=3):
        yield {
            "offensive_process_variance": (0.001, 0.010)[a],
            "defensive_process_variance": (0.0005, 0.005)[b],
            "noise_variance": noise_variance * (0.8, 1.2)[c],
            "aging_strength": (0.5, 1.)[a ^ c],
            "inactivity_strength": (0.25, 1.)[b ^ c],
        }


def tune_dynamic(initial, frame, ages, noise_variance, *, grid=None):
    noise = _positive_number(noise_variance, "noise variance")
    batches = _batches(initial, frame)
    if len(batches) < 2:
        raise ValueError("Dynamic validation needs at least two distinct game dates.")
    y = np.concatenate([batch["y"] for batch in batches])
    weights = np.concatenate([batch["weights"] for batch in batches])
    results = []
    for params in _candidates(noise) if grid is None else grid:
        forecast, _, _, _ = _filter(initial, batches, ages, params, intervals=False)
        errors = forecast - y
        rmse = np.sqrt(np.average(errors ** 2, weights=weights))
        if not np.isfinite(rmse):
            raise ValueError("Nonfinite dynamic validation error.")
        results.append({
            "parameters": dict(params), "rmse": float(rmse),
            "mae": float(np.average(np.abs(errors), weights=weights)),
        })
    if not results:
        raise ValueError("Supply at least one dynamic candidate.")
    best = min(results, key=lambda row: row["rmse"])
    return best["parameters"].copy(), {
        "criterion": "minimum possession-weighted validation RMSE",
        "start": batches[0]["date"].date().isoformat(),
        "end": batches[-1]["date"].date().isoformat(),
        "days": len(batches), "rows": len(y), "possessions": float(weights.sum()),
        "lineup_updates": sum(len(batch["total"]) for batch in batches),
        "selected": best, "candidates": results,
    }
