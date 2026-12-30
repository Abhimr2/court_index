from __future__ import annotations

from numbers import Integral, Real

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import norm

from bayesian_rapm import _design_weights
from feature_builder import _next_season
from rapm import _positive_number


def _vector(values, name, size=None, *, positive=False):
    vector = np.asarray(values)
    if (vector.ndim != 1 or not vector.size or (size is not None and len(vector) != size)
            or vector.dtype.kind not in "iuf" or not np.isfinite(vector).all()
            or (positive and (vector <= 0).any())):
        raise ValueError(f"Invalid {name}. Expected a finite, aligned vector"
                         + (" of positive values." if positive else "."))
    return vector.astype(float, copy=False)


def _weights(weights, size):
    if weights is None:
        return np.ones(size)
    weights = _vector(weights, "sample weights", size, positive=True)
    if not np.isfinite(weights.sum()):
        raise ValueError("Total sample weight must be finite.")
    return weights


def predictive_variance(X_fit, X_new, covariance, noise_variance, fit_weights=None, new_weights=None):
    X_fit, weights = _design_weights(X_fit, fit_weights)
    X_new, new_weights = _design_weights(X_new, new_weights)
    p = X_fit.shape[1]
    covariance = np.asarray(covariance)
    if (X_new.shape[1] != p or covariance.shape != (p, p)
            or covariance.dtype.kind not in "iuf" or (np.diag(covariance) < 0).any()
            or not np.isfinite(covariance).all() or not np.allclose(covariance, covariance.T)):
        raise ValueError("Expected aligned designs and a finite symmetric posterior covariance.")
    noise = _positive_number(noise_variance, "Noise variance")

    # Marginalize the free intercept. Use the original coefficient coordinates.
    mean = np.asarray(X_fit.T @ weights).ravel() / weights.sum()
    projected = covariance @ mean
    variance = mean @ projected - 2 * np.asarray(X_new @ projected).ravel()
    # Compute diag(X C X') in batches, without materializing a dense possession square.
    for start in range(0, X_new.shape[0], 1024):
        rows = slice(start, start + 1024)
        block = X_new[rows]
        product = block @ covariance
        if sparse.issparse(block):
            variance[rows] += np.asarray(block.multiply(product).sum(axis=1)).ravel()
        else:
            variance[rows] += np.einsum("ij,ij->i", block, product)
    if (variance < -1e-9).any():
        raise ValueError("Negative posterior predictive variance from coefficient covariance.")
    total = np.maximum(variance, 0) + noise * (1 / weights.sum() + 1 / new_weights)
    return _vector(total, "predictive variance", len(new_weights), positive=True)


def estimate_noise_variance(y, predictions, weights=None, *, unit_predictive_variance=None):
    actual = _vector(y, "development outcomes")
    if actual.size < 2:
        raise ValueError("Insufficient development observations to estimate noise.")
    residual = actual - _vector(predictions, "development predictions", actual.size)
    unit = 1 / _weights(weights, actual.size)
    if unit_predictive_variance is not None:
        supplied = _vector(unit_predictive_variance, "unit predictive variance", actual.size, positive=True)
        if (supplied < unit).any():
            raise ValueError("Unit predictive variance must include observation noise.")
        unit = supplied
    return _positive_number(np.mean(residual**2 / unit), "Estimated observation noise variance")


def credible_interval_scale(actual, predicted, variance, *, label_variance=None):
    truth = _vector(actual, "independent development outcomes")
    if truth.size < 2:
        raise ValueError("Insufficient development outcomes to estimate a scale.")
    residual = truth - _vector(predicted, "posterior means", truth.size)
    variance = _vector(variance, "posterior variances", truth.size, positive=True)
    # Omit label_variance only for exact latent truth. Noisy labels need external error estimates.
    squared_error = residual**2
    if label_variance is not None:
        squared_error -= _vector(label_variance, "label variances", truth.size, positive=True)
    return _positive_number(np.mean(squared_error / variance), "Noise-adjusted variance multiplier")


def interval_diagnostics(actual, predicted, variance, weights=None, *, level=0.95):
    actual = _vector(actual, "held-out outcomes")
    errors = actual - _vector(predicted, "predictions", actual.size)
    variance = _vector(variance, "interval variances", actual.size, positive=True)
    weights = _weights(weights, actual.size)
    if not isinstance(level, Real) or not 0 < level < 1:
        raise ValueError("Interval level must be strictly between zero and one.")
    radius = norm.isf((1 - level) / 2) * np.sqrt(variance)
    return {
        "rows": int(actual.size),
        "level": float(level),
        "coverage": float(np.average(np.abs(errors) <= radius, weights=weights)),
        "mean_width": float(np.average(2 * radius, weights=weights)),
    }


def _check_history(history, as_of, min_players):
    dates = ["trained_through", "observation_date", "target_start_date", "target_end_date"]
    if "label_available_date" in history:
        dates.append("label_available_date")
    required = {"player_id", "season", "target_season", "season_type", "is_synthetic",
                "dataset_provenance", *dates}
    for side in ("offensive", "defensive"):
        required.update({f"predicted_{side}_rapm", f"target_{side}_rapm", f"label_{side}_variance"})
    missing = required - set(history)
    if (history.empty or missing or not history.columns.is_unique
            or history[list(required)].isna().any().any()):
        raise ValueError(f"Expected complete prior calibration history. Missing columns: {sorted(missing)}")
    if (not pd.api.types.is_bool_dtype(history["is_synthetic"]) or history["is_synthetic"].any()
            or not history["dataset_provenance"].eq("real").all()
            or not history["season_type"].eq("Regular Season").all()):
        raise ValueError("Prior calibration requires real regular-season out-of-sample forecasts.")
    ids = history["player_id"]
    if (not pd.api.types.is_integer_dtype(ids) or (ids <= 0).any()
            or history.duplicated(["player_id", "target_season"]).any()):
        raise ValueError("Expected one positive integer player ID per target season.")
    if (isinstance(min_players, bool) or not isinstance(min_players, Integral) or min_players < 2
            or ids.nunique() < min_players or history["target_season"].nunique() < 2):
        raise ValueError("Insufficient distinct players or target seasons for prior calibration.")

    windows = history[["season", "target_season", *dates]].drop_duplicates().copy()
    cutoff = pd.Timestamp(as_of)
    if pd.isna(cutoff) or cutoff.tzinfo is not None or cutoff != cutoff.normalize():
        raise ValueError("Invalid calibration cutoff date.")
    for column in dates:
        values = pd.to_datetime(windows[column], errors="coerce")
        if values.isna().any() or values.dt.tz is not None or not values.eq(values.dt.normalize()).all():
            raise ValueError(f"Invalid dates in {column}.")
        windows[column] = values
    for row in windows.itertuples(index=False):
        available = getattr(row, "label_available_date", row.target_end_date)
        if (row.target_season != _next_season(row.season)
                or not row.trained_through <= row.observation_date < row.target_start_date
                <= row.target_end_date <= available < cutoff):
            raise ValueError("Forecast training, target window or label availability violates chronology.")
        year = int(row.season[:4])
        if (not year <= row.observation_date.year <= year + 1
                or not year + 1 <= row.target_start_date.year <= row.target_end_date.year <= year + 2):
            raise ValueError("Forecast or target dates lie outside their seasons.")
    periods = windows[["target_season", "observation_date", "target_start_date", "target_end_date"]]
    periods = periods.drop_duplicates().sort_values("target_season")
    if (periods["target_season"].duplicated().any()
            or (periods["target_start_date"] <= periods["target_end_date"].shift()).any()):
        raise ValueError("Expected one non-overlapping target window per season.")


def estimate_prior_scales(history, *, as_of, min_players=100):
    _check_history(history, as_of, min_players)
    scales = {}
    for side in ("offensive", "defensive"):
        forecast = _vector(history[f"predicted_{side}_rapm"], "historical forecast")
        outcome = _vector(history[f"target_{side}_rapm"], "historical RAPM")
        noise = _vector(history[f"label_{side}_variance"], "label variances", positive=True)
        mse = np.mean((outcome - forecast)**2 - noise)
        scales[f"{side}_std"] = float(np.sqrt(_positive_number(mse, f"Noise-adjusted {side} variance")))
    return scales
