from collections.abc import Mapping
from datetime import date
from numbers import Real

import numpy as np
import pandas as pd

from bayesian_rapm import build_bayesian_ratings, prior_availability
from rapm import MIN_SIDE_POSSESSIONS, _design, _vector
from rating_engine import generate_player_ratings, rank_players


def possession_exposure(X, weights=None) -> np.ndarray:
    matrix = _design(X)
    weights = np.ones(matrix.shape[0]) if weights is None else _vector(weights, matrix.shape[0], "weights")
    if np.any(weights <= 0) or not np.isfinite(weights.sum()):
        raise ValueError("Possession weights must be positive with a finite sum.")
    return np.abs(matrix.T @ weights)


def _exposure(exposure, size):
    counts = _vector(exposure, size, "exposure")
    totals = counts.reshape(2, -1).sum(axis=1)
    if np.any(counts < 0) or not np.isfinite(totals).all() or np.any(totals <= 0):
        raise ValueError("Expected nonnegative exposure with positive totals on both sides.")
    return counts


def center_posterior(posterior, covariance, intercept, exposure):
    posterior = np.asarray(posterior)
    size = posterior.size
    if not size or size % 2:
        raise ValueError("Expected one offensive and one defensive coefficient per player.")
    posterior = _vector(posterior, size, "posterior")
    if isinstance(intercept, bool) or not isinstance(intercept, Real) or not np.isfinite(intercept):
        raise ValueError("Expected a finite scoring intercept.")
    covariance = np.asarray(covariance)
    if (covariance.shape != (size, size) or covariance.dtype.kind not in "iuf"
            or not np.isfinite(covariance).all() or not np.allclose(covariance, covariance.T)
            or np.any(np.diag(covariance) < 0)):
        raise ValueError("Expected a finite symmetric covariance matrix with nonnegative variances.")
    counts = _exposure(exposure, size).reshape(2, -1)
    shares = counts / counts.sum(axis=1, keepdims=True)
    means = (shares * posterior.reshape(2, -1)).sum(axis=1)
    centered = (posterior.reshape(2, -1) - means[:, None]).ravel()
    scoring_intercept = float(intercept + 5 * (means[0] - means[1]))

    # Apply the two weighted-mean projections on both axes, without a dense matrix product.
    n = size // 2
    projected = covariance.astype(float, copy=True)
    for side, share in enumerate(shares):
        block = slice(side * n, (side + 1) * n)
        projected[block, :] -= share @ projected[block, :]
        projected[:, block] -= (projected[:, block] @ share)[:, None]
    projected = (projected + projected.T) / 2
    variance = np.diag(projected)
    if np.min(variance) < -1e-10 * max(1.0, np.max(np.diag(covariance))):
        raise ValueError("Centering produced negative variances. Check the posterior covariance.")
    np.fill_diagonal(projected, np.maximum(variance, 0))
    return centered, projected, scoring_intercept


def create_player_ratings(
    player_index: Mapping[int, int], posterior, covariance, exposure, predictions: pd.DataFrame,
    *, model_version: str, observation_date: str | date, synthetic: bool,
) -> pd.DataFrame:
    if not isinstance(model_version, str) or not model_version.strip() or not isinstance(synthetic, bool):
        raise ValueError("Ratings require a model version and an explicit synthetic flag.")
    if not isinstance(observation_date, (str, date)):
        raise ValueError("Expected an observation cutoff date.")
    cutoff = pd.Timestamp(observation_date)
    if pd.isna(cutoff) or cutoff.tz is not None or cutoff != cutoff.normalize():
        raise ValueError("Expected a timezone-free observation cutoff date.")
    available = prior_availability(player_index, predictions)
    provenance = "synthetic" if synthetic else "real"
    if "is_synthetic" in predictions:
        flags = predictions["is_synthetic"]
        if (not pd.api.types.is_bool_dtype(flags) or flags.isna().any() or not flags.eq(synthetic).all()):
            raise ValueError("Prior provenance conflicts with the synthetic flag.")
    if "dataset_provenance" in predictions and not predictions["dataset_provenance"].eq(provenance).fillna(False).all():
        raise ValueError("Prior provenance conflicts with the requested ratings.")
    if "observation_date" in predictions and not predictions.empty:
        dates = pd.to_datetime(predictions["observation_date"], errors="coerce")
        if (dates.isna().any() or dates.dt.tz is not None or dates.nunique() != 1
                or dates.iloc[0] > cutoff):
            raise ValueError("Expected a single prior snapshot available by the ratings cutoff.")

    n = len(player_index)
    counts = _exposure(exposure, 2 * n)
    ratings = build_bayesian_ratings(player_index, posterior, covariance)
    index = ratings["player_id"].map(player_index).to_numpy(dtype=int)
    ratings["player_index"] = index
    ratings["offensive_defensive_covariance"] = np.asarray(covariance)[index, n + index]
    ratings["offensive_possessions"] = counts[index]
    ratings["defensive_possessions"] = counts[n + index]
    ratings["total_possessions"] = counts[index] + counts[n + index]
    limited = np.minimum(counts[index], counts[n + index]) < MIN_SIDE_POSSESSIONS
    ratings["sample_quality"] = np.where(limited, "insufficient_data", "standard")
    ratings["offensive_prior_available"] = available[index]
    ratings["defensive_prior_available"] = available[n + index]
    ratings["prior_available"] = available[index] & available[n + index]
    ratings["model_version"] = model_version
    ratings["observation_date"] = cutoff.date().isoformat()
    ratings["dataset_provenance"] = provenance
    ratings["is_synthetic"] = synthetic
    return rank_players(generate_player_ratings(ratings))
