"""Possession-weighted regularized adjusted plus-minus (RAPM)."""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral, Real
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.linear_model import Ridge


# A reporting convention, not a statistical confidence interval.
MIN_SIDE_POSSESSIONS = 500
FORMAT_VERSION = 1


def _positive_number(value: Real, name: str) -> float:
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not np.isfinite(value) or value <= 0):
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _vector(values: Any, length: int, name: str) -> np.ndarray:
    vector = np.asarray(values)
    if vector.shape != (length,) or vector.dtype.kind not in "iuf" or not np.isfinite(vector).all():
        raise ValueError(f"{name} must be a vector of {length} finite numbers")
    return vector.astype(float, copy=False)


def _check_index(player_index: Mapping[int, int], features: int) -> None:
    if len(player_index) * 2 != features or not player_index:
        raise ValueError("Expected two model columns per indexed player")
    for player_id, column in player_index.items():
        if not isinstance(player_id, Integral) or isinstance(player_id, bool) or player_id <= 0:
            raise ValueError("Player IDs must be positive integers")
        if not isinstance(column, Integral) or isinstance(column, bool):
            raise ValueError("Player column offsets must be integers")
    if set(player_index.values()) != set(range(len(player_index))):
        raise ValueError("Player column offsets must be unique and contiguous from zero")


def _design(X: csr_matrix) -> csr_matrix:
    """Check the ten entries used to derive counts and the centering correction."""
    matrix = csr_matrix(X)
    rows, columns = matrix.shape
    if not rows or columns < 20 or columns % 2:
        raise ValueError("Expected a nonempty P × 2N design with at least ten players")
    if matrix.dtype.kind not in "iuf":
        raise ValueError("The design matrix must be real-valued")
    if not matrix.has_canonical_format:
        matrix = matrix.copy()
        matrix.sum_duplicates()
    if not np.all(np.diff(matrix.indptr) == 10):
        raise ValueError("Every RAPM row must have ten distinct player columns")

    # Canonical CSR stores each row's columns in increasing order. These are
    # views of the nonzero entries, so the full player matrix stays sparse.
    n = columns // 2
    slots = matrix.indices.reshape(rows, 10)
    signs = matrix.data.reshape(rows, 10)
    if (np.any(slots[:, 4] >= n) or np.any(slots[:, 5] < n)
            or not np.all(signs[:, :5] == 1) or not np.all(signs[:, 5:] == -1)):
        raise ValueError("Each row requires five offensive +1s and five defensive -1s")
    for position in range(5):
        if np.any(slots[:, position, None] + n == slots[:, 5:]):
            raise ValueError("A player cannot appear on both sides of a possession")
    return matrix.astype(float, copy=False)


def _center(model: Ridge) -> None:
    """Center observed roles without changing fitted values. Unseen roles stay neutral."""
    n = len(model.offensive_possessions_)
    offense = model.raw_coef_[:n]
    defense = model.raw_coef_[n:]
    model.offensive_mean_ = float(np.average(offense, weights=model.offensive_possessions_))
    model.defensive_mean_ = float(np.average(defense, weights=model.defensive_possessions_))
    model.coef_ = np.concatenate([
        np.where(model.offensive_possessions_ > 0, offense - model.offensive_mean_, 0.0),
        np.where(model.defensive_possessions_ > 0, defense - model.defensive_mean_, 0.0),
    ])
    # The design adds five offensive effects and subtracts five defensive ones.
    model.intercept_ = model.raw_intercept_ + 5 * (model.offensive_mean_ - model.defensive_mean_)


def train_rapm(X: csr_matrix, y: np.ndarray, weights: np.ndarray, alpha: float) -> Ridge:
    """Fit weighted ridge on scoring rates, then center each role by possessions."""
    matrix = _design(X)
    targets = _vector(y, matrix.shape[0], "y")
    weights = _vector(weights, matrix.shape[0], "weights")
    if np.any(weights <= 0):
        raise ValueError("Every possession weight must be positive")
    model = Ridge(alpha=_positive_number(alpha, "alpha"), solver="lsqr",
                  fit_intercept=True, tol=1e-10, max_iter=10000)
    model.fit(matrix, targets, sample_weight=weights)
    if model.n_iter_[0] >= model.max_iter:
        raise RuntimeError("Ridge reached its iteration limit. Check data quality and alpha.")
    if not np.isfinite(model.coef_).all() or not np.isfinite(model.intercept_):
        raise ValueError("Ridge produced non-finite estimates. Check the targets and weights.")

    # X.T @ weights adds each row's exposure once to each participating player.
    signed_counts = matrix.T @ weights
    n = matrix.shape[1] // 2
    model.offensive_possessions_ = signed_counts[:n]
    model.defensive_possessions_ = -signed_counts[n:]
    model.raw_coef_ = model.coef_.copy()
    model.raw_intercept_ = float(model.intercept_)
    _center(model)
    return model


def extract_offensive_impact(model: Ridge, player_index: Mapping[int, int]) -> dict[int, float]:
    """Return offensive points added per 100 possessions relative to the reference."""
    _check_index(player_index, len(model.coef_))
    return {player: float(model.coef_[i]) for player, i in player_index.items()}


def extract_defensive_impact(model: Ridge, player_index: Mapping[int, int]) -> dict[int, float]:
    """Return points prevented. The design already supplies the minus sign."""
    _check_index(player_index, len(model.coef_))
    n = len(player_index)
    return {player: float(model.coef_[n + i]) for player, i in player_index.items()}


def calculate_total_impact(
    offense: Mapping[int, float], defense: Mapping[int, float]
) -> dict[int, float]:
    """Add the two role estimates for each player ID."""
    if offense.keys() != defense.keys():
        raise ValueError("Offensive and defensive impacts must have the same player IDs")
    totals = {player: float(offense[player] + defense[player]) for player in offense}
    if not all(np.isfinite(value) for value in totals.values()):
        raise ValueError("Expected finite player impacts")
    return totals


def player_results(model: Ridge, player_index: Mapping[int, int]) -> pd.DataFrame:
    """Summarize centered impacts and flag players with limited data on either side."""
    offense = extract_offensive_impact(model, player_index)
    defense = extract_defensive_impact(model, player_index)
    total = calculate_total_impact(offense, defense)
    records = []
    for player, i in player_index.items():
        off_count = model.offensive_possessions_[i]
        def_count = model.defensive_possessions_[i]
        limited = min(off_count, def_count) < MIN_SIDE_POSSESSIONS
        records.append({
            "player_id": player,
            "offensive_rapm": offense[player],
            "defensive_rapm": defense[player],
            "total_rapm": total[player],
            "offensive_possessions": off_count,
            "defensive_possessions": def_count,
            "total_possessions": off_count + def_count,
            "sample_quality": "insufficient_data" if limited else "standard",
        })
    return pd.DataFrame(records)


def model_to_dict(model: Ridge, player_index: Mapping[int, int]) -> dict[str, Any]:
    """Encode a prediction model as JSON-compatible numbers, lists and mappings."""
    _check_index(player_index, len(model.coef_))
    return {
        "format_version": FORMAT_VERSION,
        "player_index": {str(player): int(i) for player, i in player_index.items()},
        "alpha": model.alpha,
        "solver": model.solver,
        "tol": model.tol,
        "max_iter": model.max_iter,
        "fit_intercept": model.fit_intercept,
        "coef": model.coef_.tolist(),
        "intercept": model.intercept_,
        "raw_coef": model.raw_coef_.tolist(),
        "raw_intercept": model.raw_intercept_,
        "offensive_mean": model.offensive_mean_,
        "defensive_mean": model.defensive_mean_,
        "offensive_possessions": model.offensive_possessions_.tolist(),
        "defensive_possessions": model.defensive_possessions_.tolist(),
        "min_side_possessions": MIN_SIDE_POSSESSIONS,
    }


def model_from_dict(payload: Mapping[str, Any]) -> tuple[Ridge, dict[int, int]]:
    """Restore a prediction model and check that centered and raw estimates agree."""
    if payload.get("format_version") != FORMAT_VERSION:
        raise ValueError("Unsupported CourtIndex RAPM format")
    try:
        mapping = payload["player_index"]
        if not isinstance(mapping, dict) or any(
            not isinstance(key, str) or not key.isascii() or not key.isdecimal()
            or key.startswith("0") for key in mapping
        ):
            raise ValueError("Saved player IDs must be positive integer strings")
        index = {int(player): i for player, i in mapping.items()}
        n = len(index)
        _check_index(index, 2 * n)
        if payload["solver"] != "lsqr" or payload["fit_intercept"] is not True:
            raise ValueError("Expected a ridge model with LSQR and an intercept")
        model = Ridge(alpha=_positive_number(payload["alpha"], "alpha"), solver="lsqr",
                      tol=_positive_number(payload["tol"], "tol"), max_iter=payload["max_iter"])
        model.n_features_in_ = 2 * n
        model.raw_coef_ = _vector(payload["raw_coef"], 2 * n, "raw_coef")
        model.raw_intercept_ = float(_vector([payload["raw_intercept"]], 1, "raw_intercept")[0])
        off = _vector(payload["offensive_possessions"], n, "offensive_possessions")
        defense = _vector(payload["defensive_possessions"], n, "defensive_possessions")
        if (np.any(off < 0) or np.any(defense < 0) or off.sum() <= 0
                or not np.isclose(off.sum(), defense.sum())):
            raise ValueError("Invalid saved possession counts")
        model.offensive_possessions_ = off
        model.defensive_possessions_ = defense
        _center(model)
        saved = _vector(payload["coef"], 2 * n, "coef")
        if not np.allclose(saved, model.coef_, atol=1e-12, rtol=1e-12):
            raise ValueError("Saved coefficients disagree with the recorded centering")
        for key in ("intercept", "offensive_mean", "defensive_mean"):
            value = _vector([payload[key]], 1, key)[0]
            if not np.isclose(value, getattr(model, key + "_"), atol=1e-12, rtol=1e-12):
                raise ValueError(f"Saved {key} disagrees with the recorded centering")
        # Keep the exact serialized values even on systems with different BLAS routines.
        model.coef_ = saved
        model.intercept_ = float(payload["intercept"])
    except KeyError as error:
        raise ValueError(f"Missing RAPM model field: {error.args[0]}") from error
    return model, index
