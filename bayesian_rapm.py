from collections.abc import Mapping
from numbers import Integral, Real
from statistics import NormalDist

import numpy as np
import pandas as pd

from scipy import sparse
from scipy.linalg import cholesky, solve
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

from rapm import _check_index, _positive_number, _vector

ALPHA_GRID = [1, 10, 100, 1000, 10000, 100000]
Z_95 = NormalDist().inv_cdf(0.975)


def _player_count(player_index):
    if not isinstance(player_index, Mapping):
        raise ValueError("Expected a player ID to column index mapping")
    _check_index(player_index, 2 * len(player_index))
    return len(player_index)


def _prediction_values(player_index, predictions):
    n = _player_count(player_index)
    columns = ["player_id", "predicted_offensive_rapm", "predicted_defensive_rapm"]
    if (not isinstance(predictions, pd.DataFrame) or not predictions.columns.is_unique
            or not set(columns).issubset(predictions)):
        raise ValueError(f"Expected predictions with unique columns including {columns}")
    if predictions["player_id"].duplicated().any():
        raise ValueError("Duplicate player IDs in statistical priors")

    values = np.full(2 * n, np.nan)
    for player_id, offense, defense in predictions[columns].itertuples(index=False, name=None):
        if not isinstance(player_id, Integral) or isinstance(player_id, bool) or player_id <= 0:
            raise ValueError("Prediction player IDs must be positive integers")
        for offset, prediction in ((0, offense), (n, defense)):
            if pd.api.types.is_scalar(prediction) and pd.isna(prediction):
                continue
            if isinstance(prediction, bool) or not isinstance(prediction, Real):
                raise ValueError("RAPM predictions must be numeric or missing")
            if player_id in player_index and np.isfinite(prediction):
                values[offset + player_index[player_id]] = prediction
    return values


def prior_availability(player_index, predictions):
    return np.isfinite(_prediction_values(player_index, predictions))


def build_prior_vector(player_index, predictions):
    values = _prediction_values(player_index, predictions)
    return np.where(np.isfinite(values), values, 0.0)


def _design_weights(X, weights):
    X = sparse.csr_matrix(X) if sparse.issparse(X) else np.asarray(X)
    if (X.ndim != 2 or not all(X.shape) or X.dtype.kind not in "iuf"
            or not np.isfinite(X.data if sparse.issparse(X) else X).all()):
        raise ValueError("X must be a nonempty two-dimensional finite numeric matrix")
    if weights is None:
        weights = np.ones(X.shape[0])
    weights = _vector(weights, X.shape[0], "weights")
    if np.any(weights <= 0) or not np.isfinite(weights.sum()):
        raise ValueError("Sample weights must be positive and have a finite sum")
    return X.astype(float, copy=False), weights


def _variance_vector(prior_variance, size):
    variance = _vector(prior_variance, size, "prior_variance")
    if np.any(variance <= 0):
        raise ValueError("All prior variances must be positive")
    return variance


def _fit_residuals(X, adjusted_y, weights, alpha):
    model = Ridge(alpha=_positive_number(alpha, "alpha"), fit_intercept=True,
                  solver="lsqr", tol=1e-10, max_iter=10000)
    model.fit(X, adjusted_y, sample_weight=weights)
    if model.n_iter_[0] >= model.max_iter:
        raise RuntimeError("Bayesian RAPM reached the LSQR iteration limit")
    if not np.isfinite(model.coef_).all() or not np.isfinite(model.intercept_):
        raise ValueError("Ridge returned nonfinite coefficients or intercept")
    return model


def train_bayesian_rapm(X, y, prior, weights=None, alpha=1000.0):
    X, weights = _design_weights(X, weights)
    y = _vector(y, X.shape[0], "y")
    prior = _vector(prior, X.shape[1], "prior")
    adjusted_y = y - X @ prior

    model = _fit_residuals(X, adjusted_y, weights, alpha)

    posterior = model.coef_ + prior
    intercept = model.intercept_

    return _vector(posterior, X.shape[1], "posterior"), intercept


def build_prior_variance(
    player_index,
    predictions,
    offensive_std=1.5,
    defensive_std=2.0,
    missing_std=4.0
):
    available = prior_availability(player_index, predictions)
    offensive_std = _positive_number(offensive_std, "offensive_std")
    defensive_std = _positive_number(defensive_std, "defensive_std")
    missing_std = _positive_number(missing_std, "missing_std")
    if missing_std <= max(offensive_std, defensive_std):
        raise ValueError("missing_std must exceed both available prior standard deviations")

    role_std = np.repeat([offensive_std, defensive_std], len(player_index))
    prior = np.square(np.where(available, role_std, missing_std))
    return _variance_vector(prior, len(available))


def train_weighted_bayesian_rapm(
    X,
    y,
    prior,
    prior_variance,
    weights=None,
    alpha=1000.0
):
    X, weights = _design_weights(X, weights)
    y = _vector(y, X.shape[0], "y")
    prior = _vector(prior, X.shape[1], "prior")
    prior_std = np.sqrt(_variance_vector(prior_variance, X.shape[1]))

    adjusted_y = y - X @ prior

    if sparse.issparse(X):
        scaled_X = X.multiply(prior_std).tocsr()
    else:
        scaled_X = X * prior_std

    model = _fit_residuals(scaled_X, adjusted_y, weights, alpha)

    posterior = prior + model.coef_ * prior_std
    intercept = model.intercept_

    return _vector(posterior, X.shape[1], "posterior"), intercept


def calculate_posterior_uncertainty(
    X,
    prior_variance,
    noise_variance,
    weights=None,
    alpha=1000.0
):
    X, weights = _design_weights(X, weights)
    n_features = X.shape[1]
    prior_variance = _variance_vector(prior_variance, n_features)
    alpha = _positive_number(alpha, "alpha")
    noise_variance = _positive_number(noise_variance, "noise_variance")

    # Eliminate the unpenalized intercept without densifying the possession matrix.
    if sparse.issparse(X):
        weighted_X = X.multiply(weights[:, None])
        gram = (X.T @ weighted_X).toarray()
        weighted_sum = np.asarray(X.T @ weights).ravel()
        centered_gram = gram - np.outer(weighted_sum, weighted_sum) / weights.sum()
    else:
        centered = X - np.average(X, axis=0, weights=weights)
        centered_gram = centered.T @ (centered * weights[:, None])

    precision = centered_gram
    precision[np.diag_indices(n_features)] += alpha / prior_variance

    covariance = noise_variance * solve(
        precision,
        np.eye(n_features),
        assume_a="pos"
    )

    covariance = (covariance + covariance.T) / 2
    posterior_variance = np.diag(covariance)
    if not np.isfinite(covariance).all() or np.any(posterior_variance <= 0):
        raise ValueError("Invalid posterior covariance. Check the prior and observation scales.")
    posterior_std = np.sqrt(posterior_variance)

    return covariance, posterior_variance, posterior_std


def tune_bayesian_rapm(
    X_train,
    y_train,
    X_val,
    y_val,
    prior,
    prior_variance,
    train_weights=None,
    val_weights=None,
    alpha_grid=ALPHA_GRID,
    *,
    val_prior_offset=None
):
    X_val, val_weights = _design_weights(X_val, val_weights)
    y_val = _vector(y_val, X_val.shape[0], "y_val")
    if val_prior_offset is not None:
        y_val = y_val - _vector(val_prior_offset, len(y_val), "val_prior_offset")
    if alpha_grid is None or np.isscalar(alpha_grid):
        raise ValueError("alpha_grid must contain at least one positive alpha")
    results = []

    for alpha in alpha_grid:
        posterior, intercept = train_weighted_bayesian_rapm(
            X_train,
            y_train,
            prior,
            prior_variance,
            weights=train_weights,
            alpha=alpha
        )

        metrics = evaluate_rapm(X_val, y_val, posterior, intercept, val_weights)
        results.append({"alpha": alpha, **metrics})

    if not results:
        raise ValueError("alpha_grid must contain at least one positive alpha")
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values("rmse", kind="stable").reset_index(drop=True)

    best_alpha = results_df.iloc[0]["alpha"]

    return best_alpha, results_df


def evaluate_rapm(
    X,
    y,
    coefficients,
    intercept,
    weights=None
):
    X, weights = _design_weights(X, weights)
    y = _vector(y, X.shape[0], "y")
    coefficients = _vector(coefficients, X.shape[1], "coefficients")
    intercept = _vector([intercept], 1, "intercept")[0]
    predictions = X @ coefficients + intercept

    mae = mean_absolute_error(
        y,
        predictions,
        sample_weight=weights
    )

    rmse = np.sqrt(mean_squared_error(
        y,
        predictions,
        sample_weight=weights
    ))

    if not np.isfinite([mae, rmse]).all():
        raise ValueError("Nonfinite RAPM evaluation metrics")
    return {
        "mae": mae,
        "rmse": rmse
    }


def compare_rapm_models(
    X_train,
    y_train,
    X_test,
    y_test,
    prior,
    prior_variance,
    train_weights=None,
    test_weights=None,
    traditional_alpha=1000.0,
    bayesian_alpha=1000.0,
    weighted_alpha=1000.0,
    *,
    test_prior_offset=None
):
    results = []

    coefficients, intercept = train_bayesian_rapm(
        X_train,
        y_train,
        np.zeros_like(prior),
        weights=train_weights,
        alpha=traditional_alpha
    )

    metrics = evaluate_rapm(
        X_test, y_test, coefficients,
        intercept, test_weights
    )

    results.append({
        "model": "Traditional RAPM",
        **metrics
    })

    baseline = np.average(y_train, weights=train_weights)
    results.append({
        "model": "League average",
        **evaluate_rapm(X_test, y_test, np.zeros_like(prior), baseline, test_weights)
    })

    # Only the Bayesian fits can use earlier predictions for previously unseen players.
    if test_prior_offset is not None:
        y_test = np.asarray(y_test, dtype=float) - _vector(
            test_prior_offset, len(y_test), "test_prior_offset"
        )

    coefficients, intercept = train_bayesian_rapm(
        X_train,
        y_train,
        prior,
        weights=train_weights,
        alpha=bayesian_alpha
    )

    metrics = evaluate_rapm(
        X_test, y_test, coefficients,
        intercept, test_weights
    )

    results.append({
        "model": "Bayesian RAPM",
        **metrics
    })

    coefficients, intercept = train_weighted_bayesian_rapm(
        X_train,
        y_train,
        prior,
        prior_variance,
        weights=train_weights,
        alpha=weighted_alpha
    )

    metrics = evaluate_rapm(
        X_test, y_test, coefficients,
        intercept, test_weights
    )

    results.append({
        "model": "Weighted Bayesian RAPM",
        **metrics
    })

    return pd.DataFrame(results).sort_values(
        "rmse", kind="stable"
    ).reset_index(drop=True)


def build_bayesian_ratings(
    player_index,
    posterior,
    covariance
):
    n = _player_count(player_index)
    posterior = _vector(posterior, 2 * n, "posterior")
    covariance = np.asarray(covariance)
    if (covariance.shape != (2 * n, 2 * n) or covariance.dtype.kind not in "iuf"
            or not np.isfinite(covariance).all()
            or not np.allclose(covariance, covariance.T, rtol=1e-10, atol=1e-12)):
        raise ValueError("Expected a finite symmetric 2N × 2N covariance matrix")

    # Centering makes the covariance singular. Allow roundoff in its null space.
    covariance = covariance.astype(float, copy=False)
    check = covariance.copy()
    check[np.diag_indices(2 * n)] += 1e-12 * max(1.0, np.max(np.abs(covariance)))
    try:
        cholesky(check, overwrite_a=True, check_finite=False)
    except np.linalg.LinAlgError as error:
        raise ValueError("Covariance must be positive semidefinite") from error
    results = []

    for player_id, index in player_index.items():

        offensive_rapm = posterior[index]
        defensive_rapm = posterior[n + index]

        total_rapm = offensive_rapm + defensive_rapm

        offensive_std = np.sqrt(max(covariance[index, index], 0.0))
        defensive_std = np.sqrt(max(covariance[n + index, n + index], 0.0))

        total_variance = (
            covariance[index, index]
            + covariance[n + index, n + index]
            + 2 * covariance[index, n + index]
        )

        total_std = np.sqrt(max(total_variance, 0.0))

        lower_bound = total_rapm - Z_95 * total_std
        upper_bound = total_rapm + Z_95 * total_std

        results.append({
            "player_id": player_id,
            "offensive_rapm": offensive_rapm,
            "defensive_rapm": defensive_rapm,
            "total_rapm": total_rapm,
            "offensive_std": offensive_std,
            "defensive_std": defensive_std,
            "total_std": total_std,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound
        })

    return pd.DataFrame(results).sort_values(
        "total_rapm", ascending=False
    ).reset_index(drop=True)


def main():
    player_index = {
        101: 0,
        102: 1,
        103: 2,
        104: 3
    }

    predictions = pd.DataFrame({
        "player_id": [101, 102, 103, 104],
        "predicted_offensive_rapm": [6.0, 7.5, 0.5, 4.0],
        "predicted_defensive_rapm": [0.5, 1.0, 4.5, 2.0]
    })

    prior = build_prior_vector(player_index, predictions)

    X = np.array([
        [1, 0],
        [0, 1],
        [1, 0],
        [0, 1]
    ], dtype=float)

    y = np.array([8.0, 4.0, 8.0, 4.0])

    prior = np.array([5.0, 5.0])

    weights = np.ones(len(y))

    posterior, intercept = train_bayesian_rapm(
        X, y, prior, weights, alpha=1.0
    )

    player_index = {
        101: 0,
        102: 1,
        103: 2,
        104: 3
    }

    predictions = pd.DataFrame({
        "player_id": [101, 102, 103],
        "predicted_offensive_rapm": [6.0, 7.5, 0.5],
        "predicted_defensive_rapm": [0.5, 1.0, 4.5]
    })

    variance = build_prior_variance(player_index, predictions)

    X = np.array([
        [1, 0],
        [0, 1],
        [1, 0],
        [0, 1]
    ], dtype=float)

    y = np.array([8.0, 4.0, 8.0, 4.0])

    prior = np.array([5.0, 5.0])

    prior_variance = np.array([1.0, 4.0])

    posterior, intercept = train_weighted_bayesian_rapm(
        X,
        y,
        prior,
        prior_variance,
        alpha=1.0
    )

    X = np.array([
        [1, 0],
        [0, 1],
        [1, 0],
        [0, 1]
    ], dtype=float)

    prior_variance = np.array([1.0, 4.0])

    covariance, variance, std = calculate_posterior_uncertainty(
        X,
        prior_variance,
        noise_variance=1.0,
        alpha=1.0
    )

    X_train = np.array([
        [1, 0],
        [0, 1],
        [1, 0],
        [0, 1]
    ], dtype=float)

    y_train = np.array([8.0, 4.0, 8.0, 4.0])

    X_val = np.array([
        [1, 0],
        [0, 1]
    ], dtype=float)

    y_val = np.array([7.5, 4.5])

    prior = np.array([5.0, 5.0])

    prior_variance = np.array([1.0, 4.0])

    best_alpha, results = tune_bayesian_rapm(
        X_train,
        y_train,
        X_val,
        y_val,
        prior,
        prior_variance
    )

    X_train = np.array([
        [1, 0],
        [0, 1],
        [1, 0],
        [0, 1]
    ], dtype=float)

    y_train = np.array([8.0, 4.0, 8.0, 4.0])

    X_test = np.array([
        [1, 0],
        [0, 1]
    ], dtype=float)

    y_test = np.array([8.0, 4.0])

    prior = np.array([7.0, 4.0])

    prior_variance = np.array([1.0, 4.0])

    results = compare_rapm_models(
        X_train,
        y_train,
        X_test,
        y_test,
        prior,
        prior_variance,
        traditional_alpha=1.0,
        bayesian_alpha=1.0,
        weighted_alpha=1.0
    )

    player_index = {
        101: 0,
        102: 1
    }

    posterior = np.array([
        6.0, 3.0,
        1.0, 2.0
    ])

    covariance = np.array([
        [0.25, 0.0, 0.1, 0.0],
        [0.0, 1.0, 0.0, 0.2],
        [0.1, 0.0, 0.36, 0.0],
        [0.0, 0.2, 0.0, 0.64]
    ])

    ratings = build_bayesian_ratings(
        player_index,
        posterior,
        covariance
    )

    print(ratings.to_string(index=False))


if __name__ == "__main__":
    main()
