from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from bayesian_calibration import estimate_noise_variance, interval_diagnostics, predictive_variance
from bayesian_inputs import validate_snapshot
from bayesian_rapm import (
    ALPHA_GRID, build_prior_variance, build_prior_vector, calculate_posterior_uncertainty,
    compare_rapm_models, train_weighted_bayesian_rapm, tune_bayesian_rapm,
)
from bayesian_ratings import center_posterior, create_player_ratings, possession_exposure
from evaluation import _split_summary, chronological_split
from matrix_builder import (
    build_design_matrix, build_sample_weights, build_target_vector, create_player_index,
)

MODEL_VERSION = "courtindex-bayesian-rapm-v1"


@dataclass
class Fold:
    index: dict[int, int]
    X: csr_matrix
    y: np.ndarray
    weights: np.ndarray
    prior: np.ndarray
    variance: np.ndarray
    X_next: csr_matrix
    y_next: np.ndarray
    next_weights: np.ndarray
    offset: np.ndarray
    extra_variance: np.ndarray


def make_fold(fit, future, predictions, scales):
    if fit["game_date"].max() >= future["game_date"].min():
        raise ValueError("Fitting dates must strictly precede scoring dates.")
    index = create_player_index(fit)
    n = len(index)
    # Temporary columns identify debuts only when scoring. Never expand the fitted roster.
    extended = index.copy()
    for player in sorted(create_player_index(future).keys() - index.keys()):
        extended[player] = len(extended)
    matrix = build_design_matrix(future, extended)
    m = len(extended)
    keep = np.r_[0:n, m:m + n]
    new = np.r_[n:m, m + n:2 * m]
    prior = build_prior_vector(extended, predictions)
    variance = build_prior_variance(extended, predictions, **scales)
    unseen = matrix[:, new]
    return Fold(
        index, build_design_matrix(fit, index), build_target_vector(fit), build_sample_weights(fit),
        prior[keep], variance[keep], matrix[:, keep], build_target_vector(future),
        build_sample_weights(future), unseen @ prior[new], unseen.power(2) @ variance[new],
    )


def select_penalties(fold, alpha_grid):
    grid = tuple(alpha_grid)
    unit = np.ones_like(fold.prior)
    searches = {}
    for name, mean, scale, offset in (
        ("traditional", np.zeros_like(fold.prior), unit, None),
        ("uniform", fold.prior, unit, fold.offset),
        ("varying", fold.prior, fold.variance, fold.offset),
    ):
        alpha, scores = tune_bayesian_rapm(
            fold.X, fold.y, fold.X_next, fold.y_next, mean, scale,
            fold.weights, fold.next_weights, grid, val_prior_offset=offset,
        )
        searches[name] = {
            "alpha": float(alpha), "validation": scores.to_dict("records"),
            "at_grid_boundary": bool(alpha in (min(grid), max(grid))),
        }
    return searches


def _posterior(fold, alpha, noise):
    beta, intercept = train_weighted_bayesian_rapm(
        fold.X, fold.y, fold.prior, fold.variance, fold.weights, alpha,
    )
    covariance, _, _ = calculate_posterior_uncertainty(
        fold.X, fold.variance, noise, fold.weights, alpha,
    )
    predicted = fold.X_next @ beta + intercept + fold.offset
    variance = predictive_variance(
        fold.X, fold.X_next, covariance, noise, fold.weights, fold.next_weights,
    )
    # Independent priors for players with no fit rows have no posterior cross-covariance.
    variance += (noise / alpha) * fold.extra_variance
    return beta, intercept, covariance, predicted, variance


def _truth_coverage(truth, ratings):
    reference = truth.loc[ratings["player_id"]].copy()
    for side, column in (("offense", "offensive_possessions"), ("defense", "defensive_possessions")):
        reference[side] -= np.average(reference[side], weights=ratings[column])
    reference["total"] = reference["offense"] + reference["defense"]
    return {
        role: interval_diagnostics(reference[column], ratings[f"{role}_rapm"], ratings[f"{role}_std"] ** 2)
        for role, column in (("offensive", "offense"), ("defensive", "defense"), ("total", "total"))
    }


def fit_and_evaluate(frame, predictions, scales, *, season, trained_through, synthetic,
                     truth=None, alpha_grid=ALPHA_GRID):
    validate_snapshot(predictions, frame, season=season, trained_through=trained_through, synthetic=synthetic)
    if truth is not None and not synthetic:
        raise ValueError("Fictional latent effects are only available for synthetic diagnostics.")
    train, validation, test = chronological_split(frame)
    early = make_fold(train, validation, predictions, scales)
    searches = select_penalties(early, alpha_grid)
    alpha = searches["varying"]["alpha"]
    _, _, _, val_pred, unit_variance = _posterior(early, alpha, 1.0)
    noise = estimate_noise_variance(
        early.y_next, val_pred, early.next_weights, unit_predictive_variance=unit_variance,
    )
    periods = {
        "train": _split_summary(train, early.index),
        "validation": _split_summary(validation, early.index),
    }

    development = pd.concat([train, validation], ignore_index=True)
    fold = make_fold(development, test, predictions, scales)
    periods["development"] = _split_summary(development, fold.index)
    periods["test"] = _split_summary(test, fold.index)
    metrics = compare_rapm_models(
        fold.X, fold.y, fold.X_next, fold.y_next, fold.prior, fold.variance,
        fold.weights, fold.next_weights, searches["traditional"]["alpha"],
        searches["uniform"]["alpha"], alpha, test_prior_offset=fold.offset,
    )
    beta, intercept, covariance, predicted, variance = _posterior(fold, alpha, noise)
    intervals = {
        "validation_predictive": interval_diagnostics(early.y_next, val_pred, noise * unit_variance,
                                                      early.next_weights),
        "test_predictive": interval_diagnostics(fold.y_next, predicted, variance, fold.next_weights),
    }
    exposure = possession_exposure(fold.X, fold.weights)
    centered, centered_cov, adjusted = center_posterior(beta, covariance, intercept, exposure)
    cutoff = periods["development"]["date_end"]
    ratings = create_player_ratings(
        fold.index, centered, centered_cov, exposure, predictions,
        model_version=MODEL_VERSION, observation_date=cutoff, synthetic=synthetic,
    )
    ratings["season"] = season
    ratings["season_type"] = "Regular Season"
    if truth is not None:
        intervals["synthetic_latent"] = _truth_coverage(truth, ratings)
    report = {
        "periods": periods, "observation_date": cutoff, "searches": searches,
        "noise_variance": noise, "league_average": float(np.average(fold.y, weights=fold.weights)),
        "test_metrics": metrics.to_dict("records"), "intervals": intervals,
        "selection": "independent minimum weighted validation RMSE, grid order breaks ties",
        "noise_method": "validation residual mean square divided rowwise by unit predictive variance",
        "fitted_model": "varying", "prior_variance_multiplier": noise / alpha,
    }
    arrays = {
        "player_ids": np.array(list(fold.index), dtype=np.int64),
        "posterior": centered, "covariance": centered_cov, "intercept": np.array(adjusted),
        "raw_posterior": beta, "raw_covariance": covariance, "raw_intercept": np.array(intercept),
        "exposure": exposure, "prior": fold.prior, "prior_variance": fold.variance,
    }
    return ratings, arrays, report
