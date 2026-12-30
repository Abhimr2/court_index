import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from bayesian_calibration import (
    credible_interval_scale,
    estimate_noise_variance,
    estimate_prior_scales,
    interval_diagnostics,
    predictive_variance,
)


@pytest.mark.parametrize("sparse_input", [False, True])
def test_predictive_variance_matches_augmented_intercept_inverse(sparse_input):
    fit = np.array([[1., -1., 0.], [2., 0., 0.], [0., -1., 0.]])
    new = np.array([[1., -1., 0.], [0., 0., 1.], [0., -1., 0.]])
    w, new_w = np.array([2., 1., 4.]), np.array([1., 4., 2.])
    full = np.column_stack([np.ones(len(fit)), fit])
    test = np.column_stack([np.ones(len(new)), new])
    # The last player had no training exposure. Their variance is wholly from the prior.
    precision = full.T @ (w[:, None] * full) + np.diag([0., 2., 3., 0.5])
    cov = 4 * np.linalg.inv(precision)
    expected = np.diag(test @ cov @ test.T) + 4 / new_w
    if sparse_input:
        fit, new = sparse.csr_matrix(fit), sparse.csr_matrix(new)
    result = predictive_variance(fit, new, cov[1:, 1:], 4, w, new_w)
    np.testing.assert_allclose(result, expected)


def test_predictive_variance_batches_and_noise_weights():
    fit = sparse.csr_matrix([[1.], [3.]])
    new = sparse.csr_matrix(np.full((1025, 1), 2.))
    np.testing.assert_allclose(predictive_variance(fit, new, [[3.]], 2.), 3.)
    assert estimate_noise_variance([2, 1], [0, 0], [1, 4]) == 4
    assert estimate_noise_variance([2, 1], [0, 0], [1, 4], unit_predictive_variance=[2, .5]) == 2
    with pytest.raises(ValueError, match="observation noise"):
        estimate_noise_variance([2, 1], [0, 0], [1, 4], unit_predictive_variance=[.5, .5])
    with pytest.raises(ValueError, match="positive"):
        estimate_noise_variance([2, 1], [2, 1])


def test_posterior_diagnostics_separate_label_noise_from_latent_error():
    assert credible_interval_scale([2, 4], [0, 0], [1, 4]) == 4
    assert credible_interval_scale([2, 4], [0, 0], [1, 4], label_variance=[1, 4]) == 3
    with pytest.raises(ValueError, match="positive"):
        credible_interval_scale([0, 0], [0, 0], [1, 1], label_variance=[1, 1])
    report = interval_diagnostics([0, 2], [0, 0], [1, 1], [3, 1])
    assert report["rows"] == 2 and report["level"] == .95
    assert report["coverage"] == .75
    assert report["mean_width"] == pytest.approx(3.919928)
    with pytest.raises(ValueError, match="level"):
        interval_diagnostics([0], [0], [1], level=1)


@pytest.mark.parametrize("cov,noise,weights", [
    ([[1., 0.], [1., 2.]], 1, [1]),
    ([[1.]], 1, [1]),
    (np.eye(2), 0, [1]),
    (np.eye(2), True, [1]),
    (np.eye(2), 1, [True]),
    (np.eye(2), 1, [np.nan]),
    (np.eye(2), 1, [0]),
])
def test_invalid_predictive_inputs(cov, noise, weights):
    with pytest.raises(ValueError):
        predictive_variance([[1, 0]], [[0, 1]], cov, noise, weights)


@pytest.fixture
def forecasts():
    rows = []
    for year in (2019, 2020):
        for player in (1, 2):
            rows.append({
                "season": f"{year}-{(year + 1) % 100:02d}",
                "target_season": f"{year + 1}-{(year + 2) % 100:02d}",
                "season_type": "Regular Season", "player_id": player,
                "is_synthetic": False, "dataset_provenance": "real",
                "trained_through": f"{year + 1}-04-01", "observation_date": f"{year + 1}-04-15",
                "target_start_date": f"{year + 1}-10-01", "target_end_date": f"{year + 2}-04-15",
                "predicted_offensive_rapm": 1., "target_offensive_rapm": 3.,
                "predicted_defensive_rapm": 2., "target_defensive_rapm": -1.,
                "label_offensive_variance": 3., "label_defensive_variance": 5.,
            })
    return pd.DataFrame(rows)


def test_prior_scales_require_multiple_seasons_and_remove_external_label_noise(forecasts):
    cutoff = "2022-10-01"
    assert estimate_prior_scales(forecasts, as_of=cutoff, min_players=2) == {
        "offensive_std": 1., "defensive_std": 2.,
    }
    with pytest.raises(ValueError, match="Insufficient"):
        estimate_prior_scales(forecasts, as_of=cutoff)
    with pytest.raises(ValueError, match="Insufficient"):
        estimate_prior_scales(forecasts.iloc[:2], as_of=cutoff, min_players=2)
    with pytest.raises(ValueError, match="chronology"):
        estimate_prior_scales(forecasts, as_of="2022-04-15", min_players=2)
    with pytest.raises(ValueError, match="chronology"):
        estimate_prior_scales(forecasts.assign(label_available_date=cutoff), as_of=cutoff, min_players=2)


@pytest.mark.parametrize("column,invalid", [
    ("is_synthetic", True),
    ("dataset_provenance", "synthetic"),
    ("player_id", 2),
    ("trained_through", "2020-04-16"),
    ("target_start_date", "2020-04-15"),
    ("target_end_date", "2021-11-15"),
    ("target_season", "2023-24"),
    ("label_defensive_variance", -1.),
    ("label_offensive_variance", 1000.),
    ("predicted_offensive_rapm", np.inf),
])
def test_invalid_calibration_history_rejected(forecasts, column, invalid):
    forecasts.loc[0, column] = invalid
    with pytest.raises(ValueError):
        estimate_prior_scales(forecasts, as_of="2022-10-01", min_players=2)
