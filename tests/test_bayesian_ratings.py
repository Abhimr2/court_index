import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from bayesian_ratings import center_posterior, create_player_ratings, possession_exposure
from rating_engine import RATING_SCALE_VERSION, impact_to_overall


def _lineups():
    matrix = np.zeros((11, 22))
    for row in range(11):
        lineup = np.roll(np.arange(11), row)
        matrix[row, lineup[:5]] = 1
        matrix[row, 11 + lineup[5:10]] = -1
    return matrix


def test_center_posterior_preserves_predictions_and_projects_full_covariance():
    X = _lineups()
    weights = np.arange(1, 12)
    exposure = possession_exposure(sparse.csr_matrix(X), weights)
    np.testing.assert_array_equal(exposure, np.abs(X).T @ weights)
    np.testing.assert_array_equal(possession_exposure(X), np.full(22, 5))
    rng = np.random.default_rng(436)
    posterior = rng.normal(size=22)
    factor = rng.normal(size=(22, 22))
    covariance = factor.T @ factor
    original = covariance.copy()
    mean, cov, intercept = center_posterior(posterior, covariance, 110.0, exposure)
    np.testing.assert_allclose(X @ mean + intercept, X @ posterior + 110.0)
    projection = np.eye(22)
    for block in (slice(0, 11), slice(11, 22)):
        projection[block, block] -= exposure[block] / exposure[block].sum()
        assert exposure[block] @ mean[block] == pytest.approx(0, abs=1e-12)
        np.testing.assert_allclose(exposure[block] @ cov[block], 0, atol=1e-10)
    np.testing.assert_allclose(mean, projection @ posterior)
    np.testing.assert_allclose(cov, projection @ covariance @ projection.T, atol=1e-12)
    np.testing.assert_array_equal(covariance, original)
    np.testing.assert_array_equal(cov, cov.T)
    assert np.linalg.eigvalsh(cov).min() >= -1e-12


def test_unexposed_roles_retain_prior_uncertainty_after_centering():
    X = _lineups()
    exposure = possession_exposure(X[:1])
    posterior = np.arange(22)
    mean, cov, intercept = center_posterior(posterior, np.eye(22), 100, exposure)
    np.testing.assert_allclose(X @ mean + intercept, X @ posterior + 100)
    np.testing.assert_allclose(np.diag(cov)[exposure == 0], 1 + 1 / 5)


def _ratings(**changes):
    args = {
        "player_index": {71: 2, 83: 0, 42: 1},
        "posterior": [-10, 0, 10, -2, 0, 2],
        "covariance": np.eye(6),
        "exposure": [500, 400, 500, 600, 200, 600],
        "predictions": pd.DataFrame({
            "player_id": [71, 42],
            "predicted_offensive_rapm": [0, np.nan],
            "predicted_defensive_rapm": [2, 0],
            "is_synthetic": [True, True],
            "dataset_provenance": ["synthetic", "synthetic"],
            "observation_date": ["2024-04-15", "2024-04-15"],
        }),
        "model_version": "test-v1",
        "observation_date": "2025-04-15",
        "synthetic": True,
    }
    args["covariance"][2, 5] = args["covariance"][5, 2] = -0.5
    args.update(changes)
    return create_player_ratings(**args)


def test_player_output_keeps_original_index_and_phase2_mapping():
    result = _ratings()
    assert result["player_id"].tolist() == [71, 42, 83]
    assert result["player_index"].tolist() == [2, 1, 0]
    assert result["rank"].tolist() == [1, 2, 3]
    assert result["overall_rating"].tolist() == [99, 78, 40]
    assert result["overall_rating"].equals(result["total_rapm"].map(impact_to_overall))
    assert result["rating_scale_version"].eq(RATING_SCALE_VERSION).all()
    assert result["sample_quality"].tolist() == ["standard", "insufficient_data", "standard"]
    assert result["total_possessions"].tolist() == [1100, 600, 1100]
    assert result["offensive_prior_available"].tolist() == [True, False, False]
    assert result["defensive_prior_available"].tolist() == [True, True, False]
    assert result["prior_available"].tolist() == [True, False, False]
    assert result["offensive_defensive_covariance"].tolist() == [-0.5, 0, 0]
    assert result.loc[0, "total_std"] == pytest.approx(1)
    assert result["model_version"].eq("test-v1").all()
    assert result["observation_date"].eq("2025-04-15").all()
    assert result["dataset_provenance"].eq("synthetic").all()
    assert result["is_synthetic"].all()


@pytest.mark.parametrize("changes", [
    {"synthetic": False},
    {"synthetic": "False"},
    {"observation_date": "2024-04-14"},
    {"observation_date": "NaT"},
    {"model_version": ""},
    {"exposure": [1, 2, 3, -1, 4, 5]},
])
def test_player_output_rejects_invalid_inputs(changes):
    with pytest.raises(ValueError):
        _ratings(**changes)


@pytest.mark.parametrize("field, values", [
    ("dataset_provenance", ["real", "synthetic"]),
    ("is_synthetic", [True, False]),
    ("observation_date", ["2024-04-15", "2024-04-16"]),
])
def test_player_output_rejects_inconsistent_sources(field, values):
    with pytest.raises(ValueError):
        _ratings(predictions=pd.DataFrame({
            "player_id": [71, 42],
            "predicted_offensive_rapm": [1, 2],
            "predicted_defensive_rapm": [1, 2],
            field: values,
        }))


@pytest.mark.parametrize("exposure", [[0, 0, 1, 1], [np.nan, 1, 2, 1], [1, 2, 3]])
def test_centering_rejects_invalid_exposure(exposure):
    with pytest.raises(ValueError):
        center_posterior(np.ones(4), np.eye(4), 105, exposure)
