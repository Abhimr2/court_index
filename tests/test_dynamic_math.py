import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from dynamic_model import initialize_state, kalman_predict, kalman_update


def _state():
    return initialize_state({10: 0}, [3., 2.], [[2., .5], [.5, 1.]], "2024-11-01", intercept=109.)


def test_state_owns_inputs_and_zero_time_prediction_is_a_copy():
    index = {10: 0}
    mean, covariance = np.array([3., 2.]), np.array([[2., .5], [.5, 1.]])
    state = initialize_state(index, mean, covariance, "2024-11-01", intercept=109.)
    index.clear()
    mean.fill(100)
    covariance.fill(100)
    state["last_played_dates"][10] = state["date"]
    state["processed_ids"] = frozenset({"g1:2"})
    state["model_version"] = "test"
    predicted = kalman_predict(state, state["date"])
    for key in ("mean", "covariance", "exposure"):
        np.testing.assert_array_equal(predicted[key], _state()[key])
        assert not np.shares_memory(predicted[key], state[key])
    assert predicted["intercept"] == 109. and predicted["model_version"] == "test"
    assert predicted["processed_ids"] == state["processed_ids"]
    predicted["player_index"].clear()
    predicted["last_played_dates"].clear()
    assert state["player_index"] == {10: 0}
    assert state["last_played_dates"] == {10: pd.Timestamp("2024-11-01")}


@pytest.mark.parametrize("bad", [
    {"player_index": {}}, {"player_index": {1: 1}}, {"player_index": {1: 0, 2: 0}},
    {"player_index": {False: 0}}, {"player_index": {1: False}}, {"player_index": {-1: 0}},
    {"posterior": [1.]}, {"posterior": [[1., 2.]]}, {"posterior": [np.nan, 2.]},
    {"covariance": np.eye(3)}, {"covariance": [[1., 2.], [2., 1.]]},
    {"covariance": [[1., .1], [0., 1.]]}, {"covariance": [[1., 0.], [0., np.inf]]},
    {"intercept": np.nan}, {"intercept": True}, {"date": pd.NaT}, {"date": None},
    {"date": "2024-01-01T00:00:00Z"}, {"date": "2024-01-01T05:00:00"},
])
def test_invalid_initial_state_rejected(bad):
    args = dict(player_index={1: 0}, posterior=[1., 2.], covariance=np.eye(2), date="2024-01-01")
    with pytest.raises(ValueError):
        initialize_state(**{**args, **bad})


def test_singular_covariance_accepts_exact_constraints_without_adding_variance():
    covariance = np.array([[1., -1.], [-1., 1.]])
    state = initialize_state({2: 0}, [0., 0.], covariance, "2024-11-01")
    np.testing.assert_array_equal(state["covariance"], covariance)
    updated = kalman_update(state, [[1., 1.]], [1.], 5.)
    np.testing.assert_array_equal(updated["covariance"], covariance)
    np.testing.assert_array_equal(updated["mean"], [0., 0.])


def test_role_variance_accumulates_per_calendar_day_without_dropping_cross_covariance():
    state = _state()
    future = kalman_predict(state, "2024-11-11", .05, 0.)
    np.testing.assert_array_equal(future["mean"], state["mean"])
    np.testing.assert_allclose(future["covariance"], [[2.5, .5], [.5, 1.]])
    assert future["date"] == pd.Timestamp("2024-11-11") and future["intercept"] == 109.
    np.testing.assert_array_equal(state["covariance"], _state()["covariance"])


@pytest.mark.parametrize("bad", [
    {"new_date": "2024-10-31"}, {"new_date": pd.NaT}, {"offensive_process_variance": -1.},
    {"offensive_process_variance": np.inf}, {"defensive_process_variance": np.nan},
    {"defensive_process_variance": False},
])
def test_invalid_prediction_rejected(bad):
    with pytest.raises(ValueError):
        kalman_predict(_state(), **{"new_date": "2024-11-02", **bad})


def test_scalar_signed_observation_propagates_across_roles_and_preserves_intercept():
    state = _state()
    # Defensive slot enters with -1. Innovation = 104 - (109 - 2) = -3, S = 1 + 4/2.
    updated = kalman_update(state, [[0., -1.]], [104.], 4., weights=[2.])
    np.testing.assert_allclose(updated["mean"], [3.5, 3.])
    np.testing.assert_allclose(updated["covariance"],
                               state["covariance"] - np.outer([.5, 1.], [.5, 1.]) / 3)
    assert updated["intercept"] == state["intercept"] and updated["date"] == state["date"]
    untouched = kalman_update(state, [[1., 0.]], [3.], 4., intercept=0.)
    np.testing.assert_array_equal(untouched["mean"], state["mean"])
    assert untouched["intercept"] == 0.
    np.testing.assert_array_equal(state["mean"], _state()["mean"])


@pytest.mark.parametrize("block_size", [1, 7, 64, 1000])
def test_sparse_and_dense_blocks_match_joint_normal_equations(block_size, monkeypatch):
    rng = np.random.default_rng(22)
    factor = rng.normal(size=(8, 8))
    prior = factor @ factor.T + np.eye(8)
    state = initialize_state({i + 10: i for i in range(4)}, rng.normal(size=8), prior,
                             "2024-11-01", intercept=108.)
    H = rng.integers(-1, 2, (131, 8)).astype(float)
    y = rng.normal(108., 3., len(H))
    weights = rng.uniform(.25, 5., len(H))
    precision = np.linalg.inv(prior)
    expected_cov = np.linalg.inv(precision + H.T @ (weights[:, None] * H) / 4.)
    expected_mean = expected_cov @ (precision @ state["mean"] + H.T @ (weights * (y - 108.)) / 4.)
    monkeypatch.setattr(sparse.csr_matrix, "toarray", lambda *a, **kw: pytest.fail("Densified sparse H"))
    for matrix in (H, sparse.csr_matrix(H), sparse.csc_matrix(H)):
        result = kalman_update(state, matrix, y, 4., weights=weights, block_size=block_size)
        np.testing.assert_allclose(result["mean"], expected_mean, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(result["covariance"], expected_cov, atol=1e-11, rtol=1e-11)
        np.testing.assert_array_equal(result["covariance"], result["covariance"].T)
        assert np.linalg.eigvalsh(result["covariance"]).min() >= -1e-12


def test_positive_noise_preserves_small_residual_variance():
    state = initialize_state({1: 0}, [0., 0.], np.eye(2), "2024-01-01")
    result = kalman_update(state, [[1., 0.]], [1.], 1e-18)
    assert result["covariance"][0, 0] == pytest.approx(1e-18, abs=1e-30)
    assert result["covariance"][1, 1] == 1.


@pytest.mark.parametrize("bad", [
    {"H": [[1.]]}, {"H": [[1., np.nan]]}, {"H": np.empty((0, 2))},
    {"H": sparse.csr_matrix([[1., np.inf]])}, {"y": []}, {"y": [np.nan]},
    {"noise_variance": 0}, {"noise_variance": -1}, {"noise_variance": np.inf},
    {"weights": [0]}, {"weights": [-1]}, {"weights": [1, 1]}, {"weights": [np.nan]},
    {"intercept": np.inf}, {"block_size": 0}, {"block_size": True},
])
def test_invalid_update_rejected(bad):
    args = dict(H=[[1., 0.]], y=[0.], noise_variance=1.)
    with pytest.raises(ValueError):
        kalman_update(_state(), **{**args, **bad})
