import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

import bayesian_rapm as br
from bayesian_inputs import validate_snapshot
from lineup_collection import PLAYER_COLUMNS
from matrix_builder import build_design_matrix, create_player_index
from rapm import train_rapm


def _priors(**changes):
    columns = {
        "player_id": [23, 12, 77, 88],
        "predicted_offensive_rapm": [0, np.inf, 2.5, -3],
        "predicted_defensive_rapm": [pd.NA, 1.7, -np.inf, 1.2],
    }
    return pd.DataFrame({**columns, **changes})


def test_two_role_ordering_and_fallback_distinguish_zero_absent_and_nonfinite():
    index = {12: 2, 23: 3, 77: 0, 40: 1}
    prior = _priors()
    np.testing.assert_array_equal(br.build_prior_vector(index, prior), [2.5, 0, 0, 0, 0, 0, 1.7, 0])
    np.testing.assert_array_equal(br.build_prior_variance(index, prior, 2, 3, 5),
                                  [4, 25, 25, 4, 25, 25, 9, 25])
    np.testing.assert_array_equal(br.build_prior_variance(index, prior.iloc[:0]), np.full(8, 16))


@pytest.mark.parametrize("index,changes", [
    ({1: 1}, {}), ({1: 0, 2: 0}, {}), ({-1: 0}, {}), ({1: False}, {}), ({}, {}),
    ({23: 0}, {"player_id": [23, 23, 77, 88]}),
    ({23: 0}, {"player_id": [23, 0, 77, 88]}),
    ({23: 0}, {"player_id": [23, 12.5, 77, 88]}),
    ({23: 0}, {"predicted_defensive_rapm": ["bad", 0, 0, 0]}),
])
def test_prior_builders_reject_the_same_bad_inputs(index, changes):
    for build in (br.build_prior_vector, br.build_prior_variance):
        with pytest.raises(ValueError):
            build(index, _priors(**changes))


@pytest.mark.parametrize("options", [
    {"offensive_std": 0}, {"defensive_std": np.nan}, {"missing_std": np.inf}, {"missing_std": 2},
])
def test_prior_scales_must_be_positive_with_larger_fallback(options):
    with pytest.raises(ValueError):
        br.build_prior_variance({23: 0}, _priors(), **options)


def test_zero_prior_matches_phase2_with_signed_lineups_and_nonuniform_weights():
    rng = np.random.default_rng(32)
    rows = [rng.choice(np.arange(1, 15), 10, replace=False) for _ in range(120)]
    frame = pd.DataFrame(rows, columns=PLAYER_COLUMNS)
    index = create_player_index(frame)
    X = build_design_matrix(frame, index)
    weights = rng.integers(1, 5, len(rows))
    prior = np.zeros(2 * len(index))
    prior[index[4]], prior[len(index) + index[12]] = 4, 3
    y = 105 + 4 * frame[PLAYER_COLUMNS[:5]].eq(4).any(axis=1).to_numpy() \
        - 3 * frame[PLAYER_COLUMNS[5:]].eq(12).any(axis=1).to_numpy()
    expected = train_rapm(X, y, weights, 7)
    beta, intercept = br.train_bayesian_rapm(X, y, np.zeros_like(prior), weights, 7)
    np.testing.assert_allclose(beta, expected.raw_coef_, atol=1e-9)
    np.testing.assert_allclose(X @ beta + intercept, expected.predict(X), atol=1e-9)
    beta, intercept = br.train_bayesian_rapm(X, y, prior, weights, 7)
    np.testing.assert_allclose(beta, prior, atol=1e-9)
    assert intercept == pytest.approx(105)


X_SMALL = np.array([[1., 0], [1, -1], [0, -1], [0, 0]])
Y_SMALL = np.array([7., 8., 0., 4.])
WEIGHTS = np.array([1, 3, 2, 4])
PRIOR = np.array([1.5, 2.0])
SCALES = np.array([0.4, 5.0])


def _reference(alpha, prior, scales):
    # Keep the intercept in a tiny joint Gaussian system, independent of the LSQR implementation.
    design = np.column_stack((np.ones(len(Y_SMALL)), X_SMALL))
    penalty = np.diag(np.r_[0., alpha / scales])
    precision = design.T @ (WEIGHTS[:, None] * design) + penalty
    rhs = design.T @ (WEIGHTS * Y_SMALL) + penalty @ np.r_[0., prior]
    return np.linalg.solve(precision, rhs), np.linalg.inv(precision)[1:, 1:]


@pytest.mark.parametrize("sparse", [True, False])
def test_weighted_posterior_and_full_covariance_match_joint_normal_equations(sparse):
    X = csr_matrix(X_SMALL) if sparse else X_SMALL
    expected, unit_covariance = _reference(1.75, PRIOR, SCALES)
    beta, intercept = br.train_weighted_bayesian_rapm(X, Y_SMALL, PRIOR, SCALES, WEIGHTS, 1.75)
    np.testing.assert_allclose(np.r_[intercept, beta], expected, atol=1e-10)
    assert np.average(Y_SMALL - X @ beta, weights=WEIGHTS) == pytest.approx(intercept)
    covariance, variance, std = br.calculate_posterior_uncertainty(X, SCALES, 8, WEIGHTS, 1.75)
    np.testing.assert_allclose(covariance, 8 * unit_covariance, atol=1e-10)
    np.testing.assert_allclose(covariance, covariance.T)
    assert np.linalg.eigvalsh(covariance).min() >= 0
    np.testing.assert_allclose(variance, np.diag(covariance))
    np.testing.assert_allclose(std ** 2, variance)


def test_unit_variance_matches_uniform_and_integer_weights_match_replication():
    beta, intercept = br.train_bayesian_rapm(X_SMALL, Y_SMALL, PRIOR, WEIGHTS, 2)
    repeats = np.repeat(np.arange(len(WEIGHTS)), WEIGHTS)
    expanded, bias = br.train_weighted_bayesian_rapm(
        X_SMALL[repeats], Y_SMALL[repeats], PRIOR, np.ones(2), alpha=2,
    )
    np.testing.assert_allclose(expanded, beta)
    assert bias == pytest.approx(intercept)


def test_more_evidence_reduces_variance_only_in_observed_directions():
    X = np.array([[-1., 0], [1., 0]])
    covariance, _, _ = br.calculate_posterior_uncertainty(X, SCALES, 6, alpha=3)
    repeated, _, _ = br.calculate_posterior_uncertainty(X, SCALES, 6, [10, 10], alpha=3)
    assert repeated[0, 0] < covariance[0, 0] < 6 * SCALES[0] / 3
    assert repeated[1, 1] == covariance[1, 1] == pytest.approx(6 * SCALES[1] / 3)


@pytest.mark.parametrize("changes", [
    {"weights": [0, 1, 1, 1]}, {"weights": [1, -1, 1, 1]}, {"weights": [1, 1, 1, np.nan]},
    {"weights": [1, 2]}, {"alpha": 0}, {"alpha": np.inf}, {"alpha": True},
    {"prior_variance": [1, 0]}, {"prior_variance": [1, np.inf]}, {"prior_variance": [1]},
    {"X": csr_matrix([[np.nan, 1]] * 4)}, {"X": np.ones((4, 3))},
])
def test_fit_and_covariance_reject_invalid_design_or_scale(changes):
    args = {"X": X_SMALL, "prior_variance": SCALES, "weights": WEIGHTS, **changes}
    with pytest.raises(ValueError):
        br.train_weighted_bayesian_rapm(y=Y_SMALL, prior=PRIOR, **args)
    with pytest.raises(ValueError):
        br.calculate_posterior_uncertainty(noise_variance=1, **args)


def test_invalid_noise_targets_and_evaluation_dimensions():
    for noise in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError):
            br.calculate_posterior_uncertainty(X_SMALL, SCALES, noise)
    with pytest.raises(ValueError):
        br.train_bayesian_rapm(X_SMALL, [1, 3, np.inf, 2], PRIOR)
    with pytest.raises(ValueError):
        br.train_bayesian_rapm(X_SMALL, Y_SMALL, [np.nan, 2])
    with pytest.raises(ValueError):
        br.evaluate_rapm(X_SMALL, Y_SMALL, [1, 4, 5], 0)


def test_tuning_selects_weighted_validation_rmse_with_debutant_offset():
    X = np.array([[-1., 0], [1., 0]])
    args = (X, [-2, 2], [[1, 0], [1, 0]], [-4, 5], np.zeros(2), np.ones(2))
    best, scores = br.tune_bayesian_rapm(
        *args, val_weights=[1, 4], alpha_grid=[6, 1, 3], val_prior_offset=[-4, 4],
    )
    # Predictions before the offset are 4 / (2 + alpha). The weighted optimum is 0.8.
    assert best == 3
    assert scores["rmse"].is_monotonic_increasing
    assert scores.iloc[0]["rmse"] == pytest.approx(.4)
    assert scores.iloc[0]["mae"] == pytest.approx(.32)
    for grid in ([], [0], [np.nan]):
        with pytest.raises(ValueError):
            br.tune_bayesian_rapm(*args, alpha_grid=grid)


def test_comparison_respects_independent_alphas_baseline_and_unseen_priors():
    offset = np.array([1., -1., 0., 2.])
    test_x = X_SMALL[::-1]
    test_y = np.array([11., 1., 1., 9.])
    test_weights = WEIGHTS[::-1]
    scores = br.compare_rapm_models(
        X_SMALL, Y_SMALL, test_x, test_y, PRIOR, SCALES, WEIGHTS, test_weights,
        traditional_alpha=2, bayesian_alpha=3, weighted_alpha=11, test_prior_offset=offset,
    )
    expected = {"League average": np.average(Y_SMALL, weights=WEIGHTS)}
    for name, alpha, mean, scales in (
        ("Traditional RAPM", 2, np.zeros(2), np.ones(2)),
        ("Bayesian RAPM", 3, PRIOR, np.ones(2)),
        ("Weighted Bayesian RAPM", 11, PRIOR, SCALES),
    ):
        fit, _ = _reference(alpha, mean, scales)
        expected[name] = fit[0] + test_x @ fit[1:] + (0 if name == "Traditional RAPM" else offset)
    assert scores["rmse"].is_monotonic_increasing
    assert set(scores["model"]) == set(expected)
    for row in scores.itertuples():
        error = test_y - expected[row.model]
        assert row.mae == pytest.approx(np.average(abs(error), weights=test_weights))
        assert row.rmse == pytest.approx(np.sqrt(np.average(error ** 2, weights=test_weights)))


def test_total_credible_interval_uses_cross_covariance_and_rejects_indefinite_matrices():
    rating = br.build_bayesian_ratings({32: 0}, [4, -1], [[1., .5], [.5, 4.]]).iloc[0]
    assert rating["total_rapm"] == 3
    assert rating["total_std"] == pytest.approx(np.sqrt(6))
    width = 1.959963984540054 * np.sqrt(6)
    assert rating["lower_bound"] == pytest.approx(3 - width)
    assert rating["upper_bound"] == pytest.approx(3 + width)
    for matrix in ([[1, 2], [2, 1]], [[1, 0], [1, 1]], [[1, np.nan], [np.nan, 1]]):
        with pytest.raises(ValueError):
            br.build_bayesian_ratings({32: 0}, [4, -1], matrix)


@pytest.fixture
def snapshot():
    predictions = _priors().assign(
        season="2023-24", season_type="Regular Season", target_season="2024-25",
        is_synthetic=True, dataset_provenance="synthetic", observation_date="2024-04-15",
    )
    possessions = pd.DataFrame({
        "game_date": ["2024-11-02", "2024-10-20"], "season": "2024-25",
        "season_type": "Regular Season", "is_synthetic": True,
    })
    return dict(predictions=predictions, possessions=possessions, season="2024-25",
                trained_through="2024-04-15", synthetic=True)


def test_priors_can_use_labels_available_on_cutoff_but_no_later(snapshot):
    assert validate_snapshot(**snapshot) == "2024-04-15"
    with pytest.raises(ValueError):
        validate_snapshot(**{**snapshot, "trained_through": "2024-04-16"})


@pytest.mark.parametrize("source,field,value", [
    ("predictions", "observation_date", "2024-10-20"),
    ("predictions", "observation_date", "2024-10-21"),
    ("predictions", "observation_date", ["2024-04-14"] + ["2024-04-15"] * 3),
    ("predictions", "player_id", [1, 2, 2, 3]),
    ("predictions", "season", "2022-23"),
    ("predictions", "target_season", "2025-26"),
    ("predictions", "dataset_provenance", "real"),
    ("predictions", "is_synthetic", [True, False, True, True]),
    ("possessions", "game_date", ["2024-11-02", None]),
    ("possessions", "is_synthetic", False),
    ("possessions", "season_type", "Playoffs"),
])
def test_snapshot_rejects_overlap_duplicates_and_mixed_provenance(snapshot, source, field, value):
    snapshot[source][field] = value
    with pytest.raises(ValueError):
        validate_snapshot(**snapshot)
