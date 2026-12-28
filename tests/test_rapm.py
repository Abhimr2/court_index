"""Ridge regression checks with independently constructed five-on-five data."""

import json

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from rapm import (
    calculate_total_impact,
    extract_defensive_impact,
    extract_offensive_impact,
    model_from_dict,
    model_to_dict,
    player_results,
    train_rapm,
)


@pytest.fixture
def synthetic_game():
    """Generate exact linear scoring rates with independent rotations on both ends."""
    rng = np.random.default_rng(28)
    players = 14
    rows = 600
    rotations = np.array([rng.permutation(players)[:10] for _ in range(rows)])
    columns = rotations.copy()
    columns[:, 5:] += players
    signs = np.tile([1] * 5 + [-1] * 5, rows)
    design = csr_matrix((signs, (np.repeat(np.arange(rows), 10), columns.ravel())),
                        shape=(rows, 2 * players))
    weights = rng.integers(1, 5, rows)
    effects = np.zeros(2 * players)
    effects[0] = 7.0
    effects[players + 1] = 4.0
    target = 110 + design @ effects
    return design, target, weights, {i + 101: i for i in range(players)}


def test_recovers_known_effects_signs_and_weighted_reference(synthetic_game):
    design, target, weights, index = synthetic_game
    model = train_rapm(design, target, weights, alpha=1e-6)
    offense = extract_offensive_impact(model, index)
    defense = extract_defensive_impact(model, index)
    # Pairwise differences remove the arbitrary location of each coefficient block.
    assert offense[101] - offense[103] == pytest.approx(7.0, abs=1e-6)
    assert defense[102] - defense[103] == pytest.approx(4.0, abs=1e-6)
    assert defense[102] > 0
    totals = calculate_total_impact(offense, defense)
    assert totals[102] == pytest.approx(offense[102] + defense[102])
    assert model.intercept_ == pytest.approx(np.average(target, weights=weights))
    np.testing.assert_allclose(model.predict(design), target, atol=1e-6, rtol=0)
    np.testing.assert_allclose(model.predict(design), model.raw_intercept_ + design @ model.raw_coef_)
    results = player_results(model, index).set_index("player_id")
    for side in ("offensive", "defensive"):
        counts = results[f"{side}_possessions"]
        assert counts.sum() == 5 * weights.sum()
        assert np.average(results[f"{side}_rapm"], weights=counts) == pytest.approx(0, abs=1e-10)
    np.testing.assert_array_equal(results["total_possessions"], abs(design[:, :14]).T @ weights
                                  + abs(design[:, 14:]).T @ weights)


def test_weighted_ridge_equals_repeating_rows_and_json_restores_exact_predictions(synthetic_game):
    design, target, weights, index = synthetic_game
    model = train_rapm(design, target, weights, alpha=100)
    repeated = np.repeat(np.arange(len(weights)), weights)
    expanded = train_rapm(design[repeated], target[repeated], np.ones(len(repeated)), alpha=100)
    np.testing.assert_allclose(model.coef_, expanded.coef_, atol=1e-8)
    payload = json.loads(json.dumps(model_to_dict(model, index), allow_nan=False, sort_keys=True))
    restored, restored_index = model_from_dict(payload)
    assert restored_index == index
    np.testing.assert_array_equal(restored.predict(design), model.predict(design))
    np.testing.assert_array_equal(restored.raw_coef_, model.raw_coef_)
    payload["coef"][0] += 1
    with pytest.raises(ValueError, match="centering"):
        model_from_dict(payload)


def test_players_seen_in_one_role_are_neutral_in_the_other(synthetic_game):
    design, target, weights, index = synthetic_game
    # Player 101 is observed only on offense, player 102 only on defense.
    keep = (design[:, 14].toarray().ravel() == 0) & (design[:, 1].toarray().ravel() == 0)
    model = train_rapm(design[keep], target[keep], weights[keep], alpha=10)
    assert model.offensive_possessions_[0] > 0
    assert model.defensive_possessions_[1] > 0
    assert extract_defensive_impact(model, index)[101] == 0
    assert extract_offensive_impact(model, index)[102] == 0
    np.testing.assert_allclose(model.predict(design[keep]),
                               model.raw_intercept_ + design[keep] @ model.raw_coef_)


def test_sample_quality_requires_exposure_on_both_sides():
    a = [1] * 5 + [0] * 5
    b = a[::-1]
    design = csr_matrix([a + [-v for v in b], b + [-v for v in a]])
    index = {i + 1: i for i in range(10)}
    for weights, expected in (([499, 600], "insufficient_data"), ([500, 600], "standard")):
        model = train_rapm(design, [100, 120], weights, alpha=50)
        results = player_results(model, index)
        assert set(results["sample_quality"]) == {expected}
        assert results["offensive_possessions"].tolist() == [weights[0]] * 5 + [weights[1]] * 5
        assert results["defensive_possessions"].tolist() == [weights[1]] * 5 + [weights[0]] * 5


def test_invalid_design_targets_and_weights_fail_before_fitting(synthetic_game):
    design, target, weights, index = synthetic_game
    wrong_sign = design.copy()
    wrong_sign.data[0] = -1
    both_roles = csr_matrix([[1] * 5 + [0] * 5 + [-1] * 5 + [0] * 5])
    for bad in (design[:0], design[:, :-1], wrong_sign, both_roles, csr_matrix((1, 20))):
        with pytest.raises(ValueError):
            train_rapm(bad, np.ones(bad.shape[0]), np.ones(bad.shape[0]), 1)
    for alpha in (0, -1, np.nan, np.inf, True):
        with pytest.raises(ValueError, match="alpha"):
            train_rapm(design, target, weights, alpha)
    for bad_target in (target[:-1], target[:, None], target * np.nan):
        with pytest.raises(ValueError, match="y"):
            train_rapm(design, bad_target, weights, 1)
    for bad_weights in (weights[:-1], weights * np.nan, weights * 0, -weights):
        with pytest.raises(ValueError, match="weight"):
            train_rapm(design, target, bad_weights, 1)
    model = train_rapm(design, target, weights, 1)
    with pytest.raises(ValueError, match="two model columns"):
        extract_offensive_impact(model, {1: 0})
    with pytest.raises(ValueError, match="same player IDs"):
        calculate_total_impact({1: 1.0}, {2: 1.0})
