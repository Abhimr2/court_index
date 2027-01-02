import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import dynamic_model as dm


def _one_player():
    return dm.initialize_state({101: 0}, np.array([4., 2.]), np.eye(2), "2024-11-01")


def _offense(day, score, key=None):
    batch = {"date": f"2024-11-{day:02d}", "H": np.array([[1., 0.]]), "y": np.array([float(score)])}
    if key is not None:
        batch["observation_ids"] = [key]
    return batch


def test_original_grid_results_and_stable_tie_order():
    batches = [_offense(day, day + 4) for day in (2, 3, 4)]
    params, results = dm.tune_dynamic_model(_one_player(), batches)
    assert params == {"offensive_process_variance": .05, "defensive_process_variance": 0.,
                      "noise_variance": .5}
    assert len(results) == 64 and results["rmse"].is_monotonic_increasing
    assert results.iloc[0]["mae"] == pytest.approx(1.8569170423277324)
    assert results.iloc[0]["rmse"] == pytest.approx(1.863191875091999)
    # This example observes offense only. All four defensive rates are tied.
    np.testing.assert_allclose(results.head(4)["rmse"], results.iloc[0]["rmse"])
    np.testing.assert_allclose(results.head(4)["defensive_process_variance"], [0, .005, .01, .025])


def test_dataframe_uses_index_and_cross_role_covariance_for_both_signs():
    cov = np.diag([4., 1., 9., 4.])
    cov[0, 2] = cov[2, 0] = -1.5
    cov[1, 3] = cov[3, 1] = .5
    state = dm.initialize_state({82: 1, 21: 0}, [2, 5, 3, -1], cov, "2024-11-01")
    frame = dm.state_to_dataframe(state).set_index("player_id").loc[[21, 82]]
    np.testing.assert_allclose(frame["offensive_std"], [2, 1])
    np.testing.assert_allclose(frame["defensive_std"], [3, 2])
    np.testing.assert_allclose(frame["total_rapm"], [5, 4])
    np.testing.assert_allclose(frame["total_std"], np.sqrt([10, 6]))
    radius = 1.959963984540054 * np.sqrt([10, 6])
    np.testing.assert_allclose(frame["lower_bound"], np.array([5, 4]) - radius)
    np.testing.assert_allclose(frame["upper_bound"], np.array([5, 4]) + radius)
    assert frame["date"].eq(state["date"]).all()


def test_expansion_preserves_both_axes_of_every_existing_covariance():
    factor = np.arange(1., 17.).reshape(4, 4)
    covariance = factor @ factor.T + np.eye(4)
    state = dm.initialize_state({20: 0, 10: 1}, [2, -3, 1, -4], covariance,
                                "2024-11-01", intercept=105)
    state["exposure"] = np.array([7., 8., 3., 5.])
    state["processed_ids"] = frozenset({"earlier"})
    state["last_played_dates"] = {20: state["date"]}
    index = {20: 0, 10: 1, 8: 2, 9: 3}
    new = dm.expand_state(state, index, 12.)
    old_slots, debuts = [0, 1, 4, 5], [2, 3, 6, 7]
    np.testing.assert_array_equal(new["mean"], [2, -3, 0, 0, 1, -4, 0, 0])
    np.testing.assert_array_equal(new["exposure"], [7, 8, 0, 0, 3, 5, 0, 0])
    np.testing.assert_array_equal(new["covariance"][np.ix_(old_slots, old_slots)], covariance)
    np.testing.assert_array_equal(new["covariance"][np.ix_(debuts, debuts)], np.eye(4) * 12.)
    np.testing.assert_array_equal(new["covariance"][np.ix_(debuts, old_slots)], np.zeros((4, 4)))
    assert new["processed_ids"] == {"earlier"} and new["intercept"] == 105
    new["last_played_dates"].clear()
    new["mean"][0] = 99.
    index[70] = 4
    assert state["last_played_dates"] == {20: state["date"]}
    assert state["mean"][0] == 2 and 70 not in new["player_index"]


@pytest.mark.parametrize("index,variance", [
    ({101: 1, 1: 0}, 1.), ({1: 0}, 1.), ({101: 0, 8: 2}, 1.),
    ({101: 0, 8: 1}, 0.), ({101: 0, 8: 1}, np.nan),
])
def test_new_slots_must_append_and_receive_positive_variance(index, variance):
    with pytest.raises(ValueError):
        dm.expand_state(_one_player(), index, variance)


def test_debut_uses_fresh_prior_without_pre_debut_drift_or_noise():
    state = _one_player()
    batch = {
        "date": "2025-01-01", "player_index": {101: 0, 102: 1},
        "H": sparse.csr_matrix([[0., 0., 0., -1.]]), "y": [94.], "observation_ids": ["new"],
    }
    final, history, records = dm.walk_forward(
        state, [batch], 2., intercept=100, history=True, birth_dates={102: "2004-01-01"},
        offensive_process_variance=1., defensive_process_variance=1., entrant_variance=4.,
    )
    assert records[0]["absolute_error"] == 6
    assert final["mean"][3] == pytest.approx(4.)
    assert final["covariance"][3, 3] == pytest.approx(4. / 3.)
    assert final["covariance"][1, 1] == 4. and final["mean"][1] == 0.
    assert final["last_played_dates"] == {102: pd.Timestamp("2025-01-01")}
    assert final["processed_ids"] == {"new"}
    assert history.groupby("date")["player_id"].size().tolist() == [1, 2]
    assert history.loc[history.player_id == 102, "defensive_rapm"].item() == pytest.approx(4.)
    assert state["player_index"] == {101: 0} and not state["processed_ids"]


@pytest.mark.parametrize("as_sparse", [False, True])
def test_weighted_pre_update_errors_intervals_and_trajectory_agree(as_sparse):
    state = dm.initialize_state({11: 0}, [2, 0], np.eye(2), "2024-11-01", intercept=100.)
    first = {"date": "2024-11-02", "H": np.array([[1., 0.], [1., 0.]]),
             "y": [104., 108.], "weights": [1., 3.], "observation_ids": ["a", "b"]}
    second = _offense(3, 105, "c")
    if as_sparse:
        first["H"] = sparse.csr_matrix(first["H"])
        second["H"] = sparse.csr_matrix(second["H"])
    options = {"noise_variance": 4., "offensive_process_variance": 0., "defensive_process_variance": 0.}
    result, history = dm.run_dynamic_model(state, [second, first], **options)
    metrics = dm.evaluate_dynamic_model(state, [first, second], **options)
    # Day 1 scores against 102 on BOTH rows. Day 2 predicts 104.5 after the first update.
    assert metrics["mae"] == pytest.approx((2 + 3 * 6 + .5) / 5)
    assert metrics["rmse"] == pytest.approx(np.sqrt((4 + 3 * 36 + .25) / 5))
    assert metrics["coverage_95"] == pytest.approx(2 / 5)
    widths = 2 * 1.959963984540054 * np.sqrt([1 + 4, 1 + 4/3, .5 + 4])
    assert metrics["mean_width_95"] == pytest.approx(np.average(widths, weights=[1, 3, 1]))
    np.testing.assert_allclose(history.offensive_rapm, [2., 4.5, 4.5 + .5/9])
    np.testing.assert_array_equal(result["exposure"], [5, 0])
    assert result["date"] == pd.Timestamp("2024-11-03") and result["intercept"] == 100.
    assert result["processed_ids"] == {"a", "b", "c"}
    np.testing.assert_array_equal(state["exposure"], [0., 0.])


def test_internal_block_updates_never_change_same_day_forecasts():
    batch = {"date": "2024-11-02", "H": np.tile([1., 0.], (129, 1)), "y": np.full(129, 20.)}
    post, _, records = dm.walk_forward(_one_player(), [batch], .1)
    assert records[0]["absolute_error"] == pytest.approx(129 * 16.)
    assert records[0]["squared_error"] == pytest.approx(129 * 16.**2)
    assert post["mean"][0] > 19.


def test_later_score_cannot_affect_earlier_snapshot_or_error():
    initial = _one_player()
    batches = [_offense(2, 8), _offense(3, 9), _offense(4, 5)]
    state, history, errors = dm.walk_forward(initial, batches, 2., history=True)
    batches[-1] = _offense(4, 1000)
    changed, new_history, new_errors = dm.walk_forward(initial, batches, 2., history=True)
    pd.testing.assert_frame_equal(history.iloc[:-1], new_history.iloc[:-1])
    assert errors[:-1] == new_errors[:-1] and errors[-1] != new_errors[-1]
    assert state["mean"][0] != changed["mean"][0]
    assert state["covariance"][0, 0] == changed["covariance"][0, 0]


def test_inactivity_uses_previous_appearance_then_resets_only_participants():
    state = dm.initialize_state({1: 0, 2: 1}, np.zeros(4), np.eye(4), "2024-01-01")
    state["last_played_dates"] = {1: pd.Timestamp("2023-12-02"), 2: state["date"]}
    games = [
        {"date": "2024-01-11", "H": [[1, 0, 0, 0]], "y": [20.]},
        {"date": "2024-01-21", "H": [[0, 1, 0, 0]], "y": [0.]},
    ]
    final, history = dm.run_dynamic_model(state, games, 4., offensive_process_variance=1.,
                                          defensive_process_variance=0., inactivity_strength=1.)
    # A 30-day gap precedes the first game. Player 1's next gap restarts on Jan 11.
    assert final["mean"][0] == pytest.approx(20 * 16 / 20)
    assert final["covariance"][0, 0] == pytest.approx(16 * 4 / 20 + 7 + 3 * 1.25)
    v2 = 1 + 7 + 13 * 1.25
    assert final["covariance"][1, 1] == pytest.approx(v2 * 4 / (v2 + 4))
    assert final["last_played_dates"] == {1: pd.Timestamp("2024-01-11"), 2: pd.Timestamp("2024-01-21")}
    assert history.loc[history.player_id == 2, "offensive_rapm"].eq(0).all()
    no_inactivity, _ = dm.run_dynamic_model(state, games, 4., offensive_process_variance=1.,
                                            defensive_process_variance=0., inactivity_strength=0.)
    assert no_inactivity["mean"][0] == pytest.approx(20 * 11 / 15)


def test_numeric_age_advances_across_windows_and_matches_single_transition():
    state = _one_player()
    batches = [{"date": date, "H": [[0., 0.]], "y": [0.]} for date in ("2025-05-01", "2025-11-01")]
    options = dict(noise_variance=1., player_ages={101: 22.75}, aging_strength=1.)
    final, _ = dm.run_dynamic_model(state, batches, **options)
    direct = dm.kalman_predict(state, "2025-11-01", player_ages={101: 22.75})
    np.testing.assert_allclose(final["mean"], direct["mean"])
    strength_zero, _ = dm.run_dynamic_model(state, batches, **{**options, "aging_strength": 0.})
    np.testing.assert_array_equal(strength_zero["mean"], state["mean"])


def test_search_warms_up_on_development_and_scores_only_validation():
    grid = {"offensive_process_variance": [0.], "defensive_process_variance": [0.],
            "noise_variance": [1., 4.], "aging_strength": [0., 1.], "inactivity_strength": [0., 1.]}
    initial = _one_player()
    development, validation = [_offense(2, 8)], [_offense(3, 6)]
    best, scores = dm.tune_dynamic_model(initial, validation, param_grid=grid,
                                         development_batches=development)
    assert len(scores) == 8 and best["noise_variance"] == 1.
    # Kalman gain 1/2 gives a forecast of 6. The warm-up residual of 4 never enters this score.
    assert scores.loc[scores.noise_variance == 1., "rmse"].eq(0.).all()
    np.testing.assert_allclose(scores.loc[scores.noise_variance == 4., "mae"], 1.2)
    assert best["aging_strength"] == best["inactivity_strength"] == 0.
    with pytest.raises(ValueError, match="precede"):
        dm.tune_dynamic_model(initial, validation, param_grid=grid, development_batches=validation)


@pytest.mark.parametrize("bad", [
    {"date": "2024-11-01"}, {"date": "2024-10-31"}, {"date": "2024-11-02 01:00"},
    {"date": "2024-11-02T00:00:00Z"}, {"date": "not-a-date"},
    {"H": [[1.]]}, {"y": [np.nan]}, {"weights": [-1.]},
    {"observation_ids": [""]}, {"observation_ids": [None]}, {"observation_ids": ["a", "b"]},
])
def test_invalid_batches_rejected(bad):
    with pytest.raises(ValueError):
        dm.run_dynamic_model(_one_player(), [{**_offense(2, 6), **bad}], 1.)


def test_duplicate_ids_across_initial_state_batches_and_same_day_rejected():
    state = _one_player()
    state["processed_ids"] = frozenset({"phase4-row"})
    for batches in (
        [_offense(2, 6, "phase4-row")],
        [_offense(2, 6, "a"), _offense(3, 6, "a")],
        [_offense(2, 6, "a"), _offense(2, 6, "b")],
        [{"date": "2024-11-02", "H": np.eye(2), "y": [4., 2.], "observation_ids": ["a", "a"]}],
    ):
        with pytest.raises(ValueError):
            dm.evaluate_dynamic_model(state, batches, 1.)
    assert state["processed_ids"] == {"phase4-row"}


def test_tagged_states_require_matching_batch_provenance_and_ids():
    state = {**_one_player(), "phase4_cutoff": "2024-11-01", "is_synthetic": True}
    for batch in (_offense(2, 6), {**_offense(2, 6, "row"), "is_synthetic": False},
                  {**_offense(2, 6), "is_synthetic": True}):
        with pytest.raises(ValueError):
            dm.evaluate_dynamic_model(state, [batch], 1.)


@pytest.mark.parametrize("options", [
    {"noise_variance": []}, {"noise_variance": [0.]}, {"aging_strength": [-1.]},
    {"inactivity_strength": [np.inf]}, {"unknown": [1.]},
])
def test_invalid_search_configurations_rejected(options):
    grid = {"offensive_process_variance": [0.], "defensive_process_variance": [0.],
            "noise_variance": [1.], **options}
    with pytest.raises(ValueError):
        dm.tune_dynamic_model(_one_player(), [_offense(2, 6)], param_grid=grid)
