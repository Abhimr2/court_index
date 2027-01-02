import json

import numpy as np
import pandas as pd
import pytest

from dynamic_artifacts import MODEL_VERSION, load_checkpoint, save_checkpoint
from dynamic_inputs import build_batches
from dynamic_model import initialize_state, kalman_predict, walk_forward
from lineup_collection import PLAYER_COLUMNS
from phase6_dynamic import forecast_without_updates, run_dynamic, tune_dynamic


PARAMETERS = dict(offensive_process_variance=0.003, defensive_process_variance=0.002,
                  aging_strength=1., inactivity_strength=0.5, noise_variance=10250.,
                  entrant_variance=19.)
AGES = {1: 32., 2: 22., 3: np.nan}


def _sample():
    index = {i: 10 - i for i in range(10, 0, -1)}
    rng = np.random.default_rng(140)
    factor = rng.normal(size=(20, 6))
    state = initialize_state(index, rng.normal(size=20), np.eye(20) + factor @ factor.T,
                             "2023-04-09", intercept=111.)
    state.update(
        is_synthetic=True, dataset_provenance="synthetic", model_version=MODEL_VERSION,
        season="2023-24", phase4_cutoff="2023-04-09",
        last_played_dates={1: pd.Timestamp("2023-02-05"), 2: state["date"]},
        exposure=np.full(20, 540.), processed_ids=frozenset({"earlier/1"}),
    )
    lineups = np.arange(1, 11)
    sign_swap = np.roll(lineups, 5)
    newcomer = np.r_[11, lineups[1:]]
    frame = pd.DataFrame([
        lineups, np.r_[lineups[:5][::-1], lineups[5:]], sign_swap, newcomer, lineups, sign_swap,
    ], columns=PLAYER_COLUMNS).assign(
        game_id=["a", "a", "a", "b", "b", "c"], observation_id=range(6), possession_id=range(6),
        game_date=pd.to_datetime(["2023-10-24"] * 3 + ["2023-10-26"] * 2 + ["2023-11-07"]),
        season=state["season"], season_type="Regular Season", is_synthetic=True,
        valid=True, observation_type="possession", points=[1, 0, 2, 3, 0, 0], possessions=[2, 1, 1, 1, 1, 1],
    )
    return state, frame


def test_no_update_ablation_ignores_observations_and_retains_aging():
    state, frame = _sample()
    original = forecast_without_updates(state, frame, AGES, PARAMETERS)
    changed = forecast_without_updates(state, frame.assign(points=99), AGES, PARAMETERS)
    np.testing.assert_array_equal(original, changed)
    no_drift = forecast_without_updates(state, frame, AGES, dict(PARAMETERS, aging_strength=0.))
    assert not np.allclose(no_drift, original)


def test_grouped_updates_match_phase5_and_keep_original_weights_for_intervals(tmp_path):
    state, frame = _sample()
    batches = build_batches(frame, state)
    expected, _, _ = walk_forward(state, batches, player_ages=AGES, **PARAMETERS)
    predictions, variance, final, history = run_dynamic(state, frame, AGES, PARAMETERS, history=True)
    for key in ("mean", "covariance", "exposure"):
        np.testing.assert_allclose(final[key], expected[key], rtol=1e-11, atol=1e-11)
    assert final["player_index"] == expected["player_index"]
    assert final["last_played_dates"] == expected["last_played_dates"]
    assert final["processed_ids"] == expected["processed_ids"]
    assert len(state["processed_ids"]) == 1
    assert 11 not in state["player_index"]
    assert np.linalg.eigvalsh(final["covariance"]).min() >= -1e-10
    first = kalman_predict(state, batches[0]["date"], player_ages=AGES, **{
        k: v for k, v in PARAMETERS.items() if k not in ("noise_variance", "entrant_variance")
    })
    X = batches[0]["H"].toarray()
    np.testing.assert_allclose(predictions[:3], X @ first["mean"] + 111.)
    np.testing.assert_allclose(variance[:3], np.diag(X @ first["covariance"] @ X.T)
                               + PARAMETERS["noise_variance"] / np.array([2., 1., 1.]))
    assert history.date.dt.strftime("%Y-%m-%d").unique().tolist() == [
        "2023-04-09", "2023-10-26", "2023-11-07",
    ]
    location = save_checkpoint(tmp_path, final, history, {"experiment": PARAMETERS})
    reloaded, table, _ = load_checkpoint(location, synthetic=True)
    np.testing.assert_array_equal(reloaded["covariance"], final["covariance"])
    pd.testing.assert_frame_equal(history, table)


def test_later_results_cannot_change_same_day_or_earlier_forecasts():
    state, frame = _sample()
    base, variance, _, _ = run_dynamic(state, frame, AGES, PARAMETERS)
    frame.loc[4, "points"] += 2
    altered, second_variance, _, _ = run_dynamic(state, frame, AGES, PARAMETERS)
    np.testing.assert_array_equal(base[:5], altered[:5])
    np.testing.assert_array_equal(variance, second_variance)
    assert not np.isclose(base[5], altered[5])


def test_dynamic_search_uses_uncompressed_weighted_validation_error_and_all_axes():
    state, frame = _sample()
    params, report = tune_dynamic(state, frame, AGES, PARAMETERS["noise_variance"])
    assert report["lineup_updates"] == 5
    assert report["days"] == 3
    assert len(report["candidates"]) == 8
    assert all(len({r["parameters"][key] for r in report["candidates"]}) == 2 for key in params)
    assert report["selected"] == min(report["candidates"], key=lambda record: record["rmse"])
    json.dumps(report, allow_nan=False)
    predictions, _, _, _ = run_dynamic(state, frame, AGES, params)
    y = 100 * frame.points / frame.possessions
    assert np.sqrt(np.average((y - predictions)**2, weights=frame.possessions)) == pytest.approx(
        report["selected"]["rmse"]
    )
    chosen, _ = tune_dynamic(state, frame, AGES, PARAMETERS["noise_variance"], grid=[PARAMETERS])
    assert chosen == PARAMETERS


@pytest.mark.parametrize("case", ["duplicate", "replayed", "backward", "early", "future_metadata",
                                  "wrong_mode", "missing_player", "invalid", "time_of_day"])
def test_dynamic_rejects_inconsistent_evidence(case):
    state, frame = _sample()
    if case == "duplicate":
        frame.loc[1, "possession_id"] = 0
    elif case == "replayed":
        state["processed_ids"] = frozenset({"a/0"})
    elif case == "backward":
        frame = frame.iloc[::-1]
    elif case == "early":
        frame.loc[:2, "game_date"] = state["date"]
    elif case == "future_metadata":
        state["last_played_dates"][1] = frame.game_date.max()
    elif case == "wrong_mode":
        frame["is_synthetic"] = False
    elif case == "missing_player":
        frame.loc[0, PLAYER_COLUMNS[0]] = np.nan
    elif case == "invalid":
        frame.loc[1, "valid"] = False
    elif case == "time_of_day":
        frame.loc[5, "game_date"] += pd.Timedelta(hours=1)
    with pytest.raises(ValueError):
        run_dynamic(state, frame, AGES, PARAMETERS)


def test_dynamic_tuning_rejects_empty_grid_and_single_dates():
    state, frame = _sample()
    with pytest.raises(ValueError, match="candidate"):
        tune_dynamic(state, frame, AGES, 9000., grid=[])
    with pytest.raises(ValueError, match="two distinct"):
        tune_dynamic(state, frame.iloc[:3], AGES, 9000.)
