"""Chronological evaluation with hand-checkable baselines and holdouts."""

import numpy as np
import pandas as pd
import pytest

from evaluation import chronological_split, evaluate_rapm, predict_rapm
from lineup_collection import PLAYER_COLUMNS


def games(count: int) -> pd.DataFrame:
    """Each date has one game. Team A scores twice as much as team B."""
    rows = []
    for day in range(count):
        for team, lineup in [(1, [*range(1, 11)]), (2, [*range(6, 11), *range(1, 6)])]:
            rows.append({
                "game_id": f"{day:010d}",
                "game_date": pd.Timestamp("2024-10-22") + pd.Timedelta(days=day),
                "offensive_team_id": team, "points": 3 - team, "possessions": 1,
                **dict(zip(PLAYER_COLUMNS, lineup)),
            })
    return pd.DataFrame(rows)


def test_split_by_games_and_calendar_dates_even_with_uneven_row_counts():
    frame = games(20)
    frame["game_date"] = frame["game_date"].dt.floor("2D")
    # Make one game longer and scramble row order before splitting.
    frame = pd.concat([frame, *[frame.iloc[:2]] * 12]).sample(frac=1, random_state=7)
    splits = chronological_split(frame)
    assert [part["game_id"].nunique() for part in splits] == [12, 4, 4]
    assert sum(map(len, splits)) == len(frame)
    for earlier, later in zip(splits, splits[1:]):
        assert earlier["game_date"].max() < later["game_date"].min()
        assert set(earlier["game_id"]).isdisjoint(later["game_id"])


def test_refuse_conflicting_or_insufficient_dates():
    with pytest.raises(ValueError, match="three distinct"):
        chronological_split(games(2))
    frame = games(4)
    frame.loc[0, "game_date"] = pd.NaT
    with pytest.raises(ValueError, match="valid game date"):
        chronological_split(frame)
    frame.loc[0, "game_date"] = frame.loc[2, "game_date"]
    with pytest.raises(ValueError, match="conflicting"):
        chronological_split(frame)


def test_select_on_validation_expand_grid_and_ignore_test_outcomes():
    frame = games(20)
    alpha, report, model, index = evaluate_rapm(frame)
    scores = {row["alpha"]: row["rmse"] for row in report["validation_scores"]}
    assert {1, 10, 100, 1000, 10000}.issubset(scores)
    assert alpha == min(scores, key=scores.get) < 1
    assert report["selection_method"] == "validation_rmse"
    assert report["stability"]["common_players"] == 10
    assert report["stability"]["training_players_with_new_exposure"] == 10
    frame.loc[frame.index >= 32, "points"] = 0
    changed_alpha, changed_report, changed_model, changed_index = evaluate_rapm(frame)
    assert (alpha, index) == (changed_alpha, changed_index)
    assert changed_report["validation_scores"] == report["validation_scores"]
    assert changed_report["stability"] == report["stability"]
    assert changed_report["test_metrics"] != report["test_metrics"]
    np.testing.assert_array_equal(model.coef_, changed_model.coef_)
    assert model.intercept_ == changed_model.intercept_


def test_future_only_players_use_zero_impact_in_the_correct_half():
    frame = games(3)
    frame.loc[2:3, PLAYER_COLUMNS] += 10  # A completely unseen validation roster.
    frame.loc[4, "def_player_1"] = 20
    frame.loc[5, "off_player_1"] = 20
    alpha, report, model, index = evaluate_rapm(frame)
    assert report["selection_method"] == "uninformative_validation_default"
    assert alpha == 1000
    assert set(index) == set(range(1, 11))
    assert report["splits"]["validation"]["unseen_slots"] == 20
    assert report["stability"]["training_players_with_new_exposure"] == 0
    test = report["splits"]["test"]
    assert test["unseen_player_ids"] == [20]
    assert test["unseen_rows"] == test["unseen_slots"] == 2
    assert test["unseen_slot_fraction"] == pytest.approx(0.1)
    expected = []
    for _, row in frame.iloc[4:].iterrows():
        offense = sum(model.coef_[index[p]] for p in row[PLAYER_COLUMNS[:5]] if p in index)
        defense = sum(model.coef_[10 + index[p]] for p in row[PLAYER_COLUMNS[5:]] if p in index)
        expected.append(model.intercept_ + offense - defense)
    actual = predict_rapm(model, index, frame.iloc[4:].drop(columns="points"))
    np.testing.assert_allclose(actual, expected)
    assert 20 not in index


def test_training_only_baselines_and_team_game_weighting():
    frame = games(3)
    frame.loc[2:3, "points"] = 0  # Validation outcomes must not affect either baseline.
    extra = frame.iloc[[4]].assign(points=0)
    _, report, model, _ = evaluate_rapm(pd.concat([frame, extra]), alpha=50)
    assert report["selection_method"] == "fixed_alpha"
    assert len(report["validation_scores"]) == 1
    assert report["training_average_per_100"] == pytest.approx(150)
    assert model.intercept_ == pytest.approx(150)
    metrics = report["test_metrics"]
    # Training net rates are +100 and -100. The half-difference predicts 250 or 50.
    assert metrics["possession"]["unadjusted_plus_minus"] == pytest.approx({
        "mae": 350 / 3, "rmse": 150, "r2": -2.375,
    })
    assert metrics["possession"]["league_average"] == pytest.approx({
        "mae": 250 / 3, "rmse": np.sqrt(27500 / 3), "r2": -0.375,
    })
    # Both team-game actuals are 100. Constant targets have undefined R².
    assert metrics["game_offense_groups"] == 2
    assert metrics["game_offense"]["league_average"] == {"mae": 50, "rmse": 50, "r2": None}
    baseline = metrics["game_offense"]["unadjusted_plus_minus"]
    assert baseline["mae"] == 100
    assert baseline["rmse"] == pytest.approx(np.sqrt(12500))
    assert baseline["r2"] is None
