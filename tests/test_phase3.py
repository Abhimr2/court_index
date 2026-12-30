import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import feature_builder
from feature_builder import DATE_COLUMNS, TARGET_COLUMNS, build_synthetic_dataset, pair_periods
from feature_engineering import FEATURE_COLUMNS, build_player_features
from synthetic_data import synthetic_periods
from utils import load_cached_dataset, metadata_path, read_metadata


def season_stats():
    first = {
        "player_id": 21, "season": "2022-23", "season_type": "Regular Season",
        "age": 23, "gp": 2, "min": 36.0, "poss": 90, "pts": 16,
        "fgm": 5, "fga": 10, "fg3m": 2, "fg3a": 4, "ftm": 4, "fta": 5,
        "oreb": 1, "dreb": 3, "reb": 4, "ast": 6, "tov": 2, "stl": 1,
        "blk": 2, "pf": 3, "usg_pct": 0.21, "ast_pct": 0.26,
        "oreb_pct": 0.07, "dreb_pct": 0.14, "reb_pct": 0.12,
    }
    second = {
        **first, "player_id": 22, "min": 65.0, "pts": 21, "fgm": 9,
        "fga": 30, "fg3m": 3, "fg3a": 10, "ftm": 0, "fta": 0,
    }
    return pd.DataFrame([second, first])


def test_box_rates_and_attempt_weighted_efficiency_ignore_untrusted_derivatives():
    stats = season_stats().assign(
        player_name="Example", ts_pct=0.0, efg_pct=0.0, min_advanced=1,
        pts_per_100_possessions=999, future_pts=999, target_offensive_rapm=999,
    )
    features = build_player_features(stats)
    assert features.columns.tolist() == ["player_id", *FEATURE_COLUMNS]
    assert features["player_id"].tolist() == [21, 22]
    assert len(set(FEATURE_COLUMNS)) == len(FEATURE_COLUMNS) == 47
    assert not set(FEATURE_COLUMNS).intersection({
        "player_id", "player_name", "season", "season_type", "target_season",
        "is_synthetic", "future_pts", "offensive_rapm", "defensive_rapm",
        *DATE_COLUMNS, *TARGET_COLUMNS,
    })
    player = features.iloc[0]
    assert player["minutes_per_game"] == 18
    assert player["pts_per_100_possessions"] == pytest.approx(1600 / 90)
    assert player["ast_per_36"] == 6
    assert player["reb_per_36"] == 4
    assert player["blk_per_100_possessions"] == pytest.approx(200 / 90)
    assert player["ast_to_turnover"] == 3
    assert player["usg_pct"] == pytest.approx(0.21)
    assert player["fg3_pct"] == pytest.approx(0.5)
    ts = 16 / (2 * (10 + 0.44 * 5))
    assert player["true_shooting_pct"] == pytest.approx(ts)
    assert player["effective_field_goal_pct"] == pytest.approx(0.6)
    assert player["true_shooting_pct_above_league"] == pytest.approx(ts - 37 / (2 * 42.2))
    assert player["effective_field_goal_pct_above_league"] == pytest.approx(0.6 - 16.5 / 40)


def test_zeros_and_missing_values_have_distinct_meanings():
    stats = season_stats().assign(ts_pct=0, efg_pct=0)
    stats.loc[0, ["fgm", "fga", "fg3m", "fg3a", "pts", "tov", "stl"]] = 0
    stats.loc[0, "ast"] = np.nan
    row = build_player_features(stats).set_index("player_id").loc[22]
    assert row["pts_per_36"] == row["stl_per_100_possessions"] == 0
    for field in ("fg_pct", "fg3_pct", "ft_pct", "true_shooting_pct",
                  "effective_field_goal_pct", "true_shooting_pct_above_league",
                  "ast_to_turnover", "ast_per_36", "deflections_per_36", "avg_speed"):
        assert pd.isna(row[field]), field


def test_optional_sources_join_by_id_and_use_their_own_minutes():
    tracking = {
        "drives": pd.DataFrame({"PLAYER_ID": [21], "MIN": [18], "DRIVES": [5]}),
        "hustle": pd.DataFrame({
            "PLAYER_ID": [21, 22], "MIN": [9, 0], "DEFLECTIONS": [3, 0],
            "CONTESTED_SHOTS": [4, 0], "SCREEN_ASSISTS": [0, 0],
        }),
        "catch-shoot": pd.DataFrame({
            "PLAYER_ID": [21], "MIN": [18], "CATCH_SHOOT_FGA": [4],
            "CATCH_SHOOT_FGM": [2], "CATCH_SHOOT_FG3M": [1],
        }),
    }
    stats = season_stats()
    out = build_player_features(stats, tracking).set_index("player_id")
    assert out.loc[21, "drives_per_36"] == 10
    assert out.loc[21, "deflections_per_36"] == 12
    assert out.loc[21, "screen_assists_per_36"] == 0
    assert out.loc[21, "catch_shoot_efg_pct"] == pytest.approx(0.625)
    assert pd.isna(out.loc[22, "drives_per_36"])
    assert pd.isna(out.loc[22, "deflections_per_36"])
    tracking["drives"] = pd.concat([tracking["drives"]] * 2)
    with pytest.raises(ValueError):
        build_player_features(stats, tracking)


def test_reject_ambiguous_player_season_grain():
    stats = season_stats()
    with pytest.raises(ValueError):
        build_player_features(pd.concat([stats, stats.iloc[:1]]))
    stats.loc[0, "season"] = "2021-22"
    with pytest.raises(ValueError):
        build_player_features(stats)


def test_reject_tracking_from_a_different_period_or_team_splits():
    stats = season_stats()
    future = pd.DataFrame({
        "PLAYER_ID": [21], "MIN": [36], "DRIVES": [7], "SEASON": ["2023-24"],
    })
    with pytest.raises(ValueError):
        build_player_features(stats, {"drives": future})
    per_team = stats.assign(record_grain="player_team_season", team_count=2)
    with pytest.raises(ValueError):
        build_player_features(per_team)


@pytest.fixture
def periods():
    snapshot = build_player_features(season_stats()).assign(
        season="2022-23", season_type="Regular Season", is_synthetic=True,
        observation_start_date=pd.Timestamp("2022-10-18"),
        observation_date=pd.Timestamp("2023-04-09"),
    )
    labels = pd.DataFrame({
        "player_id": [22, 21, 23], "offensive_rapm": [-2.5, 1.3, 0.3],
        "defensive_rapm": [1.2, -0.3, 3.4],
    })
    window = {
        "target_season": "2023-24", "target_start_date": "2023-10-24",
        "target_end_date": "2024-04-14",
    }
    return snapshot, labels, window


def test_future_roster_and_scores_cannot_change_existing_feature_values(periods):
    snapshot, labels, window = periods
    before = pair_periods(snapshot, labels, **window).set_index("player_id")
    assert set(before.index) == {21, 22}
    assert before.loc[21, "target_offensive_rapm"] == 1.3
    assert before.loc[21, "target_defensive_rapm"] == -0.3
    changed = labels.loc[labels.player_id != 22].assign(
        offensive_rapm=12.0, defensive_rapm=-5.0, pts=999, player_name="Future",
    )
    after = pair_periods(snapshot, changed, **window).set_index("player_id")
    assert after.index.tolist() == [21]
    assert after.loc[21, "target_offensive_rapm"] == 12.0
    assert not {"player_name", "pts", "offensive_rapm", "defensive_rapm"}.intersection(after)
    pd.testing.assert_frame_equal(before.loc[[21], list(FEATURE_COLUMNS)], after[list(FEATURE_COLUMNS)])


@pytest.mark.parametrize("change", [
    {"target_start_date": "2023-04-09"},
    {"target_start_date": "2023-03-01"},
    {"target_start_date": None},
    {"target_end_date": "2024-04-14T00:00:00Z"},
    {"target_end_date": "2023-10-01"},
    {"target_season": "2022-23"},
    {"target_season": "2024-25"},
])
def test_reject_overlapping_reversed_or_nonadjacent_windows(periods, change):
    snapshot, labels, window = periods
    with pytest.raises(ValueError):
        pair_periods(snapshot, labels, **{**window, **change})


def test_no_many_to_many_period_joins(periods):
    snapshot, labels, window = periods
    with pytest.raises(ValueError):
        pair_periods(pd.concat([snapshot] * 2), labels, **window)
    with pytest.raises(ValueError):
        pair_periods(snapshot, pd.concat([labels] * 2), **window)


def test_reject_missing_labels_or_mislabeled_seasons(periods):
    snapshot, labels, window = periods
    for invalid in [labels.assign(offensive_rapm=np.nan), labels.assign(season="2022-23"),
                    labels.assign(is_synthetic=False)]:
        with pytest.raises(ValueError):
            pair_periods(snapshot, invalid, **window)


def test_synthetic_cli_is_reproducible_and_uses_the_next_period(tmp_path):
    result = subprocess.run(
        [sys.executable, "-B", feature_builder.__file__, "--synthetic", "--data-dir", str(tmp_path)],
        check=True, capture_output=True, text=True, cwd=tmp_path,
    )
    path = Path(json.loads(result.stdout)["dataset_path"])
    assert path.is_relative_to(tmp_path) and "synthetic" in path.name
    saved = load_cached_dataset(path)
    assert saved is not None
    sidecar = read_metadata(metadata_path(path))
    assert sidecar["is_synthetic"] is True and saved["is_synthetic"].all()
    assert sidecar["feature_columns"] == list(FEATURE_COLUMNS)
    assert sidecar["target_columns"] == list(TARGET_COLUMNS)
    assert sidecar["date_columns"] == list(DATE_COLUMNS)
    assert set(saved) == {
        "player_id", "season", "season_type", "target_season", "is_synthetic",
        *DATE_COLUMNS, *FEATURE_COLUMNS, *TARGET_COLUMNS,
    }
    assert saved["season"].nunique() == 8
    assert not saved.duplicated(["player_id", "observation_date"]).any()
    assert (saved["observation_start_date"] <= saved["observation_date"]).all()
    assert (saved["observation_date"] < saved["target_start_date"]).all()
    assert (saved["target_start_date"] <= saved["target_end_date"]).all()
    assert all(pd.api.types.is_datetime64_any_dtype(saved[c]) for c in DATE_COLUMNS)
    features = saved[list(FEATURE_COLUMNS)]
    assert all(pd.api.types.is_numeric_dtype(series) for _, series in features.items())
    assert features.isna().any().any()
    assert not np.isinf(features.to_numpy(dtype=float, na_value=np.nan)).any()
    assert np.isfinite(saved[list(TARGET_COLUMNS)].to_numpy(dtype=float, na_value=np.nan)).all()
    pd.testing.assert_frame_equal(saved, build_synthetic_dataset(seed=42), check_dtype=False)

    periods = iter(synthetic_periods(seed=42))
    stats, tracking, _ = next(periods)
    _, _, next_labels = next(periods)
    first = saved.loc[saved["season"] == stats["season"].iloc[0]].set_index("player_id")
    assert not first.empty
    expected_features = build_player_features(stats, tracking).set_index("player_id")
    expected_labels = next_labels.set_index("player_id")[["offensive_rapm", "defensive_rapm"]]
    pd.testing.assert_frame_equal(first[list(FEATURE_COLUMNS)], expected_features.loc[first.index],
                                  check_dtype=False)
    np.testing.assert_allclose(first[list(TARGET_COLUMNS)], expected_labels.loc[first.index])
