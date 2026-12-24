from __future__ import annotations

import math

import pandas as pd
import pytest

import preprocessing as pp


def test_standardize_columns_handles_provider_and_camel_case_without_mutation() -> None:
    raw = pd.DataFrame({"PLAYER_ID": [1], "gameId": [22400061], "FG3M": [2]})
    result = pp.standardize_columns(raw)
    assert result.columns.tolist() == ["player_id", "game_id", "fg3m"]
    assert raw.columns.tolist() == ["PLAYER_ID", "gameId", "FG3M"]


def test_standardize_columns_rejects_collisions() -> None:
    with pytest.raises(ValueError, match="duplicate names"):
        pp.standardize_columns(pd.DataFrame({"PLAYER_ID": [1], "playerId": [1]}))


def test_normalize_dtypes_preserves_missing_values_and_game_id_zeroes() -> None:
    raw = pd.DataFrame(
        {
            "GAME_ID": [22400061, None],
            "PLAYER_ID": ["1", None],
            "GAME_DATE": ["2024-10-22", None],
            "PTS": ["5", None],
            "IS_ACTIVE": ["true", None],
        }
    )
    result = pp.normalize_dtypes(raw)
    assert result["game_id"].tolist()[0] == "0022400061"
    assert str(result["player_id"].dtype) == "Int64"
    assert str(result["pts"].dtype) == "Int64"
    assert str(result["is_active"].dtype) == "boolean"
    assert pd.isna(result.loc[1, "pts"])
    assert pd.api.types.is_datetime64_any_dtype(result["game_date"])


def test_duplicate_and_missing_reports_do_not_drop_or_fill() -> None:
    frame = pd.DataFrame(
        {
            "PLAYER_ID": [1, 1, 2],
            "TEAM_ID": [10, 10, 20],
            "PTS": [5, None, 7],
        }
    )
    duplicates = pp.duplicate_rows(frame, subset=["player_id", "team_id"])
    assert len(duplicates) == 2
    report = pp.missing_value_report(frame).set_index("column")
    assert report.loc["pts", "missing_count"] == 1
    assert frame.loc[1, "PTS"] is None or pd.isna(frame.loc[1, "PTS"])


def test_merge_player_stats_is_one_to_one_and_preserves_unmatched_rows() -> None:
    traditional = pd.DataFrame(
        {
            "PLAYER_ID": [1, 2],
            "TEAM_ID": [10, 20],
            "PLAYER_NAME": ["One", "Two"],
            "PTS": [10, 20],
        }
    )
    advanced = pd.DataFrame(
        {
            "PLAYER_ID": [1, 3],
            "TEAM_ID": [10, 30],
            "PLAYER_NAME": ["One", "Three"],
            "TS_PCT": [0.5, 0.6],
        }
    )
    merged = pp.merge_player_stats(
        traditional,
        advanced,
        season="2024-25",
        season_type="Regular Season",
    )
    assert set(merged["player_id"].astype(int)) == {1, 2, 3}
    assert set(merged["merge_status"]) == {"both", "left_only", "right_only"}
    one = merged.loc[merged["player_id"] == 1].iloc[0]
    assert one["player_name"] == "One"
    assert "player_name_advanced" not in merged

    duplicate = pd.concat([traditional.iloc[[0]], traditional.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate rows"):
        pp.merge_player_stats(
            duplicate,
            advanced,
            season="2024-25",
            season_type="Regular Season",
        )


def test_combine_seasons_requires_unique_scoped_keys() -> None:
    first = pd.DataFrame({"PLAYER_ID": [1], "TEAM_ID": [10], "PTS": [5]})
    second = pd.DataFrame({"PLAYER_ID": [1], "TEAM_ID": [10], "PTS": [6]})
    combined = pp.combine_seasons(
        [first, second], seasons=["2023-24", "2024-25"], season_type="Regular Season"
    )
    assert combined["season"].tolist() == ["2023-24", "2024-25"]
    with pytest.raises(ValueError, match="duplicate key"):
        pp.combine_seasons(
            [first, second],
            seasons=["2024-25", "2024-25"],
            season_type="Regular Season",
        )


def test_traded_player_aggregate_does_not_attribute_total_to_final_team() -> None:
    stats = pd.DataFrame(
        {
            "SEASON": ["2024-25", "2024-25"],
            "SEASON_TYPE": ["Regular Season", "Regular Season"],
            "PLAYER_ID": [1, 2],
            "TEAM_ID": [20, 30],
            "TEAM_ABBREVIATION": ["FIN", "ONE"],
            "TEAM_COUNT": [2, 1],
            "PTS": [100, 50],
        }
    )
    result = pp.resolve_traded_player_rows(stats, mode="aggregate")
    traded = result.loc[result["player_id"] == 1].iloc[0]
    assert pd.isna(traded["team_id"])
    assert pd.isna(traded["team_abbreviation"])
    assert traded["source_team_id"] == 20
    assert traded["source_team_abbreviation"] == "FIN"
    assert traded["pts"] == 100
    assert traded["record_grain"] == "player_season"


def test_traded_player_team_splits_derive_only_from_dated_game_logs() -> None:
    stats = pd.DataFrame(
        {
            "SEASON": ["2024-25"],
            "SEASON_TYPE": ["Regular Season"],
            "PLAYER_ID": [1],
            "TEAM_ID": [20],
            "TEAM_COUNT": [2],
            "PTS": [30],
        }
    )
    logs = pd.DataFrame(
        {
            "SEASON_YEAR": ["2024-25", "2024-25", "2024-25"],
            "SEASON_TYPE": ["Regular Season"] * 3,
            "GAME_ID": ["0022400001", "0022400002", "0022400003"],
            "GAME_DATE": ["2024-10-22", "2024-10-24", "2024-11-01"],
            "PLAYER_ID": [1, 1, 1],
            "TEAM_ID": [10, 10, 20],
            "FGM": [2, 3, 4],
            "FGA": [4, 6, 8],
            "FG3M": [1, 0, 2],
            "FG3A": [2, 2, 4],
            "FTM": [1, 2, 3],
            "FTA": [2, 2, 4],
            "PTS": [6, 8, 13],
        }
    )
    result = pp.resolve_traded_player_rows(stats, logs, mode="team")
    assert set(result["team_id"].astype(int)) == {10, 20}
    team_ten = result.loc[result["team_id"] == 10].iloc[0]
    assert team_ten["games_played"] == 2
    assert team_ten["pts"] == 14
    assert team_ten["fgm"] == 5
    assert team_ten["fga"] == 10
    assert math.isclose(float(team_ten["fg_pct"]), 0.5)
    assert team_ten["record_grain"] == "player_team_season"


def test_filter_as_of_excludes_future_and_undated_rows() -> None:
    frame = pd.DataFrame(
        {
            "GAME_ID": ["0022400001", "0022400002", "0022400003"],
            "GAME_DATE": ["2024-10-22", "2024-11-01", None],
            "PLAYER_ID": [1, 1, 1],
        }
    )
    result = pp.filter_as_of(frame, "2024-10-25")
    assert result["game_id"].tolist() == ["0022400001"]
    assert result.attrs["excluded_future_rows"] == 1
    assert result.attrs["excluded_undated_rows"] == 1


def test_full_season_rows_cannot_be_used_with_as_of_without_dates() -> None:
    frame = pd.DataFrame(
        {
            "SEASON": ["2024-25"],
            "PTS": [10],
            "FGM": [4],
            "FGA": [8],
            "FG3M": [1],
            "FTA": [2],
        }
    )
    with pytest.raises(ValueError, match="full-season rows"):
        pp.add_league_relative_shooting(frame, as_of="2024-11-01")


def test_league_relative_shooting_uses_weighted_attempt_totals() -> None:
    frame = pd.DataFrame(
        {
            "SEASON": ["2024-25", "2024-25"],
            "SEASON_TYPE": ["Regular Season", "Regular Season"],
            "PLAYER_ID": [1, 2],
            "PTS": [20, 5],
            "FGM": [8, 2],
            "FGA": [10, 5],
            "FG3M": [2, 0],
            "FTA": [4, 0],
        }
    )
    result = pp.add_league_relative_shooting(frame)
    expected_ts = 25 / (2 * (15 + 0.44 * 4))
    expected_efg = (10 + 0.5 * 2) / 15
    assert all(math.isclose(float(value), expected_ts) for value in result["league_true_shooting_pct"])
    assert all(math.isclose(float(value), expected_efg) for value in result["league_effective_field_goal_pct"])
    assert result.loc[0, "ts_plus"] > result.loc[1, "ts_plus"]


def test_possession_adjustment_preserves_unknown_and_zero_denominators() -> None:
    frame = pd.DataFrame(
        {
            "PLAYER_ID": [1, 2, 3],
            "PTS": [20, 10, None],
            "POSS": [10, 0, None],
        }
    )
    result = pp.add_possession_adjusted_stats(
        frame, ["pts"], possessions_column="poss", per=100
    )
    assert result.loc[0, "pts_per_100_possessions"] == 200
    assert pd.isna(result.loc[1, "pts_per_100_possessions"])
    assert pd.isna(result.loc[2, "pts_per_100_possessions"])
    assert result.loc[0, "possessions_valid"] == True  # noqa: E712
    assert result.loc[1, "possessions_valid"] == False  # noqa: E712
    assert pd.isna(result.loc[2, "possessions_valid"])


def test_lineup_validation_detects_duplicates_overlap_and_unknown_player() -> None:
    row = {
        "GAME_ID": "0022400061",
        "OBSERVATION_ID": "o1",
        "OFFENSIVE_TEAM_ID": 10,
        "DEFENSIVE_TEAM_ID": 20,
        "POINTS": 2,
        "POSSESSIONS": 1,
    }
    for index, player in enumerate(range(1, 6), start=1):
        row[f"OFF_PLAYER_{index}"] = player
    for index, player in enumerate(range(11, 16), start=1):
        row[f"DEF_PLAYER_{index}"] = player
    valid = pp.validate_lineup_observations(pd.DataFrame([row]), valid_player_ids=range(1, 16))
    assert valid["valid"].tolist() == [True]

    invalid_row = dict(row)
    invalid_row["OFF_PLAYER_2"] = 1
    invalid_row["DEF_PLAYER_1"] = 1
    invalid = pp.validate_lineup_observations(
        pd.DataFrame([invalid_row]), valid_player_ids=range(1, 10)
    )
    reasons = invalid.loc[0, "invalid_reason"]
    assert "duplicate_offensive_player" in reasons
    assert "player_on_both_teams" in reasons
    assert "unknown_defensive_player" in reasons

