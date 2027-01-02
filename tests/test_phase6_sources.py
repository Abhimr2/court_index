import json
from pathlib import Path

import pandas as pd
import pytest

from lineup_collection import PLAYER_COLUMNS, RAPM_COLUMNS
from matrix_builder import filter_possessions
from phase6_sources import ARCHIVE_COLUMNS, PBP_COLUMNS, validated_possessions


@pytest.fixture
def sources():
    game = "0022400001"
    date = "2024-11-01"
    games = pd.DataFrame([[game, date, 100, 200]], columns=[
        "game_id", "game_date", "home_team_id", "away_team_id",
    ])
    boxes = pd.DataFrame([[game, date, 100, 3, "AAA", "AAA vs. BBB"],
                          [game, date, 200, 2, "BBB", "BBB @ AAA"]],
                         columns="GAME_ID GAME_DATE TEAM_ID PTS TEAM_ABBREVIATION MATCHUP".split())
    logs = pd.DataFrame([[game, date, "2024-25", i, 100 if i < 6 else 200,
                         {1: 3, 6: 2}.get(i, 0)] for i in range(1, 11)],
                        columns="game_id game_date season player_id team_id pts".split())
    events = [
        (1, 1, 0, 0, "period", 0, 0),
        (1, 1, "", "", "Substitution", 100, 11),
        (1, 1, 3, 0, "Made Shot", 100, 1),
        (2, 2, 0, 0, "Missed Shot", 200, 7),
        (2, 2, "", "", "Rebound", 100, 2),
        (3, 3, "", "", "Turnover", 100, 4),
        (4, 4, 3, 2, "Made Shot", 200, 6),
        (4, None, 3, 2, "period", 0, 0),
    ]
    pbp = pd.DataFrame([[game, 2025, period, i, str(home), str(away),
                        action == "Substitution", pos, action, team, actor]
                       for i, (period, pos, home, away, action, team, actor) in enumerate(events)],
                       columns=PBP_COLUMNS)
    players = list(range(1, 11))
    archive = pd.DataFrame([
        [game, 2025, 1, 1, 100, 200, 0, 2, 3, True, "rotation", *players],
        [game, 2025, 2, 2, 200, 100, 3, 4, 0, True, "rotation", *players[5:], *players[:5]],
        [game, 2025, 3, 3, 100, 200, 5, 5, 0, True, "rotation", *players],
        [game, 2025, 4, 4, 200, 100, 6, 6, 2, True, "quarter_box", *players[5:], *players[:5]],
    ], columns=ARCHIVE_COLUMNS)
    return dict(archive=archive, pbp=pbp, games=games, logs=logs, team_boxes=boxes, season="2024-25")


def test_verified_possessions_include_dead_ball_substitutions_and_older_feed(sources):
    result, audit = validated_possessions(**sources)
    assert set(RAPM_COLUMNS).issubset(result)
    assert result.points.tolist() == [3, 0, 0, 2]
    assert result.home_offense.tolist() == [True, False, True, False]
    assert len(filter_possessions(result)) == len(result) == audit["eligible_possessions"] == 4
    assert result.dataset_provenance.eq("real").all() and not result.is_synthetic.any()
    assert audit["eligible_players"] == 10 and audit["score_verified_games"] == 1
    assert audit["lineup_sources"] == {"rotation": 3, "quarter_box": 1}
    assert audit["exclusion_counts"] == {}
    json.dumps(audit, allow_nan=False)


@pytest.mark.parametrize("source,key,value,reason", [
    ("archive", "off_player_5", 2, "invalid_lineup"),
    ("archive", "off_player_5", 8, "invalid_lineup"),
    ("archive", "off_player_5", 77, "player_team_mismatch"),
    ("archive", "off_player_1", 77, "actor_not_in_lineup"),
    ("archive", "start_order_index", 1, "unmatched_events"),
    ("archive", "lineup_source", "unverified", "unknown_lineup_source"),
    ("archive", "count_as_possession", False, "not_counted"),
    ("pbp", "action_type", "Foul", "mid_possession_substitution"),
])
def test_rejects_ambiguous_rows(sources, source, key, value, reason):
    sources[source].loc[0, key] = value
    result, audit = validated_possessions(**sources)
    assert len(result) == 3
    assert audit["exclusion_counts"] == {reason: 1}
    assert audit["score_verified_games"] == 1


@pytest.mark.parametrize("source,row,key,value,reason", [
    ("team_boxes", 1, "PTS", 4, "away_archive_score"),
    ("logs", 0, "pts", 0, "home_logs_score"),
    ("logs", 0, "game_date", "2024-11-03", "invalid_logs"),
    ("pbp", 7, "score_home", "13", "home_pbp_score"),
    ("archive", 1, "points", 4, "away_archive_score"),
    ("archive", 0, "defense_team_id", 100, "invalid_teams"),
    ("pbp", 2, "season", 2024, "wrong_pbp_season"),
])
def test_invalid_game_rejected_before_filtering(sources, source, row, key, value, reason):
    sources[source].loc[row, key] = value
    result, audit = validated_possessions(**sources)
    assert result.empty
    assert audit["rejected_games"][reason] == ["0022400001"]
    assert audit["score_verified_games"] == 0


@pytest.mark.parametrize("source", ["archive", "pbp", "logs", "team_boxes"])
def test_duplicates_disqualify_whole_game(sources, source):
    sources[source] = pd.concat([sources[source], sources[source].iloc[[0]]], ignore_index=True)
    result, audit = validated_possessions(**sources)
    assert result.empty
    assert any(key.startswith("duplicate_") for key in audit["rejected_games"])
    assert sum(audit["exclusion_counts"].values()) == audit["archive_rows"]


@pytest.mark.parametrize("source", ["archive", "pbp", "logs", "team_boxes"])
def test_missing_sources_fail_closed(sources, source):
    sources[source] = sources[source].iloc[:0]
    result, audit = validated_possessions(**sources)
    assert result.empty and audit["eligible_games"] == 0
    assert any(key.startswith("missing_") for key in audit["rejected_games"])


def test_cross_checks_official_player_team(sources):
    sources["logs"].loc[[2, 8], "team_id"] = [200, 100]
    result, audit = validated_possessions(**sources)
    assert result.empty and audit["exclusion_counts"] == {"player_team_mismatch": 4}


def test_incomplete_box_and_synthetic_scope(sources):
    sources["team_boxes"] = sources["team_boxes"].iloc[:1]
    result, audit = validated_possessions(**sources)
    assert result.empty and "away_archive_score" in audit["rejected_games"]
    sources["archive"]["is_synthetic"] = True
    with pytest.raises(ValueError, match="real archive"):
        validated_possessions(**sources)


def test_stale_period_summary_and_neutral_court(sources):
    sources["games"].loc[0, ["home_team_id", "away_team_id"]] = [200, 100]
    sources["team_boxes"]["MATCHUP"] = "BBB @ AAA"
    sources["pbp"].loc[7, "score_away"] = "0"
    result, audit = validated_possessions(**sources)
    assert len(result) == 4 and result.home_offense.tolist() == [True, False, True, False]
    assert audit["corrected_neutral_sites"] == audit["stale_period_score_games"] == ["0022400001"]
    assert sources["games"].loc[0, "home_team_id"] == 200


def test_score_moved_between_possessions(sources):
    sources["archive"].loc[[0, 2], "points"] = [1, 2]
    result, audit = validated_possessions(**sources)
    assert result.points.tolist() == [0, 2]
    assert audit["exclusion_counts"] == {"ambiguous_points": 2}


def test_real_archive_smoke_if_cached():
    root = Path("data")
    scope = "2024_25/regular_season"

    def read(layer, dataset, columns=None):
        path = root / layer / dataset / scope / f"{dataset}.parquet"
        if not path.is_file():
            pytest.skip("Optional Phase 6 NBA caches unavailable")
        return pd.read_parquet(path, columns=columns)

    games = read("processed", "game_ids").head(2)
    result, audit = validated_possessions(
        read("raw", "phase6-possessions", ARCHIVE_COLUMNS), read("raw", "phase6-pbp", PBP_COLUMNS),
        games, read("processed", "normalized-game-logs"), read("raw", "league_game_finder"),
        season="2024-25",
    )
    assert audit["eligible_games"] == 2
    assert result[PLAYER_COLUMNS].nunique(axis=1).eq(10).all()
    assert len(result) == len(filter_possessions(result))
