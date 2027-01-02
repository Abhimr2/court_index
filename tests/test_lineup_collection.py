from __future__ import annotations

from pathlib import Path
from typing import Any
import json

import pandas as pd
import pytest

import lineup_collection as lc
from utils import RequestConfig


ZERO_RETRY = RequestConfig(max_retries=0, min_interval=0)


def _box_score(*, home_score: int = 5, away_score: int = 0) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for team, players, is_home, score in (
        (10, range(1, 7), True, home_score),
        (20, range(11, 17), False, away_score),
    ):
        for index, player in enumerate(players):
            rows.append(
                {
                    "gameId": "0022400061",
                    "teamId": team,
                    "personId": player,
                    "starter": "1" if index < 5 else "0",
                    "isHome": is_home,
                    "homeTeamId": 10,
                    "awayTeamId": 20,
                    "teamScore": score,
                }
            )
    return pd.DataFrame(rows)


def _basic_events() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "period": 1,
                "clock": "PT12M00.00S",
                "actionType": "period",
                "subType": "start",
                "possession": 10,
                "orderNumber": 1,
                "scoreHome": "0",
                "scoreAway": "0",
            },
            {
                "period": 1,
                "clock": "PT11M30.00S",
                "actionType": "2pt",
                "subType": "made",
                "teamId": 10,
                "possession": 10,
                "orderNumber": 2,
                "scoreHome": "2",
                "scoreAway": "0",
            },
            {
                "period": 1,
                "clock": "PT11M29.00S",
                "actionType": "turnover",
                "teamId": 20,
                "possession": 20,
                "orderNumber": 3,
                "scoreHome": "2",
                "scoreAway": "0",
            },
            {
                "period": 1,
                "clock": "PT11M00.00S",
                "actionType": "3pt",
                "subType": "made",
                "teamId": 10,
                "possession": 10,
                "orderNumber": 4,
                "scoreHome": "5",
                "scoreAway": "0",
            },
            {
                "period": 1,
                "clock": "PT00M00.00S",
                "actionType": "period",
                "subType": "end",
                "possession": 20,
                "orderNumber": 5,
                "scoreHome": "5",
                "scoreAway": "0",
            },
        ]
    )


def _valid_observation() -> dict[str, Any]:
    row: dict[str, Any] = {
        "game_id": "0022400061",
        "game_date": "2024-10-22",
        "season": "2024-25",
        "season_type": "Regular Season",
        "observation_id": "0022400061:o1",
        "observation_type": "possession",
        "possession_id": "0022400061:p1",
        "stint_id": "0022400061:s1",
        "period": 1,
        "offensive_team_id": 10,
        "defensive_team_id": 20,
        "points": 2,
        "possessions": 1.0,
        "exposure_seconds": 20.0,
        "start_clock": "PT12M00.00S",
        "end_clock": "PT11M40.00S",
        "start_event_number": 1,
        "end_event_number": 2,
        "source": "unit-test",
        "valid": True,
        "invalid_reason": pd.NA,
    }
    for index, player in enumerate(range(1, 6), start=1):
        row[f"off_player_{index}"] = player
    for index, player in enumerate(range(11, 16), start=1):
        row[f"def_player_{index}"] = player
    return row


def test_required_possession_interfaces_exist() -> None:
    required = {
        "reconstruct_possessions",
        "collect_game_possessions",
        "collect_season_possessions",
        "validate_possessions",
    }
    missing = sorted(name for name in required if not hasattr(lc, name))
    assert not missing, f"missing required possession interfaces: {', '.join(missing)}"


def test_validate_possessions_accepts_valid_row_without_mutating_input() -> None:
    original = pd.DataFrame([_valid_observation()])
    before = original.copy(deep=True)
    result = lc.validate_possessions(original, valid_player_ids=range(1, 17))
    pd.testing.assert_frame_equal(original, before)
    assert result["valid"].tolist() == [True]
    assert pd.isna(result.loc[0, "invalid_reason"])
    assert result.attrs["validation_summary"]["valid_rows"] == 1


def test_validate_possessions_flags_duplicate_overlap_and_unknown_ids() -> None:
    first = _valid_observation()
    second = dict(first)
    second["def_player_1"] = 1
    frame = pd.DataFrame([first, second])
    result = lc.validate_possessions(frame, valid_player_ids=range(1, 16))
    assert not result["valid"].any()
    assert result["invalid_reason"].str.contains("duplicate_observation_id").all()
    assert "player_on_both_teams" in result.loc[1, "invalid_reason"]
    assert "player_not_in_valid_id_set" not in result.loc[0, "invalid_reason"]


def test_reconstructs_scoring_and_reconciles_official_total() -> None:
    result = lc.reconstruct_possessions(
        _basic_events(),
        _box_score(),
        game_id="0022400061",
        season="2024-25",
        season_type="Regular Season",
        game_date="2024-10-22",
    )
    assert result["valid"].all()
    assert result.attrs["score_reconciled"] is True
    assert result.attrs["reconstructed_scores"] == {10: 5, 20: 0}
    assert result.loc[result["offensive_team_id"] == 10, "points"].sum() == 5


def test_offensive_rebound_and_technical_free_throw_stay_one_possession() -> None:
    events = pd.DataFrame(
        [
            {"period": 1, "clock": "PT12M00.00S", "actionType": "period", "subType": "start", "possession": 10, "orderNumber": 1, "scoreHome": "0", "scoreAway": "0"},
            {"period": 1, "clock": "PT11M50.00S", "actionType": "2pt", "subType": "missed", "teamId": 10, "possession": 10, "orderNumber": 2, "scoreHome": "0", "scoreAway": "0"},
            {"period": 1, "clock": "PT11M48.00S", "actionType": "rebound", "subType": "offensive", "teamId": 10, "possession": 10, "orderNumber": 3, "scoreHome": "0", "scoreAway": "0"},
            {"period": 1, "clock": "PT11M30.00S", "actionType": "freethrow", "subType": "technical", "teamId": 10, "possession": 10, "orderNumber": 4, "scoreHome": "1", "scoreAway": "0"},
            {"period": 1, "clock": "PT11M00.00S", "actionType": "2pt", "subType": "made", "teamId": 10, "possession": 10, "orderNumber": 5, "scoreHome": "3", "scoreAway": "0"},
            {"period": 1, "clock": "PT10M59.00S", "actionType": "turnover", "teamId": 20, "possession": 20, "orderNumber": 6, "scoreHome": "3", "scoreAway": "0"},
            {"period": 1, "clock": "PT00M00.00S", "actionType": "period", "subType": "end", "possession": 20, "orderNumber": 7, "scoreHome": "3", "scoreAway": "0"},
        ]
    )
    result = lc.reconstruct_possessions(
        events,
        _box_score(home_score=3),
        game_id="0022400061",
        season="2024-25",
        season_type="Regular Season",
    )
    home = result.loc[result["offensive_team_id"] == 10]
    assert len(home) == 1
    assert home.iloc[0]["points"] == 3
    assert home.iloc[0]["possessions"] == 1.0
    assert bool(home.iloc[0]["valid"])


def test_atomic_substitution_splits_stint_and_updates_lineup() -> None:
    events = pd.DataFrame(
        [
            {"period": 1, "clock": "PT12M00.00S", "actionType": "period", "subType": "start", "possession": 10, "orderNumber": 1, "scoreHome": "0", "scoreAway": "0"},
            {"period": 1, "clock": "PT11M00.00S", "actionType": "substitution", "subType": "out", "teamId": 10, "personId": 5, "possession": 10, "orderNumber": 2, "scoreHome": "0", "scoreAway": "0"},
            {"period": 1, "clock": "PT11M00.00S", "actionType": "substitution", "subType": "in", "teamId": 10, "personId": 6, "possession": 10, "orderNumber": 3, "scoreHome": "0", "scoreAway": "0"},
            {"period": 1, "clock": "PT10M30.00S", "actionType": "2pt", "subType": "made", "teamId": 10, "personId": 6, "possession": 10, "orderNumber": 4, "scoreHome": "2", "scoreAway": "0"},
            {"period": 1, "clock": "PT10M29.00S", "actionType": "turnover", "teamId": 20, "possession": 20, "orderNumber": 5, "scoreHome": "2", "scoreAway": "0"},
            {"period": 1, "clock": "PT00M00.00S", "actionType": "period", "subType": "end", "possession": 20, "orderNumber": 6, "scoreHome": "2", "scoreAway": "0"},
        ]
    )
    result = lc.reconstruct_possessions(
        events,
        _box_score(home_score=2),
        game_id="0022400061",
        season="2024-25",
        season_type="Regular Season",
    )
    home = result.loc[result["offensive_team_id"] == 10].reset_index(drop=True)
    assert home["observation_type"].tolist() == ["stint", "possession"]
    assert home["possessions"].tolist() == [0.0, 1.0]
    assert set(home.loc[0, [f"off_player_{i}" for i in range(1, 6)]]) == {1, 2, 3, 4, 5}
    assert set(home.loc[1, [f"off_player_{i}" for i in range(1, 6)]]) == {1, 2, 3, 4, 6}
    assert home["valid"].all()


def test_stats_v3_without_explicit_possession_is_invalid_not_guessed() -> None:
    events = _basic_events().drop(columns="possession")
    result = lc.reconstruct_possessions(
        events,
        _box_score(),
        game_id="0021000002",
        season="2010-11",
        season_type="Regular Season",
    )
    assert result["valid"].tolist() == [False]
    assert "unsupported_stats_v3" in result.loc[0, "invalid_reason"]


def test_one_official_team_score_cannot_reconcile_both_sides():
    box = _box_score()
    box.loc[box.teamId.eq(20), "teamScore"] = None
    rows = lc.reconstruct_possessions(_basic_events(), box, game_id="0022400061",
                                      season="2024-25", season_type="Regular Season")
    assert not rows.attrs["score_reconciled"]
    assert not rows.valid.any()


def test_official_score_mismatch_invalidates_all_rows() -> None:
    result = lc.reconstruct_possessions(
        _basic_events(),
        _box_score(home_score=6),
        game_id="0022400061",
        season="2024-25",
        season_type="Regular Season",
    )
    assert result.attrs["score_reconciled"] is False
    assert not result["valid"].any()
    assert result["invalid_reason"].str.contains("official_score_mismatch").all()


def test_season_collection_writes_resumable_manifest(tmp_path: Path) -> None:
    games = pd.DataFrame(
        [
            {"GAME_ID": "0022400061", "GAME_DATE": "2024-10-22", "TEAM_ID": 10, "MATCHUP": "HME vs. AWY"},
            {"GAME_ID": "0022400061", "GAME_DATE": "2024-10-22", "TEAM_ID": 20, "MATCHUP": "AWY @ HME"},
        ]
    )

    result = lc.collect_season_possessions(
        "2024-25",
        limit_games=1,
        data_dir=tmp_path,
        request_config=ZERO_RETRY,
        game_ids_fetcher=lambda **_: games,
        play_by_play_fetcher=lambda **_: _basic_events(),
        box_score_fetcher=lambda **_: _box_score(),
    )
    assert len(result) == 4
    assert result["valid"].all()
    manifest_path = Path(result.attrs["manifest_path"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["complete"] is True
    assert manifest["games"] == [
        {
            "error": None,
            "game_id": "0022400061",
            "rows": 4,
            "status": "complete",
            "valid_rows": 4,
        }
    ]


def test_overtime_without_period_lineup_evidence_is_not_silently_valid() -> None:
    events = _basic_events()
    overtime = pd.DataFrame(
        [
            {"period": 5, "clock": "PT05M00.00S", "actionType": "period", "subType": "start", "possession": 10, "orderNumber": 6, "scoreHome": "5", "scoreAway": "0"},
            {"period": 5, "clock": "PT04M30.00S", "actionType": "turnover", "teamId": 20, "possession": 20, "orderNumber": 7, "scoreHome": "5", "scoreAway": "0"},
            {"period": 5, "clock": "PT00M00.00S", "actionType": "period", "subType": "end", "possession": 20, "orderNumber": 8, "scoreHome": "5", "scoreAway": "0"},
        ]
    )
    events = pd.concat([events, overtime], ignore_index=True)
    result = lc.reconstruct_possessions(
        events,
        _box_score(),
        game_id="0022400061",
        season="2024-25",
        season_type="Regular Season",
    )
    overtime_rows = result.loc[result["period"] == 5]
    assert not overtime_rows.empty
    assert not overtime_rows["valid"].any(), (
        "OT observations cannot reuse game starters without period-lineup evidence"
    )


def test_period_starters_are_loaded_before_start_clock_substitutions() -> None:
    box = _box_score(home_score=0, away_score=0)
    box.attrs["period_starters"] = {
        5: {10: {1, 2, 3, 4, 5}, 20: {11, 12, 13, 14, 15}}
    }
    events = pd.DataFrame(
        [
            {"period": 5, "clock": "PT05M00.00S", "actionType": "substitution", "subType": "out", "teamId": 20, "personId": 15, "possession": 20, "orderNumber": 1, "scoreHome": "0", "scoreAway": "0"},
            {"period": 5, "clock": "PT05M00.00S", "actionType": "substitution", "subType": "in", "teamId": 20, "personId": 16, "possession": 20, "orderNumber": 2, "scoreHome": "0", "scoreAway": "0"},
            {"period": 5, "clock": "PT05M00.00S", "actionType": "period", "subType": "start", "possession": 0, "orderNumber": 3, "scoreHome": "0", "scoreAway": "0"},
            {"period": 5, "clock": "PT04M50.00S", "actionType": "2pt", "subType": "missed", "teamId": 20, "possession": 20, "orderNumber": 4, "scoreHome": "0", "scoreAway": "0"},
            {"period": 5, "clock": "PT02M44.00S", "actionType": "substitution", "subType": "out", "teamId": 20, "personId": 14, "possession": 20, "orderNumber": 5, "scoreHome": "0", "scoreAway": "0"},
            {"period": 5, "clock": "PT02M44.00S", "actionType": "substitution", "subType": "in", "teamId": 20, "personId": 15, "possession": 20, "orderNumber": 6, "scoreHome": "0", "scoreAway": "0"},
            {"period": 5, "clock": "PT02M30.00S", "actionType": "turnover", "teamId": 10, "possession": 10, "orderNumber": 7, "scoreHome": "0", "scoreAway": "0"},
            {"period": 5, "clock": "PT00M00.00S", "actionType": "period", "subType": "end", "possession": 10, "orderNumber": 8, "scoreHome": "0", "scoreAway": "0"},
        ]
    )
    result = lc.reconstruct_possessions(
        events,
        box,
        game_id="0022400061",
        season="2024-25",
        season_type="Regular Season",
    )
    assert result["valid"].all(), result["invalid_reason"].dropna().tolist()
    away_rows = result.loc[result["offensive_team_id"] == 20]
    final_away = away_rows.iloc[-1]
    assert set(final_away[[f"off_player_{i}" for i in range(1, 6)]]) == {
        11,
        12,
        13,
        15,
        16,
    }


def test_game_finder_rows_are_deduplicated_and_home_away_identified(
    tmp_path: Path,
) -> None:
    raw = pd.DataFrame(
        [
            {
                "GAME_ID": "0022400061",
                "GAME_DATE": "2024-10-22",
                "TEAM_ID": 10,
                "MATCHUP": "HME vs. AWY",
            },
            {
                "GAME_ID": "0022400061",
                "GAME_DATE": "2024-10-22",
                "TEAM_ID": 20,
                "MATCHUP": "AWY @ HME",
            },
            {
                "GAME_ID": "0022400062",
                "GAME_DATE": "2024-10-22",
                "TEAM_ID": 30,
                "MATCHUP": "THR vs. FOR",
            },
            {
                "GAME_ID": "0022400062",
                "GAME_DATE": "2024-10-22",
                "TEAM_ID": 40,
                "MATCHUP": "FOR @ THR",
            },
        ]
    )
    result = lc.collect_game_ids(
        "2024-25",
        data_dir=tmp_path,
        request_config=ZERO_RETRY,
        fetcher=lambda **_: raw,
    )
    assert result["game_id"].tolist() == ["0022400061", "0022400062"]
    assert result[["home_team_id", "away_team_id"]].astype(int).values.tolist() == [
        [10, 20],
        [30, 40],
    ]


def test_live_play_by_play_is_preferred_and_cached(tmp_path: Path) -> None:
    calls: list[str] = []
    live = pd.DataFrame(
        [
            {
                "period": 1,
                "clock": "PT12M00.00S",
                "actionType": "period",
                "possession": 10,
                "orderNumber": 1,
            }
        ]
    )

    def fetcher(*, source: str, **_: Any) -> pd.DataFrame:
        calls.append(source)
        return live

    first = lc.collect_play_by_play(
        "0022400061",
        season="2024-25",
        season_type="Regular Season",
        data_dir=tmp_path,
        request_config=ZERO_RETRY,
        fetcher=fetcher,
    )
    assert calls == ["live"]
    assert first.attrs["source"] == "nba_live_play_by_play"

    cached = lc.collect_play_by_play(
        "0022400061",
        season="2024-25",
        season_type="Regular Season",
        data_dir=tmp_path,
        request_config=ZERO_RETRY,
        fetcher=lambda **_: (_ for _ in ()).throw(AssertionError("cache miss")),
    )
    assert len(cached) == 1
    assert cached.attrs["source"] == "nba_live_play_by_play"


def test_stats_play_by_play_fallback_is_explicit(tmp_path: Path) -> None:
    calls: list[str] = []
    stats = pd.DataFrame(
        [
            {
                "period": 1,
                "clock": "PT12M00.00S",
                "actionType": "period",
                "actionNumber": 1,
            }
        ]
    )

    def fetcher(*, source: str, **_: Any) -> pd.DataFrame:
        calls.append(source)
        return pd.DataFrame() if source == "live" else stats

    result = lc.collect_play_by_play(
        "0021000002",
        season="2010-11",
        season_type="Regular Season",
        data_dir=tmp_path,
        request_config=ZERO_RETRY,
        fetcher=fetcher,
    )
    assert calls == ["live", "stats_v3"]
    assert result.attrs["source"] == "nba_stats_play_by_play_v3"


def test_live_box_score_is_flattened_with_starters_and_scores(tmp_path: Path) -> None:
    def player(person_id: int, starter: str) -> dict[str, Any]:
        return {
            "personId": person_id,
            "starter": starter,
            "statistics": {"minutes": "PT20M00.00S", "points": 3},
        }

    payload = {
        "game": {
            "homeTeam": {
                "teamId": 10,
                "score": 100,
                "players": [player(number, "1" if number <= 5 else "0") for number in range(1, 7)],
            },
            "awayTeam": {
                "teamId": 20,
                "score": 90,
                "players": [
                    player(number, "1" if number <= 15 else "0")
                    for number in range(11, 17)
                ],
            },
        }
    }
    result = lc.collect_box_score(
        "0022400061",
        season="2024-25",
        season_type="Regular Season",
        data_dir=tmp_path,
        request_config=ZERO_RETRY,
        fetcher=lambda **_: payload,
    )
    assert len(result) == 12
    assert set(result["teamId"]) == {10, 20}
    assert result.attrs["official_scores"] == {10: 100, 20: 90}
    assert result.attrs["home_team_id"] == 10
    assert result.attrs["away_team_id"] == 20


def test_single_game_collectors_require_explicit_season_scope(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="season"):
        lc.collect_play_by_play(
            "0022400061",
            data_dir=tmp_path,
            request_config=ZERO_RETRY,
            fetcher=lambda **_: pd.DataFrame(),
        )
    with pytest.raises(TypeError, match="season"):
        lc.collect_box_score(
            "0022400061",
            data_dir=tmp_path,
            request_config=ZERO_RETRY,
            fetcher=lambda **_: pd.DataFrame(),
        )

