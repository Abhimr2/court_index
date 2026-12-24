from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import requests

import data_collection as dc
from utils import CollectionError, RequestConfig, metadata_path


class FakeEndpoint:
    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame

    def get_data_frames(self) -> list[pd.DataFrame]:
        return [self.frame.copy()]


def _required_frame(columns: tuple[str, ...]) -> pd.DataFrame:
    values: dict[str, list[Any]] = {}
    for column in columns:
        if column in {"PLAYER_NAME", "TEAM_ABBREVIATION", "SEASON_YEAR", "GAME_DATE", "MATCHUP"}:
            values[column] = [
                {
                    "PLAYER_NAME": "Test Player",
                    "TEAM_ABBREVIATION": "TST",
                    "SEASON_YEAR": "2024-25",
                    "GAME_DATE": "2024-10-22",
                    "MATCHUP": "TST vs. OPP",
                }[column]
            ]
        elif column == "GAME_ID":
            values[column] = [22400061]
        elif column == "PLAYER_ID":
            values[column] = [1]
        elif column == "TEAM_ID":
            values[column] = [10]
        else:
            values[column] = [1]
    return pd.DataFrame(values)


def test_static_directories_and_exact_player_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    all_players = dc.get_all_players()
    active = dc.get_active_players()
    teams = dc.get_teams()
    assert {"player_id", "full_name", "is_active"}.issubset(all_players.columns)
    assert active["is_active"].all()
    assert all_players["player_id"].dtype == "Int64"
    assert len(teams) == 30

    directory = pd.DataFrame(
        {
            "player_id": pd.Series([1, 2, 3], dtype="Int64"),
            "full_name": ["Exact Name", "Duplicate", " duplicate "],
            "first_name": ["Exact", "First", "Second"],
            "last_name": ["Name", "Duplicate", "Duplicate"],
            "is_active": pd.Series([True, True, True], dtype="boolean"),
        }
    )
    monkeypatch.setattr(dc, "get_all_players", lambda: directory.copy())
    monkeypatch.setattr(dc, "get_active_players", lambda: directory.copy())
    assert dc.find_player_id("  EXACT   name ") == 1
    with pytest.raises(dc.AmbiguousPlayerError):
        dc.find_player_id("duplicate")
    with pytest.raises(LookupError):
        dc.find_player_id("missing")


def test_traditional_collector_persists_and_reuses_cache(tmp_path: Path) -> None:
    frame = _required_frame(dc._TRADITIONAL_REQUIRED)
    calls: list[dict[str, Any]] = []

    def factory(**kwargs: Any) -> FakeEndpoint:
        calls.append(kwargs)
        return FakeEndpoint(frame)

    config = RequestConfig(timeout=7, max_retries=0, min_interval=0)
    first = dc.collect_traditional_stats(
        "2024-25", data_dir=tmp_path, request_config=config, endpoint_factory=factory
    )
    assert first.equals(frame)
    assert calls[0]["season"] == "2024-25"
    assert calls[0]["measure_type_detailed_defense"] == "Base"
    assert calls[0]["timeout"] == 7

    def should_not_run(**kwargs: Any) -> FakeEndpoint:
        raise AssertionError("valid cache was not reused")

    cached = dc.collect_traditional_stats(
        "2024-25",
        data_dir=tmp_path,
        request_config=config,
        endpoint_factory=should_not_run,
    )
    assert cached.equals(frame)

    dc.collect_traditional_stats(
        "2024-25",
        data_dir=tmp_path,
        refresh=True,
        request_config=config,
        endpoint_factory=factory,
    )
    assert len(calls) == 2


def test_missing_required_schema_is_rejected(tmp_path: Path) -> None:
    def factory(**kwargs: Any) -> FakeEndpoint:
        return FakeEndpoint(pd.DataFrame({"PLAYER_ID": [1]}))

    with pytest.raises(dc.DatasetSchemaError, match="missing required columns"):
        dc.collect_advanced_stats(
            "2024-25",
            data_dir=tmp_path,
            request_config=RequestConfig(max_retries=0, min_interval=0),
            endpoint_factory=factory,
        )


def test_game_log_ids_remain_zero_padded_strings(tmp_path: Path) -> None:
    frame = _required_frame(dc._GAME_LOG_REQUIRED)

    result = dc.collect_player_game_logs(
        "2024-25",
        data_dir=tmp_path,
        request_config=RequestConfig(max_retries=0, min_interval=0),
        endpoint_factory=lambda **_: FakeEndpoint(frame),
    )
    assert str(result["GAME_ID"].dtype) == "string"
    assert result.loc[0, "GAME_ID"] == "0022400061"


@pytest.mark.parametrize(
    ("dataset", "measure"),
    [
        ("catch-shoot", "CatchShoot"),
        ("pull-up", "PullUpShot"),
        ("drives", "Drives"),
        ("passing", "Passing"),
        ("defense", "Defense"),
        ("rebounding", "Rebounding"),
        ("speed-distance", "SpeedDistance"),
        ("hustle", None),
    ],
)
def test_tracking_dataset_mappings(
    tmp_path: Path, dataset: str, measure: str | None
) -> None:
    spec = dc._TRACKING_SPECS[dataset]
    frame = _required_frame(tuple(spec["required"]))
    calls: list[dict[str, Any]] = []

    def factory(**kwargs: Any) -> FakeEndpoint:
        calls.append(kwargs)
        return FakeEndpoint(frame)

    result = dc.collect_tracking_stats(
        "2024-25",
        dataset,
        data_dir=tmp_path,
        request_config=RequestConfig(max_retries=0, min_interval=0),
        endpoint_factory=factory,
    )
    assert result.shape[0] == 1
    if measure is None:
        assert "pt_measure_type" not in calls[0]
    else:
        assert calls[0]["pt_measure_type"] == measure

    raw_path = (
        tmp_path
        / "raw"
        / dataset
        / "2024_25"
        / "regular_season"
        / f"{dataset}.parquet"
    )
    metadata = json.loads(metadata_path(raw_path).read_text(encoding="utf-8"))
    assert metadata["coverage_status"] in {"available", "partial", "unavailable"}


def test_endpoint_timeout_exhaustion_is_wrapped(tmp_path: Path) -> None:
    attempts = 0

    def factory(**kwargs: Any) -> FakeEndpoint:
        nonlocal attempts
        attempts += 1
        raise requests.Timeout("provider timeout")

    with pytest.raises(CollectionError, match="after 2 attempt"):
        dc.collect_traditional_stats(
            "2024-25",
            data_dir=tmp_path,
            request_config=RequestConfig(
                max_retries=1, backoff_factor=0, min_interval=0
            ),
            endpoint_factory=factory,
        )
    assert attempts == 2
