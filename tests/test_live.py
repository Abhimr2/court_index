"""Opt-in integration tests that contact external NBA data services."""

from __future__ import annotations

from pathlib import Path

import pytest

from data_collection import (
    collect_advanced_stats,
    collect_player_game_logs,
    collect_traditional_stats,
)
from lineup_collection import collect_game_possessions
from utils import RequestConfig


pytestmark = pytest.mark.live


LIVE_CONFIG = RequestConfig(
    timeout=45,
    max_retries=2,
    backoff_factor=1,
    min_interval=0.8,
)


def test_live_completed_2024_25_core_tables(tmp_path: Path) -> None:
    traditional = collect_traditional_stats(
        "2024-25", data_dir=tmp_path, request_config=LIVE_CONFIG
    )
    advanced = collect_advanced_stats(
        "2024-25", data_dir=tmp_path, request_config=LIVE_CONFIG
    )
    logs = collect_player_game_logs(
        "2024-25", data_dir=tmp_path, request_config=LIVE_CONFIG
    )
    assert len(traditional) >= 500
    assert len(advanced) >= 500
    assert len(logs) >= 20_000
    assert {"PLAYER_ID", "TEAM_ID", "TEAM_COUNT"}.issubset(traditional.columns)
    assert {"TS_PCT", "EFG_PCT", "PIE"}.issubset(advanced.columns)
    assert {"GAME_ID", "GAME_DATE", "PLAYER_ID", "TEAM_ID"}.issubset(logs.columns)


@pytest.mark.parametrize("game_id", ["0022400001", "0022400071"])
def test_live_representative_possessions_reconcile(
    tmp_path: Path, game_id: str
) -> None:
    frame = collect_game_possessions(
        game_id,
        season="2024-25",
        season_type="Regular Season",
        refresh=True,
        data_dir=tmp_path,
        request_config=LIVE_CONFIG,
    )
    assert frame.attrs["score_reconciled"] is True
    assert frame["valid"].any()
    valid = frame.loc[frame["valid"]]
    for side in ("off", "def"):
        columns = [f"{side}_player_{number}" for number in range(1, 6)]
        assert not valid[columns].isna().any().any()
        assert valid[columns].nunique(axis=1).eq(5).all()
    assert not (
        valid[[f"off_player_{number}" for number in range(1, 6)]].apply(set, axis=1)
        & valid[[f"def_player_{number}" for number in range(1, 6)]].apply(set, axis=1)
    ).any()
