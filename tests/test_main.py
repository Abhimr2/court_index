from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import main
from utils import build_metadata, dataset_path, save_dataset


def test_static_cli_collects_then_validates_cache(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main.main(
        ["--dataset", "players", "--data-dir", str(tmp_path), "--log-level", "ERROR"]
    )
    assert code == 0
    collected = json.loads(capsys.readouterr().out)
    assert collected[0]["dataset"] == "players"
    assert collected[0]["rows"] > 5000
    assert collected[0]["cache_hit"] is False
    assert (tmp_path / "raw" / "players" / "players.csv").is_file()

    code = main.main(
        [
            "--dataset",
            "players",
            "--data-dir",
            str(tmp_path),
            "--validate-only",
            "--log-level",
            "ERROR",
        ]
    )
    assert code == 0
    validated = json.loads(capsys.readouterr().out)
    assert validated[0]["cache_hit"] is True
    assert validated[0]["rows"] == collected[0]["rows"]


@pytest.mark.parametrize(
    "arguments",
    [
        ["--dataset", "traditional", "--game-id", "0022400061"],
        ["--dataset", "possessions", "--limit-games", "0"],
        [
            "--dataset",
            "possessions",
            "--game-id",
            "0022400061",
            "--limit-games",
            "1",
        ],
    ],
)
def test_cli_rejects_incompatible_limits(arguments: list[str]) -> None:
    assert main.main([*arguments, "--log-level", "ERROR"]) == 1


def test_validate_only_fails_without_cache(tmp_path: Path) -> None:
    assert (
        main.main(
            [
                "--dataset",
                "advanced",
                "--validate-only",
                "--data-dir",
                str(tmp_path),
                "--log-level",
                "ERROR",
            ]
        )
        == 1
    )


def test_all_pipeline_materializes_a_non_possession_processed_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frames = {
        "players": pd.DataFrame({"player_id": [1], "full_name": ["One"]}),
        "teams": pd.DataFrame({"team_id": [10], "full_name": ["Team"]}),
        "traditional": pd.DataFrame(
            {
                "PLAYER_ID": [1],
                "TEAM_ID": [10],
                "PLAYER_NAME": ["One"],
                "TEAM_COUNT": [1],
                "PTS": [10],
            }
        ),
        "advanced": pd.DataFrame(
            {
                "PLAYER_ID": [1],
                "TEAM_ID": [10],
                "PLAYER_NAME": ["One"],
                "TEAM_COUNT": [1],
                "TS_PCT": [0.5],
            }
        ),
        "game-logs": pd.DataFrame(
            {
                "SEASON_YEAR": ["2024-25"],
                "PLAYER_ID": [1],
                "TEAM_ID": [10],
                "GAME_ID": ["0022400061"],
                "GAME_DATE": ["2024-10-22"],
                "PTS": [10],
            }
        ),
        "possessions": pd.DataFrame({"valid": pd.Series([True], dtype="boolean")}),
    }

    def fake_collect(dataset: str, **_: object) -> pd.DataFrame:
        return frames[dataset].copy(deep=True)

    monkeypatch.setattr(main, "_collect_one", fake_collect)
    args = main.build_parser().parse_args(
        [
            "--dataset",
            "all",
            "--limit-games",
            "1",
            "--data-dir",
            str(tmp_path),
        ]
    )
    main.run(args)
    processed = [
        path
        for path in (tmp_path / "processed").rglob("*.parquet")
        if "possessions" not in path.parts
    ]
    assert processed, "--dataset all must materialize the preprocessing stage"


def test_processed_validate_only_loads_outputs_without_materializing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for dataset in ("player-stats", "player-team-stats", "normalized-game-logs"):
        frame = pd.DataFrame({"player_id": [1], "dataset_marker": [dataset]})
        path = dataset_path(
            tmp_path,
            "processed",
            dataset,
            season="2024-25",
            season_type="Regular Season",
            extension="parquet",
        )
        save_dataset(
            frame,
            path,
            metadata=build_metadata(
                dataset=dataset,
                source="unit-test",
                frame=frame,
                season="2024-25",
                season_type="Regular Season",
            ),
        )

    def must_not_materialize(*args: object, **kwargs: object) -> object:
        raise AssertionError("validate-only attempted to materialize processed data")

    monkeypatch.setattr(main, "_materialize_processed_player_data", must_not_materialize)
    args = main.build_parser().parse_args(
        [
            "--dataset",
            "processed",
            "--validate-only",
            "--data-dir",
            str(tmp_path),
        ]
    )
    summaries = main.run(args)
    assert {summary["dataset"] for summary in summaries} == {
        "player-stats",
        "player-team-stats",
        "normalized-game-logs",
    }
    assert all(summary["cache_hit"] is True for summary in summaries)

