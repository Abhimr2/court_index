"""Offline training integration tests using temporary Phase 1 caches."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from evaluation import chronological_split, predict_rapm
from lineup_collection import PLAYER_COLUMNS
from matrix_builder import build_design_matrix, build_target_vector
from rapm import model_from_dict, player_results
import train
from utils import (
    build_metadata, dataset_path, load_cached_dataset, metadata_path,
    read_metadata, save_dataset, sha256_file,
)


SCOPE = {"season": "2024-25", "season_type": "Regular Season"}


def cache(root: Path, frame: pd.DataFrame, dataset: str = "possessions", game_id=None) -> Path:
    layer = "raw" if dataset == "players" else "processed"
    scope = {} if dataset == "players" else SCOPE
    path = dataset_path(root, layer, dataset, game_id=game_id, **scope)
    metadata = build_metadata(dataset=dataset, source="local fixture", frame=frame, **scope)
    return save_dataset(frame, path, metadata=metadata)


def season_fixture(root: Path, games: int = 5, rows_per_game: int = 8) -> pd.DataFrame:
    """Create independent caches with an ID-based directory and a dated schedule."""
    rng = np.random.default_rng(123)
    players = np.arange(1, 15)
    directory = pd.DataFrame({"player_id": players, "full_name": [f"Player {i}" for i in players]})
    cache(root, directory.iloc[::-1].reset_index(drop=True), "players")
    schedule = pd.DataFrame({
        "game_id": [f"{i + 1:010d}" for i in range(games)],
        "game_date": pd.date_range("2024-10-22", periods=games),
        "home_team_id": 101, "away_team_id": 102,
    })
    cache(root, schedule, "game_ids")
    ids = schedule.index.repeat(rows_per_game)
    rows = schedule.loc[ids, ["game_id", "game_date"]].reset_index(drop=True)
    lineups = np.array([rng.permutation(players)[:10] for _ in rows.index])
    rows[PLAYER_COLUMNS] = lineups
    numbers = np.arange(len(rows)) % rows_per_game
    frame = rows.assign(
        **SCOPE, observation_id=numbers.astype(str), possession_id=numbers.astype(str),
        valid=True, observation_type="possession", offensive_team_id=101 + numbers % 2,
        defensive_team_id=102 - numbers % 2, points=rng.integers(0, 4, len(rows)), possessions=1,
    )
    cache(root, frame)
    return frame


def test_complete_training_exports_reloadable_models_and_rankings(tmp_path):
    frame = season_fixture(tmp_path, games=30, rows_per_game=100)
    summary = train.run_training(data_dir=tmp_path, **SCOPE)
    assert summary["run_mode"] == "descriptive"
    assert summary["eligible_games"] == summary["indexed_games"] == 30
    path = Path(summary["ratings_path"])
    ratings = load_cached_dataset(path)
    bundle = read_metadata(summary["model_path"])
    assert bundle["ratings_sha256"] == sha256_file(path) == read_metadata(metadata_path(path))["sha256"]
    assert bundle["coverage"]["game_coverage_fraction"] == 1
    assert bundle["design_shape"] == [3000, 28]
    assert bundle["design_nonzeros"] == 30000
    assert {"python", "numpy", "scipy", "scikit-learn", "pandas"} <= bundle["dependencies"].keys()
    assert {
        "player_id", "player_name", "season", "season_type", "offensive_rapm",
        "defensive_rapm", "total_rapm", "overall_rating", "rank", "offensive_possessions",
        "defensive_possessions", "total_possessions", "sample_quality", "model_version",
        "rating_scale_version", "run_mode",
    } <= set(ratings)
    assert ratings["season"].eq(SCOPE["season"]).all()
    assert ratings["season_type"].eq(SCOPE["season_type"]).all()
    assert ratings["player_name"].eq("Player " + ratings["player_id"].astype(str)).all()
    assert ratings["total_rapm"].is_monotonic_decreasing
    assert ratings["rank"].tolist() == list(range(1, 15))
    assert ratings["overall_rating"].between(40, 99).all()
    assert ratings["sample_quality"].eq("standard").all()
    for key in ("model_version", "rating_scale_version"):
        assert ratings[key].eq(bundle[key]).all()

    held_out, index = model_from_dict(bundle["held_out_model"])
    descriptive, full_index = model_from_dict(bundle["descriptive_model"])
    assert held_out.alpha == descriptive.alpha == summary["selected_alpha"]
    training, _, test = chronological_split(frame)
    assert held_out.offensive_possessions_.sum() == 5 * len(training)
    assert descriptive.offensive_possessions_.sum() == 5 * len(frame)
    predictions = predict_rapm(held_out, index, test)
    rmse = np.sqrt(np.mean((build_target_vector(test) - predictions) ** 2))
    assert rmse == pytest.approx(bundle["evaluation"]["test_metrics"]["possession"]["rapm"]["rmse"])
    matrix = build_design_matrix(frame, full_index)
    np.testing.assert_allclose(descriptive.predict(matrix),
                               descriptive.raw_intercept_ + matrix @ descriptive.raw_coef_)
    estimates = player_results(descriptive, full_index).set_index("player_id")
    ranked = ratings.set_index("player_id").loc[estimates.index]
    for column in ("offensive_rapm", "defensive_rapm", "total_rapm", "total_possessions"):
        np.testing.assert_allclose(ranked[column], estimates[column])


def test_cli_fixed_alpha_smoke_export_and_help(tmp_path):
    season_fixture(tmp_path)
    command = [sys.executable, "-B", train.__file__, "--season", "2024-25"]
    help_text = subprocess.run([*command, "--help"], check=True, capture_output=True, text=True)
    assert all(flag in help_text.stdout for flag in ("--data-dir", "--alpha", "--smoke-test"))
    result = subprocess.run(
        [*command, "--data-dir", str(tmp_path), "--alpha", "125", "--smoke-test"],
        check=True, capture_output=True, text=True, cwd=tmp_path,
    )
    summary = json.loads(result.stdout)
    assert summary["selected_alpha"] == 125
    assert summary["selection_method"] == "fixed_alpha"
    assert summary["run_mode"] == "smoke_test"
    assert "smoke" in Path(summary["model_path"]).stem
    assert "smoke" in Path(summary["ratings_path"]).stem
    ratings = load_cached_dataset(summary["ratings_path"])
    assert ratings["sample_quality"].eq("insufficient_data").all()
    assert ratings["run_mode"].eq("smoke_test").all()


def test_automatic_smoke_on_one_date_and_skipped_evaluation(tmp_path):
    frame = season_fixture(tmp_path, games=1)
    frame.loc[0, "valid"] = False
    frame.loc[1, "off_player_1"] = 99
    cache(tmp_path, frame)
    summary = train.run_training(data_dir=tmp_path, **SCOPE)
    assert summary["run_mode"] == "smoke_test"
    assert summary["filter"]["reasons"] == {"unknown_player_id": 1, "invalid_source": 1}
    bundle = read_metadata(summary["model_path"])
    assert bundle["held_out_model"] is None
    assert bundle["evaluation"]["test_metrics"] is None
    assert "three distinct" in bundle["evaluation"]["skipped_reason"]


def test_game_file_wins_over_aggregate_and_score_reconciliation_is_explicit(tmp_path):
    frame = season_fixture(tmp_path)
    game_id = frame.iloc[0]["game_id"]
    game = frame.loc[frame["game_id"].eq(game_id)].copy()
    game["points"] = 0
    game.attrs.update(score_reconciled=False, official_scores={})
    cache(tmp_path, game, game_id=game_id)
    loaded, coverage = train.load_possessions(tmp_path, **SCOPE)
    assert len(loaded) == len(frame)
    assert coverage["ignored_aggregate_rows"] == len(game)
    assert loaded.loc[loaded["game_id"].eq(game_id), "points"].sum() == 0
    assert any("no official score" in note for note in coverage["notes"])
    game.attrs["official_scores"] = {"101": 99, "102": 103}
    cache(tmp_path, game, game_id=game_id)
    with pytest.raises(ValueError, match="Unreconciled score"):
        train.load_possessions(tmp_path, **SCOPE)


def test_refuse_invalid_scope_hash_schedule_or_empty_inputs(tmp_path):
    with pytest.raises(FileNotFoundError, match="main.py"):
        train.run_training(data_dir=tmp_path, **SCOPE)
    frame = season_fixture(tmp_path)
    for changes, message in [
        ({"season": "2023-24"}, "Unexpected season"),
        ({"season_type": "Playoffs"}, "Unexpected season_type"),
        ({"game_date": "2024-10-01"}, "cached game index"),
        ({"offensive_team_id": 999}, "cached game index"),
        ({"valid": False}, "No eligible possessions"),
    ]:
        cache(tmp_path, frame.assign(**changes))
        with pytest.raises(ValueError, match=message):
            train.run_training(data_dir=tmp_path, **SCOPE)
    path = cache(tmp_path, frame)
    path.write_bytes(path.read_bytes() + b"changed after caching")
    with pytest.raises(ValueError, match="hash"):
        train.run_training(data_dir=tmp_path, **SCOPE)
    with pytest.raises(ValueError, match="alpha"):
        train.run_training(data_dir=tmp_path, alpha=float("nan"), **SCOPE)
