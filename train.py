"""Fit CourtIndex from Phase 1 caches. This entry point never requests NBA data."""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
from typing import Any, Sequence

import numpy as np
import pandas as pd

from data_collection import get_all_players
from evaluation import DEFAULT_ALPHA, evaluate_rapm
from lineup_collection import PLAYER_COLUMNS
from matrix_builder import (
    build_design_matrix,
    build_sample_weights,
    build_target_vector,
    create_player_index,
    filter_possessions,
)
from rapm import model_from_dict, model_to_dict, player_results, train_rapm
from rating_engine import ANCHORS, RATING_SCALE_VERSION, generate_player_ratings, rank_players
from utils import (
    DEFAULT_DATA_DIR,
    build_metadata,
    dataset_path,
    load_cached_dataset,
    metadata_path,
    read_metadata,
    save_dataset,
    validate_season,
    validate_season_type,
    write_metadata,
)

MODEL_VERSION = "courtindex-rapm-1"
REQUIRED_COLUMNS = (
    "game_id", "game_date", "season", "season_type", "observation_id",
    "observation_type", "possession_id", "valid", "offensive_team_id",
    "defensive_team_id", "points", "possessions", *PLAYER_COLUMNS,
)


def _read_cache(
    path: Path,
    dataset: str,
    columns: Sequence[str],
    season: str | None = None,
    season_type: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Check both the Phase 1 file digest and the requested dataset identity."""
    frame = load_cached_dataset(path, required_columns=columns)
    if frame is None:
        raise ValueError(
            f"Invalid or incomplete Phase 1 cache at {path}. Check its metadata, "
            "required columns and hash, then rebuild the affected dataset with main.py."
        )
    metadata = read_metadata(metadata_path(path))
    if (metadata["dataset"], metadata["season"], metadata["season_type"]) != (
        dataset, season, season_type
    ):
        raise ValueError(f"Cache metadata scope mismatch at {path}")
    return frame, metadata


def load_possessions(
    data_dir: Path, season: str, season_type: str
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Use each game's own file first, supplementing with aggregate-only games."""
    scope = dict(season=season, season_type=season_type)
    aggregate = dataset_path(data_dir, "processed", "possessions", **scope)
    paths = sorted(aggregate.parent.glob("possessions__*.parquet"))
    notes: list[str] = []
    if aggregate.exists():
        if paths and read_metadata(metadata_path(aggregate)).get("complete") is False:
            notes.append("Incomplete season aggregate skipped. Using individual games.")
        else:
            paths.append(aggregate)
    if not paths:
        raise FileNotFoundError(
            f"No possession cache at {aggregate.parent}. Run python main.py "
            f'--season {season} --season-type "{season_type}" --dataset possessions --limit-games 5'
        )

    frames = []
    individual_games: set[str] = set()
    hashes: dict[str, str] = {}
    overlap = 0
    for path in paths:
        part, meta = _read_cache(path, "possessions", REQUIRED_COLUMNS, **scope)
        for column, expected in scope.items():
            if part[column].isna().any() or not part[column].eq(expected).all():
                raise ValueError(f"Unexpected {column} in {path}, expected {expected}")
        game_ids = part["game_id"].astype("string")
        if not game_ids.str.fullmatch(r"[0-9]{10}", na=False).all():
            raise ValueError(f"Missing or malformed ten-digit game ID in {path}")
        if path == aggregate:
            covered = game_ids.isin(individual_games)
            overlap = int(covered.sum())
            part = part.loc[~covered].copy()
        else:
            game_id = path.stem.split("__")[-1]
            if set(game_ids) != {game_id} or meta["request"].get("game_id", game_id) != game_id:
                raise ValueError(f"Game ID disagrees with filename or metadata at {path}")
            individual_games.add(game_id)
            if part.attrs.get("score_reconciled") is False and part["valid"].any():
                if part.attrs.get("official_scores"):
                    raise ValueError(f"Unreconciled score on supposedly valid rows at {path}")
                notes.append(f"{game_id} has no official score available for reconciliation.")
        if not part.empty:
            hashes[path.name] = meta["sha256"]
            part.attrs.clear()
            frames.append(part)

    if not frames:
        raise ValueError("The Phase 1 possession cache is empty.")
    raw = pd.concat(frames, ignore_index=True)
    raw["game_date"] = pd.to_datetime(raw["game_date"], errors="coerce").dt.normalize()
    coverage = {
        "source_sha256": hashes,
        "ignored_aggregate_rows": overlap,
        "cached_games": int(raw["game_id"].nunique()),
        "recorded_possessions": int(raw.groupby(["game_id", "possession_id"]).ngroups),
        "notes": notes,
    }
    return raw, coverage


def _check_schedule(
    frame: pd.DataFrame, data_dir: Path, season: str, season_type: str, coverage: dict[str, Any]
) -> None:
    """When available, cross-check game dates and teams against Phase 1's index."""
    path = dataset_path(data_dir, "processed", "game_ids", season=season, season_type=season_type)
    if not path.exists():
        coverage["indexed_games"] = None
        coverage["notes"].append("No cached game index. Season coverage is unknown.")
        return
    games, meta = _read_cache(path, "game_ids", ["game_id", "game_date"], season, season_type)
    games = games.set_index("game_id")
    if games.index.hasnans or not games.index.is_unique:
        raise ValueError("The cached game index contains missing or duplicate game IDs.")
    game_ids = frame["game_id"]
    dates = pd.to_datetime(game_ids.map(games["game_date"]), errors="coerce").dt.normalize()
    if dates.isna().any() or not dates.eq(frame["game_date"]).all():
        raise ValueError("An eligible game or date disagrees with the cached game index.")
    if {"home_team_id", "away_team_id"}.issubset(games):
        home = game_ids.map(games["home_team_id"])
        away = game_ids.map(games["away_team_id"])
        for column in ("offensive_team_id", "defensive_team_id"):
            wrong = frame[column].ne(home) & frame[column].ne(away)
            if (home.notna() & away.notna() & wrong).any():
                raise ValueError(f"{column} disagrees with the cached game index.")
    coverage["indexed_games"] = len(games)
    coverage["schedule_sha256"] = meta["sha256"]
    coverage["game_coverage_fraction"] = frame["game_id"].nunique() / len(games)


def _player_directory(data_dir: Path) -> tuple[pd.DataFrame, str]:
    path = dataset_path(data_dir, "raw", "players")
    if path.exists():
        directory, metadata = _read_cache(path, "players", ["player_id", "full_name"])
        source = metadata["sha256"]
    else:
        directory = get_all_players()
        source = f"nba_api.stats.static {version('nba_api')}"
    ids = pd.to_numeric(directory["player_id"], errors="raise")
    if ids.isna().any() or (ids <= 0).any() or ids.duplicated().any() or (ids % 1 != 0).any():
        raise ValueError("Player directory requires unique positive integer IDs.")
    directory = directory.assign(player_id=ids.astype("int64")).set_index("player_id")
    return directory, source


def _fit_and_evaluate(
    frame: pd.DataFrame, alpha: float | None
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Freeze test metrics before fitting the all-eligible descriptive model."""
    held_out = None
    if frame["game_date"].nunique() >= 3:
        selected, evaluation, train_model, train_index = evaluate_rapm(frame, alpha=alpha)
        held_out = model_to_dict(train_model, train_index)
    else:
        selected = DEFAULT_ALPHA if alpha is None else alpha
        evaluation = {
            "selection_method": "smoke_default" if alpha is None else "fixed_alpha",
            "selected_alpha": selected,
            "skipped_reason": "Chronological evaluation requires three distinct game dates.",
            "test_metrics": None,
        }

    index = create_player_index(frame)
    matrix = build_design_matrix(frame, index)
    model = train_rapm(matrix, build_target_vector(frame), build_sample_weights(frame), selected)
    descriptive = model_to_dict(model, index)
    # Exercise the same JSON round trip a reader will use, including integer ID restoration.
    restored, restored_index = model_from_dict(json.loads(json.dumps(descriptive, allow_nan=False)))
    if restored_index != index or not np.allclose(
        restored.predict(matrix), model.predict(matrix), rtol=1e-12, atol=1e-12
    ):
        raise RuntimeError("Serializing the descriptive model changed its predictions.")
    bundle = {
        "evaluation": evaluation,
        "held_out_model": held_out,
        "descriptive_model": descriptive,
        "selected_alpha": selected,
        "descriptive_date_start": frame["game_date"].min().date().isoformat(),
        "descriptive_date_end": frame["game_date"].max().date().isoformat(),
        "design_shape": list(matrix.shape),
        "design_nonzeros": int(matrix.nnz),
    }
    return bundle, player_results(restored, restored_index)


def _ratings_table(
    estimates: pd.DataFrame, directory: pd.DataFrame, season: str, season_type: str, mode: str
) -> pd.DataFrame:
    """Join the descriptive effects to names and order the export columns."""
    names = estimates["player_id"].map(directory["full_name"])
    if names.astype("string").fillna("").str.strip().eq("").any():
        raise ValueError("A rated player has no name in the player directory. Check the players cache.")
    estimates = estimates.assign(
        player_name=names, season=season, season_type=season_type, model_version=MODEL_VERSION,
        run_mode=mode,
    )
    if mode == "smoke_test":
        estimates["sample_quality"] = "insufficient_data"
    ratings = rank_players(generate_player_ratings(estimates))
    return ratings[[
        "player_id", "player_name", "season", "season_type", "offensive_rapm",
        "defensive_rapm", "total_rapm", "overall_rating", "rank",
        "offensive_possessions", "defensive_possessions", "total_possessions",
        "sample_quality", "model_version", "rating_scale_version", "run_mode",
    ]]


def run_training(
    season: str,
    *,
    season_type: str = "Regular Season",
    data_dir: Path | str = DEFAULT_DATA_DIR,
    alpha: float | None = None,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Train from local data and export a ranked CSV, its sidecar and a JSON model bundle."""
    season = validate_season(season)
    season_type = validate_season_type(season_type)
    data_dir = Path(data_dir)
    if alpha is not None and (isinstance(alpha, bool) or not np.isfinite(alpha) or alpha <= 0):
        raise ValueError("--alpha must be a positive finite number.")

    raw, coverage = load_possessions(data_dir, season, season_type)
    directory, directory_source = _player_directory(data_dir)
    frame = filter_possessions(raw, valid_player_ids=directory.index)
    exclusions = frame.attrs["exclusions"]
    if frame.empty:
        raise ValueError(f"No eligible possessions. Check player IDs and Phase 1 data. {exclusions}")
    frame = frame.sort_values(["game_date", "game_id", "observation_id"]).reset_index(drop=True)
    if frame.groupby("game_id")["game_date"].nunique().gt(1).any():
        raise ValueError("One game ID has multiple dates. Correct the Phase 1 cache.")
    coverage.update({
        "filter": exclusions,
        "eligible_games": int(frame["game_id"].nunique()),
        "eligible_dates": int(frame["game_date"].nunique()),
        "scoreless_possessions": int(frame["points"].eq(0).sum()),
        "eligible_possession_fraction": len(frame) / coverage["recorded_possessions"],
        "player_directory": directory_source,
    })
    _check_schedule(frame, data_dir, season, season_type, coverage)
    # A display safeguard only. Reaching the cutoff does not certify a sample.
    smoke = (
        smoke_test or coverage["eligible_games"] < 30
        or len(frame) < 3000 or coverage["eligible_dates"] < 3
    )
    mode = "smoke_test" if smoke else "descriptive"
    if smoke:
        coverage["notes"].append("Smoke test only. Insufficient evidence for league-wide rankings.")
    bundle, estimates = _fit_and_evaluate(frame, alpha)
    ratings = _ratings_table(estimates, directory, season, season_type, mode)
    scope = dict(season=season, season_type=season_type)
    suffix = "-smoke" if smoke else ""
    dataset = "player-ratings" + suffix
    ratings_path = dataset_path(data_dir, "processed", dataset, extension="csv", **scope)
    model_path = dataset_path(data_dir, "metadata", "rapm-model" + suffix, extension="json", **scope)
    bundle.update({
        **scope, "model_version": MODEL_VERSION, "rating_scale_version": RATING_SCALE_VERSION,
        "rating_anchors": ANCHORS,
        "rating_rounding": "half_up",
        "coefficient_units": "points per 100 eligible possessions",
        "reference": "possession-weighted mean zero for each role within its own fit",
        "run_mode": mode, "coverage": coverage,
        "dependencies": {
            "python": platform.python_version(),
            **{p: version(p) for p in ("scikit-learn", "scipy", "numpy", "pandas", "pyarrow", "nba_api")},
        },
    })
    metadata = build_metadata(
        dataset=dataset, source=MODEL_VERSION, frame=ratings, **scope,
        request={"alpha": bundle["selected_alpha"], "run_mode": mode, "rating_scale": RATING_SCALE_VERSION},
        notes=coverage["notes"] + ["Provisional uncalibrated scale. Rankings use the descriptive refit."],
    )
    bundle["created_at"] = metadata["retrieved_at"]
    json.dumps(bundle, allow_nan=False)
    save_dataset(ratings, ratings_path, metadata=metadata)
    bundle["ratings_sha256"] = read_metadata(metadata_path(ratings_path))["sha256"]
    write_metadata(model_path, bundle)
    return {
        "run_mode": mode,
        "notes": coverage["notes"],
        "eligible_games": coverage["eligible_games"],
        "indexed_games": coverage["indexed_games"],
        "filter": exclusions,
        "selected_alpha": bundle["selected_alpha"],
        "selection_method": bundle["evaluation"]["selection_method"],
        "test_metrics": bundle["evaluation"]["test_metrics"],
        "players": len(ratings),
        "ratings_path": str(ratings_path),
        "model_path": str(model_path),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", default="2024-25", help="NBA season in YYYY-YY format")
    parser.add_argument("--season-type", default="Regular Season", help="Regular Season or Playoffs")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Phase 1 data root")
    parser.add_argument("--alpha", type=float, help="Fix the ridge penalty and skip the validation search")
    parser.add_argument("--smoke-test", action="store_true", help="Force separate smoke-test exports")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        summary = run_training(**vars(args))
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Training failed: {error}\n")
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
