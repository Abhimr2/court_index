from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from feature_engineering import FEATURE_COLUMNS, build_player_features
from feature_sources import SEASON_TYPE, load_observations, load_targets
from synthetic_data import synthetic_periods
from utils import (
    DEFAULT_DATA_DIR,
    build_metadata,
    dataset_path,
    metadata_path,
    save_dataset,
    validate_season,
)

TARGET_COLUMNS = ("target_offensive_rapm", "target_defensive_rapm")
DATE_COLUMNS = ("observation_start_date", "observation_date", "target_start_date", "target_end_date")
SNAPSHOT_COLUMNS = (
    "player_id", "season", "season_type", "is_synthetic", *DATE_COLUMNS[:2], *FEATURE_COLUMNS,
)
TRAINING_COLUMNS = (
    "player_id", "season", "season_type", "target_season", "is_synthetic",
    *DATE_COLUMNS, *FEATURE_COLUMNS, *TARGET_COLUMNS,
)


def _next_season(season: str) -> str:
    year = int(validate_season(season)[:4]) + 1
    return f"{year}-{(year + 1) % 100:02d}"


def _snapshot(
    stats: pd.DataFrame, tracking: dict[str, pd.DataFrame],
    start: pd.Timestamp, end: pd.Timestamp, *, synthetic: bool,
) -> pd.DataFrame:
    features = build_player_features(stats, tracking)
    return features.assign(
        season=stats["season"].iloc[0], season_type=SEASON_TYPE, is_synthetic=synthetic,
        observation_start_date=start, observation_date=end,
    )[list(SNAPSHOT_COLUMNS)]


def pair_periods(
    snapshot: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    target_season: str,
    target_start_date: str | pd.Timestamp,
    target_end_date: str | pd.Timestamp,
) -> pd.DataFrame:
    context = ["season", "season_type", "is_synthetic", *DATE_COLUMNS[:2]]
    if snapshot.empty or snapshot[context].isna().any().any() or len(snapshot[context].drop_duplicates()) != 1:
        raise ValueError("Expected one observation period with complete dates.")
    row = snapshot.iloc[0]
    if row["season_type"] != SEASON_TYPE or target_season != _next_season(row["season"]):
        raise ValueError("Targets must come from the immediately following regular season.")
    for column, expected in (("season", target_season), ("season_type", SEASON_TYPE),
                             ("is_synthetic", row["is_synthetic"])):
        if column in labels and not labels[column].eq(expected).fillna(False).all():
            raise ValueError(f"Unexpected {column} in target rows.")
    dates = []
    for value in (row["observation_start_date"], row["observation_date"], target_start_date, target_end_date):
        date = pd.Timestamp(value)
        if pd.isna(date) or date.tzinfo is not None:
            raise ValueError("Use complete, timezone-free calendar dates for both periods.")
        dates.append(date.normalize())
    if not dates[0] <= dates[1] < dates[2] <= dates[3]:
        raise ValueError("Observation and target periods must be ordered and strictly disjoint.")
    for season, bounds in ((row["season"], dates[:2]), (target_season, dates[2:])):
        year = int(season[:4])
        if any(d.year not in (year, year + 1) for d in bounds):
            raise ValueError(f"Dates are outside the season {season}.")
    for frame in (snapshot, labels):
        ids = frame["player_id"]
        if (not pd.api.types.is_integer_dtype(ids) or ids.isna().any()
                or (ids <= 0).any() or ids.duplicated().any()):
            raise ValueError("Expected one row per positive integer player ID in each period.")

    # League reference rates have already been computed across the entire observation roster.
    targets = labels[["player_id", "offensive_rapm", "defensive_rapm"]].rename(
        columns={"offensive_rapm": TARGET_COLUMNS[0], "defensive_rapm": TARGET_COLUMNS[1]}
    )
    paired = snapshot[list(SNAPSHOT_COLUMNS)].merge(targets, on="player_id", validate="one_to_one")
    if paired.empty:
        raise ValueError("No players have eligible next-season labels for this observation period.")
    paired[list(TARGET_COLUMNS)] = paired[list(TARGET_COLUMNS)].astype("float64")
    if not np.isfinite(paired[list(TARGET_COLUMNS)].to_numpy()).all():
        raise ValueError("Both RAPM targets must be finite for every matched player.")
    paired["target_season"] = target_season
    for column, value in zip(DATE_COLUMNS, dates, strict=True):
        paired[column] = value
    return paired[list(TRAINING_COLUMNS)].sort_values("player_id", ignore_index=True)


def build_synthetic_dataset(seed: int = 42) -> pd.DataFrame:
    prior = None
    pairs = []
    for stats, tracking, labels in synthetic_periods(seed):
        season = stats["season"].iloc[0]
        year = int(season[:4])
        start, end = pd.Timestamp(year, 10, 20), pd.Timestamp(year + 1, 4, 15)
        if prior is not None:
            pairs.append(pair_periods(
                prior, labels, target_season=season, target_start_date=start, target_end_date=end,
            ))
        prior = _snapshot(stats, tracking, start, end, synthetic=True)
    return pd.concat(pairs, ignore_index=True)


def build_real_snapshot(
    data_dir: Path, season: str
) -> tuple[pd.DataFrame, dict[str, Any]]:
    stats, tracking, start, end, audit = load_observations(data_dir, season)
    return _snapshot(stats, tracking, start, end, synthetic=False), audit


def build_training_dataset(
    data_dir: Path, seasons: Sequence[str]
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    years = [validate_season(s) for s in seasons]
    if not years or len(years) != len(set(years)):
        raise ValueError("Specify distinct observation seasons.")
    pairs, audits = [], []
    for season in sorted(years):
        snapshot, audit = build_real_snapshot(data_dir, season)
        target_season = _next_season(season)
        labels, start, end, target_audit = load_targets(data_dir, target_season)
        if pd.Timestamp(target_audit["schedule_start"]) <= snapshot["observation_date"].max():
            raise ValueError("The target schedule overlaps the observation period.")
        paired = pair_periods(
            snapshot, labels, target_season=target_season, target_start_date=start, target_end_date=end,
        )
        audits.append({
            "observation": audit, "target": target_audit, "matched_players": len(paired),
            "without_eligible_target": len(snapshot) - len(paired),
        })
        pairs.append(paired)
    return pd.concat(pairs, ignore_index=True), audits


def _export(
    root: Path, dataset: str, frame: pd.DataFrame, audit: dict[str, Any], *, season: str | None = None
) -> dict[str, Any]:
    synthetic = bool(frame["is_synthetic"].iloc[0])
    labeled = all(column in frame for column in TARGET_COLUMNS)
    dates = DATE_COLUMNS if labeled else DATE_COLUMNS[:2]
    scope = {"season": season, "season_type": SEASON_TYPE} if season else {}
    path = dataset_path(root, "processed", dataset, **scope)
    if synthetic:
        note = "SYNTHETIC development only. Fictional players and mock outcomes. No NBA RAPM labels."
    elif labeled:
        note = "Only players with standard-quality next-season descriptive RAPM are included."
    else:
        note = "Real season-end predictors only. No subsequent RAPM targets are attached."
    metadata = build_metadata(
        dataset=dataset, source="court_index.feature_builder", frame=frame, notes=[note], **scope,
    )
    windows = frame[list(dates)].drop_duplicates().sort_values("observation_date")
    metadata.update(
        is_synthetic=synthetic, feature_columns=list(FEATURE_COLUMNS),
        target_columns=list(TARGET_COLUMNS) if labeled else [], date_columns=list(dates),
        periods=windows.astype("string").to_dict("records"), provenance=audit,
        missing_values=frame.isna().sum().to_dict(),
    )
    save_dataset(frame, path, metadata=metadata)
    return {
        "dataset_path": str(path.resolve()), "metadata_path": str(metadata_path(path).resolve()),
        "rows": len(frame), "columns": len(frame.columns), "features": len(FEATURE_COLUMNS),
        "targets": len(metadata["target_columns"]), "periods": len(windows),
        "is_synthetic": synthetic, "note": note,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare CourtIndex features and later-period labels offline.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--season", help="Export a real unlabeled season-end snapshot, e.g. 2024-25")
    mode.add_argument("--training-seasons", nargs="+", help="Join each observation season to next-season RAPM")
    mode.add_argument("--synthetic", action="store_true", help="Generate fictional development data only")
    parser.add_argument("--seed", type=int, help="Synthetic random seed (default 42)")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args(argv)
    if args.seed is not None and not args.synthetic:
        parser.error("--seed applies only to --synthetic.")
    try:
        if args.synthetic:
            seed = 42 if args.seed is None else args.seed
            frame = build_synthetic_dataset(seed)
            summary = _export(args.data_dir, "phase3-synthetic", frame, {"seed": seed})
        elif args.season:
            season = validate_season(args.season)
            frame, audit = build_real_snapshot(args.data_dir, season)
            summary = _export(args.data_dir, "player-features", frame, audit, season=season)
        else:
            frame, audits = build_training_dataset(args.data_dir, args.training_seasons)
            summary = _export(args.data_dir, "phase3-training", frame, {"season_pairs": audits})
    except (OSError, ValueError) as error:
        parser.exit(1, f"Data preparation failed: {error}\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
