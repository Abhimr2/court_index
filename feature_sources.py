from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from feature_engineering import STATS_COLUMNS, TRACKING_SOURCES
from utils import (
    dataset_path,
    load_cached_dataset,
    metadata_path,
    read_metadata,
    sha256_file,
    validate_season,
)

SEASON_TYPE = "Regular Season"
BOX_TOTALS = (
    "min", "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
    "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "pf",
)


def _path(root: Path, season: str, name: str, layer: str = "processed", **kwargs) -> Path:
    return dataset_path(root, layer, name, season=season, season_type=SEASON_TYPE, **kwargs)


def _read(
    path: Path, name: str, season: str, columns: tuple[str, ...], audit: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {name} for {season} at {path}")
    frame = load_cached_dataset(path, required_columns=columns)
    if frame is None:
        raise ValueError(f"Invalid or empty cache at {path}. Check its schema, sidecar and hash.")
    meta = read_metadata(metadata_path(path))
    if frame.empty and not (
        name in TRACKING_SOURCES and meta.get("coverage_status") in {"unavailable", "partial"}
    ):
        raise ValueError(f"Empty cache at {path}")
    if (meta["dataset"], meta["season"], meta["season_type"]) != (name, season, SEASON_TYPE):
        raise ValueError(f"Wrong dataset or season scope at {path}")
    for column, expected in (("season", season), ("season_type", SEASON_TYPE)):
        if column in frame and not frame[column].eq(expected).fillna(False).all():
            raise ValueError(f"Unexpected {column} in {path}")
    audit.setdefault("source_sha256", {})[name] = meta["sha256"]
    return frame, meta


def _schedule(root: Path, season: str, audit: dict[str, Any]) -> pd.Series:
    games, _ = _read(
        _path(root, season, "game_ids"), "game_ids", season, ("game_id", "game_date"), audit
    )
    if not games["game_id"].astype("string").str.fullmatch(r"[0-9]{10}", na=False).all():
        raise ValueError(f"Invalid game IDs for {season}")
    dates = pd.to_datetime(games.set_index("game_id")["game_date"], errors="coerce").dt.normalize()
    year = int(season[:4])
    if not dates.index.is_unique or not dates.dt.year.isin([year, year + 1]).all():
        raise ValueError(f"Duplicate games or invalid schedule dates for {season}")
    audit["indexed_games"] = len(dates)
    return dates


def _reconcile(stats: pd.DataFrame, logs: pd.DataFrame, schedule: pd.Series) -> None:
    if logs[["player_id", "game_id"]].isna().any().any() or logs.duplicated(["player_id", "game_id"]).any():
        raise ValueError("Expected one dated game log per player and game.")
    dates = pd.to_datetime(logs["game_date"], errors="coerce").dt.normalize()
    if set(logs["game_id"]) != set(schedule.index) or not dates.eq(logs["game_id"].map(schedule)).all():
        raise ValueError("Game log coverage or dates disagree with the observation schedule.")
    if stats["player_id"].duplicated().any() or set(stats["player_id"]) != set(logs["player_id"]):
        raise ValueError("Season totals and game logs must cover the same unique players.")

    # This rejects an earlier schedule paired with a later season aggregate.
    grouped = logs.groupby("player_id")
    totals = grouped[list(BOX_TOTALS)].sum(min_count=1)
    totals["gp"] = grouped.size()
    observed = stats.set_index("player_id").loc[totals.index, totals.columns]
    for column in totals:
        left = observed[column].to_numpy(dtype=float, na_value=np.nan)
        right = totals[column].to_numpy(dtype=float, na_value=np.nan)
        known = np.isfinite(left)
        if not np.allclose(left[known], right[known], rtol=0, atol=1e-5):
            raise ValueError(f"Season {column} totals disagree with dated game logs.")


def load_observations(
    root: Path, season: str
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], pd.Timestamp, pd.Timestamp, dict[str, Any]]:
    season = validate_season(season)
    audit: dict[str, Any] = {"season": season, "tracking": {}}
    schedule = _schedule(root, season, audit)
    stats, _ = _read(
        _path(root, season, "player-stats"), "player-stats", season, STATS_COLUMNS, audit
    )
    logs, _ = _read(
        _path(root, season, "normalized-game-logs"), "normalized-game-logs", season,
        ("player_id", "game_id", "game_date", "season", "season_type", *BOX_TOTALS), audit,
    )
    _reconcile(stats, logs, schedule)
    audit.update(player_games=len(logs), players=len(stats))
    tracking = {}
    roster = stats.set_index("player_id")
    for name in TRACKING_SOURCES:
        path = _path(root, season, name, "raw")
        if not path.exists():
            audit["tracking"][name] = "missing"
            continue
        table, meta = _read(path, name, season, ("PLAYER_ID",), audit)
        request = meta["request"]
        mode = "per_mode_time" if name == "hustle" else "per_mode_simple"
        if (request.get("season") != season or request.get("season_type_all_star") != SEASON_TYPE
                or request.get(mode) != "Totals"):
            raise ValueError(f"Expected season totals for {name} in {season}.")
        status = meta.get("coverage_status", "unknown")
        audit["tracking"][name] = {"status": status, "rows": len(table)}
        if status == "available":
            players = table["PLAYER_ID"]
            games = "G" if name == "hustle" else "GP"
            if not players.isin(roster.index).all():
                raise ValueError(f"Unknown player in {name} for {season}.")
            # Tracking minutes are rounded separately by the provider.
            if (("MIN" in table and (table["MIN"] > players.map(roster["min"]) + 1).any())
                    or (games in table and (table[games] > players.map(roster["gp"])).any())):
                raise ValueError(f"{name} exceeds the dated observation exposure.")
            tracking[name] = table
    return stats, tracking, schedule.min(), schedule.max(), audit


def _check_possession_sources(
    root: Path, season: str, sources: dict[str, str], schedule: pd.Series
) -> None:
    folder = _path(root, season, "possessions").parent
    for filename, digest in sources.items():
        if not re.fullmatch(r"possessions(?:__[0-9]{10})?\.parquet", filename):
            raise ValueError("Unrecognized Phase 2 possession source.")
        path = folder / filename
        frame, meta = _read(
            path, "possessions", season, ("game_id", "game_date", "season", "season_type"), {}
        )
        if meta["sha256"] != digest:
            raise ValueError(f"Possession cache changed since the Phase 2 export at {path}.")
        expected = frame["game_id"].map(schedule)
        dates = pd.to_datetime(frame["game_date"], errors="coerce").dt.normalize()
        if expected.isna().any() or not dates.eq(expected).all():
            raise ValueError(f"Possession dates disagree with the target schedule at {path}.")


def load_targets(
    root: Path, season: str
) -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp, dict[str, Any]]:
    season = validate_season(season)
    audit: dict[str, Any] = {"season": season}
    path = _path(root, season, "player-ratings", extension="csv")
    ratings, meta = _read(
        path, "player-ratings", season,
        ("player_id", "season", "season_type", "offensive_rapm", "defensive_rapm",
         "run_mode", "model_version", "sample_quality"), audit,
    )
    bundle_path = _path(root, season, "rapm-model", "metadata", extension="json")
    bundle = read_metadata(bundle_path)
    if (bundle.get("season") != season or bundle.get("season_type") != SEASON_TYPE
            or bundle.get("run_mode") != "descriptive"
            or meta["request"].get("run_mode") != "descriptive"
            or not ratings["run_mode"].eq("descriptive").fillna(False).all()):
        raise ValueError("Only descriptive, season-matched Phase 2 ratings can supply targets.")
    if (bundle.get("ratings_sha256") != meta["sha256"]
            or bundle.get("model_version") != meta["source"]
            or not ratings["model_version"].eq(meta["source"]).fillna(False).all()):
        raise ValueError("Phase 2 ratings do not match the saved RAPM bundle.")
    schedule = _schedule(root, season, audit)
    coverage = bundle.get("coverage", {})
    if (coverage.get("schedule_sha256") != audit["source_sha256"]["game_ids"]
            or coverage.get("indexed_games") != len(schedule)
            or not coverage.get("source_sha256")):
        raise ValueError("The RAPM target period lacks matching schedule and possession provenance.")
    _check_possession_sources(root, season, coverage["source_sha256"], schedule)
    start = pd.to_datetime(bundle.get("descriptive_date_start"), errors="coerce")
    end = pd.to_datetime(bundle.get("descriptive_date_end"), errors="coerce")
    if pd.isna(start) or pd.isna(end) or start not in schedule.values or end not in schedule.values or start > end:
        raise ValueError("RAPM target dates disagree with the target schedule.")
    if ratings["player_id"].isna().any() or ratings["player_id"].duplicated().any():
        raise ValueError("Phase 2 ratings require one row per player ID.")
    eligible = ratings["sample_quality"].eq("standard").fillna(False)
    audit.update(
        model_sha256=sha256_file(bundle_path), eligible_games=coverage.get("eligible_games"),
        schedule_start=schedule.min().date().isoformat(), schedule_end=schedule.max().date().isoformat(),
        rated_players=len(ratings), excluded_low_sample=int((~eligible).sum()),
    )
    return ratings.loc[eligible, ["player_id", "offensive_rapm", "defensive_rapm"]], start, end, audit
