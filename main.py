"""Command-line entry point for the CourtIndex Phase 1 data pipeline."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Callable, Sequence

import pandas as pd

from data_collection import (
    collect_advanced_stats,
    collect_player_game_logs,
    collect_tracking_stats,
    collect_traditional_stats,
    get_active_players,
    get_all_players,
    get_teams,
)
from lineup_collection import (
    collect_game_possessions,
    collect_season_possessions,
    validate_possessions,
)
from preprocessing import (
    add_league_relative_shooting,
    add_possession_adjusted_stats,
    merge_player_stats,
    normalize_dtypes,
    resolve_traded_player_rows,
)
from utils import (
    DEFAULT_DATA_DIR,
    RequestConfig,
    build_metadata,
    configure_logging,
    dataset_path,
    load_cached_dataset,
    save_dataset,
    validate_season,
    validate_season_type,
)


TRACKING_DATASETS = (
    "catch-shoot",
    "pull-up",
    "drives",
    "passing",
    "defense",
    "rebounding",
    "speed-distance",
    "hustle",
)
CORE_DATASETS = ("players", "teams", "traditional", "advanced", "game-logs")
DATASET_CHOICES = (
    "players",
    "active-players",
    "teams",
    "traditional",
    "advanced",
    "game-logs",
    *TRACKING_DATASETS,
    "possessions",
    "processed",
    "all",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect, cache, preprocess, and validate CourtIndex Phase 1 NBA data."
    )
    parser.add_argument("--season", default="2024-25", help="NBA season in YYYY-YY form")
    parser.add_argument(
        "--season-type",
        default="Regular Season",
        help="Regular Season or Playoffs",
    )
    parser.add_argument("--dataset", choices=DATASET_CHOICES, required=True)
    parser.add_argument("--game-id", help="Single NBA game ID (possessions only)")
    parser.add_argument(
        "--limit-games",
        type=int,
        help="Maximum games for season possession collection",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--refresh", action="store_true", help="Bypass valid caches")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate existing cached artifacts without network requests",
    )
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--backoff-factor", type=float, default=1.0)
    parser.add_argument("--pace", type=float, default=0.6, help="Seconds between requests")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
    )
    return parser


def _static_dataset(
    name: str,
    getter: Callable[[], pd.DataFrame],
    *,
    data_dir: Path,
    refresh: bool,
) -> pd.DataFrame:
    path = dataset_path(data_dir, "raw", name)
    if not refresh:
        cached = load_cached_dataset(path)
        if cached is not None:
            cached.attrs["cache_hit"] = True
            cached.attrs["path"] = str(path)
            return cached

    frame = getter()
    metadata = build_metadata(
        dataset=name,
        source="nba_api.stats.static",
        frame=frame,
        request={},
        notes="Current static reference; active/team attributes are not historical.",
    )
    save_dataset(frame, path, metadata=metadata)
    frame.attrs["cache_hit"] = False
    frame.attrs["path"] = str(path)
    return frame


def _summary(name: str, frame: pd.DataFrame) -> dict[str, object]:
    valid_rows: int | None = None
    if "valid" in frame.columns:
        valid_rows = int(frame["valid"].fillna(False).astype(bool).sum())
    return {
        "dataset": name,
        "rows": len(frame),
        "columns": len(frame.columns),
        "valid_rows": valid_rows,
        "cache_hit": frame.attrs.get("cache_hit"),
        "path": frame.attrs.get("path"),
    }


def _materialize_processed_player_data(
    traditional: pd.DataFrame,
    advanced: pd.DataFrame,
    game_logs: pd.DataFrame,
    *,
    season: str,
    season_type: str,
    data_dir: Path,
) -> dict[str, pd.DataFrame]:
    """Create canonical player-season, team-split, and game-log datasets."""

    merged = merge_player_stats(
        traditional,
        advanced,
        season=season,
        season_type=season_type,
    )
    aggregate = resolve_traded_player_rows(merged, mode="aggregate")
    shooting_components = {"pts", "fgm", "fga", "fg3m", "fta"}
    if shooting_components.issubset(aggregate.columns):
        aggregate = add_league_relative_shooting(aggregate)
    adjusted_columns = [
        column
        for column in ("pts", "ast", "reb", "stl", "blk", "tov")
        if column in aggregate
    ]
    if "poss" in aggregate and adjusted_columns:
        aggregate = add_possession_adjusted_stats(
            aggregate,
            adjusted_columns,
            possessions_column="poss",
        )

    normalized_logs = normalize_dtypes(game_logs)
    if "season_type" not in normalized_logs:
        normalized_logs["season_type"] = pd.Series(
            [season_type] * len(normalized_logs), dtype="string"
        )
    team_specific = resolve_traded_player_rows(merged, normalized_logs, mode="team")

    outputs = {
        "player-stats": aggregate,
        "player-team-stats": team_specific,
        "normalized-game-logs": normalized_logs,
    }
    for dataset, frame in outputs.items():
        path = dataset_path(
            data_dir,
            "processed",
            dataset,
            season=season,
            season_type=season_type,
            extension="parquet",
        )
        metadata = build_metadata(
            dataset=dataset,
            source="court_index.preprocessing",
            frame=frame,
            season=season,
            season_type=season_type,
            request={"traditional": "traditional", "advanced": "advanced", "game_logs": "game-logs"},
            notes=[
                "Multi-team season totals are not attributed to the final listed team.",
                "Team-specific traded-player traditional splits derive from dated game logs.",
            ],
        )
        save_dataset(frame, path, metadata=metadata)
        frame.attrs["path"] = str(path)
        frame.attrs["cache_hit"] = False
    return outputs


def _load_core_caches(
    *,
    season: str,
    season_type: str,
    data_dir: Path,
) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for dataset in ("traditional", "advanced", "game-logs"):
        frames[dataset] = _validate_cached(
            dataset,
            season=season,
            season_type=season_type,
            game_id=None,
            data_dir=data_dir,
        )
    return frames


def _collect_one(
    dataset: str,
    *,
    season: str,
    season_type: str,
    game_id: str | None,
    limit_games: int | None,
    data_dir: Path,
    refresh: bool,
    request_config: RequestConfig,
) -> pd.DataFrame:
    shared = {
        "season_type": season_type,
        "refresh": refresh,
        "data_dir": data_dir,
        "request_config": request_config,
    }
    if dataset == "players":
        return _static_dataset("players", get_all_players, data_dir=data_dir, refresh=refresh)
    if dataset == "active-players":
        return _static_dataset(
            "active-players", get_active_players, data_dir=data_dir, refresh=refresh
        )
    if dataset == "teams":
        return _static_dataset("teams", get_teams, data_dir=data_dir, refresh=refresh)
    if dataset == "traditional":
        return collect_traditional_stats(season, **shared)
    if dataset == "advanced":
        return collect_advanced_stats(season, **shared)
    if dataset == "game-logs":
        return collect_player_game_logs(season, **shared)
    if dataset in TRACKING_DATASETS:
        return collect_tracking_stats(season, dataset, **shared)
    if dataset == "possessions":
        if game_id:
            return collect_game_possessions(
                game_id,
                season=season,
                season_type=season_type,
                refresh=refresh,
                data_dir=data_dir,
                request_config=request_config,
            )
        return collect_season_possessions(
            season,
            season_type,
            limit_games=limit_games,
            refresh=refresh,
            data_dir=data_dir,
            request_config=request_config,
        )
    raise ValueError(f"unsupported dataset: {dataset}")


def _validation_path(
    dataset: str,
    *,
    season: str,
    season_type: str,
    game_id: str | None,
    data_dir: Path,
) -> Path:
    if dataset in {"players", "active-players", "teams"}:
        return dataset_path(data_dir, "raw", dataset)
    if dataset == "possessions":
        return dataset_path(
            data_dir,
            "processed",
            dataset,
            season=season,
            season_type=season_type,
            game_id=game_id,
        )
    return dataset_path(
        data_dir,
        "raw",
        dataset,
        season=season,
        season_type=season_type,
    )


def _validate_cached(
    dataset: str,
    *,
    season: str,
    season_type: str,
    game_id: str | None,
    data_dir: Path,
) -> pd.DataFrame:
    path = _validation_path(
        dataset,
        season=season,
        season_type=season_type,
        game_id=game_id,
        data_dir=data_dir,
    )
    frame = load_cached_dataset(path)
    if frame is None:
        raise FileNotFoundError(f"no valid cached dataset at {path}")
    if dataset == "possessions":
        frame = validate_possessions(frame)
    frame.attrs["cache_hit"] = True
    frame.attrs["path"] = str(path)
    return frame


def _validate_arguments(args: argparse.Namespace) -> tuple[str, str]:
    season = validate_season(args.season)
    season_type = validate_season_type(args.season_type)
    if args.limit_games is not None and args.limit_games <= 0:
        raise ValueError("--limit-games must be a positive integer")
    if args.game_id and args.dataset not in {"possessions", "all"}:
        raise ValueError("--game-id is valid only with --dataset possessions or all")
    if args.limit_games is not None and args.dataset not in {"possessions", "all"}:
        raise ValueError("--limit-games is valid only with --dataset possessions or all")
    if args.game_id and args.limit_games is not None:
        raise ValueError("use either --game-id or --limit-games, not both")
    return season, season_type


def run(args: argparse.Namespace) -> list[dict[str, object]]:
    season, season_type = _validate_arguments(args)
    request_config = RequestConfig(
        timeout=args.timeout,
        max_retries=args.max_retries,
        backoff_factor=args.backoff_factor,
        min_interval=args.pace,
    )
    if args.dataset == "processed":
        if args.validate_only:
            outputs: dict[str, pd.DataFrame] = {}
            for name in ("player-stats", "player-team-stats", "normalized-game-logs"):
                path = dataset_path(
                    args.data_dir,
                    "processed",
                    name,
                    season=season,
                    season_type=season_type,
                    extension="parquet",
                )
                frame = load_cached_dataset(path)
                if frame is None:
                    raise FileNotFoundError(f"no valid cached processed dataset at {path}")
                frame.attrs.update({"cache_hit": True, "path": str(path)})
                outputs[name] = frame
            return [_summary(name, frame) for name, frame in outputs.items()]
        raw = _load_core_caches(
            season=season,
            season_type=season_type,
            data_dir=args.data_dir,
        )
        outputs = _materialize_processed_player_data(
            raw["traditional"],
            raw["advanced"],
            raw["game-logs"],
            season=season,
            season_type=season_type,
            data_dir=args.data_dir,
        )
        return [_summary(name, frame) for name, frame in outputs.items()]

    selected: Sequence[str]
    if args.dataset == "all":
        selected = (*CORE_DATASETS, "possessions")
    else:
        selected = (args.dataset,)

    summaries: list[dict[str, object]] = []
    collected: dict[str, pd.DataFrame] = {}
    for dataset in selected:
        if args.validate_only:
            frame = _validate_cached(
                dataset,
                season=season,
                season_type=season_type,
                game_id=args.game_id if dataset == "possessions" else None,
                data_dir=args.data_dir,
            )
        else:
            frame = _collect_one(
                dataset,
                season=season,
                season_type=season_type,
                game_id=args.game_id if dataset == "possessions" else None,
                limit_games=args.limit_games if dataset == "possessions" else None,
                data_dir=args.data_dir,
                refresh=args.refresh,
                request_config=request_config,
            )
        collected[dataset] = frame
        summaries.append(_summary(dataset, frame))

    if args.dataset == "all":
        if args.validate_only:
            for name in ("player-stats", "player-team-stats", "normalized-game-logs"):
                processed_path = dataset_path(
                    args.data_dir,
                    "processed",
                    name,
                    season=season,
                    season_type=season_type,
                    extension="parquet",
                )
                processed = load_cached_dataset(processed_path)
                if processed is None:
                    raise FileNotFoundError(
                        f"no valid cached processed dataset at {processed_path}"
                    )
                processed.attrs.update({"cache_hit": True, "path": str(processed_path)})
                summaries.append(_summary(name, processed))
        else:
            outputs = _materialize_processed_player_data(
                collected["traditional"],
                collected["advanced"],
                collected["game-logs"],
                season=season,
                season_type=season_type,
                data_dir=args.data_dir,
            )
            summaries.extend(_summary(name, frame) for name, frame in outputs.items())
    return summaries


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logger = configure_logging(args.log_level)
    try:
        summaries = run(args)
    except Exception as error:
        logger.error("pipeline failed: %s", error)
        if logger.isEnabledFor(logging.DEBUG):
            logger.exception("pipeline traceback")
        return 1
    print(json.dumps(summaries, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
