"""Collect NBA player directories, player statistics, and tracking data.

Raw collectors preserve provider column names. Canonical snake_case
conversion belongs in :mod:`preprocessing`.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from nba_api.stats.endpoints.leaguedashplayerstats import LeagueDashPlayerStats
from nba_api.stats.endpoints.leaguedashptstats import LeagueDashPtStats
from nba_api.stats.endpoints.leaguehustlestatsplayer import LeagueHustleStatsPlayer
from nba_api.stats.endpoints.playergamelogs import PlayerGameLogs
from nba_api.stats.static import players as nba_players
from nba_api.stats.static import teams as nba_teams

from utils import (
    RequestConfig,
    build_metadata,
    dataset_path,
    load_cached_dataset,
    request_with_retry,
    save_dataset,
)


DEFAULT_DATA_DIR = Path("data")
SUPPORTED_SEASON_TYPES = ("Regular Season", "Playoffs")


class AmbiguousPlayerError(LookupError):
    """Raised when one exact normalized name identifies multiple players."""


class DatasetSchemaError(ValueError):
    """Raised when a provider response omits required columns."""


EndpointFactory = Callable[..., Any]


_TRADITIONAL_REQUIRED = (
    "PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "TEAM_ABBREVIATION", "AGE",
    "GP", "W", "L", "MIN", "FGM", "FGA", "FG_PCT", "FG3M", "FG3A",
    "FG3_PCT", "FTM", "FTA", "FT_PCT", "OREB", "DREB", "REB", "AST",
    "TOV", "STL", "BLK", "PF", "PTS", "PLUS_MINUS",
)

_ADVANCED_REQUIRED = (
    "PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "TEAM_ABBREVIATION", "AGE",
    "GP", "MIN", "OFF_RATING", "DEF_RATING", "NET_RATING", "AST_PCT",
    "AST_TO", "AST_RATIO", "OREB_PCT", "DREB_PCT", "REB_PCT",
    "TM_TOV_PCT", "EFG_PCT", "TS_PCT", "USG_PCT", "PACE", "POSS", "PIE",
)

_GAME_LOG_REQUIRED = (
    "SEASON_YEAR", "PLAYER_ID", "PLAYER_NAME", "TEAM_ID",
    "TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE", "MATCHUP", "MIN", "FGM",
    "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "REB", "AST",
    "TOV", "STL", "BLK", "PF", "PTS", "PLUS_MINUS",
)

# Provider measure names deliberately retain their documented case.
_TRACKING_SPECS: dict[str, dict[str, Any]] = {
    "catch-shoot": {
        "measure": "CatchShoot",
        "required": ("PLAYER_ID", "TEAM_ID", "GP", "CATCH_SHOOT_FGA"),
        "signals": ("CATCH_SHOOT_FGA",),
    },
    "pull-up": {
        "measure": "PullUpShot",
        "required": ("PLAYER_ID", "TEAM_ID", "GP", "PULL_UP_FGA"),
        "signals": ("PULL_UP_FGA",),
    },
    "drives": {
        "measure": "Drives",
        "required": ("PLAYER_ID", "TEAM_ID", "GP", "DRIVES"),
        "signals": ("DRIVES",),
    },
    "passing": {
        "measure": "Passing",
        "required": ("PLAYER_ID", "TEAM_ID", "GP", "PASSES_MADE"),
        "signals": ("PASSES_MADE", "POTENTIAL_AST"),
    },
    "defense": {
        "measure": "Defense",
        "required": ("PLAYER_ID", "TEAM_ID", "GP", "DEF_RIM_FGA"),
        "signals": ("DEF_RIM_FGA",),
    },
    "rebounding": {
        "measure": "Rebounding",
        "required": ("PLAYER_ID", "TEAM_ID", "GP", "REB_CHANCES"),
        "signals": ("REB_CHANCES",),
    },
    "speed-distance": {
        "measure": "SpeedDistance",
        "required": ("PLAYER_ID", "TEAM_ID", "GP", "DIST_MILES"),
        "signals": ("DIST_MILES",),
    },
    "hustle": {
        "measure": None,
        "required": (
            "PLAYER_ID", "TEAM_ID", "G", "CONTESTED_SHOTS", "DEFLECTIONS",
            "SCREEN_ASSISTS",
        ),
        "signals": ("G", "CONTESTED_SHOTS", "DEFLECTIONS"),
    },
}

TRACKING_DATASET_NAMES = tuple(_TRACKING_SPECS)
_TRACKING_ALIASES = {
    "catchshoot": "catch-shoot",
    "catch-and-shoot": "catch-shoot",
    "pullup": "pull-up",
    "pull-up-shooting": "pull-up",
    "speeddistance": "speed-distance",
    "speed": "speed-distance",
}


def get_all_players() -> pd.DataFrame:
    """Return the packaged historical NBA player directory."""

    frame = pd.DataFrame.from_records(nba_players.get_players()).rename(
        columns={"id": "player_id"}
    )
    columns = [
        "player_id", "full_name", "first_name", "last_name", "is_active",
    ]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    frame = frame.loc[:, columns].copy()
    frame["player_id"] = pd.to_numeric(frame["player_id"], errors="coerce").astype(
        "Int64"
    )
    frame["is_active"] = frame["is_active"].astype("boolean")
    return frame


def get_active_players() -> pd.DataFrame:
    """Return players marked active in the installed nba_api snapshot."""

    players = get_all_players()
    return players.loc[players["is_active"].fillna(False)].reset_index(drop=True)


def get_teams() -> pd.DataFrame:
    """Return the packaged current NBA team directory."""

    frame = pd.DataFrame.from_records(nba_teams.get_teams()).rename(
        columns={"id": "team_id"}
    )
    columns = [
        "team_id", "full_name", "abbreviation", "nickname", "city", "state",
        "year_founded",
    ]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    frame = frame.loc[:, columns].copy()
    frame["team_id"] = pd.to_numeric(frame["team_id"], errors="coerce").astype(
        "Int64"
    )
    frame["year_founded"] = pd.to_numeric(
        frame["year_founded"], errors="coerce"
    ).astype("Int64")
    return frame


def find_player_id(name: str, *, active_only: bool = False) -> int:
    """Resolve one exact case-insensitive, whitespace-normalized player name."""

    normalized = _normalize_person_name(name)
    directory = get_active_players() if active_only else get_all_players()
    matches = directory.loc[
        directory["full_name"].map(_normalize_person_name) == normalized
    ]
    if matches.empty:
        scope = "active " if active_only else ""
        raise LookupError(f"No {scope}NBA player exactly matches {name!r}")
    player_ids = matches["player_id"].dropna().astype(int).unique().tolist()
    if len(player_ids) != 1:
        raise AmbiguousPlayerError(
            f"Player name {name!r} is ambiguous across IDs {player_ids}"
        )
    return player_ids[0]


def collect_traditional_stats(
    season: str,
    season_type: str = "Regular Season",
    *,
    refresh: bool = False,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    request_config: RequestConfig | None = None,
    endpoint_factory: EndpointFactory | None = None,
) -> pd.DataFrame:
    """Collect and cache provider-faithful traditional season totals."""

    _validate_scope(season, season_type)
    parameters = {
        "season": season,
        "season_type_all_star": season_type,
        "measure_type_detailed_defense": "Base",
        "per_mode_detailed": "Totals",
    }
    return _collect_endpoint_dataset(
        dataset="traditional",
        source="nba_stats.LeagueDashPlayerStats.Base",
        season=season,
        season_type=season_type,
        required_columns=_TRADITIONAL_REQUIRED,
        endpoint_factory=endpoint_factory or LeagueDashPlayerStats,
        endpoint_parameters=parameters,
        refresh=refresh,
        data_dir=data_dir,
        request_config=request_config,
    )


def collect_advanced_stats(
    season: str,
    season_type: str = "Regular Season",
    *,
    refresh: bool = False,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    request_config: RequestConfig | None = None,
    endpoint_factory: EndpointFactory | None = None,
) -> pd.DataFrame:
    """Collect and cache provider-faithful advanced season totals."""

    _validate_scope(season, season_type)
    parameters = {
        "season": season,
        "season_type_all_star": season_type,
        "measure_type_detailed_defense": "Advanced",
        "per_mode_detailed": "Totals",
    }
    return _collect_endpoint_dataset(
        dataset="advanced",
        source="nba_stats.LeagueDashPlayerStats.Advanced",
        season=season,
        season_type=season_type,
        required_columns=_ADVANCED_REQUIRED,
        endpoint_factory=endpoint_factory or LeagueDashPlayerStats,
        endpoint_parameters=parameters,
        refresh=refresh,
        data_dir=data_dir,
        request_config=request_config,
    )


def collect_player_game_logs(
    season: str,
    season_type: str = "Regular Season",
    *,
    refresh: bool = False,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    request_config: RequestConfig | None = None,
    endpoint_factory: EndpointFactory | None = None,
) -> pd.DataFrame:
    """Collect and cache one provider-faithful row per player-game."""

    _validate_scope(season, season_type)
    parameters = {
        "season_nullable": season,
        "season_type_nullable": season_type,
        "per_mode_simple_nullable": "Totals",
        "league_id_nullable": "00",
    }
    return _collect_endpoint_dataset(
        dataset="game-logs",
        source="nba_stats.PlayerGameLogs",
        season=season,
        season_type=season_type,
        required_columns=_GAME_LOG_REQUIRED,
        endpoint_factory=endpoint_factory or PlayerGameLogs,
        endpoint_parameters=parameters,
        refresh=refresh,
        data_dir=data_dir,
        request_config=request_config,
        transform=_normalize_game_ids,
    )


def collect_tracking_stats(
    season: str,
    dataset: str,
    season_type: str = "Regular Season",
    *,
    refresh: bool = False,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    request_config: RequestConfig | None = None,
    endpoint_factory: EndpointFactory | None = None,
) -> pd.DataFrame:
    """Collect a supported supplementary tracking or hustle dataset."""

    _validate_scope(season, season_type)
    dataset_name = _normalize_tracking_dataset(dataset)
    spec = _TRACKING_SPECS[dataset_name]
    if dataset_name == "hustle":
        parameters = {
            "season": season,
            "season_type_all_star": season_type,
            "per_mode_time": "Totals",
            "league_id_nullable": "00",
        }
        factory = endpoint_factory or LeagueHustleStatsPlayer
        source = "nba_stats.LeagueHustleStatsPlayer"
    else:
        parameters = {
            "season": season,
            "season_type_all_star": season_type,
            "player_or_team": "Player",
            "pt_measure_type": spec["measure"],
            "per_mode_simple": "Totals",
            "league_id_nullable": "00",
        }
        factory = endpoint_factory or LeagueDashPtStats
        source = f"nba_stats.LeagueDashPtStats.{spec['measure']}"

    def metadata_extras(frame: pd.DataFrame) -> Mapping[str, Any]:
        status, reason = _tracking_coverage(
            frame, dataset_name, season, spec["signals"]
        )
        return {"coverage_status": status, "coverage_note": reason}

    return _collect_endpoint_dataset(
        dataset=dataset_name,
        source=source,
        season=season,
        season_type=season_type,
        required_columns=spec["required"],
        endpoint_factory=factory,
        endpoint_parameters=parameters,
        refresh=refresh,
        data_dir=data_dir,
        request_config=request_config,
        metadata_extras=metadata_extras,
    )


def _collect_endpoint_dataset(
    *,
    dataset: str,
    source: str,
    season: str,
    season_type: str,
    required_columns: Sequence[str],
    endpoint_factory: EndpointFactory,
    endpoint_parameters: Mapping[str, Any],
    refresh: bool,
    data_dir: str | Path,
    request_config: RequestConfig | None,
    transform: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    metadata_extras: Callable[[pd.DataFrame], Mapping[str, Any]] | None = None,
) -> pd.DataFrame:
    """Load a valid cache or fetch, validate, and atomically persist a table."""

    path = dataset_path(
        data_dir,
        "raw",
        dataset,
        season=season,
        season_type=season_type,
        extension="parquet",
    )
    if not refresh:
        cached = _try_load_cache(path, required_columns)
        if cached is not None:
            return cached

    config = request_config or RequestConfig()
    request_parameters = dict(endpoint_parameters)
    endpoint_kwargs = {**request_parameters, "timeout": config.timeout}

    def operation() -> pd.DataFrame:
        return _first_data_frame(endpoint_factory(**endpoint_kwargs))

    frame = request_with_retry(
        operation,
        config=config,
        operation_name=f"collect {dataset} for {season} {season_type}",
    )
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{source} returned {type(frame).__name__}, expected DataFrame")
    frame = frame.copy()
    _require_columns(frame, required_columns, source)
    if transform is not None:
        frame = transform(frame)

    metadata = build_metadata(
        dataset=dataset,
        source=source,
        frame=frame,
        season=season,
        season_type=season_type,
        complete=True,
        request=request_parameters,
        notes=[],
    )
    if metadata_extras is not None:
        metadata.update(metadata_extras(frame))
    save_dataset(frame, path, metadata=metadata)
    return frame


def _try_load_cache(
    path: str | Path, required_columns: Sequence[str]
) -> pd.DataFrame | None:
    try:
        cached = load_cached_dataset(path, required_columns=required_columns)
    except (FileNotFoundError, OSError, ValueError):
        return None
    if cached is None:
        return None
    if not isinstance(cached, pd.DataFrame):
        raise TypeError("load_cached_dataset must return a DataFrame or None")
    return cached


def _first_data_frame(endpoint: Any) -> pd.DataFrame:
    if isinstance(endpoint, pd.DataFrame):
        return endpoint
    if not hasattr(endpoint, "get_data_frames"):
        raise TypeError("Endpoint object must provide get_data_frames()")
    frames = endpoint.get_data_frames()
    if isinstance(frames, pd.DataFrame):
        return frames
    if not frames:
        raise DatasetSchemaError("Endpoint returned no result tables")
    if not isinstance(frames[0], pd.DataFrame):
        raise TypeError("The first endpoint result table is not a DataFrame")
    return frames[0]


def _require_columns(
    frame: pd.DataFrame, required_columns: Sequence[str], source: str
) -> None:
    missing = sorted(set(required_columns).difference(frame.columns))
    if missing:
        raise DatasetSchemaError(
            f"{source} response is missing required columns: {', '.join(missing)}"
        )


def _normalize_game_ids(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()

    def normalize(value: Any) -> Any:
        if pd.isna(value):
            return pd.NA
        if isinstance(value, int):
            return str(value).zfill(10)
        if isinstance(value, float) and value.is_integer():
            return str(int(value)).zfill(10)
        text = str(value).strip()
        if text.endswith(".0") and text[:-2].isdigit():
            text = text[:-2]
        return text.zfill(10) if text.isdigit() else text

    result["GAME_ID"] = result["GAME_ID"].map(normalize).astype("string")
    return result


def _tracking_coverage(
    frame: pd.DataFrame,
    dataset: str,
    season: str,
    signal_columns: Sequence[str],
) -> tuple[str, str]:
    if frame.empty:
        return "unavailable", "Endpoint returned no rows."
    if dataset == "hustle":
        start_year = int(season[:4])
        if start_year < 2015:
            return "unavailable", "Hustle coverage predates this season."
        games = pd.to_numeric(frame["G"], errors="coerce")
        if start_year == 2015 or (games.notna().any() and games.max() <= 2):
            return "partial", "2015-16 hustle data contains only a small sample."
    for column in signal_columns:
        if column not in frame:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.notna().any() and values.fillna(0).abs().sum() > 0:
            return "available", f"Observed a nonzero {column} value."
    return "unavailable", "All measure-specific signals are zero or null."


def _normalize_tracking_dataset(dataset: str) -> str:
    if not isinstance(dataset, str) or not dataset.strip():
        raise ValueError("dataset must be a non-empty string")
    normalized = re.sub(r"[-_\s]+", "-", dataset.strip().casefold())
    normalized = _TRACKING_ALIASES.get(normalized, normalized)
    if normalized not in _TRACKING_SPECS:
        choices = ", ".join(TRACKING_DATASET_NAMES)
        raise ValueError(f"Unsupported tracking dataset {dataset!r}; choose: {choices}")
    return normalized


def _validate_scope(season: str, season_type: str) -> None:
    if not isinstance(season, str) or re.fullmatch(r"\d{4}-\d{2}", season) is None:
        raise ValueError("season must use NBA format YYYY-YY, for example 2024-25")
    start_year = int(season[:4])
    expected = f"{(start_year + 1) % 100:02d}"
    if season[-2:] != expected:
        raise ValueError(f"season {season!r} must end in {expected!r}")
    if season_type not in SUPPORTED_SEASON_TYPES:
        choices = ", ".join(SUPPORTED_SEASON_TYPES)
        raise ValueError(f"season_type must be one of: {choices}")


def _normalize_person_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string")
    return " ".join(name.split()).casefold()
