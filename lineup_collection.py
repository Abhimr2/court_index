"""NBA lineup and possession collection for CourtIndex Phase 1.

The recent NBA live feed is preferred because it exposes a possession team and
separate substitution-in/substitution-out rows.  Stats PlayByPlayV3 remains a
collection fallback, but V3-only games are explicitly marked unsupported when
the missing fields make reconstruction ambiguous.  Missing lineups are never
invented.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import inspect
import logging
import math
from pathlib import Path
import re
from typing import Any

import pandas as pd

from utils import (
    RequestConfig,
    build_metadata,
    dataset_path,
    load_cached_dataset,
    request_with_retry,
    save_dataset,
    write_metadata,
)


LOGGER = logging.getLogger(__name__)
DEFAULT_DATA_DIR = Path("data")
SEASON_TYPES = {"Regular Season", "Playoffs"}
SEASON_RE = re.compile(r"^(\d{4})-(\d{2})$")
GAME_ID_RE = re.compile(r"^\d{10}$")
CLOCK_RE = re.compile(r"^PT(\d+)M(\d+(?:\.\d+)?)S$")

RAPM_COLUMNS = [
    "game_id", "game_date", "season", "season_type", "observation_id",
    "observation_type", "possession_id", "stint_id", "period",
    "offensive_team_id", "defensive_team_id",
    "off_player_1", "off_player_2", "off_player_3", "off_player_4", "off_player_5",
    "def_player_1", "def_player_2", "def_player_3", "def_player_4", "def_player_5",
    "points", "possessions", "exposure_seconds", "start_clock", "end_clock",
    "home_offense", "start_score_differential", "end_score_differential",
    "start_event_number", "end_event_number", "source", "valid", "invalid_reason",
]
PLAYER_COLUMNS = [
    *(f"off_player_{number}" for number in range(1, 6)),
    *(f"def_player_{number}" for number in range(1, 6)),
]
INTEGER_COLUMNS = [
    "period", "offensive_team_id", "defensive_team_id", *PLAYER_COLUMNS,
    "points", "start_event_number", "end_event_number",
]
FLOAT_COLUMNS = [
    "possessions", "exposure_seconds", "start_score_differential",
    "end_score_differential",
]
STRING_COLUMNS = [
    "game_id", "season", "season_type", "observation_id", "observation_type",
    "possession_id", "stint_id", "start_clock", "end_clock", "source",
    "invalid_reason",
]


def _season(value: str) -> str:
    value = str(value).strip()
    match = SEASON_RE.fullmatch(value)
    if match is None or (int(match.group(1)) + 1) % 100 != int(match.group(2)):
        raise ValueError("season must use NBA format 'YYYY-YY', for example '2024-25'")
    return value


def _season_type(value: str) -> str:
    value = str(value).strip()
    if value not in SEASON_TYPES:
        raise ValueError(f"season_type must be one of {sorted(SEASON_TYPES)}")
    return value


def _game_id(value: Any) -> str:
    if value is None or value is pd.NA or isinstance(value, bool):
        raise ValueError("game_id must be a 10-digit NBA game ID")
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError(f"invalid game_id: {value!r}")
        text = str(int(value))
    else:
        text = str(value).strip()
        if text.endswith(".0") and text[:-2].isdigit():
            text = text[:-2]
    if text.isdigit() and len(text) < 10:
        text = text.zfill(10)
    if GAME_ID_RE.fullmatch(text) is None:
        raise ValueError(f"game_id must contain exactly 10 digits: {value!r}")
    return text


def _missing(value: Any) -> bool:
    if value is None or value is pd.NA:
        return True
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(result) if isinstance(result, bool) else False


def _int(value: Any) -> int | None:
    if _missing(value) or value == "":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError, OverflowError):
        return None


def _truthy(value: Any) -> bool:
    if _missing(value):
        return False
    if isinstance(value, str):
        return value.strip().casefold() in {"1", "true", "yes", "starter"}
    return bool(value)


def _column(frame: pd.DataFrame, *names: str) -> str | None:
    columns = {str(column).casefold(): str(column) for column in frame.columns}
    return next((columns[name.casefold()] for name in names if name.casefold() in columns), None)


def _value(row: Mapping[str, Any], *names: str) -> Any:
    values = {str(key).casefold(): value for key, value in row.items()}
    return next((values[name.casefold()] for name in names if name.casefold() in values), None)


def _clock_seconds(value: Any) -> float | None:
    if _missing(value):
        return None
    text = str(value).strip()
    match = CLOCK_RE.fullmatch(text)
    if match:
        return int(match.group(1)) * 60 + float(match.group(2))
    pieces = text.split(":")
    if len(pieces) == 2:
        try:
            return int(pieces[0]) * 60 + float(pieces[1])
        except ValueError:
            return None
    return None


def _minutes_seconds(value: Any) -> float:
    if _missing(value) or value == "":
        return 0.0
    if isinstance(value, (int, float)):
        return max(float(value) * 60.0, 0.0)
    seconds = _clock_seconds(value)
    if seconds is not None:
        return seconds
    try:
        return max(float(value) * 60.0, 0.0)
    except ValueError:
        return 0.0


def _action(value: Any) -> str:
    return "" if _missing(value) else re.sub(r"[^a-z0-9]+", "", str(value).casefold())


def _safe_error(error: BaseException) -> str:
    message = " ".join(str(error).split())
    return f"{type(error).__name__}: {message[:300]}" if message else type(error).__name__


def _invoke(fetcher: Callable[..., Any], **kwargs: Any) -> Any:
    """Call an injected fetcher with the subset of keywords it declares."""
    try:
        signature = inspect.signature(fetcher)
    except (TypeError, ValueError):
        return fetcher(**kwargs)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()):
        return fetcher(**kwargs)
    positional: list[Any] = []
    named: dict[str, Any] = {}
    for name, parameter in signature.parameters.items():
        if name not in kwargs:
            continue
        if parameter.kind == inspect.Parameter.POSITIONAL_ONLY:
            positional.append(kwargs[name])
        else:
            named[name] = kwargs[name]
    return fetcher(*positional, **named)


def _frame(value: Any) -> pd.DataFrame:
    if isinstance(value, pd.DataFrame):
        return value.copy(deep=True)
    if hasattr(value, "get_data_frame"):
        return value.get_data_frame().copy(deep=True)
    if value is None:
        return pd.DataFrame()
    if isinstance(value, Mapping):
        return pd.DataFrame([dict(value)])
    return pd.DataFrame(value)


def _meta(
    dataset: str,
    source: str,
    frame: pd.DataFrame,
    season: str | None,
    season_type: str | None,
    request: Mapping[str, Any],
    *,
    complete: bool = True,
    notes: Sequence[str] | None = None,
) -> dict[str, Any]:
    return build_metadata(
        dataset=dataset,
        source=source,
        frame=frame,
        season=season,
        season_type=season_type,
        complete=complete,
        request=dict(request),
        notes=list(notes or []),
    )


def _finalize(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy(deep=True)
    for column in RAPM_COLUMNS:
        if column not in result:
            result[column] = pd.NA
    result = result[RAPM_COLUMNS]
    for column in STRING_COLUMNS:
        result[column] = result[column].astype("string")
    for column in INTEGER_COLUMNS:
        result[column] = pd.to_numeric(result[column], errors="coerce").astype("Int64")
    for column in FLOAT_COLUMNS:
        result[column] = pd.to_numeric(result[column], errors="coerce").astype("Float64")
    result["game_date"] = pd.to_datetime(result["game_date"], errors="coerce")
    result["home_offense"] = result["home_offense"].astype("boolean")
    result["valid"] = result["valid"].astype("boolean")
    return result


def _source(frame: pd.DataFrame) -> str:
    if frame.attrs.get("source"):
        return str(frame.attrs["source"])
    if _column(frame, "possession") and _column(frame, "orderNumber", "order_number"):
        return "nba_live_play_by_play"
    return "nba_stats_play_by_play_v3"


def _dedupe_games(raw: pd.DataFrame) -> pd.DataFrame:
    game_col = _column(raw, "GAME_ID", "game_id", "gameId")
    if game_col is None:
        raise ValueError("LeagueGameFinder response is missing GAME_ID")
    date_col = _column(raw, "GAME_DATE", "game_date", "gameDate")
    team_col = _column(raw, "TEAM_ID", "team_id", "teamId")
    matchup_col = _column(raw, "MATCHUP", "matchup")
    work = raw.copy(deep=True)
    work["_game_id"] = work[game_col].map(_game_id)
    rows: list[dict[str, Any]] = []
    for game_id, group in work.groupby("_game_id", sort=False):
        game_date = pd.NaT
        if date_col:
            dates = pd.to_datetime(group[date_col], errors="coerce").dropna()
            game_date = dates.iloc[0] if not dates.empty else pd.NaT
        home: int | None = None
        away: int | None = None
        if team_col and matchup_col:
            for _, row in group.iterrows():
                if " vs. " in str(row[matchup_col]):
                    home = _int(row[team_col])
                elif " @ " in str(row[matchup_col]):
                    away = _int(row[team_col])
        teams = sorted({_int(value) for value in group[team_col]}) if team_col else []
        teams = [team for team in teams if team and team > 0]
        if len(teams) == 2:
            home = home or next((team for team in teams if team != away), None)
            away = away or next((team for team in teams if team != home), None)
        rows.append({
            "game_id": game_id, "game_date": game_date,
            "home_team_id": home, "away_team_id": away,
        })
    result = pd.DataFrame(rows, columns=["game_id", "game_date", "home_team_id", "away_team_id"])
    result["game_id"] = result["game_id"].astype("string")
    result["game_date"] = pd.to_datetime(result["game_date"], errors="coerce")
    for column in ["home_team_id", "away_team_id"]:
        result[column] = pd.to_numeric(result[column], errors="coerce").astype("Int64")
    return result.sort_values(["game_date", "game_id"], na_position="last").reset_index(drop=True)


def collect_game_ids(
    season: str,
    season_type: str = "Regular Season",
    *,
    refresh: bool = False,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    request_config: RequestConfig | None = None,
    fetcher: Callable[..., Any] | None = None,
) -> pd.DataFrame:
    """Collect one deduplicated row per completed game."""
    season, season_type = _season(season), _season_type(season_type)
    config = request_config or RequestConfig()
    path = dataset_path(data_dir, "processed", "game_ids", season=season,
                        season_type=season_type, extension="parquet")
    if not refresh:
        cached = load_cached_dataset(
            path, required_columns=["game_id", "game_date", "home_team_id", "away_team_id"]
        )
        if cached is not None:
            return cached

    def operation() -> pd.DataFrame:
        if fetcher:
            return _frame(_invoke(fetcher, season=season, season_type=season_type,
                                  timeout=config.timeout))
        from nba_api.stats.endpoints import leaguegamefinder
        endpoint = leaguegamefinder.LeagueGameFinder(
            player_or_team_abbreviation="T", league_id_nullable="00",
            season_nullable=season, season_type_nullable=season_type,
            timeout=config.timeout,
        )
        return endpoint.league_game_finder_results.get_data_frame()

    raw = _frame(request_with_retry(operation, config=config,
                                    operation_name=f"LeagueGameFinder {season} {season_type}"))
    raw_path = dataset_path(data_dir, "raw", "league_game_finder", season=season,
                            season_type=season_type, extension="parquet")
    save_dataset(raw, raw_path, metadata=_meta(
        "league_game_finder", "nba_stats_league_game_finder", raw, season,
        season_type, {"season": season, "season_type": season_type}
    ))
    result = _dedupe_games(raw)
    save_dataset(result, path, metadata=_meta(
        "game_ids", "nba_stats_league_game_finder", result, season, season_type,
        {"season": season, "season_type": season_type},
        notes=["Endpoint team rows were reduced to one row per game."],
    ))
    return result


def _live_pbp(payload: Any) -> pd.DataFrame:
    if isinstance(payload, pd.DataFrame):
        return payload.copy(deep=True)
    if hasattr(payload, "get_dict"):
        payload = payload.get_dict()
    if isinstance(payload, Mapping):
        game = payload.get("game", payload)
        if isinstance(game, Mapping) and "actions" in game:
            return _frame(game["actions"])
    return _frame(payload)


def _stats_pbp(payload: Any) -> pd.DataFrame:
    if isinstance(payload, pd.DataFrame):
        return payload.copy(deep=True)
    dataset = getattr(payload, "play_by_play", None)
    if dataset is not None:
        return _frame(dataset)
    if isinstance(payload, Mapping):
        return _frame(payload.get("PlayByPlay", payload.get("play_by_play", [])))
    return _frame(payload)


def collect_play_by_play(
    game_id: str,
    *,
    season: str,
    season_type: str = "Regular Season",
    refresh: bool = False,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    request_config: RequestConfig | None = None,
    fetcher: Callable[..., Any] | None = None,
    prefer_live: bool = True,
) -> pd.DataFrame:
    """Collect raw live PBP, falling back to Stats PlayByPlayV3."""
    game_id = _game_id(game_id)
    season = _season(season)
    season_type = _season_type(season_type)
    config = request_config or RequestConfig()
    path = dataset_path(data_dir, "raw", "play_by_play", season=season,
                        season_type=season_type, game_id=game_id, extension="parquet")
    if not refresh:
        cached = load_cached_dataset(path, required_columns=["period", "clock", "actionType"])
        if cached is not None:
            cached.attrs["source"] = _source(cached)
            return cached

    live_error: BaseException | None = None
    if prefer_live:
        try:
            def get_live() -> pd.DataFrame:
                if fetcher:
                    payload = _invoke(fetcher, game_id=game_id, source="live",
                                      timeout=config.timeout)
                else:
                    from nba_api.live.nba.endpoints import playbyplay
                    payload = playbyplay.PlayByPlay(game_id, timeout=config.timeout)
                return _live_pbp(payload)
            result = _frame(request_with_retry(
                get_live, config=config, operation_name=f"live play-by-play {game_id}"
            ))
            if result.empty or not {"period", "clock", "actionType", "possession"}.issubset(result.columns):
                raise ValueError("live play-by-play is empty or missing required fields")
            result.attrs["source"] = "nba_live_play_by_play"
            save_dataset(result, path, metadata=_meta(
                "play_by_play", "nba_live_play_by_play", result, season, season_type,
                {"game_id": game_id, "prefer_live": prefer_live}
            ))
            return result
        except Exception as error:  # historical live files are commonly absent
            live_error = error
            LOGGER.info("Live PBP unavailable for %s: %s", game_id, _safe_error(error))

    def get_stats() -> pd.DataFrame:
        if fetcher:
            payload = _invoke(fetcher, game_id=game_id, source="stats_v3",
                              timeout=config.timeout)
        else:
            from nba_api.stats.endpoints import playbyplayv3
            payload = playbyplayv3.PlayByPlayV3(game_id, timeout=config.timeout)
        return _stats_pbp(payload)
    result = _frame(request_with_retry(
        get_stats, config=config, operation_name=f"Stats PlayByPlayV3 {game_id}"
    ))
    if result.empty or not {"period", "clock", "actionType"}.issubset(result.columns):
        raise ValueError("PlayByPlayV3 is empty or missing required fields")
    result.attrs["source"] = "nba_stats_play_by_play_v3"
    notes = [f"Live fallback: {_safe_error(live_error)}"] if live_error else []
    save_dataset(result, path, metadata=_meta(
        "play_by_play", "nba_stats_play_by_play_v3", result, season, season_type,
        {"game_id": game_id, "prefer_live": prefer_live}, notes=notes
    ))
    return result


def _live_box(payload: Any, game_id: str) -> pd.DataFrame:
    if isinstance(payload, pd.DataFrame):
        return payload.copy(deep=True)
    if hasattr(payload, "get_dict"):
        payload = payload.get_dict()
    if not isinstance(payload, Mapping):
        return _frame(payload)
    game = payload.get("game", payload)
    if not isinstance(game, Mapping):
        return _frame(payload)
    home, away = game.get("homeTeam", {}), game.get("awayTeam", {})
    home_id, away_id = _int(home.get("teamId")), _int(away.get("teamId"))
    game_date = game.get("gameTimeLocal") or game.get("gameTimeUTC") or game.get("gameEt")
    rows: list[dict[str, Any]] = []
    for is_home, team in ((True, home), (False, away)):
        for player in team.get("players", []) or []:
            row = {key: value for key, value in player.items() if key != "statistics"}
            if isinstance(player.get("statistics"), Mapping):
                row.update(player["statistics"])
            row.update({
                "gameId": game_id, "teamId": _int(team.get("teamId")),
                "homeTeamId": home_id, "awayTeamId": away_id,
                "teamScore": _int(team.get("score")), "isHome": is_home,
                "gameDate": game_date,
            })
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame.attrs.update({
        "home_team_id": home_id, "away_team_id": away_id,
        "official_scores": {
            team: score for team, score in ((home_id, _int(home.get("score"))),
                                            (away_id, _int(away.get("score"))))
            if team is not None and score is not None
        },
    })
    return frame


def _stats_box(payload: Any, game_id: str) -> pd.DataFrame:
    if isinstance(payload, pd.DataFrame):
        return payload.copy(deep=True)
    if isinstance(payload, tuple):
        players = _frame(payload[0])
        teams = _frame(payload[1]) if len(payload) > 1 else pd.DataFrame()
    elif isinstance(payload, Mapping):
        players = _frame(payload.get("PlayerStats", payload.get("player_stats", [])))
        teams = _frame(payload.get("TeamStats", payload.get("team_stats", [])))
    else:
        players = _frame(getattr(payload, "player_stats", None))
        teams = _frame(getattr(payload, "team_stats", None))
    if players.empty:
        return players
    if _column(players, "gameId", "GAME_ID") is None:
        players["gameId"] = game_id
    player_team = _column(players, "teamId", "TEAM_ID")
    stats_team = _column(teams, "teamId", "TEAM_ID")
    stats_points = _column(teams, "points", "PTS")
    if player_team and stats_team and stats_points:
        scores = {_int(team): _int(points) for team, points in
                  zip(teams[stats_team], teams[stats_points], strict=False) if _int(team)}
        players["teamScore"] = players[player_team].map(lambda team: scores.get(_int(team)))
        players.attrs["official_scores"] = scores
    home_col = _column(players, "homeTeamId", "HOME_TEAM_ID")
    away_col = _column(players, "awayTeamId", "AWAY_TEAM_ID")
    if home_col and players[home_col].notna().any():
        players.attrs["home_team_id"] = _int(players.loc[players[home_col].notna(), home_col].iloc[0])
    if away_col and players[away_col].notna().any():
        players.attrs["away_team_id"] = _int(players.loc[players[away_col].notna(), away_col].iloc[0])
    return players


def collect_box_score(
    game_id: str,
    *,
    season: str,
    season_type: str = "Regular Season",
    refresh: bool = False,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    request_config: RequestConfig | None = None,
    fetcher: Callable[..., Any] | None = None,
    prefer_live: bool = True,
) -> pd.DataFrame:
    """Collect player box data and attach official team score context."""
    game_id = _game_id(game_id)
    season = _season(season)
    season_type = _season_type(season_type)
    config = request_config or RequestConfig()
    path = dataset_path(data_dir, "raw", "box_score", season=season,
                        season_type=season_type, game_id=game_id, extension="parquet")
    if not refresh:
        cached = load_cached_dataset(path, required_columns=["teamId", "personId"])
        if cached is not None:
            cached.attrs["source"] = "nba_live_box_score" if "starter" in cached else "nba_stats_box_score_v3"
            return cached
    live_error: BaseException | None = None
    if prefer_live:
        try:
            def get_live() -> pd.DataFrame:
                if fetcher:
                    payload = _invoke(fetcher, game_id=game_id, source="live",
                                      timeout=config.timeout)
                else:
                    from nba_api.live.nba.endpoints import boxscore
                    payload = boxscore.BoxScore(game_id, timeout=config.timeout)
                return _live_box(payload, game_id)
            result = _frame(request_with_retry(
                get_live, config=config, operation_name=f"live box score {game_id}"
            ))
            if result.empty or not _column(result, "teamId") or not _column(result, "personId"):
                raise ValueError("live box score is empty or missing team/player IDs")
            result.attrs["source"] = "nba_live_box_score"
            save_dataset(result, path, metadata=_meta(
                "box_score", "nba_live_box_score", result, season, season_type,
                {"game_id": game_id, "prefer_live": prefer_live}
            ))
            return result
        except Exception as error:
            live_error = error
            LOGGER.info("Live box unavailable for %s: %s", game_id, _safe_error(error))

    def get_stats() -> pd.DataFrame:
        if fetcher:
            payload = _invoke(fetcher, game_id=game_id, source="stats_v3",
                              timeout=config.timeout)
        else:
            from nba_api.stats.endpoints import boxscoretraditionalv3
            payload = boxscoretraditionalv3.BoxScoreTraditionalV3(game_id, timeout=config.timeout)
        return _stats_box(payload, game_id)
    result = _frame(request_with_retry(
        get_stats, config=config, operation_name=f"Stats BoxScoreTraditionalV3 {game_id}"
    ))
    if result.empty or not _column(result, "teamId", "TEAM_ID") or not _column(result, "personId", "PLAYER_ID"):
        raise ValueError("BoxScoreTraditionalV3 is empty or missing team/player IDs")
    result.attrs["source"] = "nba_stats_box_score_v3"
    notes = [f"Live fallback: {_safe_error(live_error)}"] if live_error else []
    save_dataset(result, path, metadata=_meta(
        "box_score", "nba_stats_box_score_v3", result, season, season_type,
        {"game_id": game_id, "prefer_live": prefer_live}, notes=notes
    ))
    return result


def _normalize_period_starters(value: Any) -> dict[int, dict[int, set[int]]]:
    normalized: dict[int, dict[int, set[int]]] = {}
    if isinstance(value, pd.DataFrame):
        period_column = _column(value, "period")
        team_column = _column(value, "team_id", "teamId", "TEAM_ID")
        player_column = _column(value, "player_id", "personId", "PLAYER_ID")
        if period_column and team_column and player_column:
            for _, row in value.iterrows():
                period, team, player = (
                    _int(row[period_column]),
                    _int(row[team_column]),
                    _int(row[player_column]),
                )
                if period and team and player:
                    normalized.setdefault(period, {}).setdefault(team, set()).add(player)
        return normalized
    if not isinstance(value, Mapping):
        return normalized
    for raw_period, raw_teams in value.items():
        period = _int(raw_period)
        if period is None or period <= 0 or not isinstance(raw_teams, Mapping):
            continue
        for raw_team, raw_players in raw_teams.items():
            team = _int(raw_team)
            if team is None or team <= 0 or isinstance(raw_players, (str, bytes)):
                continue
            try:
                players = {player for item in raw_players if (player := _int(item)) and player > 0}
            except TypeError:
                continue
            normalized.setdefault(period, {})[team] = players
    return normalized


def _range_period_starters(
    game_id: str,
    play_by_play: pd.DataFrame,
    box_score: pd.DataFrame,
    *,
    season: str,
    season_type: str,
    data_dir: str | Path,
    request_config: RequestConfig,
    refresh: bool,
) -> dict[int, dict[int, set[int]]]:
    """Validate each period's opening five with short V3 range box scores."""

    path = dataset_path(
        data_dir, "raw", "period_starters", season=season,
        season_type=season_type, game_id=game_id, extension="parquet",
    )
    if not refresh:
        cached = load_cached_dataset(
            path, required_columns=["period", "team_id", "player_id"]
        )
        if cached is not None:
            return _normalize_period_starters(cached)

    context = _team_context(box_score)
    starters: dict[int, dict[int, set[int]]] = {
        1: {team: set(players) for team, players in context["starters"].items()}
    }
    records = _event_records(play_by_play)
    periods = sorted({int(event["period"]) for event in records})
    rows: list[dict[str, int]] = [
        {"period": 1, "team_id": team, "player_id": player}
        for team, players in starters[1].items()
        for player in sorted(players)
    ]
    errors: list[str] = []

    for period in periods:
        if period == 1:
            continue
        period_length = 720.0 if period <= 4 else 300.0
        meaningful = next(
            (
                event
                for event in records
                if event["period"] == period
                and event["action"] not in {"substitution", "period"}
                and event["clock_seconds"] is not None
                and event["clock_seconds"] < period_length
            ),
            None,
        )
        elapsed = period_length - float(meaningful["clock_seconds"]) if meaningful else 60.0
        range_width = max(int(math.ceil(elapsed * 10.0)) + 10, 20)
        start_range = 7200 * (period - 1) if period <= 4 else 28800 + 3000 * (period - 5)

        def operation() -> pd.DataFrame:
            from nba_api.stats.endpoints import boxscoretraditionalv3

            endpoint = boxscoretraditionalv3.BoxScoreTraditionalV3(
                game_id,
                range_type="2",
                start_range=str(start_range),
                end_range=str(start_range + range_width),
                timeout=request_config.timeout,
            )
            return endpoint.player_stats.get_data_frame()

        try:
            period_frame = request_with_retry(
                operation,
                config=request_config,
                operation_name=f"period {period} starters {game_id}",
            )
            team_column = _column(period_frame, "teamId", "TEAM_ID")
            player_column = _column(period_frame, "personId", "PLAYER_ID")
            minutes_column = _column(period_frame, "minutes", "MIN")
            if not all((team_column, player_column, minutes_column)):
                raise ValueError("range box score lacks team/player/minutes")
            period_map: dict[int, set[int]] = {}
            for team in context["teams"]:
                candidates: list[tuple[float, int]] = []
                for _, row in period_frame.iterrows():
                    if _int(row[team_column]) != team:
                        continue
                    player = _int(row[player_column])
                    if player is not None and player > 0:
                        candidates.append((_minutes_seconds(row[minutes_column]), player))
                candidates.sort(reverse=True)
                positive = [(seconds, player) for seconds, player in candidates if seconds > 0]
                if len(positive) < 5:
                    raise ValueError(f"fewer than five positive-minute starters for team {team}")
                if len(positive) > 5 and positive[4][0] <= positive[5][0]:
                    raise ValueError(f"ambiguous fifth starter for team {team}")
                selected = {player for _, player in positive[:5]}
                if len(selected) != 5:
                    raise ValueError(f"starter IDs are not unique for team {team}")
                period_map[team] = selected
            starters[period] = period_map
            rows.extend(
                {"period": period, "team_id": team, "player_id": player}
                for team, players in period_map.items()
                for player in sorted(players)
            )
        except Exception as error:
            errors.append(f"period_{period}:{_safe_error(error)}")
            LOGGER.warning("Could not validate period %d starters for %s: %s", period, game_id, error)

    frame = pd.DataFrame(rows, columns=["period", "team_id", "player_id"])
    save_dataset(
        frame,
        path,
        metadata=_meta(
            "period_starters",
            "nba_stats_box_score_traditional_v3_range",
            frame,
            season,
            season_type,
            {"game_id": game_id},
            complete=not errors,
            notes=errors,
        ),
    )
    return starters


def _team_context(box_score: pd.DataFrame) -> dict[str, Any]:
    """Extract rosters, starters, team orientation, and final scores."""

    team_column = _column(box_score, "teamId", "TEAM_ID")
    player_column = _column(box_score, "personId", "PLAYER_ID")
    if team_column is None or player_column is None:
        raise ValueError("box score is missing teamId or personId")

    teams = sorted(
        {
            team
            for team in box_score[team_column].map(_int)
            if team is not None and team > 0
        }
    )
    if len(teams) != 2:
        raise ValueError(f"box score must identify exactly two teams, found {teams}")

    rosters: dict[int, set[int]] = {team: set() for team in teams}
    for _, row in box_score.iterrows():
        team, player = _int(row[team_column]), _int(row[player_column])
        if team in rosters and player is not None and player > 0:
            rosters[team].add(player)

    home_team_id = _int(box_score.attrs.get("home_team_id"))
    away_team_id = _int(box_score.attrs.get("away_team_id"))
    home_column = _column(box_score, "homeTeamId", "HOME_TEAM_ID")
    away_column = _column(box_score, "awayTeamId", "AWAY_TEAM_ID")
    if home_team_id is None and home_column is not None:
        values = [_int(value) for value in box_score[home_column] if _int(value)]
        home_team_id = values[0] if values else None
    if away_team_id is None and away_column is not None:
        values = [_int(value) for value in box_score[away_column] if _int(value)]
        away_team_id = values[0] if values else None
    is_home_column = _column(box_score, "isHome", "IS_HOME")
    if home_team_id is None and is_home_column is not None:
        home_rows = box_score.loc[box_score[is_home_column].map(_truthy)]
        if not home_rows.empty:
            home_team_id = _int(home_rows.iloc[0][team_column])
    if home_team_id in teams and away_team_id is None:
        away_team_id = next(team for team in teams if team != home_team_id)
    if away_team_id in teams and home_team_id is None:
        home_team_id = next(team for team in teams if team != away_team_id)

    starter_column = _column(box_score, "starter", "STARTER")
    position_column = _column(box_score, "position", "START_POSITION")
    starters: dict[int, set[int]] = {team: set() for team in teams}
    for _, row in box_score.iterrows():
        team, player = _int(row[team_column]), _int(row[player_column])
        if team not in starters or player is None or player <= 0:
            continue
        is_starter = False
        if starter_column is not None:
            is_starter = _truthy(row[starter_column])
        elif position_column is not None:
            value = row[position_column]
            is_starter = not _missing(value) and bool(str(value).strip())
        if is_starter:
            starters[team].add(player)

    official_scores: dict[int, int] = {}
    attrs_scores = box_score.attrs.get("official_scores", {})
    if isinstance(attrs_scores, Mapping):
        official_scores.update(
            {
                int(team): int(score)
                for team, score in attrs_scores.items()
                if _int(team) in teams and _int(score) is not None
            }
        )
    score_column = _column(box_score, "teamScore", "TEAM_SCORE")
    if score_column is not None:
        for team, group in box_score.groupby(team_column, dropna=True):
            team_id = _int(team)
            scores = [_int(value) for value in group[score_column] if _int(value) is not None]
            if team_id in teams and scores:
                official_scores[team_id] = max(scores)

    return {
        "teams": teams,
        "rosters": rosters,
        "starters": starters,
        "home_team_id": home_team_id,
        "away_team_id": away_team_id,
        "official_scores": official_scores,
    }


def _invalid_observation(
    *,
    game_id: str,
    season: str,
    season_type: str,
    reason: str,
    game_date: Any = None,
    source: str = "unknown",
    period: int | None = None,
) -> pd.DataFrame:
    row = {
        "game_id": game_id,
        "game_date": game_date,
        "season": season,
        "season_type": season_type,
        "observation_id": f"{game_id}:invalid:1",
        "observation_type": "invalid_game",
        "possession_id": f"{game_id}:invalid",
        "stint_id": f"{game_id}:s0",
        "period": period,
        "points": 0,
        "possessions": 0.0,
        "exposure_seconds": 0.0,
        "source": source,
        "valid": False,
        "invalid_reason": reason,
    }
    return _finalize(pd.DataFrame([row]))


def _event_records(play_by_play: pd.DataFrame) -> list[dict[str, Any]]:
    period_column = _column(play_by_play, "period")
    clock_column = _column(play_by_play, "clock")
    event_column = _column(
        play_by_play, "orderNumber", "order_number", "actionNumber", "action_number"
    )
    action_column = _column(play_by_play, "actionType", "action_type")
    if not all((period_column, clock_column, event_column, action_column)):
        raise ValueError("play-by-play lacks period, clock, order/action number, or action type")

    records: list[dict[str, Any]] = []
    for position, (_, row) in enumerate(play_by_play.iterrows()):
        raw = row.to_dict()
        record = {
            "period": _int(raw.get(period_column)),
            "clock": raw.get(clock_column),
            "clock_seconds": _clock_seconds(raw.get(clock_column)),
            "event_number": _int(raw.get(event_column)),
            "action": _action(raw.get(action_column)),
            "subtype": _action(_value(raw, "subType", "sub_type")),
            "team_id": _int(_value(raw, "teamId", "team_id")),
            "person_id": _int(_value(raw, "personId", "person_id")),
            "possession": _int(_value(raw, "possession")),
            "score_home": _int(_value(raw, "scoreHome", "score_home")),
            "score_away": _int(_value(raw, "scoreAway", "score_away")),
            "description": _value(raw, "description"),
            "_position": position,
        }
        if record["period"] is None or record["period"] <= 0:
            continue
        if record["event_number"] is None:
            record["event_number"] = position + 1
        records.append(record)
    records.sort(key=lambda item: (item["period"], item["event_number"], item["_position"]))
    return records


def _apply_substitutions(
    block: Sequence[Mapping[str, Any]],
    lineups: dict[int, set[int]],
    rosters: Mapping[int, set[int]],
) -> list[str]:
    errors: list[str] = []
    changes: dict[int, dict[str, list[int]]] = {}
    for event in block:
        team, player = _int(event.get("team_id")), _int(event.get("person_id"))
        subtype = str(event.get("subtype") or "")
        if team not in lineups or player is None or player <= 0 or subtype not in {"in", "out"}:
            errors.append("malformed_substitution_event")
            continue
        changes.setdefault(team, {"in": [], "out": []})[subtype].append(player)

    for team, team_changes in changes.items():
        outgoing = team_changes["out"]
        incoming = team_changes["in"]
        current = set(lineups.get(team, set()))
        team_errors: list[str] = []
        if len(outgoing) != len(incoming):
            team_errors.append(f"unbalanced_substitution_team_{team}")
        if len(outgoing) != len(set(outgoing)) or len(incoming) != len(set(incoming)):
            team_errors.append(f"duplicate_substitution_player_team_{team}")
        if not set(outgoing).issubset(current):
            team_errors.append(f"substitution_out_not_on_court_team_{team}")
        candidate = (current - set(outgoing)) | set(incoming)
        if set(incoming) & (current - set(outgoing)):
            team_errors.append(f"substitution_in_already_on_court_team_{team}")
        roster = rosters.get(team, set())
        if roster and not set(incoming).issubset(roster):
            team_errors.append(f"substitution_player_not_on_roster_team_{team}")
        if len(candidate) != 5:
            team_errors.append(f"lineup_size_after_substitution_team_{team}")
        if team_errors:
            errors.extend(team_errors)
            lineups[team] = set()
        else:
            lineups[team] = candidate
    return errors


def _append_reason(existing: Any, new_reason: str) -> str:
    reasons = [] if _missing(existing) else [part for part in str(existing).split(";") if part]
    if new_reason and new_reason not in reasons:
        reasons.append(new_reason)
    return ";".join(reasons)


def reconstruct_possessions(
    play_by_play: pd.DataFrame,
    box_score: pd.DataFrame,
    *,
    game_id: str,
    season: str,
    season_type: str,
    game_date: Any = None,
) -> pd.DataFrame:
    """Reconstruct auditable live-feed possession segments.

    Stats V3 events are collected for history, but their missing possession and
    substitution-in IDs make automatic ten-player reconstruction unsafe. Such
    games return an explicit invalid record instead of a fabricated lineup.
    """

    game_id, season, season_type = _game_id(game_id), _season(season), _season_type(season_type)
    if not isinstance(play_by_play, pd.DataFrame) or not isinstance(box_score, pd.DataFrame):
        raise TypeError("play_by_play and box_score must be pandas DataFrames")
    source = _source(play_by_play)
    if game_date is None:
        box_date_column = _column(box_score, "gameDate", "GAME_DATE", "gameTimeLocal", "gameTimeUTC")
        if box_date_column is not None:
            dates = pd.to_datetime(box_score[box_date_column], errors="coerce").dropna()
            if not dates.empty:
                game_date = dates.iloc[0].date()
        if game_date is None:
            actual_time_column = _column(play_by_play, "timeActual", "time_actual")
            if actual_time_column is not None:
                dates = pd.to_datetime(play_by_play[actual_time_column], errors="coerce", utc=True).dropna()
                if not dates.empty:
                    game_date = dates.iloc[0].date()
    if play_by_play.empty:
        return _invalid_observation(
            game_id=game_id, season=season, season_type=season_type,
            game_date=game_date, source=source, reason="empty_play_by_play",
        )
    if _column(play_by_play, "possession") is None:
        return _invalid_observation(
            game_id=game_id, season=season, season_type=season_type,
            game_date=game_date, source=source,
            reason="unsupported_stats_v3_possession_reconstruction",
        )

    try:
        context = _team_context(box_score)
        events = _event_records(play_by_play)
    except (TypeError, ValueError) as error:
        return _invalid_observation(
            game_id=game_id, season=season, season_type=season_type,
            game_date=game_date, source=source,
            reason=f"source_schema_error:{_safe_error(error)}",
        )
    if not events:
        return _invalid_observation(
            game_id=game_id, season=season, season_type=season_type,
            game_date=game_date, source=source, reason="no_valid_play_by_play_events",
        )

    teams: list[int] = context["teams"]
    lineups = {team: set(context["starters"].get(team, set())) for team in teams}
    period_starters = _normalize_period_starters(box_score.attrs.get("period_starters", {}))
    period_starters.setdefault(1, {team: set(players) for team, players in lineups.items()})
    initial_errors = [
        f"invalid_starting_lineup_team_{team}"
        for team in teams
        if len(lineups[team]) != 5
    ]
    if initial_errors:
        return _invalid_observation(
            game_id=game_id, season=season, season_type=season_type,
            game_date=game_date, source=source, reason=";".join(initial_errors),
        )

    home_team, away_team = context["home_team_id"], context["away_team_id"]
    score_by_team = {team: 0 for team in teams}
    rows: list[dict[str, Any]] = []
    possession_number = 0
    observation_number = 0
    stint_number = 1
    current_team: int | None = None
    current: dict[str, Any] | None = None
    current_period: int | None = None
    period_lineup_verified = False
    period_entry_lineups: dict[int, set[int]] = {
        team: set(players) for team, players in lineups.items()
    }
    period_start_substitution_applied = False
    lineup_errors: list[str] = []
    game_errors: list[str] = []

    def start_segment(event: Mapping[str, Any], team: int, *, new_possession: bool) -> None:
        nonlocal current, possession_number
        if new_possession:
            possession_number += 1
        current = {
            "team": team,
            "period": event["period"],
            "start_clock": event["clock"],
            "start_seconds": event["clock_seconds"],
            "start_event": event["event_number"],
            "end_clock": event["clock"],
            "end_seconds": event["clock_seconds"],
            "end_event": event["event_number"],
            "start_scores": dict(score_by_team),
            "off_lineup": set(lineups.get(team, set())),
            "def_lineup": set(lineups.get(next(t for t in teams if t != team), set())),
            "errors": list(lineup_errors),
        }

    def finish_segment(
        event: Mapping[str, Any],
        *,
        possession_complete: bool,
        extra_errors: Sequence[str] = (),
    ) -> None:
        nonlocal current, observation_number
        if current is None:
            return
        team = int(current["team"])
        opponent = next(other for other in teams if other != team)
        current["end_clock"] = event.get("clock", current["end_clock"])
        current["end_seconds"] = event.get("clock_seconds", current["end_seconds"])
        current["end_event"] = event.get("event_number", current["end_event"])
        points_for = score_by_team[team] - current["start_scores"].get(team, 0)
        points_against = score_by_team[opponent] - current["start_scores"].get(opponent, 0)
        errors = [*current["errors"], *extra_errors]
        if points_for < 0 or points_against < 0:
            errors.append("negative_score_correction")
        if points_against > 0:
            errors.append("defense_scored_during_offensive_segment")
        start_seconds, end_seconds = current["start_seconds"], current["end_seconds"]
        exposure = 0.0
        if start_seconds is not None and end_seconds is not None:
            exposure = max(float(start_seconds) - float(end_seconds), 0.0)
        observation_number += 1
        offense_players = sorted(current["off_lineup"])
        defense_players = sorted(current["def_lineup"])
        start_margin = (
            current["start_scores"].get(team, 0)
            - current["start_scores"].get(opponent, 0)
        )
        end_margin = score_by_team[team] - score_by_team[opponent]
        row: dict[str, Any] = {
            "game_id": game_id,
            "game_date": game_date,
            "season": season,
            "season_type": season_type,
            "observation_id": f"{game_id}:o{observation_number}",
            "observation_type": "possession" if possession_complete else "stint",
            "possession_id": f"{game_id}:p{possession_number}",
            "stint_id": f"{game_id}:s{stint_number}",
            "period": current["period"],
            "offensive_team_id": team,
            "defensive_team_id": opponent,
            "points": max(points_for, 0),
            "possessions": 1.0 if possession_complete else 0.0,
            "exposure_seconds": exposure,
            "start_clock": current["start_clock"],
            "end_clock": current["end_clock"],
            "home_offense": team == home_team if home_team in teams else pd.NA,
            "start_score_differential": start_margin,
            "end_score_differential": end_margin,
            "start_event_number": current["start_event"],
            "end_event_number": current["end_event"],
            "source": source,
            "valid": not errors,
            "invalid_reason": ";".join(dict.fromkeys(errors)) if errors else pd.NA,
        }
        for number in range(1, 6):
            row[f"off_player_{number}"] = (
                offense_players[number - 1] if len(offense_players) >= number else pd.NA
            )
            row[f"def_player_{number}"] = (
                defense_players[number - 1] if len(defense_players) >= number else pd.NA
            )
        rows.append(row)
        current = None

    index = 0
    while index < len(events):
        event = events[index]
        period = int(event["period"])
        if current_period is None:
            current_period = period
            period_lineup_verified = period == 1
            period_entry_lineups = {team: set(players) for team, players in lineups.items()}
        elif period != current_period:
            if current is not None:
                finish_segment(event, possession_complete=True)
            current_team = None
            current_period = period
            period_lineup_verified = False
            period_entry_lineups = {team: set(players) for team, players in lineups.items()}
            period_start_substitution_applied = False

        if event["action"] == "substitution":
            end = index + 1
            while (
                end < len(events)
                and events[end]["period"] == event["period"]
                and str(events[end]["clock"]) == str(event["clock"])
                and events[end]["action"] == "substitution"
            ):
                end += 1
            block = events[index:end]
            split_errors: list[str] = []
            previous_event = events[index - 1] if index > 0 else None
            next_event = events[end] if end < len(events) else None
            if (
                previous_event is not None
                and next_event is not None
                and previous_event["period"] == event["period"] == next_event["period"]
                and str(previous_event["clock"]) == str(event["clock"]) == str(next_event["clock"])
                and previous_event["action"] == "freethrow"
                and next_event["action"] == "freethrow"
            ):
                split_errors.append("substitution_between_free_throws")
            if current is not None:
                finish_segment(
                    event,
                    possession_complete=False,
                    extra_errors=split_errors,
                )
            block_errors = _apply_substitutions(block, lineups, context["rosters"])
            if not period_lineup_verified and not block_errors:
                period_start_substitution_applied = True
            if block_errors:
                lineup_errors.extend(error for error in block_errors if error not in lineup_errors)
            else:
                lineup_errors = []
            last_sub = block[-1]
            if home_team in teams and last_sub["score_home"] is not None:
                score_by_team[home_team] = int(last_sub["score_home"])
            if away_team in teams and last_sub["score_away"] is not None:
                score_by_team[away_team] = int(last_sub["score_away"])
            if current_team in teams:
                start_segment(last_sub, current_team, new_possession=False)
                if current is not None:
                    current["errors"].extend(split_errors)
            stint_number += 1
            index = end
            continue

        if not period_lineup_verified:
            expected = period_starters.get(period, {})
            if all(team in expected and len(expected[team]) == 5 for team in teams):
                current_matches = all(lineups.get(team, set()) == expected[team] for team in teams)
                entry_matches = all(
                    period_entry_lineups.get(team, set()) == expected[team]
                    for team in teams
                )
                if current_matches or (entry_matches and period_start_substitution_applied):
                    lineup_errors = []
                else:
                    reason = f"period_{period}_starter_lineup_mismatch"
                    game_errors.append(reason)
                    lineups = {team: set(expected[team]) for team in teams}
                    lineup_errors = [reason]
            else:
                reason = f"period_{period}_starters_unverified"
                if reason not in lineup_errors:
                    lineup_errors.append(reason)
            period_lineup_verified = True

        possession_team = event["possession"] if event["possession"] in teams else None
        if possession_team is not None and possession_team != current_team:
            if current is not None:
                finish_segment(event, possession_complete=True)
            current_team = possession_team
            start_segment(event, possession_team, new_possession=True)
        elif possession_team is not None and current is None:
            current_team = possession_team
            start_segment(event, possession_team, new_possession=possession_number == 0)

        previous_scores = dict(score_by_team)
        if home_team in teams and event["score_home"] is not None:
            score_by_team[home_team] = int(event["score_home"])
        if away_team in teams and event["score_away"] is not None:
            score_by_team[away_team] = int(event["score_away"])
        if any(score_by_team[team] < previous_scores[team] for team in teams):
            game_errors.append("negative_score_correction")
            if current is not None:
                current["errors"].append("negative_score_correction")
        if current is not None:
            current["end_clock"] = event["clock"]
            current["end_seconds"] = event["clock_seconds"]
            current["end_event"] = event["event_number"]

        if event["action"] == "period" and event["subtype"] in {"end", "endperiod"}:
            if current is not None:
                finish_segment(event, possession_complete=True)
            current_team = None
        index += 1

    if current is not None:
        finish_segment(events[-1], possession_complete=True)

    if not rows:
        return _invalid_observation(
            game_id=game_id, season=season, season_type=season_type,
            game_date=game_date, source=source, reason="no_possessions_reconstructed",
        )
    result = validate_possessions(_finalize(pd.DataFrame(rows)))

    official_scores = context["official_scores"]
    reconstructed_scores = {
        team: int(
            result.loc[result["offensive_team_id"] == team, "points"]
            .fillna(0)
            .sum()
        )
        for team in teams
    }
    score_reconciled = bool(official_scores) and all(
        reconstructed_scores.get(team) == score
        for team, score in official_scores.items()
    )
    result.attrs.update(
        {
            "official_scores": official_scores,
            "reconstructed_scores": reconstructed_scores,
            "score_reconciled": score_reconciled,
            "source": source,
            "game_errors": sorted(set(game_errors)),
        }
    )
    if official_scores and not score_reconciled:
        for row_index in result.index:
            result.at[row_index, "invalid_reason"] = _append_reason(
                result.at[row_index, "invalid_reason"], "official_score_mismatch"
            )
            result.at[row_index, "valid"] = False
    return result


def validate_possessions(
    frame: pd.DataFrame,
    *,
    valid_player_ids: Iterable[int] | None = None,
) -> pd.DataFrame:
    """Return a non-mutating frame annotated with row-level lineup validity."""

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    result = _finalize(frame)
    original_attrs = dict(frame.attrs)
    allowed = None if valid_player_ids is None else {int(player) for player in valid_player_ids}
    duplicate_mask = result.duplicated(["game_id", "observation_id"], keep=False)

    for position, row_index in enumerate(result.index):
        row = result.loc[row_index]
        reasons = [] if _missing(row["invalid_reason"]) else [
            reason for reason in str(row["invalid_reason"]).split(";") if reason
        ]
        offense, defense = [], []
        for column in PLAYER_COLUMNS[:5]:
            value = _int(row[column])
            if value is not None:
                offense.append(value)
        for column in PLAYER_COLUMNS[5:]:
            value = _int(row[column])
            if value is not None:
                defense.append(value)
        offense_team, defense_team = _int(row["offensive_team_id"]), _int(row["defensive_team_id"])
        if offense_team is None or defense_team is None or offense_team <= 0 or defense_team <= 0:
            reasons.append("invalid_team_id")
        elif offense_team == defense_team:
            reasons.append("same_offensive_and_defensive_team")
        if len(offense) != 5 or len(set(offense)) != 5:
            reasons.append("invalid_offensive_lineup")
        if len(defense) != 5 or len(set(defense)) != 5:
            reasons.append("invalid_defensive_lineup")
        if set(offense) & set(defense):
            reasons.append("player_on_both_teams")
        if any(player <= 0 for player in [*offense, *defense]):
            reasons.append("invalid_player_id")
        if allowed is not None and not set([*offense, *defense]).issubset(allowed):
            reasons.append("player_not_in_valid_id_set")
        points = _int(row["points"])
        possessions = row["possessions"]
        exposure = row["exposure_seconds"]
        if points is None or points < 0:
            reasons.append("invalid_points")
        if _missing(possessions) or float(possessions) < 0:
            reasons.append("invalid_possession_exposure")
        if _missing(exposure) or float(exposure) < 0:
            reasons.append("invalid_time_exposure")
        if _missing(row["observation_id"]):
            reasons.append("missing_observation_id")
        if bool(duplicate_mask.iloc[position]):
            reasons.append("duplicate_observation_id")
        unique_reasons = list(dict.fromkeys(reasons))
        result.at[row_index, "invalid_reason"] = (
            ";".join(unique_reasons) if unique_reasons else pd.NA
        )
        result.at[row_index, "valid"] = not unique_reasons

    result["valid"] = result["valid"].astype("boolean")
    reason_counts: dict[str, int] = {}
    for value in result["invalid_reason"].dropna():
        for reason in str(value).split(";"):
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
    result.attrs.update(original_attrs)
    result.attrs["validation_summary"] = {
        "rows": len(result),
        "valid_rows": int(result["valid"].fillna(False).sum()),
        "invalid_rows": int((~result["valid"].fillna(False)).sum()),
        "invalid_reasons": reason_counts,
    }
    return result


def collect_game_possessions(
    game_id: str,
    *,
    season: str,
    season_type: str,
    game_date: Any = None,
    refresh: bool = False,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    request_config: RequestConfig | None = None,
    play_by_play_fetcher: Callable[..., Any] | None = None,
    box_score_fetcher: Callable[..., Any] | None = None,
    period_starter_fetcher: Callable[..., Any] | None = None,
    valid_player_ids: Iterable[int] | None = None,
) -> pd.DataFrame:
    """Collect, reconstruct, validate, and cache one game's observations."""

    game_id, season, season_type = _game_id(game_id), _season(season), _season_type(season_type)
    path = dataset_path(
        data_dir, "processed", "possessions", season=season,
        season_type=season_type, game_id=game_id, extension="parquet",
    )
    if not refresh:
        cached = load_cached_dataset(path, required_columns=RAPM_COLUMNS)
        if cached is not None:
            cached = validate_possessions(cached, valid_player_ids=valid_player_ids)
            cached.attrs.update({"cache_hit": True, "path": str(path)})
            return cached

    config = request_config or RequestConfig()
    play_by_play = collect_play_by_play(
        game_id, season=season, season_type=season_type, refresh=refresh,
        data_dir=data_dir, request_config=config, fetcher=play_by_play_fetcher,
    )
    box_score = collect_box_score(
        game_id, season=season, season_type=season_type, refresh=refresh,
        data_dir=data_dir, request_config=config, fetcher=box_score_fetcher,
    )
    if period_starter_fetcher is not None:
        box_score.attrs["period_starters"] = _normalize_period_starters(
            _invoke(
                period_starter_fetcher,
                game_id=game_id,
                play_by_play=play_by_play,
                box_score=box_score,
                timeout=config.timeout,
            )
        )
    elif play_by_play_fetcher is None and box_score_fetcher is None:
        box_score.attrs["period_starters"] = _range_period_starters(
            game_id,
            play_by_play,
            box_score,
            season=season,
            season_type=season_type,
            data_dir=data_dir,
            request_config=config,
            refresh=refresh,
        )
    result = reconstruct_possessions(
        play_by_play, box_score, game_id=game_id, season=season,
        season_type=season_type, game_date=game_date,
    )
    result = validate_possessions(result, valid_player_ids=valid_player_ids)
    summary = result.attrs.get("validation_summary", {})
    notes = [
        f"valid_rows={summary.get('valid_rows', 0)}",
        f"invalid_rows={summary.get('invalid_rows', 0)}",
        f"score_reconciled={result.attrs.get('score_reconciled')}",
    ]
    metadata = _meta(
        "possessions", str(result.attrs.get("source", _source(play_by_play))), result,
        season, season_type, {"game_id": game_id}, notes=notes,
    )
    save_dataset(result, path, metadata=metadata)
    result.attrs.update({"cache_hit": False, "path": str(path)})
    return result


def collect_season_possessions(
    season: str,
    season_type: str = "Regular Season",
    *,
    limit_games: int | None = None,
    refresh: bool = False,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    request_config: RequestConfig | None = None,
    game_ids_fetcher: Callable[..., Any] | None = None,
    play_by_play_fetcher: Callable[..., Any] | None = None,
    box_score_fetcher: Callable[..., Any] | None = None,
    period_starter_fetcher: Callable[..., Any] | None = None,
    valid_player_ids: Iterable[int] | None = None,
) -> pd.DataFrame:
    """Collect a resumable season sample or full season one game at a time."""

    season, season_type = _season(season), _season_type(season_type)
    if limit_games is not None and (
        isinstance(limit_games, bool) or not isinstance(limit_games, int) or limit_games <= 0
    ):
        raise ValueError("limit_games must be a positive integer or None")
    config = request_config or RequestConfig()
    games = collect_game_ids(
        season, season_type, refresh=refresh, data_dir=data_dir,
        request_config=config, fetcher=game_ids_fetcher,
    )
    if limit_games is not None:
        games = games.head(limit_games).copy()

    frames: list[pd.DataFrame] = []
    statuses: list[dict[str, Any]] = []
    for _, game in games.iterrows():
        game_id = _game_id(game["game_id"])
        game_date = game.get("game_date")
        try:
            frame = collect_game_possessions(
                game_id, season=season, season_type=season_type,
                game_date=game_date, refresh=refresh, data_dir=data_dir,
                request_config=config, play_by_play_fetcher=play_by_play_fetcher,
                box_score_fetcher=box_score_fetcher,
                period_starter_fetcher=period_starter_fetcher,
                valid_player_ids=valid_player_ids,
            )
            frames.append(frame)
            valid_rows = int(frame["valid"].fillna(False).sum())
            statuses.append({
                "game_id": game_id,
                "status": "complete" if valid_rows else "invalid",
                "rows": len(frame),
                "valid_rows": valid_rows,
                "error": None,
            })
        except Exception as error:
            LOGGER.error("Possession collection failed for %s: %s", game_id, _safe_error(error))
            invalid = _invalid_observation(
                game_id=game_id, season=season, season_type=season_type,
                game_date=game_date, source="collection",
                reason=f"collection_error:{_safe_error(error)}",
            )
            frames.append(invalid)
            statuses.append({
                "game_id": game_id, "status": "failed", "rows": 1,
                "valid_rows": 0, "error": _safe_error(error),
            })

    result = (
        _finalize(pd.concat(frames, ignore_index=True))
        if frames
        else _finalize(pd.DataFrame(columns=RAPM_COLUMNS))
    )
    result = validate_possessions(result, valid_player_ids=valid_player_ids)
    failures = sum(status["status"] == "failed" for status in statuses)
    invalid_games = sum(status["status"] == "invalid" for status in statuses)
    aggregate_path = dataset_path(
        data_dir, "processed", "possessions", season=season,
        season_type=season_type, extension="parquet",
    )
    metadata = _meta(
        "possessions", "per_game_possession_collection", result, season,
        season_type, {"limit_games": limit_games}, complete=failures == 0,
        notes=[
            f"selected_games={len(games)}",
            f"failed_games={failures}",
            f"invalid_games={invalid_games}",
        ],
    )
    save_dataset(result, aggregate_path, metadata=metadata)
    manifest_path = dataset_path(
        data_dir, "metadata", "possession_manifest", season=season,
        season_type=season_type, extension="json",
    )
    write_metadata(
        manifest_path,
        {
            "schema_version": "1.0.0",
            "season": season,
            "season_type": season_type,
            "limit_games": limit_games,
            "complete": failures == 0,
            "games": statuses,
        },
    )
    result.attrs.update(
        {
            "path": str(aggregate_path),
            "cache_hit": False,
            "manifest_path": str(manifest_path),
            "game_statuses": statuses,
        }
    )
    return result
