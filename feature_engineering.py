from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from preprocessing import (
    add_league_relative_shooting,
    add_possession_adjusted_stats,
    standardize_columns,
)
from utils import validate_season, validate_season_type


_STAT_VALUES = (
    "age", "gp", "min", "poss", "pts",
    "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
    "tov", "stl", "blk", "pf", "usg_pct", "ast_pct", "oreb_pct", "dreb_pct", "reb_pct",
)
STATS_COLUMNS = ("player_id", "season", "season_type", *_STAT_VALUES)
PER_100 = ("pts", "ast", "reb", "oreb", "dreb", "stl", "blk", "tov", "pf")
PER_36 = ("pts", "ast", "reb", "stl", "blk", "tov")
FEATURE_COLUMNS = (
    "age", "games_played", "minutes", "minutes_per_game",
    *(f"{stat}_per_100_possessions" for stat in PER_100),
    *(f"{stat}_per_36" for stat in PER_36),
    "fg_pct", "fg3_pct", "ft_pct", "true_shooting_pct", "effective_field_goal_pct",
    "true_shooting_pct_above_league", "effective_field_goal_pct_above_league",
    "usg_pct", "ast_pct", "ast_to_turnover", "oreb_pct", "dreb_pct", "reb_pct",
    "catch_shoot_fga_per_36", "catch_shoot_efg_pct", "pull_up_fga_per_36",
    "pull_up_efg_pct", "drives_per_36", "passes_made_per_36", "potential_ast_per_36",
    "def_rim_fg_pct", "reb_chances_per_36", "reb_chance_pct", "dist_miles_per_36",
    "avg_speed", "deflections_per_36", "contested_shots_per_36", "screen_assists_per_36",
)

_TRACKED_COUNTS = {
    "catch-shoot": ("catch_shoot_fga",),
    "pull-up": ("pull_up_fga",),
    "drives": ("drives",),
    "passing": ("passes_made", "potential_ast"),
    "defense": (),
    "rebounding": ("reb_chances",),
    "speed-distance": ("dist_miles",),
    "hustle": ("deflections", "contested_shots", "screen_assists"),
}
TRACKING_SOURCES = tuple(_TRACKED_COUNTS)
_TRACKED_EXTRA = {
    "catch-shoot": ("catch_shoot_fgm", "catch_shoot_fg3m"),
    "pull-up": ("pull_up_fgm", "pull_up_fg3m"),
    "defense": ("def_rim_fgm", "def_rim_fga"),
    "rebounding": ("reb",),
    "speed-distance": ("avg_speed",),
}


def _ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator / denominator.where(denominator > 0)


def _by_player(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    if "player_id" not in frame:
        raise ValueError(f"{source} requires player_id.")
    ids = pd.to_numeric(frame["player_id"], errors="coerce")
    if (ids.isna().any() or ids.duplicated().any() or (ids <= 0).any()
            or (ids % 1 != 0).any()
            or frame["player_id"].map(lambda x: isinstance(x, (bool, np.bool_))).any()):
        raise ValueError(f"{source} requires unique positive integer player IDs.")
    return frame.assign(player_id=ids.astype("Int64")).set_index("player_id").sort_index()


def _numeric(frame: pd.DataFrame, columns: tuple[str, ...], source: str) -> pd.DataFrame:
    values = frame.reindex(columns=columns).apply(pd.to_numeric, errors="raise").astype("Float64")
    if (values < 0).any().any() or np.isinf(values.to_numpy(dtype=float, na_value=np.nan)).any():
        raise ValueError(f"{source} contains a negative or infinite count, rate or exposure.")
    return values


def _add_tracking(
    output: pd.DataFrame, source: str, raw: pd.DataFrame, season: str, season_type: str
) -> None:
    frame = _by_player(standardize_columns(raw), source)
    for column, expected in (("season", season), ("season_year", season), ("season_type", season_type)):
        if column in frame and not frame[column].eq(expected).fillna(False).all():
            raise ValueError(f"{source} has inconsistent {column} values.")

    counts = _TRACKED_COUNTS[source]
    data = _numeric(frame, ("min", *counts, *_TRACKED_EXTRA.get(source, ())), source)
    for stat in counts:
        output[f"{stat}_per_36"] = 36 * _ratio(data[stat], data["min"])

    if source in ("catch-shoot", "pull-up"):
        prefix = source.replace("-", "_")
        makes = data[f"{prefix}_fgm"] + 0.5 * data[f"{prefix}_fg3m"]
        output[f"{prefix}_efg_pct"] = _ratio(makes, data[f"{prefix}_fga"])
    elif source == "defense":
        output["def_rim_fg_pct"] = _ratio(data["def_rim_fgm"], data["def_rim_fga"])
    elif source == "rebounding":
        output["reb_chance_pct"] = _ratio(data["reb"], data["reb_chances"])
    elif source == "speed-distance":
        output["avg_speed"] = data["avg_speed"]


def build_player_features(
    stats: pd.DataFrame, tracking: Mapping[str, pd.DataFrame] | None = None
) -> pd.DataFrame:
    stats = standardize_columns(stats)
    missing = set(STATS_COLUMNS) - set(stats)
    if missing:
        raise ValueError(f"Missing player-stats columns: {', '.join(sorted(missing))}")
    if len(stats[["season", "season_type"]].drop_duplicates()) != 1:
        raise ValueError("Features require one nonempty season and season type.")
    season = validate_season(stats["season"].iloc[0])
    season_type = validate_season_type(stats["season_type"].iloc[0])
    if "record_grain" in stats:
        team_rows = stats["record_grain"].eq("player_team_season")
        if not stats["record_grain"].isin(["player_season", "player_team_season"]).all():
            raise ValueError("Expected season-level player statistics.")
        if (("team_count" in stats and (team_rows & stats["team_count"].gt(1)).any())
                or ("is_multi_team" in stats and (team_rows & stats["is_multi_team"]).any())):
            raise ValueError("Use aggregate player-stats for players traded during the season.")

    # Project only raw inputs so provider ranks and default zero percentages cannot enter.
    players = _by_player(stats, "player-stats")
    totals = _numeric(players, _STAT_VALUES, "player-stats")
    shooting = add_league_relative_shooting(totals, group_columns=())
    rates = add_possession_adjusted_stats(totals, PER_100, possessions_column="poss")
    output = pd.DataFrame(index=players.index)
    output["age"] = totals["age"]
    output["games_played"] = totals["gp"]
    output["minutes"] = totals["min"]
    output["minutes_per_game"] = _ratio(totals["min"], totals["gp"])
    for stat in PER_100:
        column = f"{stat}_per_100_possessions"
        output[column] = rates[column]
    for stat in PER_36:
        output[f"{stat}_per_36"] = 36 * _ratio(totals[stat], totals["min"])
    for shot in ("fg", "fg3", "ft"):
        output[f"{shot}_pct"] = _ratio(totals[f"{shot}m"], totals[f"{shot}a"])
    for stat in ("true_shooting_pct", "effective_field_goal_pct"):
        output[stat] = shooting[stat]
        output[f"{stat}_above_league"] = shooting[f"{stat}_above_league"]
    output["ast_to_turnover"] = _ratio(totals["ast"], totals["tov"])
    for stat in ("usg_pct", "ast_pct", "oreb_pct", "dreb_pct", "reb_pct"):
        output[stat] = totals[stat]

    for source, raw in (tracking or {}).items():
        if source not in TRACKING_SOURCES:
            raise ValueError(f"Unsupported tracking source: {source}")
        _add_tracking(output, source, raw, season, season_type)
    return output.reindex(columns=FEATURE_COLUMNS).astype("Float64").reset_index()
