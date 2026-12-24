"""Pure preprocessing and data-quality helpers for CourtIndex Phase 1.

Raw endpoint tables deliberately retain provider columns.  Functions in this
module return new DataFrames with canonical snake_case names, nullable pandas
dtypes, and explicit quality flags.  They never fill an unknown value with
zero and never guess a player, team, or lineup.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import date, datetime
import re
from typing import Any

import pandas as pd


_CAMEL_BOUNDARY_1 = re.compile(r"(.)([A-Z][a-z]+)")
_CAMEL_BOUNDARY_2 = re.compile(r"([a-z0-9])([A-Z])")
_NON_ALPHANUMERIC = re.compile(r"[^A-Za-z0-9]+")
_PLAYER_SLOT = re.compile(
    r"^(?:off|def|offense|defense|offensive|defensive)_player_[1-5]$"
)

_BOOLEAN_COLUMNS = {
    "active",
    "is_active",
    "valid",
    "is_valid",
    "home_offense",
    "is_multi_team",
}
_DATE_COLUMNS = {"game_date", "date", "retrieved_at"}
_STRING_COLUMNS = {
    "season",
    "season_type",
    "player_name",
    "full_name",
    "first_name",
    "last_name",
    "team_name",
    "team_abbreviation",
    "team_city",
    "matchup",
    "observation_id",
    "observation_type",
    "possession_id",
    "stint_id",
    "invalid_reason",
    "source",
    "start_clock",
    "end_clock",
    "record_grain",
}
_NUMERIC_COLUMNS = {
    "age",
    "gp",
    "games_played",
    "w",
    "wins",
    "l",
    "losses",
    "min",
    "minutes",
    "fgm",
    "fga",
    "fg_pct",
    "fg3m",
    "fg3a",
    "fg3_pct",
    "ftm",
    "fta",
    "ft_pct",
    "oreb",
    "dreb",
    "reb",
    "ast",
    "tov",
    "stl",
    "blk",
    "blka",
    "pf",
    "pfd",
    "pts",
    "points",
    "plus_minus",
    "off_rating",
    "def_rating",
    "net_rating",
    "ast_pct",
    "ast_to",
    "ast_ratio",
    "oreb_pct",
    "dreb_pct",
    "reb_pct",
    "tm_tov_pct",
    "e_fg_pct",
    "efg_pct",
    "ts_pct",
    "usg_pct",
    "pace",
    "pie",
    "poss",
    "possessions",
    "exposure_seconds",
    "duration_seconds",
    "start_score_differential",
    "end_score_differential",
    "team_count",
    "period",
    "start_event_number",
    "end_event_number",
    "action_number",
    "order_number",
}
_ADDITIVE_GAME_LOG_COLUMNS = (
    "minutes",
    "min",
    "fgm",
    "fga",
    "fg3m",
    "fg3a",
    "ftm",
    "fta",
    "oreb",
    "dreb",
    "reb",
    "ast",
    "tov",
    "stl",
    "blk",
    "blka",
    "pf",
    "pfd",
    "pts",
    "points",
    "plus_minus",
)


def _snake_case(value: Any) -> str:
    """Convert one provider column label to a non-empty snake_case name."""

    text = str(value).strip()
    if not text:
        raise ValueError("column names must not be empty")
    # Provider abbreviations such as ``FG3M`` are already one token.  Camel
    # boundaries are useful for ``gameId`` and ``fieldGoalsMade`` but would
    # incorrectly turn ``FG3M`` into ``fg3_m``.
    if any(character.islower() for character in text):
        text = _CAMEL_BOUNDARY_1.sub(r"\1_\2", text)
        text = _CAMEL_BOUNDARY_2.sub(r"\1_\2", text)
    text = _NON_ALPHANUMERIC.sub("_", text).strip("_").lower()
    if not text:
        raise ValueError(f"column name {value!r} has no letters or digits")
    return text


def _require_columns(frame: pd.DataFrame, required: Iterable[str], *, name: str) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {', '.join(missing)}")


def _nonblank(series: pd.Series) -> pd.Series:
    if pd.api.types.is_object_dtype(series.dtype) or isinstance(series.dtype, pd.StringDtype):
        return series.replace(r"^\s*$", pd.NA, regex=True)
    return series


def _numeric_checked(series: pd.Series, *, column: str) -> pd.Series:
    source = _nonblank(series)
    converted = pd.to_numeric(source, errors="coerce")
    failed = source.notna() & converted.isna()
    if failed.any():
        examples = source.loc[failed].astype("string").drop_duplicates().head(3).tolist()
        raise ValueError(f"column {column!r} contains non-numeric values: {examples}")
    return converted


def _auto_nullable_numeric(series: pd.Series, *, column: str) -> pd.Series:
    numeric = _numeric_checked(series, column=column)
    present = numeric.dropna()
    if present.empty or ((present % 1) == 0).all():
        return numeric.astype("Int64")
    return numeric.astype("Float64")


def _boolean_checked(series: pd.Series, *, column: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.astype("boolean")
    aliases: dict[Any, bool] = {
        True: True,
        False: False,
        1: True,
        0: False,
        "1": True,
        "0": False,
        "true": True,
        "false": False,
        "yes": True,
        "no": False,
        "y": True,
        "n": False,
    }
    output: list[Any] = []
    bad: list[Any] = []
    for value in _nonblank(series).tolist():
        if pd.isna(value):
            output.append(pd.NA)
            continue
        key = value.casefold().strip() if isinstance(value, str) else value
        if key not in aliases:
            bad.append(value)
            output.append(pd.NA)
        else:
            output.append(aliases[key])
    if bad:
        raise ValueError(f"column {column!r} contains invalid booleans: {bad[:3]}")
    return pd.Series(output, index=series.index, dtype="boolean", name=series.name)


def _game_ids(series: pd.Series) -> pd.Series:
    values: list[Any] = []
    bad: list[Any] = []
    for value in _nonblank(series).tolist():
        if pd.isna(value):
            values.append(pd.NA)
            continue
        if isinstance(value, float) and value.is_integer():
            text = str(int(value))
        else:
            text = str(value).strip()
        if not text.isascii() or not text.isdigit() or len(text) > 10:
            bad.append(value)
            values.append(pd.NA)
        else:
            values.append(text.zfill(10))
    if bad:
        raise ValueError(f"game_id contains invalid values: {bad[:3]}")
    return pd.Series(values, index=series.index, dtype="string", name=series.name)


def standardize_columns(
    frame: pd.DataFrame,
    *,
    aliases: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Return a copy whose column labels are unique lowercase snake_case.

    ``aliases`` may use either original or already-standardized names.  Alias
    targets are standardized too.  Collisions raise instead of silently
    overwriting a provider field.
    """

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    alias_map = dict(aliases or {})
    standardized_aliases = {_snake_case(key): _snake_case(value) for key, value in alias_map.items()}
    columns: list[str] = []
    for original in frame.columns:
        canonical = _snake_case(original)
        canonical = standardized_aliases.get(canonical, canonical)
        columns.append(canonical)
    duplicates = sorted({column for column in columns if columns.count(column) > 1})
    if duplicates:
        raise ValueError(
            "column standardization creates duplicate names: " + ", ".join(duplicates)
        )
    output = frame.copy(deep=True)
    output.columns = columns
    return output


def normalize_dtypes(
    frame: pd.DataFrame,
    *,
    dtype_map: Mapping[str, str | type] | None = None,
) -> pd.DataFrame:
    """Return a snake_case copy with safe nullable dtypes where semantics are known.

    Unknown provider fields are preserved rather than guessed.  Non-null
    values that cannot be converted raise a ``ValueError``.
    """

    output = standardize_columns(frame)
    # PlayerGameLogs calls the season field SEASON_YEAR; canonical processed
    # tables use one shared ``season`` key across aggregates and game logs.
    if "season_year" in output:
        if "season" in output:
            left = output["season"].astype("string")
            right = output["season_year"].astype("string")
            conflict = left.notna() & right.notna() & left.ne(right)
            if conflict.any():
                raise ValueError("season and season_year contain conflicting values")
            output["season"] = left.combine_first(right)
            output = output.drop(columns="season_year")
        else:
            output = output.rename(columns={"season_year": "season"})
    overrides = {_snake_case(key): value for key, value in (dtype_map or {}).items()}

    for column in output.columns:
        series = output[column]
        if column in overrides:
            target = overrides[column]
            try:
                output[column] = series.astype(target)
            except (TypeError, ValueError) as error:
                raise ValueError(f"could not convert {column!r} to {target!r}") from error
            continue
        if column == "game_id":
            output[column] = _game_ids(series)
        elif column in _BOOLEAN_COLUMNS or column.startswith("is_"):
            output[column] = _boolean_checked(series, column=column)
        elif column in _DATE_COLUMNS or column.endswith("_date"):
            source = _nonblank(series)
            converted = pd.to_datetime(source, errors="coerce")
            failed = source.notna() & converted.isna()
            if failed.any():
                examples = source.loc[failed].astype("string").drop_duplicates().head(3).tolist()
                raise ValueError(f"column {column!r} contains invalid dates: {examples}")
            output[column] = converted
        elif column in _STRING_COLUMNS or column.endswith("_name"):
            output[column] = _nonblank(series).astype("string")
        elif (
            (column.endswith("_id") and column != "game_id")
            or _PLAYER_SLOT.fullmatch(column)
            or column in _NUMERIC_COLUMNS
        ):
            output[column] = _auto_nullable_numeric(series, column=column)
    return output


def duplicate_rows(
    frame: pd.DataFrame,
    *,
    subset: Sequence[str] | None = None,
    keep: str | bool = False,
) -> pd.DataFrame:
    """Return every row participating in a duplicate key, without dropping it."""

    output = standardize_columns(frame)
    canonical_subset = None if subset is None else [_snake_case(column) for column in subset]
    if canonical_subset is not None:
        _require_columns(output, canonical_subset, name="frame")
    result = output.loc[output.duplicated(subset=canonical_subset, keep=keep)].copy()
    result.attrs["duplicate_count"] = len(result)
    result.attrs["duplicate_subset"] = canonical_subset
    return result


def missing_value_report(frame: pd.DataFrame) -> pd.DataFrame:
    """Describe missing values per column without changing the input table."""

    output = standardize_columns(frame)
    total = len(output)
    records = []
    for column in output.columns:
        missing = int(output[column].isna().sum())
        records.append(
            {
                "column": column,
                "dtype": str(output[column].dtype),
                "missing_count": missing,
                "non_missing_count": total - missing,
                "missing_pct": (missing / total) if total else 0.0,
            }
        )
    return pd.DataFrame.from_records(
        records,
        columns=("column", "dtype", "missing_count", "non_missing_count", "missing_pct"),
    )


def _add_scope(
    frame: pd.DataFrame,
    *,
    season: str | None,
    season_type: str | None,
) -> pd.DataFrame:
    output = standardize_columns(frame)
    if season is not None:
        if "season" in output and output["season"].dropna().astype(str).ne(season).any():
            raise ValueError("supplied season conflicts with frame values")
        output["season"] = season
    if season_type is not None:
        if (
            "season_type" in output
            and output["season_type"].dropna().astype(str).ne(season_type).any()
        ):
            raise ValueError("supplied season_type conflicts with frame values")
        output["season_type"] = season_type
    return normalize_dtypes(output)


def _equivalent(left: pd.Series, right: pd.Series) -> bool:
    # Outer joins necessarily have one-sided nulls.  They are not conflicts:
    # compare only rows where both sources supplied a value, then coalesce.
    both_present = left.notna() & right.notna()
    if not both_present.any():
        return True
    equal = left.eq(right).fillna(False)
    left_numeric = pd.to_numeric(left, errors="coerce")
    right_numeric = pd.to_numeric(right, errors="coerce")
    both_numeric = left_numeric.notna() & right_numeric.notna()
    close = (left_numeric - right_numeric).abs().le(1e-9)
    compatible = equal | (both_numeric & close)
    return bool(compatible.loc[both_present].all())


def merge_player_stats(
    traditional: pd.DataFrame,
    advanced: pd.DataFrame,
    *,
    season: str | None = None,
    season_type: str | None = None,
    keys: Sequence[str] | None = None,
    how: str = "outer",
) -> pd.DataFrame:
    """Merge traditional and advanced tables at a declared ID-based grain."""

    left = _add_scope(traditional, season=season, season_type=season_type)
    right = _add_scope(advanced, season=season, season_type=season_type)
    if keys is None:
        candidates = ("season", "season_type", "player_id", "team_id")
        merge_keys = [column for column in candidates if column in left and column in right]
    else:
        merge_keys = [_snake_case(column) for column in keys]
    if "player_id" not in merge_keys or "team_id" not in merge_keys:
        raise ValueError("merge keys must include player_id and team_id")
    _require_columns(left, merge_keys, name="traditional")
    _require_columns(right, merge_keys, name="advanced")
    for label, frame in (("traditional", left), ("advanced", right)):
        duplicates = duplicate_rows(frame, subset=merge_keys)
        if not duplicates.empty:
            raise ValueError(f"{label} has duplicate rows for merge key {merge_keys}")

    merged = left.merge(
        right,
        how=how,
        on=merge_keys,
        suffixes=("", "_advanced"),
        validate="one_to_one",
        indicator=True,
    ).rename(columns={"_merge": "merge_status"})

    overlapping = (set(left.columns) & set(right.columns)) - set(merge_keys)
    for column in sorted(overlapping):
        advanced_column = f"{column}_advanced"
        if advanced_column in merged and _equivalent(merged[column], merged[advanced_column]):
            merged[column] = merged[column].combine_first(merged[advanced_column])
            merged = merged.drop(columns=advanced_column)
    merged["merge_status"] = merged["merge_status"].astype("string")
    return merged


def _inferred_key(frame: pd.DataFrame) -> list[str]:
    if "game_id" in frame:
        candidates = ("season", "season_type", "game_id", "player_id", "team_id")
    else:
        candidates = ("season", "season_type", "player_id", "team_id")
    return [column for column in candidates if column in frame]


def combine_seasons(
    frames: Sequence[pd.DataFrame] | Mapping[str, pd.DataFrame],
    *,
    seasons: Sequence[str] | None = None,
    season_type: str | None = None,
    keys: Sequence[str] | None = None,
    allow_duplicates: bool = False,
) -> pd.DataFrame:
    """Concatenate season tables while enforcing explicit seasons and key uniqueness."""

    prepared: list[pd.DataFrame] = []
    if isinstance(frames, Mapping):
        if seasons is not None:
            raise ValueError("seasons must not be supplied when frames is a mapping")
        items = list(frames.items())
    else:
        values = list(frames)
        if seasons is not None and len(seasons) != len(values):
            raise ValueError("seasons must have the same length as frames")
        items = [
            (seasons[index] if seasons is not None else None, value)
            for index, value in enumerate(values)
        ]
    for supplied_season, frame in items:
        current = _add_scope(frame, season=supplied_season, season_type=season_type)
        if "season" not in current or current["season"].isna().any():
            raise ValueError("every combined row must have a season")
        prepared.append(current)
    if not prepared:
        return pd.DataFrame()
    combined = pd.concat(prepared, ignore_index=True, sort=False)
    duplicate_key = [_snake_case(value) for value in keys] if keys else _inferred_key(combined)
    if not allow_duplicates and duplicate_key:
        duplicates = duplicate_rows(combined, subset=duplicate_key)
        if not duplicates.empty:
            raise ValueError(f"combined data has duplicate key rows for {duplicate_key}")
    sort_columns = [column for column in ("season", "game_date", "game_id", "player_id") if column in combined]
    if sort_columns:
        combined = combined.sort_values(sort_columns, kind="stable", na_position="last")
    return combined.reset_index(drop=True)


def filter_as_of(
    frame: pd.DataFrame,
    as_of: str | date | datetime | pd.Timestamp,
    *,
    date_column: str = "game_date",
) -> pd.DataFrame:
    """Return only records known on/before ``as_of``; undated rows are excluded."""

    output = normalize_dtypes(frame)
    date_name = _snake_case(date_column)
    if date_name not in output:
        raise ValueError(
            f"cannot apply an as-of boundary without {date_name!r}; full-season rows "
            "must not be used as earlier information"
        )
    dates = pd.to_datetime(output[date_name], errors="coerce", utc=True)
    cutoff = pd.Timestamp(as_of)
    cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
    mask = dates.notna() & dates.le(cutoff)
    result = output.loc[mask].copy()
    result.attrs["as_of"] = cutoff.isoformat()
    result.attrs["excluded_undated_rows"] = int(dates.isna().sum())
    result.attrs["excluded_future_rows"] = int((dates.notna() & dates.gt(cutoff)).sum())
    return result


def _multi_team_mask(frame: pd.DataFrame) -> pd.Series:
    if "team_count" in frame:
        team_count = pd.to_numeric(frame["team_count"], errors="coerce")
        explicit = team_count.gt(1)
    else:
        explicit = pd.Series(False, index=frame.index)
    group = [column for column in ("season", "season_type", "player_id") if column in frame]
    if "player_id" in group and "team_id" in frame:
        observed = frame.groupby(group, dropna=False)["team_id"].transform("nunique").gt(1)
        return explicit | observed
    return explicit


def _aggregate_game_log_splits(logs: pd.DataFrame) -> pd.DataFrame:
    required = ["player_id", "team_id"]
    _require_columns(logs, required, name="game_logs")
    key = [column for column in ("season", "season_type", "player_id", "team_id") if column in logs]
    if "game_id" in logs:
        row_key = [column for column in ("season", "season_type", "game_id", "player_id", "team_id") if column in logs]
        if logs.duplicated(row_key, keep=False).any():
            raise ValueError("game_logs contains duplicate player-game rows")

    identity_columns = [
        column
        for column in ("player_name", "team_abbreviation", "team_name")
        if column in logs
    ]
    records: list[dict[str, Any]] = []
    for values, group in logs.groupby(key, dropna=False, sort=False):
        values_tuple = values if isinstance(values, tuple) else (values,)
        record = dict(zip(key, values_tuple, strict=True))
        for column in identity_columns:
            unique = group[column].dropna().drop_duplicates()
            record[column] = unique.iloc[0] if len(unique) == 1 else pd.NA
        if "game_id" in group:
            record["games_played"] = int(group["game_id"].nunique(dropna=True))
        else:
            record["games_played"] = len(group)
        for column in _ADDITIVE_GAME_LOG_COLUMNS:
            if column in group:
                values_numeric = pd.to_numeric(group[column], errors="coerce")
                record[column] = values_numeric.sum(min_count=1)
        for made, attempted, percentage in (
            ("fgm", "fga", "fg_pct"),
            ("fg3m", "fg3a", "fg3_pct"),
            ("ftm", "fta", "ft_pct"),
        ):
            if made in record and attempted in record:
                denominator = record[attempted]
                record[percentage] = (
                    record[made] / denominator
                    if pd.notna(denominator) and denominator > 0
                    else pd.NA
                )
        record["record_grain"] = "player_team_season"
        records.append(record)
    return normalize_dtypes(pd.DataFrame.from_records(records)) if records else pd.DataFrame()


def resolve_traded_player_rows(
    season_stats: pd.DataFrame,
    game_logs: pd.DataFrame | None = None,
    *,
    mode: str = "aggregate",
) -> pd.DataFrame:
    """Make whole-season multi-team rows safe or replace them with log-derived splits.

    ``mode='aggregate'`` preserves the total but clears the misleading final
    team identity after copying it to ``source_team_*`` columns.
    ``mode='team'`` requires game logs and replaces a multi-team season row
    with team-specific traditional totals derived from those dated games.
    Advanced values that cannot be derived from logs remain missing.
    """

    stats = normalize_dtypes(season_stats)
    _require_columns(stats, ["player_id", "team_id"], name="season_stats")
    canonical_mode = mode.strip().casefold().replace("-", "_")
    if canonical_mode not in {"aggregate", "team", "team_specific"}:
        raise ValueError("mode must be 'aggregate' or 'team'")
    multi = _multi_team_mask(stats)
    output = stats.copy(deep=True)
    output["is_multi_team"] = multi.astype("boolean")

    if canonical_mode == "aggregate":
        for column in ("team_id", "team_abbreviation", "team_name"):
            if column in output:
                output[f"source_{column}"] = output[column]
                output.loc[multi, column] = pd.NA
        output["record_grain"] = pd.Series(
            multi.map({True: "player_season", False: "player_team_season"}),
            index=output.index,
            dtype="string",
        )
        return normalize_dtypes(output)

    if game_logs is None:
        raise ValueError("game_logs is required for team-specific traded-player rows")
    logs = normalize_dtypes(game_logs)
    split_frames: list[pd.DataFrame] = []
    group_columns = [column for column in ("season", "season_type", "player_id") if column in stats and column in logs]
    traded_keys = stats.loc[multi, group_columns].drop_duplicates() if group_columns else pd.DataFrame()
    if multi.any() and not group_columns:
        traded_ids = set(stats.loc[multi, "player_id"].dropna().astype(int))
        relevant_logs = logs.loc[logs["player_id"].isin(traded_ids)]
    elif not traded_keys.empty:
        relevant_logs = logs.merge(traded_keys, on=group_columns, how="inner", validate="many_to_one")
    else:
        relevant_logs = logs.iloc[0:0].copy()
    if multi.any() and relevant_logs.empty:
        raise ValueError("no matching game logs were found for multi-team players")
    splits = _aggregate_game_log_splits(relevant_logs)
    if not splits.empty:
        team_counts = splits.groupby(
            [column for column in ("season", "season_type", "player_id") if column in splits],
            dropna=False,
        )["team_id"].transform("nunique")
        splits["team_count"] = team_counts.astype("Int64")
        splits["is_multi_team"] = True
        split_frames.append(splits)
    unchanged = output.loc[~multi].copy()
    unchanged["record_grain"] = "player_team_season"
    pieces = [unchanged, *split_frames]
    resolved = pd.concat(pieces, ignore_index=True, sort=False) if pieces else output.iloc[0:0]
    return normalize_dtypes(resolved)


def _first_existing(frame: pd.DataFrame, names: Sequence[str]) -> str | None:
    return next((name for name in names if name in frame), None)


def _group_sum(frame: pd.DataFrame, values: pd.Series, groups: Sequence[str]) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce").astype("Float64")
    if groups:
        temporary = frame[list(groups)].copy()
        temporary["__value"] = numeric
        return temporary.groupby(list(groups), dropna=False)["__value"].transform(
            lambda series: series.sum(min_count=1)
        )
    total = numeric.sum(min_count=1)
    return pd.Series(total, index=frame.index, dtype="Float64")


def add_league_relative_shooting(
    frame: pd.DataFrame,
    *,
    group_columns: Sequence[str] = ("season", "season_type"),
    as_of: str | date | datetime | pd.Timestamp | None = None,
    date_column: str = "game_date",
) -> pd.DataFrame:
    """Add weighted league TS/eFG baselines, differences, and 100-based indices."""

    output = normalize_dtypes(frame)
    if as_of is not None:
        output = filter_as_of(output, as_of, date_column=date_column)
    groups = [_snake_case(column) for column in group_columns if _snake_case(column) in output]

    pts_column = _first_existing(output, ("points", "pts"))
    fga_column = _first_existing(output, ("fga", "field_goals_attempted"))
    fta_column = _first_existing(output, ("fta", "free_throws_attempted"))
    fgm_column = _first_existing(output, ("fgm", "field_goals_made"))
    fg3m_column = _first_existing(output, ("fg3m", "three_pointers_made"))

    if {pts_column, fga_column, fta_column}.issubset({None}):
        raise ValueError("shooting data requires TS/eFG columns or shooting components")

    source_ts = _first_existing(output, ("true_shooting_pct", "ts_pct"))
    if source_ts is not None:
        output["true_shooting_pct"] = _numeric_checked(output[source_ts], column=source_ts).astype("Float64")
    elif pts_column and fga_column and fta_column:
        pts = _numeric_checked(output[pts_column], column=pts_column)
        fga = _numeric_checked(output[fga_column], column=fga_column)
        fta = _numeric_checked(output[fta_column], column=fta_column)
        denominator = 2 * (fga + 0.44 * fta)
        output["true_shooting_pct"] = (pts / denominator).where(denominator.gt(0)).astype("Float64")
    else:
        raise ValueError("true shooting requires points, FGA, and FTA")

    source_efg = _first_existing(
        output, ("effective_field_goal_pct", "efg_pct", "e_fg_pct")
    )
    if source_efg is not None:
        output["effective_field_goal_pct"] = _numeric_checked(
            output[source_efg], column=source_efg
        ).astype("Float64")
    elif fgm_column and fg3m_column and fga_column:
        fgm = _numeric_checked(output[fgm_column], column=fgm_column)
        fg3m = _numeric_checked(output[fg3m_column], column=fg3m_column)
        fga = _numeric_checked(output[fga_column], column=fga_column)
        output["effective_field_goal_pct"] = ((fgm + 0.5 * fg3m) / fga).where(fga.gt(0)).astype("Float64")
    else:
        raise ValueError("effective field-goal percentage requires FGM, FG3M, and FGA")

    if not (pts_column and fga_column and fta_column and fgm_column and fg3m_column):
        raise ValueError("weighted league-relative shooting requires points, FGM, FGA, FG3M, and FTA")
    components = {
        "pts": _numeric_checked(output[pts_column], column=pts_column),
        "fgm": _numeric_checked(output[fgm_column], column=fgm_column),
        "fga": _numeric_checked(output[fga_column], column=fga_column),
        "fg3m": _numeric_checked(output[fg3m_column], column=fg3m_column),
        "fta": _numeric_checked(output[fta_column], column=fta_column),
    }
    eligible = pd.concat(components, axis=1).notna().all(axis=1)
    sums = {
        name: _group_sum(output, series.where(eligible), groups)
        for name, series in components.items()
    }
    league_ts_denominator = 2 * (sums["fga"] + 0.44 * sums["fta"])
    league_efg_denominator = sums["fga"]
    league_ts = (sums["pts"] / league_ts_denominator).where(league_ts_denominator.gt(0))
    league_efg = ((sums["fgm"] + 0.5 * sums["fg3m"]) / league_efg_denominator).where(
        league_efg_denominator.gt(0)
    )
    output["league_true_shooting_pct"] = league_ts.astype("Float64")
    output["league_effective_field_goal_pct"] = league_efg.astype("Float64")
    output["true_shooting_pct_above_league"] = (
        output["true_shooting_pct"] - output["league_true_shooting_pct"]
    ).astype("Float64")
    output["effective_field_goal_pct_above_league"] = (
        output["effective_field_goal_pct"] - output["league_effective_field_goal_pct"]
    ).astype("Float64")
    output["true_shooting_index"] = (
        100 * output["true_shooting_pct"] / output["league_true_shooting_pct"]
    ).where(output["league_true_shooting_pct"].gt(0)).astype("Float64")
    output["effective_field_goal_index"] = (
        100 * output["effective_field_goal_pct"] / output["league_effective_field_goal_pct"]
    ).where(output["league_effective_field_goal_pct"].gt(0)).astype("Float64")
    output["ts_plus"] = output["true_shooting_index"]
    output["efg_plus"] = output["effective_field_goal_index"]
    return output


def add_possession_adjusted_stats(
    frame: pd.DataFrame,
    stat_columns: Sequence[str] | None = None,
    *,
    possessions_column: str = "possessions",
    per: float = 100.0,
    as_of: str | date | datetime | pd.Timestamp | None = None,
    date_column: str = "game_date",
) -> pd.DataFrame:
    """Add per-possession rates only where a positive denominator is known."""

    if per <= 0:
        raise ValueError("per must be positive")
    output = normalize_dtypes(frame)
    if as_of is not None:
        output = filter_as_of(output, as_of, date_column=date_column)
    denominator_name = _snake_case(possessions_column)
    if denominator_name == "possessions" and denominator_name not in output and "poss" in output:
        denominator_name = "poss"
    _require_columns(output, [denominator_name], name="frame")
    denominator = _numeric_checked(output[denominator_name], column=denominator_name)
    valid_denominator = denominator.gt(0)
    output["possessions_valid"] = valid_denominator.astype("boolean")

    if stat_columns is None:
        candidates = (
            "points",
            "pts",
            "ast",
            "reb",
            "oreb",
            "dreb",
            "stl",
            "blk",
            "tov",
            "plus_minus",
        )
        selected = [column for column in candidates if column in output]
    else:
        selected = [_snake_case(column) for column in stat_columns]
        _require_columns(output, selected, name="frame")
    if not selected:
        raise ValueError("no statistic columns were selected for possession adjustment")

    suffix_number = f"{per:g}".replace(".", "_")
    for column in selected:
        numerator = _numeric_checked(output[column], column=column)
        output[f"{column}_per_{suffix_number}_possessions"] = (
            per * numerator / denominator
        ).where(valid_denominator & numerator.notna()).astype("Float64")
    return output


def _canonical_lineup_columns(frame: pd.DataFrame) -> pd.DataFrame:
    aliases: dict[str, str] = {
        "offense_team_id": "offensive_team_id",
        "defense_team_id": "defensive_team_id",
        "is_valid": "valid",
        "possession_count": "possessions",
        "exposure": "exposure_seconds",
    }
    for side, short in (("offense", "off"), ("offensive", "off"), ("defense", "def"), ("defensive", "def")):
        for number in range(1, 6):
            aliases[f"{side}_player_{number}"] = f"{short}_player_{number}"
    return standardize_columns(frame, aliases=aliases)


def validate_lineup_observations(
    frame: pd.DataFrame,
    *,
    valid_player_ids: Iterable[int] | None = None,
) -> pd.DataFrame:
    """Annotate RAPM observations with deterministic lineup validity reasons."""

    output = _canonical_lineup_columns(frame)
    required = [
        "game_id",
        "observation_id",
        "offensive_team_id",
        "defensive_team_id",
        "points",
        "possessions",
        *[f"off_player_{number}" for number in range(1, 6)],
        *[f"def_player_{number}" for number in range(1, 6)],
    ]
    _require_columns(output, required, name="lineup observations")
    output = normalize_dtypes(output)
    allowed = None if valid_player_ids is None else {int(value) for value in valid_player_ids}
    reasons: list[list[str]] = [[] for _ in range(len(output))]

    if "invalid_reason" in output:
        for position, value in enumerate(output["invalid_reason"].tolist()):
            if pd.notna(value) and str(value).strip():
                reasons[position].extend(
                    item.strip() for item in str(value).split(";") if item.strip()
                )
    if "valid" in output:
        for position, value in enumerate(output["valid"].tolist()):
            if pd.notna(value) and not bool(value):
                reasons[position].append("source_marked_invalid")

    duplicated_ids = output.duplicated(["game_id", "observation_id"], keep=False)
    offensive_columns = [f"off_player_{number}" for number in range(1, 6)]
    defensive_columns = [f"def_player_{number}" for number in range(1, 6)]
    for position, (_, row) in enumerate(output.iterrows()):
        def add(reason: str) -> None:
            if reason not in reasons[position]:
                reasons[position].append(reason)

        if pd.isna(row["game_id"]):
            add("missing_game_id")
        if pd.isna(row["observation_id"]) or not str(row["observation_id"]).strip():
            add("missing_observation_id")
        elif bool(duplicated_ids.iloc[position]):
            add("duplicate_observation_id")

        offense_team = row["offensive_team_id"]
        defense_team = row["defensive_team_id"]
        if pd.isna(offense_team) or int(offense_team) <= 0:
            add("invalid_offensive_team_id")
        if pd.isna(defense_team) or int(defense_team) <= 0:
            add("invalid_defensive_team_id")
        if pd.notna(offense_team) and pd.notna(defense_team) and int(offense_team) == int(defense_team):
            add("same_offensive_and_defensive_team")

        offense = [row[column] for column in offensive_columns]
        defense = [row[column] for column in defensive_columns]
        if any(pd.isna(value) for value in offense):
            add("missing_offensive_player")
        if any(pd.isna(value) for value in defense):
            add("missing_defensive_player")
        offense_ids = [int(value) for value in offense if pd.notna(value)]
        defense_ids = [int(value) for value in defense if pd.notna(value)]
        if any(value <= 0 for value in offense_ids):
            add("invalid_offensive_player_id")
        if any(value <= 0 for value in defense_ids):
            add("invalid_defensive_player_id")
        if len(offense_ids) == 5 and len(set(offense_ids)) != 5:
            add("duplicate_offensive_player")
        if len(defense_ids) == 5 and len(set(defense_ids)) != 5:
            add("duplicate_defensive_player")
        if set(offense_ids) & set(defense_ids):
            add("player_on_both_teams")
        if allowed is not None:
            if any(value not in allowed for value in offense_ids):
                add("unknown_offensive_player")
            if any(value not in allowed for value in defense_ids):
                add("unknown_defensive_player")

        points = row["points"]
        if pd.isna(points) or float(points) < 0:
            add("invalid_points")
        possessions = row["possessions"]
        if pd.isna(possessions) or float(possessions) < 0:
            add("invalid_possessions")
        if "exposure_seconds" in output:
            exposure = row["exposure_seconds"]
            if pd.notna(exposure) and float(exposure) < 0:
                add("negative_exposure")

    output["valid"] = pd.Series([not value for value in reasons], dtype="boolean")
    output["invalid_reason"] = pd.Series(
        [";".join(value) if value else pd.NA for value in reasons], dtype="string"
    )
    output.attrs["validation_summary"] = {
        "rows": len(output),
        "valid_rows": int(output["valid"].sum()),
        "invalid_rows": int((~output["valid"]).sum()),
    }
    return output


__all__ = [
    "add_league_relative_shooting",
    "add_possession_adjusted_stats",
    "combine_seasons",
    "duplicate_rows",
    "filter_as_of",
    "merge_player_stats",
    "missing_value_report",
    "normalize_dtypes",
    "resolve_traded_player_rows",
    "standardize_columns",
    "validate_lineup_observations",
]
