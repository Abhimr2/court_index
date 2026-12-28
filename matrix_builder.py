"""Prepare complete Phase 1 possessions for a sparse, two-way RAPM model."""

from collections.abc import Iterable, Mapping
from numbers import Integral

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csr_matrix

from lineup_collection import PLAYER_COLUMNS


def _require_columns(frame: pd.DataFrame, columns: Iterable[str]) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing possession columns: {', '.join(missing)}")
    if not frame.columns.is_unique:
        raise ValueError("Possession column names must be unique")


def _numbers(column: pd.Series) -> np.ndarray:
    """Represent missing, boolean, and malformed values as NaN for validation."""
    if pd.api.types.is_bool_dtype(column) or pd.api.types.is_datetime64_any_dtype(column):
        return np.full(len(column), np.nan)
    if pd.api.types.is_object_dtype(column):
        column = column.mask(column.map(lambda x: isinstance(x, (bool, np.bool_))))
    return pd.to_numeric(column, errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _valid_ids(values: np.ndarray) -> np.ndarray:
    # All NBA player/team IDs fit exactly in this range of float64 integers.
    return (values > 0) & (values < 2**53) & (values == np.floor(values))


def _lineup_array(possessions: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Validate all ten slots together to catch duplicates across teams too."""
    _require_columns(possessions, PLAYER_COLUMNS)
    players = np.column_stack([_numbers(possessions[col]) for col in PLAYER_COLUMNS])
    unique = np.all(np.diff(np.sort(players, axis=1), axis=1) > 0, axis=1)
    return players, _valid_ids(players).all(axis=1) & unique


def filter_possessions(
    possessions: pd.DataFrame, *, valid_player_ids: Iterable[int] | None = None
) -> pd.DataFrame:
    """Keep one complete, unambiguous row per possession and audit exclusions.

    Count all segments before inspecting validity. A valid final segment can
    still share its possession with an invalid or zero-exposure earlier stint.
    Each excluded row gets one primary reason in attrs["exclusions"]["reasons"].
    """
    keys = ["game_id", "observation_id", "possession_id"]
    _require_columns(possessions, [*keys, "valid", "observation_type", "possessions", "points"])
    frame = possessions.reset_index(drop=True)
    identifiers = frame[keys].astype("string").apply(lambda col: col.str.strip())
    missing = identifiers.fillna("").eq("").any(axis=1)
    repeated = identifiers.duplicated(["game_id", "observation_id"], keep=False)
    group = ["game_id", "possession_id"]
    split = identifiers.duplicated(group, keep=False) & ~identifiers[group].fillna("").eq("").any(axis=1)

    reasons = pd.Series(pd.NA, index=frame.index, dtype="string")

    def exclude(mask: pd.Series | np.ndarray, reason: str) -> None:
        reasons.loc[reasons.isna() & mask] = reason

    exclude(missing, "missing_identifier")
    exclude(repeated, "duplicate_observation")
    exclude(split, "split_possession")
    exclude(~frame["valid"].eq(True).fillna(False), "invalid_source")
    if "invalid_reason" in frame:
        exclude(frame["invalid_reason"].astype("string").fillna("").str.strip().ne(""), "invalid_source")
    exclude(~frame["observation_type"].eq("possession").fillna(False), "not_possession")
    counts = _numbers(frame["possessions"])
    exclude(counts != 1, "invalid_possession_count")
    points = _numbers(frame["points"])
    exclude(~np.isfinite(points) | (points < 0) | (points != np.floor(points)), "invalid_points")
    if "game_date" in frame:
        dates = pd.to_datetime(frame["game_date"], errors="coerce", utc=True)
        exclude(dates.isna(), "invalid_game_date")
    teams = ["offensive_team_id", "defensive_team_id"]
    has_teams = any(col in frame for col in teams)
    if has_teams:
        _require_columns(frame, teams)
        offense, defense = (_numbers(frame[col]) for col in teams)
        exclude(~_valid_ids(offense) | ~_valid_ids(defense) | (offense == defense), "invalid_teams")

    players, valid_lineups = _lineup_array(frame)
    exclude(~valid_lineups, "invalid_lineup")
    if valid_player_ids is not None:
        known = np.isin(players, list(valid_player_ids)).all(axis=1)
        exclude(~known, "unknown_player_id")

    # Carry the validated numbers forward so text counts cannot concatenate
    # during aggregation and equivalent IDs share the same group.
    keep = reasons.isna().to_numpy()
    filtered = frame.loc[keep].reset_index(drop=True)
    filtered["points"] = points[keep]
    filtered["possessions"] = counts[keep]
    for i, column in enumerate(PLAYER_COLUMNS):
        filtered[column] = pd.array(players[keep, i], dtype="Int64")
    if has_teams:
        filtered[teams[0]] = pd.array(offense[keep], dtype="Int64")
        filtered[teams[1]] = pd.array(defense[keep], dtype="Int64")
    filtered.attrs["exclusions"] = {
        "input_rows": len(frame),
        "eligible_rows": len(filtered),
        "excluded_rows": len(frame) - len(filtered),
        "reasons": {key: int(count) for key, count in reasons.value_counts().items()},
        "split_possessions": len(identifiers.loc[split, group].drop_duplicates()),
        "split_rows": int(split.sum()),
    }
    return filtered


def create_player_index(possessions: pd.DataFrame) -> dict[int, int]:
    """Give each player a stable zero-based position in sorted ID order."""
    player_array, valid = _lineup_array(possessions)
    if not valid.all():
        raise ValueError("Each lineup must contain ten distinct positive integer player IDs")
    sorted_ids = np.unique(player_array)
    return {int(player_id): index for index, player_id in enumerate(sorted_ids)}


def build_design_matrix(
    possessions: pd.DataFrame, player_index: Mapping[int, int]
) -> csr_matrix:
    """Encode each lineup in the supplied index, using +1 offense and -1 defense.

    An evaluation caller can append unseen players to the training index and
    assign their new offensive and defensive coefficients zero centered impact.
    """
    num_players = len(player_index)
    num_possessions = len(possessions)
    if any(isinstance(x, bool) or not isinstance(x, Integral)
           for x in (*player_index.keys(), *player_index.values())):
        raise ValueError("Player index keys and positions must be integers")
    if any(pid <= 0 for pid in player_index) or set(player_index.values()) != set(range(num_players)):
        raise ValueError("Player index must map positive IDs to unique positions from 0 to N-1")

    players, valid = _lineup_array(possessions)
    if not valid.all():
        raise ValueError("Each lineup must contain ten distinct positive integer player IDs")
    # Use just ten entries per observation, independent of the league's size.
    ordered_ids = sorted(player_index, key=player_index.get)
    cols = pd.Index(ordered_ids).get_indexer(players.ravel()).reshape(-1, 10)
    if (cols < 0).any():
        unknown = np.unique(players[cols < 0]).astype(int).tolist()
        raise ValueError(f"Unknown player IDs in design matrix: {unknown}")
    cols[:, 5:] += num_players
    rows = np.repeat(np.arange(num_possessions), 10)
    values = np.tile([1.0] * 5 + [-1.0] * 5, num_possessions)
    X = coo_matrix(
        (values, (rows, cols.ravel())),
        shape=(num_possessions, 2 * num_players),
    )
    return X.tocsr()


def build_target_vector(possessions: pd.DataFrame) -> np.ndarray:
    """Convert points to points per 100 possessions, preserving zero scores."""
    _require_columns(possessions, ["points"])
    points = _numbers(possessions["points"])
    if not np.isfinite(points).all() or (points < 0).any():
        raise ValueError("Points must be finite and non-negative")
    counts = build_sample_weights(possessions)
    return (points / counts) * 100


def build_sample_weights(possessions: pd.DataFrame) -> np.ndarray:
    """Weight each observation by its positive possession count."""
    _require_columns(possessions, ["possessions"])
    weights = _numbers(possessions["possessions"])
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Possession counts must be finite and positive")
    return weights


if __name__ == "__main__":
    sample = pd.DataFrame(
        [
            [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
            [60, 70, 80, 90, 100, 10, 20, 30, 40, 50],
            [10, 20, 30, 40, 110, 60, 70, 80, 90, 100],
        ],
        columns=PLAYER_COLUMNS,
    )
    sample["game_id"] = "example"
    sample["observation_id"] = ["o1", "o2", "o3"]
    sample["possession_id"] = ["p1", "p2", "p3"]
    sample["points"] = [3, 2, 0]
    sample["possessions"] = [1, 1, 1]
    sample["valid"] = [True, True, True]
    sample["observation_type"] = "possession"

    filtered = filter_possessions(sample)
    player_index = create_player_index(filtered)
    X = build_design_matrix(filtered, player_index)
    y = build_target_vector(filtered)
    weights = build_sample_weights(filtered)
    print("Matrix shape:", X.shape)
    print("Nonzero entries:", X.nnz)
    print("Design matrix:")
    print(X.toarray())  # Only display this tiny three-row example as a dense table.
    print("Target vector:", y)
    print("Sample weights:", weights)
