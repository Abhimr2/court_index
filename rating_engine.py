"""Map RAPM to the provisional, uncalibrated CourtIndex display scale."""

from decimal import Decimal, ROUND_HALF_UP
import math
from numbers import Real

import numpy as np
import pandas as pd


RATING_SCALE_VERSION = "provisional-uncalibrated-v1"
ANCHORS = (
    (-8, 40), (-6, 50), (-4, 60), (-2, 70), (0, 78),
    (2, 85), (4, 90), (6, 94), (8, 97), (10, 99),
)


def impact_to_overall(impact: float) -> int:
    """Interpolate between adjacent anchors and round half points upward."""
    if isinstance(impact, bool) or not isinstance(impact, Real) or not math.isfinite(impact):
        raise ValueError("Total RAPM must be a finite number.")

    if impact <= ANCHORS[0][0]:
        return ANCHORS[0][1]
    for (low, start), (high, end) in zip(ANCHORS, ANCHORS[1:]):
        if impact <= high:
            # Decimal keeps a value like -7.9 exactly on the 40.5 midpoint.
            fraction = (Decimal(str(impact)) - low) / (high - low)
            rating = start + fraction * (end - start)
            return int(rating.to_integral_value(rounding=ROUND_HALF_UP))
    return ANCHORS[-1][1]


def generate_player_ratings(rapm_results: pd.DataFrame) -> pd.DataFrame:
    """Keep the original impact estimates and explicitly flag missing evidence."""
    if "total_rapm" not in rapm_results:
        raise ValueError("Player results require total_rapm.")
    ratings = rapm_results.copy()
    ratings["overall_rating"] = ratings["total_rapm"].map(impact_to_overall).astype("int64")
    ratings["rating_scale_version"] = RATING_SCALE_VERSION
    if "sample_quality" in ratings:
        quality = ratings["sample_quality"].astype("string").fillna("insufficient_data")
        ratings["sample_quality"] = quality.mask(quality.str.strip().eq(""), "insufficient_data")
    else:
        ratings["sample_quality"] = "insufficient_data"
    return ratings


def rank_players(ratings: pd.DataFrame) -> pd.DataFrame:
    """Rank by unrounded RAPM with ascending player ID breaking exact ties."""
    if not {"player_id", "total_rapm"}.issubset(ratings):
        raise ValueError("Ranking requires player_id and total_rapm.")
    ids = ratings["player_id"]
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError("Ranking requires one row per player ID.")
    if not ratings.empty and not pd.api.types.is_numeric_dtype(ratings["total_rapm"]):
        raise ValueError("Ranking requires numeric total RAPM values.")
    if not np.isfinite(ratings["total_rapm"].to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError("Ranking requires finite total RAPM values.")
    ranked = ratings.sort_values(
        ["total_rapm", "player_id"], ascending=[False, True], ignore_index=True
    )
    ranked["rank"] = range(1, len(ranked) + 1)
    return ranked
