from datetime import date
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rapm import MIN_SIDE_POSSESSIONS
from rating_conversion import (
    BASE_RATING, MAX_RATING, MIN_RATING, RATING_SCALE, calculate_total_impact,
    fit_rating_distribution, generate_court_index_ratings, generate_player_rankings,
    validate_rating_distribution,
)
from utils import build_metadata, read_metadata, save_dataset, validate_season, write_metadata

VERSION = "courtindex-z-v1"
FORMULA = {"base": BASE_RATING, "scale": RATING_SCALE, "min": MIN_RATING, "max": MAX_RATING,
           "rounding": "nearest integer, ties to even", "ddof": 0}
ROLES = ("offensive", "defensive", "overall")
EXPOSURE = ["offensive_possessions", "defensive_possessions"]
RANKS = [f"{role}_rank" for role in ROLES]


def _day(value):
    if not isinstance(value, (str, date, np.datetime64)):
        raise ValueError("Expected a calendar date.")
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tz is not None or stamp != stamp.normalize():
        raise ValueError("Expected a timezone-free calendar date.")
    return stamp


def _digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _prepare(frame, synthetic):
    result = calculate_total_impact(frame)
    if "rating_date" not in result:
        for name in ("date", "observation_date"):
            if name in result:
                result["rating_date"] = result[name]
                break
    required = {"player_id", "rating_date", "season", "is_synthetic", *EXPOSURE}
    if result.empty or not required.issubset(result):
        raise ValueError(f"Expected nonempty rating snapshots. Missing columns: {sorted(required - set(result))}")
    flags = result["is_synthetic"]
    scope = "synthetic" if synthetic else "real"
    if (type(synthetic) is not bool or not pd.api.types.is_bool_dtype(flags) or flags.isna().any()
            or not flags.eq(synthetic).all() or ("dataset_provenance" in result
            and not result["dataset_provenance"].eq(scope).fillna(False).all())):
        raise ValueError("Ratings provenance disagrees with the requested mode.")
    result["dataset_provenance"] = scope
    ids = result["player_id"]
    result["rating_date"] = result["rating_date"].map(_day)
    if (not pd.api.types.is_integer_dtype(ids) or ids.isna().any() or (ids <= 0).any()
            or result.duplicated(["rating_date", "player_id"]).any()):
        raise ValueError("Expected one row per positive integer player ID and date.")
    if "observation_date" in result and (result["observation_date"].map(_day) > result["rating_date"]).any():
        raise ValueError("Observations cannot follow the rating date.")
    for season in result["season"].unique():
        validate_season(season)
    for name in EXPOSURE:
        values = result[name].to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Possession counts must be finite and nonnegative.")
        result[name] = values
    eligible = result[EXPOSURE].min(axis=1).ge(MIN_SIDE_POSSESSIONS)
    if "sample_quality" in result:
        eligible &= result["sample_quality"].eq("standard").fillna(False)
    if "is_provisional" in result:
        eligible &= result["is_provisional"].eq(False).fillna(False)
    result["is_provisional"] = ~eligible
    result["sample_quality"] = np.where(eligible, "standard", "insufficient_data")
    return result


def fit_reference(reference_frame, *, cutoff, synthetic):
    data = _prepare(reference_frame, synthetic)
    cutoff = _day(cutoff)
    day = data["rating_date"].iloc[0]
    if data["rating_date"].nunique() != 1 or data["season"].nunique() != 1 or day >= cutoff:
        raise ValueError("Use a single reference snapshot strictly before the evaluation cutoff.")
    pool = data.loc[~data["is_provisional"]].sort_values("player_id")
    minimum = 2 if synthetic else 25
    if len(pool) < minimum:
        raise ValueError(f"Insufficient eligible reference players: {len(pool)} of {minimum} required.")
    columns = ["player_id", "offensive_rapm", "defensive_rapm", *EXPOSURE]
    reference = {
        "version": VERSION, "formula": FORMULA.copy(), "season": pool["season"].iloc[0],
        "reference_date": day.date().isoformat(), "cutoff": cutoff.date().isoformat(),
        "is_synthetic": synthetic, "dataset_provenance": "synthetic" if synthetic else "real",
        "minimum_possessions_per_side": MIN_SIDE_POSSESSIONS,
        "eligible_players": len(pool), "excluded_players": len(data) - len(pool),
        "population_sha256": _digest(pool[columns].to_dict("records")),
        "distribution": fit_rating_distribution(pool),
    }
    return {**reference, "reference_id": _digest(reference)}


def _check_reference(reference, synthetic):
    if (type(synthetic) is not bool or reference.get("is_synthetic") is not synthetic
            or reference.get("dataset_provenance") != ("synthetic" if synthetic else "real")
            or reference.get("version") != VERSION or reference.get("formula") != FORMULA
            or reference.get("minimum_possessions_per_side") != MIN_SIDE_POSSESSIONS
            or reference.get("eligible_players", 0) < (2 if synthetic else 25)
            or reference.get("reference_id") != _digest({k: v for k, v in reference.items() if k != "reference_id"})):
        raise ValueError("Invalid rating reference provenance, version or checksum.")
    if _day(reference["reference_date"]) >= _day(reference["cutoff"]):
        raise ValueError("Invalid reference cutoff.")


def load_reference(path, *, synthetic=False):
    reference = read_metadata(path)
    _check_reference(reference, synthetic)
    return reference


def _stability(ratings):
    result = {}
    previous = ratings.groupby("player_id", sort=False)["rating_date"].shift()
    earlier = ratings["rating_date"].drop_duplicates()
    adjacent = previous.eq(ratings["rating_date"].map(dict(zip(earlier.iloc[1:], earlier.iloc[:-1], strict=True))))
    for role in ROLES:
        delta = ratings.groupby("player_id", sort=False)[f"{role}_rating"].diff().loc[adjacent].abs()
        result[role] = {
            "consecutive_pairs": len(delta),
            "mean_absolute_change": float(delta.mean()) if len(delta) else None,
            "median_absolute_change": float(delta.median()) if len(delta) else None,
            "max_absolute_change": float(delta.max()) if len(delta) else None,
            "fraction_unchanged": float(delta.eq(0).mean()) if len(delta) else None,
        }
    return result


def rate_history(history_frame, reference, *, synthetic):
    _check_reference(reference, synthetic)
    data = _prepare(history_frame, synthetic)
    if data["rating_date"].min() < _day(reference["cutoff"]):
        raise ValueError("Ratings cannot precede the frozen reference cutoff.")
    if "total_std" not in data:
        raise ValueError("Missing total_std for rating intervals.")
    if {"offensive_std", "defensive_std", "offensive_defensive_covariance"}.issubset(data):
        off, defense, cross = (data[c].to_numpy(dtype=float) for c in
                               ("offensive_std", "defensive_std", "offensive_defensive_covariance"))
        expected = off**2 + defense**2 + 2 * cross
        if ((off < 0).any() or (defense < 0).any() or (abs(cross) > off * defense + 1e-9).any()
                or not np.allclose(expected, data["total_std"].to_numpy(dtype=float) ** 2)):
            raise ValueError("Total uncertainty disagrees with the supplied role covariance.")
    optional = {"player_name": "string", "team": "string", "games_played": "Int64", "minutes_played": "Float64"}
    for name, dtype in optional.items():
        if name not in data or data[name].isna().all():
            data[name] = pd.Series(pd.NA, index=data.index, dtype=dtype)
    for name in ("games_played", "minutes_played"):
        values = data[name].dropna().to_numpy(dtype=float)
        if (not np.isfinite(values).all() or (values < 0).any()
                or (name == "games_played" and (values % 1 != 0).any())):
            raise ValueError(f"Invalid {name}.")
        data[name] = data[name].astype(optional[name])
    # Phase 5 uses a different rating map. Keep the estimated impacts and replace its display fields.
    data = data.drop(columns=["rank", "rating_scale_version", *RANKS], errors="ignore")
    tables, daily = [], []
    for day, snapshot in data.groupby("rating_date", sort=True):
        table, summary = generate_court_index_ratings(snapshot, reference["distribution"])
        eligible = table.loc[~table["is_provisional"]]
        ranks = generate_player_rankings(eligible).set_index("player_id")
        for column in RANKS:
            table[column] = table["player_id"].map(ranks[column]).astype("Int64")
        tables.append(table.sort_values("is_provisional", kind="stable"))
        daily.append({
            "rating_date": day.date().isoformat(), "players": len(table),
            "eligible": len(eligible), "provisional": len(table) - len(eligible),
            "all_ratings": summary.to_dict("records"),
            "eligible_ratings": validate_rating_distribution(eligible).to_dict("records") if len(eligible) else [],
        })
    ratings = pd.concat(tables, ignore_index=True).assign(
        reference_id=reference["reference_id"], rating_scale_version=VERSION,
    )
    report = {
        "reference_id": reference["reference_id"], "is_synthetic": synthetic,
        "dataset_provenance": reference["dataset_provenance"], "version": VERSION,
        "latest": daily[-1], "by_date": daily, "stability": _stability(ratings),
    }
    return ratings, report


def save_ratings(directory, ratings, reference, summary):
    root = Path(directory)
    synthetic = reference["is_synthetic"]
    _check_reference(reference, synthetic)
    if (ratings.empty or summary.get("is_synthetic") is not synthetic
            or summary.get("reference_id") != reference["reference_id"]
            or not ratings["reference_id"].eq(reference["reference_id"]).fillna(False).all()
            or not ratings["is_synthetic"].eq(synthetic).fillna(False).all()
            or not ratings["dataset_provenance"].eq(reference["dataset_provenance"]).fillna(False).all()
            or (("real" if synthetic else "synthetic") in root.parts)):
        raise ValueError("Rating output scope or frozen reference mismatch.")
    files = {"reference": root / "reference.json", "distribution": root / "distribution.json",
             "parquet": root / "ratings.parquet", "csv": root / "ratings_export.csv"}
    if files["reference"].exists() and load_reference(files["reference"], synthetic=synthetic) != reference:
        raise ValueError("A different reference already exists in this directory. Use a new versioned directory.")
    write_metadata(files["reference"], reference)
    for key in ("parquet", "csv"):
        meta = build_metadata(dataset="court-index-ratings-synthetic" if synthetic else "court-index-ratings",
                              source=VERSION, frame=ratings)
        save_dataset(ratings, files[key], metadata={
            **meta, "is_synthetic": synthetic, "dataset_provenance": reference["dataset_provenance"],
            "reference_id": reference["reference_id"], "reference_date": reference["reference_date"],
        })
    write_metadata(files["distribution"], summary)
    return {key: str(path.resolve()) for key, path in files.items()}
