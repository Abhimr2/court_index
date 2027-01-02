from pathlib import Path

import numpy as np
import pandas as pd

from sqlalchemy.orm import Session
from sqlalchemy.dialects.postgresql import insert

from backend.app.models.player import Player
from backend.app.models.player_rating import PlayerRating


RATING_COLUMNS = [
    "player_id",
    "rating_date",
    "season",
    "offensive_rapm",
    "defensive_rapm",
    "total_rapm",
    "offensive_rating",
    "defensive_rating",
    "overall_rating",
    "total_std",
    "rating_lower_bound",
    "rating_upper_bound",
    "games_played",
    "minutes_played",
    "is_provisional",
    "model_version"
]

REQUIRED_COLUMNS = RATING_COLUMNS + [
    "player_name",
    "is_synthetic",
    "dataset_provenance"
]

RATING_KEY = [
    "player_id",
    "rating_date",
    "model_version"
]

def load_ratings(path: Path) -> pd.DataFrame:

    if not path.is_file():
        raise FileNotFoundError(
            f"Ratings file not found: {path}"
        )

    df = pd.read_parquet(path)

    if df.empty:
        raise ValueError("Ratings dataset is empty.")

    return df

def validate_ratings(df: pd.DataFrame) -> None:

    missing_columns = set(REQUIRED_COLUMNS) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError(
            "Required columns contain missing values."
        )

    if df["is_synthetic"].any():
        raise ValueError(
            "Synthetic ratings cannot be imported."
        )

    if not df["dataset_provenance"].eq("real").all():
        raise ValueError(
            "Unexpected dataset provenance."
        )

    if df.duplicated(subset=RATING_KEY).any():
        raise ValueError(
            "Duplicate player/date/version records detected."
        )

    rating_columns = [
        "offensive_rating",
        "defensive_rating",
        "overall_rating",
        "rating_lower_bound",
        "rating_upper_bound"
    ]

    for column in rating_columns:

        if not df[column].between(40, 99).all():
            raise ValueError(
                f"Invalid rating range in {column}."
            )

    numeric_columns = [
        "offensive_rapm",
        "defensive_rapm",
        "total_rapm",
        "total_std",
        "minutes_played",
        "games_played"
    ]

    if not np.isfinite(
        df[numeric_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite numeric values detected.")

    if (df["total_std"] < 0).any():
        raise ValueError("Negative uncertainty detected.")

    if (df["games_played"] < 0).any():
        raise ValueError("Negative games played detected.")

    if (df["minutes_played"] < 0).any():
        raise ValueError("Negative minutes detected.")

    if (df["rating_lower_bound"] > df["overall_rating"]).any():
        raise ValueError("Invalid lower rating bound.")

    if (df["rating_upper_bound"] < df["overall_rating"]).any():
        raise ValueError("Invalid upper rating bound.")

    if not np.allclose(
        df["offensive_rapm"] + df["defensive_rapm"],
        df["total_rapm"],
        atol=1e-5
    ):
        raise ValueError("Inconsistent total RAPM.")

    print("Dataset validation successful!")

def build_player_records(df: pd.DataFrame) -> list[dict]:

    latest_players = (
        df.sort_values("rating_date")
        .drop_duplicates(
            subset="player_id",
            keep="last"
        )
    )

    records = []

    for row in latest_players.itertuples(index=False):

        name = str(row.player_name).strip()

        if not name:
            raise ValueError(
                f"Missing player name for {row.player_id}"
            )

        parts = name.split(maxsplit=1)

        first_name = parts[0]
        last_name = parts[1] if len(parts) > 1 else ""

        records.append({
            "player_id": int(row.player_id),
            "first_name": first_name,
            "last_name": last_name
        })

    return records

def build_rating_records(df: pd.DataFrame) -> list[dict]:

    ratings = df[RATING_COLUMNS].copy()

    ratings["rating_date"] = pd.to_datetime(
        ratings["rating_date"]
    ).dt.date

    if ratings.duplicated(subset=RATING_KEY).any():
        raise ValueError(
            "Duplicate rating keys after date conversion."
        )

    return ratings.to_dict(orient="records")

def upsert_players(
    db: Session,
    records: list[dict],
    batch_size: int = 500
) -> None:

    for start in range(0, len(records), batch_size):

        batch = records[start:start + batch_size]

        statement = insert(Player).values(batch)

        statement = statement.on_conflict_do_nothing(
            index_elements=["player_id"]
        )

        db.execute(statement)

def upsert_ratings(
    db: Session,
    records: list[dict],
    batch_size: int = 500
) -> None:

    for start in range(0, len(records), batch_size):

        batch = records[start:start + batch_size]

        statement = insert(PlayerRating).values(batch)

        update_columns = {
            column: statement.excluded[column]
            for column in RATING_COLUMNS
            if column not in RATING_KEY
        }

        statement = statement.on_conflict_do_update(
            constraint="uq_player_rating_date_version",
            set_=update_columns
        )

        db.execute(statement)

def import_ratings(
    db: Session,
    path: Path
) -> dict:

    df = load_ratings(path)

    validate_ratings(df)

    player_records = build_player_records(df)

    rating_records = build_rating_records(df)

    upsert_players(db, player_records)

    upsert_ratings(db, rating_records)

    return {
        "players_processed": len(player_records),
        "ratings_processed": len(rating_records),
        "snapshots": df["rating_date"].nunique(),
        "earliest_date": df["rating_date"].min().date(),
        "latest_date": df["rating_date"].max().date()
    }