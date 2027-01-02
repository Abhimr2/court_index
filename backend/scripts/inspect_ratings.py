from pathlib import Path

import json
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[2]

RATINGS_DIR = (
    ROOT_DIR
    / "outputs"
    / "ratings"
    / "real"
    / "2de144cb08ba"
)


def inspect_ratings():

    ratings_path = RATINGS_DIR / "ratings.parquet"

    if not ratings_path.exists():
        raise FileNotFoundError(ratings_path)

    df = pd.read_parquet(ratings_path)

    print("\nDATASET SHAPE")
    print(df.shape)

    print("\nCOLUMN NAMES")
    print(df.columns.tolist())

    print("\nDATA TYPES")
    print(df.dtypes.to_string())

    print("\nFIRST THREE RECORDS")
    print(df.head(3).T.to_string())

    print("\nMISSING VALUES")
    print(df.isna().sum().to_string())

    print("\nDUPLICATE ROWS")
    print(df.duplicated().sum())

    if "player_id" in df.columns:

        print("\nUNIQUE PLAYERS")
        print(df["player_id"].nunique())

    if "rating_date" in df.columns:

        print("\nRATING SNAPSHOTS")
        print(df["rating_date"].value_counts().sort_index())

    if "overall_rating" in df.columns:

        print("\nRATING STATISTICS")
        print(df["overall_rating"].describe())

    metadata_path = RATINGS_DIR / "ratings.metadata.json"

    if metadata_path.exists():

        with metadata_path.open(encoding="utf-8") as file:
            metadata = json.load(file)

        print("\nMETADATA KEYS")
        print(list(metadata.keys()))

    return df


if __name__ == "__main__":
    inspect_ratings()