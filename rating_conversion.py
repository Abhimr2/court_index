from numbers import Real

import numpy as np
import pandas as pd

from scipy.stats import norm


MIN_RATING = 40
MAX_RATING = 99

BASE_RATING = 75
RATING_SCALE = 8


def _finite_number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and np.isfinite(value)


def calculate_total_impact(player_ratings):

    if not isinstance(player_ratings, pd.DataFrame) or not player_ratings.columns.is_unique:
        raise ValueError("Expected a ratings table with unique column names.")
    ratings = player_ratings.copy()

    required_columns = [
        "offensive_rapm",
        "defensive_rapm"
    ]

    for column in required_columns:

        if column not in ratings.columns:
            raise ValueError(f"Missing column: {column}")

        if pd.api.types.is_bool_dtype(ratings[column]):
            raise ValueError(f"Invalid values in {column}")
        ratings[column] = ratings[column].astype(float)

        if not np.isfinite(ratings[column]).all():
            raise ValueError(f"Invalid values in {column}")

    ratings["total_rapm"] = (
        ratings["offensive_rapm"]
        + ratings["defensive_rapm"]
    )
    if not np.isfinite(ratings["total_rapm"]).all():
        raise ValueError("Total impact must be finite.")

    return ratings

def fit_rating_distribution(player_ratings):

    ratings = calculate_total_impact(player_ratings)

    if ratings.empty:
        raise ValueError("Player ratings cannot be empty.")

    columns = {
        "offense": "offensive_rapm",
        "defense": "defensive_rapm",
        "overall": "total_rapm"
    }

    distribution = {}

    for category, column in columns.items():

        values = ratings[column].to_numpy(dtype=float)

        mean = np.mean(values)
        std = np.std(values, ddof=0)

        if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
            raise ValueError(
                f"Invalid standard deviation for {category}."
            )

        distribution[category] = {
            "mean": float(mean),
            "std": float(std)
        }

    return distribution

def calculate_z_scores(values, mean, std):

    values = np.asarray(values, dtype=float)

    if not _finite_number(mean):
        raise ValueError("Mean must be finite.")

    if not _finite_number(std) or std <= 0:
        raise ValueError("Standard deviation must be positive.")

    if not np.isfinite(values).all():
        raise ValueError("Values must be finite.")

    z_scores = (values - mean) / std

    return z_scores

def convert_to_rating(
    z_scores,
    base_rating=BASE_RATING,
    rating_scale=RATING_SCALE,
    min_rating=MIN_RATING,
    max_rating=MAX_RATING
):

    z_scores = np.asarray(z_scores, dtype=float)

    if not np.isfinite(z_scores).all():
        raise ValueError("Z-scores must be finite.")

    if not _finite_number(base_rating):
        raise ValueError("Base rating must be finite.")

    if not _finite_number(rating_scale) or rating_scale <= 0:
        raise ValueError("Rating scale must be positive.")

    if (not all(_finite_number(x) and float(x).is_integer() for x in (min_rating, max_rating))
            or min_rating >= max_rating):
        raise ValueError("Invalid rating boundaries.")

    # Apply linear transformation
    ratings = base_rating + rating_scale * z_scores

    # Enforce rating boundaries
    ratings = np.clip(
        ratings,
        min_rating,
        max_rating
    )

    # Round to integer ratings
    ratings = np.rint(ratings).astype(int)

    return ratings

def calculate_component_ratings(
    player_ratings,
    distribution
):

    ratings = calculate_total_impact(player_ratings)

    components = {
        "offense": ("offensive_rapm", "offensive_rating"),
        "defense": ("defensive_rapm", "defensive_rating"),
        "overall": ("total_rapm", "overall_rating")
    }

    for category, (impact_column, rating_column) in components.items():

        mean = distribution[category]["mean"]
        std = distribution[category]["std"]

        z_scores = calculate_z_scores(
            ratings[impact_column],
            mean,
            std
        )

        ratings[f"{category}_z_score"] = z_scores

        ratings[rating_column] = convert_to_rating(
            z_scores
        )

    return ratings

def calculate_rating_intervals(
    player_ratings,
    distribution,
    confidence_level=0.95
):

    ratings = player_ratings.copy()

    if "total_std" not in ratings.columns:
        raise ValueError("Missing total_std column.")

    if not _finite_number(confidence_level) or not 0 < confidence_level < 1:
        raise ValueError("Invalid confidence level.")

    total_std = ratings["total_std"].to_numpy(dtype=float)

    if not np.isfinite(total_std).all() or np.any(total_std < 0):
        raise ValueError("Invalid total standard deviations.")

    # Calculate critical z-score
    critical_value = norm.isf((1 - confidence_level) / 2)

    # Calculate impact interval boundaries
    lower_impact = (
        ratings["total_rapm"] - critical_value * total_std
    )

    upper_impact = (
        ratings["total_rapm"] + critical_value * total_std
    )

    mean = distribution["overall"]["mean"]
    std = distribution["overall"]["std"]

    # Convert impact boundaries into standardized values
    lower_z = calculate_z_scores(
        lower_impact,
        mean,
        std
    )

    upper_z = calculate_z_scores(
        upper_impact,
        mean,
        std
    )

    # Convert standardized values into ratings
    ratings["rating_lower_bound"] = convert_to_rating(lower_z)

    ratings["rating_upper_bound"] = convert_to_rating(upper_z)

    ratings["rating_interval_width"] = (
        ratings["rating_upper_bound"]
        - ratings["rating_lower_bound"]
    )

    return ratings

def generate_player_rankings(player_ratings):

    ratings = player_ratings.copy()

    if "player_id" not in ratings or not pd.api.types.is_integer_dtype(ratings["player_id"]):
        raise ValueError("Rankings require integer player IDs.")
    if ratings["player_id"].isna().any() or ratings["player_id"].le(0).any():
        raise ValueError("Rankings require positive player IDs.")
    if ratings["player_id"].duplicated().any():
        raise ValueError("Duplicate player IDs detected.")

    # Rank players using unrounded impact
    ratings["overall_rank"] = (
        ratings["total_rapm"]
        .rank(ascending=False, method="min")
        .astype(int)
    )

    ratings["offensive_rank"] = (
        ratings["offensive_rapm"]
        .rank(ascending=False, method="min")
        .astype(int)
    )

    ratings["defensive_rank"] = (
        ratings["defensive_rapm"]
        .rank(ascending=False, method="min")
        .astype(int)
    )

    # Sort from highest impact to lowest
    ratings = ratings.sort_values(
        ["total_rapm", "player_id"],
        ascending=[False, True]
    ).reset_index(drop=True)

    return ratings

def validate_rating_distribution(player_ratings):

    rating_columns = [
        "offensive_rating",
        "defensive_rating",
        "overall_rating"
    ]

    if player_ratings.empty:
        raise ValueError("Player ratings cannot be empty.")

    summary = []

    for column in rating_columns:

        values = player_ratings[column]

        if values.isna().any():
            raise ValueError(f"Missing values in {column}")

        if not values.between(MIN_RATING, MAX_RATING).all():
            raise ValueError(f"Invalid ratings in {column}")

        percentiles = values.quantile([.01, .05, .10, .25, .50, .75, .90, .95, .99])
        summary.append({
            "rating_type": column,
            "players": len(values),
            **{f"p{round(p * 100):02d}": float(value) for p, value in percentiles.items()},
            "boundary_fraction": float(values.isin([MIN_RATING, MAX_RATING]).mean()),
            "mean": values.mean(),
            "std": values.std(ddof=0),
            "median": values.median(),
            "min": values.min(),
            "max": values.max(),
            "players_90_plus": (values >= 90).sum(),
            "players_95_plus": (values >= 95).sum(),
            "players_99": (values == 99).sum(),
            "players_40": (values == 40).sum()
        })

    return pd.DataFrame(summary)

def generate_court_index_ratings(
    player_ratings,
    distribution,
    confidence_level=0.95
):

    ratings = calculate_component_ratings(
        player_ratings,
        distribution
    )

    ratings = calculate_rating_intervals(
        ratings,
        distribution,
        confidence_level=confidence_level
    )

    ratings = generate_player_rankings(ratings)

    summary = validate_rating_distribution(ratings)

    return ratings, summary

if __name__ == "__main__":

    # Test individual rating conversions
    test_z_scores = np.array([
        -5.0, -3.0, -2.0, -1.0,
        0.0, 1.0, 2.0, 3.0, 5.0
    ])

    test_ratings = convert_to_rating(test_z_scores)

    print("Test ratings:")
    print(test_ratings)

    assert np.array_equal(
        test_ratings,
        [40, 51, 59, 67, 75, 83, 91, 99, 99]
    )

    # Test historical distribution fitting
    reference_players = pd.DataFrame({
        "offensive_rapm": [-2.0, -2.0, 2.0, 2.0],
        "defensive_rapm": [-1.5, 1.5, -1.5, 1.5]
    })

    distribution = fit_rating_distribution(
        reference_players
    )

    print("\nReference distribution:")
    print(distribution)

    assert np.isclose(
        distribution["overall"]["mean"], 0.0
    )

    assert np.isclose(
        distribution["overall"]["std"], 2.5
    )

    # Synthetic player dataset
    player_ratings = pd.DataFrame({

        "player_id": [
            101, 102, 103, 104, 105,
            106, 107, 108, 109, 110
        ],

        "player_name": [
            "Player A",
            "Player B",
            "Player C",
            "Player D",
            "Player E",
            "Player F",
            "Player G",
            "Player H",
            "Player I",
            "Player J"
        ],

        "offensive_rapm": [
            6.5, 5.5, 4.0, 2.5, 1.5,
            0.0, -1.0, -2.0, -4.0, -7.0
        ],

        "defensive_rapm": [
            1.5, 1.5, 1.0, 1.5, 0.5,
            0.0, -0.5, -1.0, -2.0, -5.0
        ],

        "total_std": [
            0.4, 0.5, 0.6, 0.7, 0.8,
            0.9, 1.0, 1.2, 1.5, 2.0
        ]
    })

    # Generate Court Index ratings
    ratings, summary = generate_court_index_ratings(
        player_ratings,
        distribution
    )

    print("\nCourt Index Player Ratings:")

    print(
        ratings[
            [
                "overall_rank",
                "player_name",
                "offensive_rating",
                "defensive_rating",
                "overall_rating",
                "total_rapm",
                "rating_lower_bound",
                "rating_upper_bound"
            ]
        ].to_string(index=False)
    )

    print("\nRating Distribution Summary:")

    print(
        summary.round(2).to_string(index=False)
    )

    # Verify rating conversion
    expected_ratings = [
        99, 97, 91, 88, 81,
        75, 70, 65, 56, 40
    ]

    assert np.array_equal(
        ratings["overall_rating"].to_numpy(),
        expected_ratings
    )

    # Verify rating boundaries
    assert ratings["overall_rating"].between(40, 99).all()

    # Verify ranking order
    assert ratings["total_rapm"].is_monotonic_decreasing

    # Verify uncertainty intervals
    assert (
        ratings["rating_lower_bound"]
        <= ratings["overall_rating"]
    ).all()

    assert (
        ratings["rating_upper_bound"]
        >= ratings["overall_rating"]
    ).all()

    # Verify highest and lowest ratings
    assert ratings.iloc[0]["overall_rating"] == 99
    assert ratings.iloc[-1]["overall_rating"] == 40

    print("\nAll rating conversion assertions passed!")
