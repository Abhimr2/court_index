from numbers import Integral, Real

import numpy as np
import pandas as pd

from evaluation import evaluate_predictions

def get_player_impacts(player_ratings, lineup):

    if len(lineup) != 5:
        raise ValueError("A lineup must contain exactly five players.")

    if any(isinstance(p, bool) or not isinstance(p, Integral) or p <= 0 for p in lineup):
        raise ValueError("Lineup IDs must be positive integers.")
    if len(set(lineup)) != 5:
        raise ValueError("A lineup cannot contain duplicate players.")

    ratings = player_ratings.set_index("player_id")

    if not ratings.index.is_unique:
        raise ValueError("Duplicate player IDs detected.")

    missing_players = set(lineup) - set(ratings.index)

    if missing_players:
        raise ValueError(f"Missing players: {missing_players}")

    impacts = ratings.loc[
        list(lineup),
        ["offensive_rapm", "defensive_rapm"]
    ].astype(float)

    if not np.isfinite(impacts.to_numpy()).all():
        raise ValueError("Player impacts must be finite.")

    return impacts

def calculate_lineup_offense(player_impacts):

    offensive_impact = player_impacts[
        "offensive_rapm"
    ].sum()

    return float(offensive_impact)

def calculate_lineup_defense(player_impacts):

    defensive_impact = player_impacts[
        "defensive_rapm"
    ].sum()

    return float(defensive_impact)

def predict_net_rating(offensive_rating, defensive_rating):

    return offensive_rating - defensive_rating

def predict_matchup(
    player_ratings,
    lineup_a,
    lineup_b,
    league_average=115.0
):

    if isinstance(league_average, bool) or not isinstance(league_average, Real) or not np.isfinite(league_average):
        raise ValueError("Expected a finite scoring intercept.")
    # Prevent players from appearing on both teams
    if set(lineup_a) & set(lineup_b):
        raise ValueError("Opposing lineups cannot share players.")

    # Retrieve individual player impacts
    impacts_a = get_player_impacts(player_ratings, lineup_a)
    impacts_b = get_player_impacts(player_ratings, lineup_b)

    # Calculate lineup A's impact
    offense_a = calculate_lineup_offense(impacts_a)
    defense_a = calculate_lineup_defense(impacts_a)

    # Calculate lineup B's impact
    offense_b = calculate_lineup_offense(impacts_b)
    defense_b = calculate_lineup_defense(impacts_b)

    # Predict scoring efficiency
    offensive_rating_a = league_average + offense_a - defense_b

    offensive_rating_b = league_average + offense_b - defense_a

    # Calculate net ratings
    net_rating_a = predict_net_rating(
        offensive_rating_a,
        offensive_rating_b
    )

    net_rating_b = -net_rating_a

    return {
        "team_a_offensive_rating": offensive_rating_a,
        "team_a_defensive_rating": offensive_rating_b,
        "team_a_net_rating": net_rating_a,

        "team_b_offensive_rating": offensive_rating_b,
        "team_b_defensive_rating": offensive_rating_a,
        "team_b_net_rating": net_rating_b
    }

def predict_expected_points(
    offensive_rating,
    possessions
):

    if (any(isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x)
            for x in (offensive_rating, possessions)) or possessions < 0):
        raise ValueError("Expected a finite rating and nonnegative possession count.")

    expected_points = (
        offensive_rating * possessions
    ) / 100

    return float(expected_points)

def evaluate_lineup_predictions(
    player_ratings,
    matchups,
    league_average=115.0
):

    predictions = []

    for _, row in matchups.iterrows():

        matchup = predict_matchup(
            player_ratings=player_ratings,
            lineup_a=row["lineup_a"],
            lineup_b=row["lineup_b"],
            league_average=league_average
        )

        predictions.append(
            matchup["team_a_net_rating"]
        )

    predictions = np.asarray(predictions, dtype=float)

    actual = matchups["actual_net_rating"].to_numpy(
        dtype=float
    )

    metrics = evaluate_predictions(
        actual,
        predictions,
        weights=matchups.get("possessions"),
    )

    results = matchups.copy()

    results["predicted_net_rating"] = predictions
    results["prediction_error"] = actual - predictions
    results["absolute_error"] = np.abs(actual - predictions)

    return results, metrics

if __name__ == "__main__":

    # Synthetic player ratings
    player_ratings = pd.DataFrame({

        "player_id": [
            101, 102, 103, 104, 105,
            201, 202, 203, 204, 205
        ],

        "offensive_rapm": [
            5.2, 3.8, 0.8, 1.5, 1.2,
            3.0, 2.0, 1.0, 1.5, 0.5
        ],

        "defensive_rapm": [
            -0.5, -1.2, 0.3, 3.5, 2.4,
            1.0, 0.5, 1.5, 2.0, 1.0
        ]
    })

    lineup_a = [101, 102, 103, 104, 105]
    lineup_b = [201, 202, 203, 204, 205]

    # Test individual impact retrieval
    impacts = get_player_impacts(
        player_ratings,
        lineup_a
    )

    print("Player impacts:")
    print(impacts)

    # Test lineup calculations
    offense = calculate_lineup_offense(impacts)
    defense = calculate_lineup_defense(impacts)

    print("\nLineup offense:", offense)
    print("Lineup defense:", defense)

    # Test matchup prediction
    matchup = predict_matchup(
        player_ratings,
        lineup_a,
        lineup_b
    )

    print("\nMatchup predictions:")

    for key, value in matchup.items():
        print(f"{key}: {value:.2f}")

    # Test expected points
    expected_points = predict_expected_points(
        matchup["team_a_offensive_rating"],
        possessions=20
    )

    print("\nExpected points:", expected_points)

    # Verify mathematical correctness
    assert np.isclose(offense, 12.5)
    assert np.isclose(defense, 4.5)

    assert np.isclose(
        matchup["team_a_offensive_rating"], 121.5
    )

    assert np.isclose(
        matchup["team_a_defensive_rating"], 118.5
    )

    assert np.isclose(
        matchup["team_a_net_rating"], 3.0
    )

    assert np.isclose(
        matchup["team_b_net_rating"], -3.0
    )

    assert np.isclose(expected_points, 24.3)

    print("\nAll matchup assertions passed!")

    # Test evaluation across multiple matchups
    matchups = pd.DataFrame({

        "lineup_a": [
            lineup_a,
            lineup_b,
            [101, 102, 103, 104, 201]
        ],

        "lineup_b": [
            lineup_b,
            lineup_a,
            [105, 202, 203, 204, 205]
        ],

        "actual_net_rating": [
            4.0, -2.0, 5.0
        ]
    })

    results, metrics = evaluate_lineup_predictions(
        player_ratings,
        matchups
    )

    print("\nLineup prediction results:")

    print(
        results[
            [
                "actual_net_rating",
                "predicted_net_rating",
                "absolute_error"
            ]
        ].to_string(index=False)
    )

    print("\nEvaluation metrics:")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")
