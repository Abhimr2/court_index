from __future__ import annotations

from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.linear_model import Ridge

from lineup_collection import PLAYER_COLUMNS
from matrix_builder import (
    build_design_matrix,
    build_sample_weights,
    build_target_vector,
    create_player_index,
)
from rapm import player_results, train_rapm
from rating_engine import impact_to_overall
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.linear_model import LinearRegression


ALPHA_GRID = (1.0, 10.0, 100.0, 1_000.0, 10_000.0)
DEFAULT_ALPHA = 1_000.0


def chronological_split(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if frame.empty or not {"game_id", "game_date"}.issubset(frame):
        raise ValueError("Chronological evaluation requires dated games.")
    ordered = frame.copy()
    ordered["game_date"] = pd.to_datetime(ordered["game_date"], errors="coerce").dt.normalize()
    if ordered[["game_id", "game_date"]].isna().any().any():
        raise ValueError("Every evaluation row needs a game ID and a valid game date.")
    games = ordered[["game_id", "game_date"]].drop_duplicates()
    if games["game_id"].duplicated().any():
        raise ValueError("A game ID has conflicting game dates.")
    cumulative = games.groupby("game_date", sort=True).size().cumsum()
    if len(cumulative) < 3:
        raise ValueError("Chronological evaluation requires at least three distinct game dates.")

    # Reserve at least one whole date for each later split.
    train_end = (cumulative.iloc[:-2] - 0.60 * len(games)).abs().idxmin()
    remaining = cumulative.loc[cumulative.index > train_end].iloc[:-1]
    validation_end = (remaining - 0.80 * len(games)).abs().idxmin()
    ordered = ordered.sort_values(["game_date", "game_id"], kind="stable")
    date = ordered["game_date"]
    train = ordered.loc[date <= train_end]
    validation = ordered.loc[(date > train_end) & (date <= validation_end)]
    test = ordered.loc[date > validation_end]
    return train.reset_index(drop=True), validation.reset_index(drop=True), test.reset_index(drop=True)


def _split_summary(frame: pd.DataFrame, training_index: dict[int, int]) -> dict[str, Any]:
    slots = frame[PLAYER_COLUMNS].to_numpy(dtype=np.int64)
    unseen = ~np.isin(slots, list(training_index))
    unseen_ids = np.unique(slots[unseen]).tolist()
    unseen_rows = unseen.any(axis=1)
    return {
        "date_start": frame["game_date"].min().date().isoformat(),
        "date_end": frame["game_date"].max().date().isoformat(),
        "games": int(frame["game_id"].nunique()),
        "rows": len(frame),
        "possessions": float(frame["possessions"].sum()),
        "players": int(np.unique(slots).size),
        "unseen_players": len(unseen_ids),
        "unseen_player_ids": unseen_ids,
        "unseen_slots": int(unseen.sum()),
        "unseen_slot_fraction": float(unseen.mean()),
        "unseen_rows": int(unseen_rows.sum()),
        "unseen_row_fraction": float(unseen_rows.mean()),
    }


def _prediction_matrix(frame: pd.DataFrame, training_index: dict[int, int]) -> csr_matrix:
    extended = training_index.copy()
    for player_id in sorted(set(create_player_index(frame)) - training_index.keys()):
        extended[player_id] = len(extended)
    return build_design_matrix(frame, extended)


def _predict(matrix: csr_matrix, coefficients: np.ndarray, intercept: float) -> np.ndarray:
    # Extending the offense block also moves the start of the defense block.
    # Pad each half separately so an unseen player has zero centered impact.
    extra_players = (matrix.shape[1] - len(coefficients)) // 2
    halves = coefficients.reshape(2, -1)
    padded = np.pad(halves, ((0, 0), (0, extra_players)))
    return np.asarray(matrix @ padded.ravel() + intercept)


def predict_rapm(model: Ridge, player_index: dict[int, int], frame: pd.DataFrame) -> np.ndarray:
    if len(model.coef_) != 2 * len(player_index):
        raise ValueError("The player index size must match the fitted RAPM coefficients.")
    matrix = _prediction_matrix(frame, player_index)
    return _predict(matrix, model.coef_, model.intercept_)


def _unadjusted_effects(
    matrix: csr_matrix, target: np.ndarray, weights: np.ndarray, league_average: float
) -> np.ndarray:
    signed_exposures = matrix.T @ weights
    on_court = np.full(matrix.shape[1], league_average, dtype=float)
    np.divide(matrix.T @ (target * weights), signed_exposures,
              out=on_court, where=signed_exposures != 0)
    offense, allowed = np.split(on_court, 2)
    net = offense - allowed
    return np.concatenate([net, net]) / 10.0


def _metrics(
    actual: np.ndarray, predicted: np.ndarray, weights: np.ndarray
) -> dict[str, float | None]:
    errors = actual - predicted
    mse = float(np.average(errors**2, weights=weights))
    variance = float(np.average((actual - np.average(actual, weights=weights))**2, weights=weights))
    return {
        "mae": float(np.average(np.abs(errors), weights=weights)),
        "rmse": float(np.sqrt(mse)),
        "r2": None if np.ptp(actual) == 0 else 1.0 - mse / variance,
    }


def _test_metrics(
    test: pd.DataFrame, predictions: dict[str, np.ndarray]
) -> dict[str, Any]:
    actual, weights = build_target_vector(test), build_sample_weights(test)
    individual = {
        name: _metrics(actual, predicted, weights)
        for name, predicted in predictions.items()
    }
    # Weighted means within a team's game, then one vote per team-game.
    totals = test[["game_id", "offensive_team_id"]].copy()
    totals["exposure"] = weights
    totals["actual"] = actual * weights
    for name, predicted in predictions.items():
        totals[name] = predicted * weights
    grouped = totals.groupby(["game_id", "offensive_team_id"]).sum()
    rates = grouped.div(grouped["exposure"], axis=0)
    aggregated = {
        name: _metrics(rates["actual"].to_numpy(), rates[name].to_numpy(), np.ones(len(rates)))
        for name in predictions
    }
    return {"possession": individual, "game_offense": aggregated, "game_offense_groups": len(rates)}


def _select_model(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    training_index: dict[int, int],
    matrix: csr_matrix,
    target: np.ndarray,
    weights: np.ndarray,
    alpha: float | None,
) -> tuple[Ridge, dict[str, Any]]:
    if alpha is not None and (not np.isfinite(alpha) or alpha <= 0):
        raise ValueError("alpha must be a finite positive number.")
    validation_matrix = _prediction_matrix(validation, training_index)
    actual = build_target_vector(validation)
    validation_weights = build_sample_weights(validation)
    models: dict[float, Ridge] = {}
    scores: dict[float, float] = {}

    def score_candidate(value: float) -> None:
        model = train_rapm(matrix, target, weights, value)
        predicted = _predict(validation_matrix, model.coef_, model.intercept_)
        models[value] = model
        scores[value] = float(np.sqrt(np.average((actual - predicted)**2, weights=validation_weights)))

    if alpha is not None:
        selected = float(alpha)
        score_candidate(selected)
        method = "fixed_alpha"
    else:
        for value in ALPHA_GRID:
            score_candidate(value)
        method = "validation_rmse"
        # Small samples and ties provide little information about the penalty.
        can_expand = train["game_id"].nunique() >= 10 and validation["game_id"].nunique() >= 3
        for expansion in range(4):
            if np.isclose(max(scores.values()), min(scores.values()), rtol=1e-10, atol=1e-10):
                method = "uninformative_validation_default"
                selected = DEFAULT_ALPHA
                break
            selected = min(scores, key=lambda value: (scores[value], -value))
            if not can_expand or expansion == 3:
                break
            if selected == min(scores):
                score_candidate(selected / 10)
            elif selected == max(scores):
                score_candidate(selected * 10)
            else:
                break
    return models[selected], {
        "selection_method": method,
        "selected_alpha": selected,
        "validation_scores": [
            {"alpha": value, "rmse": scores[value]} for value in sorted(scores)
        ],
        "selected_at_grid_boundary": alpha is None and selected in {min(scores), max(scores)},
    }


def _stability(
    train: pd.DataFrame, validation: pd.DataFrame, model: Ridge, index: dict[int, int]
) -> dict[str, Any]:
    development = pd.concat([train, validation], ignore_index=True)
    extended = create_player_index(development)
    refit = train_rapm(
        build_design_matrix(development, extended),
        build_target_vector(development),
        build_sample_weights(development),
        model.alpha,
    )
    early = player_results(model, index).set_index("player_id")
    later = player_results(refit, extended).set_index("player_id").loc[early.index]
    impact_change = (early["total_rapm"] - later["total_rapm"]).abs()
    rating_change = (
        early["total_rapm"].map(impact_to_overall) - later["total_rapm"].map(impact_to_overall)
    ).abs()
    return {
        "comparison": "train_vs_train_plus_validation",
        "common_players": len(early),
        "training_players_with_new_exposure": int(
            (later["total_possessions"] > early["total_possessions"]).sum()
        ),
        "insufficient_data_players_in_train": int(early["sample_quality"].eq("insufficient_data").sum()),
        "mean_absolute_total_rapm_change": float(impact_change.mean()),
        "mean_absolute_rating_change": float(rating_change.mean()),
        "max_absolute_rating_change": int(rating_change.max()),
    }


def evaluate_rapm(
    frame: pd.DataFrame, *, alpha: float | None = None
) -> tuple[float, dict[str, Any], Ridge, dict[int, int]]:
    train, validation, test = chronological_split(frame)
    index = create_player_index(train)
    matrix = build_design_matrix(train, index)
    target, weights = build_target_vector(train), build_sample_weights(train)
    model, report = _select_model(train, validation, index, matrix, target, weights, alpha)

    league_average = float(np.average(target, weights=weights))
    unadjusted = _unadjusted_effects(matrix, target, weights, league_average)
    test_matrix = _prediction_matrix(test, index)
    predictions = {
        "rapm": _predict(test_matrix, model.coef_, model.intercept_),
        "league_average": np.full(len(test), league_average),
        "unadjusted_plus_minus": _predict(test_matrix, unadjusted, league_average),
    }
    report["test_metrics"] = _test_metrics(test, predictions)
    report["splits"] = {
        name: _split_summary(part, index)
        for name, part in (("train", train), ("validation", validation), ("test", test))
    }
    report["training_average_per_100"] = league_average
    report["stability"] = _stability(train, validation, model, index)
    return float(model.alpha), report, model, index

def _weighted_midrank(values, weights):
    # A tied group occupies its total weight in the ranked population.
    _, inverse = np.unique(values, return_inverse=True)
    mass = np.bincount(inverse, weights=weights)
    return (np.cumsum(mass) - mass / 2)[inverse]


def _weighted_correlation(x, y, weights):
    x = x - np.average(x, weights=weights)
    y = y - np.average(y, weights=weights)
    return np.clip(np.sum(weights * x * y) / np.sqrt(
        np.sum(weights * x**2) * np.sum(weights * y**2)
    ), -1, 1)


def evaluate_predictions(y_true, y_pred, weights=None):
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    weights = np.ones_like(y_true) if weights is None else np.asarray(weights, dtype=float)
    if (y_true.ndim != 1 or not y_true.size or not y_true.shape == y_pred.shape == weights.shape
            or not all(np.isfinite(v).all() for v in (y_true, y_pred, weights))
            or (weights <= 0).any() or not np.isfinite(weights.sum())):
        raise ValueError("Expected aligned, nonempty finite observations with positive weights.")
    mae = mean_absolute_error(y_true, y_pred, sample_weight=weights)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred, sample_weight=weights))
    r2 = np.nan if np.ptp(y_true) == 0 else r2_score(y_true, y_pred, sample_weight=weights)
    pearson = spearman = np.nan
    if np.ptp(y_true) != 0 and np.ptp(y_pred) != 0:
        pearson = _weighted_correlation(y_true, y_pred, weights)
        spearman = _weighted_correlation(
            _weighted_midrank(y_true, weights), _weighted_midrank(y_pred, weights), weights,
        )
    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "pearson": float(pearson),
        "spearman": float(spearman)
    }

def create_walk_forward_splits(
    df,
    date_column="date",
    initial_train_days=30,
    validation_days=7
):
    if any(isinstance(n, bool) or not isinstance(n, Integral) or n <= 0
           for n in (initial_train_days, validation_days)):
        raise ValueError("Window lengths must be positive.")

    df = df.copy()

    df[date_column] = pd.to_datetime(df[date_column])

    if df.empty or df[date_column].isna().any():
        raise ValueError("Dates cannot be missing.")

    df = df.sort_values(date_column, kind="stable").reset_index(drop=True)

    splits = []

    start_date = df[date_column].min().normalize()
    end_date = df[date_column].max()

    train_end = start_date + pd.Timedelta(
        days=initial_train_days
    )

    while train_end <= end_date:

        val_end = train_end + pd.Timedelta(
            days=validation_days
        )

        train_df = df[
            df[date_column] < train_end
        ]

        val_df = df[
            (df[date_column] >= train_end) &
            (df[date_column] < val_end)
        ]

        if not train_df.empty and not val_df.empty:
            splits.append((train_df, val_df))

        train_end = val_end

    return splits

def walk_forward_validate(
    df,
    prediction_function,
    target_column,
    date_column="date",
    initial_train_days=30,
    validation_days=7
):
    splits = create_walk_forward_splits(
        df,
        date_column=date_column,
        initial_train_days=initial_train_days,
        validation_days=validation_days
    )

    results = []

    for i, (train_df, val_df) in enumerate(splits):

        X_val = val_df.drop(columns=[target_column])

        y_pred = prediction_function(train_df, X_val)

        y_true = val_df[target_column].to_numpy()

        metrics = evaluate_predictions(y_true, y_pred)

        results.append({
            "split": i + 1,
            "train_size": len(train_df),
            "validation_size": len(val_df),
            "train_end": train_df[date_column].max(),
            "validation_start": val_df[date_column].min(),
            "validation_end": val_df[date_column].max(),
            **metrics
        })

    return pd.DataFrame(results)

def example_prediction_function(train_df, val_df):

    model = LinearRegression()

    X_train = train_df[["feature"]]
    y_train = train_df["target"]

    X_val = val_df[["feature"]]

    model.fit(X_train, y_train)

    return model.predict(X_val)

def summarize_walk_forward_results(results):

    metric_columns = [
        "mae",
        "rmse",
        "r2",
        "pearson",
        "spearman"
    ]

    if results.empty:
        raise ValueError("No evaluation results available.")

    summary = []

    for metric in metric_columns:

        values = results[metric]

        summary.append({
            "metric": metric,
            "mean": values.mean(),
            "std": values.std(),
            "median": values.median(),
            "min": values.min(),
            "max": values.max(),
            "valid_splits": values.count()
        })

    return pd.DataFrame(summary)

def mean_baseline(train_df, val_df, target_column):

    historical_mean = train_df[target_column].mean()

    predictions = np.full(len(val_df), historical_mean)

    return predictions

def compare_models(
    df,
    models,
    target_column,
    date_column="date",
    initial_train_days=30,
    validation_days=7
):
    if not models:
        raise ValueError("At least one candidate model is required.")
    comparison = []

    # Iterate through every model
    for model_name, prediction_function in models.items():

        # Perform walk-forward validation
        results = walk_forward_validate(
            df=df,
            prediction_function=prediction_function,
            target_column=target_column,
            date_column=date_column,
            initial_train_days=initial_train_days,
            validation_days=validation_days
        )

        if results.empty:
            raise ValueError("Chronological data is insufficient for a training window.")
        # Macro-average over validation windows. Phase 6 also reports pooled metrics.
        comparison.append({
            "model": model_name,
            "mae": results["mae"].mean(),
            "rmse": results["rmse"].mean(),
            "r2": results["r2"].mean(),
            "pearson": results["pearson"].mean(),
            "spearman": results["spearman"].mean()
        })

    # Rank models by lowest prediction error
    return pd.DataFrame(comparison).sort_values(
        "mae"
    ).reset_index(drop=True)

def calculate_improvement(comparison, baseline_name="Mean Baseline"):

    # Copy the DataFrame to preserve the original
    comparison = comparison.copy()

    # Locate the baseline model
    baseline = comparison[
        comparison["model"] == baseline_name
    ]

    if len(baseline) != 1:
        raise ValueError("Expected exactly one baseline model.")

    # Extract baseline errors
    baseline_mae = baseline["mae"].iloc[0]
    baseline_rmse = baseline["rmse"].iloc[0]

    if baseline_mae <= 0 or baseline_rmse <= 0:
        raise ValueError("Baseline errors must be positive.")

    # Calculate percentage improvements
    comparison["mae_improvement_pct"] = (
        (baseline_mae - comparison["mae"]) / baseline_mae
    ) * 100

    comparison["rmse_improvement_pct"] = (
        (baseline_rmse - comparison["rmse"]) / baseline_rmse
    ) * 100

    return comparison

if __name__ == "__main__":

    rng = np.random.default_rng(42)

    features = rng.normal(0, 1, 100)

    df = pd.DataFrame({
        "date": pd.date_range(
            start="2024-10-22",
            periods=100,
            freq="D"
        ),
        "feature": features,
        "target": 3 * features + rng.normal(0, 0.5, 100)
    })

    models = {
        "Mean Baseline": lambda train, val: mean_baseline(
            train, val, "target"
        ),
        "Linear Regression": example_prediction_function
    }

    comparison = compare_models(
        df=df,
        models=models,
        target_column="target"
    )

    print("\nModel Comparison:")
    print(comparison.to_string(index=False))

    comparison = calculate_improvement(comparison)

    print("\nModel Improvement:")

    print(
        comparison[
            [
                "model",
                "mae_improvement_pct",
                "rmse_improvement_pct"
            ]
        ].round(2).to_string(index=False)
    )
