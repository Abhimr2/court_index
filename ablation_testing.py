import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression

from evaluation import compare_models

def build_ablation_configs(
    full_model,
    ablated_models
):

    if not callable(full_model):
        raise ValueError("Full model must be callable.")

    if "Full Model" in ablated_models:
        raise ValueError("Full Model is a reserved name.")

    models = {
        "Full Model": full_model
    }

    for name, model in ablated_models.items():

        if not callable(model):
            raise ValueError(
                f"{name} must be a callable prediction function."
            )

        models[name] = model

    return models

def run_ablation_tests(
    df,
    models,
    target_column,
    date_column="date",
    initial_train_days=30,
    validation_days=7
):

    if "Full Model" not in models:
        raise ValueError("Full Model configuration is required.")

    if len(models) < 2:
        raise ValueError("At least two configurations are required.")

    results = compare_models(
        df=df,
        models=models,
        target_column=target_column,
        date_column=date_column,
        initial_train_days=initial_train_days,
        validation_days=validation_days
    )

    return results

def calculate_ablation_effects(
    results,
    reference_model="Full Model"
):

    results = results.copy()

    # Locate the complete model
    reference = results[
        results["model"] == reference_model
    ]

    if len(reference) != 1:
        raise ValueError("Expected exactly one reference model.")

    # Extract reference metrics
    reference_mae = reference["mae"].iloc[0]
    reference_rmse = reference["rmse"].iloc[0]
    reference_r2 = reference["r2"].iloc[0]

    errors = results[["mae", "rmse"]].to_numpy(dtype=float)
    if results["model"].duplicated().any() or not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError("Expected unique models with finite nonnegative errors.")

    # Calculate absolute changes
    results["mae_change"] = (
        results["mae"] - reference_mae
    )

    results["rmse_change"] = (
        results["rmse"] - reference_rmse
    )

    results["r2_change"] = (
        results["r2"] - reference_r2
    )

    # Calculate percentage changes
    results["mae_change_pct"] = (
        results["mae_change"] / reference_mae if reference_mae else np.nan
    ) * 100

    results["rmse_change_pct"] = (
        results["rmse_change"] / reference_rmse if reference_rmse else np.nan
    ) * 100

    return results

def summarize_ablation_results(
    results,
    reference_model="Full Model",
    tolerance=1.0
):

    # Exclude the reference model
    summary = results[
        results["model"] != reference_model
    ].copy()

    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerance cannot be negative.")

    # Categorize observed performance changes
    conditions = [
        summary["mae_change_pct"].isna(),
        summary["mae_change_pct"] > tolerance,
        summary["mae_change_pct"] < -tolerance
    ]

    labels = [
        "Percentage undefined for a perfect reference",
        "Removal worsens performance",
        "Removal improves performance"
    ]

    summary["interpretation"] = np.select(
        conditions,
        labels,
        default="Small observed difference"
    )

    # Rank by increase in prediction error
    summary = summary.sort_values(
        "mae_change_pct",
        ascending=False
    ).reset_index(drop=True)

    return summary[
        [
            "model",
            "mae",
            "rmse",
            "mae_change",
            "rmse_change",
            "mae_change_pct",
            "rmse_change_pct",
            "r2_change",
            "interpretation"
        ]
    ]

def make_prediction_function(feature_columns):

    def predict(train_df, val_df):

        X_train = train_df[feature_columns]
        y_train = train_df["target"]

        X_val = val_df[feature_columns]

        model = LinearRegression()

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        return predictions

    return predict

if __name__ == "__main__":

    rng = np.random.default_rng(42)

    n_samples = 1000

    # Generate synthetic basketball features
    scoring = rng.normal(0, 1, n_samples)

    playmaking = rng.normal(0, 1, n_samples)

    defense = rng.normal(0, 1, n_samples)

    noise = rng.normal(0, 1, n_samples)

    # Generate synthetic target
    target = (
        4 * scoring
        + 2 * playmaking
        + 3 * defense
        + noise
    )

    # Construct dataset
    df = pd.DataFrame({
        "date": pd.date_range(
            start="2020-01-01",
            periods=n_samples,
            freq="D"
        ),
        "scoring": scoring,
        "playmaking": playmaking,
        "defense": defense,
        "target": target
    })

    # Construct complete model
    full_model = make_prediction_function(
        ["scoring", "playmaking", "defense"]
    )

    # Construct ablated models
    ablated_models = {

        "Without Scoring": make_prediction_function(
            ["playmaking", "defense"]
        ),

        "Without Playmaking": make_prediction_function(
            ["scoring", "defense"]
        ),

        "Without Defense": make_prediction_function(
            ["scoring", "playmaking"]
        )
    }

    # Build configurations
    models = build_ablation_configs(
        full_model,
        ablated_models
    )

    # Run ablation experiments
    results = run_ablation_tests(
        df=df,
        models=models,
        target_column="target",
        initial_train_days=300,
        validation_days=50
    )

    print("\nModel performance:")

    print(
        results.round(4).to_string(index=False)
    )

    # Calculate performance differences
    effects = calculate_ablation_effects(results)

    print("\nAblation effects:")

    print(
        effects[
            [
                "model",
                "mae_change_pct",
                "rmse_change_pct",
                "r2_change"
            ]
        ].round(4).to_string(index=False)
    )

    # Generate final summary
    summary = summarize_ablation_results(effects)

    print("\nAblation summary:")

    print(
        summary.round(4).to_string(index=False)
    )

    # Verify expected behavior
    assert len(results) == 4

    assert results.iloc[0]["model"] == "Full Model"

    assert summary.iloc[0]["model"] == "Without Scoring"

    assert summary.iloc[1]["model"] == "Without Defense"

    assert summary.iloc[2]["model"] == "Without Playmaking"

    assert (summary["mae_change_pct"] > 0).all()

    print("\nAll ablation assertions passed!")
