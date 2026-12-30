import pandas as pd
import numpy as np
import joblib

from feature_engineering import FEATURE_COLUMNS
from feature_builder import DATE_COLUMNS, TARGET_COLUMNS, TRAINING_COLUMNS, _next_season
from utils import validate_season
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeRegressor
from lightgbm import LGBMRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import PredefinedSplit
from pathlib import Path

MODEL_VERSION = "courtindex-statistical-v1"

RIDGE_GRID = {
    "regressor__alpha": [0.01, 0.1, 1, 10, 100, 1000]
}

TREE_GRID = {
    "regressor__max_depth": [3, 5, 8, 12],
    "regressor__min_samples_leaf": [5, 10, 20, 40]
}

LGBM_GRID = {
    "regressor__n_estimators": [100, 200, 400],
    "regressor__learning_rate": [0.01, 0.05, 0.1],
    "regressor__max_depth": [3, 5],
    "regressor__num_leaves": [7, 15],
    "regressor__min_child_samples": [20, 40]
}


def construct_features(df):
    missing = set(FEATURE_COLUMNS) - set(df)
    if missing or not df.columns.is_unique:
        raise ValueError(f"Expected unique feature columns. Missing features: {sorted(missing)}")
    X = df[list(FEATURE_COLUMNS)].astype("float64")
    if np.isinf(X.to_numpy()).any():
        raise ValueError("Features may contain missing values but cannot contain infinity.")
    return X


def construct_targets(df):
    if not set(TARGET_COLUMNS).issubset(df) or not df.columns.is_unique:
        raise ValueError("Expected both unique next-season RAPM target columns.")
    if not all(pd.api.types.is_numeric_dtype(df[column]) for column in TARGET_COLUMNS):
        raise ValueError("Targets must be numeric.")
    if not np.isfinite(df[list(TARGET_COLUMNS)].to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError("Targets must be finite and complete.")
    y_offense = df["target_offensive_rapm"]
    y_defense = df["target_defensive_rapm"]

    return y_offense, y_defense


def _validate_calendar(df):
    missing = set(TRAINING_COLUMNS) - set(df)
    if missing or df.empty or not df.columns.is_unique:
        raise ValueError(f"Expected a nonempty labeled Phase 3 dataset. Missing columns: {sorted(missing)}")
    df = df.copy()
    context = ["season", "target_season", "season_type", "player_id", "is_synthetic", *DATE_COLUMNS]
    if df[context].isna().any().any():
        raise ValueError("Missing season, player ID, provenance or period date.")
    if (not pd.api.types.is_bool_dtype(df["is_synthetic"]) or df["is_synthetic"].nunique() != 1
            or not df["season_type"].eq("Regular Season").all()):
        raise ValueError("Expected one real or synthetic regular-season dataset.")
    if (not pd.api.types.is_integer_dtype(df["player_id"]) or df["player_id"].le(0).any()
            or df.duplicated(["season", "player_id"]).any()):
        raise ValueError("Expected a unique positive integer player ID within each season.")
    for column in DATE_COLUMNS:
        dates = pd.to_datetime(df[column], errors="coerce")
        if dates.isna().any() or dates.dt.tz is not None or not dates.eq(dates.dt.normalize()).all():
            raise ValueError(f"Invalid calendar dates in {column}.")
        df[column] = dates
    windows = df[["season", "target_season", *DATE_COLUMNS]].drop_duplicates()
    if windows["season"].duplicated().any():
        raise ValueError("Each season must have a single observation and target period.")
    for period in windows.itertuples(index=False):
        season = validate_season(period.season)
        year = int(season[:4])
        if (period.target_season != _next_season(season)
                or not period.observation_start_date <= period.observation_date
                < period.target_start_date <= period.target_end_date
                or period.observation_start_date.year < year or period.observation_date.year > year + 1
                or period.target_start_date.year < year + 1 or period.target_end_date.year > year + 2):
            raise ValueError(f"Invalid observation or next-season target window for {season}.")
    windows = windows.sort_values("season")
    for start, end in (("observation_start_date", "observation_date"), ("target_start_date", "target_end_date")):
        if (windows[start] <= windows[end].shift()).any():
            raise ValueError("Season periods must be chronological and non-overlapping.")
    return df


def _check_availability(earlier, later):
    if earlier.empty or later.empty:
        raise ValueError("Chronological partitions must be nonempty.")
    if earlier["target_end_date"].max() > later["observation_date"].min():
        raise ValueError("Earlier labels must be available by the next observation cutoff.")
    if earlier["season"].max() >= later["season"].min():
        raise ValueError("Training, validation and test seasons must be strictly ordered.")


def split_dataset(df, *, validation_seasons=1, test_seasons=2):
    for count in (validation_seasons, test_seasons):
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("Validation and test season counts must be positive integers.")
    df = _validate_calendar(df)
    construct_features(df)
    construct_targets(df)
    seasons = sorted(df["season"].unique())
    if len(seasons) <= validation_seasons + test_seasons:
        raise ValueError("Insufficient seasons. Reserve at least one full season for training.")
    train_end = len(seasons) - test_seasons - validation_seasons
    train_seasons = seasons[:train_end]
    train_df = df[df["season"].isin(train_seasons)]

    val_season = seasons[train_end:-test_seasons]
    val_df = df[df["season"].isin(val_season)]

    test_season = seasons[-test_seasons:]
    test_df = df[df["season"].isin(test_season)]

    _check_availability(train_df, val_df)
    _check_availability(val_df, test_df)
    return train_df, val_df, test_df

def build_ridge_model(alpha=10.0):
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()
    model = Ridge(alpha=alpha)

    pipeline = Pipeline([
        ("imputer", imputer),
        ("scaler", scaler),
        ("regressor", model)
    ])

    return pipeline

def train_ridge_models(train_df, alpha=10.0):
    X_train = construct_features(train_df)
    y_offense_train, y_defense_train = construct_targets(train_df)

    offensive_ridge = build_ridge_model(alpha)
    defensive_ridge = build_ridge_model(alpha)

    offensive_ridge.fit(X_train, y_offense_train)
    defensive_ridge.fit(X_train, y_defense_train)

    return offensive_ridge, defensive_ridge

def evaluate_model(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = None if len(y_true) < 2 or np.ptp(np.asarray(y_true)) == 0 else float(r2_score(y_true, y_pred))

    return {
        "mae": mae,
        "rmse": float(rmse),
        "r2": r2
    }

def build_tree_model(max_depth=5, min_samples_leaf=20):
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    regressor = DecisionTreeRegressor(max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=42)

    pipeline = Pipeline([
        ("imputer", imputer),
        ("regressor", regressor)
    ])

    return pipeline

def train_tree_models(train_df, max_depth=5, min_samples_leaf=20):
    X_train = construct_features(train_df)
    y_offense_train, y_defense_train = construct_targets(train_df)

    offensive_tree = build_tree_model(max_depth, min_samples_leaf)
    defensive_tree = build_tree_model(max_depth, min_samples_leaf)

    offensive_tree.fit(X_train, y_offense_train)
    defensive_tree.fit(X_train, y_defense_train)

    return offensive_tree, defensive_tree

def build_lgbm_model(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=5,
    num_leaves=31,
    min_child_samples=20
):
    regressor = LGBMRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        num_leaves=num_leaves,
        min_child_samples=min_child_samples,
        random_state=42,
        n_jobs=1,
        verbosity=-1
    )

    pipeline = Pipeline([
        ("regressor", regressor)
    ])

    return pipeline

def train_lgbm_models(
    train_df,
    n_estimators=200,
    learning_rate=0.05,
    max_depth=5,
    num_leaves=31,
    min_child_samples=20
):
    X_train = construct_features(train_df)
    y_offense_train, y_defense_train = construct_targets(train_df)

    offensive_lgbm = build_lgbm_model(n_estimators, learning_rate, max_depth, num_leaves, min_child_samples)
    defensive_lgbm = build_lgbm_model(n_estimators, learning_rate, max_depth, num_leaves, min_child_samples)

    offensive_lgbm.fit(X_train, y_offense_train)
    defensive_lgbm.fit(X_train, y_defense_train)

    return offensive_lgbm, defensive_lgbm

def tune_model(model, param_grid, train_df, val_df, target_column, *, n_jobs=1):
    if target_column not in TARGET_COLUMNS:
        raise ValueError("Choose an offensive or defensive RAPM target.")
    if not isinstance(n_jobs, int) or isinstance(n_jobs, bool) or n_jobs < 1:
        raise ValueError("n_jobs must be a positive integer.")
    if any(not set(TRAINING_COLUMNS).issubset(part) for part in (train_df, val_df)):
        raise ValueError("Both training and validation data must contain the full Phase 3 schema.")
    combined_df = _validate_calendar(pd.concat([train_df, val_df], ignore_index=True))
    _check_availability(combined_df.iloc[:len(train_df)], combined_df.iloc[len(train_df):])
    construct_targets(combined_df)

    X = construct_features(combined_df)
    y = combined_df[target_column]

    test_fold = np.concatenate([
        np.full(len(train_df), -1),
        np.zeros(len(val_df), dtype=int)
    ])

    cv = PredefinedSplit(test_fold)

    search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        scoring="neg_mean_absolute_error",
        cv=cv,
        n_jobs=n_jobs,
        error_score="raise",
        refit=True
    )

    search.fit(X, y)
    if not np.isfinite(search.cv_results_["mean_test_score"]).all():
        raise ValueError(f"Nonfinite validation MAE in search for {target_column}.")

    return search

def tune_all_models(train_df, val_df, *, n_jobs=1):
    model_configs = {
        "ridge": (build_ridge_model(), RIDGE_GRID),
        "tree": (build_tree_model(), TREE_GRID),
        "lgbm": (build_lgbm_model(), LGBM_GRID)
    }

    targets = {
        "offense": "target_offensive_rapm",
        "defense": "target_defensive_rapm"
    }

    results = {}

    for model_name, (model, param_grid) in model_configs.items():
        for target_name, target_column in targets.items():
            try:
                search = tune_model(model, param_grid, train_df, val_df, target_column, n_jobs=n_jobs)
            except (ValueError, RuntimeError, FloatingPointError) as error:
                raise ValueError(f"{model_name} / {target_name} search failed: {error}") from error
            results[(model_name, target_name)] = search

    return results

def evaluate_baseline(train_df, val_df, target_column):
    if target_column == "combined":
        train_df = train_df.assign(combined=train_df[list(TARGET_COLUMNS)].sum(axis=1, skipna=False))
        val_df = val_df.assign(combined=val_df[list(TARGET_COLUMNS)].sum(axis=1, skipna=False))
    mean_prediction = train_df[target_column].mean()

    predictions = np.full(
        len(val_df),
        mean_prediction
    )

    return evaluate_model(
        val_df[target_column],
        predictions
    )

def select_best_models(results):
    best_models = {}

    for target_name in ["offense", "defense"]:
        best_score = -np.inf

        for (model_name, target), search in results.items():
            if target == target_name:
                if not np.isfinite(search.best_score_):
                    raise ValueError(f"Nonfinite validation score for {model_name} / {target}.")
                if search.best_score_ > best_score:
                    best_score = search.best_score_
                    best_models[target_name] = (model_name, search)

        if target_name not in best_models:
            raise ValueError(f"Missing search results for {target_name}.")
    return best_models

def evaluate_best_models(best_models, test_df):
    X_test = construct_features(test_df)

    targets = {
        "offense": "target_offensive_rapm",
        "defense": "target_defensive_rapm"
    }

    test_results = {}
    by_side = {}

    for target_name, (model_name, search) in best_models.items():
        y_test = test_df[targets[target_name]]

        model = search.best_estimator_

        predictions = model.predict(X_test)
        by_side[target_name] = predictions

        metrics = evaluate_model(y_test, predictions)

        test_results[target_name] = metrics

    offense, defense = construct_targets(test_df)
    test_results["combined"] = evaluate_model(
        offense + defense, by_side["offense"] + by_side["defense"]
    )
    return test_results

def get_ridge_coefficients(model):
    regressor = model.named_steps["regressor"]

    coefficients = regressor.coef_

    feature_names = model[:-1].get_feature_names_out()

    coefficient_df = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefficients
    })

    coefficient_df["importance"] = (
        coefficient_df["coefficient"].abs()
    )

    coefficient_df = coefficient_df.sort_values(
        by="importance",
        ascending=False
    )

    return coefficient_df

def save_models(best_models, output_dir="models/phase3/synthetic", *, verbose=True):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for target_name, (model_name, search) in best_models.items():
        model = search.best_estimator_

        path = output_dir / f"{target_name}_model.joblib"

        joblib.dump(model, path)

        if verbose:
            print(f"Saved {target_name} model to {path}")

def load_models(output_dir="models/phase3/synthetic"):
    output_dir = Path(output_dir)

    offensive_model = joblib.load(
        output_dir / "offense_model.joblib"
    )

    defensive_model = joblib.load(
        output_dir / "defense_model.joblib"
    )

    return offensive_model, defensive_model
