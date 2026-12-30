import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

import statistical_model as sm
from feature_builder import TARGET_COLUMNS, TRAINING_COLUMNS
from feature_engineering import FEATURE_COLUMNS


def panel(seasons=8):
    rng = np.random.default_rng(21)
    frames = []
    for year in range(2016, 2016 + seasons):
        frame = pd.DataFrame(rng.normal(size=(8, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
        frame["age"] = np.arange(19, 27) + year - 2016
        frame.loc[0, "age"] = np.nan
        frame["screen_assists_per_36"] = np.nan
        frame = frame.assign(
            player_id=np.arange(101, 109), is_synthetic=True, season_type="Regular Season",
            season=f"{year}-{year % 100 + 1:02d}", target_season=f"{year + 1}-{year % 100 + 2:02d}",
            observation_start_date=pd.Timestamp(year, 10, 20),
            observation_date=pd.Timestamp(year + 1, 4, 15),
            target_start_date=pd.Timestamp(year + 1, 10, 20),
            target_end_date=pd.Timestamp(year + 2, 4, 15),
            target_offensive_rapm=2 * frame["pts_per_36"] - frame["tov_per_36"],
            target_defensive_rapm=frame["blk_per_36"] + frame["stl_per_36"],
        )
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)[list(TRAINING_COLUMNS)]


def test_import_never_reads_a_dataset_trains_or_saves(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(Path(sm.__file__).resolve().parent))
    script = """
from unittest.mock import patch
with (
    patch("pandas.read_parquet", side_effect=AssertionError),
    patch("sklearn.pipeline.Pipeline.fit", side_effect=AssertionError),
    patch("sklearn.model_selection.GridSearchCV.fit", side_effect=AssertionError),
    patch("joblib.dump", side_effect=AssertionError),
):
    import statistical_model
    import train_statistical
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", script], cwd=tmp_path, env=env,
        check=True, capture_output=True, text=True,
    )
    assert result.stdout == ""
    assert not list(tmp_path.iterdir())


def test_construction_uses_ordered_allowlist_and_separates_labels():
    df = panel().assign(player_name="ignored", future_stat=999)
    X = sm.construct_features(df[df.columns[::-1]])
    assert X.columns.tolist() == list(FEATURE_COLUMNS)
    assert X.dtypes.eq("float64").all()
    assert X["screen_assists_per_36"].isna().all()
    for label, values in zip(TARGET_COLUMNS, sm.construct_targets(df), strict=True):
        pd.testing.assert_series_equal(values, df[label])
    with pytest.raises(ValueError):
        sm.construct_features(df.drop(columns="age"))
    with pytest.raises(ValueError):
        sm.construct_features(df.assign(age=np.inf))
    for value in (np.nan, np.inf):
        with pytest.raises(ValueError):
            sm.construct_targets(df.assign(target_offensive_rapm=value))


def test_split_keeps_seasons_together_and_respects_end_of_day_availability():
    df = panel().sample(frac=1, random_state=5)
    train, val, test = sm.split_dataset(df)
    assert [len(part) for part in (train, val, test)] == [40, 8, 16]
    assert train.target_end_date.max() == val.observation_date.min()
    assert val.target_end_date.max() == test.observation_date.min()
    for earlier, later in ((train, val), (val, test)):
        assert earlier.observation_date.max() < later.observation_date.min()
        assert set(earlier.season).isdisjoint(later.season)
    extra = panel(10)
    parts = sm.split_dataset(extra, validation_seasons=2, test_seasons=1)
    assert [p.season.nunique() for p in parts] == [7, 2, 1]
    assert sum(map(len, parts)) == len(extra)
    assert parts[-1]["season"].unique().tolist() == ["2025-26"]


@pytest.mark.parametrize("field,value", [
    ("is_synthetic", False), ("target_start_date", pd.Timestamp("2017-04-15")),
    ("observation_date", pd.NaT), ("target_season", "2018-19"), ("player_id", 102),
])
def test_invalid_or_mixed_observations_are_rejected(field, value):
    df = panel()
    df.loc[0, field] = value
    with pytest.raises(ValueError):
        sm.split_dataset(df)


@pytest.mark.parametrize("season", ["2020-21", "2021-22"])
def test_reject_labels_only_available_after_the_next_cutoff(season):
    df = panel()
    mask = df.season.eq(season)
    df.loc[mask, "target_end_date"] += pd.Timedelta(days=1)
    with pytest.raises(ValueError):
        sm.split_dataset(df)


def test_require_nonempty_training_validation_and_test_periods():
    with pytest.raises(ValueError):
        sm.split_dataset(panel(2))
    for key in ("test_seasons", "validation_seasons"):
        with pytest.raises(ValueError):
            sm.split_dataset(panel(), **{key: 0})


@pytest.mark.parametrize("family,params", [
    ("ridge", {"alpha": 2.5}),
    ("tree", {"max_depth": 3, "min_samples_leaf": 2}),
    ("lgbm", {"n_estimators": 6, "learning_rate": 0.07, "max_depth": 2,
              "num_leaves": 4, "min_child_samples": 3}),
])
def test_both_pipelines_use_requested_hyperparameters_and_only_training_data(family, params):
    train, val, _ = sm.split_dataset(panel())
    fitted = getattr(sm, f"train_{family}_models")(train, **params)
    assert len(fitted) == 2 and fitted[0] is not fitted[1]
    for model in fitted:
        assert isinstance(model, Pipeline)
        regressor = model.named_steps["regressor"]
        for name, value in params.items():
            assert regressor.get_params()[name] == value
        assert regressor.n_features_in_ == len(FEATURE_COLUMNS)
        if family == "lgbm":
            assert regressor.n_jobs == 1
            assert "imputer" not in model.named_steps
        else:
            assert model.named_steps["imputer"].statistics_[0] == train.age.median()
        if family == "ridge":
            assert model.named_steps["scaler"].mean_[0] == pytest.approx(
                train.age.fillna(train.age.median()).mean()
            )
            importance = sm.get_ridge_coefficients(model)
            assert set(importance.feature) == set(FEATURE_COLUMNS)
            np.testing.assert_allclose(importance.importance, importance.coefficient.abs())
        predictions = model.predict(sm.construct_features(val))
        assert predictions.shape == (len(val),) and np.isfinite(predictions).all()


def test_grid_search_scores_train_only_fits_then_refits_on_development():
    train, val, _ = sm.split_dataset(panel())
    val = val.assign(age=50.0)
    alphas = [0.3, 5.0, 50.0]
    search = sm.tune_model(
        sm.build_ridge_model(), {"regressor__alpha": alphas}, train, val, TARGET_COLUMNS[0],
        n_jobs=1,
    )
    errors = []
    for alpha in alphas:
        model = sm.build_ridge_model(alpha).fit(sm.construct_features(train), train[TARGET_COLUMNS[0]])
        predictions = model.predict(sm.construct_features(val))
        errors.append(np.abs(val[TARGET_COLUMNS[0]] - predictions).mean())
    np.testing.assert_allclose(-search.cv_results_["mean_test_score"], errors)
    assert search.best_params_["regressor__alpha"] == alphas[np.argmin(errors)]
    assert search.best_score_ == pytest.approx(-min(errors))
    development = pd.concat([train, val])
    assert search.best_estimator_.named_steps["imputer"].statistics_[0] == development.age.median()
    with pytest.raises((ValueError, RuntimeError)):
        sm.tune_model(sm.build_ridge_model(), {"regressor__alpha": [-1]}, train, val, TARGET_COLUMNS[0])
    with pytest.raises(ValueError):
        sm.tune_model(sm.build_ridge_model(), {"regressor__alpha": [1]}, val, train, TARGET_COLUMNS[0])


def test_model_selection_picks_lowest_validation_mae_per_side_and_rejects_bad_scores():
    results = {
        ("ridge", "offense"): SimpleNamespace(best_score_=-0.5),
        ("ridge", "defense"): SimpleNamespace(best_score_=-0.4),
        ("tree", "offense"): SimpleNamespace(best_score_=-0.7),
        ("tree", "defense"): SimpleNamespace(best_score_=-0.1),
    }
    winners = sm.select_best_models(results)
    assert winners["offense"][0] == "ridge"
    assert winners["defense"][0] == "tree"
    with pytest.raises(ValueError):
        sm.select_best_models({("ridge", "offense"): results[("ridge", "offense")]})
    for bad in (np.nan, np.inf):
        results[("tree", "defense")].best_score_ = bad
        with pytest.raises((ValueError, RuntimeError)):
            sm.select_best_models(results)


def test_metric_units_and_mean_baseline():
    metrics = sm.evaluate_model([1, 3, 5], [1, 1, 7])
    assert metrics == pytest.approx({"mae": 4 / 3, "rmse": np.sqrt(8 / 3), "r2": 0})
    assert sm.evaluate_model([1], [2])["r2"] is None
    assert sm.evaluate_model([2, 2], [2, 3])["r2"] is None
    train, val, test = sm.split_dataset(panel())
    for history, future in ((train, val), (pd.concat([train, val]), test)):
        for target in TARGET_COLUMNS:
            predictions = np.full(len(future), history[target].mean())
            expected = sm.evaluate_model(future[target], predictions)
            assert sm.evaluate_baseline(history, future, target) == pytest.approx(expected)
        combined = history[list(TARGET_COLUMNS)].sum(axis=1).mean()
        expected = sm.evaluate_model(future[list(TARGET_COLUMNS)].sum(axis=1), np.full(len(future), combined))
        assert sm.evaluate_baseline(history, future, "combined") == pytest.approx(expected)


def test_changing_held_out_values_cannot_change_tuning_or_refit():
    frame = panel()
    changed = frame.copy()
    rows = changed["season"].isin(["2022-23", "2023-24"])
    changed.loc[rows, ["age", *TARGET_COLUMNS]] = 1_000.0
    searches = []
    for source in (frame, changed):
        train, val, _ = sm.split_dataset(source)
        searches.append(sm.tune_model(
            sm.build_ridge_model(), {"regressor__alpha": [1, 10]}, train, val, TARGET_COLUMNS[0],
        ))
    before, after = searches
    assert before.best_params_ == after.best_params_
    np.testing.assert_allclose(before.cv_results_["mean_test_score"], after.cv_results_["mean_test_score"])
    X = sm.construct_features(frame)
    np.testing.assert_allclose(before.predict(X), after.predict(X))


def test_tune_six_candidates_combined_metrics_and_reload(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "RIDGE_GRID", {"regressor__alpha": [2.0]})
    monkeypatch.setattr(sm, "TREE_GRID", {"regressor__max_depth": [3]})
    monkeypatch.setattr(sm, "LGBM_GRID", {"regressor__n_estimators": [5]})
    train, val, test = sm.split_dataset(panel())
    results = sm.tune_all_models(train, val, n_jobs=1)
    assert set(results) == {(m, t) for m in ("ridge", "tree", "lgbm") for t in ("offense", "defense")}
    winners = sm.select_best_models(results)
    metrics = sm.evaluate_best_models(winners, test)
    sm.save_models(winners, tmp_path)
    models = sm.load_models(tmp_path)
    X = sm.construct_features(test)
    predictions = []
    for role, target, loaded in zip(("offense", "defense"), TARGET_COLUMNS, models, strict=True):
        assert isinstance(loaded, Pipeline)
        expected = winners[role][1].best_estimator_.predict(X)
        np.testing.assert_allclose(loaded.predict(X), expected, rtol=1e-12, atol=1e-12)
        assert metrics[role] == pytest.approx(sm.evaluate_model(test[target], expected))
        predictions.append(expected)
    combined = sm.evaluate_model(test[list(TARGET_COLUMNS)].sum(axis=1), sum(predictions))
    assert metrics["combined"] == pytest.approx(combined)
