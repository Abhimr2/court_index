import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from feature_builder import DATE_COLUMNS, SNAPSHOT_COLUMNS, TARGET_COLUMNS, build_synthetic_dataset
from feature_engineering import FEATURE_COLUMNS
import statistical_inference as inference
import statistical_model as sm
from statistical_explanations import explain_model, permutation_importance_table, shap_summary
import train_statistical as training
from utils import (
    build_metadata, dataset_path, load_cached_dataset, metadata_path, read_metadata,
    save_dataset, sha256_file, write_metadata,
)


@pytest.fixture(scope="module")
def sample():
    return build_synthetic_dataset().groupby("season").head(20).reset_index(drop=True)


def cache(root, sample):
    path = dataset_path(root, "processed", "phase3-synthetic")
    meta = build_metadata(dataset="phase3-synthetic", source="fixture", frame=sample)
    meta.update(
        is_synthetic=True, feature_columns=list(FEATURE_COLUMNS),
        target_columns=list(TARGET_COLUMNS), date_columns=list(DATE_COLUMNS),
    )
    return save_dataset(sample, path, metadata=meta)


@pytest.fixture
def run(tmp_path, sample, monkeypatch, capsys):
    monkeypatch.setattr(sm, "RIDGE_GRID", {"regressor__alpha": [0.01, 10]})
    monkeypatch.setattr(sm, "TREE_GRID", {"regressor__max_depth": [3]})
    monkeypatch.setattr(sm, "LGBM_GRID", {"regressor__n_estimators": [4]})
    source = cache(tmp_path, sample)
    root = tmp_path / "models"
    assert training.main([
        "--synthetic", "--data-dir", str(tmp_path), "--output-dir", str(root),
        "--permutation-repeats", "1",
    ]) == 0
    result = json.loads(capsys.readouterr().out)
    folder = Path(result["model_dir"])
    assert folder.parent == root / "synthetic" and result["is_synthetic"]
    return folder, source


def test_manifest_searches_baselines_and_explanations(run, sample):
    folder, source = run
    offense, defense, meta = inference.load_bundle(folder, synthetic=True)
    assert meta["dataset_sha256"] == sha256_file(source)
    assert meta["feature_columns"] == list(FEATURE_COLUMNS)
    assert meta["target_columns"] == list(TARGET_COLUMNS)
    assert meta["trained_through"] == meta["periods"]["validation"]["target_end"]
    assert {"python", "lightgbm", "joblib", "scikit-learn", "numpy"} <= meta["dependencies"].keys()
    assert meta["explanations_sha256"] == sha256_file(folder / "explanations.json")
    report = read_metadata(folder / "explanations.json")
    assert len(report["development_refits"]) == len(meta["searches"]) == 6
    for values in report["development_refits"].values():
        assert {record["feature"] for record in values} == set(FEATURE_COLUMNS)
    train, val, test = sm.split_dataset(sample)
    for side, model, target in zip(("offense", "defense"), (offense, defense), TARGET_COLUMNS, strict=True):
        entry = meta["models"][side]
        assert all(model.get_params()[key] == value for key, value in entry["hyperparameters"].items())
        validation_mae = min(r["validation_mae"] for name, r in meta["searches"].items() if name.endswith(side))
        assert meta["metrics"]["validation"]["selected"][side]["mae"] == pytest.approx(validation_mae)
        values = report["training_only_on_validation"][side]["permutation"]
        assert len(values) == len(FEATURE_COLUMNS)
        for label, history, future in (("validation", train, val), ("test", pd.concat([train, val]), test)):
            baseline = meta["metrics"][label]["baseline"][side]
            assert baseline["mae"] == pytest.approx((future[target] - history[target].mean()).abs().mean())


def test_inference_cli_and_label_free_api_match(run, sample, tmp_path):
    folder, source = run
    path = tmp_path / "processed" / "predictions.parquet"
    command = [
        sys.executable, "-B", inference.__file__, "--model-dir", str(folder),
        "--input", str(source), "--output", str(path), "--synthetic",
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True, cwd=tmp_path)
    summary = json.loads(result.stdout)
    assert (summary["rows"], summary["excluded_early_rows"]) == (40, 120)
    cached = load_cached_dataset(path)
    test = sm.split_dataset(sample)[-1]
    rows = test[list(SNAPSHOT_COLUMNS)]
    predicted = inference.predict_priors(rows, folder, synthetic=True)
    pd.testing.assert_frame_equal(cached, predicted.reset_index(drop=True))
    pd.testing.assert_frame_equal(
        predicted, inference.predict_priors(test.assign(target_defensive_rapm=900), folder, synthetic=True)
    )
    assert predicted.player_id.tolist() == rows.player_id.tolist()
    assert predicted.observation_date.equals(rows.observation_date)
    assert predicted.is_synthetic.all() and predicted.dataset_provenance.eq("synthetic").all()
    assert not set(TARGET_COLUMNS).intersection(predicted) and "overall_rating" not in predicted
    np.testing.assert_allclose(
        predicted.predicted_total_rapm,
        predicted.predicted_offensive_rapm + predicted.predicted_defensive_rapm,
    )


def test_reject_wrong_provenance_or_early_predictions(run, sample):
    folder, _ = run
    test = sm.split_dataset(sample)[-1]
    with pytest.raises(ValueError, match="provenance"):
        inference.load_bundle(folder)
    with pytest.raises(ValueError, match="provenance"):
        inference.predict_priors(test.assign(is_synthetic=False), folder, synthetic=True)
    with pytest.raises(ValueError, match="provenance"):
        inference.predict_priors(test.assign(is_synthetic=False), folder)
    with pytest.raises(ValueError, match="cutoff"):
        inference.predict_priors(sample, folder, synthetic=True)
    with pytest.raises(ValueError, match="Missing columns"):
        inference.predict_priors(test.drop(columns="age"), folder, synthetic=True)


def test_validate_both_model_hashes_and_feature_order_before_loading(run, monkeypatch):
    folder, _ = run
    monkeypatch.setattr(inference, "load_models", lambda *_: pytest.fail("Premature deserialization"))
    manifest = folder / "metadata.json"
    meta = read_metadata(manifest)
    write_metadata(manifest, {**meta, "trained_through": "2010-01-01"})
    with pytest.raises(ValueError, match="cutoff"):
        inference.load_bundle(folder, synthetic=True)
    write_metadata(manifest, {**meta, "dataset": "phase3-training"})
    with pytest.raises(ValueError, match="provenance"):
        inference.load_bundle(folder, synthetic=True)
    write_metadata(manifest, {**meta, "feature_columns": list(reversed(FEATURE_COLUMNS))})
    with pytest.raises(ValueError, match="order"):
        inference.load_bundle(folder, synthetic=True)
    write_metadata(manifest, meta)
    (folder / "defense_model.joblib").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="checksum"):
        inference.load_bundle(folder, synthetic=True)


def test_training_cli_rejects_missing_real_cache_and_provenance_mix(tmp_path, sample):
    source = cache(tmp_path, sample)
    result = subprocess.run([
        sys.executable, "-B", training.__file__, "--real", "--data-dir", str(tmp_path)
    ], cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == 1 and "phase3-training" in result.stderr
    assert not (tmp_path / "models").exists()
    meta = read_metadata(metadata_path(source))
    write_metadata(metadata_path(source), {**meta, "is_synthetic": False})
    with pytest.raises(ValueError, match="provenance"):
        training.load_training_data(tmp_path, synthetic=True)
    write_metadata(metadata_path(source), {**meta, "target_columns": list(reversed(TARGET_COLUMNS))})
    with pytest.raises(ValueError, match="schema"):
        training.load_training_data(tmp_path, synthetic=True)


def test_tuning_rejects_incomplete_partitions_and_nonfinite_candidates(sample, monkeypatch):
    train, validation, _ = sm.split_dataset(sample)
    grid = {"regressor__alpha": [1.0]}
    with pytest.raises(ValueError, match="full Phase 3 schema"):
        sm.tune_model(sm.build_ridge_model(), grid, train, validation.drop(columns="age"), TARGET_COLUMNS[0])

    def bad_search(self, X, y):
        self.cv_results_ = {"mean_test_score": [np.nan]}
        return self

    monkeypatch.setattr(sm.GridSearchCV, "fit", bad_search)
    with pytest.raises(ValueError, match="ridge / offense search failed"):
        sm.tune_all_models(train, validation)


def test_explanations_follow_regressor_and_handle_missing_features(sample, monkeypatch):
    train, validation, _ = sm.split_dataset(sample)
    X = sm.construct_features(train)
    y = train[TARGET_COLUMNS[0]]
    for pipeline, expected in [
        (sm.build_ridge_model(), {"coefficient"}),
        (sm.build_tree_model(), {"importance"}),
        (sm.build_lgbm_model(n_estimators=3), {"split_count", "gain"}),
    ]:
        fitted = pipeline.fit(X, y)
        report = explain_model(fitted)
        assert expected.issubset(report)
        assert report["importance"].is_monotonic_decreasing
        assert set(report.feature) == set(FEATURE_COLUMNS)
        assert np.isfinite(report.importance).all()
    X_val = sm.construct_features(validation)
    args = fitted, X_val, validation[TARGET_COLUMNS[0]]
    first = permutation_importance_table(*args, repeats=2)
    pd.testing.assert_frame_equal(first, permutation_importance_table(*args, repeats=2))
    monkeypatch.setitem(sys.modules, "shap", None)
    with pytest.raises(ImportError, match="pip install shap"):
        shap_summary(fitted, X_val)
