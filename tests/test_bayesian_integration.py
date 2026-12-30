import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

import bayesian_inputs as inputs
import statistical_inference as inference
import train_bayesian as training
from bayesian_artifacts import load_artifacts
from bayesian_evaluation import fit_and_evaluate, make_fold, select_penalties
from bayesian_rapm import build_prior_variance, build_prior_vector, train_weighted_bayesian_rapm
from evaluation import chronological_split
from feature_builder import TARGET_COLUMNS, build_synthetic_dataset
from feature_engineering import FEATURE_COLUMNS
from matrix_builder import build_design_matrix, create_player_index
from statistical_model import MODEL_VERSION, train_ridge_models
from utils import build_metadata, dataset_path, metadata_path, read_metadata, save_dataset, sha256_file, write_metadata


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    folder = tmp_path_factory.mktemp("phase3")
    data = build_synthetic_dataset(seed=42)
    history = data.loc[data.target_end_date <= "2023-04-15"].groupby("season").head(25)
    pipelines = train_ridge_models(history)
    models = {}
    for side, pipeline in zip(("offense", "defense"), pipelines, strict=True):
        path = folder / f"{side}_model.joblib"
        joblib.dump(pipeline, path)
        models[side] = {"model_type": "ridge", "sha256": sha256_file(path)}
    cache = folder / "history.parquet"
    history.to_parquet(cache)
    write_metadata(folder / "metadata.json", {
        "run_id": "test-only", "is_synthetic": True, "dataset_provenance": "synthetic",
        "dataset": "phase3-synthetic", "dataset_sha256": sha256_file(cache),
        "source_provenance": {"seed": 42}, "model_version": MODEL_VERSION,
        "feature_columns": list(FEATURE_COLUMNS), "target_columns": list(TARGET_COLUMNS),
        "periods": {"validation": {"target_end": "2023-04-15"}},
        "trained_through": "2023-04-15", "models": models,
    })
    return folder


@pytest.fixture(scope="module")
def sample(bundle):
    return inputs.load_inputs(bundle, bundle, "2024-25", synthetic=True, seed=42)


@pytest.fixture(scope="module")
def cli_run(bundle, tmp_path_factory):
    root = tmp_path_factory.mktemp("phase4")
    result = subprocess.run([
        sys.executable, "-B", training.__file__, "--synthetic", "--model-dir", str(bundle),
        "--output-dir", str(root), "--alpha-grid", "10", "1000",
    ], cwd=root, text=True, capture_output=True, check=True)
    payload = json.loads(result.stdout)
    folder = Path(payload["model_dir"])
    assert payload["is_synthetic"] and folder.parent == root / "synthetic"
    assert len(payload["test_metrics"]) == 4 and payload["players"] == 35
    return folder


def test_offline_cli_round_trip_matches_fresh_fit(cli_run, sample):
    ratings, arrays, meta = load_artifacts(cli_run, synthetic=True)
    frame, priors, truth, coverage, provenance = sample
    assert meta["prior"] == provenance and meta["possession_coverage"] == coverage
    assert meta["prior"]["predictions"] == 360
    assert meta["prior"]["observation_date"] < meta["periods"]["train"]["date_start"]
    assert meta["observation_date"] < meta["periods"]["test"]["date_start"]
    assert ratings["is_synthetic"].all() and ratings["dataset_provenance"].eq("synthetic").all()
    assert ratings["overall_rating"].between(40, 99).all()
    assert (~ratings["prior_available"]).sum() == 1
    expected, state, report = fit_and_evaluate(
        frame, priors, {}, season="2024-25", trained_through=provenance["trained_through"],
        synthetic=True, truth=truth, alpha_grid=[10, 1000],
    )
    pd.testing.assert_frame_equal(ratings, expected)
    assert meta["searches"] == report["searches"]
    for key in arrays:
        np.testing.assert_allclose(arrays[key], state[key], rtol=1e-10, atol=1e-10)
    index = dict(zip(arrays["player_ids"], range(len(ratings)), strict=True))
    X = build_design_matrix(frame.loc[frame["game_date"] <= meta["observation_date"]], index)
    np.testing.assert_allclose(X @ arrays["posterior"] + arrays["intercept"],
                               X @ state["raw_posterior"] + state["raw_intercept"])
    assert meta["intervals"]["test_predictive"]["rows"] == 2400
    assert meta["intervals"]["synthetic_latent"]["total"]["rows"] == len(ratings)


def test_final_scores_never_change_fit_or_selection(sample):
    frame, priors, _, _, info = sample
    options = dict(season="2024-25", trained_through=info["trained_through"],
                   synthetic=True, alpha_grid=[1, 100, 10000])
    ratings, arrays, meta = fit_and_evaluate(frame, priors, {}, **options)
    changed = frame.copy()
    changed.loc[changed.game_date >= meta["periods"]["test"]["date_start"], "points"] = 0
    new_ratings, new_state, new_meta = fit_and_evaluate(changed, priors, {}, **options)
    assert new_meta["test_metrics"] != meta["test_metrics"]
    for key in ("noise_variance", "searches", "prior_variance_multiplier", "league_average"):
        assert new_meta[key] == meta[key]
    pd.testing.assert_frame_equal(new_ratings, ratings)
    for key in arrays:
        np.testing.assert_array_equal(new_state[key], arrays[key])
    assert 99_000_002 not in arrays["player_ids"]


def test_debut_offsets_match_augmented_model_and_independent_searches(sample):
    frame, priors, _, _, _ = sample
    train, validation, test = chronological_split(frame)
    assert train.game_date.max() < validation.game_date.min() <= validation.game_date.max() < test.game_date.min()
    early = make_fold(train, validation, priors, {})
    assert early.X.shape[1] == early.X_next.shape[1] == 2 * len(early.index)
    assert early.X.format == early.X_next.format == "csr" and np.count_nonzero(early.offset)
    grid = [1, 10, 10000]
    scores = select_penalties(early, grid)
    assert set(scores) == {"traditional", "uniform", "varying"}
    for entry in scores.values():
        assert sorted(row["alpha"] for row in entry["validation"]) == grid
        assert entry["alpha"] == min(entry["validation"], key=lambda x: x["rmse"])["alpha"]
    assert len({s["validation"][0]["rmse"] for s in scores.values()}) == 3
    enlarged = early.index.copy()
    for player in create_player_index(validation).keys() - early.index.keys():
        enlarged[player] = len(enlarged)
    assert len(enlarged) == len(early.index) + 1
    a = 1000
    b, c = train_weighted_bayesian_rapm(
        early.X, early.y, early.prior, early.variance, early.weights, a,
    )
    full_b, full_c = train_weighted_bayesian_rapm(
        build_design_matrix(train, enlarged), early.y, build_prior_vector(enlarged, priors),
        build_prior_variance(enlarged, priors), early.weights, a,
    )
    np.testing.assert_allclose(early.X_next @ b + c + early.offset,
                               build_design_matrix(validation, enlarged) @ full_b + full_c, atol=1e-6)
    later = make_fold(pd.concat([train, validation]), test, priors, {})
    assert not later.offset.any() and later.extra_variance.max() == 16
    with pytest.raises(ValueError, match="strictly"):
        make_fold(validation, train, priors, {})


def test_missing_phase3_outputs_are_opt_in(bundle, monkeypatch):
    snapshot = inputs._fictional_snapshot("2023-24", 42).head(2)
    off, defense, meta = inference.load_bundle(bundle, synthetic=True)
    monkeypatch.setattr(off, "predict", lambda data: np.array([np.inf, np.nan]))
    monkeypatch.setattr(inference, "load_bundle", lambda *a, **kw: (off, defense, meta))
    with pytest.raises(ValueError, match="nonfinite"):
        inference.predict_priors(snapshot, bundle, synthetic=True)
    result = inference.predict_priors(snapshot, bundle, synthetic=True, allow_missing=True)
    index = {int(p): i for i, p in enumerate(snapshot.player_id)}
    np.testing.assert_array_equal(build_prior_vector(index, result)[:2], [0, 0])
    np.testing.assert_array_equal(build_prior_variance(index, result), [16, 16, 4, 4])


def test_artifact_scope_and_model_separation(cli_run, bundle, tmp_path):
    with pytest.raises(ValueError, match="provenance"):
        load_artifacts(cli_run)
    with pytest.raises(ValueError, match="provenance"):
        training.train_bayesian(model_dir=bundle, season="2024-25", synthetic=False, output_dir=tmp_path)
    assert not list(tmp_path.iterdir())
    copied = tmp_path / "real"
    shutil.copytree(cli_run, copied)
    manifest = copied / "metadata.json"
    write_metadata(manifest, {**read_metadata(manifest), "is_synthetic": False, "dataset_provenance": "real"})
    with pytest.raises(ValueError, match="sidecar"):
        load_artifacts(copied)


@pytest.mark.parametrize("file", ["posterior.npz", "ratings.parquet", "ratings.metadata.json"])
def test_modified_artifacts_fail_closed(cli_run, tmp_path, file):
    copied = tmp_path / "copy"
    shutil.copytree(cli_run, copied)
    with (copied / file).open("ab") as stream:
        stream.write(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        load_artifacts(copied, synthetic=True)


def test_misordered_player_manifest_rejected(cli_run, tmp_path):
    copied = tmp_path / "copy"
    shutil.copytree(cli_run, copied)
    path = copied / "metadata.json"
    meta = read_metadata(path)
    meta["player_ids"].reverse()
    write_metadata(path, meta)
    with pytest.raises(ValueError, match="order"):
        load_artifacts(copied, synthetic=True)


def test_disallow_missing_or_synthetic_real_calibration(tmp_path):
    start = pd.Timestamp("2024-10-20")
    with pytest.raises(ValueError, match="prior-history"):
        training._prior_scales(None, synthetic=False, as_of=start)
    path = tmp_path / "errors.parquet"
    frame = pd.DataFrame({"is_synthetic": [True]})
    meta = build_metadata(dataset="prior-errors", source="test", frame=frame)
    save_dataset(frame, path, metadata={**meta, "is_synthetic": True})
    with pytest.raises(ValueError, match="real"):
        training._prior_scales(path, synthetic=False, as_of=start)
    with pytest.raises(ValueError, match="mixed"):
        training._prior_scales(path, synthetic=True, as_of=start)


def test_direct_fit_rechecks_cutoff_and_provenance(sample):
    frame, priors, _, _, info = sample
    options = dict(season="2024-25", trained_through=info["trained_through"], synthetic=True)
    with pytest.raises(ValueError, match="strictly later"):
        fit_and_evaluate(frame, priors.assign(observation_date=frame.game_date.min()), {}, **options)
    with pytest.raises(ValueError, match="provenance"):
        fit_and_evaluate(frame.assign(is_synthetic=False), priors, {}, **options)


def test_real_mode_rejects_incomplete_possessions_before_inference(tmp_path, monkeypatch):
    write_metadata(tmp_path / "metadata.json", {"is_synthetic": False})
    monkeypatch.setattr(inputs, "build_real_snapshot", lambda *_: (None, {}))
    monkeypatch.setattr(inputs, "load_possessions", lambda *_: (pd.DataFrame(), {}))
    monkeypatch.setattr(inputs, "_player_directory", lambda *_: (pd.DataFrame(), "test"))
    monkeypatch.setattr(inputs, "filter_possessions", lambda frame, **_: frame)
    monkeypatch.setattr(inputs, "_check_schedule", lambda *args: args[-1].update(game_coverage_fraction=4/1230))
    monkeypatch.setattr(inputs, "predict_priors", lambda *a, **kw: pytest.fail("Premature inference"))
    with pytest.raises(ValueError, match="complete verified schedule"):
        inputs.load_inputs(tmp_path, tmp_path, "2024-25", synthetic=False, seed=42)


def test_real_mode_checks_source_sidecars(tmp_path):
    season, previous = "2024-25", "2023-24"
    def path(name, year, layer="processed"):
        return dataset_path(tmp_path, layer, name, season=year, season_type="Regular Season")

    locations = [path("possessions", season), path("game_ids", season),
                 path("game_ids", previous), path("drives", previous, "raw")]
    for source in locations:
        write_metadata(metadata_path(source), {})
    coverage = {"source_sha256": {locations[0].name: "test"}}
    snapshot = {"source_sha256": {"game_ids": "test", "drives": "test"}, "tracking": {"drives": {}}}
    inputs._verify_real_sources(tmp_path, season, previous, coverage, snapshot)
    for source in locations:
        write_metadata(metadata_path(source), {"is_synthetic": True})
        with pytest.raises(ValueError, match="provenance"):
            inputs._verify_real_sources(tmp_path, season, previous, coverage, snapshot)
        write_metadata(metadata_path(source), {})


def test_imports_have_no_fit_output_or_files(tmp_path):
    command = (
        "from sklearn.linear_model import Ridge\n"
        "def fail(*args, **kwargs): raise AssertionError('trained during import')\n"
        "Ridge.fit = fail\n"
        "import bayesian_rapm, bayesian_inputs, bayesian_evaluation, bayesian_calibration\n"
        "import bayesian_ratings, bayesian_artifacts, train_bayesian\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(training.__file__).parent)}
    result = subprocess.run([sys.executable, "-B", "-c", command], cwd=tmp_path, env=env,
                            text=True, capture_output=True, check=True)
    assert result.stdout == "" and not list(tmp_path.iterdir())
